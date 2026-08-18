# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CUDASTF-backed rung for `batch_to_device_stream` (opt-in, experimental).

Replaces the hand-rolled producer/consumer machinery of the Python
prefetch pipeline (event polling, lifetime deques, back-pressure queues)
with `cuda.stf` dependency tracking:

- A small host thread pool fills one pinned staging buffer per decode
  group (this part stays host-side by design — CFITSIO/KvikIO reads are
  not GPU work).
- Each group's staging buffer is adopted as an STF ``logical_data``; the
  H2D transfer is issued by STF when the decode task declares a
  ``read()`` dependency on it, stream-ordered on the task's stream.
- Output slices are adopted zero-copy via ``__cuda_array_interface__``
  and declared ``rw()``, so group decode tasks are independent in the
  DAG and STF may overlap them on its stream pool.
- Buffer lifetime and completion are owned by the STF runtime;
  ``ctx.finalize()`` replaces the manual event/deque dance.

Select it with ``native_batcher="stf"`` (CLI: ``--native-batcher stf``).
Requires the ``cuda-stf`` Python package.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass
class _StagedGroup:
    """One decode group staged into a single pinned host buffer."""

    planned: list  # list[_PlannedFile]
    pinned_mem: object  # keeps the pinned allocation alive
    host_buf: np.ndarray  # uint8 view over pinned_mem
    base_offsets: list[int]  # per-file segment base inside host_buf
    # per-file {hdu_slot: np.ndarray[int64]} gzip header lengths parsed
    # host-side from the staging bytes (removes the decode task's D2H peek).
    header_sizes: list[dict]


def _parse_group_header_sizes(
    planned_group: list,
    host_buf: np.ndarray,
    base_offsets: list[int],
) -> list[dict]:
    """Parse gzip tile header lengths from the staged host bytes."""
    from .nvcomp_batch import _parse_gzip_header_len

    peek_len = 16
    per_file: list[dict] = []
    for item, base in zip(planned_group, base_offsets):
        slots: dict = {}
        for slot, hdu in enumerate(item.hdus):
            if hdu.kind != "comp":
                continue
            tile_offsets = base + hdu.file_host_offset + hdu.heap_rel_offsets
            sizes = np.empty(tile_offsets.size, dtype=np.int64)
            buf = host_buf
            for i, off in enumerate(tile_offsets):
                sizes[i] = _parse_gzip_header_len(
                    buf[off : off + peek_len].tobytes()
                )
            slots[slot] = sizes
        per_file.append(slots)
    return per_file


def _stage_group(planned_group: list) -> _StagedGroup:
    """Read one group's byte spans into a single pinned staging buffer.

    Same read path as the Python prefetcher (`kvikio.CuFile.pread` into
    pinned host memory) so the A/B against it measures orchestration
    only.
    """
    import cupy as cp
    import kvikio

    base_offsets: list[int] = []
    total = 0
    for item in planned_group:
        base_offsets.append(total)
        total += int(item.total_bytes)

    pinned_mem = cp.cuda.alloc_pinned_memory(max(total, 1))
    host_buf = np.frombuffer(pinned_mem, dtype=np.uint8, count=max(total, 1))

    for item, base in zip(planned_group, base_offsets):
        with kvikio.CuFile(item.path, "r") as f:
            futures = [
                f.pread(
                    host_buf[
                        base
                        + span.host_offset : base
                        + span.host_offset
                        + span.nbytes
                    ],
                    size=span.nbytes,
                    file_offset=span.file_offset,
                )
                for span in item.spans
            ]
            for fut in futures:
                fut.get()

    return _StagedGroup(
        planned=planned_group,
        pinned_mem=pinned_mem,
        host_buf=host_buf,
        base_offsets=base_offsets,
        header_sizes=_parse_group_header_sizes(
            planned_group, host_buf, base_offsets
        ),
    )


def consume_stf_batches(
    paths: Sequence[str | Path],
    hdu_indices: Sequence[int],
    outs: list,
    *,
    decode_batch_files: int,
    native_read_threads: int,
    native_plan_threads: int,
    section,
    stream,
) -> None:
    """Decode all files into ``outs`` under a `cuda.stf` context."""
    import cupy as cp

    try:
        import cuda.stf._experimental as stf
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "native_batcher='stf' requires the cuda-stf Python package "
            "(cuda.stf._experimental)"
        ) from exc

    from .planning import plan_native_files
    from .prefetch import (
        PrefetchedFile,
        _consume_prefetched_group,
        _planned_file_from_native_tuple,
    )

    # Plan every file up front with the threaded native planner (same
    # planner the other rungs use).
    native_items = plan_native_files(
        [str(p) for p in paths],
        list(range(len(paths))),
        hdu_indices,
        int(native_plan_threads),
        section,
    )
    planned = [_planned_file_from_native_tuple(item) for item in native_items]

    groups = [
        planned[i : i + int(decode_batch_files)]
        for i in range(0, len(planned), int(decode_batch_files))
    ]

    ctx = stf.context()
    device = stf.data_place.device(int(cp.cuda.Device().id))

    # Adopt output slices zero-copy (CAI). Slices are disjoint views of the
    # stacked output arrays, one logical_data per (HDU slot, file).
    out_lds = {
        (slot, file_index): ctx.logical_data(
            outs[slot][file_index],
            device,
            name=f"out[{slot}][{file_index}]",
        )
        for slot in range(len(outs))
        for file_index in range(len(paths))
    }

    # keepalive for pooled/temporary device buffers created inside tasks;
    # released after finalize() has synchronized all task streams.
    run_keepalive: list = []
    staged_keepalive: list = []

    read_workers = max(1, int(native_read_threads))
    try:
        with ThreadPoolExecutor(
            max_workers=read_workers, thread_name_prefix="xdr-stf-read"
        ) as executor:
            staged_futures = [
                executor.submit(_stage_group, group) for group in groups
            ]
            for staged_future in staged_futures:
                staged = staged_future.result()
                staged_keepalive.append(staged)
                l_staged = ctx.logical_data(staged.host_buf)
                deps = [l_staged.read(device)]
                dep_slots = []
                for item in staged.planned:
                    for slot in range(len(outs)):
                        deps.append(
                            out_lds[(slot, item.file_index)].rw(device)
                        )
                        dep_slots.append((slot, item.file_index))

                with ctx.task(*deps) as t:
                    task_stream = cp.cuda.ExternalStream(t.stream_ptr())
                    staged_dev = cp.asarray(t.get_arg_cai(0))
                    items = [
                        PrefetchedFile(
                            path=item.path,
                            file_index=item.file_index,
                            host_buf=staged_dev,
                            hdus=item.hdus,
                            buffer_base_offset=base,
                            hdu_header_sizes=hdr,
                        )
                        for item, base, hdr in zip(
                            staged.planned,
                            staged.base_offsets,
                            staged.header_sizes,
                        )
                    ]
                    with task_stream:
                        _consume_prefetched_group(
                            items,
                            outs,
                            task_stream,
                            keepalive=run_keepalive,
                        )
    finally:
        ctx.finalize()
        run_keepalive.clear()
        staged_keepalive.clear()
