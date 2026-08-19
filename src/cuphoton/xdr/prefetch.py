# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Multi-file prefetch pipeline for `batch_to_device_stream`.

Architecture: planning (native CFITSIO byte-span plans) and pinned-host
staging (KvikIO span reads + host-side gzip header sizing) are shared,
backend-neutral pieces of this module. The *orchestration* layer — the
machinery that moves staged bytes through the batched nvCOMP decode and
tracks lifetime/completion — is the swappable piece, behind a small
internal seam (`_make_orchestrator`):

- `_EventOrchestrator` (default): the hand-rolled machinery. When the
  optional native batcher is available, a C++ worker pool reads and
  queues whole file batches so batch N+1 can be built while batch N is
  decoding, bounded by an event-polled in-flight deque. Otherwise a
  Python per-file prefetcher thread feeds a bounded queue and the
  consumer groups files into decode batches.
- `_StfOrchestrator` (opt-in, ``native_batcher="stf"``): CUDASTF owns
  transfers, ordering, and completion; staged group buffers and output
  slices are adopted as ``logical_data`` and decode runs as one task
  per group on the STF stream pool. Requires the ``cuda-stf`` package
  (imported lazily, only when selected).

The streaming path handles uncompressed image HDUs and `CompImageHDU` with
`ZCMPTYPE in {GZIP_1, GZIP_2}`.
"""

from __future__ import annotations

import queue
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .gds import available_cpu_cores, configure_kvikio_parallelism

# Sentinel value pushed on the queue when the prefetcher has finished so the
# consumer knows to stop waiting.
_SENTINEL = object()


@contextmanager
def _nvtx_range(message: str):
    """Best-effort NVTX range without making nvtx a hard dependency."""
    try:
        import nvtx
    except Exception:
        yield
        return

    rng = nvtx.push_range(message, color="blue")
    try:
        yield
    finally:
        nvtx.pop_range(rng)


@dataclass
class _HduPlan:
    """Per-HDU planning data + a slice of the pinned host heap buffer."""

    hdu_index: int
    kind: str  # "comp" | "image"
    # For "comp": the full plan dict returned by
    # GpuCompImageReader.prepare_plan, plus `heap_rel_offsets` giving tile
    # offsets inside the file's host buffer.
    plan: dict | None
    heap_rel_offsets: np.ndarray | None  # shape (n_tiles,), int64
    heap_span_start: (
        int  # absolute file offset of the first byte the consumer needs
    )
    heap_span_len: int  # total bytes to stage to device
    # For "image" (uncompressed): shape/dtype and the host slice to stage.
    image_shape: tuple | None = None
    image_dtype_char: str | None = None
    image_itemsize: int = 0
    image_bzero: float = 0.0
    image_bscale: float = 1.0
    # For both kinds: where in the per-file pinned host buffer this HDU's
    # bytes live.
    file_host_offset: int = 0
    # Native ImageHDU path can read directly into the final output array.
    direct_output: bool = False


@dataclass
class _ReadSpan:
    """One absolute file read into a planned host-buffer offset."""

    file_offset: int
    nbytes: int
    host_offset: int = 0


@dataclass
class _PlannedFile:
    """Python FITS metadata plus native-reader spans for one file."""

    path: str
    file_index: int
    hdus: list[_HduPlan]
    spans: list[_ReadSpan]
    total_bytes: int


@dataclass
class PrefetchedFile:
    """One file fully staged into a pinned host buffer, ready to consume."""

    path: str
    file_index: int
    host_buf: object  # pinned uint8 host buffer or native device batch buffer
    hdus: list[_HduPlan]
    buffer_base_offset: int = 0
    # Optional per-HDU-slot precomputed gzip header lengths (host-side
    # parse of the staging bytes); see _CompBatchEntry.header_sizes.
    hdu_header_sizes: dict | None = None


@dataclass
class _OutputSpec:
    shape: tuple
    dtype_char: str


def _probe_output_specs(
    first_path: str | Path,
    hdu_indices: Sequence[int],
    section=None,
) -> list[_OutputSpec]:
    """Read the first file's HDU metadata and derive stacked output specs."""
    specs: list[_OutputSpec] = []
    planned = _plan_file(first_path, 0, hdu_indices, section=section)
    for hdu in planned.hdus:
        if hdu.kind == "comp":
            specs.append(
                _OutputSpec(
                    shape=tuple(int(v) for v in hdu.plan["out_shape"]),
                    dtype_char=str(hdu.plan["dtype_char"]),
                )
            )
        elif hdu.kind == "image":
            if section is not None:
                raise NotImplementedError(
                    "section= is supported on compressed image HDUs only"
                )
            dtype_char = str(hdu.image_dtype_char)
            dtype = np.dtype(dtype_char)
            scaled = hdu.image_bzero != 0.0 or hdu.image_bscale != 1.0
            if scaled and dtype.kind in ("i", "u"):
                dtype_char = "f4" if hdu.image_itemsize <= 4 else "f8"
            specs.append(
                _OutputSpec(
                    shape=tuple(int(v) for v in hdu.image_shape),
                    dtype_char=dtype_char,
                )
            )
        else:
            raise AssertionError(f"unknown planned HDU kind {hdu.kind!r}")
    return specs


def _prepare_output_arrays(out, specs: Sequence[_OutputSpec], n_files: int):
    """Validate caller-provided output arrays or allocate new CuPy arrays."""
    import cupy as cp

    if out is None:
        return [
            cp.empty(
                (n_files,) + spec.shape,
                dtype=cp.dtype(spec.dtype_char),
            )
            for spec in specs
        ]

    if len(specs) == 1 and not isinstance(out, (tuple, list)):
        outs = [out]
    else:
        outs = list(out)
    if len(outs) != len(specs):
        raise ValueError(
            f"out must contain {len(specs)} array(s), got {len(outs)}"
        )

    for slot, (arr, spec) in enumerate(zip(outs, specs)):
        expected_shape = (n_files,) + spec.shape
        expected_dtype = cp.dtype(spec.dtype_char)
        if arr.shape != expected_shape or arr.dtype != expected_dtype:
            raise ValueError(
                f"out[{slot}] shape/dtype mismatch: expected "
                f"{expected_shape} {expected_dtype}, got "
                f"{arr.shape} {arr.dtype}"
            )
        if not arr.flags.c_contiguous:
            raise ValueError(f"out[{slot}] must be C-contiguous")
    return outs


def _compact_read_spans(
    abs_offsets: np.ndarray,
    lengths: np.ndarray,
) -> tuple[list[_ReadSpan], np.ndarray, int]:
    """Compact selected file ranges into a dense per-HDU buffer layout."""
    abs_offsets = np.asarray(abs_offsets, dtype=np.int64)
    lengths = np.asarray(lengths, dtype=np.int64)
    if abs_offsets.size != lengths.size:
        raise ValueError("abs_offsets and lengths must have the same size")
    if abs_offsets.size == 0:
        return [], np.zeros(0, dtype=np.int64), 0

    order = np.argsort(abs_offsets, kind="stable")
    rel_offsets = np.empty(abs_offsets.size, dtype=np.int64)
    spans: list[_ReadSpan] = []

    cursor = 0
    span_start = int(abs_offsets[order[0]])
    span_end = span_start + int(lengths[order[0]])
    span_host_offset = cursor
    rel_offsets[order[0]] = span_host_offset

    for tile_pos in order[1:]:
        off = int(abs_offsets[tile_pos])
        length = int(lengths[tile_pos])
        end = off + length
        if off > span_end:
            span_len = span_end - span_start
            spans.append(_ReadSpan(span_start, span_len, span_host_offset))
            cursor += span_len
            span_start = off
            span_end = end
            span_host_offset = cursor
        rel_offsets[tile_pos] = span_host_offset + (off - span_start)
        if end > span_end:
            span_end = end

    span_len = span_end - span_start
    spans.append(_ReadSpan(span_start, span_len, span_host_offset))
    cursor += span_len
    return spans, rel_offsets, cursor


@dataclass
class _CompBatchEntry:
    """Compressed HDU work item to include in one nvCOMP decode batch."""

    plan_item: _HduPlan
    file_host_buf: object
    out: object
    file_buffer_offset: int = 0
    # Optional per-tile gzip header lengths precomputed host-side (from the
    # pinned staging bytes). When every entry in a batch carries them, the
    # decode skips its blocking D2H header peek.
    header_sizes: object = None


@dataclass
class _GpuBatchHandle:
    """Lifetime guard for one submitted GPU batch."""

    event: object
    keepalive: list


def _plan_file(
    path: str | Path,
    file_index: int,
    hdu_indices: Sequence[int],
    *,
    section=None,
) -> _PlannedFile:
    """Open a FITS file and compute byte spans for the stream path."""
    path_s = str(path)
    from .planning import plan_native_files

    native_items = plan_native_files(
        [path_s],
        [int(file_index)],
        hdu_indices,
        1,
        section,
    )
    if len(native_items) != 1:
        raise RuntimeError(
            "native planner returned "
            f"{len(native_items)} files for one requested file"
        )
    return _planned_file_from_native_tuple(native_items[0])


# ---- shared pinned staging (backend-neutral) -------------------------------
#
# Both orchestrators stage the planned byte spans the same way: KvikIO
# preads into pinned host memory, plus a host-side parse of each gzip
# tile's header length (so the decode path can skip its blocking D2H
# header peek). The event orchestrator stages one file per buffer (a
# singleton group); the STF orchestrator stages one decode group per
# buffer. There is exactly one implementation of the read loop and the
# header sizing.


@dataclass
class _StagedGroup:
    """One or more planned files staged into a single pinned host buffer."""

    planned: list[_PlannedFile]
    pinned_mem: object  # keeps the pinned allocation alive
    host_buf: np.ndarray  # uint8 view over pinned_mem
    base_offsets: list[int]  # per-file segment base inside host_buf
    # per-file {hdu_slot: np.ndarray[int64]} gzip header lengths parsed
    # host-side from the staging bytes.
    header_sizes: list[dict]


def _read_file_spans(
    host_buf: np.ndarray,
    planned: _PlannedFile,
    *,
    base_offset: int = 0,
) -> None:
    """Issue all of one file's planned span reads into ``host_buf``.

    Same read path for every orchestrator (`kvikio.CuFile.pread` into
    pinned host memory). Issues every span before waiting: KvikIO
    partitions large spans internally and executes independent spans in
    its own thread pool; the `.get()` waits release the GIL. KvikIO
    parallelism is configured once at pipeline entry — not here, because
    this helper may run on several staging threads concurrently and the
    KvikIO thread pool cannot be resized while reads are in flight.
    """
    import kvikio

    with kvikio.CuFile(planned.path, "r") as f:
        futures = [
            f.pread(
                host_buf[
                    base_offset
                    + span.host_offset : base_offset
                    + span.host_offset
                    + span.nbytes
                ],
                size=span.nbytes,
                file_offset=span.file_offset,
            )
            for span in planned.spans
        ]
        for fut in futures:
            fut.get()


def _parse_hdu_header_sizes(
    planned: _PlannedFile,
    host_buf: np.ndarray,
    base_offset: int = 0,
) -> dict:
    """Parse gzip tile header lengths from one file's staged host bytes."""
    from .nvcomp_batch import _parse_gzip_header_len

    peek_len = 16
    slots: dict = {}
    for slot, hdu in enumerate(planned.hdus):
        if hdu.kind != "comp":
            continue
        tile_offsets = (
            base_offset + hdu.file_host_offset + hdu.heap_rel_offsets
        )
        sizes = np.empty(tile_offsets.size, dtype=np.int64)
        for i, off in enumerate(tile_offsets):
            sizes[i] = _parse_gzip_header_len(
                host_buf[off : off + peek_len].tobytes()
            )
        slots[slot] = sizes
    return slots


def _stage_group(planned_group: list[_PlannedFile]) -> _StagedGroup:
    """Read a group's byte spans into a single pinned staging buffer."""
    import cupy as cp

    base_offsets: list[int] = []
    total = 0
    for item in planned_group:
        base_offsets.append(total)
        total += int(item.total_bytes)

    pinned_mem = cp.cuda.alloc_pinned_memory(max(total, 1))
    host_buf = np.frombuffer(pinned_mem, dtype=np.uint8, count=max(total, 1))

    for item, base in zip(planned_group, base_offsets):
        _read_file_spans(host_buf, item, base_offset=base)

    return _StagedGroup(
        planned=planned_group,
        pinned_mem=pinned_mem,
        host_buf=host_buf,
        base_offsets=base_offsets,
        header_sizes=[
            _parse_hdu_header_sizes(item, host_buf, base)
            for item, base in zip(planned_group, base_offsets)
        ],
    )


class _FilePrefetcher(threading.Thread):
    """Read each file's required bytes into a pinned host buffer.

    Daemon thread — exits with the main process if something hangs.
    """

    def __init__(
        self,
        paths: Sequence[Path],
        hdu_indices: Sequence[int],
        out_queue: queue.Queue,
        *,
        section=None,
    ):
        super().__init__(daemon=True, name="xdr-prefetcher")
        self.paths = [str(p) for p in paths]
        self.hdu_indices = tuple(hdu_indices)
        self.queue = out_queue
        self.section = section
        self.error: BaseException | None = None
        self._stop_event = threading.Event()

    def request_stop(self) -> None:
        """Ask the prefetcher to exit at the next opportunity. Called by the
        consumer when it raises so we don't deadlock on `queue.put`.
        """
        self._stop_event.set()

    # ---- internal planning ------------------------------------------------

    def _plan_file(self, path: str, file_index: int) -> PrefetchedFile:
        """Open the FITS file, plan each requested HDU, and issue I/O into
        a pinned host buffer. Runs entirely on this thread."""
        planned = _plan_file(
            path,
            file_index,
            self.hdu_indices,
            section=self.section,
        )

        # Shared staging path, one file per pinned buffer (singleton group).
        staged = _stage_group([planned])

        return PrefetchedFile(
            path=planned.path,
            file_index=planned.file_index,
            host_buf=staged.host_buf,
            hdus=planned.hdus,
            hdu_header_sizes=staged.header_sizes[0],
        )

    def run(self) -> None:
        try:
            for i, path in enumerate(self.paths):
                if self._stop_event.is_set():
                    break
                item = self._plan_file(path, i)
                # Use timed puts so an abandoned consumer doesn't hang us.
                while not self._stop_event.is_set():
                    try:
                        self.queue.put(item, timeout=0.25)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:
            self.error = e
        finally:
            # Retry until the consumer makes room or asks us to stop.
            while not self._stop_event.is_set():
                try:
                    self.queue.put(_SENTINEL, timeout=0.25)
                    break
                except queue.Full:
                    continue


def _consume_comp_batch(
    entries: list[_CompBatchEntry], stream, keepalive=None
):
    """Decode many compressed HDUs with one batched nvCOMP call.

    Each entry can come from a different FITS file and/or HDU. The compressed
    byte spans are concatenated into one device buffer, all tile metadata is
    concatenated, nvCOMP inflates the entire group in one call, and then each
    HDU's decompressed tile range is postprocessed/scattered into its own
    output array.
    """
    if not entries:
        return

    import cupy as cp

    from .reader import GpuCompImageReader

    device_backed = all(
        isinstance(e.file_host_buf, cp.ndarray) for e in entries
    )
    shared_device_buf = entries[0].file_host_buf if device_backed else None
    if device_backed and any(
        e.file_host_buf is not shared_device_buf for e in entries
    ):
        device_backed = False

    if device_backed:
        d_concat = shared_device_buf
    else:
        total_comp_bytes = sum(
            int(e.plan_item.heap_span_len) for e in entries
        )
        d_concat = cp.empty(total_comp_bytes, dtype=cp.uint8)
    if keepalive is not None:
        keepalive.append(d_concat)

    rel_offsets_parts = []
    lengths_parts = []
    out_bytes_parts = []
    postprocess_ranges = []
    header_sizes_parts = (
        [] if all(e.header_sizes is not None for e in entries) else None
    )

    comp_cursor = 0
    tile_cursor = 0
    decoded_cursor = 0

    with stream or cp.cuda.Stream.null:
        for entry in entries:
            plan_item = entry.plan_item
            plan = plan_item.plan
            buf_start = int(entry.file_buffer_offset) + int(
                plan_item.file_host_offset
            )
            if device_backed:
                comp_base = buf_start
            else:
                host_slice = entry.file_host_buf[
                    buf_start : buf_start + plan_item.heap_span_len
                ]
                target = d_concat[
                    comp_cursor : comp_cursor + plan_item.heap_span_len
                ]
                if isinstance(host_slice, cp.ndarray):
                    target[...] = host_slice
                else:
                    target.set(host_slice)
                comp_base = comp_cursor

            tile_count = int(plan["sel_lengths"].size)
            decoded_nbytes = int(np.asarray(plan["out_bytes"]).sum())

            rel_offsets_parts.append(plan_item.heap_rel_offsets + comp_base)
            lengths_parts.append(plan["sel_lengths"])
            out_bytes_parts.append(plan["out_bytes"])
            if header_sizes_parts is not None:
                header_sizes_parts.append(entry.header_sizes)
            postprocess_ranges.append(
                (
                    entry,
                    tile_cursor,
                    tile_cursor + tile_count,
                    decoded_cursor,
                    decoded_cursor + decoded_nbytes,
                )
            )

            if not device_backed:
                comp_cursor += int(plan_item.heap_span_len)
            tile_cursor += tile_count
            decoded_cursor += decoded_nbytes

        rel_offsets = np.concatenate(rel_offsets_parts)
        lengths = np.concatenate(lengths_parts)
        out_bytes = np.concatenate(out_bytes_parts)
        header_sizes = (
            np.concatenate(header_sizes_parts)
            if header_sizes_parts is not None
            else None
        )

        d_pixels, tile_byte_offsets_np = (
            GpuCompImageReader.inflate_device_heap(
                d_concat,
                rel_offsets,
                lengths=lengths,
                out_bytes=out_bytes,
                stream=stream,
                keepalive=keepalive,
                header_sizes=header_sizes,
            )
        )
        if keepalive is not None:
            keepalive.append(d_pixels)

        for (
            entry,
            tile_start,
            tile_end,
            decoded_start,
            decoded_end,
        ) in postprocess_ranges:
            local_tile_offsets = (
                tile_byte_offsets_np[tile_start:tile_end] - decoded_start
            )
            GpuCompImageReader.postprocess_decoded_tiles(
                d_pixels[decoded_start:decoded_end],
                local_tile_offsets,
                entry.plan_item.plan,
                out=entry.out,
                stream=stream,
                keepalive=keepalive,
            )


def _consume_image(
    plan_item: _HduPlan,
    file_host_buf,
    out,
    stream,
    keepalive=None,
    file_buffer_offset: int = 0,
):
    """Stage uncompressed pixel bytes to device, then byteswap + scale."""
    import cupy as cp

    from .kernels import apply_bzero_bscale, byteswap_inplace

    native_dtype = cp.dtype(plan_item.image_dtype_char)
    requested_out = out
    if out is None or out.dtype != native_dtype:
        out = cp.empty(plan_item.image_shape, dtype=native_dtype)
        if keepalive is not None:
            keepalive.append(out)
    with stream or cp.cuda.Stream.null:
        if not plan_item.direct_output:
            start = int(file_buffer_offset) + int(plan_item.file_host_offset)
            host_slice = file_host_buf[
                start : start + plan_item.heap_span_len
            ]
            out_bytes = out.view(cp.uint8).ravel()
            if isinstance(host_slice, cp.ndarray):
                out_bytes[...] = host_slice
            else:
                out_bytes.set(host_slice)
        if plan_item.image_itemsize > 1:
            byteswap_inplace(out, plan_item.image_itemsize)
        if plan_item.image_bzero != 0.0 or plan_item.image_bscale != 1.0:
            if out.dtype.kind in ("i", "u"):
                out = out.astype(
                    cp.float32
                    if plan_item.image_itemsize <= 4
                    else cp.float64
                )
                if keepalive is not None:
                    keepalive.append(out)
            apply_bzero_bscale(
                out, plan_item.image_bzero, plan_item.image_bscale
            )
        if requested_out is not None and out is not requested_out:
            requested_out[...] = out
            out = requested_out
    return out


def _consume_prefetched_group(
    items: list[PrefetchedFile], outs: list, stream, keepalive=None
):
    """Consume prefetched files, batching compressed HDUs together."""
    comp_entries: list[_CompBatchEntry] = []

    for item in items:
        for slot, plan_item in enumerate(item.hdus):
            target = outs[slot][item.file_index]
            if plan_item.kind == "comp":
                comp_entries.append(
                    _CompBatchEntry(
                        plan_item=plan_item,
                        file_host_buf=item.host_buf,
                        out=target,
                        file_buffer_offset=item.buffer_base_offset,
                        header_sizes=(item.hdu_header_sizes or {}).get(slot),
                    )
                )
            elif plan_item.kind == "image":
                result = _consume_image(
                    plan_item,
                    item.host_buf,
                    target,
                    stream,
                    keepalive=keepalive,
                    file_buffer_offset=item.buffer_base_offset,
                )
                if result is not target:
                    target[...] = result
            else:
                raise AssertionError(f"unknown kind {plan_item.kind!r}")

    _consume_comp_batch(comp_entries, stream, keepalive=keepalive)


def _native_file_plans(
    planned_files: Sequence[_PlannedFile],
) -> list[tuple]:
    """Convert staged Python file plans to compact C++ tuples."""
    return [
        (
            item.path,
            item.file_index,
            item.total_bytes,
            [
                (span.file_offset, span.nbytes, span.host_offset)
                for span in item.spans
            ],
        )
        for item in planned_files
    ]


def _native_file_plans_with_direct_outputs(
    planned_files: Sequence[_PlannedFile],
    outs: Sequence,
) -> tuple[list[_PlannedFile], list[tuple]]:
    """Build native file plans with direct ImageHDU output reads.

    Compressed HDU spans are compacted into the native scratch buffer.
    ImageHDU spans are submitted as direct GDS reads into the caller-visible
    output slice.
    """
    converted: list[_PlannedFile] = []
    native_plans: list[tuple] = []

    for item in planned_files:
        staged_hdus: list[_HduPlan] = []
        staged_spans: list[_ReadSpan] = []
        direct_spans: list[tuple[int, int, int]] = []
        staged_cursor = 0

        for slot, hdu in enumerate(item.hdus):
            if hdu.kind == "image":
                target = outs[slot][item.file_index]
                if target.dtype == np.dtype(hdu.image_dtype_char):
                    if not target.flags.c_contiguous:
                        raise ValueError(
                            "native direct ImageHDU output slice must be "
                            "C-contiguous"
                        )
                    direct_spans.append(
                        (
                            int(hdu.heap_span_start),
                            int(hdu.heap_span_len),
                            int(target.data.ptr),
                        )
                    )
                    staged_hdus.append(
                        replace(hdu, file_host_offset=0, direct_output=True)
                    )
                    continue

            hdu_start = int(hdu.file_host_offset)
            hdu_end = hdu_start + int(hdu.heap_span_len)
            new_base = staged_cursor
            for span in item.spans:
                span_start = int(span.host_offset)
                if hdu_start <= span_start < hdu_end:
                    staged_spans.append(
                        _ReadSpan(
                            int(span.file_offset),
                            int(span.nbytes),
                            new_base + (span_start - hdu_start),
                        )
                    )
            staged_hdus.append(
                replace(
                    hdu,
                    file_host_offset=new_base,
                    direct_output=False,
                )
            )
            staged_cursor += int(hdu.heap_span_len)

        staged_file = replace(
            item,
            hdus=staged_hdus,
            spans=staged_spans,
            total_bytes=staged_cursor,
        )
        converted.append(staged_file)
        native_plans.append(
            (
                staged_file.path,
                staged_file.file_index,
                staged_file.total_bytes,
                [
                    (span.file_offset, span.nbytes, span.host_offset)
                    for span in staged_file.spans
                ],
                direct_spans,
            )
        )

    return converted, native_plans


def _planned_file_from_native_tuple(item) -> _PlannedFile:
    """Convert native planner tuples to local dataclasses."""
    path, file_index, native_hdus, native_spans, total_bytes = item
    spans = [
        _ReadSpan(int(file_offset), int(nbytes), int(host_offset))
        for file_offset, nbytes, host_offset in native_spans
    ]

    hdus: list[_HduPlan] = []
    for hdu_item in native_hdus:
        (
            hdu_index,
            kind,
            plan,
            heap_rel_offsets,
            heap_span_start,
            heap_span_len,
            image_shape,
            image_dtype_char,
            image_itemsize,
            image_bzero,
            image_bscale,
            file_host_offset,
        ) = hdu_item

        if plan is not None:
            plan = dict(plan)
            for key, dtype in (
                ("tile_idx", np.int64),
                ("sel_abs_offsets", np.int64),
                ("sel_lengths", np.int64),
                ("origins_r", np.int32),
                ("origins_c", np.int32),
                ("heights", np.int32),
                ("widths", np.int32),
                ("out_bytes", np.int64),
                ("src_off_r", np.int32),
                ("src_off_c", np.int32),
                ("tile_full_w", np.int32),
            ):
                plan[key] = np.asarray(plan[key], dtype=dtype)
            if plan.get("quantized", False):
                plan["sel_zscale"] = np.asarray(
                    plan["sel_zscale"], dtype=np.float64
                )
                plan["sel_zzero"] = np.asarray(
                    plan["sel_zzero"], dtype=np.float64
                )
            heap_rel = np.asarray(heap_rel_offsets, dtype=np.int64)
            image_shape_tuple = None
            image_dtype = None
        else:
            heap_rel = None
            image_shape_tuple = tuple(int(v) for v in image_shape)
            image_dtype = str(image_dtype_char)

        hdus.append(
            _HduPlan(
                hdu_index=int(hdu_index),
                kind=str(kind),
                plan=plan,
                heap_rel_offsets=heap_rel,
                heap_span_start=int(heap_span_start),
                heap_span_len=int(heap_span_len),
                image_shape=image_shape_tuple,
                image_dtype_char=image_dtype,
                image_itemsize=int(image_itemsize),
                image_bzero=float(image_bzero),
                image_bscale=float(image_bscale),
                file_host_offset=int(file_host_offset),
            )
        )

    return _PlannedFile(
        path=str(path),
        file_index=int(file_index),
        hdus=hdus,
        spans=spans,
        total_bytes=int(total_bytes),
    )


def _native_batch_builder_class(native_batcher):
    """Resolve the optional native batcher class according to API policy."""
    if native_batcher is False:
        return None
    if native_batcher is not True and native_batcher != "auto":
        raise ValueError("native_batcher must be 'auto', True, or False")

    from .mock_storage import storage_cache

    if storage_cache.active():
        if native_batcher is True:
            raise RuntimeError(
                "native_batcher=True is not supported while mock_storage "
                "is active; "
                "use native_batcher=False for mock-storage benchmarks."
            )
        return None

    from .nvcomp_batch import get_native_batch_builder

    return get_native_batch_builder(required=(native_batcher is True))


def _native_batch_components(native_batcher):
    NativeBatchBuilder = _native_batch_builder_class(native_batcher)
    if NativeBatchBuilder is None:
        return None, None

    from .planning import plan_native_files

    return (
        NativeBatchBuilder,
        plan_native_files,
    )


def _submit_prefetched_group(
    items: list[PrefetchedFile],
    outs: list,
    *,
    stream,
    owner,
) -> _GpuBatchHandle:
    """Queue GPU work for a ready batch and return a lifetime handle."""
    import cupy as cp

    use_stream = stream or cp.cuda.Stream.null
    keepalive = [owner]
    try:
        with use_stream:
            _consume_prefetched_group(
                items, outs, stream, keepalive=keepalive
            )
            event = cp.cuda.Event()
            event.record(use_stream)
    except Exception:
        try:
            use_stream.synchronize()
        except Exception:
            pass
        raise
    return _GpuBatchHandle(event=event, keepalive=keepalive)


def _release_completed_gpu_batches(
    in_flight: deque[_GpuBatchHandle],
) -> None:
    """Drop completed batch lifetime handles without synchronizing."""
    while in_flight:
        try:
            done = bool(in_flight[0].event.query())
        except Exception:
            done = False
        if not done:
            break
        in_flight.popleft()


def _wait_for_oldest_gpu_batch(
    in_flight: deque[_GpuBatchHandle],
) -> None:
    """Bound queued GPU work by waiting for one batch."""
    if not in_flight:
        return
    in_flight[0].event.synchronize()
    in_flight.popleft()


def _wait_for_all_gpu_batches(
    in_flight: deque[_GpuBatchHandle],
) -> None:
    while in_flight:
        _wait_for_oldest_gpu_batch(in_flight)


class _NativeBatchPlanner(threading.Thread):
    """Plans FITS byte spans and submits batches to native builders."""

    def __init__(
        self,
        paths: Sequence[Path],
        hdu_indices: Sequence[int],
        builder,
        native_plan_files,
        *,
        decode_batch_files: int,
        native_plan_threads: int,
        section=None,
        outs=None,
    ):
        super().__init__(daemon=True, name="xdr-native-planner")
        self.paths = list(paths)
        self.hdu_indices = tuple(hdu_indices)
        self.builder = builder
        self.native_plan_files = native_plan_files
        self.decode_batch_files = int(decode_batch_files)
        self.native_plan_threads = int(native_plan_threads)
        self.section = section
        self.outs = outs
        self.direct_image_output = outs is not None and section is None
        self.planned_by_index: dict[int, _PlannedFile] = {}
        self.error: BaseException | None = None
        self._stop_event = threading.Event()

    def request_stop(self) -> None:
        self._stop_event.set()

    def _plan_one_file(self, file_index: int) -> _PlannedFile:
        with _nvtx_range("fits.stream.plan_native_file"):
            return _plan_file(
                self.paths[file_index],
                file_index,
                self.hdu_indices,
                section=self.section,
            )

    def _plan_group(
        self,
        start: int,
        end: int,
        executor: ThreadPoolExecutor,
    ) -> list[_PlannedFile]:
        file_indices = list(range(start, end))
        futures = {
            file_index: executor.submit(self._plan_one_file, file_index)
            for file_index in file_indices
        }
        group = []
        for file_index in file_indices:
            if self._stop_event.is_set():
                break
            planned = futures[file_index].result()
            self.planned_by_index[file_index] = planned
            group.append(planned)
        return group

    def _plan_group_native(self, start: int, end: int) -> list[_PlannedFile]:
        file_indices = list(range(start, end))
        native_items = self.native_plan_files(
            [str(self.paths[file_index]) for file_index in file_indices],
            file_indices,
            self.hdu_indices,
            self.native_plan_threads,
            self.section,
        )
        group = []
        for native_item in native_items:
            if self._stop_event.is_set():
                break
            planned = _planned_file_from_native_tuple(native_item)
            self.planned_by_index[planned.file_index] = planned
            group.append(planned)
        return group

    def run(self) -> None:
        batch_id = 0
        cursor = 0
        try:
            if self.native_plan_files is not None:
                plan_window_files = max(
                    self.decode_batch_files, self.native_plan_threads
                )
                while (
                    cursor < len(self.paths) and not self._stop_event.is_set()
                ):
                    with _nvtx_range("fits.stream.plan_native_batch"):
                        end = min(
                            cursor + plan_window_files,
                            len(self.paths),
                        )
                        planned_window = self._plan_group_native(cursor, end)
                        if not planned_window:
                            break
                    window_cursor = 0
                    while (
                        window_cursor < len(planned_window)
                        and not self._stop_event.is_set()
                    ):
                        group = planned_window[
                            window_cursor : window_cursor
                            + self.decode_batch_files
                        ]
                        if self.direct_image_output:
                            group, native_plans = (
                                _native_file_plans_with_direct_outputs(
                                    group, self.outs
                                )
                            )
                            for planned in group:
                                self.planned_by_index[planned.file_index] = (
                                    planned
                                )
                        else:
                            native_plans = _native_file_plans(group)
                        self.builder.submit_batch(batch_id, native_plans)
                        batch_id += 1
                        window_cursor += self.decode_batch_files
                    cursor = end
            else:
                max_workers = min(
                    self.native_plan_threads, max(1, len(self.paths))
                )
                with ThreadPoolExecutor(
                    max_workers=max_workers,
                    thread_name_prefix="xdr-native-plan",
                ) as executor:
                    while (
                        cursor < len(self.paths)
                        and not self._stop_event.is_set()
                    ):
                        with _nvtx_range("fits.stream.plan_native_batch"):
                            end = min(
                                cursor + self.decode_batch_files,
                                len(self.paths),
                            )
                            group = self._plan_group(cursor, end, executor)
                            if not group:
                                break
                            if self.direct_image_output:
                                group, native_plans = (
                                    _native_file_plans_with_direct_outputs(
                                        group, self.outs
                                    )
                                )
                                for planned in group:
                                    self.planned_by_index[
                                        planned.file_index
                                    ] = planned
                            else:
                                native_plans = _native_file_plans(group)
                            self.builder.submit_batch(batch_id, native_plans)
                        batch_id += 1
                        cursor = end
            if not self._stop_event.is_set():
                self.builder.close_input()
        except BaseException as exc:
            self.error = exc
            try:
                self.builder.request_stop()
            except Exception:
                pass


def _consume_native_batches(
    paths: Sequence[Path],
    hdu_indices: Sequence[int],
    outs: list,
    *,
    decode_batch_files: int,
    batch_queue_depth: int,
    native_read_threads: int,
    native_plan_threads: int,
    section,
    stream,
    NativeBatchBuilder,
    native_plan_files,
):
    """Consume device batches built by the C++ KvikIO worker pool."""
    import cupy as cp

    device_id = int(cp.cuda.Device().id)
    builder = NativeBatchBuilder(
        int(decode_batch_files),
        int(batch_queue_depth),
        int(native_read_threads),
        device_id,
    )
    planner = _NativeBatchPlanner(
        paths,
        hdu_indices,
        builder,
        native_plan_files,
        decode_batch_files=decode_batch_files,
        native_plan_threads=native_plan_threads,
        section=section,
        outs=outs,
    )
    in_flight: deque[_GpuBatchHandle] = deque()
    max_in_flight = max(1, int(batch_queue_depth))
    planner.start()
    try:
        while True:
            _release_completed_gpu_batches(in_flight)
            with _nvtx_range("fits.stream.wait_native_batch"):
                native_batch = builder.next_batch()
            if native_batch is None:
                break

            batch_owner, device_ptr, device_nbytes, native_files = (
                native_batch
            )
            device_nbytes = int(device_nbytes)
            if device_nbytes > 0:
                mem = cp.cuda.UnownedMemory(
                    int(device_ptr), device_nbytes, batch_owner
                )
                device_buf = cp.ndarray(
                    (device_nbytes,),
                    dtype=cp.uint8,
                    memptr=cp.cuda.MemoryPointer(mem, 0),
                )
            else:
                device_buf = cp.empty(0, dtype=cp.uint8)

            items: list[PrefetchedFile] = []
            for file_index, device_offset in native_files:
                planned = planner.planned_by_index[int(file_index)]
                items.append(
                    PrefetchedFile(
                        path=planned.path,
                        file_index=planned.file_index,
                        host_buf=device_buf,
                        hdus=planned.hdus,
                        buffer_base_offset=int(device_offset),
                    )
                )

            with _nvtx_range("fits.stream.gpu_submit_batch"):
                in_flight.append(
                    _submit_prefetched_group(
                        items,
                        outs,
                        stream=stream,
                        owner=native_batch,
                    )
                )
            _release_completed_gpu_batches(in_flight)
            if len(in_flight) > max_in_flight:
                with _nvtx_range("fits.stream.release_completed_batches"):
                    _wait_for_oldest_gpu_batch(in_flight)
        planner.join()
        if planner.error is not None:
            raise planner.error
    finally:
        try:
            with _nvtx_range("fits.stream.final_gpu_sync"):
                _wait_for_all_gpu_batches(in_flight)
        finally:
            planner.request_stop()
            builder.request_stop()
            planner.join()


# ---- orchestration seam -----------------------------------------------------
#
# Planning and staging above are backend-neutral; everything below the
# seam decides *how* staged bytes move through the batched decode and how
# lifetime/completion are tracked. `_make_orchestrator` resolves one of
# two implementations per call.


class _EventOrchestrator:
    """The hand-rolled orchestration (default).

    Owns both front-ends of the existing event/queue machinery:

    - native C++ KvikIO batch builder when it is available — whole file
      batches are read into device memory by a C++ worker pool while the
      consumer decodes, bounded by an event-polled in-flight deque
      (``batch_queue_depth``);
    - otherwise a Python `_FilePrefetcher` daemon thread stages files
      into pinned buffers and feeds a bounded queue (back-pressure =
      ``prefetch_depth``); the consumer groups files into decode batches
      and completion is the pipeline stream's final synchronize.
    """

    def __init__(self, NativeBatchBuilder, native_plan_files):
        self._NativeBatchBuilder = NativeBatchBuilder
        self._native_plan_files = native_plan_files

    def run(
        self,
        paths: Sequence[Path],
        hdu_indices: Sequence[int],
        outs: list,
        *,
        prefetch_depth: int,
        decode_batch_files: int,
        batch_queue_depth: int,
        native_read_threads: int,
        native_plan_threads: int,
        section,
        stream,
    ) -> None:
        if self._NativeBatchBuilder is not None:
            _consume_native_batches(
                paths,
                hdu_indices,
                outs,
                decode_batch_files=decode_batch_files,
                batch_queue_depth=batch_queue_depth,
                native_read_threads=native_read_threads,
                native_plan_threads=native_plan_threads,
                section=section,
                stream=stream,
                NativeBatchBuilder=self._NativeBatchBuilder,
                native_plan_files=self._native_plan_files,
            )
            return

        n_files = len(paths)

        # Kick off the prefetcher.
        q: queue.Queue = queue.Queue(maxsize=prefetch_depth)
        prefetcher = _FilePrefetcher(paths, hdu_indices, q, section=section)
        prefetcher.start()

        # In-flight GPU batch lifetime handles. Historically the Python
        # lane needed none of this: the decode's D2H gzip-header peek was
        # an implicit per-batch synchronization, so each group's pinned
        # staging buffer had always been fully copied H2D by the time the
        # group was dropped. With header sizes precomputed host-side the
        # decode is sync-free, so the pinned buffers must be kept alive
        # (and bounded) with the same event-tracked handles the native
        # lane uses — otherwise the pinned pool can hand a buffer back to
        # the producer thread while its H2D copy is still in flight.
        in_flight: deque[_GpuBatchHandle] = deque()
        max_in_flight = max(1, int(batch_queue_depth))

        def _submit(group: list[PrefetchedFile]) -> None:
            in_flight.append(
                _submit_prefetched_group(
                    group, outs, stream=stream, owner=group
                )
            )
            _release_completed_gpu_batches(in_flight)
            if len(in_flight) > max_in_flight:
                _wait_for_oldest_gpu_batch(in_flight)

        # Consumer loop.
        try:
            received = 0
            group: list[PrefetchedFile] = []
            while received < n_files:
                try:
                    item = q.get(timeout=0.25)
                except queue.Empty:
                    if not prefetcher.is_alive():
                        break
                    continue
                if item is _SENTINEL:
                    # Prefetcher finished early (either done or errored).
                    break
                assert isinstance(item, PrefetchedFile)
                group.append(item)
                received += 1
                if len(group) >= decode_batch_files:
                    _submit(group)
                    group = []

            if group and prefetcher.error is None:
                _submit(group)
        finally:
            try:
                _wait_for_all_gpu_batches(in_flight)
            finally:
                # Signal the prefetcher to stop and drain any remaining
                # items so a crashed consumer doesn't deadlock on a full
                # queue.
                prefetcher.request_stop()
                try:
                    while True:
                        q.get_nowait()
                except queue.Empty:
                    pass
                prefetcher.join()

        if prefetcher.error is not None:
            raise prefetcher.error


class _StfOrchestrator:
    """CUDASTF-backed orchestration (opt-in via ``native_batcher="stf"``).

    Replaces the hand-rolled producer/consumer machinery (event polling,
    lifetime deques, back-pressure queues) with `cuda.stf` dependency
    tracking:

    - A small host thread pool fills one pinned staging buffer per decode
      group via the shared staging path (`_stage_group` — host-side by
      design, CFITSIO/KvikIO reads are not GPU work).
    - Each group's staging buffer is adopted as an STF ``logical_data``;
      the H2D transfer is issued by STF when the decode task declares a
      ``read()`` dependency on it, stream-ordered on the task's stream.
    - Output slices are adopted zero-copy via ``__cuda_array_interface__``
      and declared ``rw()``, so group decode tasks are independent in the
      DAG and STF may overlap them on its stream pool.
    - Buffer lifetime and completion are owned by the STF runtime;
      ``ctx.finalize()`` replaces the manual event/deque dance.

    Requires the ``cuda-stf`` Python package (imported lazily, in the
    factory, so it stays an optional dependency).
    """

    def __init__(self, stf_module):
        self._stf = stf_module

    def run(
        self,
        paths: Sequence[Path],
        hdu_indices: Sequence[int],
        outs: list,
        *,
        prefetch_depth: int,
        decode_batch_files: int,
        batch_queue_depth: int,
        native_read_threads: int,
        native_plan_threads: int,
        section,
        stream,
    ) -> None:
        import cupy as cp

        stf = self._stf

        from .planning import plan_native_files

        # Plan every file up front with the threaded native planner (same
        # planner the other rungs use).
        native_items = plan_native_files(
            [str(p) for p in paths],
            list(range(len(paths))),
            hdu_indices,
            int(native_plan_threads),
            section,
        )
        planned = [
            _planned_file_from_native_tuple(item) for item in native_items
        ]

        groups = [
            planned[i : i + int(decode_batch_files)]
            for i in range(0, len(planned), int(decode_batch_files))
        ]

        ctx = stf.context()
        device = stf.data_place.device(int(cp.cuda.Device().id))

        # Adopt output slices zero-copy (CAI). Slices are disjoint views of
        # the stacked output arrays, one logical_data per (HDU slot, file).
        out_lds = {
            (slot, file_index): ctx.logical_data(
                outs[slot][file_index],
                device,
                name=f"out[{slot}][{file_index}]",
            )
            for slot in range(len(outs))
            for file_index in range(len(paths))
        }

        # keepalive for pooled/temporary device buffers created inside
        # tasks; released after finalize() has synchronized task streams.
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
                    for item in staged.planned:
                        for slot in range(len(outs)):
                            deps.append(
                                out_lds[(slot, item.file_index)].rw(device)
                            )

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


def _make_orchestrator(native_batcher):
    """Resolve the orchestration implementation for one call.

    ``"stf"`` selects the CUDASTF-backed orchestrator (raises a
    RuntimeError if the optional ``cuda-stf`` package is missing); every
    other accepted value resolves the existing event/queue machinery,
    with the native C++ batch builder according to the ladder policy.
    """
    if native_batcher == "stf":
        try:
            import cuda.stf._experimental as stf
        except ImportError as exc:  # pragma: no cover - env dependent
            raise RuntimeError(
                "native_batcher='stf' requires the cuda-stf Python "
                "package (cuda.stf._experimental)"
            ) from exc
        return _StfOrchestrator(stf)
    return _EventOrchestrator(*_native_batch_components(native_batcher))


def batch_to_device_stream(
    paths: Sequence[str | Path],
    hdu_indices: Iterable[int] = (1,),
    *,
    out=None,
    prefetch_depth: int = 2,
    decode_batch_files: int = 1,
    batch_queue_depth: int = 2,
    native_read_threads: int | None = None,
    native_plan_threads: int | None = None,
    native_batcher: str | bool = "auto",
    section=None,
    stream=None,
):
    """Pipelined version of `batch_to_device` — prefetches files while the
    GPU decodes the previous one.

    Parameters
    ----------
    paths
        FITS file paths to load.
    hdu_indices
        HDU indices to load from each file (must be the same per file).
    prefetch_depth
        Maximum number of files held in the pinned-host queue. 1 is
        effectively sequential; 2 means "read N+1 while decoding N"; higher
        values give the prefetcher room to run ahead when I/O is bursty.
    decode_batch_files
        Maximum number of prefetched files whose compressed tiles are grouped
        into one `gpu_gzip_decompress_batch` call. 1 batches all selected
        compressed HDUs from one file; higher values batch across files.
    batch_queue_depth
        Maximum number of completed native file batches to keep in device
        memory. With the native batcher, 2 means "build batch N+1 while batch
        N is staging/decoding." The Python fallback path uses it to bound
        its in-flight GPU decode batches (and thus live pinned staging
        buffers).
    native_read_threads
        Number of native worker threads used for KvikIO reads into the native
        device batch buffer when the native batcher is enabled. None uses all
        CPU cores available to this process.
    native_plan_threads
        Number of native CFITSIO planner threads used to parse FITS headers
        and build native read plans when the rebuilt extension is available.
        None uses all CPU cores available to this process.
    native_batcher
        "auto" uses the C++ KvikIO batch builder when available and falls back
        to the Python prefetcher otherwise. True requires the native builder.
        False always uses the Python prefetcher. "stf" selects the
        experimental CUDASTF-backed orchestrator (requires the cuda-stf
        package; see `_StfOrchestrator`).
    section
        Optional 2D ROI applied uniformly to CompImageHDUs.
    stream
        Optional CuPy stream for the consumer side. Defaults to the
        dedicated xdr stream (see ``gds.get_xdr_stream``), which is
        synchronized before this function returns.
    out
        Optional preallocated output array, or one array per HDU index. Each
        array must have shape ``(len(paths), ...)``, the expected dtype, and
        be C-contiguous.

    Returns
    -------
    One cupy.ndarray per HDU index, stacked along a new leading axis of
    length ``len(paths)``.
    """

    hdu_indices = tuple(int(i) for i in hdu_indices)
    paths = [Path(p) for p in paths]
    n_files = len(paths)
    if n_files == 0:
        raise ValueError("paths is empty")
    if prefetch_depth < 1:
        raise ValueError("prefetch_depth must be >= 1")
    if decode_batch_files < 1:
        raise ValueError("decode_batch_files must be >= 1")
    if batch_queue_depth < 1:
        raise ValueError("batch_queue_depth must be >= 1")
    if native_read_threads is None:
        native_read_threads = available_cpu_cores()
    if native_read_threads < 1:
        raise ValueError("native_read_threads must be >= 1")
    if native_plan_threads is None:
        native_plan_threads = available_cpu_cores()
    if native_plan_threads < 1:
        raise ValueError("native_plan_threads must be >= 1")
    if (
        native_batcher is not True
        and native_batcher is not False
        and native_batcher not in ("auto", "stf")
    ):
        raise ValueError(
            "native_batcher must be 'auto', 'stf', True, or False"
        )
    configure_kvikio_parallelism()
    orchestrator = _make_orchestrator(native_batcher)

    # stf-port spike, lane 0: run the whole pipeline on a dedicated
    # non-null stream instead of the null stream when the caller does not
    # provide one. Order it after the caller's current stream on entry and
    # synchronize it before returning, so caller-visible semantics are
    # unchanged while the pipeline itself is null-stream-free.
    owned_stream = None
    if stream is None:
        import cupy as cp

        from .gds import get_xdr_stream

        stream = get_xdr_stream()
        owned_stream = stream
        entry_event = cp.cuda.Event(block=False, disable_timing=True)
        entry_event.record(cp.cuda.get_current_stream())
        stream.wait_event(entry_event)

    specs = _probe_output_specs(paths[0], hdu_indices, section=section)
    outs = _prepare_output_arrays(out, specs, n_files)

    orchestrator.run(
        paths,
        hdu_indices,
        outs,
        prefetch_depth=prefetch_depth,
        decode_batch_files=decode_batch_files,
        batch_queue_depth=batch_queue_depth,
        native_read_threads=native_read_threads,
        native_plan_threads=native_plan_threads,
        section=section,
        stream=stream,
    )

    if owned_stream is not None:
        owned_stream.synchronize()
    return tuple(outs)
