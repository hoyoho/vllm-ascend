# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""ctypes bridge to the A3 HiSparse host Resolve.

Enabled with `--additional-config '{"hisparse_config": {"host_resolve": true}}'`:
decode Resolve then runs on the CPU and is enqueued as
`D2H -> aclrtLaunchHostFunc -> H2D` on the caller's ACL stream, so it is
captured into the decode graph.  Prefill and oversized inputs stay on the
native device resolver.

The library is `libhisparse_host.so`, built by CMake from
`csrc/hisparse_host/host_resolver.cpp` and installed next to this package.
It reproduces the device operator's tensors bit-for-bit.  `stats` (a
diagnostic accumulator) is only maintained on the non-graph path.
"""

from __future__ import annotations

import contextlib
import ctypes
import weakref
from pathlib import Path

import torch
from vllm.logger import logger

from vllm_ascend.hisparse.host_threads import resolve_threads

_LIB_PATH = Path(__file__).resolve().parents[1] / "libhisparse_host.so"
try:
    _LIB = ctypes.CDLL(str(_LIB_PATH))
except OSError as exc:  # pragma: no cover - packaging/build problem
    raise RuntimeError(
        f"HiSparse host resolver library is missing ({_LIB_PATH}); it is built by CMake "
        "for Atlas A3 and shipped inside the vllm_ascend package"
    ) from exc
# State epoch for the host-owned slot inverse (see host_resolver.cpp).  The
# resolver caches host -> slot across calls, so it must be told whenever
# `device_global_indices` / `lru_slots` are written by anyone else: the device
# resolver, the recycled-slot invalidator, or a buffer (re)allocation.
# 0 means "do not trust the cache" and is always correct.
_STATE_EPOCH = 1

_THREAD_OVERRIDE: int | None = None


def _thread_override() -> int:
    """`hisparse_config.host_resolve_threads`; 0 means auto."""
    global _THREAD_OVERRIDE
    if _THREAD_OVERRIDE is None:
        from vllm_ascend.ascend_config import get_ascend_config

        try:
            _THREAD_OVERRIDE = int(get_ascend_config().hisparse_config.host_resolve_threads)
        except RuntimeError:
            return 0
    return _THREAD_OVERRIDE


def host_state_invalidate() -> None:
    """Invalidate the host resolver's cached slot inverse.

    Call this after anything other than the host resolver writes
    `device_global_indices` or `lru_slots`.  It is cheap (one store per live
    geometry) and only costs the next call its cache rebuild.
    """
    global _STATE_EPOCH
    _STATE_EPOCH += 1
    for states in _GRAPH_STATES.values():
        for state in states.values():
            state.state_epoch.fill_(_STATE_EPOCH)


def host_state_publish(workspace, arguments) -> None:
    """Push the host-authoritative `dgi`/`lru` to the device.

    Steady-state steps do not copy them: the host resolver owns both while this
    path is live. Call this before a fallback to the device resolver, which
    reads them. Nothing else on the device may read them in between.
    """
    states = _GRAPH_STATES.get(workspace)
    if not states:
        return
    dgi = arguments["device_global_indices"]
    lru = arguments["lru_slots"]
    n_states, hot = int(dgi.shape[0]), int(lru.shape[1])
    published: set[int] = set()
    synced = False
    for state in states.values():
        if state.synced and state.n_states == n_states and state.hot == hot:
            # `dgi`/`lru` are shared by every geometry of the same state shape.
            if state.dgi.data_ptr() in published:
                continue
            if not synced:
                # Drain any queued host_enqueue_cb before flushing lazy DLL LRU.
                torch.npu.current_stream().synchronize()
                synced = True
            _LIB.hisparse_host_flush_lru(_ptr(state.dgi), _ptr(state.lru), n_states, hot)
            published.add(state.dgi.data_ptr())
            dgi.copy_(state.dgi, non_blocking=False)
            lru.copy_(state.lru, non_blocking=False)


def host_state_resync(workspace, arguments) -> None:
    """Re-seed the host-authoritative state after the device resolver ran.

    The device resolver rewrites `device_global_indices` and `lru_slots`, so
    both the pinned copies and the cached slot inverse go stale. The copies are
    enqueued on the caller's stream, i.e. after the kernel that produced them.
    """
    states = _GRAPH_STATES.get(workspace)
    if states:
        dgi = arguments["device_global_indices"]
        lru = arguments["lru_slots"]
        n_states, hot = int(dgi.shape[0]), int(lru.shape[1])
        resynced: set[int] = set()
        for state in states.values():
            if state.n_states == n_states and state.hot == hot:
                if state.dgi.data_ptr() not in resynced:
                    resynced.add(state.dgi.data_ptr())
                    state.dgi.copy_(dgi)
                    state.lru.copy_(lru)
                state.synced = True
    host_state_invalidate()


def host_state_resync_tables(tables) -> None:
    """Re-read device-side `dgi` tables into the pinned copies.

    For paths that write `device_global_indices` outside the resolver, such as
    the recycled-slot invalidator.  Bumping the epoch alone is not enough now
    that the host is the authority: the next call would rebuild its inverse from
    a stale pinned copy.
    """
    stream_synced = False
    for tags in tables:
        n_states, hot = int(tags.shape[0]), int(tags.shape[1])
        resynced: set[int] = set()
        for states in _GRAPH_STATES.values():
            for state in states.values():
                if state.n_states == n_states and state.hot == hot:
                    if state.dgi.data_ptr() not in resynced:
                        if not stream_synced:
                            torch.npu.current_stream().synchronize()
                            stream_synced = True
                        if state.synced:
                            _LIB.hisparse_host_flush_lru(_ptr(state.dgi), _ptr(state.lru), n_states, hot)
                        resynced.add(state.dgi.data_ptr())
                        state.dgi.copy_(tags)
                    state.synced = True
    host_state_invalidate()


def _ptr(tensor: torch.Tensor | None) -> ctypes.c_void_p | None:
    if tensor is None:
        return None
    return ctypes.c_void_p(tensor.data_ptr())


# ---------------------------------------------------------------------------
# Graph-capturable path: D2H -> aclrtLaunchHostFunc -> H2D on the current ACL
# stream.  The pinned buffers and the C handle are persistent, so capture and
# replay see the same pointers.
# ---------------------------------------------------------------------------
class _CopyDesc(ctypes.Structure):
    _fields_ = [
        ("dev", ctypes.c_uint64),
        ("host", ctypes.c_uint64),
        ("bytes", ctypes.c_uint64),
    ]


_LIB.hisparse_host_handle_create.restype = ctypes.c_void_p
_LIB.hisparse_host_handle_destroy.argtypes = [ctypes.c_void_p]
_LIB.hisparse_host_handle_set.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 18 + [ctypes.c_int32] * 15
_LIB.hisparse_host_flush_lru.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
_LIB.hisparse_host_flush_lru.restype = None
_LIB.hisparse_host_enqueue.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint64,
    ctypes.POINTER(_CopyDesc),
    ctypes.c_int32,
    ctypes.POINTER(_CopyDesc),
    ctypes.c_int32,
]
_LIB.hisparse_host_enqueue.restype = ctypes.c_int

# Pinned buffers and the C++ handle are per (workspace, geometry).  Keying by
# workspace identity keeps two index groups with identical geometry from
# sharing buffers, which would race across their separate copy streams.
_GRAPH_STATES: weakref.WeakKeyDictionary[object, dict[tuple, _GraphState]] = weakref.WeakKeyDictionary()

# Bytes moved by the last enqueue (D2H, H2D). Logged at DEBUG and read by the
# out-of-tree Resolve benchmarks, so neither has to duplicate the descriptor
# list to know the copy volume a replayed graph performs.
_LAST_COPY_BYTES: tuple[int, int] = (0, 0)


def _pin(shape, dtype):
    return torch.empty(shape, dtype=dtype, pin_memory=True)


# Pinned staging whose layout depends only on (rows, width) is shared between
# geometries. The resolver takes the live row count as an argument and indexes
# with a constant row stride, so a buffer sized for the largest batch is a valid
# superset of every smaller one. Without this, each distinct (rows, cols) pair
# seen during a long run pinned its own copy (~24 MiB of (rows, topk) staging),
# and a 128-sequence long-context run exhausted the per-process host allocation
# after a few hundred geometries. `source`/`resident` cannot be shared: their
# row stride *is* `cols`, so they stay per geometry (a few tens of KiB each).
# Keyed by workspace identity so two index groups with identical geometry
# never share pinned staging across their separate copy streams.
_ARENAS: weakref.WeakKeyDictionary[object, dict[tuple, torch.Tensor]] = weakref.WeakKeyDictionary()


def _shared(workspace, name, capacity, shape, dtype):
    """A pinned view of the workspace-scoped arena for `name`, sized for `capacity` rows."""
    if shape[0] > capacity:
        raise RuntimeError(f"HiSparse host arena {name!r} capacity {capacity} cannot hold {shape[0]} rows")
    arenas = _ARENAS.get(workspace)
    if arenas is None:
        arenas = {}
        _ARENAS[workspace] = arenas
    key = (capacity, name, tuple(shape[1:]), dtype)
    arena = arenas.get(key)
    if arena is None:
        arena = _pin((capacity, *shape[1:]), dtype)
        arenas[key] = arena
    return arena[: shape[0]]


def _reset_arenas() -> None:
    """Drop every shared arena. Only used by tests."""
    _ARENAS.clear()


class _GraphState:
    def __init__(
        self,
        workspace,
        rows,
        topk,
        hot,
        host_rows,
        n_states,
        n_requests,
        cols,
        block,
        hot_blocks,
        gap,
        attention_stride,
        threads,
        attention_capacity,
        has_attention,
        rows_cap,
    ):
        self.rows = rows
        self.topk = topk
        self.hot = hot
        self.host_rows = host_rows
        self.n_states = n_states
        self.n_requests = n_requests
        self.cols = cols
        self.block = block
        self.hot_blocks = hot_blocks
        self.gap = gap
        self.attention_stride = attention_stride
        # True once `dgi`/`lru` hold the host-authoritative state. The resolver
        # owns both while the host path is live, so steady-state steps neither
        # read nor write them on the device (see host_resolve_graph).
        self.synced = False

        self.logical = _shared(workspace, "logical", rows_cap, (rows, topk), torch.int32)
        self.requests = _shared(workspace, "requests", rows_cap, (rows,), torch.int32)
        self.states = _pin((n_states,), torch.int32)
        self.source = _pin((n_requests, cols), torch.int32)
        self.resident = _pin((n_states, cols), torch.int32)
        self.hot_table = _pin((n_requests, hot_blocks), torch.int32)
        self.dgi = _shared(workspace, "dgi", n_states, (n_states, hot), torch.int32)
        self.lru = _shared(workspace, "lru", n_states, (n_states, hot), torch.int16)
        self.valid = _pin((1,), torch.int32)
        self.state_epoch = _pin((1,), torch.int32)
        self.state_epoch.fill_(_STATE_EPOCH)

        self.hot_indices = None if has_attention else _shared(workspace, "hot_indices", rows_cap, (rows, topk), torch.int32)
        self.attention = _shared(workspace, "attention", rows_cap, (rows, attention_stride), torch.int32)
        self.resolved = _shared(workspace, "resolved", rows_cap, (rows, topk), torch.int32)
        self.counts = _shared(workspace, "counts", rows_cap, (rows,), torch.int32)
        self.swap_host = _shared(workspace, "swap_host", rows_cap, (rows, topk), torch.int32)
        self.swap_device = _shared(workspace, "swap_device", rows_cap, (rows, topk), torch.int32)
        self.swap_counts = _shared(workspace, "swap_counts", rows_cap, (rows,), torch.int32)
        self.errors = _shared(workspace, "errors", rows_cap, (rows, 8), torch.int32)
        self.errors.zero_()

        self.handle = _LIB.hisparse_host_handle_create()
        _LIB.hisparse_host_handle_set(
            self.handle,
            _ptr(self.logical),
            _ptr(self.requests),
            _ptr(self.states),
            _ptr(self.source),
            _ptr(self.resident),
            _ptr(self.hot_table),
            _ptr(self.dgi),
            _ptr(self.lru),
            _ptr(self.hot_indices),
            _ptr(self.attention),
            _ptr(self.resolved),
            _ptr(self.counts),
            _ptr(self.swap_host),
            _ptr(self.swap_device),
            _ptr(self.swap_counts),
            _ptr(self.errors),
            _ptr(self.valid),
            _ptr(self.state_epoch),
            rows,
            topk,
            hot,
            host_rows,
            n_states,
            n_requests,
            cols,
            block,
            hot_blocks,
            gap,
            0,
            int(attention_capacity > 0),
            attention_capacity,
            attention_stride,
            threads,
        )

    def __del__(self):
        with contextlib.suppress(Exception):
            _LIB.hisparse_host_handle_destroy(self.handle)


def _desc(dev, host, nbytes):
    return _CopyDesc(int(dev), int(host), int(nbytes))


def host_resolve_graph(
    workspace,
    arguments,
    attention_block_stride_override: int | None = None,
    attention_capacity: int = 0,
) -> bool:
    """Enqueue the host resolve as graph-capturable ACL stream tasks.

    Returns False when the host path cannot guarantee valid state for this
    geometry (a shape first seen while the stream is capturing); the caller
    must then use the device resolver.
    """
    global_indices = arguments["global_indices"]
    rows, topk = global_indices.shape
    if rows == 0:
        return True

    lru_slots = arguments["lru_slots"]
    hot = int(lru_slots.size(1))
    host_rows = int(arguments["host_cache"].shape[0])
    n_states = int(arguments["device_global_indices"].shape[0])
    source = arguments["source_block_table"]
    n_requests = int(source.shape[0])
    cols = int(source.shape[1])
    block = int(arguments["source_block_size"])
    hot_blocks = int(arguments["hot_block_table"].shape[1])
    attention_indices = arguments["attention_indices"]
    attention_stride = int(attention_indices.stride(0)) if attention_indices is not None else topk
    gap = int(
        attention_block_stride_override
        if attention_block_stride_override is not None
        else arguments["attention_block_stride"]
    )
    threads = resolve_threads(rows, _thread_override())
    # Hard row bound for the shared pinned arenas. `cache_ops` rejects a batch
    # larger than the prepared workspace, so this never has to grow.
    rows_cap = max(int(getattr(workspace, "max_rows", rows)), rows)

    has_attention = attention_indices is not None
    key = (
        rows,
        topk,
        hot,
        host_rows,
        n_states,
        n_requests,
        cols,
        block,
        hot_blocks,
        gap,
        attention_stride,
        threads,
        attention_capacity,
        has_attention,
    )
    states = _GRAPH_STATES.get(workspace)
    if states is None:
        states = {}
        _GRAPH_STATES[workspace] = states
    st = states.get(key)
    if st is None:
        st = _GraphState(workspace, *key, rows_cap)
        # A new geometry starts from another state's copy when one exists; the
        # device is read only on the first call of the geometry. During capture a
        # copy is recorded rather than executed, so a geometry first seen while
        # capturing would replay on uninitialized state: leave it to the device.
        seed = next(
            (s for s in states.values() if s.n_states == n_states and s.hot == hot),
            None,
        )
        if seed is not None:
            if st.dgi.data_ptr() != seed.dgi.data_ptr():
                st.dgi.copy_(seed.dgi)
            if st.lru.data_ptr() != seed.lru.data_ptr():
                st.lru.copy_(seed.lru)
            st.synced = True
        elif torch.npu.is_current_stream_capturing():
            return False
        states[key] = st
        # A freed workspace can hand the same `tags` address to a new one, and
        # the C++ inverse is keyed by that address. Bump the epoch so the new
        # state can never inherit an inverse built for the previous owner.
        host_state_invalidate()

    # The resolver writes `resolved` into its own pinned buffer; nothing on the
    # device reads workspace.first_refs in this path, so it is not published.
    dgi = arguments["device_global_indices"]
    hot_indices = arguments["hot_indices"]
    swap_host = arguments["swap_host_physical_rows"]
    swap_device = arguments["swap_device_physical_rows"]
    swap_counts = arguments["swap_counts"]
    valid_counts = arguments["valid_counts"]
    num_valid_rows = arguments["num_valid_rows"]

    d2h = [
        _desc(global_indices.data_ptr(), st.logical.data_ptr(), global_indices.numel() * 4),
        _desc(arguments["request_ids"].data_ptr(), st.requests.data_ptr(), rows * 4),
        _desc(arguments["request_state_indices"].data_ptr(), st.states.data_ptr(), n_states * 4),
        _desc(source.data_ptr(), st.source.data_ptr(), n_requests * cols * 4),
        _desc(arguments["resident_block_table"].data_ptr(), st.resident.data_ptr(), n_states * cols * 4),
        _desc(arguments["hot_block_table"].data_ptr(), st.hot_table.data_ptr(), n_requests * hot_blocks * 4),
    ]
    if not st.synced:
        # One-time seed of the host-authoritative state, or a re-seed after a
        # device fallback dropped the cached inverse.
        d2h.append(_desc(dgi.data_ptr(), st.dgi.data_ptr(), n_states * hot * 4))
        d2h.append(_desc(lru_slots.data_ptr(), st.lru.data_ptr(), n_states * hot * 2))
        st.synced = True
    if num_valid_rows is not None:
        d2h.append(_desc(num_valid_rows.data_ptr(), st.valid.data_ptr(), 4))
    else:
        st.valid[0] = rows

    # `dgi`/`lru` are host-authoritative and not copied per step in either
    # direction: the host never needs to read back what it just wrote, and the
    # device mirror is refreshed by `host_state_publish` right before any
    # fallback to the device resolver. `resolved` (workspace.first_refs) is
    # resolver-internal scratch with no consumer, and `hot_indices` only feeds
    # attention in non-compact mode, so neither is published to the device here.
    h2d = [
        _desc(workspace.errors[:rows].data_ptr(), st.errors.data_ptr(), rows * 8 * 4),
    ]
    if hot_indices is not None and attention_indices is None:
        h2d.append(_desc(hot_indices.data_ptr(), st.hot_indices.data_ptr(), rows * topk * 4))
    if attention_indices is not None:
        h2d.append(_desc(attention_indices.data_ptr(), st.attention.data_ptr(), rows * attention_stride * 4))
    if valid_counts is not None:
        h2d.append(_desc(valid_counts.data_ptr(), st.counts.data_ptr(), rows * 4))
    if swap_host is not None:
        h2d.append(_desc(swap_host.data_ptr(), st.swap_host.data_ptr(), rows * topk * 4))
    if swap_device is not None:
        h2d.append(_desc(swap_device.data_ptr(), st.swap_device.data_ptr(), rows * topk * 4))
    if swap_counts is not None:
        h2d.append(_desc(swap_counts.data_ptr(), st.swap_counts.data_ptr(), rows * 4))

    global _LAST_COPY_BYTES
    _LAST_COPY_BYTES = (sum(d.bytes for d in d2h), sum(d.bytes for d in h2d))
    logger.debug("HiSparse host resolve: D2H %d B, H2D %d B", _LAST_COPY_BYTES[0], _LAST_COPY_BYTES[1])
    d2h_arr = (_CopyDesc * len(d2h))(*d2h)
    h2d_arr = (_CopyDesc * len(h2d))(*h2d)
    stream = int(torch.npu.current_stream().npu_stream)
    rc = _LIB.hisparse_host_enqueue(st.handle, stream, d2h_arr, len(d2h), h2d_arr, len(h2d))
    if rc != 0:
        raise RuntimeError(f"hisparse_host_enqueue failed: {rc}")
    return True
