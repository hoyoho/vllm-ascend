# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Worker-thread sizing for the host HiSparse Resolve.

Kept free of torch and of the resolver library so it can be unit-tested on a
CPU-only host.
"""

from __future__ import annotations

import os

# Memoized: the topology and the affinity mask do not change while the process
# runs, and this is read on every Resolve call.
_THREAD_BUDGET: int | None = None


def _visible_npus() -> int:
    """NPUs this worker can see, used to estimate how many workers share a box."""
    spec = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if spec:
        return max(1, len([part for part in spec.split(",") if part.strip()]))
    try:
        names = [name for name in os.listdir("/dev") if name.startswith("davinci") and name[7:].isdigit()]
    except OSError:
        return 1
    return max(1, len(names))


def thread_budget() -> int:
    """Cores one Resolve call should use when the configuration asks for auto.

    Each worker reads a different state's `tags`/`lru` and probes its own
    union table, so the call is latency-bound on random memory access rather
    than core-bound, and the NUMA placement of the thread team decides the
    result.  Measured at 256 requests on a 4x80-core / 8-NUMA-node host:

    * 8 workers, one NUMA node each, 40 threads: 0.53 ms per call, the same as
      a single worker — the ideal deployment.
    * 16 workers sharing nodes, 20 threads each: 1.12 ms.
    * the same workers unbound: 4.3-6.4 ms.

    So use every core the launcher handed us, and when nothing was handed over,
    assume one worker per visible NPU and split the box between them.  Pinning
    the workers to disjoint nodes stays the launcher's job: a process that picks
    a node itself makes all of them pick the same one.
    """
    global _THREAD_BUDGET
    if _THREAD_BUDGET is None:
        try:
            allowed = os.sched_getaffinity(0)
        except AttributeError:  # pragma: no cover - non-Linux
            _THREAD_BUDGET = max(1, (os.cpu_count() or 1) // _visible_npus())
        else:
            total = len(allowed) or 1
            if total < (os.cpu_count() or total):
                _THREAD_BUDGET = total  # the launcher already carved out this worker's cores
            else:
                _THREAD_BUDGET = max(1, total // _visible_npus())
    return _THREAD_BUDGET


def resolve_threads(work_units: int, override: int = 0) -> int:
    """Threads for one call: never more than the units of work available."""
    budget = override if override > 0 else thread_budget()
    return max(1, min(max(1, work_units), budget))
