"""Reclaim idle memory in this Windows learner only, outside the tensor update."""

import ctypes
import os
import struct
import time


GIB = 2 ** 30


def should_trim(resident, *, desktop, age, reduced):
    """Keep the learner hot between full updates. Desktop has a long serial idle phase."""
    if age == 0:
        # A fresh load has finished. The learner now waits for the entire
        # first collection. This also covers a same-process pipeline reload.
        return resident >= GIB // 2
    if desktop:
        return resident >= GIB
    return resident >= 3 * GIB // 2 and (age == 1 or age % (4 if reduced else 16) == 0)


class ResidentMemory:
    """Use a pseudo-handle for this process. No PID lookup or foreign working sets."""

    def __init__(self):
        self.api = ctypes.windll.kernel32
        self.process = ctypes.c_void_p(-1)
        self.counters = ctypes.create_string_buffer(96)  # PROCESS_MEMORY_COUNTERS_EX2, x64
        self.optimize = (ctypes.c_ulong * 2)(1, 0)  # HEAP_OPTIMIZE_RESOURCES_INFORMATION

    def usage(self):
        if (not self.api.K32GetProcessMemoryInfo(self.process, self.counters, len(self.counters))
                or struct.unpack_from("<I", self.counters)[0] != 96):
            raise OSError("Private working set unavailable")
        # PrivateUsage and PrivateWorkingSetSize, both bytes. Exclude shared pages.
        commit, resident = struct.unpack_from("<QQ", self.counters, 72)
        return resident, commit

    def diagnostics(self):
        # The default Windows heap is only one part of private commit. Page
        # faults include soft faults. Neither counter describes disk traffic.
        info = dict(page_faults=struct.unpack_from("<I", self.counters, 4)[0])
        summary = getattr(self.api, "HeapSummary", None)
        if summary is not None:
            self.api.GetProcessHeap.restype = ctypes.c_void_p
            heap = ctypes.c_void_p(self.api.GetProcessHeap())
            fields = (ctypes.c_size_t * 5)()
            fields[0] = ctypes.sizeof(fields)
            if heap and summary(heap, 0, ctypes.byref(fields)):
                info.update(heap_allocated=fields[1], heap_committed=fields[2])
        return info

    def decommit(self):
        # HeapOptimizeResources asks Windows to decommit idle LFH cache pages.
        return bool(self.api.HeapSetInformation(None, 3, ctypes.byref(self.optimize),
                                                ctypes.sizeof(self.optimize)))

    def trim(self):
        return bool(self.api.K32EmptyWorkingSet(self.process))


def reclaim(*, desktop, age, reduced=False, memory=None):
    """Best-effort maintenance. Resource decisions always use the independent guard."""
    start = time.perf_counter()
    if memory is None and (os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8):
        return {}
    try:
        if memory is None:
            memory = ResidentMemory()
        ram, commit = memory.usage()
        stats = dict(age=age, resident_before=ram, private_before=commit)
        if hasattr(memory, "diagnostics"):
            stats.update(memory.diagnostics())
        if should_trim(ram, desktop=desktop, age=age, reduced=reduced):
            stats["heap_optimized"] = memory.decommit()
            stats["resident_after_heap"], stats["private_after_heap"] = memory.usage()
            stats["trimmed"] = memory.trim()
            stats["resident_after"], stats["private_after"] = memory.usage()
        stats["seconds"] = time.perf_counter() - start
        return stats
    except (AttributeError, OSError) as exc:
        return dict(error=type(exc).__name__, seconds=time.perf_counter() - start)
