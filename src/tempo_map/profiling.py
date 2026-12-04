"""Optional per-stage measurements outside the canonical result."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import perf_counter

TimingSink = Callable[[str, float], None]


@contextmanager
def timed(stage: str, sink: TimingSink | None) -> Iterator[None]:
    start = perf_counter()
    yield
    if sink is not None:
        sink(stage, perf_counter() - start)


def peak_resident_bytes() -> int:
    """Return the process's peak resident memory or Windows working set."""
    import sys

    if sys.platform != "win32":
        import resource

        maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return maximum if sys.platform == "darwin" else maximum * 1024

    import ctypes
    from ctypes import wintypes

    class ProcessMemory(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD),
            ("page_fault_count", wintypes.DWORD),
            ("peak_working_set", ctypes.c_size_t),
            ("working_set", ctypes.c_size_t),
            ("quota_peak_paged_pool", ctypes.c_size_t),
            ("quota_paged_pool", ctypes.c_size_t),
            ("quota_peak_nonpaged_pool", ctypes.c_size_t),
            ("quota_nonpaged_pool", ctypes.c_size_t),
            ("pagefile", ctypes.c_size_t),
            ("peak_pagefile", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    stats = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    stats.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemory),
        wintypes.DWORD,
    ]
    stats.GetProcessMemoryInfo.restype = wintypes.BOOL
    memory = ProcessMemory()
    memory.size = ctypes.sizeof(memory)
    if not stats.GetProcessMemoryInfo(
        kernel.GetCurrentProcess(), ctypes.byref(memory), memory.size
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return memory.peak_working_set
