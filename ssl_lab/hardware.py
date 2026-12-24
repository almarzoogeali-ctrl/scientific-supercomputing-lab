"""Live hardware readings (CPU, RAM, GPU) and a detection report. Every value is read from Windows."""
import ctypes as C
import os
import platform
import winreg
from ctypes import wintypes as W

import psutil

from . import gpu


class _Value(C.Structure):
    _fields_ = [("status", W.DWORD), ("value", C.c_double)]


class _Item(C.Structure):
    _fields_ = [("name", W.LPWSTR), ("v", _Value)]


class Monitor:
    """GPU counters come from the Windows performance counters that Task Manager uses."""

    def __init__(self):
        psutil.cpu_percent()
        psutil.cpu_percent(percpu=True)
        self.pdh, self.query, self.counters = C.windll.pdh, C.c_void_p(), {}
        if self.pdh.PdhOpenQueryW(None, None, C.byref(self.query)) == 0:
            for k, path in (("engine", r"\GPU Engine(*)\Utilization Percentage"),
                            ("shared", r"\GPU Adapter Memory(*)\Shared Usage"),
                            ("dedicated", r"\GPU Adapter Memory(*)\Dedicated Usage")):
                h = C.c_void_p()
                if self.pdh.PdhAddEnglishCounterW(self.query, path, None, C.byref(h)) == 0:
                    self.counters[k] = h
            self.pdh.PdhCollectQueryData(self.query)

    def _read(self, key):
        """{instance: value} or None when Windows has no such counter."""
        h = self.counters.get(key)
        if h is None:
            return None
        size, n = W.DWORD(0), W.DWORD(0)
        self.pdh.PdhGetFormattedCounterArrayW(h, 0x200, C.byref(size), C.byref(n), None)
        if not size.value:
            return None
        buf = C.create_string_buffer(size.value)
        if self.pdh.PdhGetFormattedCounterArrayW(h, 0x200, C.byref(size), C.byref(n), buf):
            return None
        items = C.cast(buf, C.POINTER(_Item))
        out = {}
        for i in range(n.value):
            if items[i].v.status in (0, 1):
                out[items[i].name] = out.get(items[i].name, 0) + items[i].v.value
        return out

    def read(self):
        m = psutil.virtual_memory()
        r = dict(cpu=psutil.cpu_percent(), cores=psutil.cpu_percent(percpu=True), ram_used=m.total - m.available,
                 ram_total=m.total, mhz=getattr(psutil.cpu_freq(), "current", None), gpu=None, gpu_shared=None, gpu_dedicated=None)
        self.pdh.PdhCollectQueryData(self.query)
        eng = self._read("engine")
        if eng is not None:  # sum over processes per engine, then the busiest engine
            tot = {}
            for name, v in eng.items():
                k = name[name.find("luid"):]
                tot[k] = tot.get(k, 0) + v
            r["gpu"] = min(100.0, max(tot.values(), default=0.0))
        for k in ("shared", "dedicated"):
            v = self._read(k)
            if v is not None:
                r["gpu_" + k] = sum(v.values())
        return r


def cpu_name():
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
        return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()


def describe():
    """Rows of (item, value) for the current computer."""
    feat = C.windll.kernel32.IsProcessorFeaturePresent
    m, d, g = psutil.virtual_memory(), psutil.disk_usage(os.environ["SystemDrive"] + "\\"), gpu.info()
    rows = [("Windows", platform.platform()), ("CPU", cpu_name()),
            ("Cores / threads", f"{psutil.cpu_count(False)} / {psutil.cpu_count()}"),
            ("Instruction sets", ", ".join(n for n, k in (("SSE4.2", 38), ("AVX", 39), ("AVX2", 40), ("AVX-512F", 41)) if feat(k))),
            ("RAM", f"{m.total / 2**30:.1f} GB ({m.available / 2**30:.1f} GB available)"),
            ("System disk", f"{d.total / 2**30:.0f} GB ({d.free / 2**30:.0f} GB free)")]
    if g:
        rows += [("OpenCL GPU", g["name"]), ("GPU compute units / clock", f"{g['units']} / {g['mhz']} MHz"),
                 ("Memory visible to the GPU", f"{g['memory'] / 2**30:.1f} GB (largest buffer {g['max_alloc'] / 2**30:.1f} GB)"),
                 ("GPU double precision", "yes" if g["fp64"] else "no")]
    else:
        rows.append(("OpenCL GPU", "none found; GPU options are unavailable"))
    return rows
