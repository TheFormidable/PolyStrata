#!/usr/bin/env python3
"""Intel Mac + XNU-NVG: the part of `nvidia-smi` that PolyStrata and the app ask for, answered by NVIDIA's own NVML
(xnu-nvg's libnvidia-ml.dylib; NVG_NVML= names it). Only `--query-gpu=... --format=csv,noheader[,nounits] [-i N]`;
anything else exits 2, as a driver without that feature would."""
import ctypes as C
import os
import sys

NA = "[N/A]"


class Mem(C.Structure):
    _fields_ = [("total", C.c_ulonglong), ("free", C.c_ulonglong), ("used", C.c_ulonglong)]


class Pci(C.Structure):
    _fields_ = [("legacy", C.c_char * 16), ("domain", C.c_uint), ("bus", C.c_uint), ("device", C.c_uint),
                ("devid", C.c_uint), ("subsys", C.c_uint), ("busId", C.c_char * 32)]


class Util(C.Structure):
    _fields_ = [("gpu", C.c_uint), ("memory", C.c_uint)]


def load():
    lib = C.CDLL(os.environ.get("NVG_NVML") or os.path.expanduser("~/xnu-nvg/build/libnvidia-ml.dylib"))
    if lib.nvmlInit_v2():
        raise OSError("nvmlInit failed")
    return lib


def query(lib, index, fields, units):
    dev = C.c_void_p()
    if lib.nvmlDeviceGetHandleByIndex_v2(index, C.byref(dev)):
        raise OSError(f"no GPU {index}")

    def ask(fn, *pre, t=C.c_uint):
        v = t()
        f = getattr(lib, fn, None)
        return None if f is None or f(dev, *pre, C.byref(v)) else v

    def text(fn):
        b = C.create_string_buffer(96)
        return NA if getattr(lib, fn)(dev, b, 96) else b.value.decode()

    def num(v, unit="", scale=1, digits=0):
        if v is None:
            return NA
        s = f"{v / scale:.{digits}f}" if digits else str(int(v // scale))
        return f"{s} {unit}" if units and unit else s

    def one(name):
        if name == "index":
            return str(index)
        if name == "name":
            return text("nvmlDeviceGetName")
        if name == "uuid":
            return text("nvmlDeviceGetUUID")
        if name == "pci.bus_id":
            p = ask("nvmlDeviceGetPciInfo_v3", t=Pci)
            return NA if p is None else p.busId.decode()
        if name == "driver_version":
            b = C.create_string_buffer(96)
            return NA if lib.nvmlSystemGetDriverVersion(b, 96) else b.value.decode()
        if name.startswith("memory."):
            m = ask("nvmlDeviceGetMemoryInfo", t=Mem)
            return num(None if m is None else getattr(m, name[7:]), "MiB", 1 << 20)
        if name.startswith("utilization."):
            u = ask("nvmlDeviceGetUtilizationRates", t=Util)
            return num(None if u is None else getattr(u, name[12:]), "%")
        if name == "compute_cap":
            a, b = C.c_int(), C.c_int()
            f = getattr(lib, "nvmlDeviceGetCudaComputeCapability", None)
            return NA if f is None or f(dev, C.byref(a), C.byref(b)) else f"{a.value}.{b.value}"
        if name == "compute_mode":
            v = ask("nvmlDeviceGetComputeMode")
            return NA if v is None else {0: "Default", 1: "Exclusive_Thread", 2: "Prohibited",
                                         3: "Exclusive_Process"}.get(v.value, NA)
        if name == "display_active":
            v = ask("nvmlDeviceGetDisplayActive")
            return NA if v is None else "Enabled" if v.value else "Disabled"
        simple = {"temperature.gpu": ("nvmlDeviceGetTemperature", (0,), "", 1, 0),
                  "power.draw": ("nvmlDeviceGetPowerUsage", (), "W", 1000, 2),
                  "power.limit": ("nvmlDeviceGetPowerManagementLimit", (), "W", 1000, 2),
                  "fan.speed": ("nvmlDeviceGetFanSpeed", (), "%", 1, 0),
                  "clocks.current.graphics": ("nvmlDeviceGetClockInfo", (0,), "MHz", 1, 0),
                  "pcie.link.gen.current": ("nvmlDeviceGetCurrPcieLinkGeneration", (), "", 1, 0),
                  "pcie.link.gen.max": ("nvmlDeviceGetMaxPcieLinkGeneration", (), "", 1, 0),
                  "pcie.link.width.current": ("nvmlDeviceGetCurrPcieLinkWidth", (), "", 1, 0),
                  "pcie.link.width.max": ("nvmlDeviceGetMaxPcieLinkWidth", (), "", 1, 0)}
        if name not in simple:
            return NA
        fn, pre, unit, scale, digits = simple[name]
        v = ask(fn, *pre)
        return num(None if v is None else v.value, unit, scale, digits)

    return ", ".join(one(f) for f in fields)


def main(argv):
    fields, fmt, only, it = None, "", None, iter(argv)
    for a in it:
        if a.startswith("--query-gpu="):
            fields = [f for f in a[12:].split(",") if f]
        elif a.startswith("--format="):
            fmt = a[9:]
        elif a in ("-i", "--id"):
            only = next(it, "")
        else:
            return 2
    if not fields or "noheader" not in fmt or (only is not None and not only.isdigit()):
        return 2
    try:
        lib = load()
        n = C.c_uint()
        if lib.nvmlDeviceGetCount_v2(C.byref(n)):
            return 9
        for i in range(n.value) if only is None else [int(only)]:
            print(query(lib, i, fields, "nounits" not in fmt))
    except OSError as e:
        print(f"nvidia-smi (xnu-nvg): {e}", file=sys.stderr)
        return 9
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
