"""Windows current-user DPAPI. Only ciphertext is written to local application data."""

import ctypes as c
import os
from pathlib import Path
import tempfile


class Blob(c.Structure):
    _fields_ = [("size", c.c_uint32), ("data", c.c_void_p)]


def location():
    return Path(os.environ["LOCALAPPDATA"]) / "AdFusion" / "experiential.dpapi"


def transform(raw, encrypt):
    buf = c.create_string_buffer(raw)
    inp = Blob(len(raw), c.addressof(buf))
    out = Blob()
    dll = c.WinDLL("crypt32", use_last_error=True)
    fn = dll.CryptProtectData if encrypt else dll.CryptUnprotectData
    fn.argtypes = [
        c.POINTER(Blob),
        c.c_void_p,
        c.c_void_p,
        c.c_void_p,
        c.c_void_p,
        c.c_uint32,
        c.POINTER(Blob),
    ]
    fn.restype = c.c_int
    try:
        if not fn(c.byref(inp), None, None, None, None, 1, c.byref(out)):
            raise OSError("Windows credential protection unavailable")
        return c.string_at(out.data, out.size)
    finally:
        c.memset(buf, 0, len(buf))
        if out.data:
            c.memset(out.data, 0, out.size)
            c.windll.kernel32.LocalFree(c.c_void_p(out.data))


def load():
    if os.name != "nt":
        return None
    try:
        raw = (location()).read_bytes()
    except FileNotFoundError:
        return None
    return transform(raw, False).decode("ascii")


def save(value):
    raw = transform(value.encode("ascii"), True)
    path = location()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(raw)
    try:
        os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)
