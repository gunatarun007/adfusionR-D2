"""Enumerate Windows DXGI adapters in DirectML device order."""

import ctypes as c
import uuid


def adapters():
    ptr = c.c_void_p
    factory = ptr()
    iid = uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le
    c.OleDLL("dxgi").CreateDXGIFactory1(iid, c.byref(factory))

    def method(obj, index, result, *args):
        table = c.cast(obj, c.POINTER(c.POINTER(ptr))).contents
        return c.WINFUNCTYPE(result, ptr, *args)(table[index])

    enum = method(factory, 12, c.c_long, c.c_uint, c.POINTER(ptr))
    names = []
    try:
        for i in range(16):
            adapter = ptr()
            if enum(factory, i, c.byref(adapter)) != 0:
                break
            try:
                desc = c.create_string_buffer(512)
                if method(adapter, 10, c.c_long, ptr)(adapter, desc) != 0:
                    raise OSError("Adapter description unavailable")
                names.append(c.wstring_at(c.addressof(desc)))
            finally:
                method(adapter, 2, c.c_ulong)(adapter)
    finally:
        method(factory, 2, c.c_ulong)(factory)
    return names


if __name__ == "__main__":
    print(adapters())
