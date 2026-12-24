"""Single-frame local depth helper. No metric scale is inferred."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

models = Path(__file__).resolve().parents[1] / "models"
gpu = (models / "dml").exists() and "--cpu" not in sys.argv
if gpu:
    sys.path.insert(0, str(models / "dml"))
import onnxruntime as ort


def main():
    start = time.perf_counter()
    model = models / "depth.onnx"
    with model.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"
        ):
            raise ValueError("Unexpected depth weights")
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.intra_op_num_threads = 4
    providers = ["CPUExecutionProvider"]
    device = "CPU"
    if gpu:
        from adapter import adapters

        names = adapters()
        index = next(
            (i for i, name in enumerate(names) if "NVIDIA" in name.upper()), None
        )
        if index is not None:
            device = names[index]
            providers.insert(0, ("DmlExecutionProvider", {"device_id": index}))
    h, w = map(int, sys.argv[1:3])
    opts.add_free_dimension_override_by_name("batch_size", 1)
    opts.add_free_dimension_override_by_name("height", h)
    opts.add_free_dimension_override_by_name("width", w)
    session = ort.InferenceSession(str(model), opts, providers=providers)
    rgb = np.frombuffer(sys.stdin.buffer.read(), np.uint8).reshape(-1, h, w, 3)
    for im in rgb:
        x = (im / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        d = session.run(
            None, {"pixel_values": x.transpose(2, 0, 1)[None].astype("float32")}
        )[0][0]
        sys.stdout.buffer.write(d.astype("float32").tobytes())
    import ctypes as c

    counters = (c.c_size_t * 12)()
    c.windll.psapi.GetProcessMemoryInfo(
        c.c_void_p(-1), c.byref(counters), c.sizeof(counters)
    )
    print(
        json.dumps(
            {
                "adapter": device,
                "peak_ram_mb": counters[1] / 1e6,
                "provider": session.get_providers()[0],
                "seconds": time.perf_counter() - start,
            }
        ),
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
