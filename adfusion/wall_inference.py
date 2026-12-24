"""Local, isolated CPU inference. Read a batch of 512px RGB images from stdin."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort


def main():
    model = Path(__file__).resolve().parents[1] / "models/wall.onnx"
    if (
        hashlib.sha256(model.read_bytes()).hexdigest()
        != "3e5c18a4be395f16646438d54c42377ddc202edfa33d5eced0c9506de75c44c2"
    ):
        raise ValueError("Unexpected SegFormer B0 weights")
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    for im in np.frombuffer(sys.stdin.buffer.read(), np.uint8).reshape(-1, 512, 512, 3):
        x = (im / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        logits = session.run(
            None, {"pixel_values": x.transpose(2, 0, 1)[None].astype("float32")}
        )[0][0]
        label = logits.argmax(0)
        logits -= logits.max(0)
        probs = np.exp(logits, out=logits)
        wall = probs[0] / probs.sum(0)
        sys.stdout.buffer.write(np.stack([wall, label]).astype("float32").tobytes())


if __name__ == "__main__":
    main()
