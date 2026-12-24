"""Supplementary geometry controls on an existing licensed source, outside the 30."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from adfusion.render import encoder


def perturb(source, target):
    v = cv.VideoCapture(str(source))
    writer = encoder(target, (960, 540), "30000/1001", source)
    truth = []
    for i in range(int(v.get(7))):
        ok, b = v.read()
        if not ok:
            raise ValueError(source)
        s = i / v.get(7)
        # Smooth zoom and roll with horizontal and vertical shake.
        m = cv.getRotationMatrix2D(
            (480, 270),
            4 * np.sin(s * 2 * np.pi),
            1.15 + 0.13 * np.sin(s * 2 * np.pi) ** 2,
        )
        m[:, 2] += [
            14 * np.sin(24 * s) + 4 * np.sin(120 * s),
            8 * np.sin(17 * s) + 3 * np.cos(97 * s),
        ]
        truth.append(np.vstack((m, [0, 0, 1])))
        frame = cv.warpAffine(
            cv.resize(b, (960, 540), interpolation=cv.INTER_AREA),
            m,
            (960, 540),
            borderMode=cv.BORDER_REFLECT_101,
        )
        writer.stdin.write(frame.tobytes())
    writer.stdin.close()
    if writer.wait():
        raise RuntimeError("encoder")
    truth = np.array(truth) @ np.linalg.inv(truth[0])
    np.save(target.with_suffix(".npy"), truth)


def measure(source, model):
    from adfusion.motion_tracking import project, track

    truth = np.load(source.with_suffix(".npy"))
    scale = np.diag([960 / 944, 960 / 944, 1])
    probes = np.float32([[160, 130], [440, 190], [740, 120], [350, 290], [730, 260]])
    try:
        if model == "robust":
            from adfusion.robust import register

            (H, _, _, recoveries), _ = register(source)
        else:
            H, _, _, recoveries = track(source, model)
    except ValueError as exc:
        return {"rejected": str(exc)}
    errors = np.array(
        [
            np.linalg.norm(
                project(probes, scale @ M @ np.linalg.inv(scale)) - project(probes, T),
                axis=1,
            )
            for M, T in zip(H, truth, strict=True)
        ]
    )
    return {
        "median_error_px": float(np.median(errors)),
        "p95_error_px": float(np.percentile(errors, 95)),
        "max_error_px": float(errors.max()),
        "recovery_frames": recoveries,
    }


if __name__ == "__main__":
    cv.setNumThreads(4)
    video = Path(sys.argv[2])
    if not video.exists():
        perturb(Path(sys.argv[1]), video)
    print(
        json.dumps(
            {
                model: measure(video, model)
                for model in ["projective", "similarity", "robust"]
            }
        )
    )
