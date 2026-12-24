"""CPU benchmark. Run from a checkout, with results outside the source tree."""

import argparse
import hashlib
import json
import shutil
import subprocess as sp
import sys
import time
from pathlib import Path

import cv2 as cv
import imageio_ffmpeg as ff
import numpy as np
import psutil

FF = ff.get_ffmpeg_exe()


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def probe(file):
    cmd = [FF, "-v", "error", "-xerror", "-i", str(file)]
    sp.run(cmd + ["-threads", "2", "-f", "null", "-"], check=True)
    v = cv.VideoCapture(str(file))
    if not v.isOpened():
        raise ValueError("Unreadable stream")
    frames = int(v.get(7))
    fps = v.get(5)
    v.release()
    info = sp.run(
        [FF, "-hide_banner", "-i", str(file)], capture_output=True, check=False
    )
    h = None
    if b"Audio:" in info.stderr:
        h = (
            sp.check_output(cmd + ["-map", "0:a:0", "-c", "copy", "-f", "hash", "-"])
            .decode()
            .strip()
        )
    return frames, round(fps, 4), h


def normalized(src, dst):
    # Keep full source excerpts separately. The benchmark isolates composition
    # from varying resolutions and rates, and retains the excerpt's AAC packets.
    sp.run(
        [
            FF,
            "-v",
            "error",
            "-y",
            "-i",
            str(src),
            "-vf",
            "scale=960:540:flags=area,setsar=1",
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            str(dst),
        ],
        check=True,
    )


def stats(root):
    # Spatially localized, adjacent background points in registered input.
    # This is an additional optical measurement, not labelled ground truth.
    with np.load(root / "motion.npz") as records:
        Q = records["quality"]
        q = records["quads"]
        c = records["coverage"]
        m = records["matrices"]
    v = cv.VideoCapture(str(root / "motion_original.mp4"))
    w = int(v.get(3))
    scale = w / 944.0
    reproj = Q[:, 2] * scale
    mask = np.zeros((531, 944), "uint8")
    cv.fillConvexPoly(mask, np.int32(q[0] / scale), 255)
    ring = cv.dilate(mask, np.ones((131, 131), "uint8")) - cv.dilate(
        mask, np.ones((15, 15), "uint8")
    )
    shifts = []
    points = None
    for i, H in enumerate(m):
        ok, im = v.read()
        if not ok:
            raise ValueError("Broken source")
        gray = cv.cvtColor(cv.resize(im, (944, 531)), cv.COLOR_BGR2GRAY)
        if i == 0:
            ref = gray
            points = cv.goodFeaturesToTrack(gray, 80, 0.012, 7, mask=ring)
        if points is None or len(points) < 5:
            break
        expected = cv.perspectiveTransform(points, H)
        observed, status, err = cv.calcOpticalFlowPyrLK(
            ref,
            gray,
            points,
            expected.copy(),
            flags=cv.OPTFLOW_USE_INITIAL_FLOW,
            winSize=(17, 17),
            maxLevel=1,
        )
        valid = (status[:, 0] > 0) & (err[:, 0] < 10)
        delta = observed[valid, 0] - expected[valid, 0]
        if len(delta) >= 5:
            med = np.median(delta, axis=0)
            if (np.linalg.norm(delta - med, axis=1) < 2).mean() >= 0.6:
                shifts.append([i, *(med * scale)])
    v.release()
    drift = jitter = p95 = None
    if len(shifts) >= 0.7 * len(q):
        a = np.array(shifts)
        norms = np.linalg.norm(a[:, 1:], axis=1)
        drift = float(norms.max())
        p95 = float(np.percentile(norms, 95))
        steps = np.diff(a, axis=0)
        jitter = float(np.median(np.linalg.norm(steps[steps[:, 0] == 1, 1:], axis=1)))
    return {
        "median_reproj_px": float(np.median(reproj)),
        "p95_reproj_px": float(np.percentile(reproj, 95)),
        "max_local_drift_px": drift,
        "local_p95_px": p95,
        "jitter_px": jitter,
        "local_measurement_frames": len(shifts),
        "median_inliers": float(np.median(Q[:, 0])),
        "median_consensus": float(np.median(Q[:, 1])),
        "visibility_pct": float(100 * (1 - np.mean(c))),
        "peak_occlusion_pct": float(100 * np.max(c)),
        "occluded_frames": int((c > 0.01).sum()),
        "travel_x_px": float(np.ptp(q.mean(1)[:, 0])),
        "travel_y_px": float(np.ptp(q.mean(1)[:, 1])),
    }


def run_one(path, edition):
    # Only pixels, artwork and output directory reach the renderer.
    import adfusion.motion as engine

    cv.setNumThreads(3)
    src = path / "motion_original.mp4"
    started = time.perf_counter()
    outcome = {"api_usd": 0, "edition": edition, "manual_tracking": False}
    try:
        engine.process(
            src, Path("alto.png"), path, "robust" if edition == "v03" else "projective"
        )
        outcome.update(json.loads((path / "metrics.json").read_text()))
        outcome["rendered"] = True
        outcome["reason"] = None
    except (ValueError, RuntimeError, cv.error, sp.CalledProcessError, OSError) as exc:
        outcome.update(rendered=False, reason=f"{type(exc).__name__}: {exc}")
        (path / "failure.md").write_text(
            "# No accepted render\n\n" + outcome["reason"] + "\n"
        )
    elapsed = time.perf_counter() - started
    outcome["engine_seconds"] = elapsed
    outcome["peak_python_MB"] = psutil.Process().memory_info().peak_wset / 1e6
    orig = cv.VideoCapture(str(src))
    n = int(orig.get(7))
    orig.release()
    outcome["input_frames"] = n
    outcome["processing_fps"] = n / elapsed if outcome["rendered"] else None
    if outcome["rendered"]:
        outcome.update(stats(path))
    (path / "metrics.json").write_text(json.dumps(outcome, indent=2))
    (path / "finished").touch()


def directory(root, key, edition):
    return root / edition / key


def batch(root, edition, split, source):
    items = json.loads(
        (root / "benchmark_manifest.json").read_text(encoding="utf-8-sig")
    )
    for row in items:
        if split != "all" and row["split"] != split:
            continue
        key = row["id"]
        path = directory(root, key, edition)
        path.mkdir(parents=True, exist_ok=True)
        if (path / "finished").exists():
            continue
        src = root / "originals" / f"{key}.mp4"
        if digest(src) != row["excerpt_sha256"]:
            raise ValueError("Excerpt mismatch " + key)
        dest = path / "motion_original.mp4"
        if not dest.exists():
            cached = directory(root, key, "v02") / "motion_original.mp4"
            if edition != "v02" and cached.exists():
                shutil.copyfile(cached, dest)
            else:
                normalized(src, dest)
        print(edition, key, flush=True)
        with (path / "process.log").open("w") as log:
            process = sp.run(
                [
                    sys.executable,
                    "-c",
                    'import runpy,sys; sys.path.insert(0,sys.argv[1]);runpy.run_path(sys.argv[2],run_name="benchmark")["run_one"](__import__("pathlib").Path(sys.argv[3]),sys.argv[4])',
                    str(source.resolve()),
                    str(Path(__file__).resolve()),
                    str(path.resolve()),
                    edition,
                ],
                stdout=log,
                stderr=sp.STDOUT,
                check=False,
            )
        if process.returncode:
            raise RuntimeError("Inspect " + str(path / "process.log"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("edition", choices=["v02", "v03"])
    parser.add_argument("split", choices=["development", "heldout", "all"])
    parser.add_argument("--source", type=Path, default=Path("."))
    a = parser.parse_args()
    batch(a.root, a.edition, a.split, a.source)
