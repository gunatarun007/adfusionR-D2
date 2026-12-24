import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import psutil

from .occlusion import foreground
from .placement import rank
from .preprocess import samples
from .refinement import blend, layers
from .render import encoder
from .segmentation import segment
from .tracking import tracking

cv.setNumThreads(4)


def run(a):
    import fractions

    start = time.perf_counter()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    src = a.input
    if src.resolve() in [
        (out / name).resolve()
        for name in (
            "adfusion_output.mp4",
            "tracking_preview.mp4",
            "segmentation_preview.mp4",
        )
    ]:
        raise ValueError("Output would overwrite source")
    v = cv.VideoCapture(str(src))
    W, H, n = [int(v.get(i)) for i in (3, 4, 7)]
    if W < 640 or W % 2 or H % 2 or not v.get(5) or n < 2 or abs(W / H - 16 / 9) > 0.01:
        raise ValueError("expected readable CFR 16:9 video")
    rate = str(fractions.Fraction(v.get(5)).limit_denominator(100000))
    art = cv.imread(str(a.art))
    if art is None:
        raise ValueError("unreadable artwork")
    with src.open("rb") as stream:
        key = hashlib.file_digest(stream, "sha256").hexdigest()
    cache = Path("cache") / key
    cache.mkdir(parents=True, exist_ok=True)
    scene = cache / "locked-v2.npz"
    if not scene.exists():
        s = samples(src, n)
        t = tracking(s)
        np.savez_compressed(scene, *segment(s), json.dumps(t))
    with np.load(scene) as data:
        bg, wall, occ, edges, t = data.values()
    if a.meta:
        from .meta import hosted

        masks = hosted(src, n, cache, a.budget)
        wall &= cv.resize(cv.imread(str(masks / "wall.png"), 0), (640, 360)) > 127
    q, r = rank(bg, wall, occ, edges, art.shape[1] / art.shape[0], a.stress)
    q *= W / 640
    logging.getLogger(__name__).info("Selected corners %s", q.tolist())
    x, y = np.int32(q.min(0)) - 24
    u, z = np.int32(q.max(0)) + 25
    roi = np.s_[y:z, x:u]
    base = cv.resize(bg, (W, H), interpolation=cv.INTER_CUBIC)[roi].copy()
    prepared = layers(art, q - np.float32([x, y]), base, a.flat)
    writers = {}
    vis = []
    outside = protected = 0
    timestamps = []
    try:
        if not a.inspect:
            writers["final"] = encoder(out / "adfusion_output.mp4", (W, H), rate, src)
            if not a.stress:
                for name in ["segmentation", "tracking"]:
                    writers[name] = encoder(
                        out / (name + "_preview.mp4"), (960, 540), rate, src
                    )
        for i in range(n):
            if not v.grab():
                raise ValueError("decode failed")
            if a.inspect and i not in (0, 15, 19, 22, 25, 29, 34, 45, 90):
                continue
            f = v.retrieve()[1]
            timestamps.append(v.get(0))
            orig = f.copy()
            patch = f[roi]
            matte = foreground(patch, base)
            if a.meta:
                matte = np.maximum(
                    matte, cv.imread(str(masks / f"{i}.png"), 0)[roi] / 255.0
                )
            vis.append(float((prepared[1] * matte).sum() / prepared[1].sum()))
            patch[:] = blend(patch, base, prepared, matte, a.flat)
            delta = cv.absdiff(f, orig)
            protected += np.count_nonzero(delta[roi][matte == 1])
            delta[roi] = 0
            outside += np.count_nonzero(delta)
            if a.inspect:
                cv.imwrite(
                    str(out / f"{i}.jpg"),
                    cv.resize(f, (960, 540), interpolation=cv.INTER_AREA),
                )
                continue
            if i == n // 2:
                cv.imwrite(str(out / "before_after.png"), np.vstack([orig, f]))
                cv.imwrite(
                    str(out / "placement_preview.png"),
                    cv.polylines(orig.copy(), [q.astype(int)], True, (40, 205, 255), 6),
                )
            writers["final"].stdin.write(f.tobytes())
            if "tracking" in writers:
                p = cv.resize(f, (960, 540))
                pts = np.int32(q * 960 / W)
                cv.polylines(p, [pts], True, (60, 250, 240), 2)
                for corner in pts:
                    cv.circle(p, corner, 5, (0, 165, 255), -1)
                cv.putText(
                    p, f"LOCKED   {i:04d}", (35, 505), 0, 0.75, (255, 255, 255), 2
                )
                writers["tracking"].stdin.write(p.tobytes())
                small = cv.resize(orig, (640, 360))
                m = wall & (cv.absdiff(small, bg).max(2) < 20)
                small[m] = small[m] * 0.56 + np.array([70, 240, 80]) * 0.44
                small[cv.absdiff(cv.resize(orig, (640, 360)), bg).max(2) > 22] = (
                    70,
                    80,
                    240,
                )
                cv.putText(
                    small,
                    "Green: wall   Red: change",
                    (18, 345),
                    0,
                    0.6,
                    (255, 255, 255),
                    2,
                )
                writers["segmentation"].stdin.write(
                    cv.resize(small, (960, 540)).tobytes()
                )
    finally:
        for p in writers.values():
            p.stdin.close()
        codes = [p.wait() for p in writers.values()]
        if any(codes):
            raise RuntimeError(codes)
    if a.inspect:
        return
    np.savez_compressed(
        cache / "track.npz", timestamps_ms=timestamps, quad=q, occlusion=vis
    )
    metrics = {
        "frames": n,
        "rate": rate,
        "resolution": [W, H],
        "source_sha256": key,
        "tracking": json.loads(str(t)),
        "quad": q.tolist(),
        "ranking": r,
        "peak_occlusion": max(vis),
        "peak_frame": int(np.argmax(vis)),
        "frames_over_1pct": sum(d > 0.01 for d in vis),
        "outside_roi_changed_channels": int(outside),
        "protected_changed_channels": int(protected),
        "roi": list(map(int, [x, y, u, z])),
        "locked_corner_jitter_px": 0,
        "elapsed_s": time.perf_counter() - start,
        "peak_python_rss_MB": psutil.Process().memory_info().peak_wset / 1e6,
        "meta_requested": a.meta,
        "api_cost_usd": None if a.meta else 0,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


def main():
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser()
    for arg in ("input", "art", "out"):
        p.add_argument(arg, type=Path)
    for flag in ("stress", "inspect", "flat", "meta"):
        p.add_argument("--" + flag, action="store_true")
    p.add_argument("--budget", type=float, default=0)
    run(p.parse_args())


if __name__ == "__main__":
    main()
