"""Audit actual final downloads, not draft thumbnails."""

import cv2 as cv, numpy as np, sqlite3, json, hashlib, sys
from pathlib import Path
from playground.media import audio_hash, metadata


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(folder):
    key = (folder / "job.txt").read_text()
    root = Path("playground/.runs") / key
    s = root / "spatial"
    job = json.loads((folder / "result.json").read_text())
    z = np.load(s / "poses.npz")
    db = sqlite3.connect(f"file:{s.as_posix()}/pairs.db?mode=ro", uri=True)
    dbhash = hashlib.sha256()
    for row in db.execute(
        "select pair_id,rows,data from two_view_geometries order by pair_id"
    ):
        dbhash.update(repr(row).encode())
    db.close()
    rows = json.loads((s / "anchors.json").read_text())
    r = dict(
        key=key,
        source=digest(root / "motion_original.mp4"),
        verified_pairs=dbhash.hexdigest(),
        poses=int(sum(z["stats"][:, 0] > 0)),
        landmarks=len(z["X"]),
        focal=z["K"][0, 0],
        pose_hash=hashlib.sha256(z["T"].tobytes()).hexdigest(),
        anchors=rows,
        state=job["state"],
        seconds=job["seconds"],
        steps=[x["tool"] for x in job["agent"]["steps"]],
    )
    if (folder / "result.mp4").exists():
        dest = root / job["agent"]["published"]
        start, end = job["agent"]["attempts"][-1]["frames"]
        d = np.load(dest / "motion.npz")
        movie = folder / "result.mp4"
        info = metadata(movie)
        assert info["frames"] == job["meta"]["frames"] and audio_hash(
            movie
        ) == audio_hash(root / "motion_original.mp4")
        assert digest(movie) == digest(root / "motion_adfusion_output.mp4")
        cap = cv.VideoCapture(str(movie))
        im = []
        rect = []
        count = 0
        for i in range(info["frames"]):
            ok, f = cap.read()
            assert ok
            if start <= i < end:
                q = d["quads"][i - start].astype("f")
                H = cv.getPerspectiveTransform(
                    q, np.float32([[0, 0], [79, 0], [79, 99], [0, 99]])
                )
                rect.append(cv.warpPerspective(f, H, (80, 100))[5:-5, 5:-5].astype("f"))
                x, y, w, h = cv.boundingRect(q)
                im.append(
                    cv.resize(
                        f[max(0, y - 20) : y + h + 20, max(0, x - 50) : x + w + 50],
                        (100, 140),
                    )
                )
            count += 1
        cap.release()
        while len(im) % 7:
            im.append(np.zeros_like(im[0]))
        cv.imwrite(
            str(folder / "all_frames.jpg"),
            np.vstack([np.hstack(im[k : k + 7]) for k in range(0, len(im), 7)]),
        )
        changes = np.abs(np.diff(rect, axis=0)).mean((1, 2, 3))
        r.update(
            start=start,
            end=end,
            validated_seconds=(end - start) / info["fps"],
            decoded=count,
            output_hash=digest(movie),
            mean_rgb=float(changes.mean()),
            max_rgb=float(changes.max()),
            peak_mask=float(d["coverage"].max()),
            max_correction_px=float(
                np.linalg.norm(d["quads"] - d["raw_quads"], axis=2).max()
            ),
            trajectory_hash=hashlib.sha256(d["quads"].tobytes()).hexdigest(),
        )
        r["seed_hash"] = digest(dest / "motion_adfusion_output.mp4")
        r["audio_equal"] = True
        world = dest / "world" / "anchor.json"
        if world.exists():
            states = json.loads(world.read_bytes())["states"]
            r["outside_seed_visible_frames"] = [
                i
                for i, v in enumerate(states)
                if v in ("TRACKED", "OCCLUDED") and not start <= i < end
            ]
        if len(sys.argv) > 2:
            previous = Path(sys.argv[2])
            other = np.load(previous / "motion.npz")["quads"]
            ref = json.loads((previous / "anchor.json").read_bytes())["reference"]
            errors = []
            ious = []
            for i in range(max(start, ref), min(end, ref + len(other))):
                a, b = d["quads"][i - start].astype("f"), other[i - ref].astype("f")
                errors.append(np.linalg.norm(a - b, axis=1))
                overlap = cv.intersectConvexConvex(a, b)[0]
                ious.append(overlap / (cv.contourArea(a) + cv.contourArea(b) - overlap))
            if errors:
                r.update(
                    historical_corner_difference_median_px=float(np.median(errors)),
                    historical_iou_median=float(np.median(ious)),
                )
    (folder / "metrics.json").write_text(json.dumps(r, indent=2))
    return r


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    results = [
        audit(f) for f in sorted(folder.glob("run*")) if (f / "result.json").exists()
    ]
    (folder / "metrics.json").write_text(json.dumps(results, indent=2))
    for r in results:
        print(
            r["key"][:8],
            r["state"],
            r["poses"],
            r["landmarks"],
            len(r["anchors"]),
            r.get("mean_rgb"),
            r.get("output_hash", "")[:8],
            r["steps"],
        )
