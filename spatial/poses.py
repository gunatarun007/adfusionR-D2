"""Map-anchored registration. No inter-frame pose integration."""

from pathlib import Path
import sys, time, psutil
import pycolmap as pc, cv2 as cv, numpy as np


def project(X, T, K, D):
    return cv.projectPoints(
        np.asarray(X, np.float64), cv.Rodrigues(T[:, :3])[0], T[:, 3], K, D
    )[0][:, 0]


def pose(X, p, K, D):
    if len(p) < 32:
        return
    valid = np.arange(len(p)) % 4 != 0
    ok, r, t, inliers = cv.solvePnPRansac(
        X[valid],
        p[valid],
        K,
        D,
        reprojectionError=2,
        iterationsCount=300,
        flags=cv.SOLVEPNP_EPNP,
    )
    if not ok or len(inliers) < max(20, 0.7 * valid.sum()):
        return
    use = np.where(valid)[0][inliers.ravel()]
    if cv.contourArea(cv.convexHull(p[use].astype("f"))) < 0.05 * 4 * K[0, 2] * K[1, 2]:
        return
    r, t = cv.solvePnPRefineLM(X[use], p[use], K, D, r, t)
    T = np.column_stack((cv.Rodrigues(r)[0], t))
    if np.mean((X @ T[2, :3] + T[2, 3]) > 0) < 0.98:
        return
    e = np.linalg.norm(project(X, T, K, D) - p, axis=1)
    hold = np.percentile(e[~valid], 85)
    rms = np.sqrt(np.mean(e[use] ** 2))
    if hold <= 1.25 and rms <= 1:
        return T, [len(use), hold, rms]


def solve(src, root):
    start = time.monotonic()
    m = max(
        (pc.Reconstruction(d) for d in (root / "maps").iterdir() if d.is_dir()),
        key=lambda r: r.num_reg_images(),
    )
    cams = {int(Path(im.name).stem): im for im in m.images.values()}
    camera = next(iter(m.cameras.values()))
    assert camera.model_name in ("SIMPLE_RADIAL", "SIMPLE_PINHOLE")
    K = camera.calibration_matrix()
    D = np.array(
        [camera.params[-1] if camera.model_name == "SIMPLE_RADIAL" else 0.0, 0, 0, 0]
    )
    points = {
        i: v.xyz for i, v in m.points3D.items() if v.track.length() >= 4 and v.error < 1
    }
    if (
        len(points) < 32
        or len(cams) < 10
        or abs(D[0]) > 0.3
        or not 0.3 * camera.width < K[0, 0] < 3 * camera.width
    ):
        raise ValueError("No stable calibrated map")
    print(len(points), K, D, flush=True)
    cap = cv.VideoCapture(str(src))
    N = min(int(cap.get(7)), round(cap.get(5) * 20))
    T = np.full((N, 3, 4), np.nan)
    stats = np.zeros((N, 3))
    cache = {}
    for i in range(N):
        ok, im = cap.read()
        if not ok:
            break
        gray = cv.cvtColor(
            cv.resize(im, (camera.width, camera.height), interpolation=cv.INTER_AREA),
            cv.COLOR_BGR2GRAY,
        )
        for j in sorted(cams, key=lambda j: (abs(i - j), j))[:3]:
            if abs(i - j) > 12:
                break
            if j not in cache:
                image = cams[j]
                obs = [o for o in image.points2D if o.point3D_id in points]
                cache[j] = (
                    cv.imread(str(root / "frames" / image.name), 0),
                    np.array([points[o.point3D_id] for o in obs]),
                    np.array([o.xy for o in obs], "f") - 0.5,
                )
            ref, X, a = cache[j]
            if len(a) < 32:
                continue
            b, u, e = cv.calcOpticalFlowPyrLK(ref, gray, a, None)
            back, v, _ = cv.calcOpticalFlowPyrLK(gray, ref, b, None)
            keep = (
                (u[:, 0] > 0)
                & (v[:, 0] > 0)
                & (e[:, 0] < 13)
                & (np.linalg.norm(a - back, axis=1) < 0.8)
            )
            result = pose(X[keep], b[keep], K, D)
            if result:
                T[i], stats[i] = result
                break
    good = stats[:, 0] > 0
    print(
        "registered",
        good.sum(),
        "median",
        np.median(stats[good], axis=0),
        "elapsed",
        time.monotonic() - start,
        "peak",
        psutil.Process().memory_info().peak_wset,
    )
    np.savez(
        root / "poses.npz",
        K=K,
        D=D,
        T=T,
        stats=stats,
        X=np.array(list(points.values())),
    )


if __name__ == "__main__":
    solve(*map(Path, sys.argv[1:3]))
