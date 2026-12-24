"""Known cameras, map correspondences and occluder silhouette. Tests projection not feature discovery."""

from render import *

rng = np.random.default_rng(613)
K = np.array([[590.0, 0, 480], [0, 590, 270], [0, 0, 1]])
D = np.zeros(4)
X = rng.uniform([-6, -2, 3], [7, 2, 11], (1500, 3))
X[:500, 2] = 7
X[500:1000, 0] = 3
art = cv.imread("alto.png")
r = art.shape[1] / art.shape[0]
anchor = np.array([[-r, -1, 7], [r, -1, 7], [r, 1, 7], [-r, 1, 7]])


def quad(x0, z0, x1, z1):
    return np.array([[x0, -2, z0], [x1, -2, z1], [x1, 2, z1], [x0, 2, z0]], float)


def main(root):
    movie = writer(root / "controlled.mp4", 1920, 540, 30)
    errors = []
    last = None
    changes = []
    states = []
    trajectory = []
    leak = 0
    for i in range(240):
        phase = np.pi * i / 239
        C = np.array([1.6 * np.sin(2 * phase), 0, 2.4 * np.sin(phase) ** 2])
        R = cv.Rodrigues(np.array([0.0, 1.14 * np.sin(phase) ** 10, 0]))[0]
        T = np.column_stack([R, -R @ C])
        im = np.full((540, 960, 3), 212, "uint8")
        for wall, color in [
            (quad(-8, 7, 3, 7), (195, 200, 208)),
            (quad(3, 1, 3, 7), (155, 167, 178)),
        ]:
            if ((wall - C) @ R[2] > 0).all():
                cv.fillConvexPoly(im, np.int32(project(wall, T, K, D)), color)
        p = project(X, T, K, D)
        ids = ((X - C) @ R[2] > 0) & (p.min(1) > 0) & (p[:, 0] < 960) & (p[:, 1] < 540)
        for point in p[ids][:120]:
            cv.circle(im, tuple(np.int32(point)), 2, (143, 140, 137), -1)
        # Known moving occluder; never part of the map.
        mask = np.zeros((540, 960), "uint8")
        x = int((i - 22) * 19)
        cv.rectangle(mask, (x - 80, 200), (x + 80, 540), 1, -1)
        cv.circle(mask, (x, 160), 55, 1, -1)
        im[mask > 0] = (65, 70, 80)
        a = p[ids]
        b = a + rng.normal(0, 0.18, a.shape)
        b[::30] += 18
        solved = pose(X[ids], b.astype("f"), K, D) if not 165 <= i < 172 else None
        result = im.copy()
        state = "RELOCALIZING"
        if solved:
            estimate, stats = solved
            trajectory.append(np.linalg.norm(-estimate[:, :3].T @ estimate[:, 3] - C))
            q = project(anchor, estimate, K, D)
            truth = project(anchor, T, K, D)
            state = "OUT_OF_VIEW"
            if ((anchor - C) @ R[2] > 0).all() and cv.intersectConvexConvex(
                q.astype("f"), np.float32([[0, 0], [959, 0], [959, 539], [0, 539]])
            )[0] > 0:
                errors.extend(np.linalg.norm(q - truth, axis=1))
                state = (
                    "OCCLUDED"
                    if (
                        cv.fillConvexPoly(np.zeros_like(mask), np.int32(q), 1) * mask
                    ).any()
                    else "TRACKED"
                )
                result = paint(result, q, art, mask.astype("f"))
                leak += np.count_nonzero(result[mask > 0] != im[mask > 0])
                if state == "TRACKED" and q.min() > 0 and q[:, 0].max() < 960:
                    crop = cv.warpPerspective(
                        result,
                        cv.getPerspectiveTransform(
                            truth.astype("f"),
                            np.float32([[0, 0], [79, 0], [79, 99], [0, 99]]),
                        ),
                        (80, 100),
                    )[5:-5, 5:-5].astype(float)
                    if last is not None and last[0] == i - 1:
                        changes.append(abs(crop - last[1]).mean())
                    last = i, crop
        states.append(state)
        movie.send(np.hstack([im, result]))
    movie.close()
    print(
        "states",
        [(k, len(list(g))) for k, g in itertools.groupby(states)],
        "anchor",
        np.percentile(errors, [50, 95, 100]),
        "position",
        np.percentile(trajectory, [50, 95]),
        "MAE",
        np.mean(changes),
        "leak",
        leak,
    )
    assert (
        states[-1] == "TRACKED"
        and len(set(states)) == 4
        and np.percentile(errors, 95) < 1
        and not leak
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
