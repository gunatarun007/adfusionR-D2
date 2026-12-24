from poses import *
import itertools, json


def runs(ids):
    for flag, items in itertools.groupby(range(len(ids)), lambda i: ids[i]):
        if flag:
            yield list(items)


def fit(X, up, eps):
    rng = np.random.default_rng(32)
    for _ in range(8):
        if len(X) < 20:
            return
        a, b, c = X[rng.integers(len(X), size=(3, 2400))]
        n = np.cross(a - b, a - c)
        n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-10)
        votes = (np.abs((n * a).sum(1)[:, None] - n @ X.T) < eps).sum(1)
        votes[(abs(n @ up) > 0.22) | (np.linalg.norm(n, axis=1) < 0.99)] = 0
        j = votes.argmax()
        if votes[j] < 20:
            return
        use = abs((X - a[j]) @ n[j]) < eps
        for k in range(3):
            o = X[use].mean(0)
            normal = np.linalg.svd(X[use] - o, full_matrices=False)[2][-1]
            use = abs((X - o) @ normal) < eps
        yield o, normal, X[use]
        X = X[~use]


def candidates(root):
    data = np.load(root / "poses.npz")
    K, D, T, X = [data[k] for k in ["K", "D", "T", "X"]]
    valid = np.isfinite(T[:, 0, 0])
    up = np.mean(T[valid, 1, :3], 0)
    up /= np.linalg.norm(up)
    C = -np.einsum("nji,nj->ni", T[:, :, :3], T[:, :, 3])
    masks = {}
    votes = np.zeros((2, len(X)))
    for f in sorted((root / "frames").glob("*.mask.jpg")):
        i = int(f.name.split(".")[0])
        if not valid[i]:
            continue
        mask = cv.resize(cv.imread(str(f), 0), (960, 540)) > 200
        masks[i] = mask
        x, y = np.rint(project(X, T[i], K, D)).astype(int).T
        ok = (
            ((X - C[i]) @ T[i, 2, :3] > 0) & (x >= 0) & (x < 960) & (y >= 0) & (y < 540)
        )
        votes[0, ok] += 1
        votes[1, ok] += mask[y[ok], x[ok]]
    keep = (votes[0] >= 2) & (votes[1] >= votes[0] * 0.6)
    depth = np.median([np.min(np.linalg.norm(C[valid] - x, axis=1)) for x in X])
    print("semantic", keep.sum(), "scale", depth)
    cap = cv.VideoCapture(
        str(
            (root if (root / "motion_original.mp4").exists() else root.parent)
            / "motion_original.mp4"
        )
    )
    min_span = max(3, round(cap.get(5)))
    cap.release()
    out = []
    art = cv.imread(
        str(
            root.parent / "art.png"
            if (root.parent / "art.png").exists()
            else "alto.png"
        )
    )
    ratio = art.shape[1] / art.shape[0]
    for idx, (o, n, P) in enumerate(fit(X[keep], up, depth * 0.035)):
        if np.median((C[valid] - o) @ n) < 0:
            n = -n
        u = np.cross(n, up)
        u /= np.linalg.norm(u)
        v = np.cross(u, n)
        basis = np.stack([u, v])
        hull = cv.convexHull(((P - o) @ basis.T).astype("f"))
        print(idx, len(P), o.round(3), n.round(3), cv.contourArea(hull))
        best = None
        for p in P:
            for height in depth * np.array([0.6, 0.4, 0.28]):
                center = (p - o) @ basis.T
                coords = (
                    center
                    + np.array([[-ratio, -1], [ratio, -1], [ratio, 1], [-ratio, 1]])
                    * height
                    / 2
                )
                if min(cv.pointPolygonTest(hull, tuple(x), False) for x in coords) < 0:
                    continue
                quad = o + coords @ basis
                use = (
                    valid
                    & (
                        ((quad[None] - C[:, None]) * T[:, None, 2, :3]).sum(2).min(1)
                        > depth * 0.15
                    )
                    & ((C - o) @ n > 0)
                )
                Q = np.full((len(T), 4, 2), np.nan)
                for i in np.flatnonzero(use):
                    q = project(quad, T[i], K, D)
                    if (
                        q.min() < 0
                        or q[:, 0].max() > 959
                        or q[:, 1].max() > 539
                        or np.ptp(q[:, 0]) < 30
                        or np.ptp(q[:, 1]) < 60
                    ):
                        use[i] = False
                        continue
                    Q[i] = q
                for seq in runs(use):
                    if len(seq) < min_span:
                        continue
                    samples = [i for i in seq if i in masks]
                    if len(samples) < 2:
                        continue

                    def clear(i):
                        area = cv.fillConvexPoly(
                            np.zeros((540, 960), np.uint8), np.int32(Q[i]), 1
                        )
                        return cv.mean(masks[i].astype("uint8"), mask=area)[0]

                    if min(map(clear, samples)) < 0.992:
                        continue
                    score = np.sqrt(
                        np.median([cv.contourArea(q.astype("f")) for q in Q[seq]])
                    ) * len(seq)
                    if best is None or score > best[0]:
                        best = (
                            score,
                            dict(
                                plane=idx,
                                normal=n.tolist(),
                                support=len(P),
                                world=quad.tolist(),
                                start=seq[0],
                                end=seq[-1] + 1,
                            ),
                        )
        if best:
            out.append(best)
    print([(s, c["start"], c["end"]) for s, c in out])
    (root / "anchors.json").write_text(
        json.dumps(
            [c for s, c in sorted(out, reverse=True, key=lambda x: x[0])], indent=2
        )
    )


if __name__ == "__main__":
    candidates(Path(sys.argv[1]))
