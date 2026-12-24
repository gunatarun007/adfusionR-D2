from walls import *

root = Path(sys.argv[1])
d = np.load(root / "poses.npz")
T, K, D = d["T"], d["K"], d["D"]
C = -np.einsum("nji,nj->ni", T[:, :, :3], T[:, :, 3])
good = np.flatnonzero(np.isfinite(C[:, 0]))
turns = [
    np.degrees(np.linalg.norm(cv.Rodrigues(T[i, :, :3] @ T[i - 1, :, :3].T)[0]))
    for i in good
    if i - 1 in good
]
print(
    "turns",
    np.percentile(turns, [50, 95]),
    "step",
    np.nanmedian(np.linalg.norm(np.diff(C, axis=0), axis=1)),
    "net",
    np.linalg.norm(C[good[-1]] - C[good[0]]),
)
for k, c in enumerate(json.loads((root / "anchors.json").read_text())):
    cap = cv.VideoCapture(
        str(
            (root if (root / "motion_original.mp4").exists() else root.parent)
            / "motion_original.mp4"
        )
    )
    cap.set(1, c["start"])
    draft = cv.VideoCapture(str(root / f"draft{k}.mp4"))
    errors = []
    flick = []
    traces = []
    for i in range(c["start"], c["end"]):
        g = cv.cvtColor(
            cv.resize(cap.read()[1], (960, 540), interpolation=cv.INTER_AREA),
            cv.COLOR_BGR2GRAY,
        )
        q = project(c["world"], T[i], K, D).astype("f")
        H = cv.getPerspectiveTransform(
            q, np.float32([[0, 0], [79, 0], [79, 99], [0, 99]])
        )
        crop = cv.warpPerspective(draft.read()[1], H, (80, 100))[5:-5, 5:-5].astype(
            float
        )
        if i > c["start"]:
            area = cv.fillConvexPoly(np.zeros_like(g), np.int32(prev), 1)
            a = cv.goodFeaturesToTrack(last, 200, 0.001, 4, mask=area)
            if a is not None:
                b, ok, e = cv.calcOpticalFlowPyrLK(last, g, a, None)
                back, ok2, _ = cv.calcOpticalFlowPyrLK(g, last, b, None)
                keep = (
                    (ok[:, 0] > 0)
                    & (ok2[:, 0] > 0)
                    & (np.linalg.norm(a - back, axis=2)[:, 0] < 0.8)
                    & (e[:, 0] < 13)
                )
                err = (
                    cv.perspectiveTransform(a, cv.getPerspectiveTransform(prev, q)) - b
                )[keep, 0]
                if len(err) >= 6:
                    errors.append(np.median(np.linalg.norm(err, axis=1)))
                    traces.append(np.median(err, axis=0))
            flick.append(abs(old - crop).mean())
        old, last, prev = crop, g, q
    print(
        k,
        "pairs",
        len(errors),
        "flow med/p95",
        np.percentile(errors or [np.nan], [50, 95]),
        "accum residual",
        np.linalg.norm(np.sum(traces, axis=0)),
        "MAE",
        np.mean(flick),
    )
