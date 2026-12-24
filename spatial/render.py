from walls import *
import imageio_ffmpeg as ff


def writer(path, w, h, fps):
    g = ff.write_frames(
        str(path),
        (w, h),
        fps=fps,
        codec="libx264",
        pix_fmt_in="bgr24",
        macro_block_size=1,
        quality=8,
    )
    g.send(None)
    return g


def paint(im, q, art, blocked):
    h, w = art.shape[:2]
    H = cv.getPerspectiveTransform(
        np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]), q.astype("f")
    )
    x, y, r, t = cv.boundingRect(q.astype("f"))
    x0, y0 = max(x - 2, 0), max(y - 2, 0)
    roi = im[y0 : y + t + 2, x0 : x + r + 2]
    if not roi.size:
        return im
    S = np.array([[2, 0, -2 * x0], [0, 2, -2 * y0], [0, 0, 1]]) @ H
    a = cv.warpPerspective(
        cv.cvtColor(art, cv.COLOR_BGR2BGRA), S, (2 * roi.shape[1], 2 * roi.shape[0])
    )
    a = cv.resize(a, roi.shape[1::-1], interpolation=cv.INTER_AREA)
    alpha = (
        a[:, :, 3:] * 0.94 / 255 * (1 - blocked[y0 : y + t + 2, x0 : x + r + 2, None])
    )
    roi[:] = np.clip(
        roi * (1 - alpha)
        + a[:, :, :3] * 0.94 * (1 - blocked[y0 : y + t + 2, x0 : x + r + 2, None]),
        0,
        255,
    )
    return im


def previews(root):
    data = np.load(root / "poses.npz")
    K, D, T = [data[k] for k in ["K", "D", "T"]]
    rows = json.loads((root / "anchors.json").read_text())
    art = cv.imread(
        str(
            root.parent / "art.png"
            if (root.parent / "art.png").exists()
            else "alto.png"
        )
    )
    cap = cv.VideoCapture(
        str(
            (root if (root / "motion_original.mp4").exists() else root.parent)
            / "motion_original.mp4"
        )
    )
    net = cv.dnn.readNetFromONNX("models/person.onnx")
    sheet = []
    for k, c in enumerate(rows):
        start, end = c["start"], c["end"]
        cap.set(1, start)
        movie = writer(root / f"draft{k}.mp4", 960, 540, cap.get(5))
        compare = writer(root / f"comparison{k}.mp4", 1920, 540, cap.get(5))
        pics = []
        for i in range(start, end):
            im = cv.resize(cap.read()[1], (960, 540), interpolation=cv.INTER_AREA)
            q = project(c["world"], T[i], K, D)
            net.setInput(
                cv.dnn.blobFromImage(
                    im, 1 / 127.5, (192, 192), (127.5,) * 3, swapRB=True
                )
            )
            prob = cv.resize(net.forward()[0, 1], im.shape[1::-1])
            blocked = cv.GaussianBlur(
                cv.dilate(np.float32(prob > 0.35), None, iterations=3), (7, 7), 1.2
            )
            result = paint(im.copy(), q, art, blocked)
            movie.send(result)
            compare.send(np.hstack([im, result]))
            if i in (start, (start + end) // 2, end - 1):
                pics.append(cv.resize(result, (400, 225)))
        movie.close()
        compare.close()
        sheet.append(np.hstack(pics))
    if sheet:
        cv.imwrite(str(root / "sheet.jpg"), np.vstack(sheet))


if __name__ == "__main__":
    previews(Path(sys.argv[1]))
