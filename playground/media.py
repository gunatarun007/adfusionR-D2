"""Local stream constraints shared by ingestion and verification."""

import json
import subprocess as sp
from fractions import Fraction
from pathlib import Path

import imageio_ffmpeg

HERE = Path(__file__).resolve().parent
PROBE = HERE / "node_modules/@ffprobe-installer/win32-x64/ffprobe.exe"
FF = imageio_ffmpeg.get_ffmpeg_exe()
MODEL = HERE.parent / "models/person.onnx"
ALTO = HERE.parent / "alto.png"


def read(path, *args):
    return json.loads(
        sp.check_output(
            [
                str(PROBE),
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-f",
                "mov",
                "-of",
                "json",
                *args,
                str(path),
            ],
            timeout=25,
            stderr=sp.PIPE,
        )
    )


LIMIT = 20


def trim_copy(path, rate, frames, audio):
    # End on complete video frames and AAC packets, including fractional rates.
    clip = path.with_name("excerpt.mp4")
    args = [
        FF,
        "-v",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file",
        "-f",
        "mov",
        "-i",
        str(path),
        "-t",
        str(LIMIT),
        "-map",
        "0:v:0",
        "-vf",
        f"trim=end_frame={frames}",
        "-r",
        str(rate),
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "veryfast",
        "-crf",
        "10",
        "-pix_fmt",
        "yuv420p",
    ]
    if audio:
        args += [
            "-map",
            "0:a:0",
            "-c:a",
            "copy",
            "-bsf:a",
            f"noise=drop='gt((pts+duration)*tb,{LIMIT})'",
        ]
    try:
        sp.run(
            [*args, "-movflags", "+faststart", str(clip)],
            check=True,
            timeout=150,
            stderr=sp.PIPE,
        )
        trimmed = metadata(clip)
        if (
            trimmed["frames"] != frames
            or trimmed["rate"] != str(rate)
            or trimmed["audio"] != audio
        ):
            raise ValueError("The excerpt did not preserve the frame rate or audio.")
        # Only replace the private upload in this job's directory.
        clip.replace(path)
        return trimmed
    except sp.SubprocessError as exc:
        raise ValueError(
            "FFmpeg could not trim this clip. Check that the MP4 is playable."
        ) from exc


def metadata(path, *, prepare_upload=False):
    try:
        d = read(path, "-show_format", "-show_streams")
        fmt = d["format"]
        streams = d["streams"]
        videos = [s for s in streams if s["codec_type"] == "video"]
        audio = [s for s in streams if s["codec_type"] == "audio"]
        if len(videos) != 1 or fmt.get("tags", {}).get("major_brand", "").strip() in (
            "qt",
            "3gp4",
        ):
            raise ValueError("Choose an MP4 with a single video track.")
        v = videos[0]
        duration = max(float(s.get("duration", 0)) for s in [fmt, *streams])
        if not 0 < duration or (duration > LIMIT and not prepare_upload):
            raise ValueError(
                "Video duration is invalid or exceeds the 20-second limit."
            )
        w, h = v["width"], v["height"]
        if max(w, h) > 1366 or min(w, h) > 720:
            raise ValueError("Above 720p. Use up to 1366 × 720 or 720 × 1366.")
        if min(w, h) < 160 or w % 2 or h % 2:
            raise ValueError("Use even dimensions with both sides at least 160 px.")
        if v["codec_name"] != "h264" or v.get("pix_fmt") not in ("yuv420p", "yuvj420p"):
            raise ValueError("Use browser-compatible H.264 MP4 with 8-bit 4:2:0 video.")
        if len(audio) > 1 or any(s["codec_name"] != "aac" for s in audio):
            raise ValueError("Use one AAC audio track or a silent MP4.")
        if (
            any(s.get("rotation", 0) for s in v.get("side_data_list", []))
            or int(v.get("tags", {}).get("rotate", 0))
            or v.get("sample_aspect_ratio", "1:1") != "1:1"
        ):
            raise ValueError(
                "Export upright square pixels. Rotation metadata and anamorphic video are unsupported."
            )
        rate = Fraction(v["avg_frame_rate"])
        if rate <= 0:
            raise ValueError("The video frame rate must be positive.")
        if any(abs(float(s.get("start_time", 0))) > 0.001 for s in [v, *audio]):
            raise ValueError("Export the MP4 with video and audio starting at zero.")
        trim = duration > LIMIT
        pts = sorted(
            int(p["pts"])
            for p in read(
                path,
                *(["-read_intervals", f"%+{LIMIT + 1}"] if trim else []),
                "-select_streams",
                "v:0",
                "-show_entries",
                "packet=pts",
            )["packets"]
        )
        # Fragmented MP4s can omit nb_frames. Reuse the timestamp scan, which
        # includes a second of lookahead for reordered frames on long uploads.
        count = v.get("nb_frames")
        n = len(pts) if count in (None, "N/A", "0", 0) else int(count)
        if trim:
            n = min(n, int(LIMIT * rate))
            pts = pts[:n]
        if n < 3:
            raise ValueError(
                "At least three frames with readable timestamps are required."
            )
        step = 1 / (rate * Fraction(v["time_base"]))
        if len(pts) != n or any(abs(t - i * step) > 1 for i, t in enumerate(pts)):
            raise ValueError(
                "This clip needs a constant frame rate. Variable or broken timestamps detected."
            )
        if trim:
            return {
                **trim_copy(path, rate, n, bool(audio)),
                "original_duration": duration,
            }
        return {
            "width": w,
            "height": h,
            "frames": n,
            "rate": str(rate),
            "fps": round(float(rate), 3),
            "duration": duration,
            "audio": bool(audio),
        }
    except (
        sp.SubprocessError,
        KeyError,
        TypeError,
        ZeroDivisionError,
        json.JSONDecodeError,
    ) as exc:
        raise ValueError(
            "FFprobe could not verify this MP4. Check the file and its timestamps."
        ) from exc


def audio_hash(path):
    return sp.check_output(
        [
            FF,
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-map",
            "0:a",
            "-c",
            "copy",
            "-f",
            "hash",
            "-",
        ],
        timeout=30,
    )
