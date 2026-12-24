"""Recreate the locked benchmark excerpts from their licensed sources."""

import argparse
import json
import shutil
import subprocess as sp
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from benchmark import FF, digest


def prepare(root, items):
    folder = root / "originals"
    folder.mkdir(exist_ok=True, parents=True)
    for entry in items:
        key = entry["id"]
        if (
            not key.isalnum()
            or urlparse(entry["url"]).hostname != "upload.wikimedia.org"
        ):
            raise ValueError("Expected Commons source and plain clip ID")
        target = folder / (key + ".mp4")
        if target.exists():
            if digest(target) != entry["excerpt_sha256"]:
                raise ValueError("Unexpected existing excerpt " + key)
            continue
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            raw = Path(temp) / "original.media"
            req = Request(
                entry["url"],
                headers={
                    "User-Agent": "AdFusionResearch/0.3 (licensed media evaluation)"
                },
            )
            with urlopen(req, timeout=90) as stream, raw.open("wb") as f:
                shutil.copyfileobj(stream, f)
            if digest(raw) != entry["source_sha256"]:
                raise ValueError("Commons original changed " + key)
            out = Path(temp) / "excerpt.mp4"
            filters = r"scale=trunc(min(1920\,iw)/32)*32:trunc(min(1920\,iw)/32)*18,setsar=1,setpts=PTS-STARTPTS"
            sp.run(
                [
                    FF,
                    "-loglevel",
                    "error",
                    "-y",
                    "-threads",
                    "3",
                    "-ss",
                    str(entry["start"]),
                    "-i",
                    str(raw),
                    "-t",
                    "10",
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0?",
                    "-vf",
                    filters,
                    "-fps_mode",
                    "cfr",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "4",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "23",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    str(out),
                ],
                check=True,
            )
            if digest(out) != entry["excerpt_sha256"]:
                raise ValueError("Encoder mismatch " + key)
            shutil.copyfile(out, target)
        time.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    a = parser.parse_args()
    prepare(
        a.root,
        json.loads((a.root / "benchmark_manifest.json").read_text(encoding="utf8")),
    )
