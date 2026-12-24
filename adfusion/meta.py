"""Optional Meta Responses adapter. No network on default settings."""

import asyncio
import json
import math
import os
from contextlib import aclosing

import cv2 as cv
import numpy as np

CONCEPTS = ("wall", "person", "furniture", "poster", "plant")


def estimate(n):
    return round(n * len(CONCEPTS) * 0.20 / 1000, 8)


def hosted(src, n, cache, budget=0):
    root = cache / "sam31-v1"
    if (root / "complete").exists():
        return root
    price = estimate(n)
    print("Estimated USD for all concepts", price)
    if n <= 0 or not math.isfinite(budget) or budget < price:
        raise PermissionError("Insufficient authorized budget. No upload.")
    if not os.getenv("MODEL_API_KEY"):
        raise RuntimeError("Missing MODEL_API_KEY")
    if src.suffix.lower() != ".mp4":
        raise ValueError("MP4 required")
    root.mkdir(exist_ok=True)
    asyncio.run(request(src, n, root))
    return root


async def events(stream, log):
    seen = set()
    async for item in stream:
        e = item.model_dump(mode="json")
        log.write(json.dumps(e) + "\n")
        lane = tuple(e.get(k) for k in ("item_id", "output_index", "content_index"))
        if e["type"] == "response.output_text.done":
            if lane in seen:
                continue
            seen.add(lane)
        yield e
        part = e.get("part") or {}
        if (
            e["type"] == "response.content_part.done"
            and part.get("type") == "output_text"
            and lane not in seen
        ):
            seen.add(lane)
            yield {
                "type": "response.output_text.done",
                "item_id": lane[0],
                "output_index": lane[1],
                "content_index": lane[2],
                "text": part["text"],
            }


async def request(src, n, root):
    from meta_sam_parser import (
        decode_mask_to_raster,
        parse_responses_stream,
        video_segmentation_format,
    )
    from openai import AsyncOpenAI

    v = cv.VideoCapture(str(src))
    w, h = int(v.get(3)), int(v.get(4))
    v.release()
    async with AsyncOpenAI(
        base_url="https://api.meta.ai/v1",
        api_key=os.environ["MODEL_API_KEY"],
        max_retries=0,
    ) as api:
        with src.open("rb") as f:
            upload = await api.files.create(
                file=(src.name, f, "video/mp4"), purpose="user_data"
            )
        for i in range(n):
            cv.imwrite(str(root / f"{i}.png"), np.zeros((h, w), "uint8"))
        walls = np.zeros((h, w), "uint32")
        for concept in CONCEPTS:
            content = [
                {"type": "input_text", "text": concept},
                {"type": "input_video", "file_id": upload.id},
            ]
            stream = await api.responses.create(
                model="sam-3.1",
                stream=True,
                input=[{"type": "message", "role": "user", "content": content}],
            )
            with (root / (concept + ".jsonl")).open("w", encoding="utf8") as log:
                async with (
                    stream,
                    aclosing(events(stream, log)) as source,
                    parse_responses_stream(
                        source, video_segmentation_format()
                    ) as parser,
                ):
                    async for _ in parser:
                        pass
                    result = await parser.final_result()
            if result.outcome.status != "completed" or any(
                d.severity == "error" for d in result.diagnostics
            ):
                raise RuntimeError("Incomplete segmentation")
            for rec in result.records:
                if rec.kind != "mask":
                    continue
                i = rec.frame.frame_index
                if not 0 <= i < n:
                    raise ValueError("frame misalignment")
                mask = np.array(
                    list(decode_mask_to_raster(rec.mask)), dtype="uint8"
                ).reshape(rec.mask.height, rec.mask.width)
                mask = cv.resize(mask, (w, h), interpolation=cv.INTER_NEAREST) > 0
                if concept == "wall":
                    walls += mask
                else:
                    path = str(root / f"{i}.png")
                    im = cv.imread(path, 0)
                    im[mask] = 255
                    if not cv.imwrite(path, im):
                        raise OSError(path)
        if not walls.any():
            raise ValueError("No wall masks")
        if not cv.imwrite(
            str(root / "wall.png"), (walls >= n * 0.5).astype("uint8") * 255
        ):
            raise OSError("wall")
        (root / "complete").touch()
