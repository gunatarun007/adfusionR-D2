"""Loopback credential management. Responses never contain provider bodies or credentials."""

import time
from threading import Lock
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from . import luna_api as api

router = APIRouter()
guard = Lock()


def reply(message, code=200, **extra):
    return JSONResponse(
        dict(message=message, **extra),
        status_code=code,
        headers={"Cache-Control": "no-store"},
    )


@router.get("/api/provider")
def provider_status(paid: bool = False):
    return status(paid=paid)


@router.get("/api/billing")
def billing(default_only: bool = False):
    import os

    default = os.getenv("ADFUSION_PAID_SESSION") == "1"
    if default_only:
        return reply("Session", paid=default)
    try:
        s = api.Session([], True)
        d = s._send(credits=True)["data"]
        return reply(
            "Credits",
            paid=default,
            credits=max(0, d["total_credits"] - d["total_usage"]),
        )
    except Exception:
        return reply("Credits unavailable", paid=default)


def status(fresh=False, paid=False):
    try:
        key = api.credential()
        if api.STOP.exists():
            if api.STOP.read_text() != api.QUOTA:
                return reply(
                    "Accounting safety stop active. Provider requests disabled.", 409
                )
            if not paid:
                return reply(api.QUOTA, 429)
        if not paid and api.quota_path(key).exists():
            if not paid:
                return reply(api.QUOTA, 429)
        if not fresh and last and last[0] == (api.quota_path(key), paid):
            return last[1]
        return reply("Key configured · Connection untested")
    except api.Unavailable as exc:
        return reply(str(exc), 400)
    except Exception:
        return reply("Unable to read Windows settings.", 500)


last = None
cooldowns = {}


def probe(session, checks):
    import json, secrets
    import numpy as np
    import cv2 as cv

    session.check_route(checks)
    count = secrets.choice([1, 2, 3, 4])
    im = np.full((96, 320, 3), 255, np.uint8)
    for i in range(count):
        cv.circle(im, (40 + i * 80, 48), 22, (0, 0, 0), -1)
    body = dict(
        model=session.model,
        max_tokens=256,
        tool_choice="required",
        messages=[
            dict(
                role="user",
                content=[
                    dict(
                        type="text",
                        text="Count black circles in this picture. Return the count with report_count.",
                    ),
                    api.image(im),
                ],
            )
        ],
        tools=[
            dict(
                type="function",
                function=dict(
                    name="report_count",
                    description="Report the observed count",
                    strict=True,
                    parameters=dict(
                        type="object",
                        properties=dict(count=dict(type="integer")),
                        required=["count"],
                        additionalProperties=False,
                    ),
                ),
            )
        ],
    )
    result = session._send(body)
    usage = result.get("usage") or {}
    cost = usage.get("cost")
    if (
        type(cost) not in (int, float)
        or (not session.paid and cost != 0)
        or usage.get("is_byok")
        or result.get("model") not in (api.MODEL, api.MODEL.removesuffix(":free"))
    ):
        api.halt("Unverified free model or cost. Review the account.")
    checks["Usage"] = f"{usage.get('total_tokens', 'Unknown')} tokens · ${cost:.9f}"
    calls = ((result.get("choices") or [{}])[0].get("message") or {}).get(
        "tool_calls"
    ) or []
    if (
        len(calls) != 1
        or calls[0].get("type") != "function"
        or calls[0].get("function", {}).get("name") != "report_count"
    ):
        raise api.Unavailable(
            "Native tool call missing or invalid. Retest the selected route."
        )
    checks["Native tools"] = "Function call received"
    try:
        answer = json.loads(calls[0]["function"]["arguments"])
    except (TypeError, KeyError, ValueError):
        raise api.Unavailable("Tool arguments are not valid JSON.") from None
    if (
        not isinstance(answer, dict)
        or type(answer.get("count")) is not int
        or answer != {"count": count}
    ):
        raise api.Unavailable(
            "Image verification failed. Luna did not identify the test pattern."
        )
    checks["Image inference"] = "Synthetic pattern verified"


def change(action, key, paid=False):
    global last
    if not guard.acquire(False):
        return reply("Another settings operation is running.", 409)
    checks = dict.fromkeys(
        [
            "Authentication",
            "Model" if paid else "Free alias",
            "Pricing",
            "Data policy",
            "Image inference",
            "Native tools",
        ],
        "Not tested",
    )
    prefix = ""
    try:
        if action == "save":
            api.replace_key(key)
            prefix = "Key saved. "
        current = status(fresh=True, paid=paid)
        if current.status_code != 200:
            return current
        token = (api.quota_path(api.credential()), paid)
        if time.monotonic() < cooldowns.get(token, 0):
            return reply(prefix + "Wait 30 seconds between connection tests.", 429)
        cooldowns[token] = time.monotonic() + 30
        session = api.Session([], paid, 0.50)
        session.timeout = (8, 45)
        try:
            probe(session, checks)
            response = reply(
                prefix + "Connected · " + session.model,
                connected=True,
                checks=checks,
            )
        except api.Unavailable as exc:
            message = str(exc)
            if "HTTP 401" in message or "HTTP 403" in message:
                message += " Check key validity and permissions."
            response = reply(
                prefix + message, 429 if message == api.QUOTA else 502, checks=checks
            )
        last = (token, response)
        return response
    except Exception:
        return reply(
            prefix
            + "Unable to complete provider verification. Check Windows storage and provider availability.",
            502,
            checks=checks,
        )
    finally:
        guard.release()


@router.post("/api/provider/{action}")
async def settings(action: str, request: Request, paid: bool = False):
    if (
        action not in ("save", "test")
        or request.headers.get("origin") != "http://" + request.headers.get("host", "")
        or request.headers.get("x-adfusion-settings") != "1"
        or request.headers.get("content-type") != "text/plain"
    ):
        return reply("Local settings only.", 403)
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > 2048:
            return reply("Invalid key length.", 400)
        data.extend(chunk)
    if action == "save" and (len(data) < 8 or any(b < 33 or b > 126 for b in data)):
        return reply("Enter a valid key without whitespace.", 400)
    if action == "test" and data:
        return reply("Save your key before testing.", 400)
    return await run_in_threadpool(change, action, data.decode("ascii"), paid)
