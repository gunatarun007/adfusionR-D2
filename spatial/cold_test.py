"""Offline HTTP regression. Only the cloud decision source is replaced.
Use one disposable loopback server per cold start. No changes to the live server."""

import json, sys, time, threading, socket, subprocess, os
from pathlib import Path


def replay(folder):
    from playground import agent

    actions = json.loads((folder / "offline-actions.json").read_text())
    seen = set()

    def decide(self, state, photos, names, checkpoint):
        if actions:
            tool, args = actions.pop(0)
            if tool not in names:
                raise RuntimeError("Recorded action not available: " + tool)
            return tool, args
        # The failed recording ends without a candidate. Exercise newly
        # available paths in engine rank order, without any coordinates.
        if "try_spatial_anchor" in names and state.get("untried_spatial_intervals"):
            return "try_spatial_anchor", {
                "anchor": next(iter(state["untried_spatial_intervals"]))
            }
        if state.get("candidate"):
            for tool in [
                "relocalize_wall",
                "verify_recovery",
                "inspect_planes",
                "render_proof_10s",
            ]:
                if tool in names and tool not in seen:
                    seen.add(tool)
                    return tool, {}
            if "verify_full_render" in names:
                return "verify_full_render", dict(
                    candidate=state["candidate"],
                    reason="stable crops and consistent wall perspective",
                )
        return "decline", dict(reason="insufficient evidence")

    def blocked(*args, **kwargs):
        raise RuntimeError("Cloud inference disabled in regression")

    agent.DirectorSession._send = blocked
    agent.DirectorSession.decide = decide
    agent.run(folder)


def run(src, trace, out):
    import requests, uvicorn
    from playground import server, agent_host

    out.mkdir(parents=True, exist_ok=False)

    class OfflineProcess:
        def __getattr__(self, name):
            return getattr(subprocess, name)

        def Popen(self, args, **kwargs):
            assert args[2:4] == ["-m", "playground.agent"]
            return subprocess.Popen(
                [args[0], "-m", "spatial.cold_test", "worker", str(args[4])], **kwargs
            )

    agent_host.sp = OfflineProcess()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    url = "http://127.0.0.1:" + str(sock.getsockname()[1])
    app = uvicorn.Server(uvicorn.Config(server.app, log_level="error"))
    th = threading.Thread(target=app.run, kwargs=dict(sockets=[sock]), daemon=True)
    th.start()
    while not app.started:
        time.sleep(0.05)
    session = requests.Session()
    session.trust_env = False
    actions = []
    for step in json.loads(trace.read_bytes())["agent"]["steps"]:
        if step.get("origin") != "automatic observation":
            actions.append([step["tool"], step["args"]])
        if step["tool"] == "inspect_spatial_map":
            break
    assert actions[-1][0] == "inspect_spatial_map"
    with src.open("rb") as f:
        r = session.post(
            url + "/api/clips", files={"video": (src.name, f, "video/mp4")}
        )
        r.raise_for_status()
    key = r.json()["key"]
    folder = server.RUNS / key
    (out / "job.txt").write_text(key)
    assert not (folder / "spatial").exists()
    (folder / "offline-actions.json").write_text(json.dumps(actions))
    endpoint = url + "/api/clips/" + key
    r = session.post(
        endpoint + "/generate",
        data=dict(
            mode="agent",
            limit=16,
            spatial="true",
            paid="false",
            consent="true",
            cap=0.5,
        ),
        headers={"Origin": url, "X-AdFusion-Generate": "1"},
    )
    r.raise_for_status()
    last = None
    while True:
        job = session.get(endpoint).json()
        if last != job["stage"]:
            last = job["stage"]
            print(key, last, flush=True)
        if job["state"] not in ("queued", "running"):
            break
        time.sleep(0.6)
    (out / "result.json").write_text(json.dumps(job, indent=2))
    if job["state"] == "done":
        r = session.get(url + "/api/media/" + key + "/result")
        r.raise_for_status()
        (out / "result.mp4").write_bytes(r.content)
    print(job["state"], job.get("reason"), flush=True)
    app.should_exit = True
    th.join(6)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        replay(Path(sys.argv[2]))
    else:
        run(*map(Path, sys.argv[1:]))
