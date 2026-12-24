"""Supervise one local director. A stopped job can never publish an export."""

import json, subprocess as sp, sys, time
import psutil
from .media import HERE


def kill_tree(proc):
    if proc.poll() is not None:
        return
    try:
        parent = psutil.Process(proc.pid)
        children = parent.children(recursive=True)
        parent.kill()
        for child in children:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(children, timeout=4)
    except psutil.NoSuchProcess:
        pass
    proc.wait(timeout=6)


def supervise(job, folder):
    t = time.monotonic()
    job.update(started=t, state="running", stage="Reading source")
    checkpoint = folder / "agent.json"
    result = None
    failure = "Director stopped before verification."
    proc = None
    try:
        if not job.get("cancel"):
            with (folder / "agent.log").open("w") as log:
                proc = sp.Popen(
                    [sys.executable, "-u", "-m", "playground.agent", str(folder)],
                    cwd=HERE.parent,
                    stdout=log,
                    stderr=log,
                )
                while proc.poll() is None:
                    if job.get("cancel") or time.monotonic() - t > 900:
                        failure = "Director exceeded the 15 minute limit."
                        kill_tree(proc)
                        break
                    if checkpoint.exists():
                        trace = json.loads(checkpoint.read_bytes())
                        job.update(agent=trace, stage=trace["current"])
                    time.sleep(0.18)
                if proc.returncode == 0:
                    result = json.loads((folder / "agent-result.json").read_bytes())
    except (ValueError, OSError, sp.SubprocessError, psutil.Error):
        failure = "Director supervision failed. See the local job log."
    finally:
        if proc is not None and proc.poll() is None:
            kill_tree(proc)
    if checkpoint.exists():
        job["agent"] = json.loads(checkpoint.read_bytes())
    if job.get("cancel"):
        result = dict(state="stopped", reason="Stopped by user. No export released.")
    if not result:
        result = dict(state="failed", reason=failure)
    if result["state"] == "done":
        trace = job["agent"]
        dest = folder / trace["published"]
        for name in ("geometry", "surface"):
            if (dest / (name + ".json")).is_file():
                result[name] = json.loads((dest / (name + ".json")).read_bytes())
    result.update(seconds=time.monotonic() - t, stage="Finished")
    if job.get("agent") and result["state"] in ("stopped", "failed"):
        job["agent"].update(
            state=result["state"], current="Finished", reason=result["reason"]
        )
    report = {**result, "meta": job["meta"], "agent": job.get("agent"), "mode": "agent"}
    (folder / "report.json").write_text(json.dumps(report, indent=2))
    job.update(result)
