#!/usr/bin/env python3
"""
OSG side of the dispatcher. Runs on the access point, inside one campaign folder.

    python osg_agent.py --commit <batch>   make an uploaded batch visible as jobs (called by CRC)
    python osg_agent.py --once             one pass: clean acked jobs, look at the queue, submit

One pass is safe to repeat or to kill at any point. A tmux loop calls --once every few minutes
(see bin/dispatch.sh). Nothing here contacts CRC: CRC reads state/status.tsv and collects results.

Campaign folder:
    config.json            limits, written by CRC
    staging/<batch>/       uploads in progress (rsync from CRC)
    jobs/<job_id>/task/    a copy of the YARP task folder; the job runs from here
    jobs/<job_id>/ticket.json, job.json (HTCondor id), result.json + manifest.sha256 (when finished)
    acks/*.txt             job ids CRC has verified; their folders are deleted
    state/status.tsv, heartbeat, agent.log

Needs YARP with the HTCondor scheduler on PYTHONPATH: the submit file is written by YARP's own
HTCondorJobManager, so a job submitted here is identical to one YARP would submit directly.
"""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
JOBS, STAGING, ACKS, STATE = BASE / "jobs", BASE / "staging", BASE / "acks", BASE / "state"
JOB_STATUS = {"1": "IDLE", "2": "RUNNING", "3": "REMOVED", "4": "COMPLETED", "5": "HELD", "6": "TRANSFERRING", "7": "SUSPENDED"}
HOLD_MEMORY = "34"   # HTCondor hold code: memory usage exceeded the request

DEFAULTS = {
    "max_dir_gb": 20,            # stop submitting while this campaign folder is larger than this
    "max_resubmit": 1,           # resubmit a job that was removed after being held, this many times
    "memory_factor": 1.5,        # on a memory hold: multiply the request by this and release ...
    "memory_cap_mb": 32000,      # ... up to this
    "max_memory_raises": 3,
}


def log(msg):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write_json(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        return 1, "", str(e)


def config():
    return {**DEFAULTS, **(read_json(BASE / "config.json") or {})}


def dir_gb(path):
    rc, out, _ = run(["du", "-sk", str(path)], timeout=300)
    return int(out.split()[0]) / 1e6 if rc == 0 and out.split() else 0.0


def commit(batch):
    """Move an uploaded batch from staging/ into jobs/. A job without READY is never submitted."""
    src = STAGING / batch
    listing = read_json(src / "_batch.json")
    if listing is None:
        sys.exit(f"no readable _batch.json in {src}")
    for ticket in listing:
        job_dir = JOBS / ticket["job_id"]
        if (job_dir / "READY").exists():
            continue                                   # committed by an earlier, interrupted call
        if not (src / ticket["job_id"]).is_dir():
            sys.exit(f"batch {batch}: folder for {ticket['job_id']} is missing")
        job_dir.mkdir(parents=True, exist_ok=True)
        if (job_dir / "task").exists():
            shutil.rmtree(job_dir / "task")
        os.replace(src / ticket["job_id"], job_dir / "task")
        write_json(job_dir / "ticket.json", ticket)
        (job_dir / "READY").touch()
    shutil.rmtree(src, ignore_errors=True)
    print(f"committed {len(listing)} job(s) from {batch}")


def process_acks():
    for ack in sorted(ACKS.glob("*.txt")):
        for job_id in ack.read_text().split():
            job_dir = JOBS / job_id
            if job_dir.parent == JOBS and job_dir.is_dir():     # only ever a direct child of jobs/
                shutil.rmtree(job_dir)
                log(f"cleaned {job_id}")
        ack.unlink()


def queue_snapshot():
    """{'cluster.proc': {...}} for this user's jobs, or None if the queue cannot be read."""
    rc, out, err = run(["condor_q", os.environ.get("USER", ""), "-af", "ClusterId", "ProcId", "JobStatus",
                        "HoldReasonCode", "RequestMemory", "HoldReason"])
    if rc != 0:
        log(f"condor_q failed, leaving job states as they are: {err.strip()[:200]}")
        return None
    snap = {}
    for line in out.splitlines():
        f = line.split(None, 5)
        if len(f) >= 5:
            snap[f"{f[0]}.{f[1]}"] = {"status": f[2], "hold_code": f[3], "request_memory": f[4],
                                      "hold_reason": f[5] if len(f) > 5 else ""}
    return snap


def history(condor_id):
    """
    How the job ended. `condor_id` is "cluster.proc", or just "cluster" when YARP submitted several
    jobs at once (one per run folder). For a cluster: "removed" only if every job was removed, and
    the per-job records are kept under "jobs".
    """
    rc, out, _ = run(["condor_history", condor_id, "-af", "ProcId", "JobStatus", "ExitCode", "NumJobStarts",
                      "NumHolds", "RemoteWallClockTime", "LastRemoteHost"], timeout=300)
    keys = ["proc", "status", "exit_code", "starts", "holds", "wall_s", "host"]
    jobs = [dict(zip(keys, line.split())) for line in out.splitlines() if len(line.split()) >= 6] if rc == 0 else []
    if not jobs:
        return {}
    if len(jobs) == 1:
        return jobs[0]
    statuses = {j["status"] for j in jobs}
    holds = max(int(j["holds"]) if j["holds"].isdigit() else 0 for j in jobs)
    return {"status": "3" if statuses == {"3"} else "4" if statuses == {"4"} else "mixed",
            "holds": str(holds), "jobs": jobs}


def write_manifest(job_dir):
    lines = []
    for path in sorted((job_dir / "task").rglob("*")):
        if path.is_file() and not path.is_symlink():
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            lines.append(f"{h.hexdigest()}  {path.relative_to(job_dir / 'task')}")
    tmp = job_dir / "manifest.sha256.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, job_dir / "manifest.sha256")


def image_missing(script):
    """The image a job script names, if it is a local path (or osdf:// path) that does not exist."""
    for line in script.read_text().splitlines():
        if line.startswith("#HTCONDOR +SingularityImage"):
            image = line.split("=", 1)[1].strip().strip('"')
            path = image[len("osdf://"):] if image.startswith("osdf://") else image
            return image if path.startswith("/") and not Path(path).exists() else None
    return None


def submit(job_dir, manager):
    ticket = read_json(job_dir / "ticket.json")
    script = job_dir / "task" / ticket["script"]
    missing = image_missing(script)
    if missing:
        return f"WAITING\t-\timage not found: {missing}"
    try:
        condor_id = manager.submit(script)
    except subprocess.CalledProcessError as e:
        return f"WAITING\t-\tcondor_submit failed: {(e.stderr or '').strip()[:150]}"
    job = read_json(job_dir / "job.json", {"resubmits": -1, "memory_raises": 0, "history": []})
    job.update(condor_id=condor_id, submitted_at=time.strftime("%Y-%m-%dT%H:%M:%S"), resubmits=job["resubmits"] + 1)
    job["history"].append(condor_id)
    write_json(job_dir / "job.json", job)
    log(f"submitted {job_dir.name} as {condor_id}")
    return f"IDLE\t{condor_id}\tsubmitted"


def once():
    from yarp.reaction.external.job_manager import HTCondorJobManager   # fails loudly if YARP is not on PYTHONPATH
    manager, cfg = HTCondorJobManager(), config()
    for d in (JOBS, STAGING, ACKS, STATE):
        d.mkdir(exist_ok=True)

    process_acks()
    snap = queue_snapshot()
    used_gb = dir_gb(BASE)
    paused = used_gb > cfg["max_dir_gb"]
    rows = []

    for job_dir in sorted(p for p in JOBS.iterdir() if (p / "READY").exists()):
        job_id = job_dir.name
        result, job = read_json(job_dir / "result.json"), read_json(job_dir / "job.json")
        if result:
            rows.append(f"{job_id}\tFINISHED\t{result.get('condor_id', '-')}\t{result.get('outcome', '')}")
            continue
        if not job:
            rows.append(f"{job_id}\t" + ("WAITING\t-\tsubmission paused: campaign folder over its size limit"
                                         if paused else submit(job_dir, manager)))
            continue
        condor_id = job["condor_id"]
        if snap is None:
            rows.append(f"{job_id}\tUNKNOWN\t{condor_id}\tqueue not readable")
            continue
        # one job ("cluster.proc"), or every job of a cluster ("cluster")
        procs = {k: v for k, v in snap.items()
                 if k == condor_id or ("." not in condor_id and k.startswith(condor_id + "."))}
        if not procs:                                   # all have left the queue
            h = history(condor_id)
            removed = h.get("status") == "3"
            holds = h.get("holds", "0")                 # HTCondor prints "undefined" for a job never held
            if removed and holds.isdigit() and int(holds) > 0 and job["resubmits"] < cfg["max_resubmit"]:
                log(f"{job_id}: {condor_id} was removed after a hold; resubmitting")
                rows.append(f"{job_id}\t" + submit(job_dir, manager))
                continue
            write_manifest(job_dir)
            outcome = {"3": "removed", "4": "completed", "mixed": "partly_removed"}.get(h.get("status"), "left_queue")
            write_json(job_dir / "result.json", {"job_id": job_id, "condor_id": condor_id, "outcome": outcome,
                                                 "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                                 "resubmits": job["resubmits"], "history": h})
            log(f"{job_id}: {condor_id} finished ({outcome})")
            rows.append(f"{job_id}\tFINISHED\t{condor_id}\t{outcome}")
            continue
        states = [JOB_STATUS.get(q["status"], q["status"]) for q in procs.values()]
        state = next((s for s in ("RUNNING", "TRANSFERRING", "IDLE", "HELD") if s in states), states[0])
        detail = "" if len(procs) == 1 else ", ".join(f"{states.count(s)} {s.lower()}" for s in sorted(set(states)))
        for key, q in procs.items():
            if JOB_STATUS.get(q["status"]) != "HELD":
                continue
            detail = (detail + "; " if detail else "") + q["hold_reason"][:150]
            if q["hold_code"] == HOLD_MEMORY and job["memory_raises"] < cfg["max_memory_raises"] * len(procs):
                new = min(int(int(q["request_memory"]) * cfg["memory_factor"]), cfg["memory_cap_mb"])
                if new > int(q["request_memory"]):
                    run(["condor_qedit", key, "RequestMemory", str(new)])
                    run(["condor_release", key])
                    job["memory_raises"] += 1
                    write_json(job_dir / "job.json", job)
                    log(f"{job_id}: {key} held for memory, request raised to {new} MB and released")
                    detail += f" -> memory raised to {new} MB"
        rows.append(f"{job_id}\t{state}\t{condor_id}\t{detail}")

    tmp = STATE / "status.tsv.tmp"
    tmp.write_text("\n".join(rows) + ("\n" if rows else ""))
    os.replace(tmp, STATE / "status.tsv")
    write_json(STATE / "heartbeat", {"time": int(time.time()), "used_gb": round(used_gb, 2), "paused": paused,
                                     "jobs": len(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    STATE.mkdir(exist_ok=True)
    with open(STATE / "lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX if args.commit else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)                                 # another pass is running
        if args.commit:
            commit(args.commit)
        elif args.once:
            once()
