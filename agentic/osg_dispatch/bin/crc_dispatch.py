#!/usr/bin/env python3
"""
CRC side of the dispatcher: serves the hand-off folder that YARP writes job tickets into
(job_manager ... htcondor_handoff_dir), using an HTCondor access point that only CRC can reach.

    crc_dispatch.py <config.json> once        one pass (safe to repeat or kill)
    crc_dispatch.py <config.json> loop        passes forever, every interval_s (what the tmux session runs)
    crc_dispatch.py <config.json> status      print STATUS.md
    crc_dispatch.py <config.json> deploy      copy the agent, its config and YARP to the access point
    crc_dispatch.py <config.json> start-remote / stop-remote    the agent's tmux session on the access point

One pass:
  1. check the link               (down -> note it in STATUS.md and stop; nothing is lost)
  2. read the agent's status      (and restart its tmux session if its heartbeat is stale)
  3. pull finished jobs           copy the task folder back, verify every file's sha256,
                                  put the files into the YARP task folder, write done/<job_id>.json
  4. acknowledge                  tell the agent which jobs are safely home so it deletes them
  5. push new tickets             up to max_outstanding jobs on the access point at once
  6. write STATUS.md, ledger.tsv

Every connection is opened from CRC. Per job state lives in <handoff_dir>/state/<job_id>.json:
READY -> UPLOADED -> RETRIEVED -> CLEANED. YARP sees a job as finished when its done ticket exists.
"""
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULTS = {
    "remote_host": "osg",
    "remote_python": "$HOME/micromamba/envs/yarp/bin/python",
    "remote_yarp": "$HOME/yarp-explore/yarp-htcondor",
    "local_yarp": None,              # if set, 'deploy' copies this YARP checkout to remote_yarp
    "max_outstanding": 50,           # jobs on the access point (uploaded, not yet cleaned) at once
    "interval_s": 120,
    "remote_interval_s": 120,
    "agent_limits": {},              # passed to the agent's config.json (max_dir_gb, max_resubmit, ...)
}


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def log(msg):
    print(f"{now()} {msg}", flush=True)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write_json(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


class Dispatcher:
    def __init__(self, config_path):
        cfg = {**DEFAULTS, **json.loads(Path(config_path).read_text())}
        self.cfg = cfg
        self.name = cfg["name"]
        self.h = Path(cfg["handoff_dir"])
        self.host = cfg["remote_host"]
        self.base = cfg["remote_base"]            # relative to the remote home directory
        self.session = f"osgd-{self.name}"
        for sub in ("ready", "done", "state", "incoming", "outgoing"):
            (self.h / sub).mkdir(parents=True, exist_ok=True)
        # One shared connection for the pass. Never BatchMode: the access point's login needs its
        # (silent) keyboard-interactive step.
        self.ssh_opts = ["-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4",
                         "-o", "ControlMaster=auto", "-o", f"ControlPath=/tmp/osgd-{os.getuid()}-%C",
                         "-o", "ControlPersist=10m"]

    # ---------- remote helpers ----------
    def ssh(self, command, timeout=180):
        try:
            p = subprocess.run(["ssh", *self.ssh_opts, self.host, command], capture_output=True, text=True,
                               timeout=timeout, stdin=subprocess.DEVNULL)
            return p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired:
            return 124, "", "timeout"

    def rsync(self, args, timeout=3600):
        cmd = ["rsync", "-a", "--partial", "-e", "ssh " + " ".join(shlex.quote(o) for o in self.ssh_opts), *args]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
            return p.returncode, p.stderr
        except subprocess.TimeoutExpired:
            return 124, "timeout"

    def agent_cmd(self, args):
        # Absolute path: the tmux loop runs this again and again from wherever the last pass left it.
        return (f"cd $HOME/{self.base} && PYTHONPATH={self.cfg['remote_yarp']} {self.cfg['remote_python']} "
                f"osg_agent.py {args}")

    # ---------- state ----------
    def states(self):
        return {p.stem: read_json(p) for p in sorted((self.h / "state").glob("*.json"))}

    def set_state(self, st, state, **extra):
        st.update(state=state, **extra)
        st.setdefault("times", {})[state] = now()
        write_json(self.h / "state" / f"{st['job_id']}.json", st)
        with open(self.h / "events.jsonl", "a") as f:
            f.write(json.dumps({"time": now(), "job_id": st["job_id"], "state": state, **extra}) + "\n")

    # ---------- actions ----------
    def deploy(self):
        rc, _, err = self.ssh(f"mkdir -p {self.base}/staging {self.base}/acks {self.base}/state {self.base}/jobs")
        if rc:
            sys.exit(f"cannot reach {self.host}: {err}")
        write_json(self.h / "agent_config.json", self.cfg["agent_limits"])
        rc, err = self.rsync([str(HERE / "osg_agent.py"), f"{self.host}:{self.base}/osg_agent.py"])
        rc2, err2 = self.rsync([str(self.h / "agent_config.json"), f"{self.host}:{self.base}/config.json"])
        if rc or rc2:
            sys.exit(f"deploy failed: {err} {err2}")
        if self.cfg["local_yarp"]:
            remote_yarp = self.cfg["remote_yarp"].replace("$HOME/", "")
            rc, err = self.rsync(["--delete", "--exclude", ".git", "--exclude", "debug", "--exclude", "__pycache__",
                                  "--exclude", "*.egg-info", "--exclude", "tutorials", "--exclude", "docs",
                                  "--exclude", "images", self.cfg["local_yarp"].rstrip("/") + "/",
                                  f"{self.host}:{remote_yarp}/"])
            if rc:
                sys.exit(f"YARP sync failed: {err}")
        log("deployed")

    def start_remote(self):
        loop = (f"while true; do {self.agent_cmd('--once')} >> state/agent.log 2>&1; "
                f"sleep {int(self.cfg['remote_interval_s'])}; done")
        rc, out, err = self.ssh(f"tmux has-session -t {self.session} 2>/dev/null && echo running || "
                                f"(tmux new-session -d -s {self.session} {shlex.quote(loop)} && echo started)")
        log(f"remote agent: {(out or err).strip()}")
        return rc == 0

    def stop_remote(self):
        self.ssh(f"tmux kill-session -t {self.session}")
        log("remote agent stopped (jobs already in the HTCondor queue keep running)")

    def remote_status(self):
        rc, out, err = self.ssh(f"cat {self.base}/state/heartbeat 2>/dev/null; echo '==='; "
                                f"cat {self.base}/state/status.tsv 2>/dev/null")
        if rc:
            return None, None
        head, _, body = out.partition("===\n")
        rows = {}
        for line in body.splitlines():
            f = line.split("\t")
            if len(f) >= 3:
                rows[f[0]] = {"state": f[1], "condor_id": f[2], "detail": f[3] if len(f) > 3 else ""}
        try:
            heartbeat = json.loads(head)
        except ValueError:
            heartbeat = None
        return heartbeat, rows

    def pull(self, job_ids):
        """Copy finished jobs back, verify, hand the files to YARP, write the done tickets."""
        listing = self.h / "incoming" / "_pull.txt"
        listing.write_text("".join(f"{j}/task/\n{j}/manifest.sha256\n{j}/result.json\n" for j in job_ids))
        rc, err = self.rsync(["-r", f"--files-from={listing}", f"{self.host}:{self.base}/jobs/", str(self.h / "incoming")])
        if rc:
            log(f"pull failed (will retry next pass): {err.strip()[:300]}")
            return []
        retrieved = []
        for job_id in job_ids:
            st = read_json(self.h / "state" / f"{job_id}.json")
            src = self.h / "incoming" / job_id
            bad = self.verify(src)
            if bad:
                log(f"{job_id}: verification failed ({bad}); left on the access point, will retry")
                shutil.rmtree(src, ignore_errors=True)
                continue
            task_dir = Path(st["task_dir"])
            task_dir.mkdir(parents=True, exist_ok=True)
            p = subprocess.run(["rsync", "-a", f"{src}/task/", f"{task_dir}/"], capture_output=True, text=True)
            if p.returncode:
                log(f"{job_id}: could not copy into {task_dir}: {p.stderr.strip()[:200]}")
                continue
            result = read_json(src / "result.json", {})
            write_json(self.h / "done" / f"{job_id}.json", {"job_id": job_id, "retrieved_at": now(), **result})
            self.set_state(st, "RETRIEVED", outcome=result.get("outcome"), condor_id=result.get("condor_id"))
            shutil.rmtree(src, ignore_errors=True)
            retrieved.append(job_id)
        return retrieved

    @staticmethod
    def verify(src):
        manifest = src / "manifest.sha256"
        if not manifest.exists():
            return "no manifest"
        for line in manifest.read_text().splitlines():
            digest, _, rel = line.partition("  ")
            path = src / "task" / rel
            if not path.is_file():
                return f"missing {rel}"
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != digest:
                return f"checksum mismatch in {rel}"
        return None

    def ack(self, states):
        ids = [j for j, st in states.items() if st["state"] == "RETRIEVED" and not st.get("acked")]
        if not ids:
            return
        ack_file = self.h / "outgoing" / f"ack_{int(time.time())}.txt"
        ack_file.write_text("\n".join(ids) + "\n")
        rc, err = self.rsync([str(ack_file), f"{self.host}:{self.base}/acks/"])
        ack_file.unlink()
        if rc:
            log(f"ack failed (will retry): {err.strip()[:200]}")
            return
        for j in ids:
            states[j]["acked"] = True
            write_json(self.h / "state" / f"{j}.json", states[j])

    def push(self, ready):
        """Upload task folders as one batch, then have the agent make them visible as jobs."""
        batch = f"b{int(time.time())}"
        out = self.h / "outgoing" / batch
        out.mkdir(parents=True)
        tickets = []
        for st in ready:
            if not Path(st["task_dir"]).is_dir():
                log(f"{st['job_id']}: task folder {st['task_dir']} is gone; ticket ignored")
                self.set_state(st, "LOST")
                write_json(self.h / "done" / f"{st['job_id']}.json", {"job_id": st["job_id"], "outcome": "task_dir_missing"})
                continue
            os.symlink(st["task_dir"], out / st["job_id"])
            tickets.append({"job_id": st["job_id"], "script": st["script"], "task_dir": st["task_dir"]})
        write_json(out / "_batch.json", tickets)
        ok = False
        if tickets:
            # -L: follow the links, so each task folder arrives under its job id
            rc, err = self.rsync(["-L", f"{out}/", f"{self.host}:{self.base}/staging/{batch}/"])
            if rc:
                log(f"push failed (will retry next pass): {err.strip()[:300]}")
            else:
                rc, o, err = self.ssh(self.agent_cmd(f"--commit {batch}"))
                ok = rc == 0
                log(f"push {batch}: {(o or err).strip()[:200]}")
        shutil.rmtree(out, ignore_errors=True)
        if ok:
            for st in ready:
                if st["state"] == "READY":
                    self.set_state(st, "UPLOADED", batch=batch)

    def once(self):
        # new tickets from YARP
        for ticket_path in sorted((self.h / "ready").glob("*.json")):
            if not (self.h / "state" / ticket_path.name).exists():
                ticket = read_json(ticket_path)
                if ticket:
                    self.set_state(dict(ticket), "READY")
        states = self.states()

        link_ok = self.ssh("true", timeout=40)[0] == 0
        heartbeat = rows = None
        if link_ok:
            heartbeat, rows = self.remote_status()
            stale = heartbeat is None or time.time() - heartbeat.get("time", 0) > 3 * self.cfg["remote_interval_s"] + 60
            active = any(st["state"] in ("READY", "UPLOADED") or (st["state"] == "RETRIEVED" and not st.get("acked"))
                         for st in states.values())
            if stale and active:
                self.start_remote()
        if link_ok and rows is not None:
            for job_id, st in states.items():
                if st["state"] == "UPLOADED" and job_id in rows and st.get("remote") != rows[job_id]:
                    st["remote"] = rows[job_id]        # what the agent last reported; shown in STATUS.md
                    write_json(self.h / "state" / f"{job_id}.json", st)
                if st["state"] == "RETRIEVED" and st.get("acked") and job_id not in rows:
                    self.set_state(st, "CLEANED")
            finished = [j for j, st in states.items() if st["state"] == "UPLOADED" and rows.get(j, {}).get("state") == "FINISHED"]
            if finished:
                log(f"retrieved: {' '.join(self.pull(finished)) or 'none'}")
                states = {**states, **{j: read_json(self.h / 'state' / f'{j}.json') for j in finished}}
            self.ack(states)
            outstanding = sum(st["state"] in ("UPLOADED", "RETRIEVED") for st in states.values())
            room = max(0, int(self.cfg["max_outstanding"]) - outstanding)
            ready = [st for st in states.values() if st["state"] == "READY"][:room]
            if ready:
                self.push(ready)
        self.write_status(link_ok, heartbeat)

    def write_status(self, link_ok, heartbeat):
        states = self.states()
        counts = {}
        for st in states.values():
            key = st["state"]
            if key == "UPLOADED":
                key = f"UPLOADED/{st.get('remote', {}).get('state', 'not yet seen by agent')}"
            counts[key] = counts.get(key, 0) + 1
        lines = [f"# Dispatcher status: {self.name}", "", f"Updated {now()} on {os.uname().nodename}", ""]
        lines.append(f"- Link to `{self.host}`: {'up' if link_ok else '**DOWN** (nothing moves until it is back)'}")
        if heartbeat:
            age = int(time.time() - heartbeat.get("time", 0))
            lines.append(f"- Agent heartbeat: {age} s ago; campaign folder {heartbeat.get('used_gb')} GB"
                         f"{'; **submission paused (size limit)**' if heartbeat.get('paused') else ''}")
        elif link_ok:
            lines.append("- Agent heartbeat: none yet")
        lines += ["", "| State | Jobs |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in sorted(counts.items())] or ["| (no jobs yet) | 0 |"]
        lines += ["", "Complete = RETRIEVED or CLEANED (files are back in the YARP task folder and verified).",
                  "Pending = READY (not sent yet) or UPLOADED (on the access point).", ""]
        attention = [(j, st) for j, st in states.items()
                     if st.get("outcome") not in (None, "completed") or st.get("remote", {}).get("state") in ("HELD", "WAITING")]
        if attention:
            lines += ["## Needs a look", "", "| Job | State | Detail |", "|---|---|---|"]
            lines += [f"| {j} | {st['state']} | {st.get('outcome') or st.get('remote', {}).get('state')}: "
                      f"{st.get('remote', {}).get('detail', '')} |" for j, st in attention]
            lines.append("")
        (self.h / "STATUS.md").write_text("\n".join(lines))
        with open(self.h / "ledger.tsv.tmp", "w") as f:
            f.write("job_id\tstate\tremote_state\tcondor_id\toutcome\ttask_dir\n")
            for j, st in states.items():
                r = st.get("remote", {})
                f.write(f"{j}\t{st['state']}\t{r.get('state', '')}\t{st.get('condor_id') or r.get('condor_id', '')}\t"
                        f"{st.get('outcome') or ''}\t{st['task_dir']}\n")
        os.replace(self.h / "ledger.tsv.tmp", self.h / "ledger.tsv")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    d, action = Dispatcher(sys.argv[1]), sys.argv[2]
    if action == "once":
        d.once()
    elif action == "loop":
        while True:
            try:
                d.once()
            except Exception as e:      # keep the loop alive; the next pass starts from the files on disk
                log(f"pass failed: {type(e).__name__}: {e}")
            time.sleep(int(d.cfg["interval_s"]))
    elif action == "status":
        print((d.h / "STATUS.md").read_text() if (d.h / "STATUS.md").exists() else "no status yet")
    elif action == "deploy":
        d.deploy()
    elif action == "start-remote":
        d.start_remote()
    elif action == "stop-remote":
        d.stop_remote()
    else:
        sys.exit(__doc__)
