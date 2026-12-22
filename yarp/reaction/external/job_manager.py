import json
import os
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import psutil

# Marks a line of a job script as an HTCondor submit-file line. HTCondor reads
# nothing from the script itself (unlike "#SBATCH" and "#$"), so calculators
# write their submit-file lines behind this marker and
# `HTCondorJobManager.write_submit_file` collects them.
HTCONDOR_DIRECTIVE = "#HTCONDOR "
# Marks the line of a job script that lists run folders to be run as separate
# jobs (one HTCondor job per folder) instead of one after another in one job.
HTCONDOR_SPLIT = "#HTCONDOR_SPLIT "

class BaseJobManager:
    def submit(self, script_path: str) -> str: raise NotImplementedError
    def is_running(self, job_id: str) -> bool: raise NotImplementedError
    def removed_runs(self, task_dir, job_id=None) -> list:
        """Runs of a finished task whose job the scheduler removed without output. Only HTCondor can tell."""
        return []

class LocalJobManager(BaseJobManager):
    def submit(self, script_path: str) -> str:
        # Runs the bash script locally and detaches it
        process = subprocess.Popen(["bash", str(script_path)])
        return str(process.pid)

    def is_running(self, job_id: str) -> bool:
        if not job_id: return False
        return psutil.pid_exists(int(job_id))

class SlurmJobManager(BaseJobManager):
    def submit(self, script_path: str) -> str:
        result = subprocess.run(["sbatch", str(script_path)], capture_output=True, text=True, check=True)
        return result.stdout.strip().split()[-1]

    def is_running(self, job_id: str) -> bool:
        if not job_id: return False
        try:
            result = subprocess.run(["squeue", "-j", str(job_id), "-h"], capture_output=True, text=True, check=True)
            return bool(result.stdout.strip())
        except subprocess.CalledProcessError:
            return False

class SGEJobManager(BaseJobManager):
    def submit(self, script_path: str) -> str:
        # Assuming qsub returns the job ID directly
        result = subprocess.run(["qsub", str(script_path)], capture_output=True, text=True, check=True)
        return result.stdout.strip().split()[2]

    def is_running(self, job_id: str) -> bool:
        if not job_id: return False
        try:
            # qstat returns exit code 0 if job is in queue/running, non-zero if finished/not found
            result = subprocess.run(["qstat", "-j", str(job_id)], capture_output=True, text=True)
            return result.returncode == 0
        except FileNotFoundError:
            return False

# HTCondor's own record of a task's jobs, kept in the task dir (see SUBMIT_FILE).
HTCONDOR_LOG = "htcondor.log"
# Label for "the whole job" in a list of removed runs, for a task that is one job.
WHOLE_JOB = "job"


def find_job_script(task_dir):
    """The job script YARP wrote in a task dir: its top-level file with "#HTCONDOR " lines, or None."""
    for item in sorted(Path(task_dir).iterdir()):
        if not item.is_file() or item.name.startswith("htcondor."):
            continue
        try:
            text = item.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        if any(line.startswith(HTCONDOR_DIRECTIVE) for line in text.splitlines()):
            return item
    return None


def removed_htcondor_jobs(task_dir):
    """
    Which jobs of a task's LATEST submission HTCondor removed, read from the
    task dir's `htcondor.log`.

    Returns (number of jobs in that submission, sorted list of removed job
    numbers), or (0, []) without a log. A job counts as removed when its last
    word in the log is event 009 ("Job was aborted": condor_rm, or the
    periodic_remove rule for a job over its run time or held too long) and it
    never reached event 005 ("Job terminated"). HTCondor transfers nothing back
    from a removed job, so "removed" also means "returned no output".

    The latest submission is the cluster of the last "Job submitted" event: a
    resubmission appends to the same log unless the log was set aside.
    """
    log = Path(task_dir) / HTCONDOR_LOG
    if not log.is_file():
        return 0, []
    events = []          # (event code, cluster, job number)
    for line in log.read_text(errors="replace").splitlines():
        # e.g. "009 (16252740.002.000) 2026-12-09 20:59:39 Job was aborted."
        if len(line) > 5 and line[:3].isdigit() and line[3:5] == " (":
            ids = line[5:line.find(")")].split(".")
            if len(ids) >= 2 and ids[0].isdigit() and ids[1].isdigit():
                events.append((line[:3], ids[0], int(ids[1])))
    submitted = [cluster for code, cluster, _ in events if code == "000"]
    if not submitted:
        return 0, []
    last = submitted[-1]
    jobs = sorted({proc for code, cluster, proc in events if cluster == last and code == "000"})
    terminated = {proc for code, cluster, proc in events if cluster == last and code == "005"}
    aborted = {proc for code, cluster, proc in events if cluster == last and code == "009"}
    return len(jobs), sorted(aborted - terminated)


class _RemovedJobsMixin:
    """
    For the HTCondor managers: find the runs of a finished task whose job was
    removed (and so returned nothing), and submit just those again.
    """

    # Who said the jobs were removed, for the last `removed_runs` call that
    # found any: "htcondor.log", or "pool job monitor" (HTCondorHandoffJobManager).
    last_removed_source = None

    def _removed_job_numbers(self, task_dir, job_id):
        """(sorted job numbers removed in the latest submission, who reported it)."""
        return removed_htcondor_jobs(task_dir)[1], "htcondor.log"

    def removed_runs(self, task_dir, job_id=None) -> list:
        """
        Names of the runs of the task's latest submission whose job HTCondor
        removed: run folders ("irc_run2") for a task submitted as one job per
        run folder, [WHOLE_JOB] for a task that is one job, [] if none was
        removed (or nothing can be read).
        """
        if not task_dir or not Path(task_dir).is_dir():
            return []
        removed, source = self._removed_job_numbers(task_dir, job_id)
        if not removed:
            return []
        self.last_removed_source = source
        script = find_job_script(task_dir)
        split = HTCondorJobManager.split_dirs(script) if script else []
        if not split:
            return [WHOLE_JOB]
        # Job number i of the submission ran the i-th folder of the split line.
        return [split[i] for i in removed if i < len(split)]

    def resubmit_removed(self, task_dir, removed) -> str:
        """
        Submit again the runs in `removed` (as returned by `removed_runs`), and
        only those; returns the new job id.

        The log of the attempt is set aside as htcondor.attempt<N>.log, so the
        new log describes the new submission alone. For a task with one job per
        run folder the script's HTCONDOR_SPLIT line is cut down to the removed
        runs: the other runs' results are already in the task dir and stay.
        """
        task_dir = Path(task_dir)
        script = find_job_script(task_dir)
        if script is None:
            raise FileNotFoundError(f"No job script with '{HTCONDOR_DIRECTIVE.strip()}' lines in {task_dir}")
        log = task_dir / HTCONDOR_LOG
        if log.exists():
            n = 1
            while (task_dir / f"htcondor.attempt{n}.log").exists():
                n += 1
            log.rename(task_dir / f"htcondor.attempt{n}.log")
        split = HTCondorJobManager.split_dirs(script)
        keep = [name for name in split if name in removed]
        if split and keep and keep != split:
            lines = [f"{HTCONDOR_SPLIT}{' '.join(keep)}" if line.startswith(HTCONDOR_SPLIT) else line
                     for line in script.read_text().splitlines()]
            script.write_text("\n".join(lines) + "\n")
        return self.submit(script)


class HTCondorJobManager(_RemovedJobsMixin, BaseJobManager):
    """
    Runs each job script as one HTCondor job, for pools where the worker node
    shares no filesystem with the submitting host (e.g. the OSPool).

    HTCondor copies the task dir to the worker, runs the script there inside
    the image, and copies the files in the job's top folder back into the task
    dir before the job leaves the queue. So once `is_running` is False the
    outputs are where `check_output` looks for them, as with the other
    schedulers. For a task that works in sub-folders (TS optimization, IRC),
    the sub-folders are copied back instead of the top-level files. A script
    with an HTCONDOR_SPLIT line (TS optimization, IRC) is submitted as one job
    per run folder.

    The image, resources and removal rules come from the "#HTCONDOR " lines the
    calculator wrote into the script (`calc_base._write_htcondor_directives`).
    """
    # Files named htcondor.* in the task dir are HTCondor's own (submit file,
    # job log, stdout, stderr); they are kept for debugging and never sent.
    SUBMIT_FILE = "htcondor.sub"

    def write_submit_file(self, script_path) -> Path:
        script_path = Path(script_path)
        task_dir = script_path.parent
        directives = [line[len(HTCONDOR_DIRECTIVE):].strip() for line in script_path.read_text().splitlines()
                      if line.startswith(HTCONDOR_DIRECTIVE)]
        if not directives:
            raise ValueError(f"No '{HTCONDOR_DIRECTIVE.strip()}' lines in {script_path}: "
                             "it was not written for the 'htcondor' scheduler.")

        # Everything the calculator put in the task dir, except the script
        # (HTCondor sends the executable itself) and HTCondor's own files.
        inputs = sorted(item.name for item in task_dir.iterdir()
                        if item.name != script_path.name and not item.name.startswith("htcondor."))

        split_dirs = self.split_dirs(script_path)
        if split_dirs:
            return self._write_split_submit_file(script_path, directives, inputs, split_dirs)

        # By default HTCondor brings back the new and changed files of the
        # job's top folder, and nothing from sub-folders. A task that works in
        # sub-folders (tsopt_run1, irc_run1, ...) writes all its outputs there,
        # so for such a task the sub-folders are what is brought back.
        subdirs = [name for name in inputs if (task_dir / name).is_dir()]
        output_lines = [f"transfer_output_files = {', '.join(subdirs)}"] if subdirs else []

        lines = [
            f"# Written by YARP for {script_path.name}; resubmitting overwrites it.",
            f"initialdir = {task_dir}",
            # Absolute: `initialdir` applies to the files below, not to the executable.
            f"executable = {script_path.resolve()}",
            "should_transfer_files = YES",
            "when_to_transfer_output = ON_EXIT",
            f"transfer_input_files = {', '.join(inputs)}",
            *output_lines,
            "output = htcondor.out",
            "error = htcondor.err",
            "log = htcondor.log",
            *directives,
            "queue",
        ]
        submit_path = task_dir / self.SUBMIT_FILE
        submit_path.write_text("\n".join(lines) + "\n")
        return submit_path

    @staticmethod
    def split_dirs(script_path) -> list:
        """The run folders a script asks to be run as separate jobs (its HTCONDOR_SPLIT line), or []."""
        for line in Path(script_path).read_text().splitlines():
            if line.startswith(HTCONDOR_SPLIT):
                return line[len(HTCONDOR_SPLIT):].split()
        return []

    def _write_split_submit_file(self, script_path, directives, inputs, split_dirs) -> Path:
        """
        One submit file that queues one job per run folder (one HTCondor
        "cluster"). Each job gets the shared files and its own run folder, is
        started with the folder's run number as its argument, and brings back
        only its own folder. So a long task such as an IRC over several
        transition states becomes several shorter jobs that run at the same
        time, and an eviction costs one of them, not all.
        """
        task_dir = script_path.parent
        # Shared: everything that is not a run folder. On a rerun of removed
        # runs the split line names only some of the task's run folders; the
        # others hold results already brought back and are not sent out again.
        prefix = split_dirs[0].rsplit("run", 1)[0] + "run"
        shared = [name for name in inputs if name not in split_dirs
                  and not (name.startswith(prefix) and name[len(prefix):].isdigit() and (task_dir / name).is_dir())]
        runs = [f"{name}, {name.rsplit('run', 1)[-1]}" for name in split_dirs]
        lines = [
            f"# Written by YARP for {script_path.name}; resubmitting overwrites it.",
            f"initialdir = {task_dir}",
            f"executable = {script_path.resolve()}",
            "arguments = $(run_index)",
            "should_transfer_files = YES",
            "when_to_transfer_output = ON_EXIT",
            f"transfer_input_files = {', '.join(shared + ['$(run_dir)'])}",
            "transfer_output_files = $(run_dir)",
            "output = htcondor.$(run_index).out",
            "error = htcondor.$(run_index).err",
            "log = htcondor.log",
            *directives,
            "queue run_dir, run_index from (",
            *[f"    {run}" for run in runs],
            ")",
        ]
        submit_path = task_dir / self.SUBMIT_FILE
        submit_path.write_text("\n".join(lines) + "\n")
        return submit_path

    def submit(self, script_path: str) -> str:
        submit_path = self.write_submit_file(script_path)
        # -terse prints only the job id range, e.g. "1234.0 - 1234.0"
        try:
            result = subprocess.run(["condor_submit", "-terse", str(submit_path)],
                                    capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as e:
            # condor_submit explains itself on stderr, which the exception does not print.
            print(f"condor_submit failed for {submit_path}:\n{e.stderr}")
            raise
        # "1234.0 - 1234.0" for one job. For several ("1234.0 - 1234.2") the id
        # is the cluster, "1234", which condor_q reads as all of its jobs.
        first, last = result.stdout.split()[0], result.stdout.split()[-1]
        return first if first == last else first.split(".")[0]

    def is_running(self, job_id: str) -> bool:
        if not job_id: return False
        # Prints one line per job still in the queue (idle, running or held)
        # and nothing once all have left. If the queue cannot be asked at
        # all, say "running": answering False would make the driver read the
        # outputs of a job that has not finished and mark it failed.
        try:
            result = subprocess.run(["condor_q", str(job_id), "-af", "JobStatus"],
                                    capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError:
            return True
        return bool(result.stdout.strip())

class HTCondorHandoffJobManager(_RemovedJobsMixin, BaseJobManager):
    """
    For an HTCondor pool that the host running YARP cannot submit to directly
    (e.g. YARP on a campus cluster, jobs on the OSPool).

    YARP writes the same task folder and job script as for `HTCondorJobManager`
    but never contacts the pool. It talks to an external dispatcher through
    small JSON tickets in `htcondor_handoff_dir`:

        ready/<job_id>.json   written here by `submit`: which task folder and script to run
        done/<job_id>.json    written by the dispatcher once the job has left the
                              pool's queue AND the task folder holds whatever came back

    `is_running` is simply "no done ticket yet", so everything in between
    (copying the folder to the pool, condor_submit, waiting, copying back) is
    the dispatcher's business, and a broken connection only delays the answer.
    The job's outputs are judged by `check_output` as for every scheduler; the
    done ticket's content is for people, YARP does not read it.

    If no dispatcher is running, jobs stay "running" forever; nothing in YARP
    times them out.

    Removed jobs: the done ticket carries the pool-side job monitor's record
    of how each job left the queue, and `removed_runs` goes by that record.
    The dispatcher also brings `htcondor.log` back with the task folder; it is
    read only when a ticket has no such record.
    """

    def __init__(self, handoff_dir):
        self.handoff_dir = Path(handoff_dir)

    def _ticket(self, state: str, job_id: str) -> Path:
        return self.handoff_dir / state / f"{job_id}.json"

    def submit(self, script_path: str) -> str:
        script_path = Path(script_path).resolve()
        # Sortable by submit time, and unique even when a task is restarted.
        now = datetime.now(timezone.utc)
        job_id = f"{now:%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:8]}"
        ticket = {
            "job_id": job_id,
            "task_dir": str(script_path.parent),
            "script": script_path.name,
            "submitted_at": now.isoformat(timespec="seconds"),
        }
        ready = self._ticket("ready", job_id)
        ready.parent.mkdir(parents=True, exist_ok=True)
        self._ticket("done", job_id).parent.mkdir(parents=True, exist_ok=True)
        # Write then rename, so the dispatcher never reads half a ticket.
        tmp = ready.with_suffix(".tmp")
        tmp.write_text(json.dumps(ticket, indent=1) + "\n")
        os.replace(tmp, ready)
        return job_id

    def is_running(self, job_id: str) -> bool:
        if not job_id: return False
        return not self._ticket("done", job_id).exists()

    def _removed_job_numbers(self, task_dir, job_id):
        """
        Removed jobs as reported by the dispatcher's job monitor on the pool
        side, which writes how each job left the queue into the done ticket
        ("history": HTCondor JobStatus 3 = removed; for several jobs, one
        record per job under "jobs"). Only if the ticket carries no such
        record is the job log in the task folder read instead.
        """
        ticket = self._ticket("done", job_id) if job_id else None
        if ticket is not None and ticket.exists():
            try:
                history = json.loads(ticket.read_text()).get("history") or {}
            except ValueError:
                history = {}
            jobs = history.get("jobs") or ([history] if "status" in history else [])
            if jobs and all(str(j.get("proc", "")).isdigit() for j in jobs):
                return sorted(int(j["proc"]) for j in jobs if str(j.get("status")) == "3"), "pool job monitor"
        return super()._removed_job_numbers(task_dir, job_id)

def get_job_manager(scheduler_type: str, job_config=None) -> BaseJobManager:
    """
    The manager for a scheduler. `job_config` (a JobManagerConfig) is only
    needed where the scheduler name alone does not decide the manager.
    """
    if scheduler_type.lower() == "htcondor" and getattr(job_config, "htcondor_handoff_dir", None):
        return HTCondorHandoffJobManager(job_config.htcondor_handoff_dir)
    if scheduler_type.lower() == "slurm":
        return SlurmJobManager()
    elif scheduler_type.lower() == "sge":
        return SGEJobManager()
    elif scheduler_type.lower() == "local":
            return LocalJobManager()
    elif scheduler_type.lower() == "htcondor":
        return HTCondorJobManager()
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler_type}")