"""
Tests for the job managers: how a job script is handed to the scheduler and
how the scheduler is asked whether the job is still there.

Only the HTCondor managers are covered so far. `HTCondorJobManager` is the one
manager that writes a file of its own (the submit file), built from the
"#HTCONDOR " lines of the job script and the contents of the task dir.
`HTCondorHandoffJobManager` runs no scheduler command at all: it exchanges
ticket files with an external dispatcher.
"""
import json
import subprocess
from types import SimpleNamespace

import pytest

from yarp.reaction.external.job_manager import (
    HTCondorHandoffJobManager, HTCondorJobManager, LocalJobManager, SGEJobManager, SlurmJobManager, WHOLE_JOB,
    get_job_manager, removed_htcondor_jobs,
)

SCRIPT = (
    "#!/bin/bash\n"
    "#HTCONDOR batch_name = khp\n"
    '#HTCONDOR +SingularityImage = "osdf:///images/crest.sif"\n'
    "#HTCONDOR request_cpus = 4\n"
    "\n"
    "cd .\n"
    "env OMP_NUM_THREADS=4 crest input.xyz --gfn2 > crest_run.log 2> crest_run.err\n"
)


@pytest.fixture
def task_dir(tmp_path):
    (tmp_path / "run_crest_cmd.sh").write_text(SCRIPT)
    (tmp_path / "input.xyz").write_text("1\n\nH 0 0 0\n")
    return tmp_path


@pytest.fixture
def run(monkeypatch):
    """Replace the `subprocess.run` job_manager calls; records the commands."""
    def install(stdout="", raises=None):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            if raises:
                raise raises
            return SimpleNamespace(stdout=stdout, returncode=0)

        monkeypatch.setattr("yarp.reaction.external.job_manager.subprocess.run", fake_run)
        return calls
    return install


@pytest.mark.parametrize("name, cls", [("local", LocalJobManager), ("sge", SGEJobManager),
                                       ("slurm", SlurmJobManager), ("htcondor", HTCondorJobManager),
                                       ("HTCondor", HTCondorJobManager)])
def test_get_job_manager(name, cls):
    assert isinstance(get_job_manager(name), cls)


class TestHTCondorSubmitFile:
    def test_submit_file(self, task_dir):
        submit_path = HTCondorJobManager().write_submit_file(task_dir / "run_crest_cmd.sh")

        assert submit_path == task_dir / "htcondor.sub"
        assert submit_path.read_text() == (
            "# Written by YARP for run_crest_cmd.sh; resubmitting overwrites it.\n"
            f"initialdir = {task_dir}\n"
            f"executable = {task_dir}/run_crest_cmd.sh\n"
            "should_transfer_files = YES\n"
            "when_to_transfer_output = ON_EXIT\n"
            "transfer_input_files = input.xyz\n"
            "output = htcondor.out\n"
            "error = htcondor.err\n"
            "log = htcondor.log\n"
            "batch_name = khp\n"
            '+SingularityImage = "osdf:///images/crest.sif"\n'
            "request_cpus = 4\n"
            "queue\n"
        )

    def test_inputs_are_everything_but_the_script_and_htcondors_own_files(self, task_dir):
        for name in ["min_opt.yaml", "htcondor.sub", "htcondor.out", "htcondor.err", "htcondor.log"]:
            (task_dir / name).write_text("")

        text = HTCondorJobManager().write_submit_file(task_dir / "run_crest_cmd.sh").read_text()

        assert "transfer_input_files = input.xyz, min_opt.yaml\n" in text

    def test_default_output_transfer_when_the_task_has_no_sub_folders(self, task_dir):
        text = HTCondorJobManager().write_submit_file(task_dir / "run_crest_cmd.sh").read_text()

        assert "transfer_output_files" not in text

    def test_sub_folders_are_sent_and_brought_back(self, task_dir):
        """TS optimization and IRC write everything into tsopt_run*/irc_run*, which HTCondor skips by default."""
        for name in ["tsopt_run1", "tsopt_run2"]:
            (task_dir / name).mkdir()
        (task_dir / "run_orca_inner.sh").write_text("")

        text = HTCondorJobManager().write_submit_file(task_dir / "run_crest_cmd.sh").read_text()

        assert "transfer_input_files = input.xyz, run_orca_inner.sh, tsopt_run1, tsopt_run2\n" in text
        assert "transfer_output_files = tsopt_run1, tsopt_run2\n" in text

    def test_script_without_directives_is_refused(self, task_dir):
        (task_dir / "run_crest_cmd.sh").write_text("#!/bin/bash\n#$ -q long\ncrest input.xyz\n")

        with pytest.raises(ValueError, match="not written for the 'htcondor' scheduler"):
            HTCondorJobManager().write_submit_file(task_dir / "run_crest_cmd.sh")


class TestHTCondorSplitSubmitFile:
    """A script with an HTCONDOR_SPLIT line becomes one job per run folder."""

    @pytest.fixture
    def irc_dir(self, tmp_path):
        (tmp_path / "submit_irc.sh").write_text(
            "#!/bin/bash\n"
            "#HTCONDOR request_cpus = 4\n"
            "\n"
            "#HTCONDOR_SPLIT irc_run1 irc_run2 irc_run3\n"
            ' bash "$_CONDOR_SCRATCH_DIR"/run_orca_inner.sh "$1"\n')
        (tmp_path / "run_orca_inner.sh").write_text("")
        for i in (1, 2, 3):
            (tmp_path / f"irc_run{i}").mkdir()
        (tmp_path / "htcondor.2.out").write_text("")       # left by an earlier submission
        return tmp_path

    def test_submit_file(self, irc_dir):
        submit_path = HTCondorJobManager().write_submit_file(irc_dir / "submit_irc.sh")

        assert submit_path.read_text() == (
            "# Written by YARP for submit_irc.sh; resubmitting overwrites it.\n"
            f"initialdir = {irc_dir}\n"
            f"executable = {irc_dir}/submit_irc.sh\n"
            "arguments = $(run_index)\n"
            "should_transfer_files = YES\n"
            "when_to_transfer_output = ON_EXIT\n"
            "transfer_input_files = run_orca_inner.sh, $(run_dir)\n"
            "transfer_output_files = $(run_dir)\n"
            "output = htcondor.$(run_index).out\n"
            "error = htcondor.$(run_index).err\n"
            "log = htcondor.log\n"
            "request_cpus = 4\n"
            "queue run_dir, run_index from (\n"
            "    irc_run1, 1\n"
            "    irc_run2, 2\n"
            "    irc_run3, 3\n"
            ")\n"
        )

    def test_several_jobs_are_tracked_by_their_cluster(self, irc_dir, run):
        """condor_q <cluster> lists every job of the cluster, so the task is running until all have left."""
        run(stdout="1234.0 - 1234.2\n")

        assert HTCondorJobManager().submit(irc_dir / "submit_irc.sh") == "1234"

    def test_a_single_run_keeps_the_plain_job_id(self, irc_dir, run):
        run(stdout="1234.0 - 1234.0\n")

        assert HTCondorJobManager().submit(irc_dir / "submit_irc.sh") == "1234.0"


class TestHTCondorSubmit:
    def test_returns_the_job_id(self, task_dir, run):
        calls = run(stdout="1234.0 - 1234.0\n")

        assert HTCondorJobManager().submit(task_dir / "run_crest_cmd.sh") == "1234.0"
        assert calls == [["condor_submit", "-terse", str(task_dir / "htcondor.sub")]]

    def test_failed_submit_raises_and_shows_condors_reason(self, task_dir, run, capsys):
        run(raises=subprocess.CalledProcessError(1, "condor_submit", stderr="ERROR: no such executable"))

        with pytest.raises(subprocess.CalledProcessError):
            HTCondorJobManager().submit(task_dir / "run_crest_cmd.sh")
        assert "ERROR: no such executable" in capsys.readouterr().out


class TestHTCondorIsRunning:
    @pytest.mark.parametrize("stdout, expected", [("2\n", True), ("1\n", True), ("5\n", True), ("", False), ("\n", False)])
    def test_in_the_queue_means_running(self, run, stdout, expected):
        """Idle (1), running (2) and held (5) all count; an empty answer means the job has left."""
        calls = run(stdout=stdout)

        assert HTCondorJobManager().is_running("1234.0") is expected
        assert calls == [["condor_q", "1234.0", "-af", "JobStatus"]]

    def test_no_job_id(self, run):
        calls = run()

        assert HTCondorJobManager().is_running("") is False
        assert calls == []

    def test_unreachable_queue_counts_as_running(self, run):
        """Otherwise the driver would read the outputs of an unfinished job and mark it failed."""
        run(raises=subprocess.CalledProcessError(1, "condor_q"))

        assert HTCondorJobManager().is_running("1234.0") is True


class TestHTCondorHandoff:
    """YARP leaves a ready ticket and waits for the dispatcher's done ticket; it never calls HTCondor."""

    def test_factory_picks_it_when_a_handoff_dir_is_set(self, tmp_path):
        job_config = SimpleNamespace(htcondor_handoff_dir=str(tmp_path))

        manager = get_job_manager("htcondor", job_config)

        assert isinstance(manager, HTCondorHandoffJobManager)
        assert manager.handoff_dir == tmp_path

    def test_factory_without_a_handoff_dir_submits_directly(self):
        assert type(get_job_manager("htcondor", SimpleNamespace(htcondor_handoff_dir=None))) is HTCondorJobManager

    def test_submit_writes_a_ready_ticket_and_runs_nothing(self, task_dir, tmp_path, run):
        calls = run()
        handoff = tmp_path / "handoff"

        job_id = HTCondorHandoffJobManager(handoff).submit(task_dir / "run_crest_cmd.sh")

        ticket = json.loads((handoff / "ready" / f"{job_id}.json").read_text())
        assert ticket["job_id"] == job_id
        assert ticket["task_dir"] == str(task_dir)
        assert ticket["script"] == "run_crest_cmd.sh"
        assert calls == []
        assert not list((handoff / "ready").glob("*.tmp"))

    def test_job_ids_are_unique_for_the_same_script(self, task_dir, tmp_path):
        manager = HTCondorHandoffJobManager(tmp_path / "handoff")

        assert manager.submit(task_dir / "run_crest_cmd.sh") != manager.submit(task_dir / "run_crest_cmd.sh")

    def test_running_until_the_done_ticket_appears(self, task_dir, tmp_path):
        manager = HTCondorHandoffJobManager(tmp_path / "handoff")
        job_id = manager.submit(task_dir / "run_crest_cmd.sh")

        assert manager.is_running(job_id) is True
        (tmp_path / "handoff" / "done" / f"{job_id}.json").write_text("{}")
        assert manager.is_running(job_id) is False

    def test_no_job_id(self, tmp_path):
        assert HTCondorHandoffJobManager(tmp_path).is_running("") is False


def _log(*events):
    """An htcondor.log with the given (code, cluster, job number) events, in HTCondor's layout."""
    text = {"000": "Job submitted from host: <128.105.68.62:9618>", "001": "Job executing on host: <10.0.0.1:1>",
            "004": "Job was evicted. Code 1008 Subcode 0", "005": "Job terminated.", "009": "Job was aborted."}
    return "".join(f"{code} ({cluster}.{proc:03d}.000) 2026-12-09 13:45:56 {text[code]}\n\tdetail line\n...\n"
                   for code, cluster, proc in events)


class TestRemovedJobs:
    """
    A job HTCondor removed (over its run time, or held too long) returns no
    output. The managers read which jobs that happened to from the task dir's
    htcondor.log, and can submit just those again.
    """

    @pytest.fixture
    def irc_dir(self, tmp_path):
        (tmp_path / "submit_irc.sh").write_text(
            "#!/bin/bash\n#HTCONDOR request_cpus = 4\n\n#HTCONDOR_SPLIT irc_run1 irc_run2 irc_run3\n"
            ' bash "$_CONDOR_SCRATCH_DIR"/run_orca_inner.sh "$1"\n')
        (tmp_path / "run_orca_inner.sh").write_text("")
        for i in (1, 2, 3):
            (tmp_path / f"irc_run{i}").mkdir()
        return tmp_path

    def test_no_log_means_nothing_removed(self, task_dir):
        assert removed_htcondor_jobs(task_dir) == (0, [])
        assert HTCondorJobManager().removed_runs(task_dir) == []

    def test_a_single_removed_job(self, task_dir):
        (task_dir / "htcondor.log").write_text(_log(("000", 7, 0), ("001", 7, 0), ("004", 7, 0), ("001", 7, 0), ("009", 7, 0)))
        assert removed_htcondor_jobs(task_dir) == (1, [0])
        assert HTCondorJobManager().removed_runs(task_dir) == [WHOLE_JOB]

    def test_a_job_that_finished_is_not_removed(self, task_dir):
        (task_dir / "htcondor.log").write_text(_log(("000", 7, 0), ("001", 7, 0), ("005", 7, 0)))
        assert HTCondorJobManager().removed_runs(task_dir) == []

    def test_one_job_per_run_folder_names_the_removed_folders(self, irc_dir):
        (irc_dir / "htcondor.log").write_text(_log(
            ("000", 9, 0), ("000", 9, 1), ("000", 9, 2), ("005", 9, 0), ("009", 9, 1), ("009", 9, 2)))
        assert removed_htcondor_jobs(irc_dir) == (3, [1, 2])
        assert HTCondorJobManager().removed_runs(irc_dir) == ["irc_run2", "irc_run3"]

    def test_only_the_latest_submission_counts(self, task_dir):
        """An earlier removed submission in the same log does not make the latest one removed."""
        (task_dir / "htcondor.log").write_text(_log(("000", 7, 0), ("009", 7, 0), ("000", 8, 0), ("005", 8, 0)))
        assert HTCondorJobManager().removed_runs(task_dir) == []

    def test_other_schedulers_never_report_removed_runs(self, task_dir):
        (task_dir / "htcondor.log").write_text(_log(("000", 7, 0), ("009", 7, 0)))
        assert SGEJobManager().removed_runs(task_dir) == []

    def test_missing_task_dir(self, tmp_path):
        assert HTCondorJobManager().removed_runs(None) == []
        assert HTCondorJobManager().removed_runs(tmp_path / "gone") == []

    def test_resubmit_sets_the_log_aside_and_submits_the_script(self, task_dir, run):
        (task_dir / "htcondor.log").write_text(_log(("000", 7, 0), ("009", 7, 0)))
        calls = run(stdout="1235.0 - 1235.0\n")
        assert HTCondorJobManager().resubmit_removed(task_dir, [WHOLE_JOB]) == "1235.0"
        assert not (task_dir / "htcondor.log").exists()
        assert "(7.000.000)" in (task_dir / "htcondor.attempt1.log").read_text()
        assert calls == [["condor_submit", "-terse", str(task_dir / "htcondor.sub")]]
        # the log set aside is HTCondor's own file: it is not sent to the worker
        assert "attempt1" not in (task_dir / "htcondor.sub").read_text()

    def test_resubmit_runs_only_the_removed_run_folders(self, irc_dir, run):
        (irc_dir / "htcondor.log").write_text(_log(
            ("000", 9, 0), ("000", 9, 1), ("000", 9, 2), ("005", 9, 0), ("009", 9, 1), ("005", 9, 2)))
        run(stdout="1236.0 - 1236.0\n")
        manager = HTCondorJobManager()
        removed = manager.removed_runs(irc_dir)
        assert removed == ["irc_run2"]
        manager.resubmit_removed(irc_dir, removed)
        assert "#HTCONDOR_SPLIT irc_run2\n" in (irc_dir / "submit_irc.sh").read_text()
        submit = (irc_dir / "htcondor.sub").read_text()
        assert "    irc_run2, 2\n" in submit and "irc_run1, 1" not in submit and "irc_run3, 3" not in submit
        # the other runs' folders hold results already brought back: they are not sent to the worker
        assert "transfer_input_files = run_orca_inner.sh, $(run_dir)\n" in submit
        # the rerun is job number 0 of a new submission, and it is still irc_run2
        (irc_dir / "htcondor.log").write_text(_log(("000", 10, 0), ("009", 10, 0)))
        assert manager.removed_runs(irc_dir) == ["irc_run2"]

    def test_second_attempt_log_gets_the_next_number(self, task_dir, run):
        run(stdout="1.0 - 1.0\n")
        (task_dir / "htcondor.attempt1.log").write_text("old\n")
        (task_dir / "htcondor.log").write_text(_log(("000", 8, 0), ("009", 8, 0)))
        HTCondorJobManager().resubmit_removed(task_dir, [WHOLE_JOB])
        assert (task_dir / "htcondor.attempt1.log").read_text() == "old\n"
        assert "(8.000.000)" in (task_dir / "htcondor.attempt2.log").read_text()

    def test_handoff_manager_resubmits_with_a_new_ticket(self, task_dir, tmp_path, run):
        calls = run()
        handoff = tmp_path / "handoff"
        manager = HTCondorHandoffJobManager(handoff)
        (task_dir / "htcondor.log").write_text(_log(("000", 7, 0), ("009", 7, 0)))   # brought back by the dispatcher
        assert manager.removed_runs(task_dir) == [WHOLE_JOB]
        job_id = manager.resubmit_removed(task_dir, [WHOLE_JOB])
        ticket = json.loads((handoff / "ready" / f"{job_id}.json").read_text())
        assert ticket["task_dir"] == str(task_dir.resolve()) and ticket["script"] == "run_crest_cmd.sh"
        assert calls == [] and manager.is_running(job_id)


class TestRemovedJobsReportedByThePoolMonitor:
    """
    With a handoff folder, the dispatcher's job monitor on the pool side writes
    how each job left the queue into the done ticket. That record, not the job
    log, decides which runs were removed.
    """

    @pytest.fixture
    def irc_dir(self, tmp_path):
        task = tmp_path / "task"
        task.mkdir()
        (task / "submit_irc.sh").write_text(
            "#!/bin/bash\n#HTCONDOR request_cpus = 4\n\n#HTCONDOR_SPLIT irc_run1 irc_run2 irc_run3\n"
            ' bash "$_CONDOR_SCRATCH_DIR"/run_orca_inner.sh "$1"\n')
        for i in (1, 2, 3):
            (task / f"irc_run{i}").mkdir()
        return task

    def _done(self, handoff, job_id, history):
        (handoff / "done").mkdir(parents=True, exist_ok=True)
        (handoff / "done" / f"{job_id}.json").write_text(json.dumps(
            {"job_id": job_id, "outcome": "x", "history": history}))

    def test_single_job_reported_removed(self, task_dir, tmp_path):
        manager = HTCondorHandoffJobManager(tmp_path / "handoff")
        self._done(tmp_path / "handoff", "j1", {"proc": "0", "status": "3", "holds": "undefined"})
        assert manager.removed_runs(task_dir, "j1") == [WHOLE_JOB]          # no htcondor.log needed
        assert manager.last_removed_source == "pool job monitor"

    def test_single_job_reported_completed(self, task_dir, tmp_path):
        manager = HTCondorHandoffJobManager(tmp_path / "handoff")
        self._done(tmp_path / "handoff", "j1", {"proc": "0", "status": "4"})
        (task_dir / "htcondor.log").write_text(_log(("000", 7, 0), ("009", 7, 0)))   # a stale log must not overrule it
        assert manager.removed_runs(task_dir, "j1") == []

    def test_cluster_names_the_removed_run_folders(self, irc_dir, tmp_path):
        manager = HTCondorHandoffJobManager(tmp_path / "handoff")
        self._done(tmp_path / "handoff", "j1", {"status": "mixed", "holds": "0", "jobs": [
            {"proc": "2", "status": "3"}, {"proc": "0", "status": "4"}, {"proc": "1", "status": "3"}]})
        assert manager.removed_runs(irc_dir, "j1") == ["irc_run2", "irc_run3"]

    def test_ticket_without_a_record_falls_back_to_the_job_log(self, task_dir, tmp_path):
        manager = HTCondorHandoffJobManager(tmp_path / "handoff")
        self._done(tmp_path / "handoff", "j1", {})
        (task_dir / "htcondor.log").write_text(_log(("000", 7, 0), ("009", 7, 0)))
        assert manager.removed_runs(task_dir, "j1") == [WHOLE_JOB]
        assert manager.last_removed_source == "htcondor.log"

    def test_direct_manager_goes_by_the_job_log(self, task_dir):
        manager = HTCondorJobManager()
        (task_dir / "htcondor.log").write_text(_log(("000", 7, 0), ("009", 7, 0)))
        assert manager.removed_runs(task_dir, "1234.0") == [WHOLE_JOB]
        assert manager.last_removed_source == "htcondor.log"
