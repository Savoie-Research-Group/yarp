"""Tests for helper/clean_finished_scratch.py (deleting leftovers of a finished xTB run)."""
import argparse
import json

from helper.clean_finished_scratch import clean_run


def make_run(tmp_path, marker=True, submitted=None):
    run = tmp_path / "run"
    ok = run / "SCRATCH" / "1.0_ll_path.ts_guess" / "gsm_run1"
    bad = run / "SCRATCH" / "2.0_ll_refine.irc_validation" / "irc_run1"
    for d in (ok, bad / "qm_calcs"):
        d.mkdir(parents=True)
    for name in ("cycle_001.trj", "image_003.trj", "cos_hei.trj", "final_geometries.trj", "splined_hei.xyz", "gsm_1.log"):
        (ok / name).write_text("x")
    for name in ("optimization.h5", "irc_1.log", "calculator.log", "forward_end_opt.xyz"):
        (bad / name).write_text("x")
    (bad / "qm_calcs" / "irc_000.000.xtb.out").write_text("x")
    (run / "xtb.pkl").write_text("x")
    (run / "yarp_loop.out").write_text("...\nShutdown marker found in output file; exiting loop.\n" if marker else "...\n")
    tasks = {"ll_refine.irc_validation": {"status": "submitted" if submitted else "finished_with_error",
                                          "scratch_dir": str(bad.parent)}}
    (run / "STATUS.json").write_text(json.dumps({"reactions": {"2.0": {"tasks": tasks}}}))
    return run, ok, bad


def args(**kw):
    base = dict(apply=True, level="safe", force=False, include_attempts=False, kind="auto")
    base.update(kw)
    return argparse.Namespace(**base)


def test_dry_run_deletes_nothing(tmp_path):
    run, ok, bad = make_run(tmp_path)
    assert clean_run(run, args(apply=False)) > 0
    assert (ok / "cycle_001.trj").exists() and (bad / "qm_calcs").exists()
    assert not (run / "scratch_cleanup.log").exists()


def test_safe_level_removes_leftovers_and_keeps_results(tmp_path):
    run, ok, bad = make_run(tmp_path)
    clean_run(run, args())
    for gone in (ok / "cycle_001.trj", ok / "image_003.trj", bad / "qm_calcs", bad / "optimization.h5"):
        assert not gone.exists()
    for kept in (ok / "cos_hei.trj", ok / "final_geometries.trj", ok / "splined_hei.xyz", ok / "gsm_1.log",
                 bad / "irc_1.log", bad / "calculator.log", bad / "forward_end_opt.xyz", run / "xtb.pkl"):
        assert kept.exists()
    assert (run / "scratch_cleanup.log").read_text().count("level=safe") == 1


def test_deep_level_also_removes_verbose_files(tmp_path):
    run, ok, bad = make_run(tmp_path)
    clean_run(run, args(level="deep"))
    assert not (ok / "cos_hei.trj").exists() and not (bad / "calculator.log").exists()
    assert (ok / "final_geometries.trj").exists() and (bad / "irc_1.log").exists()


def test_unfinished_run_is_refused_unless_forced(tmp_path):
    run, ok, _ = make_run(tmp_path, marker=False)
    assert clean_run(run, args()) is None
    assert (ok / "cycle_001.trj").exists()
    assert clean_run(run, args(force=True)) > 0


def test_locked_run_is_refused(tmp_path):
    run, ok, _ = make_run(tmp_path)
    (run / ".yarp_run.lock").write_text("")
    assert clean_run(run, args(force=True)) is None
    assert (ok / "cycle_001.trj").exists()


def test_run_that_stopped_at_total_runtime_counts_as_ended(tmp_path):
    run, ok, _ = make_run(tmp_path, marker=False)
    (run / "yarp_loop.out").write_text("...\nYARP total runtime reached. Shutting down.\n")
    assert clean_run(run, args()) > 0
    assert not (ok / "cycle_001.trj").exists()


def make_dft_run(tmp_path, job_state="CLEANED"):
    run = tmp_path / "dft"
    task = run / "SCRATCH" / "3.0_hl_refine.irc_validation"
    rd = task / "irc_run1"
    rd.mkdir(parents=True)
    names = ["irc_1.inp", "irc_1.out", "irc_1.err", "irc_1.gbw", "irc_1.hess", "irc_1.003.hess", "irc_1.fxc0.tmp",
             "irc_1.cpscfdata.tmp.0", "irc_1.property.txt", "irc_1.densities", "irc_1.bas0", "irc_1_IRC_F.gbw",
             "irc_1_IRC_F.xyz", "irc_1_IRC_B.xyz", "irc_1_IRC_Full_trj.xyz", "irc_1_IRC_F.scfgrad.inp", "irc_1.engrad"]
    for name in names:
        (rd / name).write_text("x")
    for name in ("htcondor.log", "htcondor.attempt1.log", "htcondor.sub", "htcondor.1.err", "run_orca_inner.sh", "submit_irc.sh"):
        (task / name).write_text("x")
    (run / "dft.pkl").write_text("x")
    (run / "yarp_loop.out").write_text("Shutdown marker found in output file; exiting loop.\n")
    (run / "STATUS.json").write_text(json.dumps({"reactions": {}}))
    (run / "handoff" / "state").mkdir(parents=True)
    (run / "handoff" / "state" / "j1.json").write_text(json.dumps({"state": job_state}))
    return run, task, rd


def test_dft_run_loses_err_tmp_and_restart_files_only(tmp_path):
    run, task, rd = make_dft_run(tmp_path)
    assert clean_run(run, args()) > 0
    assert sorted(p.name for p in rd.iterdir()) == ["irc_1.inp", "irc_1.out", "irc_1_IRC_B.xyz", "irc_1_IRC_F.xyz",
                                                    "irc_1_IRC_Full_trj.xyz"]
    assert sorted(p.name for p in task.iterdir() if p.is_file()) == [
        "htcondor.1.err", "htcondor.attempt1.log", "htcondor.log", "htcondor.sub", "run_orca_inner.sh", "submit_irc.sh"]
    assert (run / "dft.pkl").exists() and (run / "handoff" / "state" / "j1.json").exists()
    assert "level=orca" in (run / "scratch_cleanup.log").read_text()


def test_dft_run_with_a_job_not_home_is_refused(tmp_path):
    run, _, rd = make_dft_run(tmp_path, job_state="RETRIEVED")
    assert clean_run(run, args(force=True)) is None
    assert (rd / "irc_1.gbw").exists()


def test_xtb_rules_do_not_apply_in_a_dft_run(tmp_path):
    run, _, rd = make_dft_run(tmp_path)
    (rd / "cycle_001.trj").write_text("x")
    clean_run(run, args())
    assert (rd / "cycle_001.trj").exists()


def test_folder_of_submitted_task_is_skipped(tmp_path):
    run, ok, bad = make_run(tmp_path, submitted=True)
    clean_run(run, args())
    assert (bad / "qm_calcs").exists() and (bad / "optimization.h5").exists()
    assert not (ok / "cycle_001.trj").exists()


def test_kept_attempt_folder_is_skipped_by_default(tmp_path):
    run, _, bad = make_run(tmp_path)
    attempt = bad.parent.rename(bad.parent.parent / (bad.parent.name + ".attempt1"))
    clean_run(run, args())
    assert (attempt / "irc_run1" / "qm_calcs").exists()
    clean_run(run, args(include_attempts=True))
    assert not (attempt / "irc_run1" / "qm_calcs").exists()
