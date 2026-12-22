#!/usr/bin/env python3
"""
Delete the files of a FINISHED run that nothing reads again: xTB (pysisyphus/CREST) runs and
DFT (ORCA) runs. The kind is recognized by itself (a run folder holding dft.pkl is a DFT run).

Usage:
    python -m helper.clean_finished_scratch <run_dir> [<run_dir> ...]            # dry run: report only
    python -m helper.clean_finished_scratch <run_dir> --apply                    # delete
    python -m helper.clean_finished_scratch <run_dir> --apply --level deep       # also verbose logs / extra trajectories

What is deleted (inside <run_dir>/SCRATCH only; the top of the run folder is never touched):

 xTB runs
  level "safe" (default)
    cycle_*.trj, image_*.trj     GSM intermediate strings (kept by PysisGSM.cleanup's "*.trj" pattern)
    qm_calcs/                    raw per-step xTB output, left behind in failed task/run folders
    *.h5                         pysisyphus dumps (optimization.h5, Hessians, IRC data), failed folders

  level "deep" (adds)
    cos_hei.trj, current_geometries.trj, too_similar.trj               other GSM trajectories
    *_optimizer.log, ts_optimizer.log, calculator.log, internal_coords.log,
    *_optimization.trj, *_irc.trj, finished_irc.trj, optimization.trj  verbose logs / paths of failed folders
    CREST leftovers of failed conformer searches (MDFILES/, METADYN*/, NORMMD*/, crest_rotamers*, .cre_*, gfnff_topo, ...)

What is always kept (xTB):
    every *.xyz (final geometries, IRC end points, splined_hei.xyz, crest_conformers.xyz),
    final_geometries.trj, the per-run inputs and short logs (gsm_N.log, tsopt_N.log, irc_N.log,
    min_opt.log, pysisyphus.log, crest_run.log), *.yaml, *.sh, *.err, *.out at folder level,
    crest.energies, cre_members, htcondor*.log.

 DFT (ORCA) runs, one level (--level is ignored)
    *.err                        ORCA's stderr (mostly one repeated Open MPI line, up to 800 MB a file)
    *.tmp, *.tmp.N               ORCA scratch of runs that did not end as YARP expects
    *.gbw, *.hess, *.property.txt, *.densities, *.densitiesinfo, *.bas*, *.engrad, *.opt,
    *.carthess, *.lastscf, *.lastint, *.lastgrad, *.hostnames, *.bibtex, *.scfgrad.inp
                                 restart and auxiliary files; nothing restarts from them
  kept: *.inp, *.out, every *.xyz (final geometries, IRC end points, *_trj.xyz paths),
    job scripts, htcondor.sub, htcondor*.log, htcondor*.out, htcondor*.err.

What a later rerun needs, and why this is safe for it (docs/scratch_cleanup.md):
    yarp-restart, the ts-retry look-up and the DFT hand-off read xtb.pkl, STATUS.json,
    failed_rxns.pkl, failed_status.json and input.yaml, all at the top of the run folder.
    A restarted task gets a fresh folder; the old one is deleted or renamed by yarp-restart.

Safety:
    - nothing is deleted without --apply;
    - a run with a lock file, or whose yarp_loop.out does not end with the shutdown marker, is
      refused (--force overrides the marker check only);
    - the folder of a task that is still "submitted" in STATUS.json is skipped;
    - folders kept by `yarp-restart --keep-failed` (<folder>.attempt<N>) are skipped unless
      --include-attempts is given;
    - a DFT run whose dispatcher still has a job that is not home (handoff/state not all
      CLEANED) is refused.
Each --apply appends one line to <run_dir>/scratch_cleanup.log.
"""
import argparse
import fnmatch
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

SAFE_FILES = ["cycle_*.trj", "image_*.trj", "*.h5"]
SAFE_DIRS = ["qm_calcs"]
DEEP_FILES = ["cos_hei.trj", "current_geometries.trj", "too_similar.trj",
              "*_optimizer.log", "ts_optimizer.log", "calculator.log", "internal_coords.log",
              "*_optimization.trj", "optimization.trj", "*_irc.trj", "finished_irc.trj",
              "crest_rotamers*", ".cre_*", "crest_dynamics.trj", "gfnff_topo", "crest.restart",
              "*.mdrestart", "crest_best.xyz.tmp", "coord*", "struc.xyz.tmp"]
DEEP_DIRS = ["MDFILES", "METADYN*", "NORMMD*", "OPTIM", "PROP"]
ALWAYS_KEEP = ["*.xyz", "final_geometries.trj", "crest.energies", "cre_members", "htcondor*"]
ORCA_FILES = ["*.err", "*.tmp", "*.tmp.*", "*.gbw", "*.hess", "*.property.txt", "*.densities", "*.densitiesinfo",
              "*.bas[0-9]*", "*.engrad", "*.opt", "*.carthess", "*.lastscf", "*.lastint", "*.lastgrad",
              "*.hostnames", "*.bibtex", "*.scfgrad.inp"]
ORCA_KEEP = ["*.xyz", "htcondor*"]
ATTEMPT = re.compile(r"\.attempt\d+$")
MARKERS = ("Shutdown marker found", "YARP total runtime reached")     # how yarp-loop ends


def match(name, patterns):
    return any(fnmatch.fnmatch(name, p) for p in patterns)


def tree_size(path):
    """(bytes on disk, files) of a directory tree."""
    size = n = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                size += os.lstat(os.path.join(root, f)).st_blocks * 512
                n += 1
            except OSError:
                pass
    return size, n


def refusal(run, force):
    if not (run / "SCRATCH").is_dir():
        return "no SCRATCH folder"
    if (run / ".yarp_run.lock").exists():
        return "lock file .yarp_run.lock present: a progress pass is running (or crashed; check, then remove the lock)"
    out = run / "yarp_loop.out"
    tail = ""
    if out.exists():
        with open(out, "rb") as fh:
            fh.seek(max(0, out.stat().st_size - 4000))
            tail = fh.read().decode(errors="replace")
    if not any(m in tail for m in MARKERS) and not force:
        return (f"yarp_loop.out does not end with '{MARKERS[0]}' or '{MARKERS[1]}': the run has not finished "
                "(use --force if its driver is stopped for good)")
    state = run / "handoff" / "state"
    if state.is_dir():                                  # DFT through the dispatcher: is every job home?
        away = 0
        for ticket in state.glob("*.json"):
            try:
                away += json.loads(ticket.read_text()).get("state") != "CLEANED"
            except (OSError, ValueError):
                away += 1
        if away:
            return f"{away} dispatcher job(s) in handoff/state are not CLEANED yet: results may still arrive"
    return None


def kind_of(run):
    return "orca" if (run / "dft.pkl").exists() else "xtb"


def submitted_folders(run):
    """Names of task folders whose task is still 'submitted' (its job may still write there)."""
    names = set()
    try:
        status = json.loads((run / "STATUS.json").read_text())
    except (OSError, ValueError):
        return None
    for rxn in status.get("reactions", {}).values():
        for meta in rxn.get("tasks", {}).values():
            if meta.get("status") == "submitted" and meta.get("scratch_dir"):
                names.add(Path(meta["scratch_dir"]).name)
    for meta in status.get("global_tasks", {}).values():
        if meta.get("status") == "submitted" and meta.get("scratch_dir"):
            names.add(Path(meta["scratch_dir"]).name)
    return names


def clean_run(run, args):
    why = refusal(run, args.force)
    if why:
        print(f"{run}: REFUSED, {why}")
        return None
    protected = submitted_folders(run)
    if protected is None:
        print(f"{run}: REFUSED, STATUS.json missing or unreadable")
        return None
    kind = kind_of(run) if args.kind == "auto" else args.kind
    if kind == "orca":
        files, dirs, always, level = ORCA_FILES, [], ORCA_KEEP, "orca"
    else:
        files = SAFE_FILES + (DEEP_FILES if args.level == "deep" else [])
        dirs = SAFE_DIRS + (DEEP_DIRS if args.level == "deep" else [])
        always, level = ALWAYS_KEEP, args.level
    tally = {}                      # pattern -> [bytes, files]
    skipped = {"submitted": 0, "attempt": 0}
    errors = 0

    def count(key, size, n):
        t = tally.setdefault(key, [0, 0])
        t[0] += size
        t[1] += n

    for task in sorted(os.scandir(run / "SCRATCH"), key=lambda e: e.name):
        if not task.is_dir(follow_symlinks=False):
            continue
        if task.name in protected:
            skipped["submitted"] += 1
            continue
        if ATTEMPT.search(task.name) and not args.include_attempts:
            skipped["attempt"] += 1
            continue
        for root, dnames, fnames in os.walk(task.path):
            for d in list(dnames):
                if match(d, dirs):
                    dnames.remove(d)                     # do not walk into it
                    full = os.path.join(root, d)
                    size, n = tree_size(full)
                    count(d + "/", size, n)
                    if args.apply:
                        try:
                            shutil.rmtree(full)
                        except OSError:
                            errors += 1
            for f in fnames:
                if match(f, always) or not match(f, files):
                    continue
                full = os.path.join(root, f)
                try:
                    size = os.lstat(full).st_blocks * 512
                except OSError:
                    continue
                count(next(p for p in files if fnmatch.fnmatch(f, p)), size, 1)
                if args.apply:
                    try:
                        os.unlink(full)
                    except OSError:
                        errors += 1
    total = sum(t[0] for t in tally.values())
    nfiles = sum(t[1] for t in tally.values())
    verb = "deleted" if args.apply else "would delete"
    print(f"{run}: {verb} {total / 1e9:.2f} GB in {nfiles} files (level {level})")
    for key, (size, n) in sorted(tally.items(), key=lambda kv: -kv[1][0]):
        print(f"    {size / 1e6:10.1f} MB {n:8d}  {key}")
    if skipped["submitted"]:
        print(f"    skipped {skipped['submitted']} folder(s) of tasks still 'submitted'")
    if skipped["attempt"]:
        print(f"    skipped {skipped['attempt']} kept attempt folder(s) (*.attemptN); --include-attempts cleans them too")
    if errors:
        print(f"    WARNING: {errors} item(s) could not be deleted")
    if args.apply:
        with open(run / "scratch_cleanup.log", "a") as fh:
            fh.write(f"{time.strftime('%F %T')} level={level} deleted_bytes_on_disk={total} files={nfiles} "
                     f"errors={errors} skipped_submitted={skipped['submitted']} skipped_attempts={skipped['attempt']}\n")
    return total


def main():
    ap = argparse.ArgumentParser(description="Delete files of a finished xTB or DFT run that nothing reads again (dry run unless --apply).")
    ap.add_argument("run_dirs", nargs="+", help="run folder(s): the folder holding xtb.pkl or dft.pkl, STATUS.json and SCRATCH/")
    ap.add_argument("--apply", action="store_true", help="really delete (default: only report)")
    ap.add_argument("--level", choices=["safe", "deep"], default="safe", help="xTB runs: safe (default) or deep; see the module text. Ignored for DFT runs")
    ap.add_argument("--kind", choices=["auto", "xtb", "orca"], default="auto",
                    help="which rules to use; auto (default): orca if the run folder holds dft.pkl, else xtb")
    ap.add_argument("--force", action="store_true", help="accept a run whose yarp_loop.out has no shutdown marker (its driver must be stopped)")
    ap.add_argument("--include-attempts", action="store_true", help="also clean folders kept by yarp-restart --keep-failed")
    args = ap.parse_args()
    grand, refused = 0, 0
    for d in args.run_dirs:
        got = clean_run(Path(d).resolve(), args)
        if got is None:
            refused += 1
        else:
            grand += got
    if len(args.run_dirs) > 1:
        print(f"total: {'deleted' if args.apply else 'would delete'} {grand / 1e9:.2f} GB; {refused} run(s) refused")
    if not args.apply:
        print("Dry run: nothing was deleted. Add --apply to delete.")
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
