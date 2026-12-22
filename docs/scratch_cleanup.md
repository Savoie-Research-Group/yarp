# Cleaning up a finished xTB run

How to free the disk space of an xTB or DFT run once it has finished, with `helper/clean_finished_scratch.py`, without losing anything a later rerun needs. Written 2026-12-15. Which files are needed and why: `docs/scratch_file_retention.md`.

## What the script does

It deletes, inside `<run>/SCRATCH/` only, the files that nothing reads again. The top of the run folder is never touched.

| Level | Deleted | Typical share of a run |
|---|---|---|
| `safe` (default) | `cycle_*.trj` and `image_*.trj` (GSM intermediate strings); `qm_calcs/` (raw xTB output of each optimization step, left in failed folders); `*.h5` (pysisyphus dumps, left in failed folders) | about 90% |
| `deep` (adds) | the other GSM trajectories (`cos_hei.trj`, `current_geometries.trj`, `too_similar.trj`); verbose logs and paths of failed folders (`*_optimizer.log`, `calculator.log`, `internal_coords.log`, `*_optimization.trj`, `*_irc.trj`, `finished_irc.trj`); leftovers of failed CREST searches | a few percent more |

**Always kept:** every `*.xyz` (final geometries, TS, IRC end points, `splined_hei.xyz`, `crest_conformers.xyz`), `final_geometries.trj`, the input and the short log of every run (`gsm_N.log`, `tsopt_N.log`, `irc_N.log`, `min_opt.log`, `pysisyphus.log`, `crest_run.log`), `crest.energies`, `cre_members`, job scripts and `*.err`.

For a DFT (ORCA) run there is one level. The script recognizes a DFT run by the `dft.pkl` in its folder.

| Deleted in a DFT run | Why it is not needed |
|---|---|
| `*.err` | ORCA's stderr. Almost all of it is one Open MPI line repeated for the whole job (up to 800 MB a file); ORCA's own error text is in `*.out` |
| `*.tmp`, `*.tmp.N` | ORCA scratch of runs that did not end as YARP expects |
| `*.gbw`, `*.hess`, `*.property.txt`, `*.densities`, `*.densitiesinfo`, `*.bas*`, `*.engrad`, `*.opt`, `*.carthess`, `*.lastscf`, `*.lastint`, `*.lastgrad`, `*.hostnames`, `*.bibtex`, `*.scfgrad.inp` | restart and auxiliary files. Nothing in YARP or the project scripts restarts from them, and an IRC search cannot be continued from them |

**Always kept in a DFT run:** `*.inp`, `*.out`, every `*.xyz` (final geometries, IRC end points, the `*_trj.xyz` paths), job scripts, `htcondor.sub`, `htcondor*.log`, `htcondor*.out` and `htcondor*.err`, and everything outside `SCRATCH/` (`dft.pkl`, `STATUS.json`, `handoff/`, `restart_backups/`, `ts_retry_*`).

## What a rerun needs, and why the cleanup does not break it

The rerun paths are those of `HBL/auto_rerun.md` (sections 4, 5 and 8). Checked in the code of the `yarp-htcondor` checkout on 2026-12-15:

| Rerun | What it reads | Touched by the cleanup? |
|---|---|---|
| Restart of failed reactions (`yarp-restart`, `python -m helper.restart_failed_rxns <run> --all`) | `STATUS.json`, `xtb.pkl`, `failed_rxns.pkl`, `failed_status.json`, `input.yaml`. Finished steps are fast-forwarded from the data in the pickle. The failed task's old folder is deleted by the restart itself (or renamed to `<folder>.attemptN` with `--keep-failed`), and the retry gets a fresh folder | no |
| Look-up of unused xTB-validated TSs (`scripts/ts_retry_01_prepare.sh`, `helper/ts_retry_candidates.py`) | `xtb/*/xtb.pkl` of every xTB run of the project | no |
| DFT hand-off (`scripts/dft_01_prepare.sh`), a new small DFT run of chosen reactions | `xtb/<run>/xtb.pkl` | no |
| Continuing an xTB run whose driver stopped early (`scripts/xtb_02_drive.sh <run>`) | the top-level files, and the folders of tasks still marked `submitted`, whose output has not been read yet | no: those folders are skipped, and such a run is refused unless `--force` is given |
| New TS guesses from further conformer pairs (`auto_rerun.md` section 8, step 4; not built yet) | the CREST conformers, which are in the pickle; `crest_conformers.xyz` and `crest.energies` are kept as well | no |
| A new xTB search of the same reactions (`ts_retry_01_prepare.sh --new-search`) | makes a new run folder | no |

For DFT runs the reruns read a little more, and all of it is kept:

| Rerun or report (DFT) | What it reads | Touched by the cleanup? |
|---|---|---|
| Automatic rerun of a job the pool removed (only while the driver runs) | the task folder: job script, `htcondor.sub`, the inputs, `htcondor.log` | no: a run that has not ended is refused |
| Continuing a run that stopped at its total runtime (`scripts/dft_02_start.sh <run>`) | top-level files, `handoff/`, the folders of tasks still `submitted` | no: those folders are skipped |
| Restart of failed reactions (`helper.restart_failed_rxns --all --keep-failed`) | the top-level files; renames the failed folder to `<folder>.attemptN` | no |
| `scripts/irc_report.py`, column "removed / rerun" | `STATUS.json`; for older runs `htcondor.log` in the task folder | no: `htcondor*` files are kept |
| Removal records of the OSG job monitor | `handoff/done/`, `handoff/ledger.tsv` | no: outside `SCRATCH/` |
| Running again an IRC that was never judged | the DFT TS and its Hessian, both in `dft.pkl` | no |

**What the cleanup does cost a rerun:** the ability to look inside a failed attempt in full detail. After the `safe` level a failed folder still has its inputs, its short logs and any geometry it produced, which is enough to see where it stopped. The step-by-step xTB outputs (`qm_calcs/`) are gone. If you plan to debug a particular failure at that level, do it before cleaning, or keep that folder with `yarp-restart --keep-failed` (kept attempt folders are skipped by the cleanup).

In a DFT run the cost is the wavefunction and Hessian files of runs that did not finish. Nothing can restart from them today; if a step that continues a TS optimization is added later, it will need them kept (the list is `ORCA_FILES` in the script).

## When to run it

Only on a run that has finished:

- `yarp_loop.out` ends with "Shutdown marker found" (the script checks this), and
- no driver is running for it (`tmux ls` shows no `<project>_xtb_<run>` session), and
- for the exploration projects, the depth has been collected (`bash scripts/explore.sh status`).

Do not run it on the depth that is currently being computed.

For a DFT run two more things must hold, and the script checks both:

- `yarp_loop.out` ends with "Shutdown marker found" or with "YARP total runtime reached" (the driver stopped at its time limit), and
- every job of the dispatcher is home: all tickets in `handoff/state/` say `CLEANED`.

Do not clean a DFT run whose driver or dispatcher session is still running.

## Steps

```bash
cd <project>                 # e.g. <projects>/HBL
source env.sh                # puts the YARP checkout with helper/ on PYTHONPATH

# 1. Dry run: prints what would be deleted, deletes nothing
python -m helper.clean_finished_scratch xtb/d1_r1 xtb/d1_r2 xtb/d1_r3

# 2. Delete
python -m helper.clean_finished_scratch xtb/d1_r1 xtb/d1_r2 xtb/d1_r3 --apply

# 3. Optional: the deep level
python -m helper.clean_finished_scratch xtb/d1_r1 --apply --level deep

# DFT runs: same command, the kind is recognized by itself
python -m helper.clean_finished_scratch dft/d12
python -m helper.clean_finished_scratch dft/d12 --apply
```

Options:

| Option | Meaning |
|---|---|
| (none) | dry run at level `safe` |
| `--apply` | really delete |
| `--level deep` | xTB runs: also the verbose logs and the other trajectories. Ignored for DFT runs |
| `--kind xtb` or `--kind orca` | use these rules whatever the folder holds (default `auto`: `orca` if the folder has `dft.pkl`) |
| `--force` | accept a run whose `yarp_loop.out` has no shutdown marker. Use only when its driver is stopped for good |
| `--include-attempts` | also clean folders kept by `yarp-restart --keep-failed` |

## What the output means

```
.../d1_r1: deleted 0.22 GB in 11912 files (level safe)
          90.6 MB     4178  cycle_*.trj
          81.4 MB     2304  image_*.trj
          44.6 MB     5393  qm_calcs/
           5.5 MB       37  *.h5
    skipped 4 folder(s) of tasks still 'submitted'
```

| Line | Meaning |
|---|---|
| `REFUSED, ...` | nothing was done for this run; the reason follows (not finished, lock file present, no `SCRATCH`, a dispatcher job that is not home yet, unreadable `STATUS.json`) |
| `skipped N folder(s) of tasks still 'submitted'` | the driver ended before it read these tasks' results. Their folders are left complete so that continuing the run can still read them |
| `skipped N kept attempt folder(s)` | folders named `<task>.attemptN`, kept on purpose by a restart |
| `WARNING: N item(s) could not be deleted` | usually a read-only folder; the rest was deleted |

Each `--apply` appends a line with the date, level and freed bytes to `<run>/scratch_cleanup.log`.

## How it was checked

| Check | Result |
|---|---|
| A copy of `HBL/xtb/d1_r1` (240 MB), level `safe` | 28 MB left; 11,912 files deleted; a second dry run finds nothing more |
| The same copy, level `deep` | 18 MB left |
| On the cleaned copy: `xtb.pkl` loads; `python -m helper.restart_failed_rxns <copy> --all --dry-run` | lists the 5 failed reactions as restartable, as before |
| The running `HBL/xtb/d3_r1` | refused (no shutdown marker) |
| Unit tests `test/helper/test_clean_finished_scratch.py` | 7 xTB tests pass: dry run, both levels, refusals, skipped folders |

Saved outputs: `debug/261215_scratch-cleanup/checks/01_copy_of_HBL_d1_r1/` in the YARP checkout.

A dry run on two g-xTB runs (`SulfurousAcid/xtb/d4_m3_r1`, `pilot_m2_r1`) showed the same file kinds as the GFN2 run before the rules were applied to them.

DFT rules (added the same day):

| Check | Result |
|---|---|
| A copy of `SulfurousAcid/dft/d1_m3` (1.2 GB) | 191 MB left; 1,397 files deleted; `dft.pkl` loads; the restart dry run lists the same failed reaction |
| The real runs: `scripts/irc_report.py <run> --per-ts` saved before and after cleaning, for the nine SulfurousAcid runs `d1_m1` to `d3_m3` and `HBL/dft/d12` | identical, line for line |
| `HBL/dft/d12` (stopped at its total runtime, 2 IRC tasks still `submitted`) | accepted; the 2 task folders and 28 kept attempt folders were skipped |
| Unit tests | 11 pass in all (4 for DFT: what is deleted and kept, refusal when a job is not home, xTB rules not applied in a DFT run, a run ended by its time limit) |

Saved outputs: `debug/261215_scratch-cleanup/checks/03_dft_copy_and_reports/`.

Not checked: a real restart carried through on a cleaned run (only the dry run).

## What has been cleaned

| Date | Runs | Freed |
|---|---|---|
| 2026-12-15 | xTB, level `safe`: `HBL/xtb/d1_r1` to `d2_r3` (6 runs); `SulfurousAcid/xtb` depths 1 to 4 and the two pilots (26 runs) | 87.2 GB |
| 2026-12-15 | DFT: `SulfurousAcid/dft/d1_m1` to `d3_m3` (9 runs), `HBL/dft/d12` | 8.75 GB |

Not cleaned: `HBL/xtb/d3_r1` to `d3_r3` and `SulfurousAcid/dft/d4_m1` to `d4_m3` (still running on that day), `test_KHP_fruitfly`, the two SulfurousAcid pilot archives. Each cleaned run has a `scratch_cleanup.log`.
