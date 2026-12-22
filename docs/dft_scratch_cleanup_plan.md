# Plan: cleaning up finished DFT runs

> **Status 2026-12-15: carried out.** Steps 1 to 3 are done: the ORCA rules are in `helper/clean_finished_scratch.py`, tested, and applied to the ten finished DFT runs (8.75 GB freed). The instructions are merged into `docs/scratch_cleanup.md` and the measurements into `docs/scratch_file_retention.md`; read those, not this page. Decisions taken by the user: `.err` files are deleted, not shortened (decision 1); restart files are deleted (decision 2); `.out` files are left as they are (decision 3). Step 4 (stopping the files at the source) is still open. The text below is the plan as written before that.

A plan for cleaning the task folders of finished DFT (ORCA on OSG) runs, to be merged later with the xTB cleanup (`helper/clean_finished_scratch.py`). Written 2026-12-15. **Nothing here is built and no DFT file was deleted.**

## Summary

- DFT runs are small next to xTB: about 12 GB in all three projects, against 131 GB of xTB runs before cleaning. Cleaning them would free roughly 9 GB.
- The space is in three things: ORCA scratch (`*.tmp`) of the few runs that did not end as YARP expects, `.err` files filled with one repeated Open MPI line, and restart files (`*.gbw`, numbered `*.hess`, `*.property.txt`).
- Every rerun path reads the top-level files, `handoff/` and, in two cases, small files in the task folders. The plan keeps all of those.
- Two of the three causes can be stopped at the source, which is worth more than cleaning afterwards.

## What was measured

Every file of three finished DFT runs was listed with its size on disk (2026-12-15):

| Kind of file | `HBL/dft/d12` (191 reactions) | `SulfurousAcid/dft/d2_m1` (59) | `SulfurousAcid/dft/d1_m3` (8) | Needed? |
|---|---|---|---|---|
| ORCA scratch `*.tmp`, `*.tmp.N` | 1.67 GB | 0.68 GB | 0.09 GB | no |
| `*.err` | 0.44 GB | 2.44 GB | 0.79 GB | only the lines that are not the repeated MPI line |
| `*.out` | 0.96 GB | 0.30 GB | 0.20 GB | yes |
| `*.property.txt` | 0.23 GB | 0.10 GB | 0.11 GB | no |
| `*.gbw` | 0.13 GB | 0.07 GB | 0.01 GB | no (see open decision 2) |
| numbered `*.hess` | 0.12 GB | 0.05 GB | 0.07 GB | no (see open decision 2) |
| other ORCA files (`.densities`, `.bas*`, `.lastscf`, ...) | 0.07 GB | 0.03 GB | 0.01 GB | no |
| IRC and optimization paths `*_trj.xyz` | 0.06 GB | 0.01 GB | 0.00 GB | keep (small, the only record of the path) |
| geometries, inputs, job scripts, `htcondor*` | 0.02 GB | 0.01 GB | 0.00 GB | yes |
| outside `SCRATCH/` (pickles, `STATUS.json`, `handoff/`, `restart_backups/`, ...) | 0.09 GB | 0.01 GB | 0.00 GB | yes |
| **Total** | **3.78 GB** | **3.71 GB** | **1.28 GB** | |
| **Removable** | about 2.7 GB (70%) | about 3.4 GB (91%) | about 1.1 GB (84%) | |

Two details behind the table:

- **Few folders hold almost everything.** In `HBL/dft/d12`, 876 of 918 TS-optimization and IRC run folders were already pruned by YARP to their keep-list (input, output, final geometries, IRC path). The other 42 hold the full ORCA scratch. In 22 of them ORCA stopped with an error; in 20 ORCA ended normally but YARP did not count the run as successful.
- **The `.err` files are one line repeated.** The largest (604 MB) is `Read -1, expected <n>, errno = 1` from Open MPI, written for as long as the job ran. Five TS-optimization `.err` files make up 1.6 GB of `SulfurousAcid/dft/d2_m1`.

Why YARP leaves these (read from the code of the `yarp-htcondor` checkout): `cleanup()` runs only when a task finished normally, and with `keep_crash_logs: True` (set in the project inputs) it skips every run folder that was not successful. Unlike xTB, there is no pile of intermediate files in successful runs.

## What a DFT rerun needs

From `HBL/auto_rerun.md` and the code:

| Rerun or report | What it reads | Consequence for the cleanup |
|---|---|---|
| Automatic rerun of a job the pool removed (driver running) | the task folder: job script, `htcondor.sub`, the inputs in the run folders, `htcondor.log` | never clean a run whose driver or dispatcher is running; skip folders of tasks still `submitted` |
| Continuing a run that stopped at its total runtime (`dft_02_start.sh <run>`; `HBL/dft/d12` is in this state with 2 IRC tasks) | top-level files, `handoff/`, and the folders of `submitted` tasks | the same skip |
| Restart of failed reactions (`helper.restart_failed_rxns --all --keep-failed`) | `STATUS.json`, `dft.pkl`, `failed_rxns.pkl`, `failed_status.json`, `input.yaml`; renames the failed folder to `<folder>.attemptN` and starts a fresh one | top-level files are never touched; `*.attemptN` folders are skipped |
| `scripts/irc_report.py`, column "removed / rerun" | `STATUS.json`; for runs made before the rerun record existed, `htcondor.log` in the task folder | keep `htcondor*.log` and `htcondor.sub` |
| Removal records | `handoff/done/<job>.json`, `handoff/ledger.tsv` | keep `handoff/` whole (8 MB) |
| TS retry with unused xTB TSs, a new small DFT run | `xtb/*/xtb.pkl`, `dft/<run>/STATUS.json`, `ts_retry_events*` | nothing in `SCRATCH/` |
| Running again an IRC that was never judged | the DFT TS and its Hessian, both in `dft.pkl` | nothing in `SCRATCH/` |
| Looking at why a run failed | `*.out`, the last geometry, `*_trj.xyz`, the non-repeated lines of `*.err`, `htcondor.N.out/err` | keep all of these |

Not needed by any of these: `*.tmp`, `*.gbw`, `*.property.txt`, `*.densities`, `*.bas*`, numbered `*.hess`.

## Plan

### Step 1. Add an ORCA rule set to the existing script

Extend `helper/clean_finished_scratch.py` so that it recognizes the kind of run by itself (a folder with `dft.pkl`, which it refuses today) and applies ORCA rules there.

| Level | Deleted in a DFT run | Kept |
|---|---|---|
| `safe` | `*.tmp`, `*.tmp.*`; `*.gbw`; `*.densities`, `*.densitiesinfo`; `*.bas*`; `*.property.txt`; `*.lastscf`, `*.lastint`, `*.lastgrad`, `*.hostnames`; numbered `*.NNN.hess`. `.err` files larger than 1 MB are replaced by a short version: the lines that are not the repeated MPI line, plus one line saying how many were dropped | `*.inp`, `*.out`, every `*.xyz` including `*_trj.xyz`, final `<name>.hess` if present, job scripts, `htcondor*` |
| `deep` | compress (not delete) `*.out` files larger than 5 MB with gzip; these are optimizations that ran for hundreds of cycles | everything else as above |

Safety checks, same as for xTB plus two for DFT:

1. No lock file; the run has ended (`yarp_loop.out` ends with "Shutdown marker found" or "YARP total runtime reached"; `--force` otherwise).
2. Folders of tasks still `submitted` are skipped; `*.attemptN` folders are skipped.
3. New: every job of the dispatcher is home (`handoff/state/*.json` all `CLEANED`). If not, refuse.
4. New: `handoff/`, `restart_backups/`, `ts_retry_*` are outside `SCRATCH/` and never touched, as now.

Dry run by default, `--apply` to delete, one line per use in `<run>/scratch_cleanup.log`, as for xTB.

### Step 2. Check it

1. Unit tests in `test/helper/test_clean_finished_scratch.py` for the ORCA rules, the `.err` shortening and the two new refusals.
2. A copy of `SulfurousAcid/dft/d1_m3` (1.3 GB, finished): dry run, apply, then confirm that `dft.pkl` loads, `scripts/irc_report.py` gives the same table as before, and `helper.restart_failed_rxns --all --dry-run` lists the same reactions.
3. A copy of a few `HBL/dft/d12` task folders with removed jobs: the "removed / rerun" column of `irc_report.py` is unchanged.

### Step 3. Merge the instructions

One instruction file for both levels of theory: `docs/scratch_cleanup.md` gains a DFT section (what is deleted, what each rerun reads, the two extra checks), and `docs/scratch_file_retention.md` gains the DFT table above. The same on the wiki pages.

### Step 4. Stop the files at the source (changes to YARP; developer's decision)

| Cause | Change | Effect | Status |
|---|---|---|---|
| Repeated Open MPI line in `.err` | set `OMPI_MCA_btl_vader_single_copy_mechanism=none` in the ORCA job script. The message is Open MPI's shared-memory copy between processes being refused inside the container | no more 400 to 800 MB `.err` files; removes 12 to 66% of a DFT run | known remedy for this message; not tried here |
| ORCA scratch of unsuccessful runs comes back from OSG and stays | in the ORCA job script, delete `*.tmp*` when ORCA exits, before HTCondor transfers the folder back | less to transfer from the worker, and the largest leftover never reaches `/groups` | not tried |
| `keep_crash_logs` keeps everything of an unsuccessful run | give the ORCA `cleanup()` a second keep-list for unsuccessful runs (input, output, `.err`, geometries, paths) instead of skipping them | the cleanup script becomes unnecessary for new DFT runs | not tried |

## Open decisions

1. **Shorten or delete large `.err` files.** The plan shortens them, so that a real error message at the end is not lost. Deleting is simpler.
2. **Keep the wavefunction and last Hessian of non-converged TS optimizations?** Nothing uses them today. They would only matter if a "continue this TS optimization" step is added later (`auto_rerun.md` section 6 mentions an inner time limit as an open proposal). Keeping the last `*.hess` and `*.gbw` of unsuccessful TS runs costs about 0.2 GB per run of the size of `HBL/dft/d12`. The plan deletes them.
3. **Compress large `.out` files** (deep level) or leave them. They are needed, but 20 files make up 0.26 GB of `HBL/dft/d12`.
4. **Step 4 first or the script first.** Step 4 prevents most of the problem for new runs; the script is still needed for the runs that exist.

## Not examined

- `test_KHP_fruitfly/dft` (1.4 GB) was not listed.
- The DFT runs of depth 4 of SulfurousAcid are still running and were not looked at.
- The access point on OSG: the dispatcher reports every campaign folder as cleaned (0.0 GB); this was not checked by hand.

Survey scripts and outputs: `debug/261215_scratch-cleanup/checks/02_dft_survey/`.
