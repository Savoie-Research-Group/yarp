# Scratch file retention: which run files are needed

Which files in a YARP run folder are needed after the run, which are kept only for reading by a person, and which are leftovers that can be deleted. Written 2026-12-15 from two finished xTB runs and one finished DFT run of the agentic-YARP projects.

**Short answer:** after a run has finished, YARP itself needs only the files at the top of the run folder. Everything under `SCRATCH/` has already been read into the pickle. About 95% of the disk space of an xTB run is in two kinds of leftover: the GSM trajectory files of successful TS guesses, and the complete working folders of failed tasks. Neither is read again.

## How this was checked

- **Code**: read in `the YARP checkout`, which is `d75574d` plus local, uncommitted HTCondor changes. The `cleanup()` methods of the xTB calculators are the same as at `d75574d`; the local changes touch the ORCA `cleanup()` in `irc_val.py` and `ts_opt.py`.
- **Measured**: every file of three finished runs was listed with its size on disk (`find -printf '%s %b %P'`):

| Run | Kind | Reactions | Files | On disk |
|---|---|---|---|---|
| `HBL/xtb/d2_r1` | GFN2-xTB, closed shell | 327 | 349,691 | 4.72 GB |
| `SulfurousAcid/xtb/d3_m1_r1` | g-xTB, singlet | 630 | 679,608 | 7.10 GB |
| `SulfurousAcid/dft/d2_m1` | ORCA on OSG | 59 | 6,161 | 3.71 GB |

- **Cleanup**: done on 2026-12-15 with the script described at the end; the sizes in the tables are from before it.

## What YARP does by itself

Code: `yarp/progress_yarp.py` (PASS 1.2) calls `calc.cleanup()` only when a task's output passed `check_output()` and `scrape_data()` succeeded. So:

- **A task that finished normally** is pruned to a short keep-list (table below).
- **A task that failed** is not touched: its whole working folder stays.
- **A failed run inside a task that otherwise succeeded** (one of several `gsm_run<N>`, `tsopt_run<N>`, `irc_run<N>`) also stays complete when `keep_crash_logs: True` is set for that task. The project inputs set it for `ts_guess`, `ts_opt` and `irc_val`; the default is `False`.

Keep-lists of the xTB calculators (code: the `cleanup()` method of each file in `yarp/reaction/external/`):

| Task | Kept after success | Deleted after success |
|---|---|---|
| Pre-optimization, optimization (`min_opt.py`) | `min_opt.yaml`, `min_opt.log`, `initial_geom.xyz`, `final_geometry.xyz`, `run_pysis_rpopt.sh` | `qm_calcs/`, Hessian, everything else |
| CREST (`conf_gen.py`) | `crest_conformers.xyz`, `cre_members`, `crest.energies`, `crest_run.log`, the input xyz, `run_crest_cmd.sh` | all other CREST files |
| GSM TS guess (`ts_guess.py`) | `gsm_<N>_input.yaml`, `gsm_<N>.log`, `splined_hei.xyz`, **every `*.trj` and `*.xyz`** | `qm_calcs/`, `*.h5`, other logs |
| TS optimization (`ts_opt.py`) | `tsopt_<N>_input.yaml`, `tsopt_<N>.log`, `ts_final_geometry.xyz` | `qm_calcs/`, Hessians, everything else |
| IRC (`irc_val.py`) | `irc_<N>_input.yaml`, `irc_<N>.log`, `forward_end_opt.xyz`, `backward_end_opt.xyz` | `qm_calcs/`, `*.h5`, trajectories, everything else |

The GSM rule keeps trajectories by pattern, and that is where the space goes: pysisyphus writes one `cycle_<N>.trj` per optimization cycle and one `image_<N>.trj` per image.

## Where the space is (measured)

| Part of the run folder | `HBL/xtb/d2_r1` | `SulfurousAcid/xtb/d3_m1_r1` |
|---|---|---|
| Top-level files (`xtb.pkl`, `STATUS.json`, ...) | 0.03 GB | 0.03 GB |
| GSM `*.trj` in successful TS guesses | 2.31 GB (49%) | 2.07 GB (29%) |
| Working folders of failed tasks and failed runs | 2.23 GB (47%) | 4.76 GB (67%) |
| Everything else YARP kept (final geometries, logs, inputs, CREST conformers) | 0.15 GB (3%) | 0.24 GB (3%) |

Inside the two large parts:

- **GSM trajectories**: `cycle_<N>.trj` and `image_<N>.trj` are 96% of them (2.21 GB in 75,389 files for the HBL run). The other four (`cos_hei.trj`, `current_geometries.trj`, `final_geometries.trj`, `too_similar.trj`) are about 0.1 GB together.
- **Failed folders**: almost all of it is `qm_calcs/`, the per-step xTB output of pysisyphus (`*.out`, `*.gradient`, `*.charges`, `*.xcontrol`), followed by `optimization.h5` and `ts_hess_calc_cyc_<N>.h5`. In the HBL run 162 such folders hold 254,419 files; in the g-xTB run 458 folders hold 557,758 files.
- **Job scripts (`*.sh`) are not a space problem**: 2,694 files, 11 MB in the HBL run. They show up because there are many of them, each taking one 4 KB block.
- **Small files cost more than their content**: the HBL run holds 3.62 GB of data in 4.72 GB of disk, because 350,000 files each round up to a block.

## Needed, useful, not needed

**Needed (do not delete):** the top of the run folder.

| File | Why |
|---|---|
| `xtb.pkl` / `dft.pkl` | all results: geometries, energies, TSs, IRC end points and labels, conformers. The DFT hand-off, the reports and the exploration scripts read only this |
| `STATUS.json` | task states; needed to continue or restart the run |
| `failed_rxns.pkl`, `failed_status.json` | needed by `yarp-restart` and the failure reports |
| `input.yaml`, `init.out`, `yarp_loop.out`, `driver.log` | settings and the record of what happened |
| DFT runs only: `xtb_start.pkl`, `handoff/` | starting structures and the dispatcher's ledger |

**Useful for a person, not read by YARP again (small, about 3% of a run):** what `cleanup()` keeps for successful tasks, except the GSM trajectories. That is the final geometry of each step, the pysisyphus log and input of each run, and `crest_conformers.xyz` with `crest.energies`. They let you look at a structure or a log without opening the pickle. Code: `scrape_data()` reads `final_geometry.xyz`, `crest_conformers.xyz`, `splined_hei.xyz`, `final_geometries.trj`, `ts_final_geometry.xyz` and the IRC end points once, when the task finishes; no later task reads another task's folder.

**Not needed once the run has finished:**

| What | Where | Note |
|---|---|---|
| `cycle_<N>.trj`, `image_<N>.trj` | every `gsm_run<N>/` | intermediate GSM strings; never read by YARP |
| `cos_hei.trj`, `current_geometries.trj`, `too_similar.trj`, `final_geometries.trj` | every `gsm_run<N>/` | `final_geometries.trj` is read once at scrape time, then not again; keep it if you want to view the final string |
| `qm_calcs/` | failed task and run folders | raw xTB output of every optimization step |
| `*.h5` (`optimization.h5`, `ts_hess_calc_cyc_<N>.h5`, `*_irc_data.h5`, `hess_init_irc.h5`) | failed task and run folders | pysisyphus dumps |
| `*_optimizer.log`, `calculator.log`, `internal_coords.log`, IRC `*.trj` | failed task and run folders | verbose logs; the short `gsm_<N>.log`, `irc_<N>.log`, `tsopt_<N>.log` and `pysisyphus.log` are enough to see why a run failed |

The failed folders are the only place where the cause of a failure can be looked up, so delete `qm_calcs/` and the `*.h5` files from them and keep their logs. `yarp-restart` deletes a failed task's folder itself before it retries, so it does not depend on the content.

## DFT runs

Measured on three finished runs (2026-12-15). The space is in a few large files of the few runs that did not end as YARP expects, not in many small ones.

| Kind of file | `HBL/dft/d12` (191 reactions) | `SulfurousAcid/dft/d2_m1` (59) | `SulfurousAcid/dft/d1_m3` (8) | Needed? |
|---|---|---|---|---|
| ORCA scratch `*.tmp`, `*.tmp.N` | 1.67 GB | 0.68 GB | 0.09 GB | no |
| `*.err` | 0.44 GB | 2.44 GB | 0.79 GB | no |
| `*.out` | 0.96 GB | 0.30 GB | 0.20 GB | yes |
| `*.property.txt` | 0.23 GB | 0.10 GB | 0.11 GB | no |
| `*.gbw` | 0.13 GB | 0.07 GB | 0.01 GB | no |
| `*.hess` | 0.12 GB | 0.05 GB | 0.07 GB | no |
| other ORCA files (`.densities`, `.bas*`, `.lastscf`, ...) | 0.07 GB | 0.03 GB | 0.01 GB | no |
| paths `*_trj.xyz` | 0.06 GB | 0.01 GB | 0.00 GB | keep: the only record of the path |
| geometries, inputs, job scripts, `htcondor*` | 0.02 GB | 0.01 GB | 0.00 GB | yes |
| outside `SCRATCH/` (pickles, `STATUS.json`, `handoff/`, ...) | 0.09 GB | 0.01 GB | 0.00 GB | yes |
| **Total** | **3.78 GB** | **3.71 GB** | **1.28 GB** | |

- **Few folders hold almost everything.** In `HBL/dft/d12`, 876 of 918 TS-optimization and IRC run folders were already pruned by YARP to their keep-list (input, output, final geometries, IRC path). The other 42 held the full ORCA scratch: in 22 ORCA stopped with an error, in 20 ORCA ended normally but YARP did not count the run as successful.
- **Why YARP leaves them** (code: `cleanup()` in `ts_opt.py`, `irc_val.py`, `min_opt.py`): cleanup runs only for a task that finished normally, and with `keep_crash_logs: True` it skips every run folder that was not successful.
- **The `.err` files are one line repeated.** The largest (604 MB) is Open MPI's `Read -1, expected <n>, errno = 1`, written for as long as the job ran.
- **The restart files are not used.** Nothing in YARP or the project scripts restarts an ORCA job from `*.gbw` or `*.hess`, and an IRC search cannot be continued from them. A Hessian that a later step needs (the TS Hessian for the IRC) is stored in `dft.pkl` when the TS optimization is scraped.
- **What reruns and reports do read** in a DFT task folder: `htcondor.log` (the "removed / rerun" column of `scripts/irc_report.py` for older runs), and the whole folder of a task that is still `submitted`. Both are kept by the cleanup; see `docs/scratch_cleanup.md`.

### Stopping the files at the source (not done; changes to YARP)

| Cause | Possible change | Status |
|---|---|---|
| Repeated Open MPI line in `.err` | set `OMPI_MCA_btl_vader_single_copy_mechanism=none` in the ORCA job script; the message is Open MPI's shared-memory copy between processes being refused inside the container | known remedy for this message; not tried here |
| ORCA scratch comes back from OSG | delete `*.tmp*` in the job script when ORCA exits, before HTCondor transfers the folder back | not tried |
| `keep_crash_logs` keeps everything of an unsuccessful run | a second keep-list for unsuccessful ORCA runs in `cleanup()` | not tried |

## What deleting frees

Estimated before cleaning, from the two xTB runs that were measured: roughly 90% of an xTB run, about 115 to 120 GB of the 131 GB of xTB runs in HBL and SulfurousAcid.

Done on 2026-12-15:

| What | Freed |
|---|---|
| 32 finished xTB runs of HBL and SulfurousAcid, level `safe` | 87.2 GB |
| 10 finished DFT runs of HBL and SulfurousAcid | 8.75 GB (70 to 91% of the three runs measured) |

The xTB figure is below the estimate because the three HBL depth-3 runs (38 GB) were still running and were left out, and because the folders of tasks still marked `submitted` are skipped.

## Cleaning up

Use the script `helper/clean_finished_scratch.py` (added 2026-12-15): it deletes what is listed above as not needed, for xTB and DFT runs, refuses a run that has not finished, and skips folders a rerun still needs. Instructions, and what each kind of rerun reads: `docs/scratch_cleanup.md`.

To stop the trajectories from piling up in new runs, the `keep_patterns` in `PysisGSM.cleanup()` (`yarp/reaction/external/ts_guess.py`) would have to drop `*.trj`, or list only `final_geometries.trj`. That is a code change and has not been made.
