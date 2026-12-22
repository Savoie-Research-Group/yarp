# DFT refinement on OSG: reference

What a DFT run driven from the cluster with its jobs on the OSPool consists of, what each kind of
job does and costs, and the limits in force. Timings were measured on KHP (12 atoms, 120 basis
functions, B3LYP-D3BJ/6-31+G*, ORCA 6.1.1, 4 cores) unless another system is named. Setup is in
`../README.md`; failures are in `failure_cases.md`.

## 1. What a DFT run is

| Item | Value |
|---|---|
| Input | a finished xTB run's pickle: reactant, product and TS optimized with xTB, xTB IRC done |
| Work | `hl_refine`: reactant/product optimization + frequencies, TS optimization + frequencies, IRC |
| Driver | on the cluster front end, in tmux |
| Jobs | on the OSPool, submitted from the access point by the dispatcher's agent |
| Output | `<run>/dft.pkl`: the input reactions with DFT conformers, barriers and IRC labels added |

The DFT stage makes no new TS guess. It starts from the xTB structures: reactant and product from
the xTB optimization, and every valid xTB TS of a reaction (up to three). The xTB stages are listed
again in the input only so that YARP recognizes their results in the pickle and skips them.

How a stage is sent to the pool, in `input.yaml`:

```yaml
job_manager:
  scheduler: sge                  # default: where every block without run_on runs
  profiles:
    osg:
      scheduler: htcondor
      htcondor_image_map: <project>/inputs/path_to_container
      htcondor_image_prefix: "osdf://"
      htcondor_handoff_dir: <project>/dft/<run>/handoff
...
hl_refine:
  rp_opt:
    run_on: osg                   # optional key; without it the block runs on the cluster
```

Job states in the dispatcher (`handoff/state/<job_id>.json`, summary in `handoff/STATUS.md`):

| State | Meaning | Counts as |
|---|---|---|
| `READY` | ticket written by YARP, not sent yet | pending |
| `UPLOADED` | on the access point; the agent reports `IDLE`, `RUNNING`, `HELD`, `WAITING` or `FINISHED` | pending |
| `RETRIEVED` | files back in the YARP task folder, every checksum verified, done ticket written | complete |
| `CLEANED` | deleted on the access point after the acknowledgement | complete |

## 2. Commands

From a generated project folder, on one front end, with `bash`.

| Step | Command | How to check |
|---|---|---|
| Prepare a run | `bash scripts/dft_01_prepare.sh <run> <N\|all\|validated\|hash1,hash2> <xtb_run> [template]` | `dft/<run>/init.out` ends with "Initialized N reactions"; nothing is submitted |
| Start or restart | `bash scripts/dft_02_start.sh <run> [minutes]` | `tmux ls` shows the driver, dispatcher and TS-retry sessions; safe to run again |
| Status | `bash scripts/dft_03_status.sh <run>` | dispatcher table plus the task tally |
| Stop | `bash scripts/dft_04_stop.sh <run>` | stops the sessions; jobs in the queue keep running |
| Cancel the jobs too | `ssh osg 'condor_rm -constraint "JobBatchName == \"<project>_dft\""'` | `ssh osg condor_q` is empty |
| Labels and barriers | `source env.sh; python scripts/irc_report.py dft/<run> [--per-ts]` | per reaction: DFT IRC label, ΔG‡ from the reactant, ΔG of reaction |
| Change the job limit | `bash scripts/dft_05_set_job_limit.sh <run> <N>` | changes `max_active_jobs` where YARP reads it (inside `STATUS.json`) and the dispatcher cap |
| Job health | `bash scripts/dft_06_job_health.sh` | CPU use per queued job, and whether it moved since the last check |
| Queue | `ssh osg 'condor_q -nobatch'`, `ssh osg 'condor_q -hold'` | |
| Agent log | `ssh osg 'tail yarp-explore/dispatch/<project>_dft_<run>/state/agent.log'` | |

`<N>` picks N reactions with an intended xTB IRC, for pilots; `all` takes every reaction in the pickle.

## 3. The three kinds of job

| | Reactant / product optimization | TS optimization | IRC |
|---|---|---|---|
| YARP task | `hl_refine.reactant_optimization`, `.product_optimization` | `hl_refine.transition_state_optimization` | `hl_refine.irc_validation` |
| ORCA keywords | `! OPT Freq` | `! OptTS Freq`, exact Hessian every step | `! IRC`, `InitHess calc_anfreq`, `MaxIter 300` |
| Starts from | xTB-optimized R / P | each valid xTB TS (up to 3) | each valid DFT TS |
| Folder layout | files in the task folder | `tsopt_run1..N/` | `irc_run1..N/` |
| Jobs per task | 1 | one per TS guess | one per TS |
| Measured ORCA time (KHP) | 3.5 to 22 min | 8 to 16 min per TS | 1 h 09 to 1 h 52 per TS (249 to 396 iterations) |
| `max_runtime` in the template | 6 h | 8 h | 8 h |
| What YARP accepts | "OPTIMIZATION HAS CONVERGED" and normal termination | at least one run converged; one imaginary mode | "THE IRC HAS CONVERGED" twice (both directions) and normal termination |
| What it gives | G, H, frequencies of R and P | G of each TS, so the barrier G(TS) − G(R) | the label (intended / inverse_intended / unintended); not the barrier |

- Identical species share one job.
- Fixed cost per job: fetching the 4.6 GB ORCA image and the inputs took about 2 min.
- Jobs ran with 4 cores and 2000 MB per core, on CPUs with AVX2 (`Microarch >= "x86_64-v3"`).
- YARP's ORCA scripts were written for 6.0.1 and worked unchanged with 6.1.1.
- TS optimizations on HBL (13 atoms, 430 converged): median 7 cycles and 19 min, 90th percentile 41
  cycles and 95 min, longest 193 cycles and 6.2 h; median 2.5 min per cycle.
- IRC on KHP: about 36 s per iteration with 4 processes, about 200 s with 1.

## 4. Time limits in force

All are enforced by HTCondor from outside; a job removed this way returns no files.

| Limit | Value | Then |
|---|---|---|
| Running longer than the task's `max_runtime` | 6 h / 8 h / 8 h | removed; YARP submits it again once (`htcondor_auto_rerun`), then marks it lost |
| On hold | 1 h | removed (the agent resubmits once) |
| OSPool's own limit | 20 h of execution | put on hold |
| Held for a file-transfer error | up to 2 times | released automatically after 10 min |
| Evicted by the pool | any time | starts again from the beginning; the clock restarts |
| YARP driver | 48 h (argument of `dft_02_start.sh`) | loop stops; run `dft_02_start.sh` again |

## 5. A full run, for scale

KHP, all 41 reactions of one xTB replica, 50 to 60 jobs on the access point at once:

| Measured | Value |
|---|---|
| Wall time | 15.9 h |
| HTCondor task submissions | 121 |
| Evictions absorbed without intervention | 64 |
| Reactions with a DFT IRC result | 36 after the run, 39 after restarting the 5 failures |
| Reference products with an intended DFT path | 14 of 16 after the run; 16 of 16 with a small rerun at IRC `max_cycles` 600 |
| DFT barriers against the 2021 reference (pilot, 2 reactions) | within 4 kcal/mol |

## 6. Open items

| Item | State |
|---|---|
| Inner time limit on ORCA so a hung run returns its files | proposed |
| Why an IRC job stalls | unknown |
| One `max_active_jobs` for cluster and pool together | per-profile limit not implemented |
| GSM TS guess under HTCondor | not supported, so the xTB stages cannot run fully on the pool |
| Merge the xTB replicas before a DFT run | not done; a run starts from one replica |
| A container with CREST at g-xTB | not available |
