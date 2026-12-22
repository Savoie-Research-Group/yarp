# Automatic rerun of jobs removed by the pool

A job that the OSPool removes returns nothing: no ORCA output, no partial files. YARP now detects
this, submits the job again once by itself, and records what happened so that
`scripts/irc_report.py` can show it. Written 2026-12-10.

## 1. What goes wrong

Every DFT job carries a rule that removes it from the queue when it has run longer than its
`max_runtime` on one worker (8 h for TS optimization and IRC in `inputs/dft.template.yaml`), or has
been held for an hour. HTCondor transfers no files back from a removed job. So a stalled job and a
job that simply needs longer look the same afterwards: an empty run folder.

Seen in HBL run `dft/d12` (191 reactions, 2026-12-09/10), before this feature existed:

| What was removed | Reactions | Effect |
|---|---|---|
| The TS-optimization job | 18 | reaction failed, IRC never started |
| Every IRC job of the reaction | 10 | reaction failed |
| Some IRC jobs of the reaction (one job per TS) | 34 | reaction kept, but judged on fewer TS (`TS ok 1/3`) |

## 2. What YARP does now

The removal is seen on OSG, by the job monitor that runs on the access point (the dispatcher's
agent, tmux session `osgd-<project>_dft_<run>` on ap40). It watches the HTCondor queue and, when a
task's jobs have left it, records how each one left: completed, or removed. That record travels
back to CRC in the job's done ticket (`dft/<run>/handoff/done/<job>.json`, field `history`).

On CRC, the YARP driver reads that record before it looks at any output. The rerun is therefore
triggered by what the OSG job monitor reported; `htcondor.log` in the task folder is only the
fallback for a ticket without a record.

| Situation | What the driver does |
|---|---|
| No job was removed | nothing new: the output is checked as before |
| A job was removed, and the task has a rerun left | submits the removed job(s) again; the task stays `submitted` |
| A job was removed again on the rerun | no further try. The run is recorded as lost; the output that did come back is checked as before |

- **Only what was removed is rerun.** An IRC task with three TS is three jobs. If the job of TS 2
  was removed, only `irc_run2` is submitted again; the results of TS 1 and 3 stay in the folder.
- **Same settings.** The rerun uses the same input and the same `max_runtime`. It helps when the
  first job stalled or sat on a bad worker. A calculation that really needs more than the limit is
  removed again.
- **How often.** `htcondor_auto_rerun` in the `osg` profile of `inputs/dft.template.yaml`: 1 by
  default (one rerun, so two tries in total), 0 turns it off.
- **What counts as removed.** HTCondor's final status of the job as the OSG job monitor read it
  from `condor_history` (JobStatus 3). This covers the run-time limit, the one-hour hold limit and
  `condor_rm`. An eviction is not a removal: HTCondor restarts an evicted job by itself.
- **How to see who triggered a rerun.** Each removal record in `STATUS.json` carries
  `reported_by`: `pool job monitor` (the done ticket) or `htcondor.log` (the fallback). The driver
  prints it in `yarp_loop.out`, and `dft_03_status.sh` shows it per event.
- **A rerun of a TS optimization also starts a look-up** for xTB-validated TSs of that reaction
  that were never sent to DFT (section 5).

## 3. Where it is marked

### `scripts/irc_report.py`

```bash
source env.sh
python scripts/irc_report.py dft/<run>            # last column: removed / rerun
python scripts/irc_report.py dft/<run> --per-ts   # per TS: "IRC job removed, NO OUTPUT"
```

The second line of the report counts the affected reactions. The last column reads:

| Text | Meaning | What to do |
|---|---|---|
| (empty) | no job of this reaction's TS optimization or IRC was removed | nothing |
| `TS opt: rerun 1x, ok` or `IRC: rerun 1x, ok` | removed once, the automatic rerun came back | nothing |
| `IRC: rerun 1x, running` | the automatic rerun is still out | wait |
| `IRC: run 2 NO OUTPUT (rerun 1x)` | the job of TS 2 was removed on the rerun as well; that IRC is lost | section 4 |
| `TS opt: NO OUTPUT (rerun 1x)` | the TS-optimization job was removed twice; the reaction failed | section 4 |
| `... NO OUTPUT (not rerun)` | removed, and no automatic rerun was made: the run is from before this feature, or `htcondor_auto_rerun` is 0 | section 4 |

"run N" is the N-th transition state of the reaction (`tsopt_runN`, `irc_runN`). Without a run
number the whole task was one job.

### Other places

| Where | What |
|---|---|
| `bash scripts/dft_03_status.sh <run>` | line "automatic reruns" under the task tally; in `== failures ==` a lost task reads "Removed by the scheduler, no output returned (...)" instead of "Output validation failed." |
| `dft/<run>/STATUS.json`, the task's entry | `auto_reruns` (number of reruns made), `removed_runs` (one record per removal: job id, runs, and `reported_by`), `lost_runs` (runs removed on the last try) |
| `dft/<run>/yarp_loop.out` | "the scheduler removed irc_run2 and nothing came back (reported by: pool job monitor). Submitted again (automatic rerun 1)." |
| `dft/<run>/ts_retry_events.tsv` | for TS optimizations: one line per rerun event with the answer of the look-up for unused validated xTB TSs |
| the task folder in `dft/<run>/SCRATCH/` | `htcondor.attempt1.log`: HTCondor's log of the removed attempt; `htcondor.log`: the rerun |

## 4. When a run is still lost after the rerun

Two removals at the time limit usually mean the calculation needs longer, not that a worker was bad.

| Case | Action |
|---|---|
| Reaction failed (TS optimization or all IRC jobs lost) | stop the driver, then `python -m helper.restart_failed_rxns dft/<run> --all --keep-failed`, then `bash scripts/dft_02_start.sh <run>`. The restarted task gets a fresh automatic rerun |
| Reaction kept, one TS lost its IRC, and that TS matters (label `unintended` or `-`, or the lost TS has the lowest barrier in `--per-ts`) | a new small run of those reactions: `bash scripts/dft_01_prepare.sh <new_run> <hash1,hash2> <xtb_run>` |
| TS optimization removed twice at the limit, or still running after hours, and CPU use was normal (`bash scripts/dft_06_job_health.sh`) | the TS guess is poor: more time rarely helps. Send the xTB TSs that were not used yet: `bash scripts/ts_retry_01_prepare.sh <run> <name>` (section 5, `lessons_learned.md`) |
| IRC removed twice at the limit and CPU use was normal | raise `max_runtime` for the IRC in a copy of `inputs/dft.template.yaml` (keep it under 20 h) and pass the copy to `dft_01_prepare.sh` as its fourth argument |

Runs prepared before 2026-12-10 are not repaired by this feature: their failed tasks are final.
Use the first row for them.

## 5. When a rerun is the wrong tool: poor TS guesses

The automatic rerun repeats the same calculation. That fixes a stall or a bad worker. It does not
fix a TS optimization that is slow because its starting structure (the xTB TS) is far from a DFT
saddle point: on HBL `dft/d12` the median converged TS optimization took 7 cycles and 19 minutes,
and a job at the 8-hour limit had done about 190 cycles without converging.

So every rerun of a TS optimization also triggers a look-up, done by the watcher that
`dft_02_start.sh` starts (tmux `<project>_dft_<run>_tsretry`): does any xTB run of the project hold
a TS of this reaction that the xTB IRC validated and that was never sent to DFT?

| Answer in `dft_03_status.sh` / `ts_retry_events.tsv` | Meaning | What to do |
|---|---|---|
| a number | that many unused validated xTB TSs exist | `bash scripts/ts_retry_01_prepare.sh <dft_run> <name>`, then `dft_01_prepare.sh <dft_new> all <name>` and `dft_02_start.sh <dft_new>` |
| `not available` | no such TS | nothing to send. Option: a new CREST and TS search with g-xTB, **not possible at this time (no container for CREST at g-xTB)** |

The same look-up can be run by hand for everything still out once about 90% of the batch's TS
optimizations have finished (`ts_retry_01_prepare.sh` does that by default).

Reasons, numbers and the full procedure: `lessons_learned.md`.

## 6. Limits

- The rerun doubles the worst-case time of a task: up to two times `max_runtime`.
- The rerun starts from the same TS guess. See section 5 for what to do when the guess is the problem.
- Nothing is learned from the removed attempt, because nothing comes back. Running ORCA under an
  inner time limit, so that a job ends by itself and returns its files, is still an open proposal.
- Other failures are not rerun automatically: an ORCA crash, an IRC that stops at its iteration
  limit, an `unintended` IRC. Those jobs return output, and YARP judges it as before.
- Only HTCondor jobs are covered. Jobs on CRC (SGE) are not.

## 7. What was changed, and how it was checked

| Where | Change |
|---|---|
| YARP `yarp/reaction/external/job_manager.py` | reads the OSG job monitor's record in the done ticket (fallback: `htcondor.log`) for removed jobs; resubmits only those |
| YARP `yarp/progress_yarp.py` (the driver) | reruns removed jobs before judging a task; records `auto_reruns`, `removed_runs`, `lost_runs` |
| YARP `yarp/util/config.py` | new setting `htcondor_auto_rerun` (default 1) |
| YARP `helper/restart_failed_rxns.py` | a manual restart resets the rerun count |
| `scripts/irc_report.py` | column "removed / rerun", per-TS text, count line |
| `scripts/dft_03_status.sh` | line "automatic reruns"; section on rerun events of TS optimizations |
| `scripts/dft_08_ts_retry_watch.sh` | on each rerun event of a TS optimization, looks up unused validated xTB TSs and records the answer |
| YARP `helper/ts_retry_candidates.py`, `scripts/ts_retry_01_prepare.sh` | the look-up itself, and the start pickle for a DFT run on what it finds |
| `inputs/dft.template.yaml` | `htcondor_auto_rerun: 1` written out in the `osg` profile |

Checked: unit tests in YARP (656 pass in the affected folders); the detection against the real
task folders of HBL `d12` and KHP `full` (every failed task there is flagged, no normal one is);
the OSG job monitor's record against the job logs for 637 finished tasks of those two runs (the
same removed jobs in every case); a three-job test task on the OSPool where one job was removed,
detected, and submitted again alone; the watcher on fabricated rerun events.
Seen in production runs since this page was first written: the pool's job monitor reported 376 removed jobs in the HBL and sulfurous-acid DFT runs, and they were resubmitted this way (`agentic/docs/failure_cases.md` in the YARP checkout has the numbers).
Evidence and notes: `debug/261207_htcondor-scheduler/` in the YARP checkout (`NOTES.md`,
`checks/05_auto_rerun/`).
