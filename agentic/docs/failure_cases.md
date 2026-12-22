# Failure cases

A catalogue of what went wrong in the first projects run with this workflow, how to recognize each
case, and what to do. "Seen in" names the project: KHP (3-hydroperoxypropanal, 12 atoms, 41
reactions at DFT), HBL (3-hydroxy-γ-butyrolactone, 13 atoms, 191 reactions in its first DFT run),
SulfurousAcid (DMSO and methanesulfinic acid with OH, H2O and O2, open-shell runs). Numbers are from
those runs' own files unless marked otherwise. Commands are the scripts of a generated project
(`../project_kit/`), run from the project folder.

Related pages copied into every project: `auto_rerun.md` (jobs removed by the pool) and
`lessons_learned.md` (slow or failed TS optimizations).

## 1. First look

| Question | Command | What to look for |
|---|---|---|
| Is the run finished? | `bash scripts/dft_03_status.sh <run>` or `bash scripts/xtb_03_status.sh <run>` | driver not running, `LOOP_EXIT=0` in `driver.log`, last line of `yarp_loop.out` is "Shutdown marker found" |
| Which reactions failed? | same command, section `== failures ==` | hash, the task that failed, the error |
| Labels and barriers | `python scripts/irc_report.py dft/<run> --per-ts` | columns `DFT IRC`, `TS ok`, `IRC task`, `removed / rerun` |
| Anything odd on the pool side? | `cat dft/<run>/handoff/STATUS.md` | link state, section "Needs a look" |
| Which IRC runs gave no result, and why? | `python scripts/irc_lost_check.py dft/<run>` | `cap`, `crash` or `no output` per lost run |
| Are the running jobs working? | `bash scripts/dft_06_job_health.sh`, again 15+ minutes later | "NO CHANGE for 20+ min" means stalled |

Task states:

| What you see | Meaning | Rerun possible? |
|---|---|---|
| `terminated_normally` | the output passed YARP's check | not needed |
| `finished_with_error` | the job came back and its output did not pass; the reaction moved to `failed_rxns.pkl` | yes (section 6) |
| `pending` with "(reaction failed)" | never ran because an earlier task of the reaction failed | it runs after the earlier task is rerun |
| `submitted` after the driver has stopped | the job was still out when the driver stopped | start the driver again |
| `TS ok 2/3` with a label | the reaction succeeded, one of its IRC runs was lost | only by a new small run (section 6) |

The failed task's folder is `<run>/SCRATCH/<reaction>_<stage>.<task>/`. Under HTCondor it holds
`htcondor.log`; after a restart with `--keep-failed` the old folder is kept as `<folder>.attempt<N>`.

Not a failure: an IRC that comes back `unintended`. The calculation worked; the TS connects
something other than this reaction's reactant and product.

## 2. Setting up and getting jobs to run

| # | Signal | Cause | What to do | Seen in |
|---|---|---|---|---|
| S1 | `Permission denied (gssapi-with-mic,keyboard-interactive)` from a scripted `ssh` | `-o BatchMode=yes` switches off the access point's silent second login step | plain `ssh osg '<cmd>'` inside `timeout` | KHP |
| S2 | First driver pass crashes; a second `*.json` sits in the run folder | YARP takes the first `*.json` in a run folder as its status file | keep only `STATUS.json` there; the dispatcher config lives in `<run>/handoff/` | KHP pilot |
| S3 | `which orca` fails inside the image when tried on the access point | the host exports a shell function named `which`; the image is fine | test an image with a small job, not on the access point | KHP |
| S4 | TS or IRC results missing after a job that ran | HTCondor returns top-level files only; TS and IRC write into sub-folders | fixed in YARP: the submit file lists the sub-folders as outputs | KHP |
| S5 | `WAITING` in `handoff/STATUS.md`: "image not found" or "condor_submit failed" | image path wrong, or the submit file was rejected | fix the cause; the agent retries every pass | not seen in a run |
| S6 | "Link to `osg`: **DOWN**" in `handoff/STATUS.md` | the cluster cannot reach the access point | nothing is lost; everything resumes when `ssh osg hostname` works again | not seen in a run |
| S7 | A second numpy in the conda env | `pip install -r environment.yml` | build the env with `conda env create -f environment.yml` | KHP |
| S8 | Sourcing a run script closes the terminal | the scripts use `set -e` and `exit` | run with `bash`; the generated scripts refuse to be sourced | KHP |
| S9 | First driver pass fails on a missing Apptainer temp folder | `/tmp` on the front end is cleaned | the project's `env.sh` recreates the cache and temp folders each time | KHP |
| S10 | SGE logs land in `scripts/logs/` | `qsub` was issued from inside `scripts/` | submit from the project folder | KHP |
| S11 | Jobs cannot be submitted from a long-lived shell (the exploration status page prints the Kerberos ticket state) | SGE on the cluster used here needs a valid Kerberos ticket | start runs from a fresh login shell | SulfurousAcid, HBL |
| S12 | The agent's loop on the access point stops after one pass | the loop changed into a relative folder | fixed in the dispatcher: absolute path | KHP |
| S13 | The agent crashes parsing `condor_q` output | HTCondor prints `undefined` for a count never set | fixed in the agent: such fields are parsed defensively | KHP |

## 3. The driver

Read the end of `<run>/yarp_loop.out`.

| # | Last line | Meaning | What to do | Seen in |
|---|---|---|---|---|
| D1 | "YARP total runtime reached. Shutting down." | the duration limit (48 h by default) | start the driver again | KHP |
| D2 | "progress_yarp.py failed with exit code N; exiting loop." | a pass crashed; on the xTB side most often a rejected `qsub` or a failed image pull | read the traceback above it, fix, start again. If the same traceback returns on every restart, stop and investigate | KHP |
| D3 | no closing line | the process was killed mid-pass | look for `.yarp_run.lock` in the run folder; if its PID is gone, delete it, then start again. With the lock present the loop exits on its first pass | KHP |

Jobs already submitted keep running while the driver is down; the next pass picks them up. Read
from the code, not observed: jobs submitted in a crashed pass may not be recorded and could be
submitted twice.

Do not edit the YARP checkout a running driver uses. The driver imports it on every pass.

## 4. xTB stages (cluster)

| # | Signal | Cause | What to do | Seen in |
|---|---|---|---|---|
| X1 | The same input gives different labels in another run | CREST has no seed; each run samples different conformers | run replicas and take a reaction as validated if any replica validates it. One reaction's xTB barrier was 84.7 in one pilot and 105.3 in another | KHP (one reference product unintended in one run, intended in seven others), SulfurousAcid |
| X2 | A product containing free O2 fails at `product_pre_opt` | O2 is optimized as a singlet | expected; for O2 as a reactant set the multiplicity of the run (`planning_guide.md`, section 5) | KHP |
| X3 | Every reaction of an open-shell run fails at `reactant_pre_opt` | the GFN2-xTB SCC does not converge for the radical + molecule complex. Checked by hand for DMSO + OH: the SCC oscillates between two states with OH a few Å away; `--etemp 1000` made a single point converge | switch the low level to g-xTB (`lot: gxtb`) for these systems | SulfurousAcid pilot (11 of 11 doublet reactions) |
| X4 | With g-xTB the pre-optimization works and CREST at GFN2 fails on the same complexes | CREST accepts `gfn2`, `gfn1`, `gfnff` only | CREST at GFN-FF for open-shell runs; singlet runs kept GFN2 | SulfurousAcid |
| X5 | A known radical addition comes out "not validated" | the step may have no barrier, and the reactant complex can collapse to the adduct during pre-optimization, which rejects the reaction | run the known reactions first as a pilot; force a species in as a start species if the screen removes a step known from experiment | SulfurousAcid |
| X6 | `no_adjmat_change`: TSs found at a few kcal/mol that change no bond | the TS found is a conformational motion, not the reaction | counts as not validated | SulfurousAcid pilot |
| X7 | `product_conformer` or `reactant_conformer`: "Output validation failed." or "Data scraping failed." | CREST's result was rejected. In the one case looked at, CREST reported a topology change of the product. Counts per cause were not taken | the most frequent xTB failure in the multi-species search (over 100 reactions per run at depths 3 and 4); not rerun | SulfurousAcid |
| X8 | A GSM job runs to its `max_runtime` | no per-reaction GSM budget: a string that does not converge runs to the limit (4 h in the templates) | none available in YARP | KHP |
| X9 | Products written as ion pairs or with S+–O- | YARP's Lewis structures keep an octet on sulfur and can split a product into ions | a drawing convention, not another molecule. Split products into neutral molecules and rewrite the SMILES before comparing or reporting (`../examples/network_exploration/sulfurous_acid_gated/smiles_fix.py`) | SulfurousAcid |
| X10 | Fragmentations of a radical are missing from the enumeration | break-1/form-1 and break-2/form-2 do not produce break-1/form-0 steps | enumerate them separately for a radical on its own (`radical_fragmentation` in the example's `network.yaml`) | SulfurousAcid |
| X11 | The next depth has tens of thousands of reactions | unscreened growth: 72 → 3,444 → 56,906 reactions at depths 1 to 3 for HBL; about 46,000 at depth 2 for SulfurousAcid | never run a depth unscreened; `planning_guide.md`, sections 3 and 4 | HBL, SulfurousAcid |
| X12 | Disk fills during xTB runs | a replica is a few GB and tens of thousands of small files; about 90% is GSM trajectory files and failed-task folders | `docs/scratch_cleanup.md` at the top level, after the run has finished | KHP, HBL, SulfurousAcid |

xTB verdicts are a screen. Agreement with a reference can only be judged after DFT.

## 5. DFT jobs on the pool

Look in `htcondor.log` and, per run, the ORCA output if any came back.

| # | Signal | Where | Cause | Will the same job again help? | Seen in |
|---|---|---|---|---|---|
| P1 | "Job was aborted ... PeriodicRemove" and no ORCA output | `htcondor.log` | the job ran longer than `max_runtime` on one worker and was removed; a removed job returns nothing. Either it stalled (P4) or the calculation needs longer (P2, P3) | YARP reruns it once by itself (`htcondor_auto_rerun`). Check the rerun with `dft_06_job_health.sh` | KHP `full`: 3 TS optimizations, 8 IRC runs. HBL first run before the automatic rerun: 18 reactions lost their TS optimization, 10 all IRC jobs, 34 some IRC jobs |
| P2 | TS optimization still running, or removed, after hours with normal CPU use; many cycles without convergence when output exists | `dft_06_job_health.sh`, `tsopt_N.out` | the xTB TS is far from a DFT saddle point. Median converged TS optimization: 7 cycles, 19 min; 6 of 430 needed more than 100 cycles; a job at the 8 h limit had done about 190 (HBL) | no. Send an xTB TS that the xTB IRC validated and that was not used yet; if none exists the answer is "not available" (`lessons_learned.md`) | KHP `full`, HBL |
| P3 | "MAXIMUM NUMBER OF ITERATIONS REACHED - STOPPING IRC RUN" in one direction, ORCA terminated normally | `irc_N.out` | that direction needed more than `max_cycles`; YARP accepts an IRC only if both directions converged | no. A new run with a higher `max_cycles` (600 was used). `irc_lost_check.py` shows where the cut-off path was heading | KHP `full`: 4 IRC runs (4.8 to 7.5 h) |
| P4 | Job listed as running for hours while `condor_q <id> -af RemoteUserCpu` does not change | on the access point | the job stalled on its worker. Nothing can be read from inside a running job here (`condor_ssh_to_job` and `condor_tail` returned nothing) | yes. It ends as P1 at `max_runtime`; `condor_rm <id>` ends it sooner | KHP pilot: one IRC job, 14 h |
| P5 | "ORCA finished by error termination", then "Calling Command: mpirun -np 4 ...", and `irc_N.err` says "mpirun has exited due to process rank ... exiting improperly" | end of `irc_N.out`, `irc_N.err` | ORCA starts a new MPI program for every SCF and gradient; one of those starts failed on that worker | yes: a worker problem | KHP `full`: 6 IRC runs on 6 workers |
| P6 | "Job was evicted" followed by a new "Job executing" | `htcondor.log` | the pool took the worker back; the job starts again from the beginning | nothing to do. A job evicted late and often can end as P1, which is why long serial jobs were split into one job per TS | KHP `full`: 64 times |
| P7 | "Job disconnected ... Job reconnection failed" | `htcondor.log` | the worker dropped the connection | HTCondor reruns it | KHP |
| P8 | `HELD` with a memory reason | `handoff/STATUS.md` | the job used more memory than requested | the agent raises the request by half and releases it, up to 3 times | not seen in a run |
| P9 | Held after 20 h of execution | queue | the OSPool's own limit | keep every `max_runtime` below 20 h | an earlier workflow on the same access point |
| P10 | A job reports 0.4 to 0.5 CPUs used of 4 | `condor_q` | normal for a small molecule: each MPI program lives 0 to 2 s | not a hang. A counter that has stopped is a hang; a low share is not. One process was slower (about 200 s per IRC iteration against 36 s with 4) | KHP |
| P11 | One slow TS guess blocks the other guesses of the reaction | a task ran its guesses one after another in one job | fixed in YARP: under HTCondor each TS guess and each IRC is its own job | KHP `full` |
| P12 | `crest_run.err` of tens of MB with one repeated OpenBLAS warning | CREST job on the pool | cause not investigated | harmless to the result; watch disk | KHP (34.6 MB in one job) |

One-line checks for a whole run, from `dft/<run>/`:

```bash
grep -l "PeriodicRemove" SCRATCH/*/htcondor.log                                  # P1
grep -l "error termination" SCRATCH/*irc_validation/irc_run*/irc_*.out           # P5
grep -l "MAXIMUM NUMBER OF ITERATIONS" SCRATCH/*irc_validation/irc_run*/irc_*.out   # P3
for r in SCRATCH/*irc_validation/irc_run*; do ls $r/irc_*.out >/dev/null 2>&1 || echo $r; done   # IRC runs with no output
```

How well the automatic rerun did: in two HBL and eight SulfurousAcid DFT runs the pool's job monitor
reported 376 removed jobs in 236 tasks; 198 of those tasks then ended normally, and 160 jobs were
removed again on the rerun (counted from each run's `STATUS.json`, with three tasks still out).

## 6. Rerunning

**Failed reactions** (in the failures list). Only the failed task is redone.

| Step | Command |
|---|---|
| 1. Driver stopped | `bash scripts/dft_03_status.sh <run>` |
| 2. See what would be redone | `python -m helper.restart_failed_rxns dft/<run> --all --dry-run` |
| 3. Restart | `python -m helper.restart_failed_rxns dft/<run> --all --keep-failed` (or `--hash H1 H2`) |
| 4. Driver again | `bash scripts/dft_02_start.sh <run>` |

The settings do not change in a restart, so a task that failed by P3 fails the same way. The tool
refuses a reaction with a job still in the queue.

**Reactions not marked failed, or other settings.** A new small run of chosen reactions, starting
again from the xTB pickle (reactant, product and TS optimizations are repeated):

```bash
bash scripts/dft_01_prepare.sh <new_run> <hash1,hash2,...> <xtb_run> [copy of dft.template.yaml with other settings]
bash scripts/dft_02_start.sh <new_run>
```

Settings of an existing run are read from the copy stored inside `STATUS.json`, not from
`input.yaml`; only `max_active_jobs` has a script (`dft_05_set_job_limit.sh`). Results of the new
run are in its own `dft.pkl`; they are not merged into the first run.

**Should I rerun at all?**

| Situation | Rerun? |
|---|---|
| Removed, stalled, MPI start failure (P1, P4, P5) | yes; a removed job is rerun once automatically |
| TS optimization slow or failed with normal CPU use (P2) | not the same job: an unused xTB-validated TS, or "not available" |
| IRC stopped at the cap (P3) | only with a higher cap |
| `unintended` with all IRC runs present (`TS ok n/n`) | no: that is the result |
| `unintended` or no label, and an IRC run was lost | worth it if the reaction matters: the lost TS may be the intended one |
| `intended` with a lost IRC run | optional: the label stands; the lost TS could have a lower barrier |
| The same task fails twice the same way | stop and read its output before a third try |

**A cut-off IRC is not an `unintended`.** `unintended` is a finished result: both directions
converged and the end points do not match. A cut-off IRC has no label; YARP discards it and the
reaction is judged on its other TSs. `irc_lost_check.py` applies YARP's labelling to the end points
as they were when ORCA stopped; `intended` there means only the final relaxation was missing. In
KHP that preview said `inverse_intended` for one run, and the rerun with 600 iterations confirmed
it. The preview is not a result.

**Order used when many reactions of a run stay unvalidated** (HBL, 58 of 191):

1. Let the run finish.
2. Run again the IRCs and TS optimizations that returned nothing or did not converge. For 37 of 44
   finished, unvalidated reactions a TS that already existed had never been judged by an IRC.
3. Send the unused xTB-validated TSs (18 for 13 reactions).
4. New TS guesses from further conformer pairs: not built.
5. CREST and TS search with g-xTB: not possible (no container for CREST at g-xTB).

## 7. Reading results

| # | Trap | What to do | Seen in |
|---|---|---|---|
| R1 | YARP's stored "forward" barrier is not always measured from the reactant (with `inverse_intended` the pair is swapped; in one xTB case it was reversed with an `intended` label) | use `irc_report.py`, which computes G(TS) − G(reactant) directly; do not compare stored "forward" values across levels. Upstream changed the sign of `dg_rxn` afterwards; the kit's reports were not re-checked against that change | KHP |
| R2 | A pilot's "lowest xTB barrier" selection carries the same caveat | read the selection as a convenience, not a ranking | KHP |
| R3 | Do not shorten an IRC with a low iteration cap | the IRCs needed 249 to 396 iterations; a capped IRC gives no label. The barrier does not depend on the IRC | KHP |
| R4 | ORCA's B3LYP differs from Gaussian's | barriers will not match older Gaussian values exactly | KHP |
| R5 | A token such as `CO` in a text table read as SMILES is methanol | translate names before parsing (`docs/network_generation_guide.md` at the top level) | SulfurousAcid |

## 8. Proposed, not built

- Run ORCA under an inner time limit so a stalled or slow run ends by itself and returns its files.
- Retry an ORCA run inside the same job after an MPI start error.
- Lower TS `max_cycles` (about 100) so a hopeless guess ends by itself; on the HBL numbers this
  gives up 6 of 430 successes.
- Send every distinct validated xTB TS of all replicas to DFT from the start.
- Let the restart tool redo single lost IRC runs of a successful reaction.
- Start the DFT run on unused validated TSs automatically and merge its results into the first run.
