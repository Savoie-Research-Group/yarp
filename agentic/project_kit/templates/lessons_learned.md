# Lessons learned: failed and slow transition-state searches

What to do when a DFT TS optimization fails or runs for an unreasonably long time, and why running
the same job again is usually not the answer. Written 2026-12-10 from HBL run `dft/d12`
(191 reactions) and the KHP runs. Related: `auto_rerun.md` (jobs the pool removed).

## 1. The lessons

1. **A DFT TS optimization that is slow is usually starting from a poor guess.** Give it another
   starting structure instead of more time.
2. **Use the xTB TSs you already have: validated by the xTB IRC, and not sent to DFT yet.** A DFT
   run starts from one xTB run. The other xTB runs of the same reactions (replicas) hold TSs that
   were never sent. They cost nothing new.
3. **If there is none, say "not available".** Repeating the xTB search at the same level
   (GFN2-xTB) returns the same or similar TSs, and a poor guess may come from GFN2-xTB itself. The
   one real alternative is a new CREST and TS search with g-xTB, which is **not possible at this
   time: there is no container for CREST at g-xTB.**
4. **The trigger is the rerun.** When the job monitor on the OSG access point reports that a
   TS-optimization job was removed, YARP reruns it once, and that event starts the look-up for
   unused validated TSs.

The DFT stage makes no TS guess of its own. It re-optimizes the TS found at xTB level, so its
starting point is only as good as the xTB search: the CREST conformers, the conformer pairs chosen
for GSM, and the xTB TS that came out.

## 2. What the numbers say (HBL `dft/d12`, ORCA, B3LYP-D3BJ/6-31+G*, 13 atoms)

**How DFT TS optimizations behave**

| Measured | Value |
|---|---|
| Converged DFT TS optimizations | 430 |
| Cycles to converge, median | 7 (19 minutes) |
| Cycles to converge, 90th percentile | 41 (95 minutes) |
| Runs that needed more than 60 cycles | 23 of 430 |
| Runs that needed more than 100 cycles | 6 of 430 |
| Longest converged run | 193 cycles, 6.2 hours |
| Time per cycle, median | 2.5 minutes |

- A job that reaches the 8-hour limit has done about 190 cycles without converging.
- The slow jobs were computing, not stalled: 1.7 to 2.8 cores in use after more than 3 hours.
- The xTB IRC label of a guess does not predict it. Slow guesses were spread over `intended`,
  `inverse_intended` and `unintended`.
- An IRC is different: it starts from a converged DFT TS, so its length does not depend on the guess.

**How different the replicas are** (the 16 reactions whose TS optimization was still running when
92% had finished; three xTB replicas, each with its own CREST search)

| Measured | Value |
|---|---|
| xTB-validated TSs in the two replicas that were not sent to DFT | 38 |
| Of these, the same structure as one already sent (RMSD below 0.01 Å) | 21 |
| Of these, a different structure (RMSD above 0.3 Å) | 17 |
| Unused xTB-validated TSs by YARP's own duplicate test (0.1 Å and 0.03 kcal/mol, also against each other) | 10, for 7 of the 16 reactions |
| Reactions with no unused validated TS ("not available") | 9 of 16 |

CREST has no seed, but for molecules this small it found the same conformers more than half the
time, and the rest of the xTB chain then reproduced the same TS. This is why a new search at the
same level is not offered as the way out (lesson 3).

## 3. How to tell which case you have

| What you see | Most likely | What to do |
|---|---|---|
| Job removed at the time limit, CPU counter had stopped (`scripts/dft_06_job_health.sh`) | stalled on its worker | the automatic rerun handles it (`auto_rerun.md`) |
| Job removed, or still running after several hours, CPU use normal the whole time | poor TS guess | section 4 |
| TS optimization returned output and failed (wrong number of imaginary modes, not converged at the cycle limit) | poor TS guess | section 4 |
| IRC removed or slow | long path or a slow worker, not the guess | rerun; raise IRC `max_runtime` or `max_cycles` if it repeats |

## 4. The procedure

### 4.1 What triggers it

| Event | Who sees it | What follows |
|---|---|---|
| A TS-optimization job is removed by the pool (time limit, or held too long) | the job monitor on the OSG access point (the dispatcher's agent, tmux `osgd-<project>_dft_<run>`) records how the job left the queue; the record comes back to CRC in the job's done ticket | the YARP driver reads that record, submits the removed job again once (`auto_rerun.md`), and notes "reported by: pool job monitor" in `STATUS.json` |
| The rerun is recorded | the watcher on CRC (tmux `<project>_dft_<run>_tsretry`, started by `dft_02_start.sh`) | looks up unused validated xTB TSs for that reaction and writes the answer to `dft/<run>/ts_retry_events.tsv` |
| About 90% of the batch's TS optimizations have finished | you (`dft_03_status.sh`) | the same look-up, by hand, for everything still out (4.2) |

`bash scripts/dft_03_status.sh <run>` shows the events and their answers. Each line reads, for
example: `removed tsopt_run2 (reported by pool job monitor; rerun 1) -> 3`, or `-> not available`.

### 4.2 When unused validated TSs exist

| Step | What | Command | Where it runs |
|---|---|---|---|
| 1 | Collect them into a start pickle | `bash scripts/ts_retry_01_prepare.sh <dft_run> <name>` | CRC front end, submits nothing |
| 2 | Prepare and start a DFT run on those TSs | `bash scripts/dft_01_prepare.sh <dft_new> all <name>` then `bash scripts/dft_02_start.sh <dft_new>` | OSG |
| 3 | Read both runs | `python scripts/irc_report.py dft/<dft_run>` and `dft/<dft_new>` | CRC |

- **Which reactions step 1 looks at:** TS optimization failed; a TS job was removed and rerun;
  or the TS optimization is still out once the threshold is reached (default 0.9 of the started TS
  optimizations; third argument to change it; `--force` to skip the check; `--hashes h1,h2` to
  name reactions).
- **Which TSs it takes:** an optimized xTB TS in any `xtb/*/xtb.pkl` whose xTB IRC is `intended` or
  `inverse_intended`, that is a valid saddle point, and that is no duplicate, by YARP's own test, of
  a TS the DFT run already received or of one already taken.
- **What it writes:** `xtb/<name>/xtb.pkl` (the start pickle for step 2) and
  `dft/<dft_run>/ts_retry_<name>/candidates.tsv`, which lists every reaction looked at with the
  number of unused validated TSs, or "not available".
- **It reads the DFT run and changes nothing in it.** The slow jobs keep running; if one converges
  after all, its result is used as well.
- **Step 2 repeats the reactant and product DFT optimizations** for those reactions (minutes each).
- **Results are in a separate DFT run.** They are not merged into the first run's pickle.

### 4.3 When none is available

The look-up answers "not available" (exit code 4 from `ts_retry_01_prepare.sh`; the same words in
`ts_retry_events.tsv` and `candidates.tsv`). Nothing is prepared.

The option it names: **a new conformer search (CREST) and TS search with g-xTB instead of
GFN2-xTB. Not possible at this time: there is no container with CREST at g-xTB.** YARP's CREST
step accepts `gfn2`, `gfn1` and `gfnff` only; the g-xTB image that exists
(`erm42_yarp_gxtb_v1.sif`) covers the pysisyphus steps (GSM, optimizations, IRC), not CREST.

`ts_retry_01_prepare.sh <dft_run> <name> --new-search` still prepares a new xTB run for those
reactions, at the same level as the first search (GFN2-xTB). Expect the same or similar TSs; it is
kept for completeness, not as a recommendation.

## 5. Other things worth doing

- **Lower the TS cycle limit.** `max_cycles: 100` in the `ts_opt` block of a copy of
  `inputs/dft.template.yaml` stops a hopeless guess after about 4 hours, and unlike a removed job it
  returns its output. On the HBL numbers this gives up 6 of 430 successes.
- **A reaction needs one good TS, not three.** A task is judged only when its slowest guess is
  done, so one bad guess holds the reaction's IRC back. The cycle limit also shortens that wait.
- **Send all replicas' distinct validated TSs to DFT from the start.** The first DFT run could
  already carry every distinct validated xTB TS of a reaction instead of one replica's. Not done
  today.

## 6. Today and later

| | Today | Later |
|---|---|---|
| Look-up after a rerun event | automatic: the watcher records the answer | the driver also prepares and starts the DFT run on the unused TSs |
| Look-up at 90% finished | by hand (`ts_retry_01_prepare.sh`) | by the driver, at the threshold |
| Results of the second DFT run | separate run | merged into the first run's pickle and into the exploration record |
| New search with g-xTB | not possible (no CREST container at g-xTB) | once such a container exists, and on OSG once the GSM TS guess is supported under HTCondor |

## 7. Not yet shown

Checked so far: that the job monitor's record and the job log name the same removed jobs (637 tasks
of HBL `d12` and KHP `full`); the look-up on HBL `dft/d12`; the watcher on fabricated rerun events;
that a DFT run initializes from the collected TSs. Not yet measured: a real rerun event passing
through monitor, driver and watcher in one run, and how often an unused validated xTB TS converges
at DFT where the first ones did not. Record both here when seen.
