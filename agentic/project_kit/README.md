# yarp_project_kit

Generates a ready-to-run YARP project folder for a new molecule: the inputs and the scripts for
enumeration + xTB on CRC, then DFT refinement with the jobs on OSG, driven from CRC. The templates
are the scripts used on the KHP test case (`test_KHP_fruitfly`, a project folder outside this
repository; the "Origin" column below names its files), with the project-specific parts filled in.
Site settings (`--sif-dir`, `--osg-data`, conda) are explained in `../README.md`, section 3.6.

```bash
python new_project.py --name glucose --smiles 'OCC1OC(O)C(O)C(O)C1O' --root <projects>
python new_project.py --molecules molecules.csv --root /some/parent     # name,smiles[,charge,multiplicity]
python new_project.py --name x --smiles CCO --root /tmp/t --dry-run     # list what would be written
python new_project.py -h                                                # every option and its default
```

```python
from new_project import create_project       # as a step of a planning script
path = create_project(name="glucose", smiles="...", root="<projects>", charge=0, multiplicity=1)
```

Nothing is submitted. The generated `README.md` lists the commands in order.

## What a project contains

| File | Purpose | Origin |
|---|---|---|
| `env.sh` | conda env + YARP checkout (through `PYTHONPATH`) + paths | `test_KHP_fruitfly/env.sh`, `dft/env.sh` |
| `inputs/xtb.yaml` | enumeration + xTB stages on SGE | `test_KHP_fruitfly/cycle1_xtb/input.yaml` |
| `inputs/dft.template.yaml` | same xTB stages (skipped) + `hl_refine` with `run_on: osg` | `dft/input.template.yaml` |
| `inputs/path_to_container` | image paths on the OSG access point | `dft/path_to_container` |
| `scripts/xtb_01_new_run.sh`, `xtb_init.qsub` | create an xTB run folder and submit the enumeration | `scripts/04_new_replica.sh`, `01_init.qsub` |
| `scripts/xtb_02_drive.sh` | start the xTB driver in tmux | `scripts/02_drive.sh` |
| `scripts/xtb_03_status.sh` | xTB run status | `scripts/03_status.sh` |
| `scripts/dft_01_prepare.sh` … `dft_05_set_job_limit.sh` | prepare / start / status / stop / change the job limit of a DFT run | `dft/scripts/01`–`05` |
| `scripts/dft_07_finish.sh` | closes the dispatcher session and the access-point agent when a DFT run has finished; called by `dft_02_start.sh` | new (2026-12-10) |
| `scripts/select_reactions.py` | starting pickle for a DFT run | `dft/scripts/select_reactions.py` (no longer ranks by the stored xTB barrier) |
| `scripts/irc_report.py` | IRC label and barrier per reaction | `dft/scripts/irc_report.py` |
| `scripts/export_pathways.py` | text files of IRC-validated pathways with barriers and an optional reference comparison (specification: `../docs/pathway_export_format.md`) | `dft/scripts/export_pathways.py` |
| `scripts/dft_06_job_health.sh` | CPU use of every queued job, and whether it moved since the last check | `dft/scripts/06_job_health.sh` |
| `auto_rerun.md` | how jobs removed by the pool are detected, rerun once and reported | new (2026-12-10) |
| `lessons_learned.md` | slow or failed TS optimizations: use xTB-validated TSs not sent to DFT yet; "not available" otherwise (g-xTB search not possible at this time) | new (2026-12-10) |
| `scripts/ts_retry_01_prepare.sh` | collects those unused validated xTB TSs as a start pickle for a new DFT run; exit code 4 when none is available (uses YARP's `helper/ts_retry_candidates.py`) | new (2026-12-10) |
| `scripts/dft_08_ts_retry_watch.sh` | started with a DFT run: on each TS-optimization job removed by the pool and rerun (reported by the OSG job monitor), runs the look-up and records the answer in `dft/<run>/ts_retry_events.tsv` | new (2026-12-10) |
| `scripts/_common.sh` | shared start of every script | new |
| `project.json` | the parameters the project was generated with | new |

Differences from the KHP folders: one `env.sh`, one `scripts/` folder, runs under `xtb/<run>/` and
`dft/<run>/`, the xTB pickle is named `xtb.pkl`, and YARP is always started as `python -m yarp.<module>`
from the checkout named in `env.sh`.

## What is fixed in the templates and may need changing for another molecule

- Stage settings (cores, memory, run times, `n_conf: 3`, `pair_selection: top_n`) are KHP's. The DFT
  run times were sized for 12 atoms.
- Enumeration filters (`lewis_score: 0.5`, `formal_charge: 2.5`, `ring_filter: False`).
- One charge and multiplicity for the whole project; YARP applies them to every species.
- Site settings have no built-in value: `REQUIRED` at the top of `new_project.py` lists them. The
  YARP checkout and the dispatcher default to the repository this kit sits in.

## Tested

Generated a project for KHP and checked (2026-12-08): every script passes `bash -n` / `py_compile`;
`inputs/xtb.yaml` parses with YARP and its stage and enumeration blocks equal the working KHP input;
`dft_01_prepare.sh` on a copy of KHP's xTB pickle initializes, and one driver pass skips the 18 xTB
tasks and writes 5 job tickets; `dft_03_status.sh`, `irc_report.py`, `xtb_03_status.sh` run; sourcing
a script by mistake leaves the shell alive. CSV input with a doublet sets `multiplicity: 2` and
`n_unpaired_electrons: 1`.

Not run: `xtb_01_new_run.sh` and `xtb_02_drive.sh` (they submit SGE jobs), `dft_02_start.sh`,
`dft_04_stop.sh` and `dft_05_set_job_limit.sh` from a generated project. They differ from the KHP
scripts that did run only in paths and names.

After the move into the YARP repository (2026-12-22): a project generated with `--sif-dir`,
`--osg-data` and `--conda-env` has no unfilled placeholder, every script passes `bash -n` /
`py_compile`, and a call without the site settings stops with the list of what is missing. No
script of a generated project was run from this location.
