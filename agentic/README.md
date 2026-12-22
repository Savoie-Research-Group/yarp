# Agentic YARP and the OSG dispatcher

Tools and working knowledge for running YARP reaction searches end to end with an AI coding agent
at the keyboard: enumeration and xTB on a campus cluster, DFT refinement on the OSPool (OSG),
everything driven from the cluster.

This folder was developed on the Notre Dame CRC (SGE, front end `crcfe01`) with the OSPool access
point `ap40.uw.osg-htc.org`. Those names appear in examples; section 3 says what to change for
another site. Statements below are marked when they were not tested.

| Piece | Where | What it does |
|---|---|---|
| HTCondor support in YARP | `yarp/` (documented in the top-level `README.md`, "Running on HTCondor") | `scheduler: htcondor`, per-stage `run_on` profiles, the hand-off folder, automatic rerun of removed jobs |
| OSG dispatcher | `agentic/osg_dispatch/` | moves YARP's job folders cluster → access point, submits and watches them there, brings results back, cleans up |
| Project generator | `agentic/project_kit/` | writes a ready-to-run project folder (inputs, numbered scripts, README) for a new molecule |
| Network exploration examples | `agentic/examples/network_exploration/` | two depth-by-depth search drivers used in real projects |
| Guides | `agentic/docs/` | failure cases and what to do, how to plan a search, DFT job reference, output format |
| Network page builder | `helper/network_graph/`, `docs/network_generation_guide.md` | interactive reaction-network page from the pathway tables |
| Scratch cleanup | `helper/clean_finished_scratch.py`, `docs/scratch_cleanup.md` | frees disk after a finished run without breaking reruns |

## 1. How it fits together

```
cluster front end (e.g. crcfe01)                             OSG access point (e.g. ap40)
┌────────────────────────────────────────────┐            ┌──────────────────────────────────────────┐
│ tmux <project>_dft_<run>_driver            │            │ tmux osgd-<project>_dft_<run>            │
│   YARP loop, every 2 min:                  │            │   osg_agent.py, every 2 min:             │
│   - writes a task folder per job           │            │   - condor_submit for new jobs           │
│   - writes handoff/ready/<job_id>.json     │            │   - watches the queue                    │
│   - waits for handoff/done/<job_id>.json   │            │   - memory hold: raise request, release  │
│                                            │            │   - removed after a hold: resubmit once  │
│ tmux <project>_dft_<run>_dispatch          │   rsync    │   - finished: sha256 of every file       │
│   crc_dispatch.py, every 2 min:            │ ─────────▶ │   - acknowledged: delete the job folder  │
│   1 check the link                         │            │                    │                     │
│   2 read the agent's status                │ ◀───────── │                    ▼                     │
│   3 pull finished jobs, verify checksums,  │   rsync    │            OSPool worker nodes           │
│     write the done ticket                  │            │   (job runs inside the .sif image)       │
│   4 acknowledge what is safely home        │            └──────────────────────────────────────────┘
│   5 push new tickets (capped)              │
│   6 write handoff/STATUS.md, ledger.tsv    │
└────────────────────────────────────────────┘
      every connection is opened from the cluster; the access point never connects back
```

- **The cluster is the commander.** YARP's driver runs there. In the input file each stage says
  where its jobs run; a block with `run_on: osg` goes to the pool, the rest to the cluster's own
  scheduler.
- **YARP does not talk to the pool.** For a pool job it writes the task folder and a ticket. The
  dispatcher does the rest and writes a done ticket when the files are back and verified.
- **Nothing is deleted on the access point until the cluster holds a verified copy.**
- **The agent on the access point works alone when the link is down.** The cluster side catches up
  when the link returns.

What runs where today: enumeration, CREST, GSM and xTB stages on the cluster (the TS guess is not
supported under HTCondor); DFT reactant/product optimization, TS optimization and IRC (ORCA) on the
pool.

## 2. What you need before starting

| Item | Notes |
|---|---|
| A cluster account with SGE or Slurm, `tmux`, `rsync`, `ssh`, Apptainer, conda | The generated scripts submit with `qsub` (SGE). For Slurm, edit `templates/scripts/xtb_init.qsub`, `xtb_01_new_run.sh` and `scheduler:` in the input templates. Not tested on Slurm. |
| An OSPool account and an access point | Section 3.3 |
| An ORCA image | ORCA cannot be redistributed; build your own (top-level `README.md`, "Setting up ORCA container"). The runs here used ORCA 6.1.1. |
| Disk on the access point | The agent stops submitting while a run's folder there is larger than `max_dir_gb` (15 GB in the generated config), and at most `max_outstanding` jobs (60) are there at once. |

## 3. Setup, once per user

### 3.1 YARP on the cluster

```bash
git clone https://github.com/Savoie-Research-Group/yarp.git
cd yarp                                   # use the branch that holds this folder
conda env create -n yarp -f environment.yml
conda activate yarp
pip install pandas psutil                 # needed by YARP, not listed in environment.yml
pip install -e .
python -c "import yarp, sklearn; print(yarp.__file__, sklearn.__version__)"    # sklearn must be 1.3.0
```

The generated projects start YARP as `python -m yarp.<module>` with this checkout first on
`PYTHONPATH` (set in the project's `env.sh`), so the code that runs is always this checkout,
whatever the conda env has installed.

### 3.2 Container images on the cluster

Pick a folder for images (`SIF_DIR`, used as `sif_location`). YARP pulls its public images there
the first time they are needed, so the first run must start from a host with network access. Put
your ORCA image there only if you also run DFT on the cluster.

Keep Apptainer's cache and temporary folder off NFS; the generated `env.sh` sets
`APPTAINER_CACHEDIR` and `APPTAINER_TMPDIR` under `/tmp/$USER-...`.

### 3.3 OSPool account

Checked against OSG's documentation on 2026-12-22; if the pages have changed, follow OSG's version.

1. Fill in the request form at <https://portal.osg-htc.org/application>. A Research Computing
   Facilitator then schedules an orientation and emails your account details. Register for an
   access point only when the facilitator tells you to.
2. Your welcome email names the access point you were assigned (`ap40`, `ap41` or `ap43`, each
   `.uw.osg-htc.org`) and your user name there, which is usually not your campus login.
3. SSH keys are managed in COmanage, <https://registry.cilogon.org/registry/co_dashboards/dashboard/co:7>:
   your name at the top right → "My Profile (OSG)" → "Authenticators" → "Manage" → "Add SSH Key",
   then upload the `.pub` file. OSG's pages:
   <https://portal.osg-htc.org/documentation/overview/account_setup/comanage-access/> and
   <https://portal.osg-htc.org/documentation/overview/account_setup/generate-add-sshkey/>.
4. Log in once by hand (section 3.4) and note your data folder, `/ospool/<ap>/data/<osg_user>`.

OSG's pages do not state a policy on unattended connections or how often a client may log in. The
dispatcher keeps it low: one shared connection per pass, a pass every two minutes.

### 3.4 SSH from the cluster to the access point

The dispatcher runs unattended in tmux for days and opens every connection itself. It needs
`ssh osg '<command>'` to work from the cluster front end with nobody typing.

**1. Make a key on the cluster front end** (the machine that will run the dispatcher, not your laptop):

```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_osg -C "yarp-osg-dispatch"
chmod 600 ~/.ssh/id_osg
```

Leave the passphrase empty, or load the key into an `ssh-agent` that the tmux sessions can reach.
A key with a passphrase and no agent stops the dispatcher at the first connection. The key used for
the runs described here has no passphrase. An unprotected key is as good as a password to your OSG
account: keep `~/.ssh` readable by you only (`chmod 700 ~/.ssh`) and use this key for nothing else.

**2. Register the public key with OSG.** Upload `~/.ssh/id_osg.pub` in COmanage (section 3.3,
step 3).

**3. Add a host entry** to `~/.ssh/config` on the cluster:

```
Host osg
    HostName ap40.uw.osg-htc.org
    User <osg_user>
    IdentityFile ~/.ssh/id_osg
```

```bash
chmod 600 ~/.ssh/config
```

The alias `osg` is what the tools use by default. Another alias works if you pass
`--remote-host <alias>` to the generator (or set `YARP_OSG_HOST`).

**4. Log in once by hand** and accept the host key:

```bash
ssh osg
```

If the login asks for anything beyond the key, answer it now, interactively. OSG's pages do not
describe a second factor for SSH; on ap40 the second login step has never asked a question.

**5. Check that it works unattended.** Run this inside tmux on the front end:

```bash
timeout 30 ssh osg hostname </dev/null && echo LINK OK
```

It must print the access point's host name and `LINK OK` without asking anything.

**Rules that cost us time**

- **Never use `-o BatchMode=yes`.** The login to ap40 has two steps: the key, then a
  `keyboard-interactive` step that passes without asking a question. `BatchMode` switches the
  second step off and the login fails with
  `Permission denied (gssapi-with-mic,keyboard-interactive)`. This also applies to anything you
  script yourself, and to what you tell an AI agent (section 6).
- **Wrap every scripted call in `timeout`.** If the access point ever starts asking a real question
  in the second step, a bare `ssh` hangs forever.
- **Every connection goes cluster → access point.** The access point cannot reach a campus cluster
  behind a VPN. Do not design anything that needs the reverse direction.
- **Run the dispatcher on one named front end.** tmux sessions live on the host that started them;
  with several front ends, always come back to the same one.

The dispatcher adds connection sharing by itself (`ControlMaster=auto`, socket
`/tmp/osgd-<uid>-%C`, kept 10 minutes), so one pass uses one login. You do not need to add
`ControlMaster` to `~/.ssh/config`.

| Symptom | Likely cause | What to do |
|---|---|---|
| `Permission denied (gssapi-with-mic,keyboard-interactive)` | `BatchMode=yes` somewhere, or the second step now needs an answer | remove `BatchMode`; run `ssh osg` by hand and see what it asks |
| `Permission denied (publickey...)` | key not registered, wrong `User`, or wrong `IdentityFile` | `ssh -v osg true 2>&1 \| grep -i 'offering\|identity'`; compare with your OSG profile |
| Asks for a passphrase | the key has one and no agent is reachable from tmux | new key without passphrase, or start the agent before tmux |
| Hangs | network, access point maintenance, or a question waiting for input | run it by hand without `timeout`; the dispatcher writes "Link to `osg`: **DOWN**" in `handoff/STATUS.md` and retries each pass |
| Works in your terminal, fails in tmux | the terminal has a forwarded agent that tmux does not | use the key file from `~/.ssh/config`, as above |

### 3.5 The access point, once

Log in (`ssh osg`) and prepare three things.

**A Python that can import YARP.** The agent writes each submit file with YARP's own
`HTCondorJobManager`, so it needs YARP's dependencies. The system Python on ap40 is 3.9; YARP needs
3.10. The dispatcher's defaults expect a micromamba env named `yarp`:

```bash
# on the access point
"${SHELL}" <(curl -L micro.mamba.pm/install.sh)          # micromamba, if you do not have it
micromamba create -n yarp -f environment.yml             # copy the file over first: scp environment.yml osg:
~/micromamba/envs/yarp/bin/python --version              # the path the dispatcher uses by default
```

The env used for the runs here already existed and was not built with these exact commands. Any
Python that can `import yarp` works; point the dispatcher at it with `remote_python` in the
campaign config (section 5). You do not install YARP on the access point: `deploy` copies your
cluster checkout to `~/yarp-explore/yarp-htcondor` and puts it on `PYTHONPATH`.

**The images**, under your data folder, which the pool reads through OSDF:

```bash
# from the cluster: copy the images YARP already pulled there
ssh osg 'mkdir -p /ospool/ap40/data/<osg_user>/yarp_sif'
rsync -a --partial $SIF_DIR/erm42_yarp_pysis_xtb.sif  osg:/ospool/ap40/data/<osg_user>/yarp_sif/pysis_xtb.sif
rsync -a --partial "$SIF_DIR/erm42_yarp@sha256_<digest>.sif"  osg:/ospool/ap40/data/<osg_user>/yarp_sif/crest.sif
rsync -a --partial /path/to/your/orca.sif  osg:/ospool/ap40/data/<osg_user>/orca_6_1_1.sif
```

- Under HTCondor YARP never pulls an image; a missing one is an error.
- **A new version needs a new file name.** OSDF caches by name, so replacing a file under the same
  name can leave workers running the old one.
- Pulling on the access point (`apptainer pull`) should also work but was not tried; `/tmp` there
  is 128 MB, so set `APPTAINER_CACHEDIR` and `APPTAINER_TMPDIR` to folders in your home first.
- Test an image with a small job, not on the access point itself: `which orca` failed inside the
  image on ap40 and worked in a real job.

**The image map.** YARP asks for images by its own names; a text file maps each name to the file
on the access point. The generator writes it as `inputs/path_to_container` in every project from
your `--osg-data` folder, with the file names shown above. Edit that file if yours differ:

```
erm42/yarp@sha256:<digest>   /ospool/ap40/data/<osg_user>/yarp_sif/crest.sif
erm42/yarp:pysis_xtb         /ospool/ap40/data/<osg_user>/yarp_sif/pysis_xtb.sif
orca_6.0.1.sif               /ospool/ap40/data/<osg_user>/orca_6_1_1.sif
```

`orca_6.0.1.sif` is YARP's fixed name for its ORCA image, whatever version the file holds.

### 3.6 Site settings for the generator

Put these in `~/.bashrc` on the cluster so you do not repeat them:

```bash
export YARP_SIF_DIR=/path/to/sif                          # section 3.2
export YARP_OSG_DATA=/ospool/ap40/data/<osg_user>         # section 3.5
export YARP_CONDA_ENV=yarp                                # default: yarp
# export YARP_OSG_HOST=osg                                # default: osg
```

The path of `conda.sh` is found from the active conda; the YARP checkout and the dispatcher are
the ones this folder sits in.

### 3.7 Check list

| Check | Command | Expected |
|---|---|---|
| YARP imports from this checkout | `python -c "import yarp; print(yarp.__file__)"` | a path inside your clone |
| Unattended link | `timeout 30 ssh osg hostname </dev/null` | the access point's host name |
| Remote Python | `ssh osg '~/micromamba/envs/yarp/bin/python --version'` | 3.10 |
| Images | `ssh osg 'ls -l /ospool/ap40/data/<osg_user>/yarp_sif /ospool/ap40/data/<osg_user>/*.sif'` | the three files |
| Queue reachable | `ssh osg 'condor_q -totals'` | a totals line |
| Generator | `python agentic/project_kit/new_project.py --name t --smiles CCO --root /tmp/t --dry-run` | a list of files, no error |

## 4. First project

```bash
python agentic/project_kit/new_project.py --name glucose --smiles 'OCC1OC(O)C(O)C(O)C1O' --root /path/to/projects
cd /path/to/projects/glucose && cat README.md
```

Nothing is submitted by the generator. The project's own `README.md` lists the steps; in short:

| # | What | Command |
|---|---|---|
| 1 | Enumerate, set up an xTB run | `bash scripts/xtb_01_new_run.sh r1` |
| 2 | Run the xTB stages on the cluster | `bash scripts/xtb_02_drive.sh r1`, then `bash scripts/xtb_03_status.sh r1` |
| 3 | DFT pilot of 2 reactions on OSG | `bash scripts/dft_01_prepare.sh pilot 2 r1`, `bash scripts/dft_02_start.sh pilot` |
| 4 | Watch it | `bash scripts/dft_03_status.sh pilot` |
| 5 | Labels and barriers | `source env.sh; python scripts/irc_report.py dft/pilot --per-ts` |
| 6 | Full DFT run | `bash scripts/dft_01_prepare.sh full all r1`, `bash scripts/dft_02_start.sh full` |
| 7 | Export validated pathways | `source env.sh; python scripts/export_pathways.py dft/results dft/full` |

Always run a pilot first. It exercises the link, the images and the hand-off with two reactions
before you commit a whole run.

Run scripts with `bash`, from the project folder, on one front end. Only `env.sh` is sourced.

Before a molecule larger than about 12 atoms: raise `max_runtime` in `inputs/dft.template.yaml`
(sized for KHP), staying under 20 h, the OSPool's own limit.

## 5. The dispatcher on its own

The generator wires the dispatcher into every project, so most users never call it directly. It
can serve any YARP run that sets `htcondor_handoff_dir`. One campaign is one JSON file:

```json
{
 "name": "khp_dft_pilot",
 "handoff_dir": "/path/to/run/handoff",
 "remote_host": "osg",
 "remote_base": "yarp-explore/dispatch/khp_dft_pilot",
 "local_yarp": "/path/to/yarp",
 "max_outstanding": 50,
 "interval_s": 120,
 "remote_interval_s": 120,
 "agent_limits": {"max_dir_gb": 15, "max_resubmit": 1}
}
```

```bash
python agentic/osg_dispatch/bin/crc_dispatch.py <config.json> deploy         # copy agent, limits and YARP to the access point
python agentic/osg_dispatch/bin/crc_dispatch.py <config.json> start-remote   # tmux "osgd-<name>" on the access point
python agentic/osg_dispatch/bin/crc_dispatch.py <config.json> loop           # run this inside tmux on the cluster
python agentic/osg_dispatch/bin/crc_dispatch.py <config.json> status
```

Do not put the config directly in a YARP run folder: YARP takes the first `*.json` there as its
status file. The generated projects keep it in `<run>/handoff/`.

`osg_dispatch/README.md` has the config keys and job states; `osg_dispatch/DESIGN.md` is the
design record (constraints, storage budget, failure handling, what was planned and not built).

## 6. Working with an AI agent

The whole workflow was built and is operated through an AI coding agent (Claude Code) started on
the cluster front end. What makes that work:

- **Start the agent inside tmux on the front end**, in the folder that holds your projects. Long
  runs outlive the agent's session because they live in their own tmux sessions; the agent only
  starts them and reads their status.
- **Everything is a numbered script with a read-only status command.** Ask for "the status of
  `dft/full`" and the agent runs `dft_03_status.sh`; it does not need to remember anything.
- **State is on disk, in plain files**: `STATUS.json`, `handoff/STATUS.md`, `ledger.tsv`,
  `events.jsonl`, the project `README.md`. A new agent session can pick up a run from them.
- **`AGENTS.md` at the top of this repository binds every agent**: ask before starting, one step
  at a time, present design choices, never commit or push, keep scripts and evidence in
  `debug/YYMMDD_<branch>/`.

Things to tell a new agent at the start of a session (or keep in its memory file):

| Rule | Why |
|---|---|
| Plain `ssh osg '<cmd>'` inside `timeout`; never `BatchMode` | section 3.4 |
| Run project scripts with `bash`, never `source` (except `env.sh`) | they use `set -e` and `exit` |
| Stay on one front end | tmux sessions are per host |
| Do not edit the YARP checkout a running driver uses | the driver imports it on every pass; develop in a copy |
| A removed job returns no files | a stall and a slow job look the same from outside; read `RemoteUserCpu` twice (`dft_06_job_health.sh`) |
| A slow or failed DFT TS optimization is usually a poor starting TS | do not just rerun it; `lessons_learned.md` in each project |
| Ask before deleting run files | reruns need some of them; `docs/scratch_cleanup.md` |
| Say what was measured and what was only read from code | `AGENTS.md`, "Evidence" |

A Claude skill that drives this workflow from a plain-language request (plan, staged run with
offered next steps, routine checks) is kept in a separate repository, `yarp-ent` (<https://github.com/ykliou37/yarp-ent>).

Requests that worked well as written: "create a project for `<SMILES>` and run the xTB stage with
three replicas", "prepare a DFT pilot of two reactions and start it", "why did these five reactions
fail, and what would a restart redo", "export the validated pathways and build the network page".

## 7. When something goes wrong

| Signal | Read |
|---|---|
| A job was removed by the pool, or an IRC has no result | `project_kit/templates/auto_rerun.md` (copied into each project) |
| TS optimization slow or failed | `project_kit/templates/lessons_learned.md` |
| Any other failure: signal, cause, what to do; rerunning by hand | `docs/failure_cases.md` |
| What each kind of DFT job costs, time limits in force | `docs/dft_on_osg_reference.md` |
| "Link ... **DOWN**" in `handoff/STATUS.md` | section 3.4; the dispatcher resumes by itself |
| Disk full | `docs/scratch_cleanup.md` at the top level |

## 8. Growing a reaction network

Plan the search with `docs/planning_guide.md` before running anything. `examples/network_exploration/` holds the two drivers used so far. Each ran inside a generated
project (copied into its `scripts/` folder) and is specific to that project's question; read them
as worked examples, not as a general tool.

| Example | Idea | Notes |
|---|---|---|
| `hbl_irc_guided/` | One depth at a time from one molecule; the next depth starts only from products whose xTB IRC connects reactant and product | `docs/planning_guide.md`, sections 4.1 and 6 (enumerating ahead of DFT) |
| `sulfurous_acid_gated/` | Several start species with co-reactants, towards a target; a gate decides how much of each depth to run | `docs/planning_guide.md`, section 4.2; settings in `network.yaml` |

Results go through `export_pathways.py` (`docs/pathway_export_format.md`) and then
`helper/network_graph/build_graph.py` (`docs/network_generation_guide.md` at the top level).

## 9. Known limits

- The TS guess (GSM) and ML prediction do not run under HTCondor, so the xTB stages cannot run
  fully on the pool.
- `max_active_jobs` is one number for the cluster and the pool together.
- A DFT run starts from one xTB replica; TSs of the other replicas are only used afterwards, for
  slow or failed TS optimizations, and starting that second run is by hand.
- No container exists for CREST at g-xTB, so "search again at another level" is not available.
- A stalled job is only ended by its `max_runtime`; an inner time limit on ORCA was proposed and
  not built.
- The automatic rerun recovers many removed jobs, not all. In the HBL and sulfurous-acid DFT runs
  the pool's job monitor reported 376 removed jobs in 236 tasks; 198 of those tasks then ended
  normally, and 160 jobs were removed again on the rerun (read from each run's `STATUS.json` on
  2026-12-22, three tasks still running).
- Tested on one cluster (SGE) and one access point. The Slurm route and other access points are
  untested.
- The LLM wiki that accompanies this work (about 70 pages on YARP internals and run history) is
  kept outside this repository.

## 10. Layout

```
agentic/
├── README.md                     this file
├── osg_dispatch/
│   ├── README.md                 config keys, commands, job states
│   ├── DESIGN.md                 design record and change log
│   └── bin/crc_dispatch.py       cluster side
│       bin/osg_agent.py          access-point side (copied there by "deploy")
├── project_kit/
│   ├── new_project.py            the generator
│   └── templates/                env.sh, inputs/, scripts/, README and guides copied into each project
├── examples/network_exploration/ two project-specific search drivers
└── docs/                         failure_cases.md, planning_guide.md, dft_on_osg_reference.md,
                                  pathway_export_format.md
```
