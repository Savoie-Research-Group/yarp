# Welcome to Yet Another Reaction Program (YARP)

High throughput reaction characterization engine for the exploration of chemical reaction networks and beyond!

<img src="images/yarp_3.0_logo.png" alt="YARP 3.0 Overview" width="500">

Here is the available functionality for YARP version 3.0.1:
- Visualize and manipulate molecules with yarpecules
- Perform multiple cycles of break-n, form-m product enumeration to generate chemical reaction networks
- Estimate forward and reverse reaction barriers with the Savoie Group's EGAT model trained on the RGD1 database
- Generate an initial guess at a TS structure using CREST conformer generation + double-ended growing string method at the xTB level of theory
- Refine reaction paths (reactant - transition state - product) at both the xTB and DFT levels of theory, using Pysisyphus and ORCA, respectively
- Perform basic network analysis on chemical reaction networks

Have questions or find a bug? Please hop over to our Issues tab, and let us know!

## Getting Started with YARP

Detailed examples and user instructions can be found in `tutorials/`!

### Installation Notes

To access the latest (possibly experimental) version of the code:
```bash
git clone git@github.com:Savoie-Research-Group/yarp.git
```

For the latest stable release, you can access the following tag:
```bash
git checkout v3.0.1
```

Once you have your desired source code version,
get yourself a conda environment up and running by executing the command `conda env create -f environment.yml`
from the root directory. Then do a good old `conda activate yarp`

Also from the root directory of this git repository, run `pip install -e .`
- This will give you access to the `yarp-init`, `yarp-progress`, and `yarp-loop` executables
- If you're here to use YARP, not develop YARP, feel free to run `pip install .` instead for a non-editable installation

**How do you know everything's working correctly?**

Run the test suite via the command `pytest test/` from the base-level of this git repository.
You should see that all tests passed.

### Quick Start - Basic Usage

There are three core YARP execution scripts:
1. `yarp-init`: (source code --> `yarp/initialize_yarp.py`)
    - Parses user input configuration, initializes reaction objects, and sets up task scheduler
    - If product enumeration is requested by user, that logic is executed here
    - How to use from command-line:
    ```bash
    cd /path/to/your/working/directory
    yarp-init input.yaml
    ```
2. `yarp-progress`: (source code --> `yarp/progress_yarp.py`)
    - Manages the directed acyclic graph workflow for individual YARP tasks
    - Checks active jobs, submits additional ones, analyzes completed jobs
    - Requires user to re-execute in order to complete all tasks specified by `yarp-init`
    - How to use from command-line:
    ```bash
    yarp-progress /path/to/your/working/directory
    ```
3. `yarp-loop`: (source code --> `yarp/run_yarp_loop.py`)
    - This is a convenience wrapper for `yarp-progress`, which will re-execute that script at set intervals
    - All YARP outputs will be written to a `yarp_loop.out` file, generated in the provided working directory
    - How to use from command-line (via nohup background processes):
    ```bash
    nohup yarp-loop -w /path/to/your/working/directory -i <interval_length_in_minutes> -d <total_duration_in_minutes> &
    ```

YARP provides quite a lot of options for reaction exploration and characterization.
These are all accessible through the YAML input file provided to `yarp-init`
Checkout the `tutorials/` folder for more details, but here is a minimal example YARP input:
```yaml
# PART 1: Initialization of reactions and task manager settings
initialize:
  initial_structure: # block to control starting point structure(s) for YARP
    source: O=CCOO
    type: smiles
    mode: species
  output: YARP_RXNS.pkl       # where YARP reaction objects are written to (default = YARP_RXNS.pkl)
  status: STATUS.json         # keeps track of all reaction characterization tasks (default = STATUS.json)
  job manager:                # block to define how reaction characterization tasks are executed
     scheduler: local
     container: docker
     max_active_jobs: 4       # upper limit of how many jobs can be submitted (default = 100)
  enumeration:                # block to control product enumeration; if absent, no product enum will be performed
    mode: concerted
    n_break: 2
    n_form: 2
    exhaustive: False         # concerted only: also enumerate off every kept Lewis structure, not just the one with the fewest formal charges (default = False)

# PART 2: Characterization of reactions
stages:
 - egat                       # these can be set to anything, so long as they match downstream header blocks

egat:
  method: ml_rxn_prop         # these are pre-set options that determine what tasks will be put in the pipeline for a given reaction!
  model: egat_rgd1
  n_cpus: 8
  mem_per_cpu: 1000           # in MB
```

## Running on HTCondor (e.g. the OSPool)

A dispatcher for the handoff mode, a project generator and a setup guide for new users (including
SSH to an OSG access point) are in [`agentic/`](agentic/README.md).

`scheduler: htcondor` submits each task as one HTCondor job. It is meant for pools where the worker
node shares no filesystem with the host that submits, such as the OSPool.

```yaml
  job manager:
     scheduler: htcondor
     container: apptainer                 # required: HTCondor starts each job inside a .sif image
     max_active_jobs: 50
     htcondor_image_map: /path/to/path_to_container   # optional, see below
     htcondor_image_prefix: "osdf://"     # optional: put in front of the image path (OSPool: images are fetched through OSDF)
     htcondor_request_disk: 4 GB          # optional (default = 4 GB)
     htcondor_auto_rerun: 1               # optional (default = 1): resubmit jobs the pool removed this many times
     htcondor_extra_lines:                # optional: raw submit-file lines added to every job
       - requirements = (Microarch >= "x86_64-v3")
```

How it differs from the other schedulers:

- **The job runs inside the image.** HTCondor starts the container, so the job script holds only the
  command itself (no `apptainer exec`) and no path of the submitting host. HTCondor copies the task
  folder to the worker and copies the files in the job's top folder back before the job leaves the queue.
- **Images are never pulled.** A missing image is an error. By default the image is the same
  `<sif_location>/<name>.sif` file the other schedulers use. `htcondor_image_map` names a text file
  with one `<YARP image name> <path>` pair per line (`#` starts a comment), for images that live
  elsewhere or under other file names:
  ```
  erm42/yarp:pysis_xtb   /ospool/ap40/data/<user>/yarp_sif/pysis_xtb.sif
  orca_6.0.1.sif         /ospool/ap40/data/<user>/orca.sif
  ```
- **Resources** come from each task block as usual: `n_cpus`, `n_cpus x mem_per_cpu`, and `max_runtime`.
  A job that runs longer than `max_runtime`, or stays held for an hour, is removed. A job held for
  a file-transfer error is released up to twice. An evicted job starts again.
- **Removed jobs are submitted again once.** HTCondor returns nothing from a removed job, so a
  stalled job and a slow one look the same. When a task's jobs have left the queue, the driver
  finds out which were removed: from the task folder's `htcondor.log`, or, with a handoff folder,
  from the record the dispatcher's job monitor on the pool side wrote into the done ticket
  (`history`; the log is then only the fallback). Removed jobs are submitted again, and only those
  (for a task with one job per transition state, only the removed runs). `htcondor_auto_rerun` sets how
  many times (default 1; 0 turns it off). The task's entry in `STATUS.json` records it:
  `auto_reruns`, `removed_runs` (each with `reported_by`: `pool job monitor` or `htcondor.log`),
  and `lost_runs` for runs that were removed on the last try as well. A task whose only job is lost fails with "Removed by the scheduler, no output returned";
  a task that lost some runs is judged on the runs that came back. Each earlier attempt's log is
  kept as `htcondor.attempt<N>.log`.
- **One job per transition state.** A TS optimization or IRC task covers up to a few TS guesses
  (`tsopt_run1..N`, `irc_run1..N`). Other schedulers run them one after another in one job; under
  HTCondor each is its own job, so they run at the same time, an eviction costs one of them, and a
  guess that does not converge cannot use up the time of the others.
- **Supported tasks so far:** the pre-optimization, conformer generation, reactant/product
  optimization, TS optimization and IRC. An input with any other task (ML prediction, TS guess) is
  rejected when it is parsed, as is `use_local_scratch`.

### Running only some stages on HTCondor

A run can use more than one place to run jobs. `profiles` under the job manager names the extra
ones, and a task block opts in with `run_on`. A block without `run_on` uses the default job manager,
so an input without profiles behaves as before.

```yaml
  job manager:
     scheduler: sge                       # default: where every block without run_on runs
     queue: long
     container: apptainer
     max_active_jobs: 28                  # one count for the whole run, all profiles together
     profiles:
       osg:                               # any name
         scheduler: htcondor
         htcondor_image_map: /path/to/path_to_container
         htcondor_image_prefix: "osdf://"
         htcondor_handoff_dir: /path/to/handoff      # only if this host cannot submit to the pool, see below
...
ll_path:
  method: init_rxn_path
  conf_gen:
     software: crest
     run_on: osg                          # these jobs go to the 'osg' profile
```

A profile starts from the default job manager's settings and overrides the keys it lists.
`max_active_jobs` cannot be set in a profile.

### When the host running YARP cannot submit to the pool

Set `htcondor_handoff_dir`. YARP then writes the task folder and job script as usual but does not
call `condor_submit`. For each job it writes a ticket `ready/<job_id>.json` (task folder and script
name) into that folder, and treats the job as running until `done/<job_id>.json` appears. An external
dispatcher is responsible for everything in between: copying the task folder to the pool's access
point, submitting it there, copying the folder back, and then writing the done ticket. YARP judges
the job by its output files as usual. Without a dispatcher the jobs wait forever.

A refinement stage re-optimizes the TS found at the lower level; it makes no guess of its own. A TS
optimization that fails or runs far longer than the others usually has a poor starting TS, and the
same job again gives the same result.
`python -m helper.ts_retry_candidates <run_dir> --pool <other low-level pickles>` looks, for the
reactions whose TS optimization failed, had a job removed and rerun, or is still out once 90% have
finished, for low-level TSs in other low-level runs that the low-level IRC validated and that this
run never received. What it finds goes into `unused_ts_reactions.pkl`, the `initial_structure`
(type `yarp_pickle`, mode `reaction`) of a new refinement run. If it finds none it says "not
available" (exit code 4): a new search at the same level mostly returns the same TS, and a search
with g-xTB is not possible at this time (no container for CREST at g-xTB).

Each task folder keeps `htcondor.sub` (the submit file YARP wrote) and HTCondor's `htcondor.log`,
`htcondor.out` and `htcondor.err` when a job fails.

## Heads up about containers!

YARP relies extensively on containers to manage software dependencies necessary for reaction path characterization.
YARP is set up to interface with both Docker and Apptainer container services.
Typically, we set up Docker when running YARP on personal computers and use Apptainer for HPC systems, where root-level access is restricted.
Please make sure these are installed/available prior to executing YARP jobs!

Most of YARP's containers have been published to DockerHub, and will be automatically pulled down the first time you
run a YARP job which uses said containers.
Expect a few minutes of delay in these cases.
A few notable exceptions to this exist, and we provide guidance on manual container set up steps below.

#### Setting up ORCA container

As per ORCA's EULA license, we are not able to distribute ORCA's software binaries.
However, the software is freely available for download at the [ORCA Forum](https://orcaforum.kofo.mpg.de/app.php/portal)

To build an ORCA container, take the following steps:
1. Download `orca_6_0_1_linux_x86-64_shared_openmpi416.tar.xz` from the ORCA Forum portal
2. Place the tar file into `containers/orca`
3. For a Docker container, `cd containers/orca` and execute `docker build -t orca:6.0.1 .` from the command-line
4. For an Apptainer container, `cd containers/orca` and execute `apptainer build ../orca_6.0.1.sif orca_6.0.1.def`
    - This will place the Apptainer container in the default location that YARP looks for `.sif` files!
    - However, you can place the `.sif` file anywhere and provide the absolute file path as an input to `initialize_yarp.py` when executing YARP jobs via Apptainer

Need to use a different version of ORCA? Feel free to adjust the relevant sections of our provided Docker and Apptainer files.

Relevant portion of `containers/orca/Dockerfile`:
```bash
# Create a micromamba environment containing exactly OpenMPI 4.1.6, xTB, and CREST
RUN micromamba create -y -p /home/${USER}/env -c conda-forge openmpi=4.1.6 xtb crest && \
    micromamba clean --all --yes

# Copy the ORCA tarball into the image and extract it
# Assuming it is named 'orca_6_0_1_linux_x86-64_shared_openmpi416.tar.xz'
COPY --chown=${USER}:${GROUP} orca_6_0_1_linux_x86-64_shared_openmpi416.tar.xz /home/${USER}/
RUN mkdir /home/${USER}/orca && \
    tar -xf /home/${USER}/orca_6_0_1_linux_x86-64_shared_openmpi416.tar.xz -C /home/${USER}/orca --strip-components=1 && \
    rm /home/${USER}/orca_6_0_1_linux_x86-64_shared_openmpi416.tar.xz
```

Relevant portion of `containers/orca/orca_6.0.1.def`:
```bash
%files
    # Copy the ORCA tarball from your host machine into the container's /opt directory
    orca_6_0_1_linux_x86-64_shared_openmpi416.tar.xz /opt/orca_installer.tar.xz

...

%post

...

    # Create a micromamba environment containing exactly OpenMPI 4.1.6, xTB, and CREST
    # We install this into /opt/env instead of a user's home directory
    micromamba create -y -p /opt/env -c conda-forge openmpi=4.1.6 xtb crest
    micromamba clean --all --yes

    # Extract the ORCA tarball we copied in the %files section into /opt/orca
    mkdir -p /opt/orca
    tar -xf /opt/orca_installer.tar.xz -C /opt/orca --strip-components=1

```

**WARNING: Make sure you use the correct OpenMPI version associated with your specific version of ORCA!!!!**
Many performance issues arise from having the wrong OpenMPI version, most notably, parallelization.
Please see `containers/orca/example` for a minimal functionality example you can run to ensure your ORCA container has been properly configured.

