import platform
from pathlib import Path
import shutil
import subprocess

from yarp.reaction.external.job_manager import HTCONDOR_DIRECTIVE, HTCONDOR_SPLIT


class CalculatorInputError(Exception):
    """
    `generate_input()` could not build a usable input; discard this reaction.

    There are otherwise only two places a reaction can be dropped:
    `has_prerequisites()` returning False, and a job failing its
    `check_output()`. Neither covers input construction that legitimately
    fails -- the product pre-optimization's UFF patch onto the product BEM can
    simply not converge to the target connectivity, at which point there is no
    geometry to submit. Returning quietly would submit a job against a stale
    or missing file and surface an hour later as an opaque output-validation
    error; raising anything else would propagate out of `progress_yarp` and
    kill the whole invocation for every other reaction in the pass.

    Raised by a calculator, caught narrowly by PASS 3.1/3.2, which route the
    reaction to `failed_rxns` with this exception's message.
    """


# What `apptainer run <image>` executes. Under HTCondor the job is already
# inside the image, so an image that is used through its entrypoint is started
# with this file instead.
APPTAINER_RUNSCRIPT = "/.singularity.d/runscript"


def htcondor_seconds(hh_mm_ss: str) -> int:
    """A task's `max_runtime` ("HH:MM:SS") in seconds."""
    hours, minutes, seconds = (int(part) for part in hh_mm_ss.split(":"))
    return 3600 * hours + 60 * minutes + seconds


class AsyncYarpCalculator:
    """
    Base class defining the asynchronous lifecycle interface required by progress_yarp.py.
    """
    def __init__(self, task_def, rxn_data, job_config):
        self.task_def = task_def
        self.config = task_def.config
        if isinstance(rxn_data, dict):
            self.reactions = rxn_data
            self.rxn = None
        else:
            self.rxn = rxn_data
            self.reactions = None
        self.job_manager = job_config
        self.scratch_dir = None
        # Image this job runs in under HTCondor; set by get_container_prefix.
        self._htcondor_image = None

    def set_scratch_dir(self, path: Path):
        self.scratch_dir = path
        self.scratch_dir.mkdir(parents=True, exist_ok=True)

    def _use_local_scratch(self) -> bool:
        """Whether this job runs in node-local scratch: the task asks for it, and only SGE implements it."""
        return self.job_manager.scheduler == "sge" and self.config.use_local_scratch

    def _in_htcondor_job(self) -> bool:
        """
        Whether the job script runs inside the image already.

        Under HTCondor the worker node shares no filesystem with the host that
        submits, and HTCondor starts the job inside the image. So the script
        must not start a container, and must not use any path of the
        submitting host: it works in the folder HTCondor starts it in, which
        holds a copy of the task dir.
        """
        return self.job_manager.scheduler == "htcondor"

    def script_work_dir(self) -> str:
        """The folder a job script changes into: the task dir, or "." under HTCondor."""
        return "." if self._in_htcondor_job() else str(self.scratch_dir)

    def container_work_dir(self) -> str:
        """
        The task dir as a job script sees it from inside the container: the
        /work bind mount, or under HTCondor the folder HTCondor starts the job
        in (there is no bind mount to choose; HTCondor names the folder in
        $_CONDOR_SCRATCH_DIR).
        """
        return '"$_CONDOR_SCRATCH_DIR"' if self._in_htcondor_job() else "/work"

    # --- One job per run folder (HTCondor only) ---
    # A task that works through several run folders (tsopt_run1, tsopt_run2,
    # ... or irc_run1, ...) normally does them one after another in one job.
    # On an HTCondor pool like the OSPool that goes wrong in two ways: a job
    # can be evicted at any time and then starts again from nothing, so a long
    # serial job may never finish; and one run that does not converge (a poor
    # TS guess can take hundreds of cycles) uses up the job's time limit, so
    # the runs behind it never start and nothing at all comes back. A
    # calculator that calls the three helpers below gets one job per run
    # folder there instead; under every other scheduler they add nothing to
    # its scripts. Used by the TS optimization and IRC calculators.

    def write_run_split(self, f, run_dirs):
        """In the outer script: ask the HTCondor job manager for one job per run folder."""
        if self._in_htcondor_job():
            f.write(f"{HTCONDOR_SPLIT}{' '.join(run_dirs)}\n")

    def inner_script_args(self) -> str:
        """In the outer script: hand the job's run number (its first argument) on to the inner script."""
        return ' "$1"' if self._in_htcondor_job() else ""

    def run_guard(self, i: int) -> tuple:
        """In the inner script: the lines to put around run `i` so that a job given a run number does only that run."""
        if self._in_htcondor_job():
            return f'if [ -z "$1" ] || [ "$1" = "{i}" ]; then\n', "fi\n"
        return "", ""

    def _htcondor_image_path(self, image_name: str) -> str:
        """
        The image HTCondor runs the job in, as written to the submit file.

        Looked up in `htcondor_image_map` if one is set, else the same
        <sif_location>/<name>.sif the other schedulers use. A missing image is
        an error rather than a pull: the submitting host of an HTCondor pool is
        a shared access point, where building an image is neither light nor
        always possible.
        """
        jm = self.job_manager
        if jm.htcondor_image_map:
            images = {}
            for line in Path(jm.htcondor_image_map).read_text().splitlines():
                parts = line.split("#")[0].split()
                if len(parts) == 2:
                    images[parts[0]] = parts[1]
            if image_name not in images:
                raise FileNotFoundError(
                    f"No image listed for '{image_name}' in htcondor_image_map: {jm.htcondor_image_map}\n"
                    f"Add a line '{image_name} /path/to/image.sif'."
                )
            path = images[image_name]
        else:
            sanitized = image_name.replace("/", "_").replace(":", "_")
            path = str(Path(jm.sif_location) / (sanitized if sanitized.endswith(".sif") else f"{sanitized}.sif"))

        # A path the submitting host can see is checked; anything else (a URL)
        # can only be checked by the worker node. With a handoff folder the
        # submitting host is another machine, so nothing can be checked here.
        if path.startswith("/") and not jm.htcondor_handoff_dir and not Path(path).exists():
            raise FileNotFoundError(
                f"Image for '{image_name}' not found: {path}\n"
                "The 'htcondor' scheduler does not pull images. Put the .sif there first, e.g.\n"
                f"  apptainer pull {path} docker://{image_name}"
            )
        return f"{jm.htcondor_image_prefix}{path}"

    def _mounts(self, flag: str, work_dir: str) -> str:
        """
        The container's bind mounts. Normally the task dir is /work. A staged
        job instead mounts its node-local copy as /work and the NFS task dir as
        /nfs, using the variables `_write_local_scratch_staging` sets.
        """
        if self._use_local_scratch():
            return f'{flag} "$YARP_LOCAL_DIR":/work {flag} "$YARP_NFS_DIR":/nfs'
        return f"{flag} {work_dir}:/work"

    def _log_prefix(self, run_dir: str = "") -> str:
        """
        Prefix for a log file that a command inside the container redirects
        to, where `run_dir` is the command's working dir relative to /work.

        Normally "", so the log lands in the command's working dir as before. A
        staged job writes it through the /nfs mount straight into the NFS task
        dir instead, so the log can be followed while the job runs and
        survives a kill that skips the copy-back.
        """
        if not self._use_local_scratch():
            return ""
        return f"/nfs/{run_dir}/" if run_dir else "/nfs/"

    def get_container_prefix(self, image_name: str, work_dir: str, *, apptainer_run: bool = False, env_vars: dict = None) -> str:
        """
        The universal toggle for container execution.
        Maps the scratch directory to /work inside the container.
        Automatically checks for and pulls missing images.

        For a job staged in node-local scratch, /work is the local copy instead,
        and the prefix starts with `yarp_bg` so the container runs in the
        background (see `_write_local_scratch_staging`).

        apptainer_run: If True, use ``apptainer run`` (OCI ENTRYPOINT/CMD, like ``docker run``).
        If False, use ``apptainer exec`` (requires an explicit executable before flags).

        env_vars: Optional dict of environment variables to inject into the container
        (e.g. {"OMP_NUM_THREADS": 4}). Passed via -e for Docker and --env for Apptainer.
        """
        launch = "yarp_bg " if self._use_local_scratch() else ""

        if self._in_htcondor_job():
            # The job is already inside the image: no container command, only
            # the environment and, for an entrypoint image, its runscript.
            self._htcondor_image = self._htcondor_image_path(image_name)
            parts = []
            if env_vars:
                parts.append("env " + " ".join(f"{k}={v}" for k, v in env_vars.items()))
            if apptainer_run:
                parts.append(APPTAINER_RUNSCRIPT)
            return " ".join(parts)

        if self.job_manager.container == "docker":
            # 1. Check if the image exists locally.
            # Use `docker images -q` rather than `docker image inspect` because
            # the latter fails silently with the containerd image store in Docker Desktop.
            check_cmd = subprocess.run(
                ["docker", "images", "-q", image_name],
                capture_output=True, text=True
            )

            # 2. If output is empty, the image isn't local. Pull it!
            if not check_cmd.stdout.strip():
                print(f"Docker image '{image_name}' not found locally. Pulling from registry...")
                subprocess.run(["docker", "pull", image_name], check=True)

            env_flags = ""
            if env_vars:
                env_flags = " ".join(f"-e {k}={v}" for k, v in env_vars.items()) + " "
            return f"{launch}docker run --rm {env_flags} {self._mounts('-v', work_dir)} -w /work {image_name}"

        elif self.job_manager.container == "apptainer":
            # Sanitize the image name so it works as a safe, flat filename
            # e.g., "erm42/yarp:crest" -> "erm42_yarp_crest.sif"
            sanitized = image_name.replace("/", "_").replace(":", "_")
            if sanitized.endswith(".sif"):
                safe_filename = sanitized
                local_sif_only = True
            else:
                safe_filename = f"{sanitized}.sif"
                local_sif_only = False

            sif_path = Path(self.job_manager.sif_location) / safe_filename
            # 1. Check if the .sif file exists on disk
            if not sif_path.exists():
                if local_sif_only:
                    raise FileNotFoundError(
                        f"Local Apptainer image not found: {sif_path}\n"
                        f"(image_name={image_name!r}). This name is treated as a filename under "
                        f"`job_manager.sif_location`, not a Docker Hub image.\n"
                        "Build the .sif from your definition file, for example:\n"
                        f"  apptainer build {sif_path} /path/to/orca_6.0.1.def\n"
                        "Place the ORCA installer tarball next to the .def as documented in that file."
                    )
                print(f"Apptainer image not found at {sif_path}. Pulling from Docker Hub...")
                # Ensure the target directory actually exists before pulling
                sif_path.parent.mkdir(parents=True, exist_ok=True)
                # 2. Pull the docker image and convert it to a .sif file
                try:
                    subprocess.run(
                        ["apptainer", "pull", str(sif_path), f"docker://{image_name}"],
                        check=True,
                    )
                except FileNotFoundError:
                    os_name = platform.system()
                    if os_name in ("Darwin", "Windows"):
                        msg = (
                            f"Apptainer is not supported on {os_name}. "
                            "Switch the 'container' field in your input file to 'docker' and ensure Docker Desktop is installed."
                        )
                    else:
                        msg = (
                            "Could not find 'apptainer' on your system. To fix this, either:\n"
                            "  1. Install Apptainer (https://apptainer.org/docs/admin/main/installation.html)\n"
                            "  2. Switch the 'container' field in your input file to 'docker'"
                        )
                    raise RuntimeError(msg) from None

            env_flags = ""
            if env_vars:
                env_flags = " ".join(f"--env {k}={v}" for k, v in env_vars.items()) + " "
            verb = "run" if apptainer_run else "exec"
            return f"{launch}apptainer {verb} -e {env_flags} {self._mounts('--bind', work_dir)} --pwd /work {sif_path}"

        elif self.job_manager.container == "singularity":
            # Sanitize the image name so it works as a safe, flat filename
            # e.g., "erm42/yarp:crest" -> "erm42_yarp_crest.sif"
            sanitized = image_name.replace("/", "_").replace(":", "_")
            if sanitized.endswith(".sif"):
                safe_filename = sanitized
                local_sif_only = True
            else:
                safe_filename = f"{sanitized}.sif"
                local_sif_only = False

            sif_path = Path(self.job_manager.sif_location) / safe_filename
            # 1. Check if the .sif file exists on disk
            if not sif_path.exists():
                if local_sif_only:
                    raise FileNotFoundError(
                        f"Local Singularity image not found: {sif_path}\n"
                        f"(image_name={image_name!r}). This name is treated as a filename under "
                        f"`job_manager.sif_location`, not a Docker Hub image.\n"
                        "Build the .sif from your definition file, for example:\n"
                        f"  singularity build {sif_path} /path/to/orca_6.0.1.def\n"
                        "Place the ORCA installer tarball next to the .def as documented in that file."
                    )
                print(f"Singularity image not found at {sif_path}. Pulling from Docker Hub...")
                # Ensure the target directory actually exists before pulling
                sif_path.parent.mkdir(parents=True, exist_ok=True)
                # 2. Pull the docker image and convert it to a .sif file
                try:
                    subprocess.run(
                        ["singularity", "pull", str(sif_path), f"docker://{image_name}"],
                        check=True,
                    )
                except FileNotFoundError:
                    os_name = platform.system()
                    if os_name in ("Darwin", "Windows"):
                        msg = (
                            f"Singularity is not supported on {os_name}. "
                            "Switch the 'container' field in your input file to 'docker' and ensure Docker Desktop is installed."
                        )
                    else:
                        msg = (
                            "Could not find 'singularity' on your system. To fix this, either:\n"
                            "  1. Install SingularityCE (https://docs.sylabs.io/guides/latest/admin-guide/installation.html)\n"
                            "  2. Switch the 'container' field in your input file to 'docker'"
                        )
                    raise RuntimeError(msg) from None

            env_flags = ""
            if env_vars:
                env_flags = " ".join(f"--env {k}={v}" for k, v in env_vars.items()) + " "
            verb = "run" if apptainer_run else "exec"
            return f"{launch}singularity {verb} -e {env_flags} {self._mounts('--bind', work_dir)} --pwd /work {sif_path}"

        else:
            raise ValueError(f"Unsupported container runner: {self.job_manager.container}")

    def write_scheduler_headers(self, f):
        """Writes the top portion of the bash script based on scheduler type."""
        scheduler = self.job_manager.scheduler
        job_name = self.job_manager.job_name
        queue = self.job_manager.queue
        cpus = self.config.n_cpus
        mem = self.config.mem_per_cpu
        time = self.config.max_runtime

        if scheduler == "slurm":
            if self.job_manager.account:
                f.write(f"#SBATCH -A {self.job_manager.account}\n")
            f.write(f"#SBATCH --job-name={job_name}\n")
            f.write(f"#SBATCH --partition={queue}\n")
            f.write("#SBATCH -N 1\n") # nodes
            f.write("#SBATCH -n 1\n") # tasks
            f.write(f"#SBATCH --cpus-per-task={cpus}\n")
            f.write(f"#SBATCH --mem-per-cpu={mem}M\n")
            f.write(f"#SBATCH --time={time}\n")
            f.write("#SBATCH --output /dev/null\n")
            f.write("#SBATCH --error /dev/null\n\n")

            if self.job_manager.module_container:
                f.write(f"{self.job_manager.module_container}\n\n")

        elif scheduler == "sge":
            f.write(f"#$ -N {job_name}\n")
            f.write(f"#$ -q {queue}\n")
            f.write(f"#$ -pe smp {cpus}\n") # ERM: this might be specific to CRC at ND
            f.write(f"#$ -l h_vmem={mem * cpus}M\n")
            f.write(f"#$ -l h_rt={time}\n")
            # Warn with SIGUSR2 before the h_rt SIGKILL (and SIGUSR1 before a
            # suspend), so a job staged in local scratch can copy back first.
            f.write("#$ -notify\n")
            f.write("#$ -o /dev/null\n")
            f.write("#$ -e /dev/null\n\n")

            if self.job_manager.module_container:
                f.write(f"{self.job_manager.module_container}\n\n")

            if self._use_local_scratch():
                self._write_local_scratch_staging(f)

        elif scheduler == "htcondor":
            self._write_htcondor_directives(f)

        # If 'local', we don't need scheduler headers!

    def _write_htcondor_directives(self, f):
        """
        Write this job's HTCondor submit-file lines into the script, each
        behind HTCONDOR_DIRECTIVE.

        File transfer, the executable and the log files are the same for every
        job, so `HTCondorJobManager.submit` adds those. Here is what depends on
        the task: the image, the resources, and when to give up.

        Giving up is left to HTCondor, so the driver only ever asks "is the job
        still in the queue":
        - an evicted job goes back to idle and starts again (HTCondor default);
        - a job held for a file-transfer error (hold codes 12 and 13, which
          cover a failed image download) is released up to twice, ten minutes
          after each hold;
        - a job is removed once it has run longer than the task's
          `max_runtime`, or has been held for an hour.
        A removed job leaves the queue without its outputs. The driver sees
        that in the job log and submits it again `htcondor_auto_rerun` times
        (see progress_yarp); after that it fails `check_output` like any other
        failed job.

        No `max_retries`: the scripts exit non-zero when the chemistry fails
        (e.g. CREST not converging), and running that again would fail again.
        """
        if self._htcondor_image is None:
            raise RuntimeError("get_container_prefix() must be called before write_scheduler_headers() "
                               "under the 'htcondor' scheduler: the job's image is not known yet.")
        jm = self.job_manager
        cpus = self.config.n_cpus
        runtime = htcondor_seconds(self.config.max_runtime)
        lines = [
            f'batch_name = {jm.job_name}',
            f'+SingularityImage = "{self._htcondor_image}"',
            f'request_cpus = {cpus}',
            f'request_memory = {self.config.mem_per_cpu * cpus} MB',
            f'request_disk = {jm.htcondor_request_disk}',
            'periodic_release = (NumHolds <= 2) && ((HoldReasonCode == 12) || (HoldReasonCode == 13)) '
            '&& ((time() - EnteredCurrentStatus) > 600)',
            f'periodic_remove = ((JobStatus == 2) && ((time() - EnteredCurrentStatus) > {runtime})) '
            '|| ((JobStatus == 5) && ((time() - EnteredCurrentStatus) > 3600))',
            *jm.htcondor_extra_lines,
        ]
        for line in lines:
            f.write(f"{HTCONDOR_DIRECTIVE}{line}\n")
        f.write("\n")

    def _write_local_scratch_staging(self, f):
        """
        Run the job in node-local scratch instead of the NFS task dir.

        Copies the task dir into a new dir under `local_scratch_dir`, and copies
        everything back when the script exits, removing the local copy only if
        that succeeded. Nothing is filtered on the way back; pruning is each
        calculator's `cleanup()`.

        With `-notify`, SGE sends SIGUSR2 at h_rt and SIGKILL after the queue's
        notify time (60 s on the CRC), so the copy-back has to fit in that
        window. The USR2 trap makes the exit explicit; the EXIT trap does the
        copy-back. (Bash also runs the EXIT trap when an untrapped USR2 kills
        it, but the explicit exit doesn't depend on that.)

        `yarp_bg` runs the container in the background and waits for it, since
        bash holds a trap until a foreground child exits.

        The job's own stdout/stderr go to /dev/null, so a failed mkdir,
        copy-in or copy-back appends its reason to `local_scratch.err` in the
        task dir. The file only appears when something failed. It is written
        straight to NFS, never into the local copy, so a copy-back can't
        overwrite it.

        NOTE: The SIGUSR1 feature from a suspended job is untested and
        may cause unexpected issues with file loss on back transfer.
        """
        f.write("# Stage this task in node-local scratch (use_local_scratch)\n")
        f.write(f'YARP_NFS_DIR="{self.scratch_dir}"\n')
        f.write('yarp_staging_error() { echo "$(date \'+%F %T\') $(hostname): $*" >> "$YARP_NFS_DIR/local_scratch.err"; }\n')
        f.write(f'YARP_LOCAL_DIR=$(mktemp -d "{self.job_manager.local_scratch_dir}/yarp.XXXXXX" 2>&1) || '
                '{ yarp_staging_error "could not create the local scratch dir: $YARP_LOCAL_DIR"; exit 1; }\n')
        f.write("yarp_copy_back() {\n")
        f.write("    local out\n")
        f.write('    out=$(rsync -a "$YARP_LOCAL_DIR"/ "$YARP_NFS_DIR"/ 2>&1) && return 0\n')
        f.write('    yarp_staging_error "copy-back failed, local copy kept at $YARP_LOCAL_DIR: $out"\n')
        f.write("    return 1\n")
        f.write("}\n")
        f.write('trap \'yarp_copy_back && rm -rf "$YARP_LOCAL_DIR"\' EXIT\n')
        f.write("trap 'yarp_copy_back' USR1\n")
        f.write("trap 'exit 140' USR2\n")
        f.write('YARP_OUT=$(cp -a "$YARP_NFS_DIR"/. "$YARP_LOCAL_DIR"/ 2>&1) || '
                '{ yarp_staging_error "copy-in failed: $YARP_OUT"; exit 1; }\n')
        f.write("yarp_bg() {\n")
        f.write('    "$@" &\n')
        f.write("    local pid=$!\n")
        f.write("    while kill -0 $pid 2>/dev/null; do wait $pid; done\n")
        f.write("    wait $pid\n")
        f.write("}\n\n")

    # --- Pre-flight Check (Overridden by Task classes) ---
    def has_prerequisites(self) -> bool:
        return True

    # --- The 5 Lifecycle Methods (Overridden by Software classes) ---
    def generate_input(self):
        """
        1. Write input files (e.g., .xyz, .inp) based on self.rxn geometries.

        Raise `CalculatorInputError` if a usable input cannot be built; the
        caller discards the reaction cleanly. Any other exception is a bug and
        will take down the whole `yarp-progress` invocation.
        """
        raise NotImplementedError

    def write_submission_script(self) -> Path:
        """2. Write the SLURM/QSE bash script (including container commands) and return its Path."""
        raise NotImplementedError

    def check_output(self) -> bool:
        """3. Validate completeness (e.g., check for 'Normal termination' or expected files)."""
        raise NotImplementedError

    def scrape_data(self):
        """4. Extract data from outputs and update self.rxn in memory."""
        raise NotImplementedError

    def cleanup(self):
        """5. Clean up large unneeded files, but keep logs if necessary."""
        # Default behavior: nuke the whole folder
        if self.scratch_dir and self.scratch_dir.exists():
            shutil.rmtree(self.scratch_dir)
