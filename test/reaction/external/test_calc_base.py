"""
Tests for the container command and scheduler header that every job script is
built from.

`get_container_prefix` and `write_scheduler_headers` live on the base class
and every calculator calls both, so together they decide what a job does on
the compute node. These tests pin both as exact text, so any change to the
scripts shows up here as a deliberate diff.
"""
import io
from pathlib import Path
from types import SimpleNamespace

import pytest

from yarp.reaction.external.calc_base import AsyncYarpCalculator
from yarp.util.config import JobManagerConfig, TSOptConfig

WORK = "/nfs/run/SCRATCH/abc123_refine.transition_state_optimization"
HUB_IMAGE = "erm42/yarp:crest"
ENV = {"OMP_NUM_THREADS": 4, "MKL_NUM_THREADS": 4}
SIF_RUNNERS = ["apptainer", "singularity"]


def make_calc(job_config, **cfg):
    config = TSOptConfig(software="orca", lot="B3LYP def2-SVP", charge=0, multiplicity=1, **cfg)
    return AsyncYarpCalculator(SimpleNamespace(config=config), None, job_config)


class RunRecorder:
    """Stands in for `subprocess.run`: records every call, then raises `raises` or returns `stdout`."""

    def __init__(self, stdout="", raises=None):
        self.stdout = stdout
        self.raises = raises
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        if self.raises:
            raise self.raises
        return SimpleNamespace(stdout=self.stdout, returncode=0)


@pytest.fixture
def run(monkeypatch):
    """Install a RunRecorder in place of the `subprocess.run` calc_base calls."""
    def install(stdout="", raises=None):
        recorder = RunRecorder(stdout, raises)
        monkeypatch.setattr("yarp.reaction.external.calc_base.subprocess.run", recorder)
        return recorder
    return install


class TestDockerPrefix:
    def _prefix(self, **kwargs):
        return make_calc(JobManagerConfig(container="docker")).get_container_prefix(HUB_IMAGE, WORK, **kwargs)

    def test_local_image(self, run):
        recorder = run(stdout="0123456789ab\n")

        assert self._prefix() == f"docker run --rm  -v {WORK}:/work -w /work {HUB_IMAGE}"
        assert recorder.calls == [
            (["docker", "images", "-q", HUB_IMAGE], {"capture_output": True, "text": True}),
        ]

    def test_env_vars(self, run):
        run(stdout="0123456789ab\n")

        assert self._prefix(env_vars=ENV) == (
            f"docker run --rm -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4  -v {WORK}:/work -w /work {HUB_IMAGE}"
        )

    def test_apptainer_run_is_ignored(self, run):
        run(stdout="0123456789ab\n")

        assert self._prefix(apptainer_run=True) == self._prefix()

    def test_missing_image_is_pulled(self, run):
        recorder = run(stdout="")

        assert self._prefix() == f"docker run --rm  -v {WORK}:/work -w /work {HUB_IMAGE}"
        assert recorder.calls[1] == (["docker", "pull", HUB_IMAGE], {"check": True})


@pytest.mark.parametrize("runner", SIF_RUNNERS)
class TestSifPrefix:
    """Apptainer and Singularity share one code path, apart from their names."""

    def _calc(self, runner, sif_dir):
        return make_calc(JobManagerConfig(container=runner, sif_location=str(sif_dir)))

    def test_exec_with_an_image_on_disk(self, runner, tmp_path, run):
        sif = tmp_path / "erm42_yarp_crest.sif"
        sif.touch()
        recorder = run()

        prefix = self._calc(runner, tmp_path).get_container_prefix(HUB_IMAGE, WORK)

        assert prefix == f"{runner} exec -e  --bind {WORK}:/work --pwd /work {sif}"
        assert recorder.calls == []

    def test_run_verb(self, runner, tmp_path, run):
        sif = tmp_path / "erm42_yarp_crest.sif"
        sif.touch()
        run()

        prefix = self._calc(runner, tmp_path).get_container_prefix(HUB_IMAGE, WORK, apptainer_run=True)

        assert prefix == f"{runner} run -e  --bind {WORK}:/work --pwd /work {sif}"

    def test_env_vars(self, runner, tmp_path, run):
        sif = tmp_path / "erm42_yarp_crest.sif"
        sif.touch()
        run()

        prefix = self._calc(runner, tmp_path).get_container_prefix(HUB_IMAGE, WORK, env_vars=ENV)

        assert prefix == (
            f"{runner} exec -e --env OMP_NUM_THREADS=4 --env MKL_NUM_THREADS=4  "
            f"--bind {WORK}:/work --pwd /work {sif}"
        )

    def test_local_sif_name(self, runner, tmp_path, run):
        """A name ending in .sif is a file under sif_location, not a Docker Hub image."""
        sif = tmp_path / "orca_6.0.1.sif"
        sif.touch()
        run()

        prefix = self._calc(runner, tmp_path).get_container_prefix("orca_6.0.1.sif", WORK)

        assert prefix == f"{runner} exec -e  --bind {WORK}:/work --pwd /work {sif}"

    def test_missing_local_sif_is_an_error(self, runner, tmp_path, run):
        recorder = run()

        with pytest.raises(FileNotFoundError, match=f"Local {runner.capitalize()} image not found"):
            self._calc(runner, tmp_path).get_container_prefix("orca_6.0.1.sif", WORK)
        assert recorder.calls == []

    def test_missing_hub_image_is_pulled(self, runner, tmp_path, run):
        sif_dir = tmp_path / "not_yet_made"
        recorder = run()

        prefix = self._calc(runner, sif_dir).get_container_prefix(HUB_IMAGE, WORK)

        sif = sif_dir / "erm42_yarp_crest.sif"
        assert recorder.calls == [([runner, "pull", str(sif), f"docker://{HUB_IMAGE}"], {"check": True})]
        assert sif_dir.is_dir()
        assert prefix == f"{runner} exec -e  --bind {WORK}:/work --pwd /work {sif}"

    @pytest.mark.parametrize("os_name, message", [
        ("Linux", "Could not find '{runner}' on your system"),
        ("Darwin", "{Runner} is not supported on Darwin"),
    ], ids=["linux", "darwin"])
    def test_missing_runner_is_explained(self, runner, os_name, message, tmp_path, run, monkeypatch):
        """Pulling an image with no apptainer/singularity installed says what to do instead."""
        run(raises=FileNotFoundError(2, "No such file or directory", runner))
        monkeypatch.setattr("yarp.reaction.external.calc_base.platform.system", lambda: os_name)

        with pytest.raises(RuntimeError, match=message.format(runner=runner, Runner=runner.capitalize())):
            self._calc(runner, tmp_path).get_container_prefix(HUB_IMAGE, WORK)


def test_unsupported_container_is_rejected():
    # JobManagerConfig refuses this at parse time; the prefix has its own guard.
    job_config = JobManagerConfig(container="docker")
    job_config.container = "podman"

    with pytest.raises(ValueError, match="Unsupported container runner: podman"):
        make_calc(job_config).get_container_prefix(HUB_IMAGE, WORK)


def header(job_config):
    f = io.StringIO()
    make_calc(job_config, n_cpus=4, mem_per_cpu=2000, max_runtime="12:00:00").write_scheduler_headers(f)
    return f.getvalue()


class TestSchedulerHeaders:
    def test_sge(self):
        job_config = JobManagerConfig(scheduler="sge", container="apptainer", queue="long", job_name="khp")

        assert header(job_config) == (
            "#$ -N khp\n"
            "#$ -q long\n"
            "#$ -pe smp 4\n"
            "#$ -l h_vmem=8000M\n"
            "#$ -l h_rt=12:00:00\n"
            "#$ -notify\n"
            "#$ -o /dev/null\n"
            "#$ -e /dev/null\n"
            "\n"
        )

    def test_slurm(self):
        job_config = JobManagerConfig(scheduler="slurm", container="apptainer", queue="cpu", job_name="khp")

        assert header(job_config) == (
            "#SBATCH --job-name=khp\n"
            "#SBATCH --partition=cpu\n"
            "#SBATCH -N 1\n"
            "#SBATCH -n 1\n"
            "#SBATCH --cpus-per-task=4\n"
            "#SBATCH --mem-per-cpu=2000M\n"
            "#SBATCH --time=12:00:00\n"
            "#SBATCH --output /dev/null\n"
            "#SBATCH --error /dev/null\n"
            "\n"
        )

    def test_slurm_account_comes_first(self):
        job_config = JobManagerConfig(scheduler="slurm", container="apptainer", queue="cpu", account="abc123")

        assert header(job_config).startswith("#SBATCH -A abc123\n#SBATCH --job-name=yarp\n")

    @pytest.mark.parametrize("scheduler", ["sge", "slurm"])
    def test_module_line_follows_the_header(self, scheduler):
        job_config = JobManagerConfig(scheduler=scheduler, container="apptainer", queue="long",
                                      module_container="module load apptainer")

        assert header(job_config).endswith("/dev/null\n\nmodule load apptainer\n\n")

    def test_local_writes_nothing(self):
        job_config = JobManagerConfig(scheduler="local", container="apptainer",
                                      module_container="module load apptainer")

        assert header(job_config) == ""



def staging_block(nfs_dir, local_root="$TMPDIR"):
    """The staging block a staged SGE job script carries after its header."""
    return (
        "# Stage this task in node-local scratch (use_local_scratch)\n"
        f'YARP_NFS_DIR="{nfs_dir}"\n'
        'yarp_staging_error() { echo "$(date \'+%F %T\') $(hostname): $*" >> "$YARP_NFS_DIR/local_scratch.err"; }\n'
        f'YARP_LOCAL_DIR=$(mktemp -d "{local_root}/yarp.XXXXXX" 2>&1) || '
        '{ yarp_staging_error "could not create the local scratch dir: $YARP_LOCAL_DIR"; exit 1; }\n'
        "yarp_copy_back() {\n"
        "    local out\n"
        '    out=$(rsync -a "$YARP_LOCAL_DIR"/ "$YARP_NFS_DIR"/ 2>&1) && return 0\n'
        '    yarp_staging_error "copy-back failed, local copy kept at $YARP_LOCAL_DIR: $out"\n'
        "    return 1\n"
        "}\n"
        'trap \'yarp_copy_back && rm -rf "$YARP_LOCAL_DIR"\' EXIT\n'
        "trap 'yarp_copy_back' USR1\n"
        "trap 'exit 140' USR2\n"
        'YARP_OUT=$(cp -a "$YARP_NFS_DIR"/. "$YARP_LOCAL_DIR"/ 2>&1) || '
        '{ yarp_staging_error "copy-in failed: $YARP_OUT"; exit 1; }\n'
        "yarp_bg() {\n"
        '    "$@" &\n'
        "    local pid=$!\n"
        "    while kill -0 $pid 2>/dev/null; do wait $pid; done\n"
        "    wait $pid\n"
        "}\n"
        "\n"
    )


def staged_calc(job_config):
    calc = make_calc(job_config, n_cpus=4, mem_per_cpu=2000, max_runtime="12:00:00", use_local_scratch=True)
    calc.scratch_dir = Path(WORK)  # set directly: set_scratch_dir would create it
    return calc


def written_header(calc):
    f = io.StringIO()
    calc.write_scheduler_headers(f)
    return f.getvalue()


SGE_HEADER = (
    "#$ -N yarp\n"
    "#$ -q long\n"
    "#$ -pe smp 4\n"
    "#$ -l h_vmem=8000M\n"
    "#$ -l h_rt=12:00:00\n"
    "#$ -notify\n"
    "#$ -o /dev/null\n"
    "#$ -e /dev/null\n"
    "\n"
)


class TestLocalScratch:
    """
    A task with `use_local_scratch` under SGE runs in a fresh dir under
    `local_scratch_dir`: the header stages the task dir in and sets the
    copy-back traps, and the prefix runs the container in the background with
    the local copy as /work and the NFS task dir as /nfs.
    """

    def test_staged_sge_header(self):
        calc = staged_calc(JobManagerConfig(scheduler="sge", container="apptainer", queue="long"))

        assert written_header(calc) == SGE_HEADER + staging_block(WORK)

    def test_local_scratch_dir_is_written_verbatim(self):
        calc = staged_calc(JobManagerConfig(scheduler="sge", container="apptainer", queue="long",
                                            local_scratch_dir="/scratch/local/$USER"))

        assert written_header(calc) == SGE_HEADER + staging_block(WORK, "/scratch/local/$USER")

    def test_staging_follows_the_module_line(self):
        calc = staged_calc(JobManagerConfig(scheduler="sge", container="apptainer", queue="long",
                                            module_container="module load apptainer"))

        assert written_header(calc) == SGE_HEADER + "module load apptainer\n\n" + staging_block(WORK)

    def test_staged_docker_prefix(self, run):
        run(stdout="0123456789ab\n")
        calc = staged_calc(JobManagerConfig(scheduler="sge", container="docker", queue="long"))

        assert calc.get_container_prefix(HUB_IMAGE, WORK, env_vars=ENV) == (
            "yarp_bg docker run --rm -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4  "
            f'-v "$YARP_LOCAL_DIR":/work -v "$YARP_NFS_DIR":/nfs -w /work {HUB_IMAGE}'
        )

    @pytest.mark.parametrize("runner", SIF_RUNNERS)
    def test_staged_sif_prefix(self, runner, tmp_path, run):
        sif = tmp_path / "erm42_yarp_crest.sif"
        sif.touch()
        run()
        calc = staged_calc(JobManagerConfig(scheduler="sge", container=runner, queue="long",
                                            sif_location=str(tmp_path)))

        assert calc.get_container_prefix(HUB_IMAGE, WORK) == (
            f'yarp_bg {runner} exec -e  --bind "$YARP_LOCAL_DIR":/work --bind "$YARP_NFS_DIR":/nfs '
            f"--pwd /work {sif}"
        )
        assert calc.get_container_prefix(HUB_IMAGE, WORK, apptainer_run=True, env_vars=ENV) == (
            f"yarp_bg {runner} run -e --env OMP_NUM_THREADS=4 --env MKL_NUM_THREADS=4  "
            f'--bind "$YARP_LOCAL_DIR":/work --bind "$YARP_NFS_DIR":/nfs --pwd /work {sif}'
        )

    @pytest.mark.parametrize("scheduler", ["local", "slurm"])
    def test_ignored_outside_sge(self, scheduler, tmp_path, run):
        """The parser refuses slurm and warns on local; calc_base stages under SGE only either way."""
        sif = tmp_path / "erm42_yarp_crest.sif"
        sif.touch()
        run()
        job_config = JobManagerConfig(scheduler=scheduler, container="apptainer", queue="long",
                                      sif_location=str(tmp_path))
        staged, plain = staged_calc(job_config), make_calc(job_config, n_cpus=4, mem_per_cpu=2000,
                                                           max_runtime="12:00:00")

        assert written_header(staged) == header(job_config)
        assert "YARP_LOCAL_DIR" not in written_header(staged)
        assert staged.get_container_prefix(HUB_IMAGE, WORK) == plain.get_container_prefix(HUB_IMAGE, WORK)

    def test_log_prefix_points_into_the_nfs_mount(self):
        calc = staged_calc(JobManagerConfig(scheduler="sge", container="apptainer", queue="long"))

        assert calc._log_prefix() == "/nfs/"
        assert calc._log_prefix("tsopt_run3") == "/nfs/tsopt_run3/"

    @pytest.mark.parametrize("scheduler, staged", [("sge", False), ("local", True), ("slurm", True)])
    def test_log_prefix_is_empty_unless_staged(self, scheduler, staged):
        calc = make_calc(JobManagerConfig(scheduler=scheduler, container="apptainer", queue="long"),
                         use_local_scratch=staged)

        assert calc._log_prefix() == ""
        assert calc._log_prefix("tsopt_run3") == ""


# =====================================================================
# HTCondor: the job is already inside the image
# =====================================================================
def htcondor_config(sif_dir, **kwargs):
    return JobManagerConfig(scheduler="htcondor", container="apptainer", sif_location=str(sif_dir), **kwargs)


def htcondor_calc(sif_dir, **kwargs):
    calc = make_calc(htcondor_config(sif_dir, **kwargs), n_cpus=4, mem_per_cpu=2000, max_runtime="12:00:00")
    calc.scratch_dir = Path(WORK)
    return calc


class TestHTCondorPrefix:
    """No container command is written: only the environment and, for an entrypoint image, its runscript."""

    @pytest.fixture
    def sif_dir(self, tmp_path):
        (tmp_path / "erm42_yarp_crest.sif").touch()
        return tmp_path

    def test_plain_command_has_no_prefix(self, sif_dir, run):
        recorder = run()

        assert htcondor_calc(sif_dir).get_container_prefix(HUB_IMAGE, WORK) == ""
        assert recorder.calls == []  # nothing is pulled or inspected

    def test_env_vars(self, sif_dir):
        prefix = htcondor_calc(sif_dir).get_container_prefix(HUB_IMAGE, WORK, env_vars=ENV)

        assert prefix == "env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4"

    def test_entrypoint_image_starts_its_runscript(self, sif_dir):
        prefix = htcondor_calc(sif_dir).get_container_prefix(HUB_IMAGE, WORK, apptainer_run=True, env_vars=ENV)

        assert prefix == "env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /.singularity.d/runscript"

    def test_script_works_in_the_job_folder(self, sif_dir):
        assert htcondor_calc(sif_dir).script_work_dir() == "."

    def test_container_work_dir(self, sif_dir):
        """Inner scripts reach the task dir through /work, or through HTCondor's own variable."""
        sge = make_calc(JobManagerConfig(scheduler="sge", container="apptainer", queue="long"))

        assert sge.container_work_dir() == "/work"
        assert htcondor_calc(sif_dir).container_work_dir() == '"$_CONDOR_SCRATCH_DIR"'

    def test_other_schedulers_work_in_the_task_dir(self):
        calc = make_calc(JobManagerConfig(scheduler="sge", container="apptainer", queue="long"))
        calc.scratch_dir = Path(WORK)

        assert calc.script_work_dir() == WORK


class TestHTCondorImage:
    def test_default_is_the_sif_the_other_schedulers_use(self, tmp_path):
        (tmp_path / "erm42_yarp_crest.sif").touch()
        calc = htcondor_calc(tmp_path)
        calc.get_container_prefix(HUB_IMAGE, WORK)

        assert calc._htcondor_image == str(tmp_path / "erm42_yarp_crest.sif")

    def test_prefix_is_put_in_front(self, tmp_path):
        (tmp_path / "erm42_yarp_crest.sif").touch()
        calc = htcondor_calc(tmp_path, htcondor_image_prefix="osdf://")
        calc.get_container_prefix(HUB_IMAGE, WORK)

        assert calc._htcondor_image == f"osdf://{tmp_path}/erm42_yarp_crest.sif"

    def test_missing_image_is_an_error_not_a_pull(self, tmp_path, run):
        recorder = run()

        with pytest.raises(FileNotFoundError, match="does not pull images"):
            htcondor_calc(tmp_path).get_container_prefix(HUB_IMAGE, WORK)
        assert recorder.calls == []

    def test_image_map_overrides_the_sif_name(self, tmp_path):
        image = tmp_path / "crest.sif"
        image.touch()
        image_map = tmp_path / "path_to_container"
        image_map.write_text(f"# name  path\n{HUB_IMAGE}  {image}   # CREST 3.0.2\n\norca_6.0.1.sif /elsewhere/orca.sif\n")
        calc = htcondor_calc(tmp_path / "unused", htcondor_image_map=str(image_map), htcondor_image_prefix="osdf://")
        calc.get_container_prefix(HUB_IMAGE, WORK)

        assert calc._htcondor_image == f"osdf://{image}"

    def test_image_missing_from_the_map_is_named(self, tmp_path):
        image_map = tmp_path / "path_to_container"
        image_map.write_text("erm42/yarp:pysis_xtb /images/pysis_xtb.sif\n")

        with pytest.raises(FileNotFoundError, match=f"No image listed for '{HUB_IMAGE}'"):
            htcondor_calc(tmp_path, htcondor_image_map=str(image_map)).get_container_prefix(HUB_IMAGE, WORK)

    def test_url_in_the_map_is_not_checked_on_disk(self, tmp_path):
        image_map = tmp_path / "path_to_container"
        image_map.write_text(f"{HUB_IMAGE} osdf:///ospool/ap40/data/user/crest.sif\n")
        calc = htcondor_calc(tmp_path, htcondor_image_map=str(image_map))
        calc.get_container_prefix(HUB_IMAGE, WORK)

        assert calc._htcondor_image == "osdf:///ospool/ap40/data/user/crest.sif"

    def test_handoff_does_not_look_for_the_image_on_this_host(self, tmp_path):
        """With a handoff folder the image lives on the machine that submits, not on this one."""
        image_map = tmp_path / "path_to_container"
        image_map.write_text(f"{HUB_IMAGE} /ospool/ap40/data/user/crest.sif\n")
        calc = htcondor_calc(tmp_path, htcondor_image_map=str(image_map), htcondor_image_prefix="osdf://",
                             htcondor_handoff_dir=str(tmp_path / "handoff"))
        calc.get_container_prefix(HUB_IMAGE, WORK)

        assert calc._htcondor_image == "osdf:///ospool/ap40/data/user/crest.sif"


class TestHTCondorDirectives:
    def _header(self, tmp_path, **kwargs):
        (tmp_path / "erm42_yarp_crest.sif").touch()
        calc = htcondor_calc(tmp_path, **kwargs)
        calc.get_container_prefix(HUB_IMAGE, WORK)
        f = io.StringIO()
        calc.write_scheduler_headers(f)
        return f.getvalue()

    def test_header(self, tmp_path):
        assert self._header(tmp_path, job_name="khp") == (
            "#HTCONDOR batch_name = khp\n"
            f'#HTCONDOR +SingularityImage = "{tmp_path}/erm42_yarp_crest.sif"\n'
            "#HTCONDOR request_cpus = 4\n"
            "#HTCONDOR request_memory = 8000 MB\n"
            "#HTCONDOR request_disk = 4 GB\n"
            "#HTCONDOR periodic_release = (NumHolds <= 2) && ((HoldReasonCode == 12) || (HoldReasonCode == 13)) "
            "&& ((time() - EnteredCurrentStatus) > 600)\n"
            "#HTCONDOR periodic_remove = ((JobStatus == 2) && ((time() - EnteredCurrentStatus) > 43200)) "
            "|| ((JobStatus == 5) && ((time() - EnteredCurrentStatus) > 3600))\n"
            "\n"
        )

    def test_disk_and_extra_lines(self, tmp_path):
        header = self._header(tmp_path, htcondor_request_disk="10 GB",
                              htcondor_extra_lines=['requirements = (Microarch >= "x86_64-v3")', '+ProjectName = "ND_Savoie"'])

        assert "#HTCONDOR request_disk = 10 GB\n" in header
        assert header.endswith('#HTCONDOR requirements = (Microarch >= "x86_64-v3")\n'
                               '#HTCONDOR +ProjectName = "ND_Savoie"\n\n')

    def test_header_before_the_image_is_known_is_an_error(self, tmp_path):
        with pytest.raises(RuntimeError, match="get_container_prefix\\(\\) must be called before"):
            htcondor_calc(tmp_path).write_scheduler_headers(io.StringIO())
