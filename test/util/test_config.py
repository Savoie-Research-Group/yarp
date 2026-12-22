"""
Tests for the defaults and value checks in the config dataclasses.
"""
from functools import partial
from pathlib import Path

import pytest

import yarp.util.config
from yarp.util.config import (
    JobManagerConfig, MLPropConfig, PreOptConfig, ConformerConfig, TSGuessConfig,
    RPOptConfig, TSOptConfig, IRCValConfig, EnumerationConfig,
)

DEFAULT_SIF_DIR = str(Path(yarp.util.config.__file__).resolve().parents[2] / "containers")


class TestJobManagerModuleContainer:
    """`module_container` is checked as a string, independently of `sif_location`."""

    def test_docker_accepts_a_module_line_without_a_sif_location(self):
        job_config = JobManagerConfig(container="docker", module_container="module load apptainer")

        assert job_config.module_container == "module load apptainer"
        assert job_config.sif_location is None

    def test_non_string_module_line_is_rejected(self):
        with pytest.raises(ValueError, match="'module_container'"):
            JobManagerConfig(container="apptainer", module_container=5)


class TestJobManagerSifLocation:
    """Apptainer and Singularity both read .sif files, so both get the default directory."""

    @pytest.mark.parametrize("runner", ["apptainer", "singularity"])
    def test_defaults_to_the_repo_containers_dir(self, runner):
        assert JobManagerConfig(container=runner).sif_location == DEFAULT_SIF_DIR

    @pytest.mark.parametrize("runner", ["apptainer", "singularity"])
    def test_user_location_is_kept(self, runner):
        assert JobManagerConfig(container=runner, sif_location="/sifs").sif_location == "/sifs"

    def test_docker_has_no_sif_location(self):
        assert JobManagerConfig(container="docker").sif_location is None


class TestJobManagerLocalScratchDir:
    def test_defaults_to_tmpdir(self):
        assert JobManagerConfig().local_scratch_dir == "$TMPDIR"

    def test_user_path_is_kept_verbatim(self):
        """Shell variables are left for the compute node to expand."""
        job_config = JobManagerConfig(local_scratch_dir="/scratch/local/$USER")

        assert job_config.local_scratch_dir == "/scratch/local/$USER"

    @pytest.mark.parametrize("value", [5, "", "   "])
    def test_non_string_or_blank_is_rejected(self, value):
        with pytest.raises(ValueError, match="'local_scratch_dir'"):
            JobManagerConfig(local_scratch_dir=value)


# Each task block's config, built with only its required keys.
TASK_CONFIGS = {
    "ml_rxn_prop": partial(MLPropConfig, model="egat_rgd1"),
    "pre_opt": partial(PreOptConfig),
    "conf_gen": partial(ConformerConfig, software="crest", lot="gfn2", charge=0, n_unpaired_electrons=0),
    "ts_guess": partial(TSGuessConfig, software="pysisyphus", gsm_lot="xtb", charge=0, multiplicity=1),
    "rp_opt": partial(RPOptConfig, software="orca", lot="B3LYP def2-SVP", charge=0, multiplicity=1),
    "ts_opt": partial(TSOptConfig, software="orca", lot="B3LYP def2-SVP", charge=0, multiplicity=1),
    "irc_val": partial(IRCValConfig, software="orca", lot="B3LYP def2-SVP", charge=0, multiplicity=1),
}


@pytest.mark.parametrize("block", TASK_CONFIGS)
class TestUseLocalScratch:
    def test_defaults_to_false(self, block):
        assert TASK_CONFIGS[block]().use_local_scratch is False

    def test_true_is_kept(self, block):
        assert TASK_CONFIGS[block](use_local_scratch=True).use_local_scratch is True

    @pytest.mark.parametrize("value", ["yes", 1, "true"])
    def test_non_boolean_is_rejected(self, block, value):
        with pytest.raises(ValueError, match=f"boolean value .* to {block}.*'use_local_scratch'"):
            TASK_CONFIGS[block](use_local_scratch=value)

# Only tasks with multiple runs per task have keep_crash_logs
MULTI_TASK_CONFIGS = {
    "ts_guess": partial(TSGuessConfig, software="pysisyphus", gsm_lot="xtb", charge=0, multiplicity=1),
    "ts_opt": partial(TSOptConfig, software="orca", lot="B3LYP def2-SVP", charge=0, multiplicity=1),
    "irc_val": partial(IRCValConfig, software="orca", lot="B3LYP def2-SVP", charge=0, multiplicity=1),
}

@pytest.mark.parametrize("block", MULTI_TASK_CONFIGS)
class TestKeepCrashLogs:
    def test_defaults_to_false(self, block):
        assert MULTI_TASK_CONFIGS[block]().keep_crash_logs is False

    def test_true_is_kept(self, block):
        assert MULTI_TASK_CONFIGS[block](keep_crash_logs=True).keep_crash_logs is True

    @pytest.mark.parametrize("value", ["yes", 1, "true"])
    def test_non_boolean_is_rejected(self, block, value):
        with pytest.raises(ValueError, match=f"boolean value .* to {block}.*'keep_crash_logs'"):
            MULTI_TASK_CONFIGS[block](keep_crash_logs=value)


class TestRPOptHessianRecalc:
    """Unset, pysisyphus keeps its old 3; ORCA runs no Hessian recalcs (min_opt.py)."""

    @pytest.mark.parametrize("software, lot, expected", [
        ("pysisyphus", "xtb", 3),
        ("orca", "B3LYP def2-SVP", None),
    ])
    def test_default_per_software(self, software, lot, expected):
        assert RPOptConfig(software=software, lot=lot, charge=0, multiplicity=1).hessian_recalc == expected

    @pytest.mark.parametrize("software, lot", [("pysisyphus", "xtb"), ("orca", "B3LYP def2-SVP")])
    def test_set_value_is_kept(self, software, lot):
        assert RPOptConfig(software=software, lot=lot, charge=0, multiplicity=1,
                           hessian_recalc=5).hessian_recalc == 5

    def test_non_integer_is_rejected(self):
        with pytest.raises(ValueError, match="integer value to rp_opt: 'hessian_recalc'"):
            TASK_CONFIGS["rp_opt"](hessian_recalc="3")


@pytest.mark.parametrize("block", ["ts_opt", "irc_val"])
class TestMinImagFreq:
    def test_defaults_to_the_old_tolerance(self, block):
        assert TASK_CONFIGS[block]().min_imag_freq == 0.01

    @pytest.mark.parametrize("value", [50, 50.0, 0.01])
    def test_positive_number_is_kept(self, block, value):
        assert TASK_CONFIGS[block](min_imag_freq=value).min_imag_freq == value

    @pytest.mark.parametrize("value", [0, -50.0, "50", True, None])
    def test_non_positive_or_non_number_is_rejected(self, block, value):
        with pytest.raises(ValueError, match=f"positive number .* to {block}: 'min_imag_freq'"):
            TASK_CONFIGS[block](min_imag_freq=value)


# Every Pysisyphus-capable task block, built for Pysisyphus with its required keys.
PYSIS_CONFIGS = {
    "pre_opt": partial(PreOptConfig),
    "ts_guess": partial(TSGuessConfig, software="pysisyphus", gsm_lot="xtb", charge=0, multiplicity=1),
    "rp_opt": partial(RPOptConfig, software="pysisyphus", lot="xtb", charge=0, multiplicity=1),
    "ts_opt": partial(TSOptConfig, software="pysisyphus", lot="xtb", charge=0, multiplicity=1),
    "irc_val": partial(IRCValConfig, software="pysisyphus", lot="xtb", charge=0, multiplicity=1),
}


@pytest.mark.parametrize("block", PYSIS_CONFIGS)
class TestXtbAcc:
    """`acc` is xtb's --acc: unset by default, and limited to xtb's 0.0001-1000."""

    def test_defaults_to_unset(self, block):
        assert PYSIS_CONFIGS[block]().acc is None

    @pytest.mark.parametrize("value", [0.01, 1, 1.0, 0.0001, 1000])
    def test_number_in_range_is_kept(self, block, value):
        assert PYSIS_CONFIGS[block](acc=value).acc == value

    @pytest.mark.parametrize("value", [0, 0.00001, 2000, -1.0, "0.01", True])
    def test_out_of_range_or_non_number_is_rejected(self, block, value):
        with pytest.raises(ValueError, match=f"between 0.0001 and 1000 to {block}: 'acc'"):
            PYSIS_CONFIGS[block](acc=value)


@pytest.mark.parametrize("block", ["rp_opt", "ts_opt", "irc_val"])
class TestXtbAccOrca:
    """`acc` does nothing for ORCA, so setting it there is an error."""

    def test_unset_is_accepted(self, block):
        assert TASK_CONFIGS[block]().acc is None

    def test_set_is_rejected(self, block):
        with pytest.raises(ValueError, match=f"{block}: 'acc' .* only applies to software 'pysisyphus'"):
            TASK_CONFIGS[block](acc=0.01)

class TestEnumerationExhaustive:
    """`exhaustive` is a boolean, and only concerted enumeration accepts it."""

    def test_defaults_to_false(self):
        assert EnumerationConfig().exhaustive is False

    def test_true_is_kept_for_concerted(self):
        assert EnumerationConfig(mode="concerted", exhaustive=True).exhaustive is True

    @pytest.mark.parametrize("value", ["yes", 1, "true"])
    def test_non_boolean_is_rejected(self, value):
        with pytest.raises(ValueError, match="boolean value .* to 'exhaustive'"):
            EnumerationConfig(exhaustive=value)

    def test_true_is_rejected_for_sequential(self):
        with pytest.raises(ValueError, match="'exhaustive' is only available for concerted"):
            EnumerationConfig(mode="sequential", exhaustive=True)

    def test_false_is_accepted_for_sequential(self):
        assert EnumerationConfig(mode="sequential", exhaustive=False).exhaustive is False


class TestPairSelection:
    """ts_guess.pair_selection ('intended' | 'top_n') and pair_threshold (0..1)."""

    def test_defaults_are_intended_at_0_5(self):
        cfg = MULTI_TASK_CONFIGS["ts_guess"]()
        assert (cfg.pair_selection, cfg.pair_threshold) == ("intended", 0.5)

    @pytest.mark.parametrize("mode", ["intended", "top_n"])
    def test_valid_modes_are_kept(self, mode):
        assert MULTI_TASK_CONFIGS["ts_guess"](pair_selection=mode).pair_selection == mode

    @pytest.mark.parametrize("mode", ["top-n", "Intended", "all", None])
    def test_invalid_mode_is_rejected(self, mode):
        with pytest.raises(ValueError, match="Invalid 'pair_selection'"):
            MULTI_TASK_CONFIGS["ts_guess"](pair_selection=mode)

    @pytest.mark.parametrize("value", [0, 0.0, 0.4, 1, 1.0])
    def test_number_between_0_and_1_is_kept(self, value):
        assert MULTI_TASK_CONFIGS["ts_guess"](pair_threshold=value).pair_threshold == value

    @pytest.mark.parametrize("value", [-0.1, 1.5, "0.5", True])
    def test_out_of_range_or_non_number_is_rejected(self, value):
        with pytest.raises(ValueError, match="between 0 and 1 to ts_guess: 'pair_threshold'"):
            MULTI_TASK_CONFIGS["ts_guess"](pair_threshold=value)

    def test_top_n_without_a_threshold_is_accepted(self):
        assert MULTI_TASK_CONFIGS["ts_guess"](pair_selection="top_n").pair_threshold is None

    @pytest.mark.parametrize("value", [0.5, 0.0, 0.4])
    def test_a_threshold_with_top_n_is_rejected(self, value):
        """top_n ignores the threshold, so a user who sets one has misconfigured the block."""
        with pytest.raises(ValueError, match="'pair_threshold' is only used with pair_selection 'intended'"):
            MULTI_TASK_CONFIGS["ts_guess"](pair_selection="top_n", pair_threshold=value)


class TestJobManagerHTCondor:
    """The 'htcondor' scheduler: accepted without a queue, never with Docker."""

    def test_needs_no_queue(self):
        job_config = JobManagerConfig(scheduler="HTCondor", container="apptainer")

        assert job_config.scheduler == "htcondor"
        assert job_config.queue is None

    def test_defaults(self):
        job_config = JobManagerConfig(scheduler="htcondor", container="apptainer")

        assert job_config.htcondor_image_map is None
        assert job_config.htcondor_image_prefix == ""
        assert job_config.htcondor_request_disk == "4 GB"
        assert job_config.htcondor_extra_lines == []

    def test_docker_is_rejected(self):
        with pytest.raises(ValueError, match="runs each job inside a .sif image"):
            JobManagerConfig(scheduler="htcondor", container="docker")

    @pytest.mark.parametrize("key, value", [
        ("htcondor_image_map", 5),
        ("htcondor_image_prefix", None),
        ("htcondor_request_disk", ""),
        ("htcondor_extra_lines", "requirements = True"),
        ("htcondor_extra_lines", [5]),
    ])
    def test_wrong_types_are_rejected(self, key, value):
        with pytest.raises(ValueError, match=f"'{key}'"):
            JobManagerConfig(scheduler="htcondor", container="apptainer", **{key: value})

    def test_unknown_scheduler_message_lists_htcondor(self):
        with pytest.raises(ValueError, match="'local', 'sge', 'slurm', and 'htcondor'"):
            JobManagerConfig(scheduler="pbs")


class TestJobManagerHTCondorAutoRerun:
    """`htcondor_auto_rerun`: how often the driver resubmits jobs the pool removed without output."""

    def test_one_rerun_by_default(self):
        assert JobManagerConfig(scheduler="htcondor", container="apptainer").htcondor_auto_rerun == 1

    @pytest.mark.parametrize("value", [0, 3])
    def test_accepts_a_count(self, value):
        assert JobManagerConfig(scheduler="htcondor", container="apptainer",
                                htcondor_auto_rerun=value).htcondor_auto_rerun == value

    @pytest.mark.parametrize("value", [-1, 1.5, "1", True, None])
    def test_bad_value_is_rejected(self, value):
        with pytest.raises(ValueError, match="'htcondor_auto_rerun'"):
            JobManagerConfig(scheduler="htcondor", container="apptainer", htcondor_auto_rerun=value)


class TestJobManagerHTCondorHandoff:
    def test_off_by_default(self):
        assert JobManagerConfig(scheduler="htcondor", container="apptainer").htcondor_handoff_dir is None

    def test_only_for_htcondor(self):
        with pytest.raises(ValueError, match="only applies to the 'htcondor' scheduler"):
            JobManagerConfig(scheduler="sge", container="apptainer", queue="long", htcondor_handoff_dir="/handoff")

    @pytest.mark.parametrize("value", [5, "", "  "])
    def test_bad_value_is_rejected(self, value):
        with pytest.raises(ValueError, match="'htcondor_handoff_dir'"):
            JobManagerConfig(scheduler="htcondor", container="apptainer", htcondor_handoff_dir=value)
