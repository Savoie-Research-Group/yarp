"""
Tests for the conformer-generation calculators.

`CrestConfCalculator` and `RdkitConfCalculator` sit between the xTB
pre-optimization and GSM. These tests pin where CREST reads its starting
geometry from -- the pre-optimized structure, never the raw yarpecule graph
geometry -- the MD timestep it requests when a fragment is a free diatomic, and
how the RDKit calculator hands its graph to the container and filters what
comes back.
"""
import numpy as np
import re
from pathlib import Path
import pytest
from types import SimpleNamespace
from unittest.mock import MagicMock

from rdkit import Chem

from yarp.reaction.external.calc_base import CalculatorInputError
from yarp.reaction.external.calc_factory import get_calculator
from yarp.reaction.external.conf_gen import (
    CrestConfCalculator, RdkitConfCalculator, Auto3dConfCalculator, DIATOMIC_MD_TIMESTEP_FS,
    check_auto3d_compatibility, CENTROID_FACTOR, fragment_atoms, passes_centroid_filter,
    CREST_OMP_STACKSIZE, CREST_IMAGE
)
from yarp.reaction.state import state
import yarp as yp
from yarp.reaction.reaction import reaction
from yarp.util.config import ConformerConfig, JobManagerConfig


def _conf(geo, elements, ctype):
    return SimpleNamespace(geo=geo, elements=elements, type=ctype,
                           to_xyz_string=lambda: "stub")



# =====================================================================
# Handoff from the pre-optimization into conformer generation
# =====================================================================

class TestCrestReadsThePreOptGeometry:
    """
    CREST used to start from `initial_geom`, the raw yarpecule graph geometry.
    For an enumerated product that is the parent's coordinates under the
    product's bonding. If CREST kept reading it, the pre-optimization would run
    and then be thrown away.
    """

    def _calc(self, rxn, task_type):
        task_def = SimpleNamespace(task_type=task_type, config=MagicMock(), task_id=f"s.{task_type}")
        return CrestConfCalculator(task_def, rxn, MagicMock())

    def test_not_ready_before_the_pre_opt_runs(self, khp_reaction):
        assert not self._calc(khp_reaction, "reactant_conformer").has_prerequisites()

    def test_initial_geom_alone_is_not_enough(self, khp_reaction):
        """A fresh reaction already has initial_geom; that must no longer satisfy it."""
        assert "initial_geom" in khp_reaction.reactant.conformers

        assert not self._calc(khp_reaction, "reactant_conformer").has_prerequisites()

    def test_ready_once_its_own_side_is_pre_optimized(self, khp_reaction):
        graph = khp_reaction.reactant.graph
        khp_reaction.reactant.conformers["preopt_xtb_pysisyphus"] = _conf(
            graph.geo.copy(), graph.elements, "preopt_xtb_pysisyphus")

        assert self._calc(khp_reaction, "reactant_conformer").has_prerequisites()

    def test_reactant_does_not_wait_on_the_product_leg(self, khp_reaction):
        """
        The product pre-opt depends on the reactant pre-opt, so it finishes
        later. Requiring both sides here would fail the reactant's conformer
        task the moment its own dependency was met.
        """
        graph = khp_reaction.reactant.graph
        khp_reaction.reactant.conformers["preopt_xtb_pysisyphus"] = _conf(
            graph.geo.copy(), graph.elements, "preopt_xtb_pysisyphus")

        assert self._calc(khp_reaction, "reactant_conformer").has_prerequisites()
        assert not self._calc(khp_reaction, "product_conformer").has_prerequisites()

    def test_writes_the_pre_opt_geometry_not_the_graph_geometry(self, khp_reaction, tmp_path):
        graph = khp_reaction.reactant.graph
        relaxed = _conf(graph.geo.copy(), graph.elements, "preopt_xtb_pysisyphus")
        relaxed.to_xyz_string = lambda: "RELAXED"
        khp_reaction.reactant.conformers["preopt_xtb_pysisyphus"] = relaxed

        calc = self._calc(khp_reaction, "reactant_conformer")
        calc.set_scratch_dir(tmp_path)
        calc.generate_input()

        assert (tmp_path / "input.xyz").read_text() == "RELAXED"

    def test_missing_pre_opt_raises_rather_than_writing_nothing(self, khp_reaction, tmp_path):
        calc = self._calc(khp_reaction, "product_conformer")
        calc.set_scratch_dir(tmp_path)

        with pytest.raises(CalculatorInputError, match="pre-optimization"):
            calc.generate_input()



# =====================================================================
# CREST MD timestep for free diatomics
# =====================================================================

class TestCrestDiatomicTimestep:
    """
    CREST's default 5 fs metadynamics is only stable because SHAKE constrains
    the bonds, and SHAKE can only constrain bonds xtb perceives. An xTB-relaxed
    free H2 sits at 0.7750 A, just outside the ~0.768 A H-H perception cutoff,
    so it is never constrained and the MD diverges. Measured: every --tstep
    variant survives, every 5 fs variant fails, and --shake 1 also fails --
    confirming the issue is topology, not SHAKE mode.
    """

    def _calc(self, rxn, task_type, lot="gfn2", n_cpus=4):
        config = SimpleNamespace(lot=lot, n_cpus=n_cpus, charge=0,
                                 n_unpaired_electrons=0, seed=42, solvent=None)
        task_def = SimpleNamespace(task_type=task_type, config=config,
                                   task_id=f"s.{task_type}")
        return CrestConfCalculator(task_def, rxn, MagicMock())

    def test_noopt_is_gone(self, khp_reaction):
        """
        --noopt was the first attempt at this and does not work: the failure
        reproduces with and without it, and keeping it costs conformers.
        """
        cmd = self._calc(khp_reaction, "reactant_conformer")._get_crest_command()

        assert "--noopt" not in cmd

    def test_no_timestep_flag_without_a_diatomic(self, khp_reaction):
        """The ~70% of systems with no diatomic keep CREST's default 5 fs."""
        calc = self._calc(khp_reaction, "reactant_conformer")

        assert not calc.has_free_diatomic()
        assert "--tstep" not in calc._get_crest_command()

    def test_timestep_flag_when_a_diatomic_is_present(self, khp_parent, khp_products):
        """O=C=CCOO.[H][H] carries a free H2 -- this is the failing case."""
        product = khp_products["O=C=CCOO.[H][H]"]
        rxn = reaction(khp_parent, product)
        calc = self._calc(rxn, "product_conformer")

        assert calc.has_free_diatomic()
        assert f"--tstep {DIATOMIC_MD_TIMESTEP_FS}" in calc._get_crest_command()

    def test_the_reactant_side_of_that_reaction_is_unaffected(self, khp_parent, khp_products):
        """
        The H2 is on the product side only. Flagging the reactant too would
        pay the runtime cost for nothing.
        """
        rxn = reaction(khp_parent, khp_products["O=C=CCOO.[H][H]"])
        calc = self._calc(rxn, "reactant_conformer")

        assert not calc.has_free_diatomic()
        assert "--tstep" not in calc._get_crest_command()

    def test_timestep_is_short_enough_to_integrate_an_H2_stretch(self):
        """
        H2 stretches near 4400 cm-1, a period of ~7.6 fs. Stable integration
        wants roughly ten steps per period; 2.0 fs gives ~3.8 and was measured
        working but marginal, so the default must stay at or below 1.0.
        """
        assert DIATOMIC_MD_TIMESTEP_FS <= 1.0


class TestCrestHasNoSeed:
    """
    CREST has no seed option. YARP used to append `--seed <n>` anyway; CREST
    3.0.2 ignored it, and two runs of the same input gave different conformer
    sets for every KHP depth-1 reaction. So the flag only suggested a
    reproducibility CREST does not have.
    """

    def test_seed_is_not_passed_to_crest(self, khp_reaction):
        """Even with seed 42 in the config, the CREST command carries no --seed."""
        config = SimpleNamespace(lot="gfn2", n_cpus=4, charge=0, n_unpaired_electrons=0,
                                 seed=42, solvent=None)
        task_def = SimpleNamespace(task_type="reactant_conformer", config=config,
                                   task_id="s.reactant_conformer")
        cmd = CrestConfCalculator(task_def, khp_reaction, MagicMock())._get_crest_command()

        assert "--seed" not in cmd


class TestCrestThreadEnvironment:
    """
    The CREST image sets OMP_STACKSIZE=1G, so every OpenMP worker thread
    reserves 1 GB of virtual memory, and on SGE h_vmem is a per-process
    virtual-memory limit. Past it, CREST died with "libgomp: Thread creation
    failed: Resource temporarily unavailable". The job script must cap the stack
    and pin the thread counts on every CREST job; they used to be set only when
    a seed was configured, and the stack never.
    """

    def _script(self, rxn, tmp_path, seed):
        """Write the real job script for an Apptainer job, with a stub image on disk."""
        config = SimpleNamespace(lot="gfn2", n_cpus=4, charge=0, n_unpaired_electrons=0,
                                 seed=seed, solvent=None, use_local_scratch=False)
        task_def = SimpleNamespace(task_type="reactant_conformer", config=config,
                                   task_id="s.reactant_conformer")
        job_manager = SimpleNamespace(container="apptainer", sif_location=str(tmp_path),
                                      scheduler="sge")
        (tmp_path / (CREST_IMAGE.replace("/", "_").replace(":", "_") + ".sif")).touch()
        calc = CrestConfCalculator(task_def, rxn, job_manager)
        calc.set_scratch_dir(tmp_path)
        calc.write_scheduler_headers = MagicMock()
        return calc.write_submission_script().read_text()

    @pytest.mark.parametrize("seed", [None, 42])
    def test_stack_size_is_capped_with_or_without_a_seed(self, khp_reaction, tmp_path, seed):
        script = self._script(khp_reaction, tmp_path, seed)

        assert f"--env OMP_STACKSIZE={CREST_OMP_STACKSIZE}" in script

    @pytest.mark.parametrize("seed", [None, 42])
    def test_thread_counts_match_crest_T_with_or_without_a_seed(self, khp_reaction, tmp_path, seed):
        script = self._script(khp_reaction, tmp_path, seed)

        assert "--env OMP_NUM_THREADS=4" in script
        assert "--env MKL_NUM_THREADS=4" in script
        assert "-T 4" in script

    def test_htcondor_script_starts_no_container_and_uses_no_host_path(self, khp_reaction, tmp_path):
        """Under HTCondor the job is already inside the image, in a copy of the task dir."""
        config = SimpleNamespace(lot="gfn2", n_cpus=4, mem_per_cpu=2000, max_runtime="04:00:00", charge=0,
                                 n_unpaired_electrons=0, seed=None, solvent=None, use_local_scratch=False)
        task_def = SimpleNamespace(task_type="reactant_conformer", config=config,
                                   task_id="s.reactant_conformer")
        job_manager = JobManagerConfig(scheduler="htcondor", container="apptainer", sif_location=str(tmp_path))
        (tmp_path / (CREST_IMAGE.replace("/", "_").replace(":", "_") + ".sif")).touch()
        calc = CrestConfCalculator(task_def, khp_reaction, job_manager)
        calc.set_scratch_dir(tmp_path / "task")

        lines = calc.write_submission_script().read_text().splitlines()

        assert lines[0] == "#!/bin/bash"
        assert lines[1].startswith("#HTCONDOR ")
        assert lines[-2] == "cd ."
        assert lines[-1] == (f"env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_STACKSIZE={CREST_OMP_STACKSIZE} "
                             "crest input.xyz --gfn2 -nozs -T 4 --chrg 0 --uhf 0 > crest_run.log 2> crest_run.err")
        body = "\n".join(line for line in lines if not line.startswith("#"))
        assert "apptainer" not in body and str(tmp_path) not in body

    def test_stack_is_well_below_the_image_default(self):
        """
        256M was measured safe and cuts the per-process peak from ~4.1 to ~1.8
        GB; going back to 1G or more would bring the failure back.
        """
        size = CREST_OMP_STACKSIZE
        assert size.endswith("M") and int(size[:-1]) <= 256


class TestCrestImage:
    """
    The CREST image used to bundle a GFN-FF that segfaults when a free CO sits
    near an H-bond donor (the KHP product CCOO.[C-]#[O+] lost its reaction that
    way). The fixed image is published as erm42/yarp:crest, and every runner
    names it by digest: YARP never re-checks a tag, so an image named by tag
    would keep running whatever copy a user already has.
    """

    def _calc(self, rxn, container, sif_location):
        config = SimpleNamespace(lot="gfn2", n_cpus=4, charge=0, n_unpaired_electrons=0,
                                 seed=None, solvent=None, use_local_scratch=False)
        task_def = SimpleNamespace(task_type="reactant_conformer", config=config,
                                   task_id="s.reactant_conformer")
        job_manager = SimpleNamespace(container=container, sif_location=str(sif_location),
                                      scheduler="sge")
        return CrestConfCalculator(task_def, rxn, job_manager)

    @staticmethod
    def _sif_name():
        return CREST_IMAGE.replace("/", "_").replace(":", "_") + ".sif"

    def test_image_is_erm42_yarp_pinned_by_digest(self):
        assert re.fullmatch(r"erm42/yarp@sha256:[0-9a-f]{64}", CREST_IMAGE)

    @pytest.mark.parametrize("container", ["docker", "apptainer", "singularity"])
    def test_every_runner_uses_the_pinned_image(self, khp_reaction, tmp_path, container):
        assert self._calc(khp_reaction, container, tmp_path).image_name == CREST_IMAGE

    @pytest.mark.parametrize("runner", ["apptainer", "singularity"])
    def test_sif_runners_pull_by_digest_into_a_digest_named_sif(self, khp_reaction, tmp_path,
                                                                 runner, monkeypatch):
        """
        A user with an old cached erm42_yarp_crest.sif (the tag's file) still
        gets the pinned image: it lands in its own digest-named .sif.
        """
        (tmp_path / "erm42_yarp_crest.sif").touch()
        pulls = []
        monkeypatch.setattr("yarp.reaction.external.calc_base.subprocess.run",
                            lambda cmd, **kw: pulls.append(cmd) or SimpleNamespace(returncode=0, stdout=""))
        calc = self._calc(khp_reaction, runner, tmp_path)

        prefix = calc.get_container_prefix(calc.image_name, "/work")

        assert pulls == [[runner, "pull", str(tmp_path / self._sif_name()), f"docker://{CREST_IMAGE}"]]
        assert prefix.endswith(str(tmp_path / self._sif_name()))

    def test_job_script_runs_the_digest_sif_not_a_cached_tag_image(self, khp_reaction, tmp_path):
        (tmp_path / self._sif_name()).touch()
        (tmp_path / "erm42_yarp_crest.sif").touch()
        calc = self._calc(khp_reaction, "apptainer", tmp_path)
        calc.set_scratch_dir(tmp_path)
        calc.write_scheduler_headers = MagicMock()

        script = calc.write_submission_script().read_text()

        assert f"/work {tmp_path / self._sif_name()}" in script
        assert "erm42_yarp_crest.sif" not in script

    def test_docker_runs_the_image_by_digest(self, khp_reaction, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr("yarp.reaction.external.calc_base.subprocess.run",
                            lambda cmd, **kw: calls.append(cmd) or SimpleNamespace(returncode=0, stdout="abc123\n"))
        calc = self._calc(khp_reaction, "docker", tmp_path)

        prefix = calc.get_container_prefix(calc.image_name, "/work")

        assert calls == [["docker", "images", "-q", CREST_IMAGE]]
        assert prefix.endswith(f"-w /work {CREST_IMAGE}")

    def test_recipe_for_the_image_is_in_the_repo(self):
        """
        The published image can be rebuilt from the repo: the Dockerfile installs
        the pinned environment from the lock file and applies the CO fix.
        """
        crest_dir = Path(__file__).resolve().parents[3] / "containers" / "crest"
        for name in ("Dockerfile", "conda-linux-64.lock", "crest_3.0.2_sources.txt",
                     "patches/0001-double-allocation.patch",
                     "patches/0002-gfnff-free-co-no-hbond-guard.patch"):
            assert (crest_dir / name).is_file(), name

        dockerfile = (crest_dir / "Dockerfile").read_text()
        assert "--file /tmp/conda-linux-64.lock" in dockerfile
        assert "0002-gfnff-free-co-no-hbond-guard.patch" in dockerfile

        lock = (crest_dir / "conda-linux-64.lock").read_text()
        assert "@EXPLICIT" in lock
        assert "/crest-3.0.2-" in lock and "/libgfortran5-15.2.0-" in lock



# =====================================================================
# RDKit as a conf_gen software option
# =====================================================================

class TestRdkitConformerConfig:
    """
    The `conf_gen:` block of the YAML input is parsed into a ConformerConfig.
    These tests check that YARP accepts a valid RDKit block and rejects a
    mismatched one at start-up, rather than letting a bad setting reach the
    container and fail every conformer job hours into a run.
    """

    def test_rdkit_with_a_force_field_lot_is_accepted(self):
        """
        `software: rdkit, lot: uff` is a valid block, and the two RDKit-only
        settings fall back to their defaults: 50 conformers embedded, and
        embedded conformers within 0.1 A RMSD of each other pruned.
        """
        cfg = ConformerConfig(software="rdkit", lot="uff", charge=0)

        assert cfg.n_conf == 50 and cfg.prune_rms_thresh == 0.1

    def test_rdkit_does_not_need_n_unpaired_electrons(self):
        """
        CREST configs must give n_unpaired_electrons (it becomes CREST's --uhf
        flag). A force field has no electrons to count, so an RDKit block
        that leaves it out must still load.
        """
        ConformerConfig(software="rdkit", lot="mmff94", charge=0)

    def test_rdkit_rejects_a_crest_lot(self):
        """
        `lot: gfn2` is an xTB method that RDKit cannot run. Switching
        `software` to rdkit but forgetting to change `lot` must fail at
        config load, with an error that names RDKit.
        """
        with pytest.raises(ValueError, match="RDKit"):
            ConformerConfig(software="rdkit", lot="gfn2", charge=0)

    def test_crest_rejects_a_force_field_lot(self):
        """The reverse mistake: a force-field lot with `software: crest`."""
        with pytest.raises(ValueError, match="CREST"):
            ConformerConfig(software="crest", lot="uff", charge=0, n_unpaired_electrons=0)

    def test_unknown_software_is_still_rejected(self):
        """
        Adding 'rdkit' and 'auto3d' to the allowed list must not have loosened
        the check: any other name (here openbabel, not implemented) is refused.
        """
        with pytest.raises(ValueError, match="Invalid 'software'"):
            ConformerConfig(software="openbabel", lot="uff", charge=0)


def _rdkit_calc(rxn, task_type, lot="uff"):
    """An RdkitConfCalculator for one side of `rxn`, with a real ConformerConfig and a mock scheduler."""
    config = ConformerConfig(software="rdkit", lot=lot, charge=0, n_cpus=2)
    task_def = SimpleNamespace(task_type=task_type, config=config, task_id=f"s.{task_type}")
    return RdkitConfCalculator(task_def, rxn, MagicMock())


def _add_preopt(state, geo=None):
    """Store a fake xTB pre-optimized conformer on `state`, as the pre-opt task would."""
    graph = state.graph
    geo = graph.geo.copy() if geo is None else geo
    state.conformers["preopt_xtb_pysisyphus"] = _conf(geo, graph.elements, "preopt_xtb_pysisyphus")


def _write_xyz(path, elements, geometries):
    """Write a multi-frame xyz, standing in for the container's rdkit_conformers.xyz."""
    with open(path, "w") as f:
        for geo in geometries:
            f.write(f"{len(elements)}\n\n")
            for el, (x, y, z) in zip(elements, geo):
                f.write(f"{el.capitalize()} {x} {y} {z}\n")


class TestRdkitRouting:

    def test_factory_routes_rdkit_to_the_rdkit_calculator(self, khp_reaction):
        """
        The task pipeline never names a calculator class; it asks
        calc_factory.get_calculator for one based on `software`. This checks
        that `software: rdkit` gets the RDKit calculator, not CREST's.
        """
        config = ConformerConfig(software="rdkit", lot="uff", charge=0)
        task_def = SimpleNamespace(task_type="reactant_conformer", config=config, task_id="s.r")

        assert isinstance(get_calculator(task_def, khp_reaction, MagicMock()), RdkitConfCalculator)


class TestRdkitGenerateInput:
    """
    Before submitting, the calculator writes `input.mol`, the only thing the
    container sees. It is built with yarpecule_to_rdmol from the yarpecule's
    graph, so RDKit gets YARP's own bonding instead of re-perceiving it.

    Atom order matters: the conformers that come back are matched to the
    graph atom by atom (see TestRdkitScrapeData), so atom i in the MOL file
    must be atom i in the graph.
    """

    def test_mol_file_carries_the_graph_and_the_pre_opt_geometry(self, khp_reaction, tmp_path):
        """
        Give the reactant a pre-opt geometry that is the graph geometry
        shifted by 1.5 A, so the two can be told apart. Then read input.mol
        back with RDKit and check that it has:
          - the graph's elements, in the same order;
          - the graph's bonds (same adjacency matrix);
          - the shifted coordinates, i.e. the xTB pre-opt geometry, not the
            raw graph geometry (for a product, that is still the parent's).
        """
        graph = khp_reaction.reactant.graph
        shifted = graph.geo + 1.5
        _add_preopt(khp_reaction.reactant, geo=shifted)

        calc = _rdkit_calc(khp_reaction, "reactant_conformer")
        calc.set_scratch_dir(tmp_path)
        calc.generate_input()

        mol = Chem.MolFromMolFile(str(tmp_path / "input.mol"), removeHs=False)
        assert [a.GetSymbol().lower() for a in mol.GetAtoms()] == list(graph.elements)
        assert np.array_equal(Chem.GetAdjacencyMatrix(mol), graph.adj_mat)
        assert np.allclose(mol.GetConformer().GetPositions(), shifted, atol=1e-4)

    def test_missing_pre_opt_raises_rather_than_writing_nothing(self, khp_reaction, tmp_path):
        """
        With no pre-opt conformer on the product, generate_input must raise
        CalculatorInputError. progress_yarp catches that error and fails just
        this task; any other failure mode would either crash the whole pass
        or submit a job with no input file.
        """
        calc = _rdkit_calc(khp_reaction, "product_conformer")
        calc.set_scratch_dir(tmp_path)

        with pytest.raises(CalculatorInputError, match="pre-optimization"):
            calc.generate_input()

    def test_command_passes_the_config_to_the_container(self, khp_reaction, tmp_path):
        """
        Write the job script with the container prefix mocked out, and check
        the command line. Each YAML setting must reach the container's
        arguments: lot, n_conf and prune_rms_thresh from the config, n_threads
        from n_cpus (2 here), and the config's default seed of 42, which
        makes repeated runs give the same conformers.
        """
        calc = _rdkit_calc(khp_reaction, "reactant_conformer", lot="mmff94")
        calc.set_scratch_dir(tmp_path)
        calc.get_container_prefix = MagicMock(return_value="PREFIX")
        calc.write_scheduler_headers = MagicMock()

        script = calc.write_submission_script().read_text()

        # The image's entrypoint is the script, so apptainer must use `run`.
        assert calc.get_container_prefix.call_args.kwargs["apptainer_run"] is True
        assert ("PREFIX input.mol --lot mmff94 --n_conf 50 --prune_rms_thresh 0.1 "
                "--n_threads 2 --seed 42") in script


class TestRdkitScrapeData:
    """
    After the job, scrape_data reads rdkit_conformers.xyz (frames already
    sorted lowest energy first by the container) and stores the conformers on
    the state as conf_gen_rank0_uff_rdkit, conf_gen_rank1_uff_rdkit, ...

    The bonding is not checked against the graph here, as in CREST's scrape:
    conformer generation is allowed to relax strained or unphysical starting
    geometries (ERM, 2026-11-17). The only filter is the centroid filter for
    states with more than one molecule.
    """

    def _squashed(self, geo):
        """Pull every atom toward the centroid until bonds form that the graph lacks."""
        centroid = geo.mean(axis=0)
        return centroid + 0.3 * (geo - centroid)

    def test_keeps_every_frame_in_energy_order_whatever_its_bonding(self, khp_reaction, tmp_path):
        """
        Three frames: the graph geometry, a squashed copy whose perceived
        bonding differs from the graph, and the graph geometry shifted by 2 A.
        All three are stored, as rank0..rank2 in file (energy) order, tagged
        software 'rdkit' -- the squashed frame included.
        """
        graph = khp_reaction.reactant.graph
        frames = [graph.geo, self._squashed(graph.geo), graph.geo + 2.0]
        _write_xyz(tmp_path / "rdkit_conformers.xyz", graph.elements, frames)

        calc = _rdkit_calc(khp_reaction, "reactant_conformer")
        calc.set_scratch_dir(tmp_path)

        assert calc.scrape_data()
        confs = khp_reaction.reactant.conformers
        assert {k for k in confs if k.startswith("conf_gen")} == {
            "conf_gen_rank0_uff_rdkit", "conf_gen_rank1_uff_rdkit", "conf_gen_rank2_uff_rdkit"}
        assert np.allclose(confs["conf_gen_rank1_uff_rdkit"].geo, frames[1])
        assert confs["conf_gen_rank0_uff_rdkit"].software == "rdkit"

    def test_fails_when_no_conformer_passes_the_centroid_filter(self, khp_parent, khp_products, tmp_path):
        """
        If every frame is removed, scrape_data returns False, so the task is
        marked failed, and nothing is stored. A state with no conformers
        must not look like a finished conformer search.
        """
        rxn = reaction(khp_parent, khp_products["C=O.O=CCO"])
        graph = rxn.product.graph
        _write_xyz(tmp_path / "rdkit_conformers.xyz", graph.elements,
                   [_place_second_fragment(graph, 3.0)])

        calc = _rdkit_calc(rxn, "product_conformer")
        calc.set_scratch_dir(tmp_path)

        assert not calc.scrape_data()
        assert not any(k.startswith("conf_gen") for k in rxn.product.conformers)

    def test_drops_conformers_whose_fragments_drifted_apart(self, khp_parent, khp_products, tmp_path):
        """
        Two frames of the two-molecule product C=O.O=CCO: the fragments in
        contact, then pulled apart past the centroid filter. Only the first is
        stored.
        """
        rxn = reaction(khp_parent, khp_products["C=O.O=CCO"])
        graph = rxn.product.graph
        _write_xyz(tmp_path / "rdkit_conformers.xyz", graph.elements,
                   [_place_second_fragment(graph, 1.0), _place_second_fragment(graph, 3.0)])

        calc = _rdkit_calc(rxn, "product_conformer")
        calc.set_scratch_dir(tmp_path)

        assert calc.scrape_data()
        kept = {k: c for k, c in rxn.product.conformers.items() if k.startswith("conf_gen")}
        assert list(kept) == ["conf_gen_rank0_uff_rdkit"]
        assert np.allclose(kept["conf_gen_rank0_uff_rdkit"].geo, _place_second_fragment(graph, 1.0))



# =====================================================================
# Centroid filter for multi-molecule states
# =====================================================================

def _place_second_fragment(graph, scale):
    """
    The graph geometry with its second fragment translated so the two
    fragment centroids are `scale` * (r_1 + r_2) apart, where r is a
    fragment's largest centroid-atom distance. Translation leaves both radii
    unchanged, so `scale` is exactly the ratio the centroid filter tests
    against CENTROID_FACTOR.
    """
    geo = np.array(graph.geo, dtype=float)
    a, b = fragment_atoms(graph.adj_mat)
    ca, cb = geo[a].mean(axis=0), geo[b].mean(axis=0)
    ra = np.linalg.norm(geo[a] - ca, axis=1).max()
    rb = np.linalg.norm(geo[b] - cb, axis=1).max()
    direction = (cb - ca) / np.linalg.norm(cb - ca)
    geo[b] += ca + scale * (ra + rb) * direction - cb
    return geo


class TestCentroidFilter:
    """
    Zhao, Hsu & Savoie (JCTC 2022, sec. 2.1) discard a conformer of a
    multi-molecule state when two fragments' centroids are more than twice
    the sum of the fragments' radii apart. CREST samples such states as one
    system and its fragments drift: on KHP, 97% of the conformers of
    two-molecule products fail this test.
    """

    def test_fragments_are_the_molecules_of_the_state(self, khp_products):
        """C=O.O=CCO splits into its 4-atom and 8-atom molecules, covering every atom once."""
        product = khp_products["C=O.O=CCO"]
        fragments = fragment_atoms(product.adj_mat)

        assert sorted(len(f) for f in fragments) == [4, 8]
        assert sorted(np.concatenate(fragments)) == list(range(len(product.elements)))

    def test_a_single_molecule_always_passes(self, khp_parent):
        fragments = fragment_atoms(khp_parent.adj_mat)

        assert len(fragments) == 1
        assert passes_centroid_filter(np.array(khp_parent.geo) * 10.0, fragments)

    def test_cutoff_is_twice_the_sum_of_the_radii(self, khp_products):
        graph = khp_products["C=O.O=CCO"]
        fragments = fragment_atoms(graph.adj_mat)

        assert CENTROID_FACTOR == 2.0
        assert passes_centroid_filter(_place_second_fragment(graph, 1.99), fragments)
        assert not passes_centroid_filter(_place_second_fragment(graph, 2.01), fragments)


class TestCrestScrapeData:
    """
    CREST's scrape stores every frame of crest_conformers.xyz, lowest energy
    first, except those failing the centroid filter. Survivors are renumbered
    so that conf_gen_rank0 is always the lowest-energy conformer kept: rp_opt
    reads conf_gen_rank0, and it must not vanish when that frame is dropped.
    """

    def _calc(self, rxn, task_type):
        config = SimpleNamespace(lot="gfn2")
        task_def = SimpleNamespace(task_type=task_type, config=config, task_id=f"s.{task_type}")
        return CrestConfCalculator(task_def, rxn, MagicMock())

    def test_drops_separated_conformers_and_renumbers_the_rest(self, khp_parent, khp_products, tmp_path):
        """
        Frames: separated (lowest energy), in contact, in contact. Expected:
        two conformers, rank0 = second frame and rank1 = third frame.
        """
        rxn = reaction(khp_parent, khp_products["C=O.O=CCO"])
        graph = rxn.product.graph
        frames = [_place_second_fragment(graph, 3.0), _place_second_fragment(graph, 1.0),
                  _place_second_fragment(graph, 1.5)]
        _write_xyz(tmp_path / "crest_conformers.xyz", graph.elements, frames)

        calc = self._calc(rxn, "product_conformer")
        calc.set_scratch_dir(tmp_path)

        assert calc.scrape_data()
        kept = {k: c for k, c in rxn.product.conformers.items() if k.startswith("conf_gen")}
        assert set(kept) == {"conf_gen_rank0_gfn2_crest", "conf_gen_rank1_gfn2_crest"}
        assert np.allclose(kept["conf_gen_rank0_gfn2_crest"].geo, frames[1])
        assert np.allclose(kept["conf_gen_rank1_gfn2_crest"].geo, frames[2])

    def test_fails_when_every_conformer_is_separated(self, khp_parent, khp_products, tmp_path):
        """No conformer left: the task fails and the reaction is discarded (ERM, 2026-11-17)."""
        rxn = reaction(khp_parent, khp_products["C=O.O=CCO"])
        graph = rxn.product.graph
        _write_xyz(tmp_path / "crest_conformers.xyz", graph.elements,
                   [_place_second_fragment(graph, 3.0)])

        calc = self._calc(rxn, "product_conformer")
        calc.set_scratch_dir(tmp_path)

        assert not calc.scrape_data()
        assert not any(k.startswith("conf_gen") for k in rxn.product.conformers)

    def test_a_single_molecule_keeps_every_frame(self, khp_reaction, tmp_path):
        graph = khp_reaction.reactant.graph
        _write_xyz(tmp_path / "crest_conformers.xyz", graph.elements, [graph.geo, graph.geo + 5.0])

        calc = self._calc(khp_reaction, "reactant_conformer")
        calc.set_scratch_dir(tmp_path)

        assert calc.scrape_data()
        assert {k for k in khp_reaction.reactant.conformers if k.startswith("conf_gen")} == {
            "conf_gen_rank0_gfn2_crest", "conf_gen_rank1_gfn2_crest"}



# =====================================================================
# Auto3D as a conf_gen software option
# =====================================================================

class TestAuto3dConformerConfig:
    """
    `software: auto3d` runs a neural-network potential, and each one models
    only some states. The checks the config alone can answer run at config
    load, before anything is submitted: the multiplicity must be given, an
    open-shell multiplicity needs the spin-aware AIMNet2, and ANI-2x needs a
    neutral state. (Which elements a state contains is checked at yarp-init.)
    """

    def test_closed_shell_aimnet2_is_accepted(self):
        """The common case: neutral singlet with the default AIMNet2."""
        cfg = ConformerConfig(software="auto3d", lot="aimnet2", charge=0, multiplicity=1)
        assert cfg.n_conf == 50 and cfg.prune_rms_thresh == 0.1

    def test_multiplicity_is_required(self):
        """No silent singlet: like n_unpaired_electrons for CREST, it must be given."""
        with pytest.raises(ValueError, match="multiplicity"):
            ConformerConfig(software="auto3d", lot="aimnet2", charge=0)

    def test_rejects_a_force_field_lot(self):
        """`lot: uff` left over from an RDKit block fails at load, naming Auto3D."""
        with pytest.raises(ValueError, match="Auto3D"):
            ConformerConfig(software="auto3d", lot="uff", charge=0, multiplicity=1)

    @pytest.mark.parametrize("lot", ["aimnet2", "ani2x"])
    def test_open_shell_needs_the_spin_aware_model(self, lot):
        """
        Multiplicity 3 with a closed-shell potential is refused. The default
        AIMNet2 would otherwise run it as closed-shell with only a warning
        (measured with Auto3D 3.2.2), i.e. wrong conformers
        with no error.
        """
        with pytest.raises(ValueError, match="aimnet2-nse"):
            ConformerConfig(software="auto3d", lot=lot, charge=0, multiplicity=3)

    def test_open_shell_with_the_spin_aware_model_is_accepted(self):
        ConformerConfig(software="auto3d", lot="aimnet2-nse", charge=0, multiplicity=3)

    def test_ani2x_rejects_a_charged_state(self):
        """ANI-2x is trained on neutral molecules; AIMNet2 takes a charge."""
        with pytest.raises(ValueError, match="neutral"):
            ConformerConfig(software="auto3d", lot="ani2x", charge=1, multiplicity=1)
        ConformerConfig(software="auto3d", lot="aimnet2", charge=1, multiplicity=1)


def _auto3d_calc(rxn, task_type, lot="aimnet2", multiplicity=1):
    """An Auto3dConfCalculator for one side of `rxn`, with a real ConformerConfig and a mock scheduler."""
    config = ConformerConfig(software="auto3d", lot=lot, charge=0, multiplicity=multiplicity, n_cpus=2)
    task_def = SimpleNamespace(task_type=task_type, config=config, task_id=f"s.{task_type}")
    return Auto3dConfCalculator(task_def, rxn, MagicMock())


class TestAuto3dCalculator:
    """
    Auto3dConfCalculator reuses RdkitConfCalculator's lifecycle (MOL handoff,
    output check, centroid filter), which TestRdkit* covers. These tests
    pin what is different: the routing, the image and the command it runs,
    and the files and names its conformers come back under.
    """

    def test_factory_routes_auto3d_to_the_auto3d_calculator(self, khp_reaction):
        """Exactly Auto3D's class -- it subclasses RDKit's, so isinstance alone would not tell."""
        config = ConformerConfig(software="auto3d", lot="aimnet2", charge=0, multiplicity=1)
        task_def = SimpleNamespace(task_type="reactant_conformer", config=config, task_id="s.r")

        assert type(get_calculator(task_def, khp_reaction, MagicMock())) is Auto3dConfCalculator

    def test_command_runs_the_auto3d_image_with_the_multiplicity(self, khp_reaction, tmp_path):
        """
        Write the job script with the container prefix mocked out. It must ask
        for the auto3d_conf image (not rdkit_conf), pass the lot and the
        multiplicity on top of the RDKit-style embedding arguments, and log to
        auto3d_run.log / auto3d_run.err.
        """
        calc = _auto3d_calc(khp_reaction, "reactant_conformer", lot="aimnet2-nse", multiplicity=3)
        calc.set_scratch_dir(tmp_path)
        calc.get_container_prefix = MagicMock(return_value="PREFIX")
        calc.write_scheduler_headers = MagicMock()

        script = calc.write_submission_script()

        assert script.name == "run_auto3d_cmd.sh"
        assert calc.get_container_prefix.call_args.args[0] == "erm42/yarp:auto3d_conf"
        assert calc.get_container_prefix.call_args.kwargs["apptainer_run"] is True
        assert ("PREFIX input.mol --lot aimnet2-nse --n_conf 50 --prune_rms_thresh 0.1 "
                "--n_threads 2 --seed 42 --multiplicity 3 > auto3d_run.log 2> auto3d_run.err") in script.read_text()

    def test_output_check_needs_auto3d_files_and_termination_line(self, khp_reaction, tmp_path):
        """
        The job counts as finished only with auto3d_conformers.xyz,
        auto3d.energies and Auto3D's termination line in auto3d_run.log. The
        container exits without that line when no conformer survives ranking.
        """
        calc = _auto3d_calc(khp_reaction, "reactant_conformer")
        calc.set_scratch_dir(tmp_path)
        for name in ("auto3d_conformers.xyz", "auto3d.energies"):
            (tmp_path / name).write_text("x")
        (tmp_path / "auto3d_run.log").write_text("Embedded 50 conformers\n")
        assert not calc.check_output()

        (tmp_path / "auto3d_run.log").write_text("Auto3D conformer generation terminated normally.\n")
        assert calc.check_output()

    def test_scrape_stores_conformers_under_auto3d_names(self, khp_reaction, tmp_path):
        """
        RDKit's scrape on auto3d_conformers.xyz: every frame is kept in order,
        whatever its bonding (a squashed frame first, then the graph
        geometry), and stored as conf_gen_rank<i>_<lot>_auto3d -- the key that
        ll_refine's initial_geom (lot: aimnet2-nse, software: auto3d) looks up.
        """
        graph = khp_reaction.reactant.graph
        centroid = graph.geo.mean(axis=0)
        broken = centroid + 0.3 * (graph.geo - centroid)
        _write_xyz(tmp_path / "auto3d_conformers.xyz", graph.elements, [broken, graph.geo])

        calc = _auto3d_calc(khp_reaction, "reactant_conformer", lot="aimnet2-nse", multiplicity=3)
        calc.set_scratch_dir(tmp_path)

        assert calc.scrape_data()
        confs = {k: c for k, c in khp_reaction.reactant.conformers.items() if k.startswith("conf_gen")}
        assert list(confs) == ["conf_gen_rank0_aimnet2-nse_auto3d", "conf_gen_rank1_aimnet2-nse_auto3d"]
        assert confs["conf_gen_rank0_aimnet2-nse_auto3d"].software == "auto3d"
        assert np.allclose(confs["conf_gen_rank0_aimnet2-nse_auto3d"].geo, broken)
        assert np.allclose(confs["conf_gen_rank1_aimnet2-nse_auto3d"].geo, graph.geo)


def _conf_tasks(software="auto3d", lot="aimnet2", multiplicity=1):
    """The two conf_gen pipeline tasks, as InputParser builds them, sharing one ConformerConfig."""
    if software == "auto3d":
        cfg = ConformerConfig(software="auto3d", lot=lot, charge=0, multiplicity=multiplicity)
    else:
        cfg = ConformerConfig(software="crest", lot="gfn2", charge=0, n_unpaired_electrons=0)
    return {f"ll_path.{side}_conformer": SimpleNamespace(
                task_id=f"ll_path.{side}_conformer", task_type=f"{side}_conformer", config=cfg)
            for side in ("reactant", "product")}


def _reactions(*pairs):
    """{key: reaction-like object} with real reactant/product states built from SMILES."""
    return {str(i): SimpleNamespace(reactant=state(yp.yarpecule(r)), product=state(yp.yarpecule(p)))
            for i, (r, p) in enumerate(pairs)}


class TestAuto3dInitCheck:
    """
    check_auto3d_compatibility runs in yarp-init, after the reactions are built
    and before anything is saved or submitted. It checks what needs the
    species: each potential's trained elements (an error), and radical Lewis
    structures in a multiplicity-1 run (only a warning: YARP draws O2 as
    closed-shell O=O, and CREST/RDKit runs treat such states as singlets too).
    """

    def test_supported_states_pass_silently(self, capsys):
        """C/H/O chemistry with AIMNet2: no error, no warning."""
        check_auto3d_compatibility(_reactions(("O=CCCOO", "C=COCOO")), _conf_tasks())
        assert capsys.readouterr().out == ""

    def test_ani2x_stops_on_an_element_aimnet2_covers(self):
        """
        Phosphorus is in AIMNet2's 14 elements but not ANI-2x's 7. The error
        names the state and the element, and points to AIMNet2.
        """
        with pytest.raises(ValueError, match=r"(?s)CP: P.*lot: aimnet2"):
            check_auto3d_compatibility(_reactions(("O=CCCOO", "CP")), _conf_tasks(lot="ani2x"))

    def test_stops_on_an_element_no_potential_covers(self):
        """Potassium is in no Auto3D potential: the hint is to use rdkit or crest instead."""
        with pytest.raises(ValueError, match=r"(?s)\[KH\]: K\n.*software: rdkit"):
            check_auto3d_compatibility(_reactions(("O=CCCOO", "[KH]")), _conf_tasks())

    def test_other_conformer_software_is_not_checked(self):
        """The same potassium state with CREST is not Auto3D's business."""
        check_auto3d_compatibility(_reactions(("O=CCCOO", "[KH]")), _conf_tasks(software="crest"))

    def test_radical_in_a_singlet_run_warns_but_continues(self, capsys):
        """
        The ethyl radical's Lewis structure has an unpaired electron, but the
        run says multiplicity 1: a warning naming it, no error. With the
        spin-aware model and multiplicity 2 there is nothing to warn about.
        """
        rxns = _reactions(("CC", "C[CH2]"))
        check_auto3d_compatibility(rxns, _conf_tasks())
        out = capsys.readouterr().out
        assert "WARNING" in out and "[CH2]C" in out and "product" in out

        check_auto3d_compatibility(rxns, _conf_tasks(lot="aimnet2-nse", multiplicity=2))
        assert capsys.readouterr().out == ""

