
import os
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Optional, Dict
from pathlib import Path

from yarp.yarpecule.yarpecule import yarpecule

def is_valid_time_format(time_str):
    try:
        # %H = 24-hour hour, %M = minute, %S = second
        datetime.strptime(time_str, "%H:%M:%S")
        return True
    except ValueError:
        return False


def check_xtb_acc(acc, software, block):
    """
    Check a task block's `acc`, xtb's SCC accuracy (--acc; lower is tighter).
    Unset (None) is always fine. It applies only to Pysisyphus tasks, and xtb
    silently resets values outside 0.0001-1000, so both are rejected here.
    """
    if acc is None:
        return
    if software != 'pysisyphus':
        raise ValueError(f"{block}: 'acc' (xtb SCC accuracy) only applies to software 'pysisyphus'; "
                         f"remove it for software '{software}'")
    if isinstance(acc, bool) or not isinstance(acc, (int, float)) or not 1e-4 <= acc <= 1000:
        raise ValueError(f"Please provide a number between 0.0001 and 1000 to {block}: 'acc'")

# --- CONFIGURATION OBJECTS ---
# These classes act as simple containers for user provided settings.
@dataclass
class InitalStructConfig:
    """Holds settings for reading in initial species/reactions data."""
    source: str = None
    type: str = None
    mode: str = None

    def __post_init__(self):
        if self.type not in ["smiles", "xyz", "yarp_pickle"]:
            raise ValueError(f"Invalid 'type' provided in 'initial_species': {self.type}. Valid options are 'smiles', 'xyz', or 'yarp_pickle'")
        if self.mode not in ["species", "reaction"]:
            raise ValueError(f"Invalid 'mode' provided in 'initial_species': {self.mode}. Valid options are 'species' or 'reaction'")

        if self.type == 'yarp_pickle' and self.mode != 'reaction':
            raise ValueError(f"Only 'mode = reaction' is valid for 'type = yarp_pickle'")

        if self.type == 'yarp_pickle':
            if os.path.splitext(self.source)[1].lower() != '.pkl':
                raise ValueError(f"'source' must be a .pkl file, got: '{self.source}'")
            
        # TO-DO: Put in checks for XYZ and SMILES, which are compatible with Tanveer's changes
        #For xyz, initialization is either a directory of .xyz files or single .xyz file. 
        #Directories are compatible with both species and reaction mode. 
        if self.type == "xyz":
            source = Path(self.source)

            if self.mode == "species":
                if not (source.is_file() and source.suffix.lower() == ".xyz"):
                    raise ValueError(
                f"For 'type = xyz' and 'mode = species', 'source' must be .xyz file "
            )

            if self.mode == "reaction":
                if not (source.is_dir() or (source.is_file() and source.suffix.lower() == ".xyz")):
                    raise ValueError(
                        f"For 'type = xyz' and 'mode = reaction', 'source' must be either a reaction .xyz file "
                        f"or a directory of reaction .xyz files, got: '{self.source}'"
                    )
        if self.type == "smiles":
            source = Path(self.source)

            if self.mode == "species":
                # species smiles are literal SMILES strings, not files
                #technically its fine to have a file with a literal SMILES string but lets not. 
                if source.exists():
                    raise ValueError(
                        f"For 'type = smiles' and 'mode = species', 'source' should be a literal SMILES string, "
                        f"not a filesystem path: '{self.source}'"
                    )
            if self.mode == "reaction":
                if not source.is_file():
                    raise ValueError(
                        f"For 'type = smiles' and 'mode = reaction', 'source' must be a file containing mapped "
                        f"reaction SMILES, got: '{self.source}'"
                    )
@dataclass
class JobManagerConfig:
    """Holds settings for job scheduling and container execution."""
    scheduler: str = "local"
    container: str = "docker"
    sif_location: Optional[str] = None
    module_container: Optional[str] = None
    max_active_jobs: int = 100
    queue: Optional[str] = None
    job_name: str = "yarp"
    account: Optional[str] = None  # Slurm/SGE billing account (e.g. #SBATCH -A on Anvil)
    # Node-local scratch root for tasks with use_local_scratch on. Written into
    # the job script as-is, so shell variables expand on the compute node.
    local_scratch_dir: str = "$TMPDIR"
    # --- HTCondor only (scheduler: htcondor); ignored by every other scheduler ---
    # Text file mapping a YARP image name to the image file HTCondor should run
    # the job in, one "<image name> <path>" pair per line. Without it, the image
    # is the same <sif_location>/<name>.sif the other schedulers use.
    htcondor_image_map: Optional[str] = None
    # Put in front of the image path, e.g. "osdf://" on the OSPool, where worker
    # nodes fetch images through OSDF rather than from a shared filesystem.
    htcondor_image_prefix: str = ""
    htcondor_request_disk: str = "4 GB"
    # Raw submit-file lines added to every job, for what is specific to one
    # pool: e.g. 'requirements = (Microarch >= "x86_64-v3")' or '+ProjectName = "..."'.
    htcondor_extra_lines: List[str] = field(default_factory=list)
    # Set when the HTCondor pool cannot be reached from the host YARP runs on.
    # YARP then does not call condor_submit: it leaves a ticket for each job in
    # this folder and waits for an external dispatcher to run the job on the
    # pool and bring the task folder back (see HTCondorHandoffJobManager).
    htcondor_handoff_dir: Optional[str] = None
    # How many times the driver submits again, by itself, the jobs of a task
    # that HTCondor removed (over `max_runtime`, or held too long). A removed
    # job returns no output, so it cannot be told apart from a stalled one; one
    # more try on another worker node settles most cases. 0 turns this off.
    htcondor_auto_rerun: int = 1

    def __post_init__(self):
        # Normalize inputs for easier checking
        if self.scheduler is not None:
            self.scheduler = self.scheduler.lower()
        if self.container is not None:
            self.container = self.container.lower()

        # Get the proper location of apptainer/singularity containers
        if self.container in ["apptainer", "singularity"] and not self.sif_location:
            # Dynamically resolve the path relative to this file
            # __file__       == base_git_repo/yarp/util/input.py
            # .resolve()     == converts to absolute path resolving any symlinks
            # .parents[0]    == base_git_repo/yarp/util
            # .parents[1]    == base_git_repo/yarp
            # .parents[2]    == base_git_repo
            base_repo_path = Path(__file__).resolve().parents[2]
            
            self.sif_location = str(base_repo_path / "containers")

        # Sanity Checks
        if self.scheduler not in ["local", "sge", "slurm", "htcondor"]:
            raise ValueError(f"Invalid 'scheduler' entered: '{self.scheduler}'. Valid options are 'local', 'sge', 'slurm', and 'htcondor'")
        if self.container not in ["apptainer", "docker", 'singularity']:
            raise ValueError(f"Invalid 'container' entered: '{self.container}'. Valid options are 'apptainer', 'singularity', and 'docker'")
        if self.scheduler in ["sge", "slurm"] and not self.queue:
            raise ValueError(f"Sanity Check Failed: A 'queue' must be specified when using the '{self.scheduler}' scheduler.")

        if not isinstance(self.max_active_jobs, int):
            raise ValueError("Please provide an integer value to 'max_active_jobs'")
        if self.sif_location and not isinstance(self.sif_location, str):
            raise ValueError("Please provide a valid string value to 'sif_location'")
        if self.module_container and not isinstance(self.module_container, str):
            raise ValueError("Please provide a valid string value to 'module_container'")
        if not isinstance(self.local_scratch_dir, str) or not self.local_scratch_dir.strip():
            raise ValueError("Please provide a valid string value to 'local_scratch_dir'")

        # HTCondor starts the job inside the image itself, and it can only do
        # that with a .sif file, so there is no Docker route.
        if self.scheduler == "htcondor" and self.container == "docker":
            raise ValueError("The 'htcondor' scheduler runs each job inside a .sif image; set 'container' to 'apptainer' or 'singularity'.")
        if self.htcondor_image_map is not None and not isinstance(self.htcondor_image_map, str):
            raise ValueError("Please provide a valid string value to 'htcondor_image_map'")
        if self.htcondor_handoff_dir is not None and (not isinstance(self.htcondor_handoff_dir, str)
                                                      or not self.htcondor_handoff_dir.strip()):
            raise ValueError("Please provide a valid string value to 'htcondor_handoff_dir'")
        if self.htcondor_handoff_dir and self.scheduler != "htcondor":
            raise ValueError("'htcondor_handoff_dir' only applies to the 'htcondor' scheduler.")
        if not isinstance(self.htcondor_image_prefix, str):
            raise ValueError("Please provide a valid string value to 'htcondor_image_prefix'")
        if not isinstance(self.htcondor_request_disk, str) or not self.htcondor_request_disk.strip():
            raise ValueError("Please provide a valid string value to 'htcondor_request_disk' (e.g. '4 GB')")
        if isinstance(self.htcondor_auto_rerun, bool) or not isinstance(self.htcondor_auto_rerun, int) \
                or self.htcondor_auto_rerun < 0:
            raise ValueError("Please provide a whole number, 0 or more, to 'htcondor_auto_rerun'")
        if (not isinstance(self.htcondor_extra_lines, list)
                or not all(isinstance(line, str) for line in self.htcondor_extra_lines)):
            raise ValueError("Please provide a list of strings to 'htcondor_extra_lines'")

@dataclass
class PropertyFilterConfig:
    type: str
    source: str
    threshold: float

    def __post_init__(self):
        if self.type not in ['barrier', 'reverse_barrier']:
            raise ValueError(f"Invalid property selected: '{self.type}'. Valid options are 'barrier', 'reverse_barrier'")

@dataclass
class ProductBlindersConfig:
    target_product: str = None
    distance_metric: str = "soergel"
    mode: str = "beam"
    n_nodes: int = 1
    tie_window: float = 0.0

    def __post_init__(self):
        if not self.target_product:
            raise ValueError("If using product blinders, you must provide a 'target_product'!!!")
        
        try:
            target = yarpecule(self.target_product)
            target.get_inchi()
            target.get_smiles()
            self.target_product = target
        except TypeError as e:
            raise ValueError(f"Invalid entry for 'target_product': {e}")

@dataclass
class PreEnumFilters:
    separate_prods: bool = False
    property_filter: Optional[PropertyFilterConfig] = None
    product_blinders: Optional[ProductBlindersConfig] = None

@dataclass
class PostEnumFilters:
    lewis_score: float = 0.0
    formal_charge: float = 2.0
    ring_filter: bool = False

@dataclass
class EnumerationConfig:
    ON: bool = False
    mode: str = "concerted"
    n_break: int = 2
    n_form: int = 2
    exhaustive: bool = False  # concerted only: enumerate off every kept BEM (see bnfn)
    pre_enum_filters: PreEnumFilters = field(default_factory=PreEnumFilters)
    post_enum_filters: PostEnumFilters = field(default_factory=PostEnumFilters)
    react_atoms: List[set] = field(default_factory=list)

    def __post_init__(self):
        # Clean up reactive atoms input for uniqueness
        react_atoms_processed = []
        if self.react_atoms:
            react_atoms_processed = [set(self.react_atoms)]
            self.react_atoms = react_atoms_processed

        # Sanity checks
        if self.mode not in ["concerted", "sequential"]:
            raise ValueError(f"Invalid enumeration 'mode' entered: '{self.mode}'. Valid options are 'concerted' and 'sequential'")
        if not isinstance(self.n_break, int):
            raise ValueError("Please provide an integer value to 'n_break'")
        if not isinstance(self.n_form, int):
            raise ValueError("Please provide an integer value to 'n_form'")
        if not isinstance(self.exhaustive, bool):
            raise ValueError("Please provide a boolean value (true/false) to 'exhaustive'")
        if self.exhaustive and self.mode != "concerted":
            raise ValueError(f"'exhaustive' is only available for concerted enumeration, not '{self.mode}'! Set 'mode: concerted' or remove 'exhaustive'")
        # TO-DO: Put in sanity checks related to reactive atoms!

        # User warnings
        if self.mode == 'concerted' and self.n_break != self.n_form:
            print(f"WARNING! Concerted enumeration requires n_break = n_form! Setting n_break = n_form = {self.n_break}")
            self.n_form = self.n_break

@dataclass
class GeomSourceConfig:
    label: str
    lot: str
    software: str

    def __post_init__(self):
        if not self.label or not isinstance(self.label, str):
            raise ValueError("initial_geom source must include a non-empty 'label'")
        if not self.lot or not isinstance(self.lot, str):
            raise ValueError("initial_geom source must include a non-empty 'lot'")
        if not self.software or not isinstance(self.software, str):
            raise ValueError("initial_geom source must include a non-empty 'software'")

@dataclass
class InitialGeomConfig:
    reactant: GeomSourceConfig
    product: GeomSourceConfig
    transition_state: GeomSourceConfig

    def __post_init__(self):
        if self.reactant.label not in ['conf_gen', 'rp_opt']:
            raise ValueError(f"Invalid 'label' for initial_geom.reactant: '{self.reactant.label}'; valid options are 'conf_gen', 'rp_opt'")
        if self.product.label not in ['conf_gen', 'rp_opt']:
            raise ValueError(f"Invalid 'label' for initial_geom.product: '{self.product.label}'; valid options are 'conf_gen', 'rp_opt'")
        if self.transition_state.label not in ['ts_guess', 'ts_opt']:
            raise ValueError(f"Invalid 'label' for initial_geom.transition_state: '{self.transition_state.label}'; valid options are 'ts_guess', 'ts_opt'")

@dataclass
class MLPropConfig:
    """Holds settings for global ML reaction property predictions."""
    # Defaulted to None (rather than being a required positional) so that an
    # omitted 'model' reaches the __post_init__ check below and reports a
    # readable message, the same way every other config block here does.
    model: str = None

    n_cpus: int = 8
    mem_per_cpu: int = 1000
    max_runtime: str = "01:00:00"
    use_local_scratch: bool = False
    # Name of the job_manager profile this block's jobs run under; None = the default job manager.
    run_on: Optional[str] = None

    def __post_init__(self):
        if not self.model:
            raise ValueError("Missing required key! Please provide 'model' when using ml_rxn_prop method!")
        if self.model not in ['egat_rgd1']:
            raise ValueError(f"Invalid 'model' provided: '{self.model}' Currently, only valid option is 'egat_rdg1'")
        if not isinstance(self.n_cpus, int):
            raise ValueError("Please provide an integer value to ml_rxn_prop -> 'n_cpus'")
        if self.n_cpus < 8:
            raise ValueError(f"EGAT requires 8 CPUs in order to run safely! Number selected: {self.n_cpus}")
        if not isinstance(self.mem_per_cpu, int):
            raise ValueError("Please provide an integer value (in MB) to ml_rxn_prop -> 'mem_per_cpu'")
        if not is_valid_time_format(self.max_runtime):
            raise ValueError("Please provide ml_rxn_prop -> 'max_runtime' time in HH:MM:SS!")
        if not isinstance(self.use_local_scratch, bool):
            raise ValueError("Please provide a boolean value (true/false) to ml_rxn_prop -> 'use_local_scratch'")

@dataclass
class ConformerConfig:
    """Holds settings specific to generating a reactant/product conformers"""
    software: str = None
    lot: str = None
    charge: int = None
    n_unpaired_electrons: int = None
    # Auto3D only (required there): spin multiplicity of the whole state, passed
    # to the neural-network potential; the other QM stages take theirs the same way.
    multiplicity: Optional[int] = None
    energy_window: float = 6.0
    solvent: Optional[Dict[str, str]] = None

    # RDKit and Auto3D: EmbedMultipleConfs settings. Defaults are classy_yarp's.
    n_conf: int = 50
    prune_rms_thresh: float = 0.1

    n_cpus: int = 1
    mem_per_cpu: int = 4000
    max_runtime: str = "01:00:00"
    use_local_scratch: bool = False
    # Name of the job_manager profile this block's jobs run under; None = the default job manager.
    run_on: Optional[str] = None
    seed: Optional[int] = 42

    def __post_init__(self):
        if self.charge == None:
            raise ValueError("Missing required key! Please provide 'charge' in conf_gen block!")
        if not self.software:
            raise ValueError("Missing required key! Please provide 'software' in conf_gen block!")
        if self.software not in ['crest', 'rdkit', 'auto3d']:
            raise ValueError(f"Invalid 'software' provided: '{self.software}' Valid options: 'crest', 'rdkit', 'auto3d'")
        if self.software == 'crest' and self.lot not in ['gfn2', 'gfn1', 'gfnff', 'gfn2//gfnff']:
            raise ValueError(f"Invalid 'lot' for CREST software! Valid options: 'gfn2', 'gfn1', 'gfnff', 'gfn2//gfnff'")
        if self.software == 'crest' and self.n_unpaired_electrons == None:
            raise ValueError(f"Missing required key! 'n_unpaired_electrons' field is required for conf_gen with CREST!")
        if self.software == 'rdkit' and self.lot not in ['uff', 'mmff94']:
            raise ValueError(f"Invalid 'lot' for RDKit software! Valid options: 'uff', 'mmff94'")
        if self.software == 'auto3d':
            self._check_auto3d()
        if not isinstance(self.n_conf, int) or self.n_conf < 1:
            raise ValueError("Please provide a positive integer value to conf_gen: 'n_conf'")
        if not isinstance(self.prune_rms_thresh, float):
            raise ValueError("Please provide a float value to conf_gen: 'prune_rms_thresh'")

        if not isinstance(self.charge, int):
            raise ValueError("Please provide an integer value to conf_gen: 'charge'")
        if self.n_unpaired_electrons != None and not isinstance(self.n_unpaired_electrons, int):
            raise ValueError("Please provide an integer value to conf_gen: 'n_unpaired_electrons'")
        if not isinstance(self.energy_window, float):
            raise ValueError("Please provide a float value to conf_gen: 'energy_window'")
        if not isinstance(self.n_cpus, int):
            raise ValueError("Please provide an integer value to conf_gen: 'n_cpus'")
        if not isinstance(self.mem_per_cpu, int):
            raise ValueError("Please provide an integer value (in MB) to conf_gen: 'mem_per_cpu'")
        if not is_valid_time_format(self.max_runtime):
            raise ValueError("Please provide conf_gen: 'max_runtime' time in HH:MM:SS!")
        if not isinstance(self.use_local_scratch, bool):
            raise ValueError("Please provide a boolean value (true/false) to conf_gen: 'use_local_scratch'")

    def _check_auto3d(self):
        """
        Auto3D settings, including what each potential can model.

        These are the checks the config alone can answer; which elements a
        state contains is only known once the species are read.
        - ANI-2x is trained on neutral molecules only.
        - Only the spin-aware AIMNet2 (aimnet2-nse) can model an open-shell
          state. ANI-2x refuses one; the default AIMNet2 runs it as closed-shell
          with only a warning, which would silently give wrong conformers
          (measured with Auto3D 3.2.2).
        """
        if self.lot not in ['aimnet2', 'aimnet2-nse', 'ani2x']:
            raise ValueError("Invalid 'lot' for Auto3D software! Valid options: 'aimnet2', 'aimnet2-nse', 'ani2x'")
        if self.multiplicity is None:
            raise ValueError("Missing required key! 'multiplicity' field is required for conf_gen with Auto3D!")
        if not isinstance(self.multiplicity, int) or self.multiplicity < 1:
            raise ValueError("Please provide a positive integer value to conf_gen: 'multiplicity'")
        if self.multiplicity > 1 and self.lot != 'aimnet2-nse':
            raise ValueError(
                f"conf_gen multiplicity {self.multiplicity} is open-shell, which only the spin-aware "
                f"AIMNet2 can model: set conf_gen 'lot: aimnet2-nse' (got '{self.lot}')."
            )
        if self.lot == 'ani2x' and self.charge != 0:
            raise ValueError(
                f"ANI-2x is trained on neutral molecules only, but conf_gen charge is {self.charge}: "
                "use 'lot: aimnet2' (or 'aimnet2-nse') for charged states."
            )


@dataclass
class TSGuessConfig:
    """Holds settings specific to generating transition state guesses via GSM"""
    software: str = None
    gsm_lot: str = None
    # xtb SCC accuracy (--acc; lower is tighter), Pysisyphus only. Unset: 0.01
    # for g-xTB, xtb's 1.0 for GFN2 (PYSIS_DEFAULT_ACC in reaction/external/pysis.py).
    acc: Optional[float] = None
    charge: int = None
    multiplicity: int = None
    n_conf: int = 1
    max_gsm_nodes: int = 30
    bias_lot: str = "uff"
    joint_opt: str = "dual"
    # Conformer pair selection for GSM (select_pairs.py). "intended": up to
    # n_conf pairs whose RF probability is >= pair_threshold; if there are
    # none, the reaction is discarded. "top_n": the n_conf highest-scoring
    # pairs, whatever their probability (pair_threshold must not be given).
    # pair_threshold defaults to 0.5 for "intended"; None means "not given".
    pair_selection: str = "intended"
    pair_threshold: float = None

    n_cpus: int = 1
    mem_per_cpu: int = 4000
    max_runtime: str = "01:00:00"
    use_local_scratch: bool = False
    # Name of the job_manager profile this block's jobs run under; None = the default job manager.
    run_on: Optional[str] = None
    # Leave a failed run's files in place instead of cleaning them up. Only
    # tasks with several runs clean up after a partial failure; a task that
    # fails outright is never cleaned up.
    keep_crash_logs: bool = False

    def __post_init__(self):
        if self.charge == None:
            raise ValueError("Missing required key! Please provide 'charge' in ts_guess block!")
        if self.multiplicity == None:
            raise ValueError("Missing required key! Please provide 'multiplicity' in ts_guess block!")
        if not self.software:
            raise ValueError("Missing required key! Please provide 'software' in ts_guess block!")
        if self.software not in ['pysisyphus']:
            raise ValueError(f"Invalid 'software' provided: '{self.software}' Currently, only option is 'pysisyphus'")
        if self.software == 'pysisyphus' and self.gsm_lot not in ['xtb', 'gxtb']:
            raise ValueError(f"Invalid 'lot' for Pysisyphus software! Valid options: 'xtb', 'gxtb'")
        check_xtb_acc(self.acc, self.software, 'ts_guess')

        if self.bias_lot not in ['uff', 'Ghemical', 'MMFF94']:
            raise ValueError(f"Invalid force field selected for 'bias_lot': '{self.bias_lot}' Valid options are: 'uff', 'Ghemical', 'MMFF94'")
        if self.joint_opt not in ['dual', 'r_only', 'p_only', 'off']:
            raise ValueError(f"Invalid 'joint_opt' entry: '{self.joint_opt}' Valid options are: 'dual', 'r_only', 'p_only', 'off'")
        if self.pair_selection not in ['intended', 'top_n']:
            raise ValueError(f"Invalid 'pair_selection' entry: '{self.pair_selection}' Valid options are: 'intended', 'top_n'")
        if self.pair_selection == 'top_n' and self.pair_threshold is not None:
            raise ValueError("ts_guess: 'pair_threshold' is only used with pair_selection 'intended'; "
                             "remove it, or set pair_selection: intended")
        if self.pair_selection == 'intended':
            if self.pair_threshold is None:
                self.pair_threshold = 0.5
            if isinstance(self.pair_threshold, bool) or not isinstance(self.pair_threshold, (int, float)) \
                    or not 0 <= self.pair_threshold <= 1:
                raise ValueError("Please provide a number between 0 and 1 to ts_guess: 'pair_threshold'")

        if not isinstance(self.n_conf, int):
            raise ValueError("Please provide an integer value to ts_guess: 'n_conf'")
        if not isinstance(self.max_gsm_nodes, int):
            raise ValueError("Please provide an integer value to ts_guess: 'max_gsm_nodes'")
        if not isinstance(self.n_cpus, int):
            raise ValueError("Please provide an integer value to ts_guess: 'n_cpus'")
        if not isinstance(self.mem_per_cpu, int):
            raise ValueError("Please provide an integer value (in MB) to ts_guess: 'mem_per_cpu'")
        if not is_valid_time_format(self.max_runtime):
            raise ValueError("Please provide ts_guess: 'max_runtime' time in HH:MM:SS!")
        if not isinstance(self.use_local_scratch, bool):
            raise ValueError("Please provide a boolean value (true/false) to ts_guess: 'use_local_scratch'")
        if not isinstance(self.keep_crash_logs, bool):
            raise ValueError("Please provide a boolean value (true/false) to ts_guess: 'keep_crash_logs'")


@dataclass
class PreOptConfig:
    """
    Holds settings for the xTB pre-optimization that runs ahead of conformer
    generation.

    Sub-block of `init_rxn_path`. An absent block means "run with these
    defaults" -- the pre-optimization is not optional, so there is deliberately
    no switch to turn it off.

    Unlike `RPOptConfig` there is no `initial_geom`: the reactant leg always
    starts from the yarpecule's own geometry, and the product leg always starts
    from the UFF patch of the relaxed reactant, so there is nothing to choose.
    """
    software: str = "pysisyphus"
    lot: str = "xtb"
    # xtb SCC accuracy (--acc; lower is tighter), Pysisyphus only. Unset: 0.01
    # for g-xTB, xtb's 1.0 for GFN2 (PYSIS_DEFAULT_ACC in reaction/external/pysis.py).
    acc: Optional[float] = None
    charge: int = 0
    multiplicity: int = 1
    # 'rfo' cannot optimize a free diatomic -- a linear fragment gives a 7th
    # small Hessian eigenvalue and trips a pysisyphus assertion. Products
    # shedding H2 or O2 are common enough that lbfgs has to be the default.
    opt_type: str = "lbfgs"
    max_cycles: int = 300
    bias_lot: str = "uff"

    n_cpus: int = 1
    mem_per_cpu: int = 4000
    max_runtime: str = "01:00:00"
    use_local_scratch: bool = False
    # Name of the job_manager profile this block's jobs run under; None = the default job manager.
    run_on: Optional[str] = None

    def __post_init__(self):
        if self.software not in ['pysisyphus']:
            raise ValueError(f"Invalid pre_opt.'software' provided: '{self.software}'; valid option: 'pysisyphus'")
        if self.software == 'pysisyphus' and self.lot not in ['xtb', 'gxtb']:
            raise ValueError(f"Invalid pre_opt.'lot' for Pysisyphus software! Valid options: 'xtb', 'gxtb'")
        check_xtb_acc(self.acc, self.software, 'pre_opt')
        if self.opt_type not in ['lbfgs', 'rfo']:
            raise ValueError(f"Invalid pre_opt.'opt_type': '{self.opt_type}'. Valid options are 'lbfgs', 'rfo'")
        if self.bias_lot not in ['uff', 'Ghemical', 'MMFF94']:
            raise ValueError(f"Invalid force field selected for pre_opt.'bias_lot': '{self.bias_lot}' Valid options are: 'uff', 'Ghemical', 'MMFF94'")

        if not isinstance(self.charge, int):
            raise ValueError("Please provide an integer value to pre_opt: 'charge'")
        if not isinstance(self.multiplicity, int):
            raise ValueError("Please provide an integer value to pre_opt: 'multiplicity'")
        if not isinstance(self.max_cycles, int):
            raise ValueError("Please provide an integer value to pre_opt: 'max_cycles'")
        if not isinstance(self.n_cpus, int):
            raise ValueError("Please provide an integer value to pre_opt: 'n_cpus'")
        if not isinstance(self.mem_per_cpu, int):
            raise ValueError("Please provide an integer value (in MB) to pre_opt: 'mem_per_cpu'")
        if not is_valid_time_format(self.max_runtime):
            raise ValueError("Please provide pre_opt: 'max_runtime' time in HH:MM:SS!")
        if not isinstance(self.use_local_scratch, bool):
            raise ValueError("Please provide a boolean value (true/false) to pre_opt: 'use_local_scratch'")


@dataclass
class RPOptConfig:
    """Holds settings specific to optimizing reactant/product conformers"""
    software: str = None
    lot: str = None
    # xtb SCC accuracy (--acc; lower is tighter), Pysisyphus only. Unset: 0.01
    # for g-xTB, xtb's 1.0 for GFN2 (PYSIS_DEFAULT_ACC in reaction/external/pysis.py).
    acc: Optional[float] = None
    charge: int = None
    multiplicity: int = None
    # Exact Hessian every N opt cycles. Unset, pysisyphus uses 3 and ORCA none:
    # ORCA then uses its model Hessian, with one exact Hessian from Freq at the
    # end (the ts_handoff E3 benchmark: same minima in about half the time).
    hessian_recalc: Optional[int] = None
    max_cycles: int = 300
    # Was hardcoded to 'rfo' in the pysisyphus input writer. Exposed so the
    # refine stage can also escape the free-diatomic problem; default unchanged.
    opt_type: str = "rfo"
    initial_geom: Optional[InitialGeomConfig] = None
    # ERM: To-do -> put in convergence threshold and solvent options?

    n_cpus: int = 1
    mem_per_cpu: int = 4000
    max_runtime: str = "01:00:00"
    use_local_scratch: bool = False
    # Name of the job_manager profile this block's jobs run under; None = the default job manager.
    run_on: Optional[str] = None

    def __post_init__(self):
        if self.charge == None:
            raise ValueError("Missing required key! Please provide 'charge' in rp_opt block!")
        if self.multiplicity == None:
            raise ValueError("Missing required key! Please provide 'multiplicity' in rp_opt block!")
        if self.software not in ['pysisyphus', 'orca']:
            raise ValueError(f"Invalid rp_opt.'software' provided: '{self.software}'; valid options: 'pysisyphus', 'orca'")
        if self.software == 'pysisyphus' and self.lot not in ['xtb', 'gxtb']:
            raise ValueError(f"Invalid rp_opt.'lot' for Pysisyphus software! Valid options: 'xtb', 'gxtb'")
        check_xtb_acc(self.acc, self.software, 'rp_opt')
        # ERM: To-do -> add a valid input check function for ORCA keyword block?
        if self.opt_type not in ['rfo', 'lbfgs']:
            raise ValueError(f"Invalid rp_opt.'opt_type': '{self.opt_type}'. Valid options are 'rfo', 'lbfgs'")

        if self.hessian_recalc is None and self.software == 'pysisyphus':
            self.hessian_recalc = 3
        if self.hessian_recalc is not None and not isinstance(self.hessian_recalc, int):
            raise ValueError("Please provide an integer value to rp_opt: 'hessian_recalc'")
        if not isinstance(self.max_cycles, int):
            raise ValueError("Please provide an integer value to rp_opt: 'max_cycles'")
        if not isinstance(self.n_cpus, int):
            raise ValueError("Please provide an integer value to rp_opt: 'n_cpus'")
        if not isinstance(self.mem_per_cpu, int):
            raise ValueError("Please provide an integer value (in MB) to rp_opt: 'mem_per_cpu'")
        if not is_valid_time_format(self.max_runtime):
            raise ValueError("Please provide rp_opt: 'max_runtime' time in HH:MM:SS!")
        if not isinstance(self.use_local_scratch, bool):
            raise ValueError("Please provide a boolean value (true/false) to rp_opt: 'use_local_scratch'")


@dataclass
class TSOptConfig:
    """Holds settings specific to optimizing transition state conformers"""
    software: str = None
    lot: str = None
    # xtb SCC accuracy (--acc; lower is tighter), Pysisyphus only. Unset: 0.01
    # for g-xTB, xtb's 1.0 for GFN2 (PYSIS_DEFAULT_ACC in reaction/external/pysis.py).
    acc: Optional[float] = None
    charge: int = None
    multiplicity: int = None
    hessian_recalc: int = 3
    max_cycles: int = 300
    conv_thresh: str = 'gau' # ERM: only used for xTB right now...
    # A TS counts as valid only if exactly one of its modes is below
    # -min_imag_freq (cm^-1); smaller imaginary modes are ignored as noise.
    # Picks the source level's TSs that this TS opt starts from. The default,
    # 0.01, keeps the old behavior.
    min_imag_freq: float = 0.01
    initial_geom: Optional[InitialGeomConfig] = None

    n_cpus: int = 1
    mem_per_cpu: int = 4000
    max_runtime: str = "01:00:00"
    use_local_scratch: bool = False
    # Name of the job_manager profile this block's jobs run under; None = the default job manager.
    run_on: Optional[str] = None
    # Leave a failed run's files in place instead of cleaning them up. Only
    # tasks with several runs clean up after a partial failure; a task that
    # fails outright is never cleaned up.
    keep_crash_logs: bool = False

    def __post_init__(self):
        if self.charge == None:
            raise ValueError("Missing required key! Please provide 'charge' in ts_opt block!")
        if self.multiplicity == None:
            raise ValueError("Missing required key! Please provide 'multiplicity' in ts_opt block!")
        if self.software not in ['pysisyphus', 'orca']:
            raise ValueError(f"Invalid ts_opt.'software' provided: '{self.software}'; valid options: 'pysisyphus', 'orca'")
        if self.software == 'pysisyphus' and self.lot not in ['xtb', 'gxtb']:
            raise ValueError(f"Invalid ts_opt.'lot' for Pysisyphus software! Valid options: 'xtb', 'gxtb'")
        check_xtb_acc(self.acc, self.software, 'ts_opt')
        # ERM: To-do -> add a valid input check function for ORCA keyword block?
        # ERM: To-do -> look up valid inputs for conv_thresh in xtb!

        if not isinstance(self.hessian_recalc, int):
            raise ValueError("Please provide an integer value to ts_opt: 'hessian_recalc'")
        if not isinstance(self.max_cycles, int):
            raise ValueError("Please provide an integer value to ts_opt: 'max_cycles'")
        if isinstance(self.min_imag_freq, bool) or not isinstance(self.min_imag_freq, (int, float)) \
                or self.min_imag_freq <= 0:
            raise ValueError("Please provide a positive number (cm^-1) to ts_opt: 'min_imag_freq'")
        if not isinstance(self.n_cpus, int):
            raise ValueError("Please provide an integer value to ts_opt: 'n_cpus'")
        if not isinstance(self.mem_per_cpu, int):
            raise ValueError("Please provide an integer value (in MB) to ts_opt: 'mem_per_cpu'")
        if not is_valid_time_format(self.max_runtime):
            raise ValueError("Please provide ts_opt: 'max_runtime' time in HH:MM:SS!")
        if not isinstance(self.use_local_scratch, bool):
            raise ValueError("Please provide a boolean value (true/false) to ts_opt: 'use_local_scratch'")
        if not isinstance(self.keep_crash_logs, bool):
            raise ValueError("Please provide a boolean value (true/false) to ts_opt: 'keep_crash_logs'")


@dataclass
class IRCValConfig:
    """Holds settings specific to validating transition states with IRC"""
    software: str = None
    lot: str = None
    # xtb SCC accuracy (--acc; lower is tighter), Pysisyphus only. Unset: 0.01
    # for g-xTB, xtb's 1.0 for GFN2 (PYSIS_DEFAULT_ACC in reaction/external/pysis.py).
    acc: Optional[float] = None
    charge: int = None
    multiplicity: int = None
    max_cycles: int = 300
    conv_thresh: str = 'gau' # ERM: only used for xTB right now...
    # A TS counts as valid only if exactly one of its modes is below
    # -min_imag_freq (cm^-1); smaller imaginary modes are ignored as noise.
    # Picks the TSs this IRC validates. The default, 0.01, keeps the old
    # behavior.
    min_imag_freq: float = 0.01
    # Route reactions whose IRC outcome is anything but intended/inverse_intended
    # to failed_rxns. Off by default: xTB IRC labels are poor predictors of DFT
    # IRC outcomes, so an unintended label is not a reason to drop a reaction.
    divert_unintended: bool = False

    n_cpus: int = 1
    mem_per_cpu: int = 4000
    max_runtime: str = "01:00:00"
    use_local_scratch: bool = False
    # Name of the job_manager profile this block's jobs run under; None = the default job manager.
    run_on: Optional[str] = None
    # Leave a failed run's files in place instead of cleaning them up. Only
    # tasks with several runs clean up after a partial failure; a task that
    # fails outright is never cleaned up.
    keep_crash_logs: bool = False

    def __post_init__(self):
        if self.charge == None:
            raise ValueError("Missing required key! Please provide 'charge' in irc_val block!")
        if not isinstance(self.divert_unintended, bool):
            raise ValueError("Please provide a boolean value (true/false) to irc_val: 'divert_unintended'")
        if self.multiplicity == None:
            raise ValueError("Missing required key! Please provide 'multiplicity' in irc_val block!")
        if self.software not in ['pysisyphus', 'orca']:
            raise ValueError(f"Invalid irc_val.'software' provided: '{self.software}'; valid options: 'pysisyphus', 'orca'")
        if self.software == 'pysisyphus' and self.lot not in ['xtb', 'gxtb']:
            raise ValueError(f"Invalid irc_val.'lot' for Pysisyphus software! Valid options: 'xtb', 'gxtb'")
        check_xtb_acc(self.acc, self.software, 'irc_val')
        # ERM: To-do -> add a valid input check function for ORCA keyword block?
        # ERM: To-do -> look up valid inputs for conv_thresh in xtb!

        if not isinstance(self.max_cycles, int):
            raise ValueError("Please provide an integer value to irc_val: 'max_cycles'")
        if isinstance(self.min_imag_freq, bool) or not isinstance(self.min_imag_freq, (int, float)) \
                or self.min_imag_freq <= 0:
            raise ValueError("Please provide a positive number (cm^-1) to irc_val: 'min_imag_freq'")
        if not isinstance(self.n_cpus, int):
            raise ValueError("Please provide an integer value to irc_val: 'n_cpus'")
        if not isinstance(self.mem_per_cpu, int):
            raise ValueError("Please provide an integer value (in MB) to irc_val: 'mem_per_cpu'")
        if not is_valid_time_format(self.max_runtime):
            raise ValueError("Please provide irc_val: 'max_runtime' time in HH:MM:SS!")
        if not isinstance(self.use_local_scratch, bool):
            raise ValueError("Please provide a boolean value (true/false) to irc_val: 'use_local_scratch'")
        if not isinstance(self.keep_crash_logs, bool):
            raise ValueError("Please provide a boolean value (true/false) to irc_val: 'keep_crash_logs'")