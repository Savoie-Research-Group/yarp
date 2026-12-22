"""
Definition of input object class
"""
import difflib
import os
import re

from dataclasses import asdict, dataclass, field
from pprint import pformat
from typing import List, Dict, Any

from yarp.util.config import InitalStructConfig, JobManagerConfig, EnumerationConfig, PreEnumFilters, PropertyFilterConfig, ProductBlindersConfig, PostEnumFilters, MLPropConfig, ConformerConfig, PreOptConfig, RPOptConfig, TSOptConfig, TSGuessConfig, IRCValConfig, InitialGeomConfig, GeomSourceConfig

def has_atom_maps(smiles: str) -> bool:
    """
    Checks if a SMILES string contains atom mapping.

    Atom maps are formatted as a colon followed by numbers inside 
    square brackets, for example: [C:1] or [O:12].

    Parameters:
    smiles (str): The SMILES string to check.

    Returns:
    bool: True if atom maps are found, False otherwise.
    """
    # Regex breakdown:
    # \[     -> matches the opening square bracket
    # [^\]]+ -> matches one or more characters that are NOT a closing bracket (the element/isotopes)
    # :      -> matches the literal colon used for mapping
    # \d+    -> matches one or more digits (the map number)
    # \]     -> matches the closing square bracket
    atom_map_pattern = r'\[[^\]]+:\d+\]'

    return bool(re.search(atom_map_pattern, smiles))

# Keys a user may write directly under `initialize:`. This block is read with
# .get() rather than unpacked into a dataclass, so there is no field list to
# derive the allowed set from.
INITIALIZE_KEYS = frozenset({
    "output",
    "status",
    "verbose",
    "initial_structure",
    "job_manager",
    "enumeration",
})

# Keys a user may write directly in a stage body, per `method`. `ml_rxn_prop`
# carries its settings flat in the stage body; the other two methods nest
# theirs inside sub-blocks, each of which is validated against its own
# dataclass.
STAGE_KEYS_BY_METHOD = {
    "ml_rxn_prop": frozenset({"method"} | set(MLPropConfig.__dataclass_fields__)),
    "init_rxn_path": frozenset({
        "method", "pre_characterize_filters", "pre_opt", "conf_gen", "ts_guess",
    }),
    "refine_rxn_path": frozenset({
        "method", "initial_geom", "rp_opt", "ts_opt", "irc_val",
    }),
}

@dataclass
class TaskDef:
    """A specific executable step within a stage and its execution prerequisites."""
    task_id: str             # Unique identifier (e.g., 'll_path.ts_guess')
    task_type: str           # The YARP functional type (e.g., 'ts_guess', 'reactant_conformer')
    parent_stage: str        # The arbitrary user-defined stage name (e.g., 'll_path')
    depends_on: List[str]    # List of prerequisite task_ids that must complete first
    config: Any              # The specific dataclass configuration for this task
    requires_data: List[str] = field(default_factory=list) # e.g., ["ts_guess"]
    provides_data: List[str] = field(default_factory=list) # e.g., ["ts_guess", "ts_opt"]

@dataclass
class StageConfig:
    name: str
    method: str
    tasks: Dict[str, TaskDef] = field(default_factory=dict)

# --- MAIN PARSER CLASS ---
# This class handles the messy logic of converting the YAML dict 
# into the clean config objects above.

class InputParser:
    """
    Parses the raw input dictionary and organizes settings into specific Config objects.
    """
    def __init__(self, file_dict: dict):
        # ---------------------------------------------------------
        # 1. Parse Initialize Node
        # ---------------------------------------------------------
        # Normalize keys before parsing so all downstream code can assume underscores.
        file_dict = self._normalize_keys(file_dict)

        initnode = file_dict.get('initialize', None)
        if not initnode:
            raise RuntimeError("Hey bro beans, I need some molecules or reactions to work with. "
                                "Missing `initialize` node in YAML file.")

        # This block is read key-by-key with .get() below, so an unrecognized
        # key would otherwise be dropped without a word -- and `outpt:` silently
        # redirecting your reactions to the default YARP_RXNS.pkl is exactly the
        # kind of thing you only notice after the run.
        self._reject_unknown(initnode, INITIALIZE_KEYS, "initialize")

        # Control of output generation
        self.out_file = initnode.get("output", "YARP_RXNS.pkl")
        if os.path.splitext(self.out_file)[1].lower() != '.pkl':
            raise ValueError(f"'output' must be a .pkl file, got: '{self.out_file}'")

        self.status_file = initnode.get("status", "STATUS.json")
        if os.path.splitext(self.status_file)[1].lower() != '.json':
            raise ValueError(f"'status' must be a .json file, got: '{self.status_file}'")

        self.verbose = initnode.get("verbose", False) # bool, initialize_yarp only
        if self.verbose not in [True, False]:
            raise ValueError(f"Acceptable inputs for 'verbose' are 'True' or 'False', got: '{self.verbose}'")

        # Reading in intial structure controls
        init_struct_node = initnode.get("initial_structure", {})
        self.init_struct = self._parse_init_struct(init_struct_node)

        # Job manager configuration
        if "job_manager" not in initnode:
            raise ValueError("Missing required block! 'job_manager' must be provided!")
        jm_node = initnode.get("job_manager", {})
        self.job_manager, self.job_profiles = self._parse_job_manager(jm_node)

        # Enumeration configs
        enum_node = initnode.get("enumeration", {})
        if enum_node != {}:
            enum_node['ON'] = True
        self.enum = self._parse_enum_config(enum_node)

        if self.init_struct.mode == 'species' and not self.enum.ON:
            raise ValueError("Invalid input configuration! Enumeration must be turned on if starting from a 'species' rather than a 'reaction'!")

        if self.enum.react_atoms != [] and self.init_struct.mode =='species' and self.init_struct.type == 'smiles' and not has_atom_maps(self.init_struct.source):
            raise ValueError("Invalid input configuration! Reactive atoms require user to provide atom mapped SMILES!")

        pre_enum_filters_provided = "pre_enum_filters" in enum_node
        if self.init_struct.mode == 'species' and pre_enum_filters_provided:
            print(f"WARNING: When starting from single species, all 'pre_enum_filters' are non-applicable!")

        # ---------------------------------------------------------
        # 2. Process Stages Node(s)
        # ---------------------------------------------------------
        self.stage_names = [
            self._normalize_key(name)
            for name in file_dict.get('stages', [])
        ]
        self.stage_configs: Dict[str, StageConfig] = {}

        # A global, flat dictionary of all executable tasks across all stages.
        # This acts as the master "To-Do List" template for any reaction.
        self.pipeline_tasks: Dict[str, TaskDef] = {}
        self.global_tasks: Dict[str, TaskDef] = {}

        # Track the global ML task ID across stages
        # Also track requested pre-processing filters before a given stage
        self.ml_task_id = None
        self.stage_filters = {}

        # A running ledger of what data will be generated by the pipeline, 
        # and which task_id provides it.
        promised_data = {}

        for name in self.stage_names:
            stage_data = file_dict.get(name, {})
            stage_config = self._parse_stage(name, stage_data)
            self.stage_configs[name] = stage_config

            for task_id, task_def in stage_config.tasks.items():
                # DYNAMIC LINKING: Check if this task requires data promised by an earlier task
                for req in task_def.requires_data:
                    if req in promised_data:
                        # Add the execution dependency automatically!
                        # Guard against re-adding a dependency that was already
                        # declared statically: `ts_guess` names both conformer
                        # tasks AND requires their data, which used to yield
                        # [r_conf, p_conf, r_conf, p_conf].
                        if promised_data[req] not in task_def.depends_on:
                            task_def.depends_on.append(promised_data[req])

                # Register the data this task will provide to downstream tasks
                for prov in task_def.provides_data:
                    promised_data[prov] = task_id

                self.pipeline_tasks[task_id] = task_def
        
        # Dynamically link inter-stage dependencies for path refinement
        self._link_refine_dependencies()

        self._check_run_on()
        self._check_local_scratch()
        self._check_htcondor_tasks()

    def __repr__(self):
        return pformat({
            "output": self.out_file,
            "status": self.status_file,
            "verbose": self.verbose,
            "initial_structure": asdict(self.init_struct),
            "job_manager": asdict(self.job_manager),
            "enumeration": asdict(self.enum),
            "stages": self.stage_names,
            "pipeline_tasks": {
                task_id: self._task_asdict(task_def)
                for task_id, task_def in self.pipeline_tasks.items()
            },
            "global_tasks": {
                task_id: self._task_asdict(task_def)
                for task_id, task_def in self.global_tasks.items()
            },
        })

    def _reject_unknown(self, node: dict, allowed, path: str):
        """
        Raise if `node` carries any key outside `allowed`.

        Every config block used to be filtered with
        `{k: v for k, v in node.items() if k in X.__dataclass_fields__}`, which
        silently discarded anything it did not recognize. So `schedular:`
        parsed cleanly and the scheduler quietly stayed on its default. For a
        config-driven code that is the worst available failure mode: the run
        starts, and the setting you thought you changed was never read.

        Reports every unrecognized key in the block at once, with the closest
        valid key, so a YAML with several typos takes one edit rather than one
        edit per typo.
        """
        if not isinstance(node, dict):
            return

        unknown = [k for k in node if k not in allowed]
        if not unknown:
            return

        valid = sorted(str(a) for a in allowed)
        lines = [f"Invalid '{path}' configuration in YAML: unrecognized key(s)."]
        for key in unknown:
            close = difflib.get_close_matches(str(key), valid, n=1, cutoff=0.6)
            suggestion = f" Did you mean '{close[0]}'?" if close else ""
            lines.append(f"  - '{key}' is not a valid key here.{suggestion}")
        lines.append(f"  Valid keys for '{path}': {', '.join(valid)}")

        raise ValueError("\n".join(lines))

    def _build(self, cls, node: dict, path: str, **parser_supplied):
        """
        Construct `cls` from `node` after rejecting unrecognized keys.

        `parser_supplied` carries values the parser assembles itself (an
        already-parsed sub-block, say), which are not subject to the key check.

        Note that only `TypeError` is converted here. The dataclasses raise
        `ValueError` from `__post_init__` for out-of-range or invalid *values*,
        and those messages are user-facing as written, so they propagate
        untouched.
        """
        kwargs = node if isinstance(node, dict) else {}
        self._reject_unknown(kwargs, set(cls.__dataclass_fields__), path)
        try:
            return cls(**kwargs, **parser_supplied)
        except TypeError as e:
            # A required field (one without a default) is missing. Unrecognized
            # keys can no longer reach this point.
            raise ValueError(f"Invalid '{path}' configuration in YAML: {e}")

    def _stage_keys(self, name: str, method: str):
        """
        Allowed keys for a stage body, chosen by `method`.

        Also the only thing validating `method` itself. An unrecognized method
        used to fall straight through the if/elif chain in `_parse_stage` and
        return a `StageConfig` with zero tasks, so a typo'd `init_rxn_paths`
        produced a stage that silently did nothing at all.
        """
        allowed = STAGE_KEYS_BY_METHOD.get(method)
        if allowed is None:
            valid = sorted(STAGE_KEYS_BY_METHOD)
            close = difflib.get_close_matches(str(method), valid, n=1, cutoff=0.6)
            suggestion = f" Did you mean '{close[0]}'?" if close else ""
            raise ValueError(
                f"Stage '{name}' has an unrecognized 'method': '{method}'.{suggestion}"
                f"\n  Valid methods: {', '.join(valid)}"
            )
        return allowed

    def _parse_init_struct(self, init_struct: dict) -> InitalStructConfig:
        if not init_struct or init_struct == {}:
            raise ValueError("Missing required block! 'initial_structure' must be provided!")

        return self._build(InitalStructConfig, init_struct, "initial_structure")

    def _parse_job_manager(self, jm_node: dict) -> JobManagerConfig:
        """
        Extracts job manager settings: the default JobManagerConfig, and one
        JobManagerConfig per entry of the optional `profiles` block.

        A profile is a second place to run jobs (another scheduler, another
        machine). A task block opts in with `run_on: <profile name>`; a block
        without `run_on` uses the default job manager. A profile starts from
        the default job manager's settings and overrides the keys it lists.
        `max_active_jobs` cannot be set in a profile: the driver keeps one
        count for the whole run.
        """
        jm_node = dict(jm_node) if isinstance(jm_node, dict) else {}
        profile_nodes = jm_node.pop("profiles", None) or {}
        default = self._build(JobManagerConfig, jm_node, "job_manager")

        if not isinstance(profile_nodes, dict):
            raise ValueError("Invalid 'job_manager' configuration in YAML: 'profiles' must map a profile name to its settings.")
        profiles = {}
        for name, node in profile_nodes.items():
            path = f"job_manager.profiles.{name}"
            if not isinstance(node, dict):
                raise ValueError(f"Invalid '{path}' configuration in YAML: expected a block of settings.")
            for key in ("max_active_jobs", "profiles"):
                if key in node:
                    raise ValueError(f"Invalid '{path}' configuration in YAML: '{key}' cannot be set in a profile.")
            profiles[name] = self._build(JobManagerConfig, {**jm_node, **node}, path)
        return default, profiles

    def job_config_for(self, task_def) -> JobManagerConfig:
        """The job manager settings a task runs under: its `run_on` profile, or the default."""
        profile = getattr(task_def.config, "run_on", None)
        return self.job_profiles[profile] if profile else self.job_manager

    def _check_run_on(self):
        """Every `run_on` must name a profile; a typo would otherwise fail deep inside a pass."""
        for task_id, task_def in {**self.global_tasks, **self.pipeline_tasks}.items():
            profile = task_def.config.run_on
            if profile is None:
                continue
            if not isinstance(profile, str) or profile not in self.job_profiles:
                defined = ", ".join(sorted(self.job_profiles)) or "none"
                raise ValueError(
                    f"Task '{task_id}' has 'run_on: {profile}', which is not a profile under "
                    f"'job_manager' -> 'profiles' (defined: {defined})."
                )

    def _parse_enum_config(self, enum_node: dict) -> EnumerationConfig:
        kwargs = dict(enum_node)

        pre_node = kwargs.pop("pre_enum_filters", {}) or {}
        post_node = kwargs.pop("post_enum_filters", {}) or {}

        pre_filters = self._parse_pre_enum_filters(pre_node)
        post_filters = self._parse_post_enum_filters(post_node)

        return self._build(
            EnumerationConfig, kwargs, "enumeration",
            pre_enum_filters=pre_filters,
            post_enum_filters=post_filters,
        )

    def _parse_pre_enum_filters(self, pre_node: dict) -> PreEnumFilters:
        if pre_node is None:
            pre_node = {}

        kwargs = dict(pre_node)
        path = "enumeration.pre_enum_filters"

        property_data = kwargs.pop("property_filter", {}) or {}
        product_blinders_data = kwargs.pop("product_blinders", {}) or {}

        return self._build(
            PreEnumFilters, kwargs, path,
            property_filter=(
                self._build(PropertyFilterConfig, property_data, f"{path}.property_filter")
                if property_data else None
            ),
            product_blinders=(
                self._build(ProductBlindersConfig, product_blinders_data, f"{path}.product_blinders")
                if product_blinders_data else None
            ),
        )

    def _parse_post_enum_filters(self, post_node: dict) -> PostEnumFilters:
        if post_node is None:
            post_node = {}

        return self._build(PostEnumFilters, post_node, "enumeration.post_enum_filters")

    def _parse_stage(self, name: str, data: dict) -> StageConfig:
        method = data.get('method')
        if not method:
            raise ValueError(f"Stage '{name}' is missing the required 'method' key.")

        self._reject_unknown(data, self._stage_keys(name, method), name)

        config = StageConfig(name=name, method=method)

        if method == "ml_rxn_prop":
            # Save the ID to the instance so downstream stages can see it
            self.ml_task_id = f"{name}.ml_predict" 

            # `ml_rxn_prop` carries its settings flat in the stage body rather
            # than in a sub-block, so everything except `method` belongs to
            # MLPropConfig. Defaults come from the dataclass, like every other
            # block.
            ml_data = {k: v for k, v in data.items() if k != "method"}
            ml_cfg = self._build(MLPropConfig, ml_data, name)
            
            # Add to global_tasks instead of pipeline_tasks
            self.global_tasks[self.ml_task_id] = TaskDef(
                task_id=self.ml_task_id, 
                task_type="ml_predict", 
                parent_stage=name, 
                depends_on=[], 
                config=ml_cfg,
                requires_data=[]
            )

        elif method == 'init_rxn_path':
            pre_filter_node = data.get("pre_characterize_filters")
            if pre_filter_node:
                self.stage_filters[name] = self._build(
                    PropertyFilterConfig, pre_filter_node, f"{name}.pre_characterize_filters"
                )

            # The pre-optimization is not optional and has no 'off' switch, so
            # an absent block simply means "run with defaults".
            preopt_data = data.get('pre_opt', {})
            preopt_cfg = self._build(PreOptConfig, preopt_data, f"{name}.pre_opt")

            conf_data = data.get('conf_gen', {})
            conf_cfg = self._build(ConformerConfig, conf_data, f"{name}.conf_gen")

            tsg_data = data.get('ts_guess', {})
            tsg_cfg = self._build(TSGuessConfig, tsg_data, f"{name}.ts_guess")

            # Define Unique Task IDs
            r_preopt_id = f"{name}.reactant_pre_opt"
            p_preopt_id = f"{name}.product_pre_opt"
            r_conf_id = f"{name}.reactant_conformer"
            p_conf_id = f"{name}.product_conformer"
            tsg_id = f"{name}.ts_guess"

            # Determine initial dependencies: Wait for ML if it exists!
            initial_deps = [self.ml_task_id] if self.ml_task_id else []

            # Create Tasks and Map Dependencies
            #
            # The two pre-opt legs are NOT siblings. The product leg starts from
            # a UFF patch of the *relaxed reactant* onto the product's own BEM,
            # so it cannot begin until the reactant leg has finished.
            config.tasks[r_preopt_id] = TaskDef(
                task_id=r_preopt_id,
                task_type="reactant_pre_opt",
                parent_stage=name,
                depends_on=list(initial_deps),
                config=preopt_cfg,
                provides_data=["reactant_preopt"]
            )

            config.tasks[p_preopt_id] = TaskDef(
                task_id=p_preopt_id,
                task_type="product_pre_opt",
                parent_stage=name,
                depends_on=[r_preopt_id],
                config=preopt_cfg,
                provides_data=["product_preopt"]
            )

            config.tasks[r_conf_id] = TaskDef(
                task_id=r_conf_id,
                task_type="reactant_conformer",
                parent_stage=name,
                depends_on=[r_preopt_id],
                config=conf_cfg,
                provides_data=["reactant_conf"]
            )

            config.tasks[p_conf_id] = TaskDef(
                task_id=p_conf_id,
                task_type="product_conformer",
                parent_stage=name,
                depends_on=[p_preopt_id],
                config=conf_cfg,
                provides_data=["product_conf"]
            )

            config.tasks[tsg_id] = TaskDef(
                task_id=tsg_id,
                task_type="ts_guess",
                parent_stage=name,
                depends_on=[r_conf_id, p_conf_id],
                config=tsg_cfg,
                requires_data=["reactant_conf", "product_conf"], # Needs 2 starting nodes to run!
                provides_data=["ts_guess"]
            )

        elif method == 'refine_rxn_path':
            ig_node = data.get("initial_geom")
            if not ig_node:
                raise ValueError(f"Stage '{name}' uses 'refine_rxn_path' but is missing the required 'initial_geom' block.")

            ig_config = self._parse_initial_geom(ig_node, name)

            missing_blocks = [
                block for block in ("rp_opt", "ts_opt", "irc_val")
                if not data.get(block)
            ]
            if missing_blocks:
                raise ValueError(
                    f"Stage '{name}' uses 'refine_rxn_path' but is missing required block(s): "
                    f"{', '.join(missing_blocks)}"
                )

            rp_data = data.get('rp_opt', {})
            rp_cfg = self._build(RPOptConfig, rp_data, f"{name}.rp_opt")
            rp_cfg.initial_geom = ig_config

            ts_data = data.get('ts_opt', {})
            ts_cfg = self._build(TSOptConfig, ts_data, f"{name}.ts_opt")
            ts_cfg.initial_geom = ig_config

            irc_data = data.get('irc_val', {})
            irc_cfg = self._build(IRCValConfig, irc_data, f"{name}.irc_val")

            # Define Unique Task IDs
            r_opt_id = f"{name}.reactant_optimization"
            p_opt_id = f"{name}.product_optimization"
            ts_opt_id = f"{name}.transition_state_optimization"
            irc_id = f"{name}.irc_validation"

            # Create Tasks and Map Dependencies
            config.tasks[r_opt_id] = TaskDef(
                task_id=r_opt_id,
                task_type="reactant_optimization",
                parent_stage=name,
                depends_on=[], # Populated dynamically in __init__ via _link_refine_dependencies
                config=rp_cfg,
                requires_data=[], # Explicitly removed! (ERM: Wonder if this will break "refine only" workflows...)
                provides_data=["reactant_opt"]
            )

            config.tasks[p_opt_id] = TaskDef(
                task_id=p_opt_id,
                task_type="product_optimization",
                parent_stage=name,
                depends_on=[], # Populated dynamically in __init__ via _link_refine_dependencies
                config=rp_cfg,
                requires_data=[], # Explicitly removed! (ERM: Wonder if this will break "refine only" workflows...)
                provides_data=["product_opt"]
            )

            config.tasks[ts_opt_id] = TaskDef(
                task_id=ts_opt_id, 
                task_type="transition_state_optimization", 
                parent_stage=name,
                depends_on=[], # Populated dynamically in __init__ via _link_refine_dependencies
                config=ts_cfg,
                requires_data=[], # Explicitly removed! (ERM: Wonder if this will break "refine only" workflows...)
                provides_data=["ts_opt"]
            )

            config.tasks[irc_id] = TaskDef(
                task_id=irc_id, 
                task_type="irc_validation", 
                parent_stage=name, 
                depends_on=[ts_opt_id],
                config=irc_cfg,
                requires_data=["ts_opt", "reactant_opt", "product_opt"] # IRC does barrier calculations, so needs all 3 prior stages
            )

        return config

    def _parse_initial_geom(self, ig_node: dict, stage: str) -> InitialGeomConfig:
        path = f"{stage}.initial_geom"
        if not isinstance(ig_node, dict):
            raise ValueError(f"'{path}' must be a mapping/dictionary")
        required = ["reactant", "product", "transition_state"]
        missing = [k for k in required if k not in ig_node]
        if missing:
            raise ValueError(f"'{path}' is missing required entries: {missing}")
        self._reject_unknown(ig_node, set(required), path)

        return InitialGeomConfig(
            reactant=self._parse_geom_source(ig_node["reactant"], f"{path}.reactant"),
            product=self._parse_geom_source(ig_node["product"], f"{path}.product"),
            transition_state=self._parse_geom_source(ig_node["transition_state"], f"{path}.transition_state")
        )

    def _parse_geom_source(self, section: dict, path: str) -> GeomSourceConfig:
        if not isinstance(section, dict):
            raise ValueError(f"'{path}' must be a dictionary")
        return self._build(GeomSourceConfig, section, path)

    def _link_refine_dependencies(self):
        """
        Scans pipeline tasks for 'refine_rxn_path' tasks. Looks backward to find the 
        exact task that generated the requested initial_geom, and injects the dependency.
        Raises a fail-fast error if the requested geometry source cannot be found.
        """
        for task_id, task_def in self.pipeline_tasks.items():
            
            # Check if this task has an initial_geom requirement attached
            ig = getattr(task_def.config, "initial_geom", None)
            if not ig:
                continue

            # Determine what type of task we are hunting for
            if task_def.task_type == "reactant_optimization":
                source = ig.reactant
                target_type = "reactant_conformer" if source.label == "conf_gen" else "reactant_optimization"
                
            elif task_def.task_type == "product_optimization":
                source = ig.product
                target_type = "product_conformer" if source.label == "conf_gen" else "product_optimization"
                
            elif task_def.task_type == "transition_state_optimization":
                source = ig.transition_state
                # If the user requests 'ts_opt', wait for the IRC task of that
                # refinement layer: it is the layer's last step, so this also
                # waits for every TS optimization the next layer starts from.
                target_type = "ts_guess" if source.label == "ts_guess" else "irc_validation"
                
            else:
                continue # Skip IRC tasks (they link statically to ts_opt)

            # Search BACKWARD through the pipeline to find the matching task
            match_found = False
            for prev_id, prev_task in self.pipeline_tasks.items():
                if prev_id == task_id:
                    break # Stop looking once we reach ourselves

                if prev_task.task_type == target_type:
                    # Check LOT and Software match
                    if target_type == "ts_guess":
                        prev_lot = getattr(prev_task.config, "gsm_lot", "").lower()
                    else:
                        prev_lot = getattr(prev_task.config, "lot", "").lower()
                    prev_soft = getattr(prev_task.config, "software", "").lower()

                    if prev_lot == source.lot.lower() and prev_soft == source.software.lower():
                        task_def.depends_on.append(prev_id)
                        match_found = True
                        break # Successfully linked!

            if not match_found:
                raise ValueError(
                    f"\n[FAIL-FAST] Incompatible Workflow Detected!\n"
                    f"Task '{task_id}' requested an initial geometry with:\n"
                    f"  - Label:    {source.label}\n"
                    f"  - LOT:      {source.lot}\n"
                    f"  - Software: {source.software}\n"
                    f"...but no preceding task in the pipeline matches these criteria."
                )

    def _check_local_scratch(self):
        """
        `use_local_scratch` is only implemented for SGE. Under SLURM it raises,
        so the run never starts; under the local scheduler there is no node-local
        scratch to stage to, so it is ignored with a warning.

        `yarp-progress` re-parses the stored YAML on every tick, so the local
        warning repeats there too.
        """
        all_tasks = {**self.global_tasks, **self.pipeline_tasks}
        # Grouped by the scheduler each task actually runs under (its `run_on`
        # profile or the default), since one run can now use several.
        def requested_under(scheduler):
            return [task_id for task_id, task_def in all_tasks.items()
                    if task_def.config.use_local_scratch
                    and self.job_config_for(task_def).scheduler == scheduler]

        requested = requested_under("slurm")
        if requested:
            raise NotImplementedError(
                f"'use_local_scratch' is not yet implemented for the 'slurm' scheduler; only 'sge' supports it. "
                f"Requested by: {', '.join(requested)}"
            )
        requested = requested_under("local")
        if requested:
            print(f"WARNING: 'use_local_scratch' has no effect with the 'local' scheduler and is ignored for: "
                  f"{', '.join(requested)}")

    # Task types whose job scripts run under the 'htcondor' scheduler. Not yet:
    # the TS guess (its script has not been adapted) and ML prediction (it
    # needs two images in one job).
    HTCONDOR_TASK_TYPES = frozenset({
        "reactant_pre_opt", "product_pre_opt",
        "reactant_conformer", "product_conformer",
        "reactant_optimization", "product_optimization",
        "transition_state_optimization", "irc_validation",
    })

    def _check_htcondor_tasks(self):
        """
        For the tasks that run under the 'htcondor' scheduler (by default or
        through their `run_on` profile), stop before the run starts if a task
        cannot run there, instead of submitting jobs that can only fail.
        `use_local_scratch` is refused too: an HTCondor job already runs in the
        worker node's local scratch.
        """
        all_tasks = {task_id: task_def
                     for task_id, task_def in {**self.global_tasks, **self.pipeline_tasks}.items()
                     if self.job_config_for(task_def).scheduler == "htcondor"}
        unsupported = [f"{task_id} ({task_def.task_type})" for task_id, task_def in all_tasks.items()
                       if task_def.task_type not in self.HTCONDOR_TASK_TYPES]
        if unsupported:
            raise NotImplementedError(
                f"The 'htcondor' scheduler does not support these tasks yet: {', '.join(unsupported)}. "
                f"Supported task types: {', '.join(sorted(self.HTCONDOR_TASK_TYPES))}."
            )

        staged = [task_id for task_id, task_def in all_tasks.items() if task_def.config.use_local_scratch]
        if staged:
            raise ValueError(
                f"'use_local_scratch' does not apply to the 'htcondor' scheduler (jobs already run in "
                f"node-local scratch); remove it from: {', '.join(staged)}"
            )

    def _normalize_keys(self, d: dict) -> dict:
        """Helper function to convert keys with spaces to underscores, and drop None values"""
        if isinstance(d, list):
            return [self._normalize_keys(item) for item in d]
        if not isinstance(d, dict):
            return d

        self._duplicate_key_check(d, normalize=True, recurse=False)
        return {
            self._normalize_key(key): self._normalize_keys(value)
            for key, value in d.items()
            if value is not None
        }

    def _normalize_key(self, key):
        return key.replace(" ", "_") if isinstance(key, str) else key

    def _config_asdict(self, config):
        return asdict(config) if hasattr(config, "__dataclass_fields__") else config

    def _task_asdict(self, task_def: TaskDef) -> dict:
        return {
            "task_type": task_def.task_type,
            "parent_stage": task_def.parent_stage,
            "depends_on": task_def.depends_on,
            "config": self._config_asdict(task_def.config),
        }

    def _duplicate_key_check(self, d: dict, path="", normalize=False, recurse=True):
        """Recursively checks for duplicate keys in the input dictionary."""
        if not isinstance(d, dict):
            return d
        seen = set()
        for key, value in d.items():
            check_key = self._normalize_key(key) if normalize else key
            if check_key in seen:
                raise ValueError(f"Duplicate key detected: '{check_key}' at path '{path}'")
            seen.add(check_key)
            if recurse:
                self._duplicate_key_check(value, path + f".{check_key}", normalize=normalize)
        return d
