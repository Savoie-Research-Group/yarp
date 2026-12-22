"""
Directed acyclic graph workflow manager for YARP jobs
"""
import argparse
import dataclasses
import json
import pickle
from pathlib import Path

from yarp.util.input import InputParser
from yarp.reaction.external.calc_base import CalculatorInputError
from yarp.reaction.external.job_manager import get_job_manager
from yarp.reaction.external.calc_factory import get_calculator
from yarp.reaction.external.min_opt import adopt_reactant_preopt_geometry
from yarp.util.run_lock import run_lock, RunLockedError

# Tasks that operate on a single species rather than on the reaction path.
# These are the ones the redundancy blocker can deduplicate.
SINGLE_SPECIES_TASKS = (
    "reactant_conformer", "product_conformer",
    "reactant_optimization", "product_optimization",
    "reactant_pre_opt", "product_pre_opt",
)


def species_registry_key(rxn_obj, task_type, task_id):
    """
    Key identifying a unit of single-species work, for the redundancy blocker.

    Most of these tasks depend only on the species they act on, so two
    reactions sharing that species can share one job. The product
    pre-optimization is the exception: it starts from a UFF patch of *this
    reaction's* relaxed reactant, so two reactions with the same product but
    different reactants genuinely produce different geometries. Keying it on
    the product alone would hand one reaction's result to the other -- the same
    class of bug as pooling conformers on a mapping-independent hash.

    Returns None if the task is not a single-species task.
    """
    if task_type not in SINGLE_SPECIES_TASKS:
        return None

    is_reactant = "reactant" in task_type
    species = rxn_obj.reactant if is_reactant else rxn_obj.product
    if not species:
        return None

    if task_type == "product_pre_opt":
        return (rxn_obj.reactant.identity, species.identity, task_id)
    return (species.identity, task_id)


def shareable_conformers(species, role):
    """
    The conformers of `species` that may be pooled with other states of the
    same identity.

    Everything is shareable except a *product's* pre-optimization. That one is
    built by patching this reaction's relaxed reactant onto the product
    bonding, so it is a property of the reaction, not of the product species --
    two reactions with the same product and different reactants legitimately
    get different geometries. Both legs write the same conformer key, so
    without this filter a reactant-leg result could also be handed to a product
    state of the same identity, which is a different structure entirely.
    """
    if role == "product":
        return {k: v for k, v in species.conformers.items() if not k.startswith("preopt")}
    return dict(species.conformers)

def synchronize_conformers(reactions):
    """
    PASS 0.1: pool conformers across states of the same identity, then hand the
    pooled set back to every state.
    """
    species_conformer_pool = {}

    # 0.1.A Pool all conformers from all reactions using the unique identity
    for rxn_obj in reactions.values():
        for role, species in (("reactant", rxn_obj.reactant), ("product", rxn_obj.product)):
            if not species: continue
            sp_id = species.identity
            if sp_id not in species_conformer_pool:
                species_conformer_pool[sp_id] = {}
            species_conformer_pool[sp_id].update(shareable_conformers(species, role))

    # 0.1.B Distribute the enriched pools back to all reactions
    for rxn_obj in reactions.values():
        for role, species in (("reactant", rxn_obj.reactant), ("product", rxn_obj.product)):
            if not species: continue
            incoming = species_conformer_pool[species.identity]
            if role == "product":
                incoming = {k: v for k, v in incoming.items() if not k.startswith("preopt")}
            species.conformers.update(incoming)
            # A reactant that received its pre-opt through the pool never
            # scraped the job itself, so its graph geometry is updated here.
            # (A product's pre-opt is written back when its own job is scraped.)
            if role == "reactant":
                adopt_reactant_preopt_geometry(species)

def _matches_lot(key: str, desired_key: str) -> bool:
    """
    True if a stored data key belongs to the level of theory `desired_key`
    ("{lot}_{software}"). Keys end in "_{lot}_{software}" (or equal it, for the
    barrier dicts). A plain substring test is wrong once one level-of-theory
    name contains another: "xtb_pysisyphus" is a substring of every
    "gxtb_pysisyphus" key, so xTB tasks were fast-forwarded on g-xTB data.
    """
    return key == desired_key or key.endswith(f"_{desired_key}")


def is_failed(rxn_meta: dict) -> bool:
    """
    True if a reaction's STATUS entry is marked failed. A failed reaction keeps
    its task history in STATUS.json for a later restart, but its data object is
    in failed_rxns.pkl, not the active pickle, and no pass may act on it.
    """
    return bool(rxn_meta.get("failed"))


def removed_runs_of(manager, meta: dict) -> list:
    """
    The runs of a finished task whose job the scheduler removed, so that they
    returned no output: run folder names, or ["job"] for a task that is one
    job. [] when nothing was removed, and for schedulers that cannot tell.
    """
    removed = manager.removed_runs(meta.get("scratch_dir"), meta.get("job_id"))
    return list(removed) if isinstance(removed, (list, tuple)) else []


def removal_record(manager, job_id, removed) -> dict:
    """One entry of a task's `removed_runs` history: which job, which runs, and who reported it."""
    record = {"job_id": job_id, "runs": removed}
    source = getattr(manager, "last_removed_source", None)
    if isinstance(source, str):
        record["reported_by"] = source
    return record


def auto_rerun_limit(job_config) -> int:
    """How many times a task's removed jobs are submitted again without being asked (`htcondor_auto_rerun`)."""
    limit = getattr(job_config, "htcondor_auto_rerun", 0)
    return limit if isinstance(limit, int) and not isinstance(limit, bool) else 0


def load_state(work_dir: Path):
    """
    Load in status tracker and reaction objects from working directory
    """
    # Grab all JSONs, but explicitly ignore the failure log!
    json_files = [f for f in work_dir.glob("*.json") if f.name != "failed_status.json"]

    if not json_files:
        raise FileNotFoundError(f"No valid STATUS JSON file found in {work_dir}")

    json_path = json_files[0]

    # glob() returns full paths, so we can just open json_path directly
    with open(json_path, "r") as f:
        status_tracker = json.load(f)

    # ERM: I don't love this, as it's fragile, but it's the only way I can see to
    # allow for pytest to write the STATUS.json file to a temp dir during testing...

    rxn_file = status_tracker.get('reaction_output_file')
    with open(work_dir / rxn_file, "rb") as f:
        reactions = pickle.load(f)

    return status_tracker, reactions

def save_state(work_dir: Path, status_tracker: dict, reactions: dict, failed_rxns: dict):
    """
    Save tasks status and reactions to the working directory.
    If any reactions have failed in the pipeline, they are removed from
    the status tracker and output reaction files and collected elsewhere.
    """
    # ====================================================================
    # 1. PROCESS FAILURES (Extract Data & Save to Failed Logs)
    # ====================================================================
    if failed_rxns:
        # A. Update the Pickle file for programmatic recovery
        fail_file = work_dir / "failed_rxns.pkl"
        existing_fails = {}
        if fail_file.exists():
            with open(fail_file, "rb") as f:
                existing_fails = pickle.load(f)
        existing_fails.update(failed_rxns)
        with open(fail_file, "wb") as f:
            pickle.dump(existing_fails, f)

        # B. Create/Update the human-readable JSON log
        fail_json_file = work_dir / "failed_status.json"
        existing_fail_status = {}
        if fail_json_file.exists():
            with open(fail_json_file, "r") as f:
                existing_fail_status = json.load(f)

        # Extract the human-readable error reasons from the status_tracker
        for rxn_hash in failed_rxns.keys():
            if rxn_hash not in existing_fail_status:
                existing_fail_status[rxn_hash] = {}

            rxn_tasks = status_tracker.get("reactions", {}).get(rxn_hash, {}).get("tasks", {})
            for task_id, task_meta in rxn_tasks.items():
                # Catch both standard errors and programmatic filters (like IRC)
                if task_meta.get("status") in ["finished_with_error", "filtered_out"]:
                    existing_fail_status[rxn_hash][task_id] = {
                        "error_log": task_meta.get("error_log", "Unknown error"),
                        "scratch_dir": task_meta.get("scratch_dir", "N/A")
                    }

        with open(fail_json_file, "w") as f:
            json.dump(existing_fail_status, f, indent=4)

        # C. Take failed reactions out of the active pool. The reaction object
        # leaves the active pickle (it is in failed_rxns.pkl), but its STATUS
        # entry stays, marked failed, so its full task history is kept for a
        # later restart. Every pass skips reactions marked failed.
        for failed_hash in failed_rxns.keys():
            if failed_hash in reactions:
                del reactions[failed_hash]
            if "reactions" in status_tracker and failed_hash in status_tracker["reactions"]:
                status_tracker["reactions"][failed_hash]["failed"] = True

    # ====================================================================
    # 2. SAVE ACTIVE STATE (Dump cleanly purged boards to disk)
    # ====================================================================
    status_file = status_tracker.get('status_output_file')
    with open(work_dir / status_file, "w") as f:
        json.dump(status_tracker, f, indent=4)

    rxn_file = status_tracker.get('reaction_output_file')
    with open(work_dir / rxn_file, "wb") as f:
        pickle.dump(reactions, f)

def progress_yarp(work_dir: Path):
    """
    One progress pass over the run in `work_dir`, holding the run lock.

    If another YARP process holds the lock (e.g. yarp-restart editing the run),
    this pass is skipped and returns normally, so the loop simply tries again
    on its next tick instead of exiting.
    """
    try:
        with run_lock(work_dir, "yarp-progress"):
            _progress_pass(work_dir)
    except RunLockedError as e:
        print(f"Skipping this progress pass: {e}")


def _progress_pass(work_dir: Path):
    """
    Primary logic flow for managing
    """
    print(f"Processing YARP progress in {work_dir}...")

    # Load the state
    status_tracker, reactions = load_state(work_dir)

    # Parse the configuration derived from OG user input file
    config = InputParser(status_tracker["input_config"])

    # Set up job manager
    scheduler = config.job_manager.scheduler
    container_runner = config.job_manager.container
    max_active_jobs = config.job_manager.max_active_jobs

    job_manager = get_job_manager(scheduler)

    # A task block with `run_on: <profile>` runs under that job_manager profile
    # instead of the default: its own settings for the job script, and its own
    # manager to submit and poll with.
    profile_managers = {}

    def job_config_for(task_def):
        profile = getattr(task_def.config, "run_on", None)
        return config.job_profiles[profile] if isinstance(profile, str) else config.job_manager

    def manager_for(task_def):
        profile = getattr(task_def.config, "run_on", None)
        if not isinstance(profile, str):
            return job_manager
        if profile not in profile_managers:
            job_config = config.job_profiles[profile]
            profile_managers[profile] = get_job_manager(job_config.scheduler, job_config)
        return profile_managers[profile]

    print(f"Jobs will be run using '{scheduler}' scheduler and '{container_runner}' containers.")
    print(f"Max active jobs allowed: {max_active_jobs}")

    # =================================================================
    # PASS 0.1: Synchronize Conformers Across Identical Species
    # =================================================================
    # Keyed on state.identity, NOT state.hash. The yarpecule hash is
    # mapping-independent, so two states that are the same molecule under
    # different atom mappings share it -- and conformer geometries are
    # index-ordered arrays. Pooling on the bare hash hands one mapping's
    # coordinates to a state whose paired_bem, adj_mat and bond_changes are
    # indexed to the other, and nothing detects it because the element lists
    # still match.
    print("Synchronizing conformer data across identical chemical species...")
    synchronize_conformers(reactions)

    # =================================================================
    # PASS 0.2: Fast-Forward Previously Characterized Reactions
    # =================================================================
    print("Performing pre-flight checks to skip already characterized reactions...")

    # --- PRE-COMPUTATION: Build the Reverse Dependency Graph ---
    # Find out which downstream tasks require a given upstream task
    required_by = {tid: [] for tid in config.pipeline_tasks.keys()}
    for task_id, task_def in config.pipeline_tasks.items():
        for dep_id in task_def.depends_on:
            # dep_id (upstream) is required by task_id (downstream)
            if dep_id in required_by: # Ensure it's a pipeline task, not global
                required_by[dep_id].append(task_id)

    # 0.2.A. Fast-Forward Pipeline Tasks (Local)
    for rxn_hash, rxn_meta in status_tracker["reactions"].items():
        if is_failed(rxn_meta): continue
        rxn_obj = reactions.get(rxn_hash)
        if not rxn_obj: continue

        for task_id, meta in rxn_meta["tasks"].items():
            if meta["status"] in ["ready", "pending"]:
                task_def = config.pipeline_tasks[task_id]
                task_type = getattr(task_def, 'task_type', '')

                # Determine target species for the task (reactant or product)
                target_species = rxn_obj.reactant if "reactant" in task_type else rxn_obj.product

                already_done = False
                desired_key = ""

                # Make sure to pull out the right level of theory for GSM input block.
                # TSGuessConfig names the level of theory 'gsm_lot', not 'lot'.
                if task_type == "ts_guess":
                    lot = getattr(task_def.config, 'gsm_lot', None)
                    software = getattr(task_def.config, 'software', None)
                else:
                    lot = getattr(task_def.config, 'lot', None)
                    software = getattr(task_def.config, 'software', None)

                # Generate the desired data key
                desired_key = f"{lot}_{software}"

                # Check if the xTB pre-optimization has already been run
                if task_type in ["reactant_pre_opt", "product_pre_opt"]:
                    preopt_keys = [key for key in target_species.conformers.keys() if "preopt" in key]
                    if target_species and any(_matches_lot(key, desired_key) for key in preopt_keys):
                        already_done = True

                # Check if reactant/product conformers have been generated
                elif task_type in ["reactant_conformer", "product_conformer"]:
                    conf_gen_keys = [key for key in target_species.conformers.keys() if "conf_gen" in key]
                    if target_species and any(_matches_lot(key, desired_key) for key in conf_gen_keys):
                        already_done = True

                # Check if transition state initial guess conformers have been generated
                elif task_type == "ts_guess":
                    ts_guess_keys = [key for key in rxn_obj.ts_geom.keys() if "ts_guess" in key]
                    if any(_matches_lot(key, desired_key) for key in ts_guess_keys):
                        already_done = True

                # Check if reactant/product conformers have been optimized
                elif task_type in ["reactant_optimization", "product_optimization"]:
                    rpopt_keys = [key for key in target_species.conformers.keys() if "rpopt" in key]
                    if target_species and any(_matches_lot(key, desired_key) for key in rpopt_keys):
                        already_done = True

                # Check if transition state conformers have been optimized
                elif task_type == "transition_state_optimization":
                    tsopt_keys = [key for key in rxn_obj.ts_geom.keys() if "tsopt" in key]
                    if any(_matches_lot(key, desired_key) for key in tsopt_keys):
                        already_done = True

                # Check if IRC validation has been performed
                elif task_type == "irc_validation":
                    fbar_check = any(_matches_lot(key, desired_key) for key in rxn_obj.barrier.keys())
                    rbar_check = any(_matches_lot(key, desired_key) for key in rxn_obj.reverse_barrier.keys())
                    if fbar_check and rbar_check:
                        already_done = True

                # Execute the fast-forward!
                if already_done:
                    meta["status"] = "terminated_normally"
                    print(f"   * [{rxn_hash}] \tTask '{task_id}' ({desired_key}) already characterized/synced. Fast-forwarding...")

    # 0.2.B. Fast-Forward Global Tasks
    for g_task_id, g_meta in status_tracker.get("global_tasks", {}).items():
        if g_meta["status"] in ["ready", "pending"]:
            task_def = config.global_tasks[g_task_id]
            model = getattr(task_def.config, 'model', None)

            if model:
                all_completed = True
                for rxn_hash, rxn_meta in status_tracker["reactions"].items():
                    if is_failed(rxn_meta): continue
                    rxn_obj = reactions.get(rxn_hash)
                    if not rxn_obj or not hasattr(rxn_obj, 'barrier') or model not in rxn_obj.barrier:
                        all_completed = False
                        break

                if all_completed and any(not is_failed(m) for m in status_tracker["reactions"].values()):
                     g_meta["status"] = "terminated_normally"
                     print(f" * Global Task '{g_task_id}' (Model: {model}) already completed for all reactions. Fast-forwarding...")

    # =================================================================
    # PASS 1: Check Status of Submitted Jobs & Tally Active Jobs
    # =================================================================
    active_jobs = 0
    failed_rxns = {}

    # Registry to prevent redundant submissions for identical species
    active_species_tasks = set()

    # Pre-populate registry with jobs that are ALREADY running from previous loops
    for rxn_hash, rxn_meta in status_tracker["reactions"].items():
        if is_failed(rxn_meta): continue
        rxn_obj = reactions.get(rxn_hash)
        for task_id, meta in rxn_meta["tasks"].items():
            if meta["status"] in ["submitted", "running"]:
                task_def = config.pipeline_tasks[task_id]
                task_type = getattr(task_def, 'task_type', '')

                # Only track single-species tasks (skip reaction path tasks)
                registry_key = species_registry_key(rxn_obj, task_type, task_id)
                if registry_key is not None:
                    active_species_tasks.add(registry_key)

    # =================================================================
    # PASS 1.1: Check Status of Submitted GLOBAL Jobs
    # =================================================================
    for g_task_id, g_meta in status_tracker.get("global_tasks", {}).items():
        if g_meta["status"] == "submitted":
            task_def = config.global_tasks[g_task_id]

            calc = get_calculator(task_def, reactions, job_config_for(task_def))

            if g_meta["scratch_dir"]:
                calc.set_scratch_dir(Path(g_meta["scratch_dir"]))

            if not manager_for(task_def).is_running(g_meta["job_id"]):
                if calc.check_output():
                    print(f" * Global Task '{g_task_id}' finished successfully!")
                    g_meta["status"] = "terminated_normally"
                    calc.scrape_data()
                    calc.cleanup()
                else:
                    print(f" * Global Task '{g_task_id}' failed.")
                    g_meta["status"] = "finished_with_error"
            else:
                active_jobs += 1

    # =================================================================
    # PASS 1.2: Check Status of Submitted PIPELINE Jobs
    # =================================================================
    for rxn_hash, rxn_meta in status_tracker["reactions"].items():
        if is_failed(rxn_meta): continue
        rxn_obj = reactions.get(rxn_hash)
        if not rxn_obj: continue

        for task_id, meta in rxn_meta["tasks"].items():
            if meta["status"] == "submitted":
                task_def = config.pipeline_tasks[task_id]
                calc = get_calculator(task_def, rxn_obj, job_config_for(task_def))

                if meta["scratch_dir"]:
                    calc.set_scratch_dir(Path(meta["scratch_dir"]))

                if manager_for(task_def).is_running(meta["job_id"]):
                    # Job is still going, add it to our tally!
                    print(f"   * [{rxn_hash}] \tTask '{task_id}' is still running. Come back later...")
                    active_jobs += 1
                else:
                    # Job finished! Time to process it.
                    # First: did the scheduler remove it (or some of its runs)?
                    # Such a job returns nothing, so submit it again before judging the output.
                    removed = removed_runs_of(manager_for(task_def), meta)
                    if removed and meta.get("auto_reruns", 0) < auto_rerun_limit(job_config_for(task_def)):
                        old_job = meta["job_id"]
                        meta["job_id"] = manager_for(task_def).resubmit_removed(meta["scratch_dir"], removed)
                        meta["auto_reruns"] = meta.get("auto_reruns", 0) + 1
                        meta.setdefault("removed_runs", []).append(removal_record(manager_for(task_def), old_job, removed))
                        print(f"   * [{rxn_hash}] \tTask '{task_id}': the scheduler removed {', '.join(removed)} "
                              f"and nothing came back (reported by: {meta['removed_runs'][-1].get('reported_by', 'unknown')}). "
                              f"Submitted again (automatic rerun {meta['auto_reruns']}).")
                        active_jobs += 1
                        continue
                    if removed:
                        # No rerun left: keep what was lost for the record and for reports.
                        meta.setdefault("removed_runs", []).append(removal_record(manager_for(task_def), meta["job_id"], removed))
                        meta["lost_runs"] = removed
                    else:
                        meta.pop("lost_runs", None)

                    print(f"   * [{rxn_hash}] \tTask '{task_id}' finished running. Checking output...")
                    if calc.check_output():
                        if calc.scrape_data():
                            calc.cleanup()
                            meta["status"] = "terminated_normally"
                            print(f"   * [{rxn_hash}] \tTask '{task_id}' completed successfully.")

                            # --- Evaluate IRC Outcome ---
                            if task_def.task_type == "irc_validation":
                                lot = getattr(task_def.config, 'lot', 'unknown')
                                software = getattr(task_def.config, 'software', 'unknown')
                                outcome_key = f"{lot}_{software}"

                                # Access the saved label safely
                                outcome = getattr(rxn_obj, 'outcome_label', {}).get(outcome_key)

                                unintended = outcome not in ["intended", "inverse_intended"]
                                if unintended and not task_def.config.divert_unintended:
                                    print(f"   * [{rxn_hash}] \tIRC outcome '{outcome}'; keeping reaction (divert_unintended is off).")
                                elif unintended:
                                    meta["status"] = "filtered_out"
                                    meta["error_log"] = f"IRC validation failed: Outcome was '{outcome}'."

                                    if rxn_hash not in failed_rxns:
                                        failed_rxns[rxn_hash] = rxn_obj

                                    print(f"   * [{rxn_hash}] \tReaction failed IRC validation (Outcome: '{outcome}'). Routing to failed_rxns.")
                        else:
                            meta["status"] = "finished_with_error"
                            meta["error_log"] = "Data scraping failed."
                            failed_rxns[rxn_hash] = rxn_obj
                            print(f"   * [{rxn_hash}] \tTask '{task_id}' failed during data scraping.")
                    else:
                        meta["status"] = "finished_with_error"
                        meta["error_log"] = "Output validation failed."
                        if removed:
                            meta["error_log"] = (f"Removed by the scheduler, no output returned ({', '.join(removed)}); "
                                                 f"automatic reruns done: {meta.get('auto_reruns', 0)}.")
                        failed_rxns[rxn_hash] = rxn_obj
                        print(f"   * [{rxn_hash}] \tTask '{task_id}' failed output validation.")
 
    # =================================================================
    # PASS 2: Update Pending Tasks to Ready
    # =================================================================
    for rxn_hash, rxn_data in status_tracker["reactions"].items():
        if is_failed(rxn_data): continue
        tasks_status = rxn_data["tasks"]
        for task_id, meta in tasks_status.items():
            if meta["status"] == "pending":
                task_def = config.pipeline_tasks[task_id]

                deps_met = True
                for dep_id in task_def.depends_on:
                    # Check if the dependency is a global task
                    if dep_id in status_tracker.get("global_tasks", {}):
                        if status_tracker["global_tasks"][dep_id]["status"] != "terminated_normally":
                            deps_met = False
                            break
                    # Otherwise, check the local pipeline tasks
                    else:
                        if tasks_status[dep_id]["status"] != "terminated_normally":
                            deps_met = False
                            break

                if deps_met:
                    # --- Evaluate Pre-Process Filters ---
                    stage_filter = config.stage_filters.get(task_def.parent_stage)

                    # Only evaluate at the entry points of the pipeline
                    if stage_filter and task_def.task_type in ["reactant_conformer", "product_conformer"]:
                        rxn_obj = reactions[rxn_hash]

                        # Dynamically grab the dictionary from the reaction object (e.g. rxn.barrier)
                        prop_dict = getattr(rxn_obj, stage_filter.type, None)

                        if prop_dict is not None and stage_filter.source in prop_dict:
                            val = prop_dict[stage_filter.source]

                            # If it exceeds the threshold, kill the run cleanly
                            if val > stage_filter.threshold:
                                meta["status"] = "filtered_out"
                                meta["error_log"] = f"Filtered out: {stage_filter.type} ({val:.2f}) > threshold ({stage_filter.threshold})"

                                # Prevent printing the error twice (once for reactant, once for product)
                                if rxn_hash not in failed_rxns:
                                    failed_rxns[rxn_hash] = rxn_obj
                                    print(f"   * [{rxn_hash}] \tFiltered out! {stage_filter.type} ({val:.2f}) > {stage_filter.threshold}")

                                continue # Skip setting this task to 'ready'
                        else:
                            # If EGAT finished but data is missing entirely, fail it out
                            meta["status"] = "finished_with_error"
                            meta["error_log"] = f"Missing filter property: {stage_filter.type} from {stage_filter.source}"

                            if rxn_hash not in failed_rxns:
                                failed_rxns[rxn_hash] = rxn_obj
                                print(f"   * [{rxn_hash}] \tPipeline aborted: Missing ML property '{stage_filter.type}' from '{stage_filter.source}'.")

                            continue # Skip setting this task to 'ready'

                    meta["status"] = "ready"
                    print(f"   * [{rxn_hash}] \tTask '{task_id}' prerequisites met. Marked as READY.")

    # =================================================================
    # PASS 3: Submit New Jobs (Respecting the Limit)
    # =================================================================
    print(f"Current active jobs: {active_jobs} / {max_active_jobs}")

    # Check for idle state: no active jobs and no remaining pending/ready tasks
    pending_or_ready = False
    for rxn_data in status_tracker["reactions"].values():
        if is_failed(rxn_data): continue
        if any(meta["status"] in ["pending", "ready"] for meta in rxn_data["tasks"].values()):
            pending_or_ready = True
            break

    if not pending_or_ready:
        for g_meta in status_tracker.get("global_tasks", {}).values():
            if g_meta["status"] in ["pending", "ready"]:
                pending_or_ready = True
                break

    if active_jobs == 0 and not pending_or_ready:
        print("No active or pending tasks remain; YARP has reached a quiescent state.")

    # =================================================================
    # PASS 3.1: Submit New GLOBAL Jobs
    # =================================================================
    for g_task_id, g_meta in status_tracker.get("global_tasks", {}).items():
        # Global limit check
        if active_jobs >= max_active_jobs:
            print(f"Max active jobs ({max_active_jobs}) reached. Holding off on further submissions.")
            break

        if g_meta["status"] == "ready":

            task_def = config.global_tasks[g_task_id]
            calc = get_calculator(task_def, reactions, job_config_for(task_def))

            scratch_path = work_dir / "SCRATCH" / f"GLOBAL_{g_task_id}"
            calc.set_scratch_dir(scratch_path)

            if not calc.has_prerequisites():
                g_meta["status"] = "finished_with_error"
                print(f" * Global Task '{g_task_id}' aborted: Pre-flight check failed.")
                continue

            print(f" * Submitting global task '{g_task_id}'...")
            try:
                calc.generate_input()
            except CalculatorInputError as e:
                g_meta["status"] = "finished_with_error"
                print(f" * Global Task '{g_task_id}' aborted: {e}")
                continue

            script_path = calc.write_submission_script()

            job_id = manager_for(task_def).submit(script_path)

            if job_id:
                g_meta["status"] = "submitted"
                g_meta["job_id"] = job_id
                g_meta["scratch_dir"] = str(scratch_path)
                active_jobs += 1
            else:
                g_meta["status"] = "finished_with_error"


    # =================================================================
    # PASS 3.2: Submit New PIPELINE Jobs
    # =================================================================
    for rxn_hash, rxn_meta in status_tracker["reactions"].items():
        # Global limit check
        if active_jobs >= max_active_jobs:
            print(f"Max active jobs ({max_active_jobs}) reached. Holding off on further submissions.")
            break

        if is_failed(rxn_meta): continue
        rxn_obj = reactions.get(rxn_hash)
        if not rxn_obj: continue

        for task_id, meta in rxn_meta["tasks"].items():
            # Inner limit check (in case we hit the limit mid-reaction)
            if active_jobs >= max_active_jobs:
                break 

            if meta["status"] == "ready":
                task_def = config.pipeline_tasks[task_id]
                task_type = getattr(task_def, 'task_type', '')

                # --- Redundancy Blocker ---
                # Same reasoning as PASS 0.1: blocking on the bare yarpecule
                # hash would let one atom mapping claim the job for every other
                # mapping of the same molecule, and they would then be
                # fast-forwarded onto its conformers. See species_registry_key
                # for why the product pre-opt needs a wider key still.
                registry_key = species_registry_key(rxn_obj, task_type, task_id)
                if registry_key is not None:
                    if registry_key in active_species_tasks:
                        # Silently skip submission! Another identical species is doing the work.
                        # It remains "ready" and will be fast-forwarded in PASS 0 on a future loop.
                        print(f"   [DEBUG] ---> Blocked! Identical species calculation already active.")
                        continue
                    else:
                        # We are the "leader"! Claim this species/task combo.
                        active_species_tasks.add(registry_key)

                # A conformer task restarted with yarp-restart --new-seed carries its
                # own seed; the stage's shared config keeps the original.
                if meta.get("seed") is not None:
                    task_def = dataclasses.replace(
                        task_def, config=dataclasses.replace(task_def.config, seed=meta["seed"]))

                calc = get_calculator(task_def, rxn_obj, job_config_for(task_def))

                scratch_path = work_dir / "SCRATCH" / f"{rxn_hash}_{task_id}"
                calc.set_scratch_dir(scratch_path)

                # Pre-flight Data Check
                if not calc.has_prerequisites():
                    meta["status"] = "finished_with_error"
                    meta["error_log"] = "Pre-flight check failed: Missing required data in reaction object."
                    failed_rxns[rxn_hash] = rxn_obj
                    print(f"   * [{rxn_hash}] \tTask '{task_id}' aborted: Pre-flight check failed.")
                    continue

                # Generate and Submit
                print(f"   * [{rxn_hash}] \tSubmitting task '{task_id}'...")
                try:
                    calc.generate_input()
                except CalculatorInputError as e:
                    # The calculator could not build a usable input -- e.g. the
                    # product pre-optimization's UFF patch never reached the
                    # product connectivity. Discard this reaction and carry on
                    # with the rest of the pass.
                    meta["status"] = "finished_with_error"
                    meta["error_log"] = f"Input generation failed: {e}"
                    failed_rxns[rxn_hash] = rxn_obj
                    print(f"   * [{rxn_hash}] \tTask '{task_id}' aborted: {e}")
                    continue

                script_path = calc.write_submission_script()

                job_id = manager_for(task_def).submit(script_path)

                if job_id:
                    meta["status"] = "submitted"
                    meta["job_id"] = job_id
                    meta["scratch_dir"] = str(scratch_path)
                    active_jobs += 1 # Increment our tally!
                else:
                    meta["status"] = "finished_with_error"
                    meta["error_log"] = "Job manager failed to submit job."
                    failed_rxns[rxn_hash] = rxn_obj

    # =================================================================
    # Congrats! You made it through!
    # =================================================================

    # Write all updates back to disk
    save_state(work_dir, status_tracker, reactions, failed_rxns)
    print("YARP progress tracking complete.")
    print(f"======================\n")

def main():
    print("Launching YARP job submitter: yarp-progress")
    print(f"======================")
    parser = argparse.ArgumentParser(description="Initialize YARP with a YAML config.")
    parser.add_argument("work_dir", type=str, help="Path to the YARP working directory")
    args = parser.parse_args()

    absolute_work_dir = Path(args.work_dir).resolve()
    progress_yarp(absolute_work_dir)

if __name__ == "__main__":
    main()