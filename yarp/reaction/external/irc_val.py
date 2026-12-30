import os
import shutil
import re
import numpy as np

from yarp.reaction.conformer import unique_ts
from yarp.reaction.external.calc_base import AsyncYarpCalculator
from yarp.reaction.external.pysis import pysis_image, pysis_xtb_calc_lines
from yarp.yarpecule.input_parsers import xyz_parse
from yarp.yarpecule.graph.adjacency import table_generator
from yarp.util.constants import Constants

class IRCValTask(AsyncYarpCalculator):
    def has_prerequisites(self) -> bool:
        """
        Ensure R, P, and TS with the same LOT and software are available.
        Also check that TS is a valid saddle point
        """
        found_ts = False
        ts_keys = self.rxn.ts_geom.keys()
        expected_ts = f"tsopt_{self.config.lot}_{self.config.software}"
        for k in ts_keys:
            if expected_ts in k and self.rxn.ts_geom[k].is_valid_ts(tolerance=-self.config.min_imag_freq):
                found_ts = True

        found_r = False
        r_keys = self.rxn.reactant.conformers.keys()
        expected_r = f"rpopt_{self.config.lot}_{self.config.software}"
        for k in r_keys:
            if expected_r in k:
                found_r = True

        found_p = False
        p_keys = self.rxn.product.conformers.keys()
        expected_p = f"rpopt_{self.config.lot}_{self.config.software}"
        for k in p_keys:
            if expected_p in k:
                found_p = True

        return found_ts and found_r and found_p

    def _get_num_runs(self) -> int:
        run_dirs = list(self.scratch_dir.glob("irc_run*"))
        return len(run_dirs)

    def _initial_guesses(self) -> list:
        """
        The TS-opt conformers to validate, in the order they are written to
        irc_run1..N: only valid first-order saddle points (exactly one mode below
        -min_imag_freq), so a structure that isn't a TS can't be run through IRC
        or chosen as the validated TS. Duplicates are dropped
        (conformer.unique_ts).

        Both `generate_input` and `scrape_data` must use this, so that irc_run{i}
        maps back to the conformer it was started from. The conformer keys
        (`{run}_tsopt_<lot>_<sw>`) can't be used for that: they carry the TS-opt
        run index, which has gaps wherever a TS optimization failed.
        """
        expected_key = f"tsopt_{self.config.lot}_{self.config.software}"
        return unique_ts([(k, conf) for k, conf in self.rxn.ts_geom.items()
                          if expected_key in k and conf.is_valid_ts(tolerance=-self.config.min_imag_freq)])

    def _get_rxn_label(self, forward, backward):
        """
        Classify a given IRC outcome based on how forward/backward
        geometries align with original reactant/product graphs
        """
        label = None

        f_b_diff = np.abs(forward - backward)
        if f_b_diff.sum() == 0:
            # forward and reverse reactions have the same connectivity, uh oh...
            label = 'no_adjmat_change'
            return label

        r_adj = self.rxn.reactant.graph.adj_mat
        p_adj = self.rxn.product.graph.adj_mat

        r_f_diff = np.abs(forward - r_adj)
        r_b_diff = np.abs(backward - r_adj)
        p_f_diff = np.abs(forward - p_adj)
        p_b_diff = np.abs(backward - p_adj)

        if p_f_diff.sum() == 0 and r_b_diff.sum() == 0:
            label = 'intended'
        elif p_b_diff.sum() == 0 and r_f_diff.sum() == 0:
            # forward and reverse barriers are inverted from IRC outputs!
            label = 'inverse_intended'
        # ERM: All of the "unintended" types are going to be thrown out for now
        # Will revisit later how we can incorporate them in a future development
        elif (p_f_diff.sum() == 0 or p_b_diff.sum() == 0) and not (r_f_diff.sum() != 0 or r_b_diff.sum() != 0):
            # product is reproduced, but reactant is not
            label = 'reactant_unintended'
        elif (r_f_diff.sum() == 0 or r_b_diff.sum() == 0) and not (p_f_diff.sum() != 0 or p_b_diff.sum() != 0):
            # reactant is reproduced, but product is not
            label = 'product_unintended'
        else:
            # neither the reactant nor the product is reproduced
            label = 'unintended'

        return label

    def _get_final_results(self, irc_runs_dict):
        """
        Determine which TS, label, and barriers to use as the final result for this reaction.
        Preferentially return intended > unintended > reaction-less TS
        If multiple in each category, return TS with lowest forward barrier
        """

        intended = []
        no_rxn = []
        unintended = []
        for data in irc_runs_dict.values():
            label = data['outcome']

            if label == "intended" or label == "inverse_intended":
                intended.append(data)
            elif label == "no_adjmat_change":
                no_rxn.append(data)
            else:
                unintended.append(data)

        # First, check for intended TS and return if present
        if len(intended) >= 1:
            best_ts = None
            best_label = None
            best_f_bar = 100000.00
            best_r_bar = 100000.00
            for data in intended:
                if data['r2ts_barrier'] < best_f_bar and data['ts_geom'] is not None:
                    best_ts = data['ts_geom']
                    best_label = data['outcome']
                    best_f_bar = data['r2ts_barrier']
                    best_r_bar = data['p2ts_barrier']
            
            return best_ts, best_label, best_f_bar, best_r_bar

        # Second, check for unintended TS and return if present
        elif len(unintended) >= 1:
            best_ts = None
            best_label = None
            best_f_bar = 100000.00
            best_r_bar = 100000.00
            for data in unintended:
                if data['r2ts_barrier'] < best_f_bar and data['ts_geom'] is not None:
                    best_ts = data['ts_geom']
                    best_label = data['outcome']
                    best_f_bar = data['r2ts_barrier']
                    best_r_bar = data['p2ts_barrier']
            
            return best_ts, best_label, best_f_bar, best_r_bar

        # If no other option, return "reaction-less" TS
        else:
            best_ts = None
            best_label = None
            best_f_bar = 100000.00
            best_r_bar = 100000.00
            for data in no_rxn:
                if data['r2ts_barrier'] < best_f_bar and data['ts_geom'] is not None:
                    best_ts = data['ts_geom']
                    best_label = data['outcome']
                    best_f_bar = data['r2ts_barrier']
                    best_r_bar = data['p2ts_barrier']
            
            return best_ts, best_label, best_f_bar, best_r_bar


    def _save_results(self, irc_runs):
        """
        Record every IRC run on the TS conformer it started from, then summarize
        the reaction at this level of theory.

        Per TS (conformer.properties): 'irc_outcome', and the forward/reverse
        barriers in kcal/mol, oriented reactant -> product (an inverse_intended
        run has its IRC sides swapped back in scrape_data).

        Per reaction, keyed '<lot>_<software>': outcome_label is the label of
        the TS _get_final_results picks (intended > unintended > no reaction).
        barrier, reverse_barrier and dg_rxn come from that TS only if it is
        intended or inverse_intended -- i.e. the lowest intended forward
        barrier -- and are None otherwise.
        """
        for data in irc_runs.values():
            data['ts_geom'].properties['irc_outcome'] = data['outcome']
            data['ts_geom'].properties['forward_barrier_kcal_per_mol'] = data['r2ts_barrier']
            data['ts_geom'].properties['reverse_barrier_kcal_per_mol'] = data['p2ts_barrier']

        _, outcome, f_barrier, b_barrier = self._get_final_results(irc_runs)
        if outcome not in ("intended", "inverse_intended"):
            f_barrier = b_barrier = None

        key = f"{self.config.lot}_{self.config.software}"
        self.rxn.outcome_label[key] = outcome
        self.rxn.barrier[key] = f_barrier
        self.rxn.reverse_barrier[key] = b_barrier
        # dG(R -> P) = G(P) - G(R) = forward barrier - reverse barrier.
        self.rxn.dg_rxn[key] = None if f_barrier is None else f_barrier - b_barrier


class PysisyphusIRCValCalculator(IRCValTask):
    # Messages pysisyphus prints when an IRC direction stops converged
    # (irc/IRC.py). The other stops -- "Energy increased!", "rms(grad) below
    # hard threshold." and "IRC steps exceeded. Stopping." -- are not.
    IRC_CONVERGED_MSGS = ("Integrator indicated convergence!", "rms(grad) converged!", "Energy converged!")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.image_name = pysis_image(self.config.lot)

    def generate_input(self):
        initial_guesses = self._initial_guesses()

        # Write inputs for each guess
        for i, conf in enumerate(initial_guesses):
            idx = i + 1
            guess_dir = self.scratch_dir / f"irc_run{idx}"
            os.makedirs(guess_dir, exist_ok=True)
            xyz_file = guess_dir / f"ts_opt_{idx}.xyz"
            inp_path = guess_dir / f"irc_{idx}_input.yaml"
            
            # Write XYZs
            with open(xyz_file, "w") as f:
                f.write(conf.to_xyz_string())
            
            # Write a Pysisyphus input file for GSM
            self._write_pysis_irc_input(inp_path, f"ts_opt_{idx}.xyz")

    def write_submission_script(self):
        """
        Creates a sequential runner script for inside the container, 
        and a host submission script to launch the container.
        """
        # ---------------------------------------------------------
        # 1. The INNER Script (Runs inside the Docker container)
        # ---------------------------------------------------------
        inner_script_path = self.scratch_dir / "run_pysis_inner.sh"

        with open(inner_script_path, "w") as f:
            f.write("#!/bin/bash\n\n")
            f.write(f"export OMP_NUM_THREADS={self.config.n_cpus}\n")
            f.write(f"export MKL_NUM_THREADS={self.config.n_cpus}\n\n")
            f.write("echo 'Starting YARP serial IRC execution...'\n\n")
            
            for i in range(1, self._get_num_runs() + 1):
                f.write(f"echo '--- Running IRC {i} ---'\n")
                # The container mounts self.scratch_dir to /work
                f.write(f"cd /work/irc_run{i}\n") 
                
                # Execute pysis within the specific folder, saving logs locally
                log = self._log_prefix(f"irc_run{i}")
                f.write(f"pysis irc_{i}_input.yaml > {log}irc_{i}.log 2> {log}irc_{i}.err\n")
                f.write(f"echo '--- Finished IRC {i} ---'\n\n")
                
        # Make executable
        inner_script_path.chmod(0o755)

        # ---------------------------------------------------------
        # 2. The OUTER Script (Runs on the Host / Job Manager)
        # ---------------------------------------------------------
        submit_script_path = self.scratch_dir / "submit_irc.sh"
        
        # Pulls the docker prefix (e.g., 'docker run --rm -v /scratch:/work -u UID:GID yarp_pysisyphus')
        prefix = self.get_container_prefix(self.image_name, str(self.scratch_dir))
        
        with open(submit_script_path, "w") as f:
            f.write("#!/bin/bash\n")
            self.write_scheduler_headers(f)
            f.write(f"{prefix} bash /work/run_pysis_inner.sh\n")
            
        submit_script_path.chmod(0o755)
        
        # Return the outer script for the Job Manager to execute
        return str(submit_script_path)

    def _is_run_successful(self, i: int) -> bool:
        """Helper method to validate if a specific Pysisyphus IRC run completed successfully."""
        run_dir = self.scratch_dir / f"irc_run{i}"
        log_file = run_dir / f"irc_{i}.log"
        backward_xyz_file = run_dir / "backward_end_opt.xyz"
        forward_xyz_file = run_dir / "forward_end_opt.xyz"

        # 1. File existence check
        if not (log_file.exists() and backward_xyz_file.exists() and forward_xyz_file.exists()):
            return False

        # 2. Log file termination check
        with open(log_file, "r") as f:
            log_text = f.read()

        if "Wrote optimized end-geometries and TS to" not in log_text or "pysisyphus run took" not in log_text:
            return False

        # 3. Convergence check: pysisyphus also writes both end geometries when
        #    an IRC direction or an end optimization stopped unconverged. Both
        #    directions must stop on a converged message, and both end
        #    optimizations must print "Converged!".
        n_irc_converged = sum(log_text.count(msg) for msg in self.IRC_CONVERGED_MSGS)
        if n_irc_converged < 2 or log_text.count("Converged!") < 2:
            return False

        # 4. Free energy check: barriers are dG, so the TS and both ends need a G
        if None in self._get_barriers(log_file):
            return False

        return True

    def check_output(self) -> bool:
        num_runs = self._get_num_runs()
        if num_runs == 0:
            return False # No runs found at all!

        one_successful = False
        for i in range(1, num_runs + 1):
            if self._is_run_successful(i):
                one_successful = True
            else:
                print(f"     * Run {i} failed or did not finish successfully.")
        
        return one_successful

    def scrape_data(self) -> bool:
        # Pull out barriers and outcome labels for all IRC runs
        initial_guesses = self._initial_guesses()
        irc_runs = dict()
        num_runs = self._get_num_runs()
        for i in range(1, num_runs + 1):
            # Skip scraping for this index if the run failed!
            if not self._is_run_successful(i):
                continue

            run_dir = self.scratch_dir / f"irc_run{i}"

            log_file = run_dir / f"irc_{i}.log"

            # End 1 is SUPPOSED to be the reactant; end 2 is SUPPOSED to be the product
            end1_barrier, end2_barrier = self._get_barriers(log_file)

            # End 1: where the "backward" leg stopped (pysisyphus calls it "Right")
            # Think "backwards" from the TS geometry, so hopefully the reactant if "intended"
            end1_xyz_file = run_dir / "backward_end_opt.xyz"
            end1_elements, end1_geometry = self._parse_opt_geo(end1_xyz_file)
            end1_adj_mat = table_generator(end1_elements, end1_geometry)

            # End 2: where the "forward" leg stopped (pysisyphus calls it "Left")
            # Think "forwards" from the TS geometry, so hopefully the product if "intended"
            end2_xyz_file = run_dir / "forward_end_opt.xyz"
            end2_elements, end2_geometry = self._parse_opt_geo(end2_xyz_file)
            end2_adj_mat = table_generator(end2_elements, end2_geometry)

            irc_outcome = self._get_rxn_label(forward=end2_adj_mat, backward=end1_adj_mat)

            if irc_outcome == 'inverse_intended': # came back flipped: end 1 is the product
                r2ts = end2_barrier
                p2ts = end1_barrier
            else: # came back as expected: end 1 is the reactant (unintended runs just keep this order)
                r2ts = end1_barrier
                p2ts = end2_barrier

            target_ts = initial_guesses[i - 1]
            irc_runs[i] = {
                "outcome": irc_outcome,
                "ts_geom": target_ts,
                "r2ts_barrier": r2ts, # will become forward barrier of reaction
                "p2ts_barrier": p2ts # will become reverse barrier of reaction
            }
            print(f"     * TS {i} validated: {irc_outcome} with barrier of {r2ts} kcal/mol")
        
        self._save_results(irc_runs)

        return True

    def cleanup(self):
        """
        Per run dir: keep yaml input, log, IRC endpoint geometries, and the xtb
        outputs in qm_calcs/ that hold a G (the source of the barriers); delete
        the rest, including the input TS xyz and all other xTB files.
        """
        num_runs = self._get_num_runs()
        for i in range(1, num_runs + 1):
            run_dir = self.scratch_dir / f"irc_run{i}"
            if not run_dir.exists():
                continue
            if self.config.keep_crash_logs and not self._is_run_successful(i):
                continue
            keep = {f"irc_{i}_input.yaml", f"irc_{i}.log", "forward_end_opt.xyz", "backward_end_opt.xyz"}
            for item in run_dir.iterdir():
                if item.name == "qm_calcs":
                    for calc_file in item.iterdir():
                        if not (calc_file.name.endswith(".xtb.out") and "FREE ENERGY" in self._read_xtb_energies(calc_file)):
                            calc_file.unlink()
                elif item.name not in keep:
                    if item.is_file():
                        item.unlink()
                    elif item.is_dir():
                        shutil.rmtree(item)

    def _write_pysis_irc_input(self, input_path, input_geo_xyz):
        # Make sure lot is xTB (ERM: We'll make this more robust later! Hopefully!)
        lot = self.config.lot.lower()

        # Write the file! Yay, YAML friend!
        with open(input_path, 'a') as f:
            # set geom block
            f.write(f'geom:\n type: cart\n fn: {input_geo_xyz}\n')

            # set calc block
            # ERM: I left out the option for solvent,
            # because what I saw in classy YARP didn't make sense to me...
            for line in pysis_xtb_calc_lines(lot, self.config):
                f.write(line)

            # set irc block; max_cycles caps the IRC steps here and the end
            # optimizations below (pysisyphus' own IRC default is 125)
            f.write(f'irc:\n type: eulerpc\n forward: True\n backward: True\n downhill: False\n max_cycles: {self.config.max_cycles}\n')

            # set endopt block; do_hess makes xtb print G for both ends (see _get_barriers)
            f.write(f'endopt:\n fragments: False\n do_hess: True\n thresh: {self.config.conv_thresh}\n max_cycles: {self.config.max_cycles}\n')

    def _parse_opt_geo(self, xyz_file):
        opt_elements, opt_geo = xyz_parse(xyz_file, multiple=False)
        return opt_elements, opt_geo

    def _get_barriers(self, log_file):
        """
        Returns end 1 (reactant side) and end 2 (product side) dG barriers
        in units of kcal per mol, or (None, None) if any G is missing

        The barriers in pysisyphus's log are electronic (dE). G comes from xtb,
        which prints it whenever pysisyphus asks it for a Hessian: at the TS to
        start the IRC, and at both ends because of `do_hess: True`.
        """
        with open(log_file, "r") as f:
            log_text = f.read()

        # Electronic energies (Eh) from the table at the end of the log
        energies = dict(re.findall(r"^\s*(TS|back|forw)\S*\s+(-\d+\.\d+)\s*$", log_text, re.MULTILINE))

        calc_dir = log_file.parent / "qm_calcs"
        ts_g = self._get_free_energy(calc_dir, "irc", energies.get("TS"))
        end1_g = self._get_free_energy(calc_dir, "backward_end", energies.get("back"))
        end2_g = self._get_free_energy(calc_dir, "forward_end", energies.get("forw"))
        if None in (ts_g, end1_g, end2_g):
            return None, None

        return (ts_g - end1_g) * Constants.ha2kcalmol, (ts_g - end2_g) * Constants.ha2kcalmol

    def _get_free_energy(self, calc_dir, name, energy):
        """
        G (Eh) of one structure, from the xtb output `<name>_*.xtb.out` that has
        one, or None. Its electronic energy must be the one in pysisyphus's log
        (6 decimals), so an output left by an earlier attempt isn't used.
        """
        if energy is None:
            return None

        for out_file in sorted(calc_dir.glob(f"{name}_*.xtb.out")):
            values = self._read_xtb_energies(out_file)
            if "FREE ENERGY" in values and abs(float(values["ENERGY"]) - float(energy)) < 1e-6:
                return float(values["FREE ENERGY"])

        return None

    def _read_xtb_energies(self, out_file):
        """xtb's final 'ENERGY' and, if it computed a Hessian, 'FREE ENERGY' (Eh, as text)"""
        return dict(re.findall(r"TOTAL (ENERGY|FREE ENERGY)\s+(-\d+\.\d+) Eh", out_file.read_text(errors="replace")))

class OrcaIRCValCalculator(IRCValTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # ERM: Add a failure check here if the user hasn't built these already
        if self.job_manager.container == "docker":
            self.image_name = "orca:6.0.1"
        elif self.job_manager.container == "apptainer" or self.job_manager.container == "singularity":
            self.image_name = "orca_6.0.1.sif"

    def generate_input(self):
        initial_guesses = self._initial_guesses()

        # Write inputs for each guess
        for i, conf in enumerate(initial_guesses):
            idx = i + 1
            guess_dir = self.scratch_dir / f"irc_run{idx}"
            os.makedirs(guess_dir, exist_ok=True)
            xyz_file = guess_dir / f"ts_opt_{idx}.xyz"
            inp_path = guess_dir / f"irc_{idx}.inp"
            
            # Write XYZs
            with open(xyz_file, "w") as f:
                f.write(conf.to_xyz_string())
            
            # Write a ORCA input file for IRC
            self._write_orca_irc_input(inp_path, f"ts_opt_{idx}.xyz")

    def write_submission_script(self):
        """
        Creates a sequential runner script for inside the container, 
        and a host submission script to launch the container.
        """
        # ---------------------------------------------------------
        # 1. The INNER Script (Runs inside the Docker container)
        # ---------------------------------------------------------
        inner_script_path = self.scratch_dir / "run_orca_inner.sh"
        
        with open(inner_script_path, "w") as f:
            f.write("#!/bin/bash\n\n")
            f.write("echo 'Starting YARP serial IRC execution...'\n\n")
            
            for i in range(1, self._get_num_runs() + 1):
                f.write(f"echo '--- Running IRC {i} ---'\n")
                # The container mounts self.scratch_dir to /work
                f.write(f"cd /work/irc_run{i}\n") 
                
                # Execute orca within the specific folder, saving logs locally
                f.write(f"orca=$(which orca)\n")
                log = self._log_prefix(f"irc_run{i}")
                f.write(f"$orca irc_{i}.inp > {log}irc_{i}.out 2> {log}irc_{i}.err\n")
                f.write(f"echo '--- Finished IRC {i} ---'\n\n")
                
        # Make executable
        inner_script_path.chmod(0o755)

        # ---------------------------------------------------------
        # 2. The OUTER Script (Runs on the Host / Job Manager)
        # ---------------------------------------------------------
        submit_script_path = self.scratch_dir / "submit_irc.sh"

        prefix = self.get_container_prefix(self.image_name, str(self.scratch_dir))
        
        with open(submit_script_path, "w") as f:
            f.write("#!/bin/bash\n")
            self.write_scheduler_headers(f)
            f.write(f"{prefix} bash /work/run_orca_inner.sh\n")
            
        submit_script_path.chmod(0o755)
        
        # Return the outer script for the Job Manager to execute
        return str(submit_script_path)

    def _is_run_successful(self, i: int) -> bool:
        """Helper method to validate if a specific ORCA IRC run completed successfully."""
        run_dir = self.scratch_dir / f"irc_run{i}"
        log_file = run_dir / f"irc_{i}.out"
        backward_xyz_file = run_dir / f"irc_{i}_IRC_B.xyz"
        forward_xyz_file = run_dir / f"irc_{i}_IRC_F.xyz"

        # 1. File existence check
        if not (log_file.exists() and backward_xyz_file.exists() and forward_xyz_file.exists()):
            return False

        # 2. Log file termination check
        with open(log_file, "r") as f:
            log_text = f.read()

        # ORCA prints the message once per direction, and a direction stopped
        # at MaxIter still terminates normally, so both must be there
        if log_text.count("THE IRC HAS CONVERGED") < 2 or "ORCA TERMINATED NORMALLY" not in log_text:
            return False

        return True

    def check_output(self) -> bool:
        num_runs = self._get_num_runs()
        if num_runs == 0:
            return False # No runs found at all!

        one_successful = False
        for i in range(1, num_runs + 1):
            if self._is_run_successful(i):
                one_successful = True
            else:
                print(f"     * Run {i} failed or did not finish successfully.")
        
        return one_successful

    def scrape_data(self) -> bool:
        # Pull out barriers and outcome labels for all IRC runs
        # NOTE: ORCA barriers do NOT come from the IRC. They come from the optimized reactant,
        # product and TS, which we already know by name, so there is never anything to flip.
        # The IRC is only used to get the label.

        # Located already optimized reactant/product conformers
        expected_rp = f"rpopt_{self.config.lot}_{self.config.software}"
        gibbs_r = self.rxn.reactant.conformers[expected_rp].properties['gibbs_free_energy_kcal_per_mol']
        gibbs_p = self.rxn.product.conformers[expected_rp].properties['gibbs_free_energy_kcal_per_mol']

        initial_guesses = self._initial_guesses()
        irc_runs = dict()
        num_runs = self._get_num_runs()
        for i in range(1, num_runs + 1):
            # Skip scraping for this index if the run failed!
            if not self._is_run_successful(i):
                continue

            run_dir = self.scratch_dir / f"irc_run{i}"

            # Locate TS geometry used to seed this IRC run
            target_ts = initial_guesses[i - 1]
            gibbs_ts = target_ts.properties['gibbs_free_energy_kcal_per_mol']

            # Compute barriers from TS and RP optimization conformer results
            r2ts = gibbs_ts - gibbs_r
            p2ts = gibbs_ts - gibbs_p

            # End 1: where the IRC's "backward" leg stopped, SUPPOSED to be the reactant
            end1_xyz_file = run_dir / f"irc_{i}_IRC_B.xyz"
            end1_elements, end1_geometry = self._parse_opt_geo(end1_xyz_file)
            end1_adj_mat = table_generator(end1_elements, end1_geometry)

            # End 2: where the IRC's "forward" leg stopped, SUPPOSED to be the product
            end2_xyz_file = run_dir / f"irc_{i}_IRC_F.xyz"
            end2_elements, end2_geometry = self._parse_opt_geo(end2_xyz_file)
            end2_adj_mat = table_generator(end2_elements, end2_geometry)

            irc_outcome = self._get_rxn_label(forward=end2_adj_mat, backward=end1_adj_mat)

            irc_runs[i] = {
                "outcome": irc_outcome,
                "ts_geom": target_ts,
                "r2ts_barrier": r2ts, # will become forward barrier of reaction
                "p2ts_barrier": p2ts # will become reverse barrier of reaction
            }
            print(f"     * TS {i} validated: {irc_outcome} with barrier of {r2ts} kcal/mol")
        
        self._save_results(irc_runs)

        return True

    def cleanup(self):
        """Per run dir: keep inp, output log, and IRC endpoint geometries; delete input TS xyz, .gbw, .densities, etc."""
        num_runs = self._get_num_runs()
        for i in range(1, num_runs + 1):
            run_dir = self.scratch_dir / f"irc_run{i}"
            if not run_dir.exists():
                continue
            if self.config.keep_crash_logs and not self._is_run_successful(i):
                continue
            keep = {f"irc_{i}.inp", f"irc_{i}.out", f"irc_{i}_IRC_F.xyz", f"irc_{i}_IRC_B.xyz"}
            for item in run_dir.iterdir():
                if item.name not in keep:
                    if item.is_file():
                        item.unlink()
                    elif item.is_dir():
                        shutil.rmtree(item)

    def _write_orca_irc_input(self, input_path, input_geo_xyz):

        # Write the file!
        with open(input_path, 'a') as f:
            # set keywords for level of theory
            f.write(f'! {self.config.lot}\n\n')

            # set keywords to specify IRC calculation
            f.write(f'! IRC\n\n')

            # set parallelization and memory blocks
            f.write(f"%pal\n  nproc {self.config.n_cpus}\nend\n\n")
            f.write(f"%maxcore {self.config.mem_per_cpu}\n\n")

            # set scf opt block (ERM: Make this a user-set number one day?)
            f.write(f"%scf\n  MaxIter 200\nend\n\n")

            # set irc block
            f.write('%irc\n')
            f.write(f'  MaxIter {self.config.max_cycles}\n')
            f.write(f'  InitHess calc_anfreq\n')
            f.write('end\n\n')

            # set XYZ input file
            f.write(f'*xyzfile {self.config.charge} {self.config.multiplicity} {input_geo_xyz}\n')
            f.write('\n# Never forget your bonus lines!!!\n')

    def _parse_opt_geo(self, xyz_file):
        opt_elements, opt_geo = xyz_parse(xyz_file, multiple=False)
        return opt_elements, opt_geo
