"""
Barrier-guided network exploration, one depth at a time. Use it through scripts/explore.sh.

    prepare   collect the finished depth (if any), enumerate the next one, create its xTB run folders
    start     start (or restart) the xTB drivers of the current depth, one tmux session per replica
    status    where the current depth stands, and the record totals
    collect   only read the finished runs of the current depth into the record
    auto      prepare -> start -> wait -> prepare ... until no new isomer is left (run inside tmux)

One depth:
  1. reactants ("seeds"): depth 1 the start molecule; later every single-molecule product of a
     reaction of the previous depth whose xTB IRC connects reactant and product in at least one
     replica ("validated"), and that was never a reactant before.
  2. break-2/form-2 enumeration from each seed with the settings of inputs/xtb.yaml, then the
     structure filter: products with a formal charge (zwitterions), a carbon lone pair (carbenes)
     or a 3- or 4-membered ring are dropped. Carbon monoxide is exempt.
  3. reactions already in the record (validated or not) are dropped: nothing is computed twice.
  4. the rest is run at xTB in N replicas: xtb/d<depth>_r<k>/ (CREST has no seed).

The record (record/):
  reactions.csv   every reaction ever submitted: depth, label per replica, validated or not, barrier
  isomers.csv     every isomer reached through a validated reaction, and whether it was explored from
  validated.pkl   the validated reactions as YARP objects with their xTB results (the replica with
                  the lowest barrier); also copied to xtb/validated/xtb.pkl, so that
                  "bash scripts/dft_01_prepare.sh <name> all validated" starts DFT from them
  reactions.json, isomers.json, state.json, depth_NN/   what the script itself reads back
"""
import argparse
import csv
import heapq
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from enumerate_closure import ENUM, expand, n_molecules, smiles          # noqa: E402
from yarp.yarpecule.graph.adjacency import compare_adjacency, graph_seps                    # noqa: E402
from yarp.yarpecule.yarpecule import yarpecule                           # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REC = ROOT / "record"
PROJECT = json.loads((ROOT / "project.json").read_text())
KEY = "xtb_pysisyphus"
GOOD = ("intended", "inverse_intended")
DONE, STOP = 3, 4                    # exit codes of "prepare": network complete / needs a decision


# ---------------------------------------------------------------- structure filter
def reject_reason(mol, small_rings=True, charges=True, carbenes=True):
    """None if the molecule(s) pass, else why not. Carbon monoxide fragments are exempt."""
    gs = graph_seps(mol.adj_mat)
    el = [e.lower() for e in mol.elements]
    exempt = set()
    for i in range(len(el)):
        frag = [j for j, d in enumerate(gs[i]) if d >= 0]
        if sorted(el[j] for j in frag) == ["c", "o"]:
            exempt.update(frag)
    bem = mol.bond_mats[0]
    for i, e in enumerate(el):
        if i in exempt:
            continue
        if charges and mol.fc[i] != 0:
            return "formal charge"
        if carbenes and e == "c" and bem[i][i] >= 2:
            return "carbene"
    if small_rings and any(len(r) < 5 for r in mol.rings):
        return "3- or 4-membered ring"
    return None


# ---------------------------------------------------------------- record I/O
def load(name, default):
    p = REC / name
    return json.loads(p.read_text()) if p.exists() else default


def save_record(state, reactions, isomers):
    REC.mkdir(exist_ok=True)
    for name, obj in (("state.json", state), ("reactions.json", reactions), ("isomers.json", isomers)):
        tmp = REC / (name + ".tmp")
        tmp.write_text(json.dumps(obj, indent=1))
        tmp.replace(REC / name)
    reps = sorted({k for r in reactions.values() for k in r.get("labels", {})})
    with open(REC / "reactions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["depth", "hash", "status", "reactant", "product", "product_molecules",
                    "xtb_barrier_kcal_mol", "xtb_reverse_barrier_kcal_mol", "best_replica"] + reps)
        for h, r in reactions.items():
            w.writerow([r["depth"], h, r["status"], r["reactant"], r["product"], r["product_molecules"],
                        r.get("barrier", ""), r.get("reverse_barrier", ""), r.get("best_replica", "")]
                       + [r.get("labels", {}).get(k, "") for k in reps])
    with open(REC / "isomers.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["depth_found", "hash", "smiles", "explored_from", "found_by_reaction", "lowest_xtb_barrier_to_it"])
        for h, m in isomers.items():
            w.writerow([m["depth"], h, m["smiles"], m["explored"], m.get("via", ""), m.get("barrier", "")])


def runs_of(state, depth):
    return state["runs"].get(str(depth), [])


def run_finished(run):
    f = ROOT / "xtb" / run / "yarp_loop.out"
    if not f.exists():
        return False
    return "Shutdown marker found" in f.read_text(errors="replace")[-2000:]


def session_alive(run):
    return subprocess.run(["tmux", "has-session", "-t", f"{PROJECT['name']}_xtb_{run}"],
                          capture_output=True).returncode == 0


# ---------------------------------------------------------------- collect
def collect(state, reactions, isomers, max_barrier=None):
    depth = state["depth"]
    if depth == 0 or depth in state["collected"]:
        return
    runs = runs_of(state, depth)
    unfinished = [r for r in runs if not run_finished(r)]
    if unfinished:
        sys.exit(f"depth {depth} is not finished: {', '.join(unfinished)}   (bash scripts/explore.sh status)")
    enumerated = pickle.load(open(REC / f"depth_{depth:02d}" / "reactions.pkl", "rb"))
    vfile = REC / "validated.pkl"
    validated = pickle.load(open(vfile, "rb")) if vfile.exists() else {}
    per_run = {}
    for run in runs:
        d = ROOT / "xtb" / run
        main = pickle.load(open(d / "xtb.pkl", "rb"))
        failed = pickle.load(open(d / "failed_rxns.pkl", "rb")) if (d / "failed_rxns.pkl").exists() else {}
        per_run[run] = ({str(k): v for k, v in main.items()}, {str(k) for k in failed})

    n_val = 0
    for h in enumerated:
        rec, best = reactions[h], None
        rec["labels"] = {}
        for run, (main, failed) in per_run.items():
            rep = run.split("_")[-1]
            if h in main:
                rxn = main[h]
                rec["labels"][rep] = (rxn.outcome_label or {}).get(KEY) or "no IRC result"
                b = rxn.min_barrier(KEY, labels=GOOD)
                if b is not None and (best is None or b < best[0]):
                    rev = min(c.properties["reverse_barrier_kcal_per_mol"] for c in rxn.ts_results(KEY).values()
                              if c.properties["irc_outcome"] in GOOD and c.properties["forward_barrier_kcal_per_mol"] == b)
                    best = (b, rev, rep, rxn)
            else:
                rec["labels"][rep] = "failed" if h in failed else "missing"
        if best:
            rec.update(status="validated", barrier=round(best[0], 2), reverse_barrier=round(best[1], 2), best_replica=best[2])
            validated[h] = best[3]
            n_val += 1
        else:
            rec["status"] = "not validated"

    # new isomers: single-molecule products of validated reactions (optionally under a barrier)
    seeds = []
    for h, rxn in enumerated.items():
        rec = reactions[h]
        if rec["status"] != "validated" or rec["product_molecules"] != 1:
            continue
        # The seed must carry coordinates on its OWN bonding: YARP starts the reactant pre-optimization
        # from them and rejects the reaction if the graph changes. The enumerated product still has the
        # parent's coordinates; the finished run stored a geometry of the product graph, so take that.
        p = validated[h].product.graph
        ph = str(p.hash)
        if ph not in isomers and not compare_adjacency(p.elements, p.geo, p.adj_mat)[0]:
            print(f"   no geometry matching its own graph for {rec['product']} (reaction {h}); not used as a reactant", flush=True)
            continue
        if ph in isomers:
            if isomers[ph]["depth"] == depth and rec["barrier"] < isomers[ph].get("barrier", 1e9):
                isomers[ph].update(barrier=rec["barrier"], via=h)      # a lower route to an isomer of this depth
            continue
        if max_barrier is not None and rec["barrier"] > max_barrier:
            continue
        isomers[ph] = {"smiles": smiles(p), "depth": depth, "explored": False, "via": h, "barrier": rec["barrier"]}
        seeds.append(p)
    pickle.dump(seeds, open(REC / f"depth_{depth:02d}" / "new_isomers.pkl", "wb"))
    pickle.dump(validated, open(vfile, "wb"))
    (ROOT / "xtb" / "validated").mkdir(exist_ok=True)
    shutil.copyfile(vfile, ROOT / "xtb" / "validated" / "xtb.pkl")
    state["collected"].append(depth)
    save_record(state, reactions, isomers)
    print(f"depth {depth} collected: {len(enumerated)} reactions, {n_val} validated by xTB IRC, "
          f"{len(seeds)} new isomers  (record: {len(validated)} validated reactions in total)", flush=True)


def make_run(depth, run):
    """Create xtb/<run>/ for the reactions of one depth and initialize YARP there (submits nothing)."""
    pkl = REC / f"depth_{depth:02d}" / "reactions.pkl"
    n_expected = len(pickle.load(open(pkl, "rb")))
    base = yaml.safe_load((ROOT / "inputs" / "xtb.yaml").read_text())
    base["initialize"].pop("enumeration", None)
    base["initialize"]["initial_structure"] = {"source": str(pkl), "type": "yarp_pickle", "mode": "reaction"}
    rdir = ROOT / "xtb" / run
    rdir.mkdir(parents=True)
    (rdir / "input.yaml").write_text(yaml.safe_dump(base, sort_keys=False))
    with open(rdir / "init.out", "w") as out:
        rc = subprocess.run([sys.executable, "-m", "yarp.initialize_yarp", "input.yaml"], cwd=rdir, stdout=out, stderr=subprocess.STDOUT).returncode
    if rc or not (rdir / "STATUS.json").exists():
        tail = (rdir / "init.out").read_text().strip().splitlines()[-3:]
        sys.exit(f"yarp init failed in {rdir} (see init.out):\n" + "\n".join(tail))
    n = len(json.loads((rdir / "STATUS.json").read_text())["reactions"])
    if n != n_expected:
        sys.exit(f"{run}: YARP initialized {n} reactions, expected {n_expected}")


def ensure_runs(state):
    """Recreate run folders of the current, uncollected depth that were deleted. A folder that exists is never touched."""
    depth = state["depth"]
    if depth == 0 or depth in state["collected"]:
        return
    for run in runs_of(state, depth):
        if not (ROOT / "xtb" / run).exists():
            make_run(depth, run)
            print(f"xtb/{run} was missing: created it again from record/depth_{depth:02d}/reactions.pkl", flush=True)


# ---------------------------------------------------------------- DFT view (for --dft)
DFT_KEY = f"{PROJECT.get('dft_lot', 'B3LYP D3BJ 6-31+G*')}_orca"
GOOD_DFT = ("intended", "inverse_intended")
LEDGER = "early_enumeration.tsv"
LEDGER_COLS = ["isomer_hash", "smiles", "depth_found", "xtb_barrier_to_it", "dft_status", "dft_highest_barrier_on_the_way",
               "dft_steps_from_start", "enumerated", "new_reactions", "first_enumerated_at", "last_checked"]


def flat(smi):
    """SMILES without stereochemistry, fragments sorted (the key species are matched by across runs)."""
    parts = []
    for part in smi.split("."):
        mol = Chem.MolFromSmiles(part)
        if mol is None:
            return smi
        Chem.RemoveStereochemistry(mol)
        parts.append(Chem.MolToSmiles(mol))
    return ".".join(sorted(parts))


def dft_view(run_dirs):
    """
    What the DFT runs say so far. Returns (reach, producers):
      reach      {flat SMILES: (highest barrier on the way from the start molecule, number of steps)} for
                 every species reachable from the start through reactions with an IRC-validated DFT TS,
                 followed reactant -> product; barrier = G(TS) - G(reactant), lowest validated TS
      producers  {flat product SMILES: [(flat reactant SMILES, state)]} for every reaction in the runs;
                 state is "validated", "still out", "inconclusive" (a TS that was sent has no DFT IRC
                 outcome, or the reaction failed) or "unintended" (every TS judged, none intended)
    A reaction present in several runs is taken from the first run listed.
    """
    edges, producers, seen = {}, {}, set()
    for run in run_dirs:
        run = Path(run) if Path(run).is_absolute() else ROOT / run
        status = json.loads((run / "STATUS.json").read_text())
        rx = {str(k): v for k, v in pickle.load(open(run / status.get("reaction_output_file", "dft.pkl"), "rb")).items()}
        if (run / "failed_rxns.pkl").exists():
            rx.update({str(k): v for k, v in pickle.load(open(run / "failed_rxns.pkl", "rb")).items()})
        for h, rxn in rx.items():
            if h in seen:
                continue
            seen.add(h)
            entry = status["reactions"].get(h, {})
            r_key, p_key = flat(smiles(rxn.reactant.graph)), flat(smiles(rxn.product.graph))
            r_conf = rxn.reactant.conformers.get(f"rpopt_{DFT_KEY}")
            g_r = r_conf.properties.get("gibbs_free_energy_kcal_per_mol") if r_conf is not None else None
            ts = [c for k, c in rxn.ts_geom.items() if k.endswith(f"tsopt_{DFT_KEY}")]
            good = [c.properties["gibbs_free_energy_kcal_per_mol"] - g_r for c in ts
                    if c.properties.get("irc_outcome") in GOOD_DFT and g_r is not None]
            n_sent = sum("tsopt_xtb_pysisyphus" in k and c.is_valid_ts() for k, c in rxn.ts_geom.items())
            if good:
                state = "validated"
                edges.setdefault(r_key, {})[p_key] = min(min(good), edges.get(r_key, {}).get(p_key, 1e9))
            elif not entry.get("failed") and any(t["status"] in ("submitted", "ready", "pending")
                                                 for k, t in entry.get("tasks", {}).items() if k.startswith("hl_")):
                state = "still out"
            elif entry.get("failed") or len(ts) < n_sent or any(c.properties.get("irc_outcome") is None for c in ts):
                state = "inconclusive"
            else:
                state = "unintended"
            producers.setdefault(p_key, []).append((r_key, state))
    start = flat(PROJECT["smiles"])
    reach, heap = {start: (0.0, 0)}, [(0.0, 0, start)]
    while heap:
        top, steps, node = heapq.heappop(heap)
        if (top, steps) > reach[node]:
            continue
        for product, barrier in edges.get(node, {}).items():
            cost = (max(top, barrier), steps + 1)
            if product not in reach or cost < reach[product]:
                reach[product] = cost
                if "." not in product:
                    heapq.heappush(heap, (cost[0], cost[1], product))
    return reach, producers


def dft_reason(key, reach, producers):
    """Why an isomer has no DFT-validated route from the start molecule yet."""
    states = producers.get(key, [])
    if any(st == "validated" for _, st in states):
        return "not yet: its step is DFT-validated, but the reactant of that step is not reachable from the start at DFT"
    if any(st == "still out" for _, st in states):
        return "not yet: DFT for the reaction leading to it is still running"
    if any(st == "inconclusive" for _, st in states):
        return "not yet: DFT inconclusive (a TS has no IRC outcome: job lost, not converged, or failed)"
    if states:
        return "no: every DFT TS of the reaction leading to it has an unintended IRC"
    return "not yet: the reaction leading to it is not in these DFT runs"


def write_ledger(candidates, isomers, reach, producers, enumerated_counts):
    """record/early_enumeration.tsv: every isomer waiting to be explored from, and what was done with it."""
    path, now = REC / LEDGER, time.strftime("%F %T")
    earlier = {}
    if path.exists():
        for row in csv.DictReader(open(path), delimiter="\t"):
            earlier[row["isomer_hash"]] = row
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LEDGER_COLS, delimiter="\t")
        w.writeheader()
        for m in candidates:
            h = str(m.hash); info = isomers[h]; key = flat(info["smiles"])
            done = h in enumerated_counts
            first = earlier.get(h, {}).get("first_enumerated_at") or (now if done else "")
            w.writerow({
                "isomer_hash": h, "smiles": info["smiles"], "depth_found": info["depth"], "xtb_barrier_to_it": info.get("barrier", ""),
                "dft_status": "confirmed: DFT-validated route from the start molecule" if key in reach else dft_reason(key, reach, producers),
                "dft_highest_barrier_on_the_way": f"{reach[key][0]:.1f}" if key in reach else "",
                "dft_steps_from_start": reach[key][1] if key in reach else "",
                "enumerated": "yes" if done else "no", "new_reactions": enumerated_counts.get(h, ""),
                "first_enumerated_at": first, "last_checked": now})
    return path


# ---------------------------------------------------------------- prepare
def prepare(args):
    state = load("state.json", {"depth": 0, "runs": {}, "collected": []})
    reactions, isomers = load("reactions.json", {}), load("isomers.json", {})
    ensure_runs(state)
    collect(state, reactions, isomers, args.max_barrier)
    depth = state["depth"] + 1
    ENUM.update(yaml.safe_load((ROOT / "inputs" / "xtb.yaml").read_text())["initialize"]["enumeration"])

    if depth == 1:
        start = yarpecule(PROJECT["smiles"], mode="yarp")
        isomers[str(start.hash)] = {"smiles": smiles(start), "depth": 0, "explored": False}
        seeds = [start]
    else:
        # every isomer found so far and not explored from yet (normally all from the previous depth; with
        # --dft, isomers held back earlier because DFT had not confirmed them come up again here)
        seeds, taken = [], set()
        for d in range(1, depth):
            f = REC / f"depth_{d:02d}" / "new_isomers.pkl"
            for m in (pickle.load(open(f, "rb")) if f.exists() else []):
                if str(m.hash) not in taken:
                    taken.add(str(m.hash)); seeds.append(m)
    seeds = [m for m in seeds if not isomers[str(m.hash)]["explored"]]
    if not seeds:
        print(f"NETWORK COMPLETE: depth {depth - 1} gave no new isomer. See record/.", flush=True)
        return DONE
    candidates, reach, producers = list(seeds), None, None
    if args.dft:
        reach, producers = dft_view(args.dft)
        seeds = [m for m in candidates if flat(isomers[str(m.hash)]["smiles"]) in reach]
        print(f"DFT view ({', '.join(args.dft)}): {len(seeds)} of {len(candidates)} waiting isomers have a DFT-validated "
              f"route from the start molecule; the other {len(candidates) - len(seeds)} are held back (see record/{LEDGER})", flush=True)
        if not seeds:
            write_ledger(candidates, isomers, reach, producers, {})
            print("Nothing to enumerate from yet.", flush=True)
            return STOP

    t0 = time.time()
    with Pool(args.procs, maxtasksperchild=20) as pool:
        results = {r[0]: r for r in pool.imap_unordered(expand, seeds, chunksize=1)}
    new, dropped, known, per_seed = {}, {}, 0, {}
    for m in seeds:
        _, rxns, _, _, err = results[m.hash]
        if err:
            sys.exit(f"enumeration failed for {smiles(m)}: {err}")
        per_seed[str(m.hash)] = 0
        for r in rxns:
            h = str(r.hash)
            why = reject_reason(r.product.graph)
            if why:
                dropped[why] = dropped.get(why, 0) + 1
            elif h in reactions:
                known += 1
            elif h not in new:
                new[h] = r
                per_seed[str(m.hash)] += 1
    if args.dft:
        write_ledger(candidates, isomers, reach, producers, per_seed)
    if args.enumerate_only:
        # look-ahead: write what this depth would contain; create no run, change nothing in the record
        edir = REC / f"depth_{depth:02d}_early"
        edir.mkdir(parents=True, exist_ok=True)
        pickle.dump(new, open(edir / "reactions.pkl", "wb"))
        with open(edir / "reactions.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["hash", "reactant", "product", "product_molecules"])
            for h, r in new.items():
                w.writerow([h, smiles(r.reactant.graph), smiles(r.product.graph), n_molecules(r.product.graph)])
        n_frag = sum(n_molecules(r.product.graph) > 1 for r in new.values())
        line = (f"{time.strftime('%F %T')}  depth {depth} (enumeration only): {len(seeds)} reactant(s) -> {len(new)} new reactions "
                f"({len(new) - n_frag} to single molecules, {n_frag} to fragments) in {time.time() - t0:.0f} s; "
                f"already in the record: {known}; filtered out: {dropped or 'none'}")
        with open(edir / "summary.txt", "a") as fh:
            fh.write(line + "\n")
        print(line, flush=True)
        print(f"written to record/{edir.name}/ (reactions.pkl, reactions.csv, summary.txt). No run folder was created "
              f"and the record was not changed.", flush=True)
        return 0
    print(f"depth {depth}: {len(seeds)} reactant(s) -> {len(new)} new reactions in {time.time() - t0:.0f} s  "
          f"(already in the record: {known}; filtered out: {dropped or 'none'})", flush=True)
    if not new:
        for m in seeds:
            isomers[str(m.hash)]["explored"] = True
        save_record(state, reactions, isomers)
        print(f"NETWORK COMPLETE: no new reaction at depth {depth}. See record/.", flush=True)
        return DONE
    if len(new) > args.max_reactions and not args.force:
        print(f"STOPPED: {len(new)} reactions x {args.replicas} replicas is above --max-reactions {args.max_reactions}. "
              f"Nothing was created. To go ahead:  bash scripts/explore.sh prepare --force", flush=True)
        save_record(state, reactions, isomers)      # the collected depth is kept
        return STOP

    ddir = REC / f"depth_{depth:02d}"
    ddir.mkdir(parents=True, exist_ok=True)
    pickle.dump(new, open(ddir / "reactions.pkl", "wb"))
    runs = [f"d{depth}_r{k}" for k in range(1, args.replicas + 1)]
    for run in runs:
        make_run(depth, run)
    for h, r in new.items():
        reactions[h] = {"depth": depth, "status": "submitted", "reactant": smiles(r.reactant.graph),
                        "product": smiles(r.product.graph), "product_molecules": n_molecules(r.product.graph)}
    for m in seeds:
        isomers[str(m.hash)]["explored"] = True
    state["depth"] = depth
    state["runs"][str(depth)] = runs
    save_record(state, reactions, isomers)
    print(f"created {', '.join('xtb/' + r for r in runs)} ({len(new)} reactions each). Next:  bash scripts/explore.sh start", flush=True)
    return 0


def redo(args=None):
    """Discard the current depth (not yet collected) and the collection of the one before, so that
    'prepare' / 'auto' collects the previous depth again and builds the current one afresh."""
    state = load("state.json", None)
    reactions, isomers = load("reactions.json", {}), load("isomers.json", {})
    d = state["depth"] if state else 0
    if d < 2 or d in state["collected"]:
        sys.exit("redo only applies to a current depth >= 2 that is not collected yet")
    alive = [r for r in runs_of(state, d) if session_alive(r)]
    if alive or subprocess.run(["tmux", "has-session", "-t", f"{PROJECT['name']}_explore"], capture_output=True).returncode == 0:
        sys.exit("stop first:  bash scripts/explore.sh stop")
    for run in runs_of(state, d):
        shutil.rmtree(ROOT / "xtb" / run, ignore_errors=True)
    shutil.rmtree(REC / f"depth_{d:02d}", ignore_errors=True)
    for h in [h for h, r in reactions.items() if r["depth"] == d]:
        del reactions[h]
    for h in [h for h, m in isomers.items() if m["depth"] == d - 1]:
        del isomers[h]                                   # collecting depth d-1 again adds them back
    state["runs"].pop(str(d), None)
    state["depth"] = d - 1
    state["collected"] = [c for c in state["collected"] if c != d - 1]
    save_record(state, reactions, isomers)
    print(f"depth {d} discarded; depth {d - 1} will be collected again. Next:  bash scripts/explore.sh auto")
    return 0


# ---------------------------------------------------------------- start / status / auto
def start(args=None):
    state = load("state.json", None)
    if not state or state["depth"] == 0:
        sys.exit("nothing prepared yet:  bash scripts/explore.sh prepare")
    if not have_ticket():
        sys.exit(f"no valid Kerberos ticket in this shell (KRB5CCNAME={os.environ.get('KRB5CCNAME')}); SGE would refuse every job")
    ensure_runs(state)
    for run in runs_of(state, state["depth"]):
        if run_finished(run):
            print(f"{run}: finished")
        elif session_alive(run):
            print(f"{run}: driver already running")
        else:
            subprocess.run(["bash", str(ROOT / "scripts" / "xtb_02_drive.sh"), run], check=True)
    return 0


def status(args=None):
    state = load("state.json", None)
    if not state:
        print("nothing prepared yet:  bash scripts/explore.sh prepare"); return 0
    reactions, isomers = load("reactions.json", {}), load("isomers.json", {})
    d = state["depth"]
    print(f"current depth: {d}   ({'collected' if d in state['collected'] else 'not collected yet'})")
    for run in runs_of(state, d):
        if not (ROOT / "xtb" / run / "STATUS.json").exists():
            print(f"  xtb/{run}: FOLDER MISSING (start or auto creates it again)"); continue
        s = json.loads((ROOT / "xtb" / run / "STATUS.json").read_text())
        last = {}
        for v in s["reactions"].values():
            st = list(v["tasks"].values())[-1]["status"]
            last[st] = last.get(st, 0) + 1
        st = "finished" if run_finished(run) else ("driver running" if session_alive(run) else "DRIVER NOT RUNNING")
        nfail = sum(bool(v.get("failed")) for v in s["reactions"].values())
        print(f"  xtb/{run}: {st}; reactions {len(s['reactions'])} ({nfail} marked failed); IRC task status {last}")
    by = {}
    for r in reactions.values():
        by[(r["depth"], r["status"])] = by.get((r["depth"], r["status"]), 0) + 1
    print("record, reactions (depth, status): count")
    for k in sorted(by):
        print(f"  depth {k[0]}  {k[1]:14s} {by[k]}")
    print(f"record, isomers: {len(isomers)} ({sum(not m['explored'] for m in isomers.values())} not explored from yet)")
    return 0


def have_ticket():
    """SGE refuses jobs when KRB5CCNAME does not point to a valid Kerberos ticket file."""
    return subprocess.run(["klist", "-s"], capture_output=True).returncode == 0


def auto(args):
    restarts, warned = {}, False
    while True:
        state = load("state.json", {"depth": 0, "runs": {}, "collected": []})
        ensure_runs(state)
        resume = state["depth"] > 0 and state["depth"] not in state["collected"] \
            and any(not run_finished(r) for r in runs_of(state, state["depth"]))
        if not resume:                                  # otherwise: pick up the unfinished depth
            rc = prepare(args)
            if rc in (DONE, STOP):
                return 0 if rc == DONE else rc
        while True:
            state = load("state.json", None)
            todo = [r for r in runs_of(state, state["depth"]) if not run_finished(r)]
            if not todo:
                break
            if not have_ticket():                       # qsub would be refused and the drivers would die
                if not warned:
                    print(f"[{time.strftime('%F %T')}] WAITING: no valid Kerberos ticket in this session "
                          f"(KRB5CCNAME={os.environ.get('KRB5CCNAME')}), so SGE would refuse every job. "
                          f"Stop this (bash scripts/explore.sh stop) and start 'auto' again from a fresh login shell.", flush=True)
                warned = True
                time.sleep(60)
                continue
            warned = False
            for run in todo:
                if not session_alive(run):
                    restarts[run] = restarts.get(run, 0) + 1
                    if restarts[run] > 4:          # first start + 3 restarts
                        sys.exit(f"{run}: the driver stopped {restarts[run] - 1} times without finishing. "
                                 f"Look at xtb/{run}/yarp_loop.out, fix, then:  bash scripts/explore.sh auto")
                    lock = ROOT / "xtb" / run / ".yarp_run.lock"
                    if lock.exists():
                        lock.unlink()               # no driver is alive for this run, so the lock is stale
                    print(f"[{time.strftime('%F %T')}] starting driver for {run} (start number {restarts[run]})", flush=True)
                    subprocess.run(["bash", str(ROOT / "scripts" / "xtb_02_drive.sh"), run], check=True)
            time.sleep(args.poll)
        print(f"[{time.strftime('%F %T')}] depth {state['depth']} finished", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "start", "status", "collect", "auto", "redo", "enumerate"])
    ap.add_argument("--dft", nargs="+", default=[], metavar="RUN",
                    help="DFT run folders (e.g. dft/d12): explore only from isomers with a DFT-validated route from the "
                         "start molecule; the others are held back and listed in record/early_enumeration.tsv")
    ap.add_argument("--enumerate-only", action="store_true",
                    help="prepare: only enumerate the next depth and write it to record/depth_NN_early/; no run, no record change")
    ap.add_argument("--replicas", type=int, default=3, help="xTB replicas per depth (default 3)")
    ap.add_argument("--max-reactions", type=int, default=1000, help="stop and ask if a depth has more new reactions than this (default 1000)")
    ap.add_argument("--force", action="store_true", help="go ahead above --max-reactions")
    ap.add_argument("--max-barrier", type=float, default=None, help="only explore from isomers reached with an xTB barrier at or below this (kcal/mol; default: no limit)")
    ap.add_argument("--procs", type=int, default=4, help="processes for the enumeration (default 4)")
    ap.add_argument("--poll", type=int, default=300, help="auto: seconds between checks (default 300)")
    args = ap.parse_args()
    if args.command == "collect":
        state = load("state.json", {"depth": 0, "runs": {}, "collected": []})
        reactions, isomers = load("reactions.json", {}), load("isomers.json", {})
        if state["depth"] in state["collected"]:
            print(f"depth {state['depth']} is already collected"); return 0
        collect(state, reactions, isomers, args.max_barrier)
        return 0
    if args.command == "enumerate":
        args.enumerate_only = True
    return {"prepare": prepare, "start": start, "status": status, "auto": auto, "redo": redo,
            "enumerate": prepare}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
