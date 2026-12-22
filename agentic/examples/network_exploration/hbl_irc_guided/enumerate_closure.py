"""
Enumerate reactions depth by depth until no new structural isomer of the start molecule appears.

    python scripts/enumerate_closure.py --out enum [--max-depth N] [--procs N] [--max-isomers N]

Depth 1 enumerates from the start molecule (SMILES in project.json). Every product that is a single
connected molecule is an isomer of the start; isomers not seen before are the reactants of the next
depth. Products made of several molecules ("degradants") are kept as reactions but never enumerated
from. Enumeration settings (mode, n_break/n_form, filters) are read from inputs/xtb.yaml, so they
are the ones YARP itself would use; the YARP functions called are the ones yarp.initialize_yarp calls.

Stops when a depth yields no new isomer, or at --max-depth / --max-isomers (then it says so).
Restartable: finished depths are read back from <out>/depth_NN.pkl.

Written to <out>/:
    depth_NN.pkl      {reaction hash: reaction} first found at that depth (reactant = an isomer)
    frontier_NN.pkl   isomers first found at depth NN (reactants of depth NN+1)
    reactions.pkl     all depths merged: the input for the xTB run (initial_structure: yarp_pickle)
    reactions.csv     depth, hash, reactant, product, number of product molecules
    isomers.csv       every isomer, the depth it first appeared at, formal-charge sum
    summary.txt       counts per depth
"""
import argparse
import csv
import json
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from yarp.reaction.enum import enumerate_products
from yarp.reaction.filters import filter_enum_products
from yarp.reaction.reaction import reaction
from yarp.yarpecule.yarpecule import yarpecule
from yarp.yarpecule.graph.adjacency import graph_seps

ENUM = {}


def n_molecules(mol):
    gs = graph_seps(mol.adj_mat)
    seen, n = set(), 0
    for i in range(len(gs)):
        if i not in seen:
            seen.update(j for j, d in enumerate(gs[i]) if d >= 0)
            n += 1
    return n


def smiles(mol):
    if getattr(mol, "canon_smi", None) is None:
        mol.get_smiles()
    return mol.canon_smi


def expand(mol):
    """All filtered reactions from one reactant. Runs in a worker process."""
    t0 = time.time()
    try:
        raw = enumerate_products(r_yp=mol, n_break=ENUM["n_break"], n_form=ENUM["n_form"], react=[],
                                 mode=ENUM["mode"], exhaustive=ENUM.get("exhaustive", False), verbose=False)
        f = ENUM.get("post_enum_filters", {})
        clean = filter_enum_products(raw, l_cutoff=f.get("lewis_score", 0.0), fc_cutoff=f.get("formal_charge", 2.0),
                                     ring_filter=f.get("ring_filter", False), verbose=False)
        out = []
        for prod in clean:
            try:
                out.append(reaction(mol, prod))
            except Exception as e:                       # one bad product must not lose the reactant
                print(f"   reaction() failed for a product of {smiles(mol)}: {e}", flush=True)
        return mol.hash, out, len(raw), time.time() - t0, None
    except Exception as e:
        return mol.hash, [], 0, time.time() - t0, repr(e)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder (created; relative to the project root)")
    ap.add_argument("--max-depth", type=int, default=50)
    ap.add_argument("--max-isomers", type=int, default=0, help="stop before a depth whose frontier would pass this total (0 = no limit)")
    ap.add_argument("--procs", type=int, default=1)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    project = json.loads((root / "project.json").read_text())
    ENUM.update(yaml.safe_load((root / "inputs" / "xtb.yaml").read_text())["initialize"]["enumeration"])
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"start {project['smiles']}  enumeration {ENUM}", flush=True)

    start = yarpecule(project["smiles"], mode="yarp")
    isomers = {start.hash: (0, start)}          # hash -> (depth first seen, yarpecule)
    reactions, rxn_depth = {}, {}
    frontier, lines, stop = [start], [], "no new isomer"

    for depth in range(1, args.max_depth + 1):
        if not frontier:
            break
        if args.max_isomers and len(isomers) > args.max_isomers:
            stop = f"--max-isomers {args.max_isomers} passed; {len(frontier)} isomers NOT enumerated from"
            break
        f_rxn, f_front = out / f"depth_{depth:02d}.pkl", out / f"frontier_{depth:02d}.pkl"
        t0 = time.time()
        if f_rxn.exists() and f_front.exists():
            new_rxns, new_iso = pickle.load(open(f_rxn, "rb")), pickle.load(open(f_front, "rb"))
            note = "read back"
        else:
            with Pool(args.procs, maxtasksperchild=20) as pool:
                results = list(pool.imap_unordered(expand, frontier, chunksize=1))
            results.sort(key=lambda r: [m.hash for m in frontier].index(r[0]))      # same order every time
            new_rxns, new_iso = {}, []
            for mol_hash, rxns, n_raw, dt, err in results:
                if err:
                    print(f"   ENUMERATION FAILED for {smiles(isomers[mol_hash][1])}: {err}", flush=True)
                for r in rxns:
                    key = str(r.hash)                    # the hash has no direction: B->A equals A->B
                    if key in reactions or key in new_rxns:
                        continue
                    new_rxns[key] = r
            for r in new_rxns.values():
                p = r.product.graph
                if n_molecules(p) == 1 and p.hash not in isomers and p.hash not in {m.hash for m in new_iso}:
                    new_iso.append(p)
            pickle.dump(new_rxns, open(f_rxn, "wb")); pickle.dump(new_iso, open(f_front, "wb"))
            note = f"{time.time() - t0:.0f} s"
        for key, r in new_rxns.items():
            reactions[key] = r; rxn_depth[key] = depth
        for m in new_iso:
            isomers[m.hash] = (depth, m)
        n_frag = sum(n_molecules(r.product.graph) > 1 for r in new_rxns.values())
        line = (f"depth {depth}: reactants {len(frontier)}, new reactions {len(new_rxns)} "
                f"(to isomers {len(new_rxns) - n_frag}, to several molecules {n_frag}), new isomers {len(new_iso)}, "
                f"totals: reactions {len(reactions)}, isomers {len(isomers)}  [{note}]")
        print(line, flush=True); lines.append(line)
        frontier = new_iso
    else:
        if frontier:
            stop = f"--max-depth {args.max_depth} reached; {len(frontier)} isomers NOT enumerated from"

    lines.append(f"stopped: {stop}")
    print(lines[-1], flush=True)
    pickle.dump(reactions, open(out / "reactions.pkl", "wb"))
    with open(out / "reactions.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["depth", "hash", "reactant", "product", "product_molecules"])
        for key, r in reactions.items():
            w.writerow([rxn_depth[key], key, smiles(r.reactant.graph), smiles(r.product.graph), n_molecules(r.product.graph)])
    with open(out / "isomers.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["depth_first_seen", "hash", "smiles", "sum_abs_formal_charge"])
        for h, (d, m) in isomers.items():
            w.writerow([d, h, smiles(m), int(sum(np.abs(m.fc)))])
    (out / "summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
