"""
Gated network exploration towards a target species (here H2SO3). Use it through scripts/explore.sh.

    pilot     enumerate depth 1, create xTB runs for the reference reactions only (inputs/network.yaml)
    prepare   collect finished depths, pass the gate, create the xTB runs of the next depth
    start     start (or restart) the xTB drivers of every unfinished run, one tmux session per run
    status    rewrite and print record/STATUS.md
    collect   only read finished depths into the record
    auto      prepare -> start -> wait -> collect -> prepare ... (run inside tmux; log record/auto.log)
    redo      discard the newest depth (not collected yet) so that it is built again

What one depth is
  reactants   every seed species alone and with each partner (OH, H2O, O2), as one YARP reactant
  enumeration concerted break-n/form-n for each n in enumeration.orders, plus break-1/form-0 for a radical
              seed on its own (enumeration.radical_fragmentation), Lewis filters, product filters
  runs        reactions are grouped by spin multiplicity (YARP uses one multiplicity per run):
              xtb/d<depth>_m<mult>_r<replica>/
  seeds       sulfur-containing product molecules (always neutral), see "the gate"

The gate (the xTB-IRC intervention), decided for every depth >= 2 and written to record/gate.json
  open        previous depth still running, its enumerated products are few (gate.max_open_seeds) and
              give <= N reactions: go on without waiting for xTB
  screened    wait for the previous depth; seeds = products of reactions whose xTB IRC connects
              reactant and product in at least one replica
  screened, trimmed        as screened, without the break/form orders that gate.trim_orders excludes
  ... barrier <= X         also only the seeds reached below X kcal/mol; X walks down gate.barrier_ladder
  ... budget               the lowest-barrier seeds first, as many as fit in N; the rest stay unexplored
                           and are candidates again at the next depth
  STOP        one seed alone is above N: nothing is created, record/DECISION_NEEDED.md lists the options

The record (record/)
  STATUS.md        one-page state for a person or a Claude session: runs, failures by step, gate
                   decisions, reference reactions, routes to the target        <- read this first
  ROUTES.md        validated routes from the start species to the target
  reactions.csv    every reaction ever submitted, its labels per run, barrier, whether validated
  species.csv      every sulfur species: how it was reached, whether it was explored from
  XTB_DONE         written when the exploration has ended (why it ended is inside); the signal to start DFT
  xtb/validated_m<mult>/xtb.pkl + inputs/dft.m<mult>.yaml   what scripts/dft_01_prepare.sh starts from
  *.json, *.pkl, depth_NN/, enum_cache/   what the script itself reads back
"""
import argparse
import collections
import contextlib
import csv
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

warnings.filterwarnings("ignore")
from yarp.reaction.enum import enumerate_products                        # noqa: E402
from yarp.reaction.filters import filter_enum_products                   # noqa: E402
from yarp.reaction.reaction import reaction                              # noqa: E402
from yarp.yarpecule.graph.adjacency import compare_adjacency, graph_seps  # noqa: E402
from yarp.yarpecule.yarpecule import yarpecule                           # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REC = ROOT / "record"
PROJECT = json.loads((ROOT / "project.json").read_text())
CFG = yaml.safe_load((ROOT / "inputs" / "network.yaml").read_text())
PARTNERS = {p["name"]: p for p in CFG["partners"]}
# "<lot>_<software>" key of the low-level results in the pickles: "xtb_pysisyphus" (GFN2) or "gxtb_pysisyphus"
KEY = yaml.safe_load((ROOT / "inputs" / "xtb.yaml").read_text())["ll_refine"]["irc_val"]["lot"] + "_pysisyphus"
GOOD = ("intended", "inverse_intended")
OK, WAIT, DONE, STOP = 0, 2, 3, 4          # results of prepare
SEED_STATUS = ("start", "extra", "validated")


def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


# ================================================================ chemistry helpers
def smiles(mol):
    try:
        if getattr(mol, "canon_smi", None) is None:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                mol.get_smiles()
        if mol.canon_smi:
            return mol.canon_smi
    except Exception:
        pass
    c = collections.Counter(e.capitalize() for e in mol.elements)
    return "formula:" + "".join(f"{e}{c[e]}" for e in sorted(c))


def order_name(n):
    return "b1f0" if n == 0 else f"b{n}f{n}"


def n_unpaired(mol):
    b = mol.bond_mats[0]
    return int(sum(b[i][i] % 2 for i in range(len(b))))


def fragments(adj):
    gs, seen, out = graph_seps(adj), set(), []
    for i in range(len(gs)):
        if i not in seen:
            g = [j for j, d in enumerate(gs[i]) if d >= 0]
            seen.update(g)
            out.append(g)
    return out


def neutral_fragments(mol):
    """Every molecule of `mol` as its own neutral yarpecule (coordinates kept).
    yarpecule.separate() is not used: it takes the fragment charges from the joint Lewis structure,
    which for e.g. H2SO3 + CH3 is the ion pair [H2SO3]+. / CH3- (planning/debug_separate.out)."""
    out = []
    for g in fragments(mol.adj_mat):
        info = {n: {**dict(mol.atom_info[o]), "formal_charge": None, "stereo": {"atom": None, "bonds": {}}}
                for n, o in enumerate(g)}
        out.append(yarpecule((mol.adj_mat[g][:, g], mol.geo[g], [mol.elements[o] for o in g], 0, info)))
    return out


def has_seed_element(mol):
    return CFG["seed_element"].lower() in [e.lower() for e in mol.elements]


def reject_reason(prod, frags):
    """None if a filtered product passes the product filters, else why not. `frags` are its molecules as
    neutral yarpecules: the carbon lone pair is looked for in each molecule's OWN Lewis structure, because
    the joint one writes e.g. H2SO3 + CH3 as [H2SO3]+. / CH3- (planning/debug_separate.out)."""
    f = CFG["product_filters"]
    if f.get("small_rings") and any(len(r) < 5 for r in prod.rings):
        return "3- or 4-membered ring"
    if f.get("carbon_lone_pair"):
        for m in frags:
            el = [e.lower() for e in m.elements]
            if sorted(el) == ["c", "o"]:
                continue                                  # carbon monoxide
            bem = m.bond_mats[0]
            if any(e == "c" and bem[i][i] >= 2 for i, e in enumerate(el)):
                return "carbon lone pair"
    return None


def build_reactant(seed, pname):
    """The seed alone, or seed + partner as one yarpecule with the partner placed next to the seed
    (on the side of the seed element, 2.5 A beyond the two radii). CREST moves it later."""
    if pname == "alone":
        return seed
    partner = yarpecule(PARTNERS[pname]["smiles"], mode="yarp")
    c = seed.geo.mean(axis=0)
    rs = np.linalg.norm(seed.geo - c, axis=1).max()
    pc = partner.geo.mean(axis=0)
    rp = np.linalg.norm(partner.geo - pc, axis=1).max()
    s_idx = [i for i, e in enumerate(seed.elements) if e.lower() == CFG["seed_element"].lower()]
    v = seed.geo[s_idx[0]] - c if s_idx else np.zeros(3)
    v = v / np.linalg.norm(v) if np.linalg.norm(v) > 0.2 else np.array([1.0, 0.0, 0.0])
    geo = partner.geo - pc + c + v * (rs + rp + 2.5)
    info = {i: dict(partner.atom_info[i]) for i in partner.atom_info}
    moved = yarpecule((partner.adj_mat, geo, partner.elements, 0, info))
    return seed.join([moved])


def expand(job):
    """All filtered reactions of one seed (alone and with every partner, every order). Worker process."""
    seed_hash, seed = job
    t0, out, stats, errors = time.time(), [], collections.Counter(), []
    e = CFG["enumeration"]
    u_seed = n_unpaired(seed)
    for pname in ["alone"] + list(PARTNERS):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                r = build_reactant(seed, pname)
        except Exception as err:
            errors.append(f"{pname}: reactant: {err!r}")
            continue
        mult = abs(u_seed - (PARTNERS[pname]["unpaired"] if pname != "alone" else 0)) + 1
        # order 0 stands for break-1/form-0 (sequential mode): fragmentation of a radical seed on its own
        orders = list(e["orders"]) + ([0] if e.get("radical_fragmentation") and pname == "alone" and u_seed > 0 else [])
        for n in orders:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    if n == 0:
                        raw = enumerate_products(r_yp=r, n_break=1, n_form=0, react=[], mode="sequential", verbose=False)
                    else:
                        raw = enumerate_products(r_yp=r, n_break=n, n_form=n, react=[], mode="concerted", verbose=False)
                    kept = filter_enum_products(raw, l_cutoff=e["lewis_score"], fc_cutoff=e["formal_charge"], verbose=False)
            except Exception as err:
                errors.append(f"{pname} {order_name(n)}: {err!r}")
                continue
            stats["raw"] += len(raw)
            stats["dropped: Lewis score / formal charge"] += len(raw) - len(kept)
            for prod in kept:
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        frs = neutral_fragments(prod)
                        why = reject_reason(prod, frs)
                        rxn = None if why else reaction(r, prod)
                except Exception as err:
                    why = "reaction() or fragment Lewis structure failed"
                if why:
                    stats[f"dropped: {why}"] += 1
                    continue
                out.append({"rxn": rxn, "hash": str(rxn.hash), "partner": pname, "order": n, "mult": mult,
                            "product_hash": str(prod.hash), "n_product_molecules": len(frs),
                            "product_smiles": ".".join(sorted(smiles(f) for f in frs)),      # molecules written as neutral
                            "species": [(str(f.hash), smiles(f), n_unpaired(f), f) for f in frs if has_seed_element(f)]})
    return seed_hash, out, dict(stats), errors, time.time() - t0


def enumerate_seeds(seeds, procs):
    """{seed hash: (reactions, stats, errors)}, with a per-seed cache in record/enum_cache/."""
    cache = REC / "enum_cache"
    cache.mkdir(parents=True, exist_ok=True)
    res, todo = {}, []
    for h, mol in seeds:
        f = cache / f"{h}.pkl"
        if f.exists():
            res[h] = pickle.load(open(f, "rb"))
        else:
            todo.append((h, mol))
    if todo:
        t0 = time.time()
        with Pool(procs, maxtasksperchild=10) as pool:
            for h, out, stats, errors, dt in pool.imap_unordered(expand, todo, chunksize=1):
                res[h] = (out, stats, errors)
                pickle.dump(res[h], open(cache / f"{h}.pkl", "wb"))
        log(f"enumerated {len(todo)} seed(s) in {time.time() - t0:.0f} s ({len(seeds) - len(todo)} read from the cache)")
    return res


# ================================================================ record I/O
def load(name, default):
    p = REC / name
    return json.loads(p.read_text()) if p.exists() else default


def load_all():
    state = load("state.json", {"depth": 0, "runs": {}, "collected": [], "modes": {}, "pilot_runs": [], "ended": None})
    return state, load("reactions.json", {}), load("species.json", {})


def species_pkl():
    p = REC / "species.pkl"
    return pickle.load(open(p, "rb")) if p.exists() else {}


def save_record(state, reactions, species, geoms=None):
    REC.mkdir(exist_ok=True)
    for name, obj in (("state.json", state), ("reactions.json", reactions), ("species.json", species)):
        tmp = REC / (name + ".tmp")
        tmp.write_text(json.dumps(obj, indent=1))
        tmp.replace(REC / name)
    if geoms is not None:
        tmp = REC / "species.pkl.tmp"
        pickle.dump(geoms, open(tmp, "wb"))
        tmp.replace(REC / "species.pkl")
    runs = sorted({k for r in reactions.values() for k in r.get("labels", {})})
    with open(REC / "reactions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["depth", "hash", "status", "multiplicity", "order", "seed", "partner", "reactant", "product",
                    "reaches_target", "reference", "xtb_barrier_kcal_mol", "xtb_reverse_barrier_kcal_mol", "best_run"] + runs)
        for h, r in reactions.items():
            w.writerow([r["depth"], h, r["status"], r["mult"], order_name(r['order']), r["seed_smiles"], r["partner"],
                        r["reactant"], r["product"], r.get("target") or "", r.get("reference") or "", r.get("barrier", ""),
                        r.get("reverse_barrier", ""), r.get("best_run", "")] + [r.get("labels", {}).get(k, "") for k in runs])
    with open(REC / "species.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["depth_found", "hash", "smiles", "unpaired", "status", "explored_from", "is_target",
                    "found_by_reaction", "lowest_xtb_barrier_to_it"])
        for h, m in species.items():
            w.writerow([m["depth"], h, m["smiles"], m["unpaired"], m["status"], m["explored"], m.get("target") or "",
                        m.get("via", ""), m.get("barrier", "")])


def runs_of(state, depth):
    return state["runs"].get(str(depth), [])


def active_runs(state):
    """Runs of depths that are prepared and not collected, plus unfinished pilot runs."""
    out = [r for d in sorted(int(k) for k in state["runs"]) if d not in state["collected"] for r in runs_of(state, d)]
    return out + [r for r in state.get("pilot_runs", []) if not run_finished(r)]


def run_finished(run):
    f = ROOT / "xtb" / run / "yarp_loop.out"
    return f.exists() and "Shutdown marker found" in f.read_text(errors="replace")[-2000:]


def session_alive(name):
    return subprocess.run(["tmux", "has-session", "-t", name], capture_output=True).returncode == 0


def have_ticket():
    """SGE refuses jobs when KRB5CCNAME does not point to a valid Kerberos ticket file."""
    return subprocess.run(["klist", "-s"], capture_output=True).returncode == 0


def target_hashes():
    return {str(yarpecule(t["smiles"], mode="yarp").hash): t["name"] for t in CFG["targets"]}


def reference_table():
    """[(name, seed hash, partner, product hash)] for the reference reactions that parse."""
    out = []
    for r in CFG.get("reference_reactions", []):
        try:
            out.append((r["name"], str(yarpecule(r["seed"], mode="yarp").hash), r["partner"],
                        str(yarpecule(r["product"], mode="yarp").hash)))
        except Exception as err:
            log(f"reference reaction {r['name']}: cannot parse ({err!r}); ignored")
    return out


# ================================================================ run folders
def set_spin(node, mult):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "multiplicity":
                node[k] = mult
            elif k == "n_unpaired_electrons":
                node[k] = mult - 1
            elif k == "charge":
                node[k] = 0
            elif k == "lot" and v == "gfn2" and mult > 1:
                # CREST conformers of open-shell states at GFN-FF: GFN2 does not converge for a molecule
                # with a separate OH radical (PLAN.md section 9). Singlet runs keep GFN2.
                node[k] = "gfnff"
            else:
                set_spin(v, mult)
    elif isinstance(node, list):
        for v in node:
            set_spin(v, mult)


def make_run(run, pkl, mult, max_jobs):
    """Create xtb/<run>/ for the reactions in `pkl` and initialize YARP there (submits nothing)."""
    n_expected = len(pickle.load(open(pkl, "rb")))
    base = yaml.safe_load((ROOT / "inputs" / "xtb.yaml").read_text())
    base["initialize"].pop("enumeration", None)
    base["initialize"]["initial_structure"] = {"source": str(pkl), "type": "yarp_pickle", "mode": "reaction"}
    base["initialize"]["job_manager"]["max_active_jobs"] = int(max_jobs)
    set_spin(base, mult)
    rdir = ROOT / "xtb" / run
    rdir.mkdir(parents=True)
    (rdir / "input.yaml").write_text(yaml.safe_dump(base, sort_keys=False))
    with open(rdir / "init.out", "w") as out:
        rc = subprocess.run([sys.executable, "-m", "yarp.initialize_yarp", "input.yaml"], cwd=rdir, stdout=out,
                            stderr=subprocess.STDOUT).returncode
    if rc or not (rdir / "STATUS.json").exists():
        tail = (rdir / "init.out").read_text().strip().splitlines()[-5:]
        sys.exit(f"yarp init failed in {rdir} (see init.out):\n" + "\n".join(tail))
    n = len(json.loads((rdir / "STATUS.json").read_text())["reactions"])
    if n != n_expected:
        sys.exit(f"{run}: YARP initialized {n} reactions, expected {n_expected} (see {rdir}/init.out)")


def run_mult(run):
    return int(run.split("_")[1][1:])


def write_dft_template(mult):
    t = yaml.safe_load((ROOT / "inputs" / "dft.template.yaml").read_text())
    set_spin(t, mult)
    (ROOT / "inputs" / f"dft.m{mult}.yaml").write_text(
        f"# written by scripts/explore.py from inputs/dft.template.yaml with multiplicity {mult}; do not edit\n"
        + yaml.safe_dump(t, sort_keys=False))


# ================================================================ collect
def read_runs(runs):
    out = {}
    for run in runs:
        d = ROOT / "xtb" / run
        main = pickle.load(open(d / "xtb.pkl", "rb")) if (d / "xtb.pkl").exists() else {}
        failed = pickle.load(open(d / "failed_rxns.pkl", "rb")) if (d / "failed_rxns.pkl").exists() else {}
        out[run] = ({str(k): v for k, v in main.items()}, {str(k) for k in failed})
    return out


def best_result(h, per_run):
    """(labels per run, best) with best = (barrier, reverse barrier, run, reaction object) or None."""
    labels, best = {}, None
    for run, (main, failed) in per_run.items():
        if h in main:
            rxn = main[h]
            labels[run] = (rxn.outcome_label or {}).get(KEY) or "no IRC result"
            b = rxn.min_barrier(KEY, labels=GOOD)
            if b is not None and (best is None or b < best[0]):
                rev = min(c.properties["reverse_barrier_kcal_per_mol"] for c in rxn.ts_results(KEY).values()
                          if c.properties["irc_outcome"] in GOOD and c.properties["forward_barrier_kcal_per_mol"] == b)
                best = (b, rev, run, rxn)
        elif h in failed:
            labels[run] = "failed"
    return labels, best


def collect_depth(depth, state, reactions, species, geoms):
    runs = runs_of(state, depth)
    per_run = read_runs(runs)
    targets = target_hashes()
    vdir = REC / "validated"
    vdir.mkdir(exist_ok=True)
    n_val = n_new = 0
    validated = {}
    for mult in sorted({run_mult(r) for r in runs}):
        vf = vdir / f"m{mult}.pkl"
        validated[mult] = pickle.load(open(vf, "rb")) if vf.exists() else {}
    for h, rec in reactions.items():
        if rec["depth"] != depth:
            continue
        mine = {r: v for r, v in per_run.items() if run_mult(r) == rec["mult"]}
        rec["labels"], best = best_result(h, mine)
        if not best:
            rec["status"] = "not validated"
            continue
        rec.update(status="validated", barrier=round(best[0], 2), reverse_barrier=round(best[1], 2), best_run=best[2])
        validated[rec["mult"]][h] = best[3]
        n_val += 1
        # Seeds must carry coordinates on their OWN bonding: YARP starts the reactant pre-optimization
        # from them and rejects the reaction if the graph changes. The finished run stored a geometry
        # of the product graph; split that into molecules.
        p = best[3].product.graph
        if not compare_adjacency(p.elements, p.geo, p.adj_mat)[0]:
            log(f"   reaction {h}: stored product geometry does not match its graph; its products are not used as reactants")
            continue
        for f in neutral_fragments(p):
            if not has_seed_element(f):
                continue
            fh = str(f.hash)
            m = species.setdefault(fh, {"smiles": smiles(f), "unpaired": n_unpaired(f), "depth": depth,
                                        "status": "enumerated", "explored": False})
            if fh in targets:
                m["target"] = targets[fh]
            if m["status"] in ("start", "extra"):
                continue
            if m["status"] != "validated":
                n_new += 1
            if m["status"] != "validated" or rec["barrier"] < m.get("barrier", 1e9):
                m.update(status="validated", barrier=rec["barrier"], via=h)
                geoms[fh] = f
                (REC / "enum_cache" / f"{fh}.pkl").unlink(missing_ok=True)      # enumerate again from this geometry
    for mult, v in validated.items():
        pickle.dump(v, open(vdir / f"m{mult}.pkl", "wb"))
        d = ROOT / "xtb" / f"validated_m{mult}"
        d.mkdir(exist_ok=True)
        shutil.copyfile(vdir / f"m{mult}.pkl", d / "xtb.pkl")
        write_dft_template(mult)
    state["collected"].append(depth)
    save_record(state, reactions, species, geoms)
    n = sum(r["depth"] == depth for r in reactions.values())
    log(f"depth {depth} collected: {n} reactions, {n_val} validated by xTB IRC, {n_new} sulfur species newly validated")
    hit = [h for h, r in reactions.items() if r["depth"] == depth and r["status"] == "validated" and r.get("target")]
    if hit:
        log(f"TARGET REACHED at depth {depth} by {len(hit)} validated reaction(s): see record/ROUTES.md")


def collect_finished(state, reactions, species, geoms):
    done = False
    for d in sorted(int(k) for k in state["runs"]):
        if d not in state["collected"] and all(run_finished(r) for r in runs_of(state, d)):
            collect_depth(d, state, reactions, species, geoms)
            done = True
    return done


# ================================================================ the gate and prepare
def add_start_and_extra(species, geoms):
    targets = target_hashes()
    entries = [(s["smiles"], "start") for s in CFG["start_species"]]
    extra = ROOT / "inputs" / "extra_seeds.txt"
    if extra.exists():
        entries += [(l.split("#")[0].strip(), "extra") for l in extra.read_text().splitlines() if l.split("#")[0].strip()]
    for smi, status in entries:
        try:
            m = yarpecule(smi, mode="yarp")
        except Exception as err:
            log(f"{status} species {smi}: cannot be parsed ({err!r}); ignored")
            continue
        h = str(m.hash)
        if h not in species or species[h]["status"] == "enumerated":
            species[h] = {**species.get(h, {}), "smiles": smiles(m), "unpaired": n_unpaired(m),
                          "depth": species.get(h, {}).get("depth", 0), "status": status,
                          "explored": species.get(h, {}).get("explored", False)}
            if h in targets:
                species[h]["target"] = targets[h]
            geoms[h] = m


def seedable(m):
    return not m["explored"] and not (m.get("target") and not CFG.get("explore_from_targets"))


def new_reactions(seed_hashes, results, reactions, trim=False):
    """{hash: entry} of reactions from these seeds that are not in the record yet, and the drop statistics.
    trim=True keeps, for the partners named in gate.trim_orders, only the listed break/form orders."""
    new, stats, known = {}, collections.Counter(), 0
    limits = CFG["gate"].get("trim_orders", {}) if trim else {}
    for sh in seed_hashes:
        out, st, errors = results[sh]
        stats.update(st)
        for e in errors:
            log(f"   enumeration problem for seed {sh}: {e}")
        for e in out:
            if e["partner"] in limits and e["order"] not in limits[e["partner"]]:
                stats["dropped: gate trim (order not run for this partner)"] += 1
            elif e["hash"] in reactions:
                known += 1
            elif e["hash"] not in new:
                new[e["hash"]] = {**e, "seed": sh}
    return new, stats, known


def open_seeds(depth, species, geoms):
    """Unscreened seeds for 'open' mode: products enumerated at depth-1, with a fresh geometry built
    from their SMILES (the enumerated product only has its parent's coordinates)."""
    out, skipped = [], 0
    for h, m in species.items():
        if m["depth"] != depth - 1 or m["status"] != "enumerated" or not seedable(m):
            continue
        if h not in geoms:
            try:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    fresh = yarpecule(m["smiles"], mode="yarp", strict=False)
                if str(fresh.hash) != h:
                    raise ValueError("SMILES does not give the same graph back")
                geoms[h] = fresh
            except Exception:
                skipped += 1
                continue
        out.append(h)
    return out, skipped


def decide(depth, state, reactions, species, geoms, args):
    """Choose mode and seeds for `depth`. Returns (code, mode, seed hashes, new reactions, stats, notes)."""
    N, g = args.max_reactions, CFG["gate"]
    notes = []
    validated_seeds = [h for h, m in species.items() if m["status"] in SEED_STATUS and seedable(m) and h in geoms]
    if depth == 1:
        res = enumerate_seeds([(h, geoms[h]) for h in validated_seeds], args.procs)
        new, stats, known = new_reactions(validated_seeds, res, reactions)
        notes.append(f"start species: {len(validated_seeds)} seeds -> {len(new)} reactions")
        code = OK if (len(new) <= N or args.force) else STOP
        return code, "start", validated_seeds, new, stats, notes

    prev_done = (depth - 1) in state["collected"]
    if not prev_done:
        trial = state.setdefault("open_trial", {}).get(str(depth))
        if trial is None:
            cand, skipped = open_seeds(depth, species, geoms)
            if len(cand) > g["max_open_seeds"]:
                trial = {"seeds": len(cand), "reactions": None, "fits": False,
                         "why": f"{len(cand)} unscreened seeds > gate.max_open_seeds {g['max_open_seeds']}"}
            else:
                res = enumerate_seeds([(h, geoms[h]) for h in cand], args.procs)
                new, stats, known = new_reactions(cand + validated_seeds, {**res, **enumerate_seeds(
                    [(h, geoms[h]) for h in validated_seeds], args.procs)}, reactions)
                trial = {"seeds": len(cand), "reactions": len(new), "fits": len(new) <= N,
                         "why": f"{len(cand)} unscreened seeds ({skipped} without a usable geometry) -> {len(new)} reactions, N = {N}"}
            state["open_trial"][str(depth)] = trial
            log(f"depth {depth}, open mode: {trial['why']}  -> {'fits' if trial['fits'] else 'does not fit; waiting for xTB of depth ' + str(depth - 1)}")
        notes.append("open: " + trial["why"])
        if not trial["fits"]:
            return WAIT, None, [], {}, {}, notes
        cand, _ = open_seeds(depth, species, geoms)
        seeds = cand + validated_seeds
        res = enumerate_seeds([(h, geoms[h]) for h in seeds], args.procs)
        new, stats, known = new_reactions(seeds, res, reactions)
        return (OK if new else DONE), "open", seeds, new, stats, notes

    if not validated_seeds:
        return DONE, None, [], {}, {}, notes + ["no unexplored validated species"]
    res = enumerate_seeds([(h, geoms[h]) for h in validated_seeds], args.procs)
    new, stats, known = new_reactions(validated_seeds, res, reactions)
    notes.append(f"screened: {len(validated_seeds)} validated seeds -> {len(new)} reactions (N = {N})")
    if not new:
        return DONE, "screened", validated_seeds, new, stats, notes
    if len(new) <= N or args.force:
        return OK, "screened" + (" (forced)" if len(new) > N else ""), validated_seeds, new, stats, notes
    new_t, stats_t, _ = new_reactions(validated_seeds, res, reactions, trim=True)
    notes.append(f"screened, trimmed ({g.get('trim_orders')}): {len(validated_seeds)} seeds -> {len(new_t)} reactions")
    if new_t and len(new_t) <= N:
        return OK, "screened, trimmed", validated_seeds, new_t, stats_t, notes

    def rank(h):                       # start / extra species first, then the lowest xTB barrier to the species
        return (species[h]["status"] == "validated", species[h].get("barrier", 1e9))
    ladder = [args.max_barrier] if args.max_barrier is not None else g["barrier_ladder"]
    for cap in ladder:
        sub = [h for h in validated_seeds if rank(h) <= (True, cap)]
        new_c, stats_c, _ = new_reactions(sub, res, reactions, trim=True)
        notes.append(f"screened, trimmed, barrier <= {cap}: {len(sub)} seeds -> {len(new_c)} reactions")
        if new_c and len(new_c) <= N:
            return OK, f"screened, trimmed, barrier <= {cap}", sub, new_c, stats_c, notes
    # budget: the lowest-barrier seeds first, as many as fit in N. The others stay "not explored" and
    # are candidates again at the next depth.
    sub, new_b, stats_b = [], {}, {}
    for h in sorted(validated_seeds, key=rank):
        trial, st, _ = new_reactions(sub + [h], res, reactions, trim=True)
        if len(trial) > N:
            break
        sub, new_b, stats_b = sub + [h], trial, st
    notes.append(f"screened, trimmed, budget: the {len(sub)} lowest-barrier seeds of {len(validated_seeds)} -> {len(new_b)} reactions"
                 + (f" (highest barrier taken: {species[sub[-1]].get('barrier', 'start species')})" if sub else ""))
    if new_b:
        return OK, f"screened, trimmed, budget ({len(sub)} of {len(validated_seeds)} seeds)", sub, new_b, stats_b, notes
    return STOP, None, validated_seeds, new, stats, notes


def write_decision_needed(depth, notes, args):
    (REC / "DECISION_NEEDED.md").write_text(
        f"# Depth {depth} was not started ({time.strftime('%F %T')})\n\n"
        f"Every gate option gives more than N = {args.max_reactions} new reactions:\n\n"
        + "\n".join(f"- {n}" for n in notes) + "\n\nOptions:\n\n"
        f"- run it anyway: `bash scripts/explore.sh auto --force`\n"
        f"- a lower barrier cap: `bash scripts/explore.sh auto --max-barrier 30`\n"
        f"- a larger N: `bash scripts/explore.sh auto --max-reactions <N>`\n"
        f"- stop here: the validated network so far is in `record/ROUTES.md`; start DFT from `xtb/validated_m*/`\n")


def prepare(args, state=None, reactions=None, species=None, geoms=None):
    if state is None:
        state, reactions, species = load_all()
        geoms = species_pkl()
        collect_finished(state, reactions, species, geoms)
    add_start_and_extra(species, geoms)
    depth = state["depth"] + 1
    if depth > args.max_depth:
        return DONE
    code, mode, seeds, new, stats, notes = decide(depth, state, reactions, species, geoms, args)
    gate = load("gate.json", [])
    if code == WAIT:
        save_record(state, reactions, species, geoms)
        return WAIT
    gate.append({"time": time.strftime("%F %T"), "depth": depth, "result": {OK: "run", DONE: "nothing new", STOP: "STOP"}[code],
                 "mode": mode, "seeds": len(seeds), "new_reactions": len(new), "N": args.max_reactions, "tried": notes,
                 "dropped": {k: v for k, v in stats.items() if k.startswith("dropped")}})
    (REC / "gate.json").write_text(json.dumps(gate, indent=1))
    for n in notes:
        log(f"depth {depth} gate: {n}")
    if code == STOP:
        write_decision_needed(depth, notes, args)
        log(f"STOPPED before depth {depth}: above N = {args.max_reactions} with every gate option. See record/DECISION_NEEDED.md")
        save_record(state, reactions, species, geoms)
        return STOP
    if code == DONE or not new:
        for h in seeds:
            species[h]["explored"] = True
        save_record(state, reactions, species, geoms)
        log(f"NETWORK COMPLETE: no new reaction at depth {depth}.")
        return DONE

    targets, refs = target_hashes(), reference_table()
    ddir = REC / f"depth_{depth:02d}"
    ddir.mkdir(parents=True, exist_ok=True)
    by_mult = collections.defaultdict(dict)
    for h, e in new.items():
        by_mult[e["mult"]][h] = e["rxn"]
        hit = [targets[s[0]] for s in e["species"] if s[0] in targets]
        ref = [name for name, sh, pn, ph in refs if sh == e["seed"] and pn == e["partner"] and ph == e["product_hash"]]
        reactions[h] = {"depth": depth, "status": "submitted", "mult": e["mult"], "order": e["order"], "seed": e["seed"],
                        "seed_smiles": species[e["seed"]]["smiles"], "partner": e["partner"],
                        "reactant": species[e["seed"]]["smiles"] + ("" if e["partner"] == "alone" else "." + PARTNERS[e["partner"]]["smiles"]),
                        "product": e["product_smiles"],
                        "product_species": [s[0] for s in e["species"]], "target": hit[0] if hit else None,
                        "reference": ref[0] if ref else None}
        for fh, smi, u, f in e["species"]:
            m = species.setdefault(fh, {"smiles": smi, "unpaired": u, "depth": depth, "status": "enumerated", "explored": False})
            if fh in targets:
                m["target"] = targets[fh]
    runs = []
    n_runs = len(by_mult) * args.replicas
    for mult in sorted(by_mult):
        pkl = ddir / f"reactions_m{mult}.pkl"
        pickle.dump(by_mult[mult], open(pkl, "wb"))
        for k in range(1, args.replicas + 1):
            run = f"d{depth}_m{mult}_r{k}"
            make_run(run, pkl, mult, max(4, CFG["jobs_total"] // n_runs))
            runs.append(run)
    for h in seeds:
        species[h]["explored"] = True
    state["depth"] = depth
    state["runs"][str(depth)] = runs
    state["modes"][str(depth)] = mode
    save_record(state, reactions, species, geoms)
    log(f"depth {depth} ({mode}): {len(seeds)} seeds -> {len(new)} new reactions; by multiplicity "
        f"{ {m: len(v) for m, v in sorted(by_mult.items())} }; created {', '.join('xtb/' + r for r in runs)}")
    return OK


def pilot(args):
    """xTB runs for the reference reactions that depth-1 enumeration produces (one replica)."""
    state, reactions, species = load_all()
    geoms = species_pkl()
    prefix = "pilot" if not state.get("pilot_runs") else f"pilot{1 + len({r.split('_')[0] for r in state['pilot_runs']})}"
    done = load("pilot/reactions.json", {})          # a later pilot only runs reference reactions not piloted before
    add_start_and_extra(species, geoms)
    seeds = [h for h, m in species.items() if m["status"] in ("start", "extra")]
    res = enumerate_seeds([(h, geoms[h]) for h in seeds], args.procs)
    refs = reference_table()
    by_mult, found = collections.defaultdict(dict), {}
    for sh in seeds:
        for e in res[sh][0]:
            for name, rsh, pn, ph in refs:
                if rsh == sh and pn == e["partner"] and ph == e["product_hash"]:
                    found[e["hash"]] = name
                    if e["hash"] not in done:
                        by_mult[e["mult"]][e["hash"]] = e["rxn"]
    for name, rsh, pn, ph in refs:
        if name not in found.values():
            log(f"pilot: reference reaction {name} is not in the depth-1 enumeration"
                + ("" if rsh in seeds else " (its seed is not a start species)"))
    if not by_mult:
        sys.exit("no reference reaction to pilot (none enumerated, or all piloted before)")
    pdir = REC / "pilot"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "reactions.json").write_text(json.dumps({**done, **found}, indent=1))
    for mult in sorted(by_mult):
        pkl = pdir / f"{prefix}_reactions_m{mult}.pkl"
        pickle.dump(by_mult[mult], open(pkl, "wb"))
        run = f"{prefix}_m{mult}_r1"
        make_run(run, pkl, mult, max(4, CFG["jobs_total"] // len(by_mult)))
        state["pilot_runs"].append(run)
        log(f"pilot: created xtb/{run} with {len(by_mult[mult])} reaction(s)")
    save_record(state, reactions, species, geoms)
    return 0


def redo(args):
    state, reactions, species = load_all()
    d = state["depth"]
    if d < 1 or d in state["collected"]:
        sys.exit("redo only applies to the newest depth while it is not collected")
    if session_alive(f"{PROJECT['name']}_explore") or any(session_alive(f"{PROJECT['name']}_xtb_{r}") for r in runs_of(state, d)):
        sys.exit("stop first:  bash scripts/explore.sh stop")
    for run in runs_of(state, d):
        shutil.rmtree(ROOT / "xtb" / run, ignore_errors=True)
    shutil.rmtree(REC / f"depth_{d:02d}", ignore_errors=True)
    seeds = {r["seed"] for r in reactions.values() if r["depth"] == d}
    for h in [h for h, r in reactions.items() if r["depth"] == d]:
        del reactions[h]
    for h in seeds:
        species[h]["explored"] = False
    for h in [h for h, m in species.items() if m["depth"] == d and m["status"] == "enumerated"]:
        del species[h]
    state["runs"].pop(str(d), None)
    state["modes"].pop(str(d), None)
    state.get("open_trial", {}).pop(str(d), None)
    state["depth"] = d - 1
    state["ended"] = None
    save_record(state, reactions, species)
    (REC / "XTB_DONE").unlink(missing_ok=True)
    print(f"depth {d} discarded. Next:  bash scripts/explore.sh auto")
    return 0


# ================================================================ reports
def routes(reactions, species, max_len):
    """Validated routes start species -> target, as lists of reaction hashes (shortest first)."""
    edges = collections.defaultdict(list)
    for h, r in reactions.items():
        if r["status"] == "validated":
            for p in r["product_species"]:
                if p != r["seed"]:
                    edges[r["seed"]].append((h, p))
    targets = {h for h, m in species.items() if m.get("target")}
    out = []

    def walk(node, path, seen):
        if node in targets and path:
            out.append(list(path))
            return
        if len(path) >= max_len:
            return
        for h, p in edges.get(node, []):
            if p not in seen:
                walk(p, path + [h], seen | {p})

    for s in [h for h, m in species.items() if m["status"] == "start"]:
        walk(s, [], {s})
    return sorted(out, key=lambda p: (len(p), max(reactions[h]["barrier"] for h in p)))


def read_json(path, tries=5):
    """A YARP driver rewrites its STATUS.json in place; a read can catch it half written. Try again."""
    for k in range(tries):
        try:
            return json.loads(Path(path).read_text())
        except json.JSONDecodeError:
            if k == tries - 1:
                raise
            time.sleep(2)


def run_tally(run):
    d = ROOT / "xtb" / run
    if not (d / "STATUS.json").exists():
        return "FOLDER MISSING", {}, {}
    s = read_json(d / "STATUS.json")
    last, fails = collections.Counter(), collections.Counter()
    for v in s["reactions"].values():
        t, info = list(v["tasks"].items())[-1]
        last[info["status"]] += 1
    if (d / "failed_status.json").exists():
        for v in read_json(d / "failed_status.json").values():
            for step, info in v.items():
                fails[(step, str(info.get("error_log", ""))[:90])] += 1
    st = "finished" if run_finished(run) else ("driver running" if session_alive(f"{PROJECT['name']}_xtb_{run}") else "DRIVER NOT RUNNING")
    return f"{st}; {len(s['reactions'])} reactions; last-task status {dict(last)}", fails, s


def write_status():
    state, reactions, species = load_all()
    L = [f"# {PROJECT['name']} exploration status ({time.strftime('%F %T')})", ""]
    auto_on = session_alive(f"{PROJECT['name']}_explore")
    L += [f"- auto loop (tmux `{PROJECT['name']}_explore`): {'running' if auto_on else 'NOT running'}",
          f"- Kerberos ticket in this shell: {'valid' if have_ticket() else 'NONE (SGE refuses jobs from this shell)'}",
          f"- newest depth: {state['depth']} of max {CFG['max_depth']}; collected: {state['collected'] or 'none'}",
          f"- ended: {state.get('ended') or 'no'}", ""]
    if (REC / "DECISION_NEEDED.md").exists() and state.get("ended", "") and "STOP" in state["ended"]:
        L += ["**A decision is needed: see record/DECISION_NEEDED.md**", ""]
    L += ["## Runs", ""]
    all_fails = collections.Counter()
    for label, runs in [("pilot", state.get("pilot_runs", []))] + [(f"depth {d} ({state['modes'].get(d, '?')})", r) for d, r in state["runs"].items()]:
        for run in runs:
            txt, fails, _ = run_tally(run)
            L.append(f"- {label}: `xtb/{run}`: {txt}")
            for k, n in fails.items():
                all_fails[(run,) + k] += n
    L += ["", "## Failures by step (failed_status.json; look in xtb/<run>/yarp_loop.out and SCRATCH/ for details)", ""]
    L += [f"- {n:4d}  `{run}`  {step}: {err}" for (run, step, err), n in sorted(all_fails.items(), key=lambda x: -x[1])[:40]] or ["- none"]
    L += ["", "## Gate decisions (record/gate.json)", ""]
    for g in load("gate.json", []):
        L.append(f"- {g['time']} depth {g['depth']}: **{g['result']}**, mode {g['mode']}, {g['seeds']} seeds, {g['new_reactions']} new reactions (N = {g['N']}); "
                 f"tried: {'; '.join(g['tried'])}; dropped: {g['dropped']}")
    for d, t in state.get("open_trial", {}).items():
        L.append(f"- depth {d} open-mode trial: {t['why']}")
    L += ["", "## Record", ""]
    by = collections.Counter((r["depth"], r["mult"], r["status"]) for r in reactions.values())
    L += [f"- depth {d}, multiplicity {m}, {s}: {n}" for (d, m, s), n in sorted(by.items())] or ["- no reactions yet"]
    sp = collections.Counter(m["status"] for m in species.values())
    L.append(f"- sulfur species: {dict(sp)}; validated and not yet explored from: "
             f"{sum(m['status'] in SEED_STATUS and not m['explored'] and not m.get('target') for m in species.values())}")
    L += ["", "## Reference reactions (inputs/network.yaml)", "", "| reaction | in the record | status | xTB barrier | labels per run |", "|---|---|---|---|---|"]
    ref = {}                       # a reference reaction can be enumerated with several atom mappings: show the best one
    for h, r in reactions.items():
        n = r.get("reference")
        if n and (n not in ref or (r["status"] == "validated", -r.get("barrier", 1e9)) > (ref[n][1]["status"] == "validated", -ref[n][1].get("barrier", 1e9))):
            ref[n] = (h, r)
    pil = load("pilot/reactions.json", {})
    pil_runs = read_runs([r for r in state.get("pilot_runs", []) if (ROOT / "xtb" / r / "xtb.pkl").exists() or (ROOT / "xtb" / r / "failed_rxns.pkl").exists()])
    for r in CFG.get("reference_reactions", []):
        name = r["name"]
        if name in ref:
            h, rec = ref[name]
            L.append(f"| {name} | depth {rec['depth']} | {rec['status']} | {rec.get('barrier', '')} | {rec.get('labels', '')} |")
        else:
            L.append(f"| {name} | not yet | | | |")
        for h in [h for h, n in pil.items() if n == name]:
            labels, best = best_result(h, pil_runs)
            L.append(f"| {name} (pilot) | pilot | {'validated' if best else 'not validated / running'} | {round(best[0], 2) if best else ''} | {labels} |")
    rts = routes(reactions, species, CFG["max_depth"])
    L += ["", f"## Routes to the target: {len(rts)} validated (record/ROUTES.md)", ""]
    R = [f"# Validated routes to {', '.join(t['name'] for t in CFG['targets'])} ({time.strftime('%F %T')})", "",
         f"A route is a chain of reactions whose low-level IRC connects reactant and product. Barriers are {KEY.split('_')[0]},",
         "kcal/mol, from the lowest validated transition state; they are a screen, not a result.", ""]
    for i, p in enumerate(rts, 1):
        R.append(f"## Route {i} ({len(p)} step(s), highest xTB barrier {max(reactions[h]['barrier'] for h in p)})")
        for h in p:
            r = reactions[h]
            R.append(f"- depth {r['depth']}, m{r['mult']}, {order_name(r['order'])}: `{r['reactant']}` -> `{r['product']}`  "
                     f"barrier {r['barrier']} (reverse {r['reverse_barrier']}), reaction `{h}`, run {r['best_run']}")
        R.append("")
    if not rts:
        R.append("None yet.")
    on_route = collections.defaultdict(set)
    for p in rts:
        for h in p:
            on_route[reactions[h]["mult"]].add(h)
    for m, hs in on_route.items():
        (REC / f"route_reactions_m{m}.txt").write_text(",".join(sorted(hs)) + "\n")
        R.append(f"DFT on the route reactions of multiplicity {m} only:  "
                 f"`bash scripts/dft_01_prepare.sh routes_m{m} $(cat record/route_reactions_m{m}.txt) validated_m{m} inputs/dft.m{m}.yaml`")
    REC.mkdir(exist_ok=True)
    (REC / "ROUTES.md").write_text("\n".join(R) + "\n")
    for p in rts[:10]:
        L.append("- " + "  =>  ".join(f"`{reactions[h]['reactant']}` -> `{reactions[h]['product']}` ({reactions[h]['barrier']})" for h in p))
    (REC / "STATUS.md").write_text("\n".join(L) + "\n")
    return "\n".join(L)


def status(args=None):
    print(write_status())
    return 0


# ================================================================ start / auto
def start(args=None):
    state, _, _ = load_all()
    if not have_ticket():
        sys.exit(f"no valid Kerberos ticket in this shell (KRB5CCNAME={os.environ.get('KRB5CCNAME')}); SGE would refuse every job")
    runs = active_runs(state)
    if not runs:
        print("nothing to start (bash scripts/explore.sh pilot | prepare)")
    for run in runs:
        if run_finished(run):
            print(f"{run}: finished")
        elif session_alive(f"{PROJECT['name']}_xtb_{run}"):
            print(f"{run}: driver already running")
        else:
            subprocess.run(["bash", str(ROOT / "scripts" / "xtb_02_drive.sh"), run], check=True)
    return 0


def end(state, why, code):
    state["ended"] = f"{time.strftime('%F %T')} {why}"
    tmp = REC / "state.json.tmp"
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(REC / "state.json")
    write_status()
    (REC / "XTB_DONE").write_text(f"{state['ended']}\nDFT can start from xtb/validated_m*/ (see record/ROUTES.md and record/STATUS.md)\n")
    log(f"EXPLORATION ENDED: {why}. Wrote record/XTB_DONE")
    return code


def auto(args):
    restarts, warned, final = {}, False, None
    (REC / "XTB_DONE").unlink(missing_ok=True)
    while True:
        state, reactions, species = load_all()
        geoms = species_pkl()
        state["ended"] = None
        collect_finished(state, reactions, species, geoms)
        if final is None:
            rc = prepare(args, state, reactions, species, geoms)
            if rc in (DONE, STOP):
                final = rc
            state, reactions, species = load_all()
        todo = [r for r in active_runs(state) if not run_finished(r)]
        if not todo:
            if final is None and state["depth"] < args.max_depth:
                continue                       # the depth just finished: collect it and prepare the next one
            state, reactions, species = load_all()
            geoms = species_pkl()
            collect_finished(state, reactions, species, geoms)
            if final == STOP:
                return end(state, f"STOP at the gate before depth {state['depth'] + 1} (record/DECISION_NEEDED.md)", STOP)
            if final == DONE and state["depth"] < args.max_depth:
                return end(state, "network complete: no new reaction", 0)
            return end(state, f"max depth {args.max_depth} finished", 0)
        if not have_ticket():
            if not warned:
                log(f"WAITING: no valid Kerberos ticket in this session (KRB5CCNAME={os.environ.get('KRB5CCNAME')}), so SGE would "
                    f"refuse every job. Stop (bash scripts/explore.sh stop) and start 'auto' again from a fresh login shell.")
            warned = True
            time.sleep(60)
            continue
        warned = False
        for run in todo:
            if not session_alive(f"{PROJECT['name']}_xtb_{run}"):
                restarts[run] = restarts.get(run, 0) + 1
                if restarts[run] > 4:
                    write_status()
                    sys.exit(f"{run}: the driver stopped {restarts[run] - 1} times without finishing. Look at "
                             f"xtb/{run}/yarp_loop.out, fix, then:  bash scripts/explore.sh auto")
                lock = ROOT / "xtb" / run / ".yarp_run.lock"
                if lock.exists():
                    lock.unlink()               # no driver is alive for this run, so the lock is stale
                log(f"starting driver for {run} (start number {restarts[run]})")
                subprocess.run(["bash", str(ROOT / "scripts" / "xtb_02_drive.sh"), run], check=True)
        try:
            write_status()
        except Exception as err:                # a report problem must not end the exploration
            log(f"status page not written this round: {err!r}")
        time.sleep(args.poll)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["pilot", "prepare", "start", "status", "collect", "auto", "redo"])
    ap.add_argument("--replicas", type=int, default=CFG["replicas"], help=f"xTB replicas per depth and multiplicity (default {CFG['replicas']})")
    ap.add_argument("--max-depth", type=int, default=CFG["max_depth"])
    ap.add_argument("--max-reactions", type=int, default=CFG["gate"]["max_reactions"], help="N of the gate")
    ap.add_argument("--max-barrier", type=float, default=None, help="use this single barrier cap (kcal/mol) instead of gate.barrier_ladder")
    ap.add_argument("--force", action="store_true", help="run the next depth even above N (screened seeds, no barrier cap)")
    ap.add_argument("--procs", type=int, default=6, help="processes for the enumeration (default 6)")
    ap.add_argument("--poll", type=int, default=300, help="auto: seconds between checks (default 300)")
    args = ap.parse_args()
    if args.command == "collect":
        state, reactions, species = load_all()
        geoms = species_pkl()
        if not collect_finished(state, reactions, species, geoms):
            print("no finished, uncollected depth")
        return 0
    if args.command == "prepare":
        rc = prepare(args)
        write_status()
        return rc
    return {"pilot": pilot, "start": start, "status": status, "auto": auto, "redo": redo}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
