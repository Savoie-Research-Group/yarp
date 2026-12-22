#!/usr/bin/env python3
"""Build the interactive reaction-network page from the exported pathway tables.

    python build_graph.py [results_dir] [out_dir]

Reads  <results_dir>/pathways.txt and pathways_all_ts.txt (written by a project's scripts/export_pathways.py);
       results_dir defaults to the current folder
Writes <out_dir>/network_data.json      (species, reactions, routes, layout)
       <out_dir>/reaction_network.html  (template.html from this script's folder with the data put in; opens from disk)
       out_dir defaults to <results_dir>/network_graph, so nothing is written into the package

What it does with the rows:
  * every molecule of a reactant or product state becomes ONE node, keyed by its canonical SMILES
    (triplet O2 is written [O][O] on the reactant side and O=O on the product side: one node);
  * a molecule that is on both sides of a row (H2O or O2 that only assists) is a helper, not a reactant;
  * rows with the same net change (same consumed and formed molecules) are ONE reaction; its barrier is
    the lowest dG_act of those rows, the other rows are kept as variants;
  * a reaction is a hyperedge: reactants -> junction -> products, so A + B -> C lights A->C and B->C together.

Needs RDKit (canonical SMILES, formula, 2D coordinates). The radial layout is computed here; see "radial layout".
"""
import json
import re
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()
OUT = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else SRC / "network_graph"
OUT.mkdir(parents=True, exist_ok=True)

START = {"CS(C)=O": "DMSO", "CS(=O)O": "MSIA"}
PARTNERS = {"[OH]": "OH", "O": "H2O", "[O][O]": "O2"}
TARGET = {"O=S(O)O": "H2SO3"}
NAMES = {  # only names that are not in doubt; everything else is shown by formula
    "O=S=O": "SO2", "O=S(=O)=O": "SO3", "O=S(=O)(O)O": "H2SO4", "CS(=O)(=O)O": "MSA", "CSC": "DMS",
    "CS(C)(=O)=O": "DMSO2", "CS": "CH3SH", "S": "H2S", "C": "CH4", "[H][H]": "H2", "[H]": "H", "OO": "H2O2",
    "CO": "CH3OH", "C=O": "CH2O", "[O]O": "HO2", "OOO": "H2O3", "COO": "CH3OOH", "C[S](=O)=O": "CH3SO2",
    "C[S]=O": "CH3SO", "O=S": "SO", "C=S": "CH2S", "OCO": "CH2(OH)2", "C[S](C)(=O)O": "DMSO-OH adduct",
    "CS(=O)(=O)O[O]": "CH3S(O)2OO",
}
ALIAS = {"O=O": "[O][O]"}  # same species, two ways of writing it
# Structure drawings only. The SMILES of the tables put the unpaired electron or the charges where YARP's Lewis
# structure has them; these are the same atoms and bonds with the electrons placed the conventional way
# (checked below: same heavy-atom skeleton and H counts). The SMILES label of a node is never changed.
DRAW_AS = {
    "[O][O]": "O=O",                       # triplet O2
    "[O-]C=[SH+]": "O=CS",                 # thioformic acid, no charge separation needed
    "C=[S](=O)O": "[CH2]S(=O)O",           # radical on S next to C=S  ->  carbon-centred radical
    "C=[S]O": "[CH2]SO",
    "C=[SH]=O": "[CH2][SH]=O",
    "C=[S](C)=O": "[CH2]S(C)=O",
    "C=[S](=O)CO": "[CH2]S(=O)CO",
    "O=[SH]=CO": "O=[SH][CH]O",
    "[H][S]=CO": "O[CH]S",
    "C#[S]": "[CH]=S",                     # thioformyl radical HCS
    "C#[S]=O": "[CH]=S=O",
}


def skeleton(smi):
    """Heavy atoms with their H counts and who is bonded to whom, ignoring bond orders, charges and radicals."""
    m = mol_of(smi)
    heavy = [a for a in m.GetAtoms() if a.GetSymbol() != "H" or m.GetNumAtoms() == 1]
    nh = {a.GetIdx(): a.GetTotalNumHs() + sum(n.GetSymbol() == "H" for n in a.GetNeighbors()) for a in heavy}
    em = Chem.RWMol()
    idx = {}
    for a in heavy:
        b = Chem.Atom(a.GetAtomicNum()); b.SetIsotope(100 + nh[a.GetIdx()]); b.SetNoImplicit(True)
        idx[a.GetIdx()] = em.AddAtom(b)
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in idx and j in idx:
            em.AddBond(idx[i], idx[j], Chem.BondType.SINGLE)
    return Chem.MolToSmiles(em)




def mol_of(smi):
    m = Chem.MolFromSmiles(smi, sanitize=False)
    if m is None:
        raise ValueError(f"cannot read SMILES {smi!r}")
    m.UpdatePropertyCache(strict=False)
    Chem.AssignRadicals(m)
    return m


_key_cache = {}


def key_of(smi):
    smi = ALIAS.get(smi, smi)
    if smi not in _key_cache:
        _key_cache[smi] = Chem.MolToSmiles(mol_of(smi), allHsExplicit=True)   # H counts in the key: OO, [O]O, [O][O] differ
    return _key_cache[smi]


def depiction(smi):
    """Atoms and bonds with 2D coordinates, for the 'structure' node style."""
    m = mol_of(smi)
    try:
        Chem.SanitizeMol(m, Chem.SANITIZE_ALL ^ Chem.SANITIZE_PROPERTIES)
    except Exception:
        pass
    AllChem.Compute2DCoords(m)
    conf = m.GetConformer()
    atoms = []
    for a in m.GetAtoms():
        p = conf.GetAtomPosition(a.GetIdx())
        atoms.append({"el": a.GetSymbol(), "x": round(p.x, 3), "y": round(-p.y, 3), "h": a.GetTotalNumHs(),
                      "q": a.GetFormalCharge(), "r": a.GetNumRadicalElectrons()})
    bonds = [[b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(round(b.GetBondTypeAsDouble()))] for b in m.GetBonds()]
    return {"atoms": atoms, "bonds": bonds}


def formula(smi):
    try:
        return CalcMolFormula(mol_of(smi))
    except Exception:
        return ""


for a, b in DRAW_AS.items():
    assert skeleton(a) == skeleton(b), f"DRAW_AS changes the molecule: {a} -> {b}"

# ---------------------------------------------------------------- parse
ROW = re.compile(r"^\s*(\d+)\s+(\d)\s+(\d)\s+(\S+)\s+(\S+)\s+--->\s+(\S+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(\d+)")
text = (SRC / "pathways.txt").read_text().splitlines()
header = text[:8]
rows = []
for line in text:
    g = ROW.match(line)
    if g:
        rows.append({"n": int(g[1]), "depth": int(g[2]), "mult": int(g[3]), "type": g[4], "reactant": g[5],
                     "product": g[6], "dG_act": float(g[7]), "dG_rxn": float(g[8]), "gxtb": float(g[9]),
                     "n_ts": int(g[10]), "ts": []})
row_by_states = {(r["reactant"], r["product"]): r for r in rows}

TS_HEAD = re.compile(r"^\s*(\d+)\s+(\S+)\s+--\[.*?\]-->\s+(\S+)\s+dG_rxn")
TS_LINE = re.compile(r"^\s+(-?[\d.]+)\s+(\S+)\s+imag\s+(-?[\d.]+)\s+(\S+) / (\S+) / TS (\d+)")
cur = None
for line in (SRC / "pathways_all_ts.txt").read_text().splitlines():
    g = TS_HEAD.match(line)
    if g:
        cur = row_by_states.get((g[2], g[3]))
        continue
    g = TS_LINE.match(line)
    if g and cur is not None:
        cur["ts"].append({"dG_act": float(g[1]), "kind": g[2], "imag": float(g[3]), "run": g[4], "hash": g[5],
                          "ts": int(g[6])})

routes_raw, cur = [], None
STEP = re.compile(r"^\s+(\S+)\s+--\[\s*([\d.]+)\s*\]-->\s+(\S+)\s*$")
for line in text:
    if line.startswith("Route "):
        cur = []
        routes_raw.append(cur)
    elif cur is not None:
        g = STEP.match(line)
        if g:
            cur.append((g[1], g[3]))
        elif line.strip() == "" or line.startswith("==="):
            cur = None

ref_steps, on = [], False
for line in text:
    if line.startswith("Reference steps"):
        on = True
    elif on and not line.startswith(("step ", "---")) and line.strip():
        parts = re.split(r"\s{2,}", line.strip())
        ref_steps.append({"step": parts[0], "low": parts[1] if len(parts) > 1 else "",
                          "dft": parts[2] if len(parts) > 2 else ""})

# ---------------------------------------------------------------- species and merged reactions
species = {}  # key -> dict


def sp(smi):
    k = key_of(smi)
    if k not in species:
        shown = ALIAS.get(smi, smi)
        name = START.get(shown) or PARTNERS.get(shown) or TARGET.get(shown) or NAMES.get(shown) or ""
        role = ("start" if shown in START else "partner" if shown in PARTNERS else "target" if shown in TARGET
                else "species")
        species[k] = {"id": f"s{len(species)}", "smiles": shown, "name": name, "formula": formula(shown),
                      "role": role, "has_S": any(a.GetSymbol() == "S" for a in mol_of(shown).GetAtoms()),
                      "depiction": depiction(DRAW_AS.get(shown, shown))}
        if shown in DRAW_AS:
            species[k]["draw_smiles"] = DRAW_AS[shown]
    return k


def net_change(row):
    R = Counter(sp(s) for s in row["reactant"].split("."))
    P = Counter(sp(s) for s in row["product"].split("."))
    helper = R & P
    return R - helper, P - helper, helper


groups = defaultdict(list)
for row in rows:
    R, P, H = net_change(row)
    if not R or not P:
        print("skipped (no net change):", row["reactant"], "->", row["product"])
        continue
    row["helpers"] = sorted(H.elements())
    groups[(tuple(sorted(R.elements())), tuple(sorted(P.elements())))].append(row)

reactions = []
edge_of_row = {}
for (R, P), members in groups.items():
    members.sort(key=lambda r: r["dG_act"])
    best = members[0]
    rid = f"r{len(reactions)}"
    for m in members:
        edge_of_row[m["n"]] = rid
    reactions.append({
        "id": rid, "reactants": [species[k]["id"] for k in R], "products": [species[k]["id"] for k in P],
        "dG_act": best["dG_act"], "dG_rxn": best["dG_rxn"],
        "helpers": [species[k]["id"] for k in best["helpers"]],
        "forms_target": any(species[k]["role"] == "target" for k in P),
        "variants": [{"row": m["n"], "reactant": m["reactant"], "product": m["product"], "dG_act": m["dG_act"],
                      "dG_rxn": m["dG_rxn"], "gxtb": m["gxtb"], "depth": m["depth"], "mult": m["mult"],
                      "type": m["type"], "n_ts": m["n_ts"], "helpers": [species[k]["id"] for k in m["helpers"]],
                      "ts": m["ts"]} for m in members]})
reactions.sort(key=lambda r: r["dG_act"])
by_id = {r["id"]: r for r in reactions}
sid = {v["id"]: v for v in species.values()}

# routes of the file, written with merged reactions; identical ones collapse
routes, seen = [], set()
for steps in routes_raw:
    ids = []
    for a, b in steps:
        row = row_by_states.get((a, b))
        if row is None or row["n"] not in edge_of_row:
            ids = None
            break
        ids.append(edge_of_row[row["n"]])
    if ids and tuple(ids) not in seen:
        seen.add(tuple(ids))
        first = by_id[ids[0]]
        start = next((sid[s]["name"] for s in first["reactants"] if sid[s]["role"] == "start"), "?")
        routes.append({"steps": ids, "max_dG_act": max(by_id[i]["dG_act"] for i in ids), "start": start})
routes.sort(key=lambda r: (r["max_dG_act"], len(r["steps"])))
on_route = {i for r in routes for i in r["steps"]}
for r in reactions:
    r["on_route"] = r["id"] in on_route

# ---------------------------------------------------------------- generation: steps from a start species
gen = {v["id"]: 0 for v in species.values() if v["role"] == "start"}
changed = True
while changed:
    changed = False
    for r in reactions:
        need = [s for s in r["reactants"] if sid[s]["has_S"]]
        if need and all(s in gen for s in need):
            g = max(gen[s] for s in need) + 1
            for p in r["products"]:
                if sid[p]["has_S"] and gen.get(p, 99) > g:
                    gen[p] = g
                    changed = True
# S species that no listed (DFT-validated) reaction forms from a start species: they were seeds of the low-level
# search whose forming step did not pass the DFT IRC. Keep them, flagged, in the column their search depth implies.
reached = set(gen)
for v in species.values():
    if v["has_S"] and v["id"] not in gen and not any(v["id"] in r["products"] for r in reactions):
        ds = [m["depth"] for r in reactions if v["id"] in r["reactants"] for m in r["variants"]]
        gen[v["id"]] = max(min(ds) - 1, 1) if ds else 1
changed = True
while changed:
    changed = False
    for r in reactions:
        need = [s for s in r["reactants"] if sid[s]["has_S"]]
        if need and all(s in gen for s in need):
            g = max(gen[s] for s in need) + 1
            for p in r["products"]:
                if sid[p]["has_S"] and p not in gen:
                    gen[p] = g
                    changed = True
for v in species.values():
    v["generation"] = gen.get(v["id"]) if v["has_S"] else None
    v["reached"] = (v["id"] in reached) if v["has_S"] else None
    v["n_in"] = sum(v["id"] in r["products"] for r in reactions)
    v["n_out"] = sum(v["id"] in r["reactants"] for r in reactions)
unreached = [v["smiles"] for v in species.values() if v["has_S"] and not v["reached"]]
if unreached:
    print("S species not reachable from a start species through the listed reactions:", unreached)
for r in reactions:
    r["reached"] = all(sid[s]["reached"] for s in r["reactants"] if sid[s]["has_S"])

# ---------------------------------------------------------------- radial layout
# Ring 0 (centre): start species and the co-reactants H2O, O2, OH. Rings 1..n: sulfur species. Outer ring: every
# sulfur-free product, including a second copy of a co-reactant that is also formed, so no product arrow has to
# run back to the centre. A sulfur species starts on the ring of its generation and is moved only when that
# leaves fewer arrows pointing inward or along a ring (each ring of distance from its generation costs MOVE_COST).
import math

CHAR, PADX, NODE_H = 7.4, 14, 34
MOVE_COST = 0.6


def node_w(v):
    return max(len(v["smiles"]) * CHAR, len(v["name"]) * 6.4) + 2 * PADX


backbone = [v for v in species.values() if v["has_S"]]
pairs = [(a, b) for r in reactions for a in r["reactants"] for b in r["products"]
         if sid[a]["has_S"] and sid[b]["has_S"]]
ring = {v["id"]: v["generation"] for v in backbone}
max_ring = max(ring.values()) + 1


def bad(ring):
    return sum(1.0 if ring[b] < ring[a] else 0.5 if ring[b] == ring[a] else 0.0 for a, b in pairs)


before = (sum(ring[b] < ring[a] for a, b in pairs), sum(ring[b] == ring[a] for a, b in pairs))
improved = True
while improved:
    improved = False
    for v in backbone:
        if v["role"] == "start":
            continue
        k = v["id"]
        mine = [(a, b) for a, b in pairs if k in (a, b)]

        def cost(x):
            t = dict(ring); t[k] = x
            return (sum(1.0 if t[b] < t[a] else 0.5 if t[b] == t[a] else 0.0 for a, b in mine)
                    + MOVE_COST * abs(x - v["generation"]))
        best = min(range(1, max_ring + 1), key=lambda x: (cost(x), abs(x - ring[k])))
        if cost(best) < cost(ring[k]) - 1e-9:
            ring[k] = best
            improved = True
after = (sum(ring[b] < ring[a] for a, b in pairs), sum(ring[b] == ring[a] for a, b in pairs))
n_rings = max(ring.values())
OUTER = n_rings + 1
moved = sum(ring[v["id"]] != v["generation"] for v in backbone)
print(f"rings: {moved} species moved off their generation ring; inward arrows {before[0]} -> {after[0]}, "
      f"same-ring {before[1]} -> {after[1]}, of {len(pairs)} sulfur-to-sulfur links")

TAU = 2 * math.pi


def cmean(angles, fallback=0.0):
    x, y = sum(math.cos(a) for a in angles), sum(math.sin(a) for a in angles)
    return math.atan2(y, x) % TAU if math.hypot(x, y) > 1e-6 else fallback


def adiff(a, b):
    return (a - b + math.pi) % TAU - math.pi


def spread(want, min_share=1.0):
    """Even slots round the ring, in the order of the wanted angles, turned to stay close to them."""
    ids = sorted(want, key=want.get)
    n = len(ids)
    best = None
    for step in range(72):
        off = step * TAU / 72
        for shift in range(n):
            ang = {ids[(i + shift) % n]: (off + i * TAU / n) % TAU for i in range(n)}
            err = sum(adiff(ang[k], want[k]) ** 2 for k in ids)
            if best is None or err < best[0]:
                best = (err, ang)
            if n > 12:
                break                      # the rotation scan is enough on a full ring
    return best[1]


centre = [v for v in species.values() if v["role"] in ("start", "partner")]
centre.sort(key=lambda v: (v["role"] != "start", v["name"]))
slot = {"MSIA": 0.5, "DMSO": 0.0, "H2O": 0.25, "O2": 0.75, "OH": 0.875}    # fractions of a turn
ring.update({v["id"]: 0 for v in species.values() if v["role"] == "start"})
angle = {v["id"]: slot.get(v["name"], i / len(centre)) * TAU for i, v in enumerate(centre)}
nbr = defaultdict(set)
for a, b in pairs:
    nbr[a].add(b); nbr[b].add(a)
for v in backbone:
    angle.setdefault(v["id"], (zlib.crc32(v["smiles"].encode()) % 360) / 360 * TAU)
RADII = [130, 420, 650, 880, 1110, 1340, 1570][:n_rings + 1]
RADII.append(RADII[-1] + 220)             # outer ring of sulfur-free products


order_rings = list(range(1, n_rings + 1))
for sweep in range(16):
    for g in (order_rings if sweep % 2 == 0 else order_rings[::-1]):
        ids = [k for k, x in ring.items() if x == g]
        want = {k: cmean([angle[n] for n in nbr[k] if ring[n] != g] or [angle[k]], angle[k]) for k in ids}
        angle.update(spread(want))

# Refinement: keep the even slots of each ring, but swap species between slots and turn whole rings while that
# shortens the links (squared distance between linked species), so fewer links cut across the centre.
import random
random.seed(7)
link_w = Counter((a, b) if a < b else (b, a) for a, b in pairs if a != b)
links = defaultdict(list)
for (a, b), w in link_w.items():
    links[a].append((b, w)); links[b].append((a, w))
ring_of = dict(ring)


def xy(k, ang=None):
    q = RADII[ring_of[k]]
    t = angle[k] if ang is None else ang
    return q * math.cos(t), q * math.sin(t)


def node_cost(k, ang=None, skip=None):
    x, y = xy(k, ang)
    return sum(w * ((x - xy(n)[0]) ** 2 + (y - xy(n)[1]) ** 2) for n, w in links[k] if n != skip)


def total_cost():
    return sum(node_cost(k) for k in ring_of) / 2


start_cost = total_cost()
for sweep in range(40):
    changed = False
    for g in order_rings:
        ids = [k for k, x in ring_of.items() if x == g]
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                now = node_cost(a, skip=b) + node_cost(b, skip=a)
                new = node_cost(a, angle[b], skip=b) + node_cost(b, angle[a], skip=a)
                if new < now - 1e-6:
                    angle[a], angle[b] = angle[b], angle[a]
                    changed = True
        base = {k: angle[k] for k in ids}
        best = (sum(node_cost(k) for k in ids), 0.0)
        for step in range(1, 120):
            off = step * TAU / 120
            for k in ids:
                angle[k] = (base[k] + off) % TAU
            c = sum(node_cost(k) for k in ids)
            if c < best[0] - 1e-6:
                best = (c, off)
        for k in ids:
            angle[k] = (base[k] + best[1]) % TAU
        changed = changed or best[1] != 0.0
    if not changed:
        break
print(f"ring ordering: link length cost {start_cost:.3g} -> {total_cost():.3g}")

def radius(x):
    i = min(int(x), len(RADII) - 2)
    return RADII[i] + (RADII[i + 1] - RADII[i]) * (x - i)


for r in reactions:
    ra = max(ring[s] for s in r["reactants"] if sid[s]["has_S"])
    pb = [ring[p] for p in r["products"] if sid[p]["has_S"]]
    rb = min(pb) if pb else OUTER
    r["ring"] = ra + 0.32 if rb == ra else (ra + rb) / 2 - (0.12 if rb < ra else 0)
    r["inward"] = rb < ra
    ends = [angle[s] for s in r["reactants"] + r["products"] if sid[s]["has_S"]]
    r["angle"] = cmean(ends, angle[next(s for s in r["reactants"] if sid[s]["has_S"])])
levels = defaultdict(list)
for r in reactions:
    levels[round(r["ring"], 2)].append(r)
for lvl, rs in levels.items():                # keep reaction dots on one circle from sitting on each other
    gap = 15 / radius(lvl)
    rs.sort(key=lambda r: r["angle"])
    if len(rs) * gap >= TAU:
        for i, r in enumerate(rs):
            r["angle"] = i * TAU / len(rs)
        continue
    for _ in range(3):
        for i in range(len(rs)):
            prev = rs[i - 1]
            d = adiff(rs[i]["angle"], prev["angle"]) if len(rs) > 1 else TAU
            if i == 0 and len(rs) > 1:
                d = (rs[0]["angle"] - prev["angle"]) % TAU
            if 0 <= d < gap or (i > 0 and d < 0):
                rs[i]["angle"] = (prev["angle"] + gap) % TAU

rx_angle = {r["id"]: r["angle"] for r in reactions}
outer_ids = [v["id"] for v in species.values() if not v["has_S"]
             and any(v["id"] in r["products"] for r in reactions)]
want = {k: cmean([rx_angle[r["id"]] for r in reactions if k in r["products"]]) for k in outer_ids}
outer_angle = spread(want)

for v in species.values():
    v["w"] = round(node_w(v), 1)
    k = v["id"]
    if v["has_S"]:
        v["ring"], v["angle"] = ring[k], round(angle[k], 4)
    elif v["role"] == "partner":
        v["ring"], v["angle"] = 0, round(angle[k], 4)
        if k in outer_angle:                  # formed as well as consumed: second copy on the outer ring
            v["outer_angle"] = round(outer_angle[k], 4)
    else:
        v["ring"], v["angle"] = OUTER, round(outer_angle[k], 4)
for r in reactions:
    r["angle"] = round(r["angle"], 4)

data = {
    "meta": {"source": [str(SRC / "pathways.txt"), str(SRC / "pathways_all_ts.txt")],
             "written": header[1].strip(), "level": header[3].strip(), "counts": header[5].strip(),
             "n_rows": len(rows), "n_species": len(species), "n_reactions": len(reactions),
             "node_h": NODE_H, "radii": RADII, "n_rings": n_rings,
             "inward_links": after[0], "same_ring_links": after[1], "moved_species": moved},
    "species": sorted(species.values(), key=lambda v: int(v["id"][1:])),
    "reactions": reactions, "routes": routes, "reference_steps": ref_steps,
}
(OUT / "network_data.json").write_text(json.dumps(data, indent=1))
tpl = HERE / "template.html"
if tpl.exists():
    html = tpl.read_text().replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    (OUT / "reaction_network.html").write_text(html)
written = {ALIAS.get(x, x) for row in rows for x in (row["reactant"] + "." + row["product"]).split(".")}
by_key = defaultdict(set)
for x in written:
    by_key[key_of(x)].add(x)
for k, xs in by_key.items():
    if len(xs) > 1:
        print("written differently, treated as one species:", sorted(xs))
print(f"{len(rows)} rows -> {len(species)} species ({len(backbone)} with S), {len(reactions)} reactions, "
      f"{len(routes)} distinct routes; merged rows: {len(rows) - len(reactions)}")
print("generations:", dict(sorted(Counter(v['generation'] for v in backbone).items(), key=lambda kv: (kv[0] is None, kv[0]))))
print("written:", OUT / "reaction_network.html")
