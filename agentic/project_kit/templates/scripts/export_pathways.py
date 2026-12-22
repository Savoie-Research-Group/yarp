"""
Write the DFT-IRC validated pathways of one or more DFT runs as plain text, for drawing.

    source env.sh
    python scripts/export_pathways.py <out_dir> <run_dir> [<run_dir> ...] [--ref FILE] [--ref-label TEXT] [--lot KEY]
                                          [--previous RUN_DIR [RUN_DIR ...]] [--previous-label TEXT]
    e.g. python scripts/export_pathways.py dft/results dft/<rerun> dft/<run> --ref inputs/reference.tsv \
             --ref-label "<where the reference values come from>"

A reaction that appears in several runs is taken from the FIRST run listed that contains it
(so list reruns before the run they redo). Two files are written:

  <out_dir>/pathways.txt          one arrow per product: the lowest barrier among all transition
                                  states whose DFT IRC connects reactant and product, the reaction
                                  free energy, and the reference barrier where there is one
  <out_dir>/pathways_all_ts.txt   the same arrows, each followed by every such transition state with
                                  its own barrier, lowest first

Barrier = G(TS) - G(reactant) in kcal/mol from the stored free energies (not YARP's `barrier`
field, which is measured from the product side for an inverse_intended TS).
"intended" and "inverse_intended" both mean the IRC connects this reaction's reactant and product.
--ref is an optional text file of reference barriers, one "<product SMILES> <tab> <barrier>" per line
(a line starting with '#' is a comment); products are matched to it ignoring stereochemistry. Without it the ref and
diff columns are left out.
--previous names run folders of an earlier search of the same reactant (each read on its own, by the
same rules); pathways.txt then ends with a section saying which products are new here, which both
found, and which only the earlier search found. The specification of the two files: agentic/docs/pathway_export_format.md in the YARP checkout.
"""
import argparse
import pickle
from pathlib import Path

from rdkit import Chem
from helper.read_pkl import _state_smiles

ap = argparse.ArgumentParser()
ap.add_argument("out_dir"); ap.add_argument("runs", nargs="+")
ap.add_argument("--ref"); ap.add_argument("--ref-label", default="reference")
ap.add_argument("--lot", default="@@DFT_LOT@@_orca", help="'<lot>_<software>' key of the DFT stage")
ap.add_argument("--previous", nargs="+", default=[]); ap.add_argument("--previous-label", default="previous search")
args = ap.parse_args()
out_dir, runs = Path(args.out_dir), [Path(p) for p in args.runs]
D, GOOD = args.lot, ("intended", "inverse_intended")


def flat(smi):
    """SMILES without stereochemistry, fragments sorted: the key products are matched by."""
    parts = []
    for part in smi.split("."):
        mol = Chem.MolFromSmiles(part)
        if mol is None:
            return smi
        Chem.RemoveStereochemistry(mol)
        parts.append(Chem.MolToSmiles(mol))
    return ".".join(sorted(parts))


REF = {}
if args.ref:
    for line in Path(args.ref).read_text().splitlines():
        if line.lstrip().startswith("#"):       # whole-line comments only: '#' is also the SMILES triple bond
            continue
        fields = line.split()
        if len(fields) == 2:
            REF[flat(fields[0])] = float(fields[1])
def result_pickles(run):
    """The reactions of a run folder: its result pickle (named in STATUS.json) plus failed_rxns.pkl."""
    import json
    name = "dft.pkl"
    if (run / "STATUS.json").exists():
        name = json.load(open(run / "STATUS.json")).get("reaction_output_file", name)
    rx = pickle.load(open(run / name, "rb"))
    if (run / "failed_rxns.pkl").exists():
        rx = {**rx, **pickle.load(open(run / "failed_rxns.pkl", "rb"))}
    return rx


def collect(run_dirs, share_reactions=True):
    """
    Validated pathways of some runs: {flat product SMILES: {...}}, plus counts. With share_reactions
    a reaction found in several runs is taken from the first one only (reruns of one search);
    without it every run is read in full (independent searches).
    """
    seen, products, n_rxn, n_valid = set(), {}, 0, 0
    for run in run_dirs:
        for h, rxn in result_pickles(run).items():
            if share_reactions and h in seen:
                continue
            seen.add(h); n_rxn += 1
            r = rxn.reactant.conformers.get(f"rpopt_{D}"); p = rxn.product.conformers.get(f"rpopt_{D}")
            if r is None or r.properties.get("gibbs_free_energy_kcal_per_mol") is None:
                continue
            g_r = r.properties["gibbs_free_energy_kcal_per_mol"]
            g_p = p.properties.get("gibbs_free_energy_kcal_per_mol") if p is not None else None
            dg = g_p - g_r if g_p is not None else None
            r_smi, p_smi = _state_smiles(rxn.reactant, "canon_smi"), _state_smiles(rxn.product, "canon_smi")
            valid = False
            for key, conf in rxn.ts_geom.items():
                if not key.endswith(f"tsopt_{D}") or conf.properties.get("irc_outcome") not in GOOD:
                    continue
                valid = True
                entry = products.setdefault(flat(p_smi), {"reactant": r_smi, "product": p_smi, "dg": dg, "ts": []})
                entry["ts"].append({
                    "barrier": conf.properties["gibbs_free_energy_kcal_per_mol"] - g_r, "irc": conf.properties["irc_outcome"],
                    "imag": min(float(x) for x in conf.vibrational_freqs), "run": run.name, "reaction": h,
                    "ts": key.split("_")[0],
                })
            n_valid += valid
    for entry in products.values():
        entry["ts"].sort(key=lambda t: t["barrier"])
    return products, n_rxn, n_valid


products, n_rxn, n_valid = collect(runs)

order = sorted(products, key=lambda k: products[k]["ts"][0]["barrier"])
out_dir.mkdir(parents=True, exist_ok=True)

reactants = sorted({e["reactant"] for e in products.values()})
head = [
    f"DFT-IRC validated pathways from {', '.join(reactants)}",
    f"Level of theory (YARP key): {D}; TS optimized from the xTB TS; IRC run at the same level.",
    f"Runs (first listed wins for a reaction in several): {', '.join(str(r) for r in runs)}",
    f"Reactions examined: {n_rxn}; with at least one IRC-validated TS: {n_valid}; distinct products: {len(products)}",
    "dG_act = G(TS) - G(reactant), dG_rxn = G(product) - G(reactant), kcal/mol, 298.15 K.",
]
if REF:
    head += [f"ref    = {args.ref_label}; '-' = product not in that table.",
             "Products are matched to the reference ignoring stereochemistry."]
head += ["SMILES can be pasted into ChemDraw; fragments of one state are separated by a dot.", ""]

ref_cols = f" {'ref':>7} {'diff':>6}" if REF else ""
lines = head + [f"{'#':>2}  {'reactant':<9}      {'product':<24} {'dG_act':>7} {'dG_rxn':>7}{ref_cols}  n_TS", "-" * (86 if REF else 71)]
for n, key in enumerate(order, 1):
    e = products[key]; best = e["ts"][0]; ref = REF.get(key)
    ref_txt = f"{ref:.2f}" if ref else "-"
    diff_txt = f"{best['barrier'] - ref:+.1f}" if ref else ""
    ref_part = f" {ref_txt:>7} {diff_txt:>6}" if REF else ""
    lines.append(f"{n:>2}  {e['reactant']:<9} ---> {e['product']:<24} {best['barrier']:>7.2f} {e['dg']:>7.2f}"
                 f"{ref_part}  {len(e['ts'])}")
lines += ["", "Arrow labels, ready to copy:", ""]
for key in order:
    e = products[key]; best = e["ts"][0]; ref = REF.get(key)
    label = f"dG_act = {best['barrier']:.1f}" + (f" (ref {ref:.1f})" if ref else "")
    lines.append(f"{e['reactant']}  --[ {label} ]-->  {e['product']}")
if REF:
    missing = [k for k in REF if k not in products]
    lines += ["", f"Reference products without a validated pathway here: {', '.join(missing) if missing else 'none'}"]

if args.previous:
    prev_runs = [Path(p) for p in args.previous]
    prev, _, _ = collect(prev_runs, share_reactions=False)

    def n_runs(key):
        return len({t["run"] for t in prev[key]["ts"]})

    def ref_note(key):
        return f"   ref {REF[key]:.2f}" if key in REF else ("   not in the reference" if REF else "")

    new_here = [k for k in order if k not in prev]
    both = [k for k in order if k in prev]
    only_prev = sorted((k for k in prev if k not in products), key=lambda k: prev[k]["ts"][0]["barrier"])
    lines += ["", "=" * 86,
              f"Comparison with the previous search: {args.previous_label}",
              (f"Previous runs ({len(prev_runs)}): {', '.join(p.name for p in prev_runs)}   in {prev_runs[0].parent}"
               if len({p.parent for p in prev_runs}) == 1 else
               f"Previous runs ({len(prev_runs)}): {', '.join(str(p) for p in prev_runs)}"),
              "Read with the same rules as above (validated = DFT IRC intended or inverse_intended; dG_act from the",
              "stored free energies). 'in N runs' = number of previous runs with a validated pathway to that product.",
              "", f"A. Validated here, in none of the previous runs ({len(new_here)}):"]
    lines += [f"   {products[k]['reactant']}  --[ dG_act = {products[k]['ts'][0]['barrier']:.2f} ]-->  {products[k]['product']}{ref_note(k)}"
              for k in new_here] or ["   none"]
    lines += ["", f"B. Validated here and in the previous search ({len(both)}):",
              f"   {'product':<24} {'here':>7} {'previous best':>14}  in N runs"]
    lines += [f"   {products[k]['product']:<24} {products[k]['ts'][0]['barrier']:>7.2f} {prev[k]['ts'][0]['barrier']:>14.2f}  {n_runs(k)} of {len(prev_runs)}"
              for k in both]
    lines += ["", f"C. Validated in the previous search, not here ({len(only_prev)}):"]
    lines += [f"   {prev[k]['reactant']}  --[ dG_act = {prev[k]['ts'][0]['barrier']:.2f} ]-->  {prev[k]['product']}   in {n_runs(k)} of {len(prev_runs)}{ref_note(k)}"
              for k in only_prev] or ["   none"]
    if REF:
        missed = [k for k in REF if k not in prev]
        per_run = {p.name: sum(any(t["run"] == p.name for t in prev[k]["ts"]) for k in REF if k in prev) for p in prev_runs}
        lines += ["", f"Reference products with a validated pathway in the previous search: {len(REF) - len(missed)} of {len(REF)}"
                      f" over all runs together (per run: {', '.join(f'{k} {v}' for k, v in per_run.items())}).",
                  f"Reference products the previous search never validated: {', '.join(missed) if missed else 'none'}"]
(out_dir / "pathways.txt").write_text("\n".join(lines) + "\n")

lines = head + ["Every transition state whose DFT IRC connects KHP and the product, lowest barrier first.",
                "imag = imaginary frequency of the TS (cm-1). run/reaction/TS identify the calculation.", ""]
for n, key in enumerate(order, 1):
    e = products[key]; ref = REF.get(key)
    label = ", ".join(f"{t['barrier']:.1f}" for t in e["ts"])
    lines.append(f"{n:>2}  {e['reactant']}  --[ dG_act = {label} ]-->  {e['product']}"
                 f"      dG_rxn = {e['dg']:.2f}" + ((f"   ref = {ref:.2f}" if ref else "   ref = -") if REF else ""))
    for t in e["ts"]:
        lines.append(f"      {t['barrier']:>7.2f}   {t['irc']:<17} imag {t['imag']:>8.1f}   {t['run']} / {t['reaction']} / TS {t['ts']}")
    lines.append("")
(out_dir / "pathways_all_ts.txt").write_text("\n".join(lines) + "\n")
print(f"wrote {out_dir}/pathways.txt and {out_dir}/pathways_all_ts.txt: {len(products)} products, "
      f"{sum(len(e['ts']) for e in products.values())} validated TS")
