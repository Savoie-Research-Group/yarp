"""
Write a pickle with a subset of the reactions of an xTB run, as the starting point of a DFT run.

    python select_reactions.py <xtb.pkl> <out.pkl> <N | all | validated | hash1,hash2,...>

With a number N: the first N reactions whose xTB IRC is "intended" or "inverse_intended" (well-behaved
cases for a pilot). With "all": every reaction in the pickle. With "validated": every reaction whose
xTB IRC is "intended" or "inverse_intended" (what a second-chance TS search hands to DFT). With a
comma-separated list of reaction hashes: exactly those reactions. Prints what it selected.
(Reactions are not ranked by YARP's stored xTB barrier: that value is not always measured from the
reactant side.)
"""
import pickle
import sys

src, out, n = sys.argv[1], sys.argv[2], sys.argv[3]
reactions = pickle.load(open(src, "rb"))
KEY = "xtb_pysisyphus"

if n == "all":
    chosen = dict(reactions)
elif n == "validated":
    chosen = {h: r for h, r in reactions.items() if (r.outcome_label or {}).get(KEY) in ("intended", "inverse_intended")}
elif not n.isdigit():
    # a comma-separated list of reaction hashes, e.g. to rerun chosen reactions in a small run
    wanted = [h.strip() for h in n.split(",") if h.strip()]
    missing = [h for h in wanted if h not in reactions]
    if missing:
        sys.exit(f"not in {src}: {', '.join(missing)}")
    chosen = {h: reactions[h] for h in wanted}
else:
    ok = [h for h, r in reactions.items() if (r.outcome_label or {}).get(KEY) in ("intended", "inverse_intended")]
    chosen = {h: reactions[h] for h in ok[:int(n)]}

pickle.dump(chosen, open(out, "wb"))
print(f"selected {len(chosen)} of {len(reactions)} reactions from {src}")
for h, r in chosen.items():
    n_ts = sum("tsopt_" + KEY in k for k in r.ts_geom)
    print(f"  {h}  xTB IRC: {(r.outcome_label or {}).get(KEY)}  xTB TS: {n_ts}")
