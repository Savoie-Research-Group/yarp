"""
Which DFT IRC runs of a run folder gave no accepted result, why, and for the ones that ran out of
iterations: where the path was heading when it stopped.

    source env.sh
    python scripts/irc_lost_check.py dft/<run>

An IRC is accepted by YARP only if ORCA converged in BOTH directions. This lists every run that was
not, by cause:
  cap      one direction stopped at the iteration cap (%irc MaxIter = max_cycles). The path was
           still being followed. Rerun with a higher max_cycles.
  crash    ORCA ended with an error. Usually a worker problem; rerun as is.
  no output  the job was removed (time limit) and returned nothing. Rerun; if it happens again the
           calculation needs a longer max_runtime.
For "cap" (and for a crash that got far enough to write both end points) the column "would be"
gives the label YARP would assign from the two end-point geometries AS THEY WERE WHEN THE RUN
STOPPED. It is a preview, not a result:
  intended / inverse_intended   the unfinished path already has the bonding of reactant and product:
                                a rerun with more iterations will very likely be accepted as that
  anything else                 not yet at reactant/product bonding; more iterations may or may not
                                get there (a long way to go if the last gradient is still large)
"last max|G|" is the gradient where the truncated direction stopped; ORCA's threshold is 0.002.
Reads only. Does not look at *.attemptN folders of earlier tries.
"""
import pickle
import re
import sys
from pathlib import Path
from types import SimpleNamespace

from helper.read_pkl import _state_smiles
from yarp.reaction.external.irc_val import IRCValTask
from yarp.yarpecule.graph.adjacency import table_generator
from yarp.yarpecule.input_parsers import xyz_parse

run = Path(sys.argv[1])
rx = pickle.load(open(run / "dft.pkl", "rb"))
if (run / "failed_rxns.pkl").exists():
    rx = {**rx, **pickle.load(open(run / "failed_rxns.pkl", "rb"))}
ROW = r"^\s+(\d+)\s+-\d+\.\d+\s+-?\d+\.\d+\s+(\d+\.\d+)\s+(\d+\.\d+)\s*$"


def preview(run_dir, i, rxn):
    f_xyz, b_xyz = run_dir / f"irc_{i}_IRC_F.xyz", run_dir / f"irc_{i}_IRC_B.xyz"
    if not (f_xyz.exists() and b_xyz.exists()):
        return "-"
    try:
        f_adj = table_generator(*xyz_parse(f_xyz, multiple=False))
        b_adj = table_generator(*xyz_parse(b_xyz, multiple=False))
        return IRCValTask._get_rxn_label(SimpleNamespace(rxn=rxn), forward=f_adj, backward=b_adj)
    except Exception as e:                       # a half-written file from a crashed run
        return f"unreadable ({type(e).__name__})"


rows = []
for task in sorted(run.glob("SCRATCH/*_hl_refine.irc_validation")):
    h = task.name.split("_")[0]
    rxn = rx.get(h)
    for run_dir in sorted(task.glob("irc_run*"), key=lambda p: int(p.name[7:])):
        i = run_dir.name[7:]
        out = run_dir / f"irc_{i}.out"
        product = _state_smiles(rxn.product, "canon_smi") if rxn is not None else "?"
        if not out.exists():
            rows.append((h, product, i, "no output", "", "", "-"))
            continue
        t = out.read_text(errors="replace")
        n_conv, cap, err = t.count("THE IRC HAS CONVERGED"), "MAXIMUM NUMBER OF ITERATIONS" in t, "error termination" in t
        if n_conv >= 2 and "ORCA TERMINATED NORMALLY" in t:
            continue                                # accepted
        f, b, s = t.find("FORWARD IRC"), t.find("BACKWARD IRC"), t.find("IRC PATH SUMMARY")
        fw = re.findall(ROW, t[f:b if b > f else None], re.M) if f >= 0 else []
        bw = re.findall(ROW, t[b:s if s > b else None], re.M) if b >= 0 else []
        iters = f"fwd {len(fw)}, bwd {len(bw)}"
        last = (bw or fw or [("", "", "")])[-1] if not cap else (fw[-1] if len(fw) >= len(bw) else bw[-1])
        cause = "cap" if cap else "crash" if err else "unfinished"
        rows.append((h, product, i, cause, iters, last[1], preview(run_dir, i, rxn) if rxn is not None else "-"))

print(f"{run}: {len(rows)} IRC runs without an accepted result")
print(f"{'reaction':<20} {'product':<22} {'run':>3}  {'cause':<10} {'iterations done':<18} {'last max|G|':>11}  would be")
for r in rows:
    print(f"{r[0]:<20} {r[1][:22]:<22} {r[2]:>3}  {r[3]:<10} {r[4]:<18} {r[5]:>11}  {r[6]}")
if not rows:
    print("none")
