"""
Per-reaction DFT summary of a run: is the IRC intended, and what is the barrier?

    source env.sh
    python scripts/irc_report.py dft/<run>            # table
    python scripts/irc_report.py dft/<run> --per-ts   # one more line per transition state

Columns
  DFT IRC     YARP's label for the reaction at DFT level:
                intended          the IRC connects this reaction's reactant and product
                inverse_intended  the same, with the path traced from the product side (also a success)
                unintended        the TS connects something else
                -                 no accepted IRC yet (see the "IRC task" column)
  dG‡ R->TS   G(TS) - G(reactant), in kcal/mol, computed here from the stored free energies, for the
              lowest TS whose IRC is intended or inverse_intended (if none: the lowest TS with any
              accepted IRC; if none: the lowest TS found). YARP's own `barrier` field is not used:
              for an inverse_intended TS it is measured from the product side, and YARP then picks
              the reaction's TS and label by that value.
  dG rxn      G(product) - G(reactant)
  xTB IRC     the xTB label of the same reaction, for comparison
  TS ok       k/n: n = distinct DFT transition states of this reaction that an IRC is run for
              (TS optimizations that converged to a first-order saddle point, duplicates removed);
              k = how many of them have an accepted IRC result, whatever its label. These are
              different transition states of one run, not replicas. k < n after the task has ended
              means an IRC run was lost (job removed, ORCA crash, or iteration cap in one direction).
  IRC task    state of the DFT IRC task in STATUS.json (submitted = still running)
  removed / rerun
              jobs the pool removed before they finished (over the run time limit, or held too
              long). Such a job returns no output at all. YARP submits it again by itself
              (`htcondor_auto_rerun` times, default 1); this column says what happened:
                TS opt: rerun 1x, ok              removed once, the automatic rerun returned
                IRC: rerun 1x, running            the automatic rerun is still out
                IRC: run 2 NO OUTPUT (rerun 1x)   removed again on the rerun: that run is lost
                TS opt: NO OUTPUT (not rerun)     removed, and no automatic rerun was made (run
                                                  from before this feature, or it is turned off)
              "run N" is the N-th transition state; without it the whole task was one job.
  --per-ts    per transition state: its IRC outcome, or "IRC running" / "IRC not started" while the
              task is still out, or "IRC lost or failed" when the task is over and this TS got no
              accepted IRC (job removed, ORCA crash, or iteration cap in one direction)

Reads <run>/dft.pkl, <run>/failed_rxns.pkl if present, <run>/STATUS.json, and for the last column
the htcondor.log of the TS-optimization and IRC task folders. Changes nothing.
"""
import argparse
import json
import pickle
from pathlib import Path

from helper.read_pkl import _state_smiles

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--per-ts", action="store_true")
ap.add_argument("--lot", default="@@DFT_LOT@@_orca", help="'<lot>_<software>' key of the DFT stage")
ap.add_argument("--stage", default="hl_refine")
args = ap.parse_args()
run, D, X = Path(args.run_dir), args.lot, "xtb_pysisyphus"

reactions = pickle.load(open(run / "dft.pkl", "rb"))
failed = pickle.load(open(run / "failed_rxns.pkl", "rb")) if (run / "failed_rxns.pkl").exists() else {}
status = json.load(open(run / "STATUS.json"))["reactions"]


try:        # YARP with automatic reruns of removed jobs
    from yarp.reaction.external.job_manager import HTCondorJobManager
    _removed_in_log = HTCondorJobManager().removed_runs
except (ImportError, AttributeError):
    _removed_in_log = None


def removed_note(h):
    """What the pool removed for this reaction's TS optimization and IRC, and what the reruns did."""
    notes, lost_irc = [], []
    for task_type, name in (("transition_state_optimization", "TS opt"), ("irc_validation", "IRC")):
        meta = status.get(h, {}).get("tasks", {}).get(f"{args.stage}.{task_type}", {})
        reruns, state = meta.get("auto_reruns", 0), meta.get("status")
        lost = meta.get("lost_runs")
        if lost is None and state != "submitted" and not reruns and _removed_in_log and meta.get("scratch_dir"):
            lost = _removed_in_log(meta["scratch_dir"])        # a run made before YARP recorded it
        if state == "submitted" and reruns:
            notes.append(f"{name}: rerun {reruns}x, running")
        elif lost:
            runs = "" if lost == ["job"] else "run " + ",".join(r.rsplit("run", 1)[-1] for r in lost) + " "
            notes.append(f"{name}: {runs}NO OUTPUT ({f'rerun {reruns}x' if reruns else 'not rerun'})")
            if task_type == "irc_validation":
                lost_irc = [r.rsplit("run", 1)[-1] for r in lost]
        elif reruns:
            notes.append(f"{name}: rerun {reruns}x, ok")
    return "; ".join(notes), lost_irc


def gibbs(conf):
    return conf.properties.get("gibbs_free_energy_kcal_per_mol") if conf is not None else None


def fmt(x):
    return f"{x:7.2f}" if isinstance(x, (int, float)) else f"{'-':>7}"


rows, counts = [], {}
for h, rxn in {**reactions, **failed}.items():
    g_r = gibbs(rxn.reactant.conformers.get(f"rpopt_{D}"))
    g_p = gibbs(rxn.product.conformers.get(f"rpopt_{D}"))
    ts = {k: c for k, c in rxn.ts_geom.items() if k.endswith(f"tsopt_{D}")}
    accepted = {k: c for k, c in ts.items() if c.properties.get("irc_outcome")}
    # TS that are sent to IRC: not a duplicate of another TS of this reaction, and a first-order saddle
    expected = {k: c for k, c in ts.items() if not c.properties.get("duplicate_of")
                and c.vibrational_freqs is not None and sum(f < -1e-2 for f in c.vibrational_freqs) == 1}
    label = (getattr(rxn, "outcome_label", {}) or {}).get(D) or "-"
    # lowest TS among those whose IRC connects reactant and product (either direction); failing
    # that, among those with any accepted IRC; failing that, the lowest TS found
    good = ("intended", "inverse_intended")
    pool = ([c for c in accepted.values() if c.properties["irc_outcome"] in good]
            or list(accepted.values()) or list(ts.values()))
    g_ts = min((gibbs(c) for c in pool if gibbs(c) is not None), default=None)
    task = status.get(h, {}).get("tasks", {}).get(f"{args.stage}.irc_validation", {}).get("status", "?")
    if h in failed:
        task += " (reaction failed)"
    counts[label] = counts.get(label, 0) + 1
    rows.append((h, _state_smiles(rxn.product, "canon_smi"), label,
                 g_ts - g_r if None not in (g_ts, g_r) else None,
                 g_p - g_r if None not in (g_p, g_r) else None,
                 (getattr(rxn, "outcome_label", {}) or {}).get(X, "-"), f"{len(accepted)}/{len(expected)}", task, ts, g_r,
                 *removed_note(h)))

print(f"{run}: {len(rows)} reactions   " + "   ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
n_lost = sum("NO OUTPUT" in r[10] for r in rows)
n_rerun = sum("rerun" in r[10] and "not rerun" not in r[10] for r in rows)
print(f"jobs removed by the pool: {n_lost} reactions with a run that returned NO OUTPUT; "
      f"{n_rerun} reactions with an automatic rerun (see the last column)")
print(f"{'reaction':<20} {'product':<24} {'DFT IRC':<17} {'dG‡ R->TS':>9} {'dG rxn':>7}  {'xTB IRC':<17} {'TS ok':<6} {'IRC task':<38} removed / rerun")
for h, smi, label, barrier, dg, xlabel, n_ts, task, ts, g_r, note, lost_irc in sorted(rows, key=lambda r: (r[2] == "-", r[3] is None, r[3] or 0)):
    print(f"{h:<20} {str(smi)[:24]:<24} {label:<17} {fmt(barrier):>9} {fmt(dg):>7}  {xlabel:<17} {n_ts:<6} {task:<38} {note}")
    if args.per_ts:
        for k, c in sorted(ts.items()):
            b = gibbs(c) - g_r if None not in (gibbs(c), g_r) else None
            # without an outcome: say whether the IRC is still to come or was lost
            waiting = {"submitted": "IRC running", "pending": "IRC not started", "ready": "IRC not started"}
            missing = waiting.get(task.split()[0], "IRC lost or failed")
            if c.properties.get("duplicate_of"):
                missing = f"same as TS {c.properties['duplicate_of'].split('_')[0]}"      # no IRC is run for a duplicate
            elif c.vibrational_freqs is None or sum(f < -1e-2 for f in c.vibrational_freqs) != 1:
                missing = "not a saddle point"                                            # no IRC is run for it either
            if k.split("_")[0] in lost_irc:
                missing = "IRC job removed, NO OUTPUT"
            print(f"{'':<20}   {k.split('_')[0]:>2}: {c.properties.get('irc_outcome', missing):<26} dG‡ R->TS {fmt(b)}")
