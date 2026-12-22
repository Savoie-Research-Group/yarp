#!/usr/bin/env python3
"""
For the reactions of a refinement run whose transition-state optimization
failed, was removed by the pool and rerun, or is taking far longer than the
rest: collect the low-level TSs that exist for them, were validated by the
low-level IRC, and were never sent to this run -- the start of a new
refinement run. If there are none, say so.

A refinement stage (e.g. DFT) makes no TS guess: it re-optimizes the TS found at
the lower level. When that TS is a poor starting point, the optimization fails
or runs for hours without converging, and the same job again gives the same
result. What can be offered instead is a TS already found at the low level and
not used yet: a refinement run starts from ONE low-level run, and other
low-level runs of the same reactions (replicas) hold TSs of their own.

    python -m helper.ts_retry_candidates <run_dir> --pool <low_level.pkl> [<low_level.pkl> ...]
    python -m helper.ts_retry_candidates <run_dir> --pool ... --hashes <hash1,hash2>   # these reactions, now
    python -m helper.ts_retry_candidates <run_dir> --pool ... --threshold 0.8
    python -m helper.ts_retry_candidates <run_dir> --pool ... --out <folder>           # default: <run_dir>/ts_retry

Which reactions are picked (`--stage`, default hl_refine, names the refinement stage):

    ts_failed    the stage's TS optimization finished with an error (no TS at this level)
    ts_rerun     a job of the stage's TS optimization was removed by the pool, as recorded by the
                 driver's automatic rerun (`auto_reruns`, `removed_runs`, `lost_runs` in the STATUS
                 entry). This is the event that triggers the look-up; no threshold applies.
    ts_running   the stage's TS optimization is still out. Picked only once the batch is far
                 enough: at least `--threshold` (default 0.9) of the stage's TS optimizations
                 that were started have finished (or with --force).
    irc_failed   with --include-irc-failed: the stage's IRC finished with an error
    requested    named with --hashes (then only those are looked at)

What is taken for a picked reaction: a low-level TS from the pool that
  - has a low-level IRC label of "intended" or "inverse_intended" (validated),
  - is a valid saddle point, and
  - is no duplicate (conformer.is_duplicate_of) of any TS the run already
    received, nor of one already taken.
"Already received" is read from the pickle the run started from
(`initial_structure` `source` in its stored input; `--sent` overrides it).

Exit codes: 0 at least one unused validated TS was found; 4 reactions were
picked but NONE has an unused validated TS ("not available"); 3 nothing was
picked (no failure, no rerun event, and the batch is below the threshold).

Written to the output folder (not with exit code 3):

    unused_ts_reactions.pkl  {hash: reaction} for the picked reactions with at least one unused
                             validated TS. Each is a copy of the reaction as this run received it
                             (same reactant, product and low-level results), with its low-level
                             TSs replaced by the unused ones. Use it as the `initial_structure`
                             (type yarp_pickle, mode reaction) of a new refinement run.
    candidates.tsv           hash, reason, number of unused validated TSs or "not available",
                             the pickles they came from, reactant, product
    hashes.txt               the picked hashes on one line, comma-separated

When no unused validated TS is available, the only other source of a new
starting TS is a new search at another level of theory (see NO_TS_OPTION
below); repeating the search at the same level mostly returns the same TS.
`--new-search` writes fresh reaction objects (`retry_reactions.pkl`) for such a
search to start from.

The run itself is only read. Reactions still out are NOT cancelled.
"""
import argparse
import copy
import json
import pickle
import re
import sys
from pathlib import Path

from helper.xyz_smiles_from_pkl import _state_smiles
from yarp.reaction.reaction import reaction
from yarp.yarpecule.graph.adjacency import compare_adjacency

FINISHED = ("terminated_normally", "finished_with_error", "filtered_out")
NOT_STARTED = ("pending", "ready")
VALIDATED = ("intended", "inverse_intended")
BELOW_THRESHOLD = 3     # exit code: nothing picked
NOT_AVAILABLE = 4       # exit code: reactions picked, none has an unused validated TS
# Printed when a picked reaction has no unused validated TS.
NO_TS_OPTION = ("Option: a new conformer search (CREST) and TS search with g-xTB instead of GFN2-xTB. "
                "NOT POSSIBLE AT THIS TIME: there is no container with CREST at g-xTB "
                "(YARP's CREST step accepts gfn2, gfn1 and gfnff only).")


def ts_progress(status: dict, stage: str):
    """
    (finished, started) counts of the stage's TS optimizations. A task that was
    never started (an earlier step of its reaction is unfinished or failed) is
    left out of both: it says nothing about how the TS searches are going.
    """
    task_id = f"{stage}.transition_state_optimization"
    states = [entry["tasks"][task_id]["status"] for entry in status["reactions"].values()
              if task_id in entry.get("tasks", {})]
    started = [s for s in states if s not in NOT_STARTED]
    return sum(s in FINISHED for s in started), len(started)


def had_rerun_event(meta: dict) -> bool:
    """True if the driver recorded that the pool removed a job of this task (see progress_yarp)."""
    return bool(meta.get("auto_reruns") or meta.get("removed_runs") or meta.get("lost_runs"))


def pick_candidates(status: dict, stage: str, include_running: bool, include_irc_failed: bool = False,
                    hashes=None) -> dict:
    """
    {reaction hash: reason} for the reactions that need another starting TS.
    With `hashes`, exactly those (reason "requested" unless one of the others applies).
    """
    ts_id, irc_id = f"{stage}.transition_state_optimization", f"{stage}.irc_validation"
    picked = {}
    for rxn_hash, entry in status["reactions"].items():
        if hashes is not None and rxn_hash not in hashes:
            continue
        tasks = entry.get("tasks", {})
        ts_meta = tasks.get(ts_id, {})
        ts_state = ts_meta.get("status")
        if ts_state == "finished_with_error":
            picked[rxn_hash] = "ts_failed"
        elif ts_state == "submitted" and had_rerun_event(ts_meta):
            picked[rxn_hash] = "ts_rerun"
        elif ts_state == "submitted" and include_running:
            picked[rxn_hash] = "ts_running"
        elif include_irc_failed and tasks.get(irc_id, {}).get("status") == "finished_with_error":
            picked[rxn_hash] = "irc_failed"
        elif hashes is not None:
            picked[rxn_hash] = "requested"
    return picked


def fresh_reaction(old):
    """
    A new reaction object with the reactant and product graphs of `old` and
    none of its results, or None if the reactant has no geometry of its own
    bonding (the low-level pre-optimization starts from it and would reject
    the reaction).
    """
    r_graph = old.reactant.graph
    if not compare_adjacency(r_graph.elements, r_graph.geo, r_graph.adj_mat)[0]:
        return None
    return reaction(r_graph, old.product.graph)


def _low_level_ts(rxn, level):
    """[(key, conformer)] of a reaction's optimized TSs at `level` ('<lot>_<software>'), in stored order."""
    return [(k, c) for k, c in rxn.ts_geom.items() if f"tsopt_{level}" in k]


def unused_ts(sent_rxn, pool, level="xtb_pysisyphus"):
    """
    Low-level TSs of one reaction that exist in `pool` and were not sent.

    `sent_rxn`: the reaction as the refinement run received it. `pool`: list of
    (label, reaction) for the same reaction in other low-level runs. Returns
    [(label, key, conformer)]: TSs validated by the low-level IRC (outcome
    "intended" or "inverse_intended") that are valid saddle points and no
    duplicate of any TS of `sent_rxn` nor of one already taken.
    """
    known = [c for _, c in _low_level_ts(sent_rxn, level)]
    taken = []
    for label, rxn in pool:
        for key, conf in _low_level_ts(rxn, level):
            if conf.properties.get("irc_outcome") not in VALIDATED:
                continue
            if conf.geo is None or not conf.is_valid_ts():
                continue
            if any(conf.is_duplicate_of(other) for other in known):
                continue
            known.append(conf)
            taken.append((label, key, conf))
    return taken


def with_unused_ts(sent_rxn, taken, level="xtb_pysisyphus"):
    """
    A copy of `sent_rxn` whose low-level TSs are replaced by the `taken` ones
    (numbered from 1). Everything else is kept, so a refinement run recognizes
    the low-level stages as done and goes straight to refining these TSs.
    """
    new = copy.deepcopy(sent_rxn)
    for key in [k for k, _ in _low_level_ts(new, level)]:
        del new.ts_geom[key]
    for i, (label, key, conf) in enumerate(taken, start=1):
        conf = copy.deepcopy(conf)
        new_key = re.sub(r"^\d+_", f"{i}_", key)
        if getattr(conf, "type", None) == key:
            conf.type = new_key
        conf.properties["taken_from"] = f"{label}:{key}"
        conf.properties.pop("duplicate_of", None)
        new.ts_geom[new_key] = conf
    return new


def _load_reactions(path):
    with open(path, "rb") as fh:
        return {str(k): v for k, v in pickle.load(fh).items()}


def select(run_dir, stage="hl_refine", threshold=0.9, force=False, include_irc_failed=False,
           pool=(), sent=None, level="xtb_pysisyphus", new_search=False, hashes=None):
    """
    Read a run and return a dict with: finished, started, fraction, far_enough,
    picked {hash: reason}, unused {hash: [(label, key, conformer)]},
    unused_reactions {hash: reaction} (only with `pool`), reactions {hash: new
    reaction} (only with `new_search`), skipped {hash: why}.
    `pool`: paths of low-level pickles to look for unused TSs in.
    """
    run_dir = Path(run_dir)
    status_files = [f for f in sorted(run_dir.glob("*.json")) if f.name != "failed_status.json"]
    if not status_files:
        raise FileNotFoundError(f"No STATUS json in {run_dir}")
    status = json.loads(status_files[0].read_text())
    finished, started = ts_progress(status, stage)
    fraction = finished / started if started else 0.0
    far_enough = started > 0 and fraction >= threshold

    result = {"finished": finished, "started": started, "fraction": fraction, "far_enough": far_enough,
              "picked": {}, "unused": {}, "unused_reactions": {}, "reactions": {}, "skipped": {}, "described": {}}
    # Failures and rerun events are always looked at; the slow tail only once the batch is far enough.
    result["picked"] = pick_candidates(status, stage, include_running=far_enough or force,
                                       include_irc_failed=include_irc_failed,
                                       hashes=set(hashes) if hashes is not None else None)
    if not result["picked"]:
        return result

    # 1. low-level TSs that exist and were not sent to this run
    if pool:
        if sent is None:
            sent = status.get("input_config", {}).get("initialize", {}).get("initial_structure", {}).get("source")
        if not sent or not Path(sent).exists():
            raise FileNotFoundError(f"Cannot find the pickle this run started from ({sent}); give it with --sent")
        sent_rxns = _load_reactions(sent)
        pools = [(str(path), _load_reactions(path)) for path in pool if Path(path).resolve() != Path(sent).resolve()]
        for rxn_hash in result["picked"]:
            if rxn_hash not in sent_rxns:
                result["skipped"][rxn_hash] = "not in the pickle this run started from"
                continue
            result["described"][rxn_hash] = sent_rxns[rxn_hash]
            taken = unused_ts(sent_rxns[rxn_hash], [(label, rxns[rxn_hash]) for label, rxns in pools if rxn_hash in rxns], level)
            result["unused"][rxn_hash] = taken
            if taken:
                result["unused_reactions"][rxn_hash] = with_unused_ts(sent_rxns[rxn_hash], taken, level)

    # 2. optional: fresh objects for a completely new low-level search
    if new_search:
        stored = {}
        for name in (status.get("reaction_output_file"), "failed_rxns.pkl"):
            path = run_dir / name if name else None
            if path and path.exists():
                stored.update(_load_reactions(path))
        for rxn_hash in result["picked"]:
            old = stored.get(rxn_hash)
            if old is None:
                result["skipped"][rxn_hash] = "reaction object not found in the run's pickles"
                continue
            new = fresh_reaction(old)
            if new is None:
                result["skipped"][rxn_hash] = "reactant has no geometry matching its own bonding"
                continue
            result["reactions"][rxn_hash] = new
    return result


def write(result: dict, out_dir, pool_given=False, new_search=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if pool_given:
        with open(out_dir / "unused_ts_reactions.pkl", "wb") as fh:
            pickle.dump(result["unused_reactions"], fh)
    if new_search:
        with open(out_dir / "retry_reactions.pkl", "wb") as fh:
            pickle.dump(result["reactions"], fh)
    described = {**result.get("described", {}), **result["reactions"], **result["unused_reactions"]}
    with open(out_dir / "candidates.tsv", "w") as fh:
        fh.write("hash\treason\tunused_ts\tunused_ts_from\treactant\tproduct\n")
        for rxn_hash, reason in result["picked"].items():
            taken = result["unused"].get(rxn_hash)
            n = "" if taken is None else (str(len(taken)) if taken else "not available")
            sources = "" if not taken else ";".join(sorted({label for label, _, _ in taken}))
            rxn = described.get(rxn_hash)
            smiles = [_state_smiles(rxn.reactant, "canon_smi"), _state_smiles(rxn.product, "canon_smi")] if rxn else ["", ""]
            fh.write(f"{rxn_hash}\t{reason}\t{n}\t{sources}\t{smiles[0]}\t{smiles[1]}\n")
    (out_dir / "hashes.txt").write_text(",".join(result["picked"]) + "\n")


def cli():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir")
    parser.add_argument("--pool", nargs="+", default=[], metavar="PKL",
                        help="low-level pickles to look for unused validated TSs in (e.g. the other replicas' pickles)")
    parser.add_argument("--sent", default=None, help="the pickle the run started from (default: read from the run's stored input)")
    parser.add_argument("--level", default="xtb_pysisyphus", help="'<lot>_<software>' of the low-level TSs (default xtb_pysisyphus)")
    parser.add_argument("--hashes", default=None, help="comma-separated reaction hashes: look at exactly these, now")
    parser.add_argument("--new-search", action="store_true",
                        help="also write fresh reaction objects for a new low-level search (see NO_TS_OPTION)")
    parser.add_argument("--stage", default="hl_refine", help="refinement stage whose TS optimizations are looked at (default hl_refine)")
    parser.add_argument("--threshold", type=float, default=0.9,
                        help="fraction of the started TS optimizations that must have finished before those still out are picked (default 0.9)")
    parser.add_argument("--force", action="store_true", help="pick those still out whatever the batch's progress")
    parser.add_argument("--include-irc-failed", action="store_true", help="also pick reactions whose IRC finished with an error")
    parser.add_argument("--out", default=None, help="output folder (default <run_dir>/ts_retry)")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be above 0 and at most 1")
    if not args.pool and not args.new_search:
        parser.error("give --pool <low-level pickles> (unused validated TSs), --new-search, or both")
    hashes = [h.strip() for h in args.hashes.split(",") if h.strip()] if args.hashes else None

    result = select(args.run_dir, args.stage, args.threshold, args.force, args.include_irc_failed,
                    pool=args.pool, sent=args.sent, level=args.level, new_search=args.new_search, hashes=hashes)
    print(f"{args.stage} TS optimizations: {result['finished']} of {result['started']} started ones have finished "
          f"({100 * result['fraction']:.0f}%; threshold {100 * args.threshold:.0f}%)")
    if not result["picked"]:
        print("Nothing picked: no failed TS optimization, no job removed and rerun"
              + ("" if result["far_enough"] else ", and the batch is below the threshold (--force picks those still out)") + ".")
        return BELOW_THRESHOLD

    reasons = {}
    for reason in result["picked"].values():
        reasons[reason] = reasons.get(reason, 0) + 1
    print(f"picked {len(result['picked'])} reaction(s): " + ", ".join(f"{n} {r}" for r, n in sorted(reasons.items())))
    for rxn_hash, why in result["skipped"].items():
        print(f"  skipped {rxn_hash}: {why}")
    out_dir = Path(args.out) if args.out else Path(args.run_dir) / "ts_retry"
    write(result, out_dir, pool_given=bool(args.pool), new_search=args.new_search)
    code = 0
    if args.pool:
        n_ts = sum(len(t) for t in result["unused"].values())
        without = [h for h in result["picked"] if not result["unused"].get(h)]
        print(f"unused validated low-level TSs: {n_ts} for {len(result['unused_reactions'])} reaction(s)"
              + (f" -> {out_dir / 'unused_ts_reactions.pkl'}" if n_ts else ""))
        for rxn_hash in without:
            print(f"  NOT AVAILABLE: no unused validated TS for {rxn_hash}")
        if without:
            print(f"  {NO_TS_OPTION}")
        if not n_ts:
            code = NOT_AVAILABLE
    if args.new_search:
        print(f"new-search objects: {len(result['reactions'])} reaction(s) -> {out_dir / 'retry_reactions.pkl'}")
    return code


if __name__ == "__main__":
    sys.exit(cli())
