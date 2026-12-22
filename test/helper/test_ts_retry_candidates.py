"""
Tests for helper/ts_retry_candidates.py. For the reactions of a refinement run
whose TS optimization failed or is in the slow tail, it collects low-level TSs
that were never sent to the run (from other low-level pickles) and, optionally,
writes fresh reaction objects for a completely new low-level search.

Each test builds a small run directory by hand (STATUS.json, the run's pickle,
failed_rxns.pkl) with real KHP reaction objects.
"""
import json
import pickle

import numpy as np
import pytest

from helper.ts_retry_candidates import (BELOW_THRESHOLD, NOT_AVAILABLE, cli, fresh_reaction, pick_candidates, select,
                                         ts_progress, unused_ts, with_unused_ts, write)
from yarp.reaction.conformer import conformer

TS, IRC = "hl_refine.transition_state_optimization", "hl_refine.irc_validation"


def _entry(ts, irc="pending", failed=False):
    entry = {"tasks": {"hl_refine.reactant_optimization": {"status": "terminated_normally"},
                       TS: {"status": ts}, IRC: {"status": irc}}}
    if failed:
        entry["failed"] = True
    return entry


def _status(states):
    """`states`: {hash: TS state} or {hash: (TS state, IRC state)}."""
    reactions = {}
    for h, s in states.items():
        ts, irc = s if isinstance(s, tuple) else (s, "pending")
        reactions[h] = _entry(ts, irc, failed="finished_with_error" in (ts, irc))
    return {"reaction_output_file": "dft.pkl", "status_output_file": "STATUS.json", "reactions": reactions}


def _make_run(tmp_path, states, rxn):
    """A run folder where every reaction is a copy of `rxn`; failed ones are in failed_rxns.pkl."""
    status = _status(states)
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "STATUS.json").write_text(json.dumps(status))
    (tmp_path / "failed_status.json").write_text("{}")
    active = {h: rxn for h, e in status["reactions"].items() if not e.get("failed")}
    failed = {h: rxn for h, e in status["reactions"].items() if e.get("failed")}
    (tmp_path / "dft.pkl").write_bytes(pickle.dumps(active))
    (tmp_path / "failed_rxns.pkl").write_bytes(pickle.dumps(failed))
    return tmp_path


def _nine_done_one_out(extra=None):
    states = {f"ok_{i}": "terminated_normally" for i in range(8)}
    states.update({"bad": "finished_with_error", "slow": "submitted"})
    states.update(extra or {})
    return states


class TestProgress:
    def test_counts_finished_among_started(self):
        status = _status({"a": "terminated_normally", "b": "finished_with_error", "c": "submitted"})
        assert ts_progress(status, "hl_refine") == (2, 3)

    def test_tasks_never_started_are_left_out(self):
        """A reaction still in an earlier step says nothing about how the TS searches go."""
        status = _status({"a": "terminated_normally", "b": "submitted", "c": "pending", "d": "ready"})
        assert ts_progress(status, "hl_refine") == (1, 2)

    def test_other_stage_is_not_counted(self):
        assert ts_progress(_status({"a": "terminated_normally"}), "ll_refine") == (0, 0)


class TestPickCandidates:
    def test_failed_ts_is_always_a_candidate(self):
        status = _status({"a": "terminated_normally", "b": "finished_with_error", "c": "submitted"})
        assert pick_candidates(status, "hl_refine", include_running=False) == {"b": "ts_failed"}

    def test_running_ts_only_when_asked(self):
        status = _status({"b": "finished_with_error", "c": "submitted"})
        assert pick_candidates(status, "hl_refine", include_running=True) == {"b": "ts_failed", "c": "ts_running"}

    def test_failed_irc_only_with_the_flag(self):
        status = _status({"a": ("terminated_normally", "finished_with_error")})
        assert pick_candidates(status, "hl_refine", include_running=True) == {}
        assert pick_candidates(status, "hl_refine", True, include_irc_failed=True) == {"a": "irc_failed"}

    def test_a_finished_reaction_is_not_a_candidate(self):
        status = _status({"a": ("terminated_normally", "terminated_normally")})
        assert pick_candidates(status, "hl_refine", True, include_irc_failed=True) == {}


class TestFreshReaction:
    def test_same_graphs_no_results(self, khp_reaction):
        khp_reaction.ts_geom["1_tsopt_xtb_pysisyphus"] = "old TS"
        khp_reaction.barrier["xtb_pysisyphus"] = 50.0
        khp_reaction.outcome_label["xtb_pysisyphus"] = "intended"
        new = fresh_reaction(khp_reaction)
        assert new is not khp_reaction and str(new.hash) == str(khp_reaction.hash)
        assert new.ts_geom == {} and new.barrier == {} and new.outcome_label == {}
        assert list(new.reactant.conformers) == ["initial_geom"]      # only the starting geometry, no results
        assert np.array_equal(new.product.graph.adj_mat, khp_reaction.product.graph.adj_mat)

    def test_reactant_without_its_own_geometry_is_refused(self, khp_reaction):
        """A reactant that still carries another molecule's coordinates cannot start a low-level search."""
        graph = khp_reaction.reactant.graph
        graph._geo = np.asarray(graph.geo) * 3.0         # every bond stretched far beyond bonding distance
        assert fresh_reaction(khp_reaction) is None


class TestSelect:
    def test_below_the_threshold_the_slow_tail_is_not_picked(self, tmp_path, khp_reaction):
        states = {"a": "terminated_normally", "c": "submitted", "d": "submitted"}
        result = select(_make_run(tmp_path, states, khp_reaction))
        assert (result["finished"], result["started"], result["far_enough"]) == (1, 3, False)
        assert result["picked"] == {} and result["reactions"] == {}

    def test_a_failed_ts_is_picked_whatever_the_progress(self, tmp_path, khp_reaction):
        states = {"a": "terminated_normally", "b": "finished_with_error", "c": "submitted", "d": "submitted"}
        assert select(_make_run(tmp_path, states, khp_reaction))["picked"] == {"b": "ts_failed"}

    def test_a_rerun_event_is_picked_whatever_the_progress(self, tmp_path, khp_reaction):
        """A job the pool removed (recorded by the driver's automatic rerun) triggers the look-up by itself."""
        run = _make_run(tmp_path, {"a": "terminated_normally", "c": "submitted", "d": "submitted"}, khp_reaction)
        status = json.loads((run / "STATUS.json").read_text())
        status["reactions"]["c"]["tasks"][TS].update(auto_reruns=1, removed_runs=[{"job_id": "j", "runs": ["tsopt_run2"],
                                                                                   "reported_by": "pool job monitor"}])
        (run / "STATUS.json").write_text(json.dumps(status))
        assert select(run)["picked"] == {"c": "ts_rerun"}

    def test_hashes_limit_the_look_up_to_the_named_reactions(self, tmp_path, khp_reaction):
        run = _make_run(tmp_path, _nine_done_one_out(), khp_reaction)
        assert select(run, hashes=["slow", "ok_1"])["picked"] == {"slow": "ts_running", "ok_1": "requested"}

    def test_at_the_threshold_failed_and_still_running_are_picked(self, tmp_path, khp_reaction):
        result = select(_make_run(tmp_path, _nine_done_one_out(), khp_reaction), new_search=True)
        assert result["far_enough"] and result["fraction"] == pytest.approx(0.9)
        assert result["picked"] == {"bad": "ts_failed", "slow": "ts_running"}
        assert set(result["reactions"]) == {"bad", "slow"}          # one from failed_rxns.pkl, one from the run's pickle
        assert all(r.ts_geom == {} for r in result["reactions"].values())

    def test_force_picks_below_the_threshold(self, tmp_path, khp_reaction):
        states = {"a": "terminated_normally", "c": "submitted", "d": "submitted"}
        result = select(_make_run(tmp_path, states, khp_reaction), force=True)
        assert not result["far_enough"] and set(result["picked"]) == {"c", "d"}

    def test_threshold_is_adjustable(self, tmp_path, khp_reaction):
        states = {"a": "terminated_normally", "b": "terminated_normally", "c": "submitted"}
        run = _make_run(tmp_path, states, khp_reaction)
        assert not select(run)["far_enough"]
        assert select(run, threshold=0.6)["picked"] == {"c": "ts_running"}

    def test_missing_reaction_object_is_reported_not_fatal(self, tmp_path, khp_reaction):
        run = _make_run(tmp_path, _nine_done_one_out(), khp_reaction)
        (run / "failed_rxns.pkl").write_bytes(pickle.dumps({}))
        result = select(run, new_search=True)
        assert set(result["reactions"]) == {"slow"} and "bad" in result["skipped"]

    def test_the_run_is_not_changed(self, tmp_path, khp_reaction):
        run = _make_run(tmp_path, _nine_done_one_out(), khp_reaction)
        before = {p.name: p.read_bytes() for p in run.iterdir()}
        select(run, new_search=True)
        assert {p.name: p.read_bytes() for p in run.iterdir()} == before


LEVEL = "xtb_pysisyphus"


def _ts(shift, energy=-21.0, freqs=(-500.0, 100.0, 200.0), elements=("C", "O", "H"), irc="intended"):
    """A TS conformer; `shift` (Angstrom) moves one atom, so different shifts are different structures."""
    conf = conformer()
    conf.properties["irc_outcome"] = irc
    conf.elements = list(elements)
    conf.geo = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 1.0 + shift, 0.0]])
    conf.properties["internal_energy_Eh"] = energy
    conf.vibrational_freqs = np.array(freqs)
    return conf


def _with_ts(rxn, confs):
    """A copy-free helper: put the given TS conformers on a reaction as its low-level optimized TSs."""
    for key in [k for k in rxn.ts_geom if "tsopt" in k]:
        del rxn.ts_geom[key]
    for i, conf in enumerate(confs, start=1):
        conf.type = f"{i}_tsopt_{LEVEL}"
        rxn.ts_geom[conf.type] = conf
    return rxn


class TestUnusedTS:
    """Low-level TSs found in other runs that the refinement run never received."""

    @pytest.fixture
    def sent(self, khp_reaction):
        khp_reaction.ts_geom[f"ts_guess_1_{LEVEL}"] = "guess"
        khp_reaction.outcome_label[LEVEL] = "intended"
        return _with_ts(khp_reaction, [_ts(0.0)])

    def _other(self, sent, confs):
        import copy
        return _with_ts(copy.deepcopy(sent), confs)

    def test_a_different_valid_ts_is_taken(self, sent):
        other = self._other(sent, [_ts(0.5, energy=-21.01)])
        taken = unused_ts(sent, [("r2", other)])
        assert [(label, key) for label, key, _ in taken] == [("r2", f"1_tsopt_{LEVEL}")]

    @pytest.mark.parametrize("label", ["unintended", "no_adjmat_change", None])
    def test_a_ts_the_low_level_irc_did_not_validate_is_not_taken(self, sent, label):
        other = self._other(sent, [_ts(0.5, energy=-21.01, irc=label)])
        assert unused_ts(sent, [("r2", other)]) == []

    def test_inverse_intended_counts_as_validated(self, sent):
        other = self._other(sent, [_ts(0.5, energy=-21.01, irc="inverse_intended")])
        assert len(unused_ts(sent, [("r2", other)])) == 1

    def test_the_same_structure_again_is_not_taken(self, sent):
        """Another run that reproduced the TS already sent offers nothing new."""
        assert unused_ts(sent, [("r2", self._other(sent, [_ts(0.0)]))]) == []

    def test_not_a_saddle_point_is_not_taken(self, sent):
        other = self._other(sent, [_ts(0.5, energy=-21.01, freqs=(50.0, 100.0)), _ts(0.9, energy=-21.02, freqs=(-300.0, -200.0, 5.0))])
        assert unused_ts(sent, [("r2", other)]) == []

    def test_the_same_new_ts_in_two_runs_is_taken_once(self, sent):
        r2 = self._other(sent, [_ts(0.5, energy=-21.01)])
        r3 = self._other(sent, [_ts(0.5, energy=-21.01), _ts(0.9, energy=-21.02)])
        taken = unused_ts(sent, [("r2", r2), ("r3", r3)])
        assert [(label, key) for label, key, _ in taken] == [("r2", f"1_tsopt_{LEVEL}"), ("r3", f"2_tsopt_{LEVEL}")]

    def test_other_levels_are_ignored(self, sent):
        other = self._other(sent, [])
        other.ts_geom["1_tsopt_gxtb_pysisyphus"] = _ts(0.5, energy=-21.01)
        assert unused_ts(sent, [("r2", other)]) == []

    def test_new_object_carries_only_the_unused_ts_and_keeps_the_rest(self, sent):
        r3 = self._other(sent, [_ts(0.0), _ts(0.5, energy=-21.01), _ts(0.9, energy=-21.02)])
        taken = unused_ts(sent, [("r3", r3)])
        new = with_unused_ts(sent, taken)
        ts_keys = [k for k in new.ts_geom if "tsopt" in k]
        assert ts_keys == [f"1_tsopt_{LEVEL}", f"2_tsopt_{LEVEL}"]                 # renumbered from 1
        assert new.ts_geom[ts_keys[0]].geo[2][1] == pytest.approx(1.5)             # the 0.5 one, not the one already sent
        assert new.ts_geom[ts_keys[0]].type == ts_keys[0]
        assert new.ts_geom[ts_keys[0]].properties["taken_from"] == f"r3:2_tsopt_{LEVEL}"
        assert f"ts_guess_1_{LEVEL}" in new.ts_geom and new.outcome_label == {LEVEL: "intended"}   # low-level record kept
        assert str(new.hash) == str(sent.hash)
        assert [k for k in sent.ts_geom if "tsopt" in k] == [f"1_tsopt_{LEVEL}"]   # the input object is untouched
        assert r3.ts_geom[f"2_tsopt_{LEVEL}"].type == f"2_tsopt_{LEVEL}"


class TestSelectWithPool:
    def _run(self, tmp_path, sent_rxn, pool_confs):
        """A run started from sent.pkl; r2.pkl holds the same reactions with the given TSs."""
        import copy
        run = _make_run(tmp_path / "run", _nine_done_one_out(), sent_rxn)
        hashes = list(_nine_done_one_out())
        (tmp_path / "sent.pkl").write_bytes(pickle.dumps({h: sent_rxn for h in hashes}))
        status = json.loads((run / "STATUS.json").read_text())
        status["input_config"] = {"initialize": {"initial_structure": {"source": str(tmp_path / "sent.pkl")}}}
        (run / "STATUS.json").write_text(json.dumps(status))
        other = _with_ts(copy.deepcopy(sent_rxn), pool_confs)
        (tmp_path / "r2.pkl").write_bytes(pickle.dumps({h: other for h in hashes if h != "bad"}))
        return run

    def test_unused_ts_are_collected_for_the_picked_reactions_only(self, tmp_path, khp_reaction):
        sent_rxn = _with_ts(khp_reaction, [_ts(0.0)])
        run = self._run(tmp_path, sent_rxn, [_ts(0.5, energy=-21.01)])
        result = select(run, pool=[str(tmp_path / "r2.pkl")])
        assert set(result["picked"]) == {"bad", "slow"}
        assert set(result["unused_reactions"]) == {"slow"}       # "bad" is not in r2.pkl; finished reactions are not looked at
        assert result["unused"]["bad"] == [] and len(result["unused"]["slow"]) == 1
        assert result["reactions"] == {}                          # no new search unless asked

    def test_the_start_pickle_itself_in_the_pool_adds_nothing(self, tmp_path, khp_reaction):
        run = self._run(tmp_path, _with_ts(khp_reaction, [_ts(0.0)]), [_ts(0.0)])
        result = select(run, pool=[str(tmp_path / "sent.pkl"), str(tmp_path / "r2.pkl")])
        assert result["unused_reactions"] == {}

    def test_missing_start_pickle_is_an_error(self, tmp_path, khp_reaction):
        run = self._run(tmp_path, _with_ts(khp_reaction, [_ts(0.0)]), [_ts(0.5, energy=-21.01)])
        (tmp_path / "sent.pkl").unlink()
        with pytest.raises(FileNotFoundError, match="--sent"):
            select(run, pool=[str(tmp_path / "r2.pkl")])

    def test_files_written(self, tmp_path, khp_reaction, monkeypatch, capsys):
        run = self._run(tmp_path, _with_ts(khp_reaction, [_ts(0.0)]), [_ts(0.5, energy=-21.01)])
        monkeypatch.setattr("sys.argv", ["ts_retry_candidates", str(run), "--pool", str(tmp_path / "r2.pkl")])
        assert cli() == 0
        out = run / "ts_retry"
        assert set(pickle.loads((out / "unused_ts_reactions.pkl").read_bytes())) == {"slow"}
        assert not (out / "retry_reactions.pkl").exists()
        rows = (out / "candidates.tsv").read_text().splitlines()
        assert rows[0] == "hash\treason\tunused_ts\tunused_ts_from\treactant\tproduct"
        assert rows[1].startswith("bad\tts_failed\tnot available\t\t") and rows[2].startswith(f"slow\tts_running\t1\t{tmp_path / 'r2.pkl'}\t")
        assert (out / "hashes.txt").read_text() == "bad,slow\n"
        text = capsys.readouterr().out
        assert "unused validated low-level TSs: 1 for 1 reaction(s)" in text
        assert "NOT AVAILABLE: no unused validated TS for bad" in text
        assert "g-xTB" in text and "NOT POSSIBLE AT THIS TIME" in text

    def test_nothing_available_is_its_own_exit_code(self, tmp_path, khp_reaction, monkeypatch, capsys):
        """Every candidate in the pool is the TS already sent, or not validated: say so, and name the option."""
        run = self._run(tmp_path, _with_ts(khp_reaction, [_ts(0.0)]), [_ts(0.0), _ts(0.5, energy=-21.01, irc="unintended")])
        monkeypatch.setattr("sys.argv", ["ts_retry_candidates", str(run), "--pool", str(tmp_path / "r2.pkl")])
        assert cli() == NOT_AVAILABLE
        assert pickle.loads((run / "ts_retry" / "unused_ts_reactions.pkl").read_bytes()) == {}
        text = capsys.readouterr().out
        assert "NOT AVAILABLE: no unused validated TS for slow" in text and "no container with CREST at g-xTB" in text


class TestNewSearchOutput:
    def test_files_written(self, tmp_path, khp_reaction):
        run = _make_run(tmp_path / "run", _nine_done_one_out(), khp_reaction)
        result = select(run, new_search=True)
        write(result, tmp_path / "out", new_search=True)
        stored = pickle.loads((tmp_path / "out" / "retry_reactions.pkl").read_bytes())
        assert set(stored) == {"bad", "slow"}
        assert not (tmp_path / "out" / "unused_ts_reactions.pkl").exists()
        assert (tmp_path / "out" / "hashes.txt").read_text() == "bad,slow\n"

    def test_cli_needs_a_pool_or_new_search(self, tmp_path, khp_reaction, monkeypatch):
        run = _make_run(tmp_path / "run", _nine_done_one_out(), khp_reaction)
        monkeypatch.setattr("sys.argv", ["ts_retry_candidates", str(run)])
        with pytest.raises(SystemExit):
            cli()

    def test_cli_below_threshold_writes_nothing_and_says_so(self, tmp_path, khp_reaction, monkeypatch, capsys):
        states = {"a": "terminated_normally", "c": "submitted"}
        run = _make_run(tmp_path / "run", states, khp_reaction)
        monkeypatch.setattr("sys.argv", ["ts_retry_candidates", str(run), "--new-search"])
        assert cli() == BELOW_THRESHOLD
        assert not (run / "ts_retry").exists()
        assert "Nothing picked" in capsys.readouterr().out

    def test_cli_new_search_writes_to_the_default_folder(self, tmp_path, khp_reaction, monkeypatch, capsys):
        run = _make_run(tmp_path / "run", _nine_done_one_out(), khp_reaction)
        monkeypatch.setattr("sys.argv", ["ts_retry_candidates", str(run), "--new-search"])
        assert cli() == 0
        assert (run / "ts_retry" / "retry_reactions.pkl").exists()
        text = capsys.readouterr().out
        assert "picked 2 reaction(s): 1 ts_failed, 1 ts_running" in text and "new-search objects: 2 reaction(s)" in text
