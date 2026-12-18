"""
Tests for the ML barrier-prediction task (EGAT).

EGAT predicts the forward (R -> P) and reverse (P -> R) activation barriers
separately. scrape_data stores them and derives dg_rxn, the reaction free
energy of R -> P: G(P) - G(R) = forward barrier - reverse barrier.
"""
import csv
from types import SimpleNamespace

import pytest

from yarp.reaction.external import ml_predict
from yarp.reaction.external.ml_predict import EgatMLPredict

MODEL = "egat_rgd1"


def write_csv(path, rows, value_field):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["reaction_smiles", value_field])
        writer.writeheader()
        for smiles, value in rows:
            writer.writerow({"reaction_smiles": smiles, value_field: value})


def make_task(tmp_path, reactions):
    task = EgatMLPredict.__new__(EgatMLPredict)
    task.reactions = reactions
    task.scratch_dir = tmp_path
    task.config = SimpleNamespace(model=MODEL)
    return task


def make_rxn(r_smi, p_smi):
    return SimpleNamespace(reactant=SimpleNamespace(map_smi=r_smi), product=SimpleNamespace(map_smi=p_smi),
                           barrier={}, reverse_barrier={}, dg_rxn={}, heat_of_rxn={})


@pytest.fixture
def plain_smiles(monkeypatch):
    # scrape_data looks the helper up in ml_predict's namespace; patch it there.
    monkeypatch.setattr(ml_predict, "dense_reaction_smiles_for_egat", lambda r, p: f"{r}>>{p}")


class TestScrapeData:
    def test_dg_rxn_is_forward_minus_reverse(self, tmp_path, plain_smiles):
        # Exergonic: forward 15, reverse 20, so the product lies 5 kcal/mol below the reactant.
        rxn = make_rxn("A", "B")
        task = make_task(tmp_path, {"h1": rxn})
        write_csv(tmp_path / "forward_barrier_out.csv", [("A>>B", "15.0")], "activation_barrier")
        write_csv(tmp_path / "reverse_barrier_out.csv", [("B>>A", "20.0")], "activation_barrier")
        write_csv(tmp_path / "forward_enthalpy_out.csv", [("A>>B", "-4.0")], "reaction_enthalpy")

        task.scrape_data()

        assert rxn.barrier[MODEL] == 15.0
        assert rxn.reverse_barrier[MODEL] == 20.0
        assert rxn.dg_rxn[MODEL] == -5.0
        assert rxn.heat_of_rxn[MODEL] == -4.0

    def test_dg_rxn_endergonic_is_positive(self, tmp_path, plain_smiles):
        rxn = make_rxn("A", "B")
        task = make_task(tmp_path, {"h1": rxn})
        write_csv(tmp_path / "forward_barrier_out.csv", [("A>>B", "30.0")], "activation_barrier")
        write_csv(tmp_path / "reverse_barrier_out.csv", [("B>>A", "12.0")], "activation_barrier")
        write_csv(tmp_path / "forward_enthalpy_out.csv", [("A>>B", "18.0")], "reaction_enthalpy")

        task.scrape_data()

        assert rxn.dg_rxn[MODEL] == 18.0

    def test_no_dg_rxn_without_forward_barrier(self, tmp_path, plain_smiles):
        rxn = make_rxn("A", "B")
        task = make_task(tmp_path, {"h1": rxn})
        write_csv(tmp_path / "forward_barrier_out.csv", [("A>>B", "")], "activation_barrier")
        write_csv(tmp_path / "reverse_barrier_out.csv", [("B>>A", "20.0")], "activation_barrier")
        write_csv(tmp_path / "forward_enthalpy_out.csv", [], "reaction_enthalpy")

        task.scrape_data()

        assert rxn.reverse_barrier[MODEL] == 20.0
        assert MODEL not in rxn.dg_rxn
