"""
Tests for yarp/reaction/generate_rxns.py
"""
import copy
import pickle
from pathlib import Path

import pytest
from yarp.util.input import InputParser
from yarp.reaction.generate_rxns import generate_rxns, root_reactants
from yarp.yarpecule.yarpecule import yarpecule


# enum_min_options starts from a species, enum_d2_pkl from a reaction pickle;
# generate_rxns calls enumerate_products separately in each mode.
@pytest.mark.parametrize("inp_fixture", ["enum_min_options", "enum_d2_pkl"])
@pytest.mark.parametrize("exhaustive", [False, True])
def test_exhaustive_reaches_enumerate_products(inp_fixture, exhaustive, request, monkeypatch):
    cfg = copy.deepcopy(request.getfixturevalue(inp_fixture))
    cfg["initialize"]["enumeration"]["exhaustive"] = exhaustive
    calls = []
    monkeypatch.setattr("yarp.reaction.generate_rxns.enumerate_products",
                        lambda r_yp, **kwargs: calls.append(kwargs) or [])
    generate_rxns(InputParser(cfg))
    assert calls
    assert all(kwargs["exhaustive"] is exhaustive for kwargs in calls)


@pytest.mark.parametrize("inp_fixture", ["enum_min_options", "enum_d2_pkl"])
def test_lone_pair_options_reach_enumerate_products(inp_fixture, request, monkeypatch):
    cfg = copy.deepcopy(request.getfixturevalue(inp_fixture))
    cfg["initialize"]["enumeration"]["lone_pair_elements"] = ["S"]
    cfg["initialize"]["enumeration"]["lone_pair_atoms"] = [3]
    calls = []
    monkeypatch.setattr("yarp.reaction.generate_rxns.enumerate_products",
                        lambda r_yp, **kwargs: calls.append(kwargs) or [])
    generate_rxns(InputParser(cfg))
    assert calls
    assert all(kwargs["lone_pair_elements"] == ["S"] and kwargs["lone_pair_atoms"] == [3] for kwargs in calls)


@pytest.mark.parametrize("inp_fixture", ["enum_min_options", "enum_d2_pkl"])
@pytest.mark.parametrize("relative", [None, 2.0])
def test_relative_formal_charge_reaches_the_post_filter(inp_fixture, relative, request, monkeypatch):
    """The post-filter gets the option and, with it set, the root reactant to measure from."""
    cfg = copy.deepcopy(request.getfixturevalue(inp_fixture))
    cfg["initialize"]["enumeration"].setdefault("post_enum_filters", {})["formal_charge_relative"] = relative
    reactants, calls = [], []
    monkeypatch.setattr("yarp.reaction.generate_rxns.enumerate_products",
                        lambda r_yp, **kwargs: reactants.append(r_yp) or [])
    monkeypatch.setattr("yarp.reaction.generate_rxns.filter_enum_products",
                        lambda raw_products, **kwargs: calls.append(kwargs) or [])
    generate_rxns(InputParser(cfg))
    assert calls and len(calls) == len(reactants)
    assert all(kwargs["fc_relative"] == relative for kwargs in calls)
    if relative is None:
        return
    if inp_fixture == "enum_min_options":  # species mode: the starting species is the root
        assert all(kwargs["reactant"] is r for kwargs, r in zip(calls, reactants))
    else:  # depth-1 pickle: each candidate's root is the pickle's reactant, not the candidate
        with open(cfg["initialize"]["initial_structure"]["source"], "rb") as f:
            root_hashes = {rxn.reactant.graph.hash for rxn in pickle.load(f).values()}
        assert all(kwargs["reactant"].hash in root_hashes for kwargs in calls)
        assert all(kwargs["reactant"] is not r for kwargs, r in zip(calls, reactants))


def test_root_reactants_follow_a_depth_3_network(khp2pp22_soergel_beam2_cyc3):
    """Every species in a 3-cycle network from O=CCOO maps to O=CCOO, including the
    cycle O=CCOO -> ring -> O=CCOO, and including species several depths down."""
    rxns = khp2pp22_soergel_beam2_cyc3
    root_hash = yarpecule("O=CCOO").hash
    for separate in (False, True):
        roots = root_reactants(rxns, separate_prods=separate)
        assert {r.hash for r in roots.values()} == {root_hash}
    first_depth = {rxn.product.graph.hash for rxn in rxns.values() if rxn.reactant.graph.hash == root_hash}
    assert set(root_reactants(rxns)) - first_depth - {root_hash}  # deeper species exist


def test_relative_formal_charge_measures_from_the_root_not_the_parent(enum_d2_pkl, monkeypatch):
    """In reaction mode the allowed charge must not creep up by k per depth: every candidate of
    the depth-3 network is filtered against the root reactant, not the product it came from."""
    cfg = copy.deepcopy(enum_d2_pkl)
    cfg["initialize"]["initial_structure"]["source"] = str(Path(__file__).parents[1] / "pickles" / "khp2pp22_soergel_beam2_cyc3.pkl")
    cfg["initialize"]["enumeration"]["pre_enum_filters"]["separate_prods"] = False
    cfg["initialize"]["enumeration"]["react_atoms"] = []
    cfg["initialize"]["enumeration"]["post_enum_filters"]["formal_charge_relative"] = 2.0
    candidates, calls = [], []
    monkeypatch.setattr("yarp.reaction.generate_rxns.enumerate_products",
                        lambda r_yp, **kwargs: candidates.append(r_yp) or [])
    monkeypatch.setattr("yarp.reaction.generate_rxns.filter_enum_products",
                        lambda raw_products, **kwargs: calls.append(kwargs) or [])
    generate_rxns(InputParser(cfg))
    root_hash = yarpecule("O=CCOO").hash
    assert calls and all(kwargs["reactant"].hash == root_hash for kwargs in calls)
    with open(cfg["initialize"]["initial_structure"]["source"], "rb") as f:
        parents = {}
        for rxn in pickle.load(f).values():
            parents.setdefault(rxn.product.graph.hash, rxn.reactant.graph.hash)
    # some candidates come from a deeper species, so measuring from the parent would differ
    assert any(parents[c.hash] != root_hash for c in candidates)
