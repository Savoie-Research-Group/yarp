"""
Testing suite for the pre- and post-enumeration filters in yarp/reaction/filters.py
"""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from yarp.reaction.enum import enumerate_products
from yarp.reaction.filters import filter_enum_candidates, filter_enum_products
from yarp.util.config import ProductBlindersConfig
from yarp.yarpecule.yarpecule import yarpecule


def test_filter_enum_candidates_leaves_input_rxns_unmodified(khp2pp22_soergel_beam2_cyc3):
    """
    Product blinders selects enumeration candidates without writing anything
    back onto the input reactions. (It used to set
    network_meta["prod_blind_selected"] on the reactions that produced a
    selected candidate; that tracking was removed.)
    """
    # Key by str(rxn.hash), as generate_rxns does before calling the filter.
    rxns = {str(rxn.hash): rxn for rxn in deepcopy(khp2pp22_soergel_beam2_cyc3).values()}
    for rxn in rxns.values():
        rxn.network_meta = dict()  # the fixture carries flags from older code

    netconfig = ProductBlindersConfig(target_product="OC1CCOO1", distance_metric="soergel",
                                      mode="beam", n_nodes=2, tie_window=0.0)
    candidates = filter_enum_candidates(rxns, separate_prods=True, netconfig=netconfig)

    assert len(candidates) >= 2
    assert all(rxn.network_meta == dict() for rxn in rxns.values())


# Glycine zwitterion (sum|fc| = 2) next to dimethyl sulfide + H2O2, and the sulfoxide product (sum|fc| = 4).
ZWITTERION_DMS_H2O2 = "[NH3+]CC(=O)[O-].CSC.OO"
ZWITTERION_DMSO_WATER = "[NH3+]CC(=O)[O-].CS(=O)C.O"


def fake_product(name, fc_sum, score=-0.1):
    """The three attributes filter_enum_products reads: first Lewis score, formal charges and rings."""
    return SimpleNamespace(name=name, bond_mat_scores=[score], fc=np.array([fc_sum]), rings=[])


class TestRelativeFormalCharge:
    """fc_relative compares a product's total formal charge with the reactant's instead of a fixed cutoff."""

    def _names(self, products):
        return [p.name for p in products]

    def test_default_is_the_absolute_cutoff(self):
        products = [fake_product(f"q{q}", q) for q in range(6)]
        assert self._names(filter_enum_products(products)) == ["q0", "q1"]
        assert self._names(filter_enum_products(products, fc_cutoff=3.0)) == ["q0", "q1", "q2"]
        assert self._names(filter_enum_products(products, fc_relative=None, reactant=fake_product("r", 4))) == ["q0", "q1"]

    def test_relative_cutoff_counts_from_the_reactant(self):
        products = [fake_product(f"q{q}", q) for q in range(8)]
        reactant = fake_product("r", 4)
        assert self._names(filter_enum_products(products, fc_relative=2, reactant=reactant)) == [f"q{q}" for q in range(7)]
        assert self._names(filter_enum_products(products, fc_relative=0, reactant=reactant)) == [f"q{q}" for q in range(5)]
        # fc_cutoff is not used when fc_relative is given
        assert self._names(filter_enum_products(products, fc_cutoff=1.0, fc_relative=0, reactant=reactant)) == [f"q{q}" for q in range(5)]

    def test_lewis_score_and_ring_filters_still_apply(self):
        products = [fake_product("bad_score", 0, score=1.0), fake_product("ok", 0),
                    SimpleNamespace(name="four_ring", bond_mat_scores=[-0.1], fc=np.array([0]), rings=[[0, 1, 2, 3]])]
        kept = filter_enum_products(products, ring_filter=True, fc_relative=2, reactant=fake_product("r", 0))
        assert self._names(kept) == ["ok"]

    def test_relative_cutoff_is_inclusive(self):
        """DMSO (S+ O-, sum 2) from neutral DMS + H2O2 (sum 0): kept at reactant + 2, unlike the absolute "< 2"."""
        r = yarpecule("CSC.OO", canon=False)
        p = yarpecule("CS(=O)C.O")
        assert sum(np.abs(r.fc)) == 0 and sum(np.abs(p.fc)) == 2
        assert filter_enum_products([p], fc_cutoff=2.0) == []
        assert filter_enum_products([p], fc_relative=2, reactant=r) == [p]
        assert filter_enum_products([p], fc_relative=1.5, reactant=r) == []

    @pytest.mark.parametrize("value", [-1, float("inf"), float("nan"), "2", True])
    def test_relative_cutoff_must_be_finite_and_non_negative(self, value):
        with pytest.raises(ValueError, match="finite number >= 0"):
            filter_enum_products([fake_product("q0", 0)], fc_relative=value, reactant=fake_product("r", 0))

    def test_relative_cutoff_needs_the_reactant(self):
        with pytest.raises(ValueError, match="needs the reactant"):
            filter_enum_products([fake_product("q0", 0)], fc_relative=2)

    def test_keeps_a_zwitterion_product(self):
        """A sulfoxide made next to a zwitterion fails the absolute cutoff at 2 and 3 but passes reactant + 2."""
        r = yarpecule(ZWITTERION_DMS_H2O2, canon=False)
        p = yarpecule(ZWITTERION_DMSO_WATER)
        assert sum(np.abs(r.fc)) == 2 and sum(np.abs(p.fc)) == 4
        assert filter_enum_products([p]) == []
        assert filter_enum_products([p], fc_cutoff=3.0) == []
        assert filter_enum_products([p], fc_relative=2, reactant=r) == [p]
        assert filter_enum_products([p], fc_relative=1, reactant=r) == []

    def test_keeps_an_enumerated_zwitterion_product(self):
        """With the thioether S admitted as a donor, the sulfoxide is enumerated and survives the relative cutoff."""
        r = yarpecule(ZWITTERION_DMS_H2O2, canon=False)
        target = yarpecule(ZWITTERION_DMSO_WATER).hash
        # react: S6, the peroxide O8 and O9 and their H21 and H22 (atom maps equal indices here)
        products = enumerate_products(r, 2, 2, react=[{6, 8, 9, 21, 22}], lone_pair_elements=["S"])
        assert target in {p.hash for p in products}
        assert target not in {p.hash for p in filter_enum_products(products)}
        assert target in {p.hash for p in filter_enum_products(products, fc_relative=2, reactant=r)}
