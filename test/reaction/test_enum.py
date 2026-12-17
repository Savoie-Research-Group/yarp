"""
Testing suite for functions contained in yarp/reaction/enum.py
"""
import pytest
import numpy as np
from types import SimpleNamespace
from yarp.reaction.enum import bnfn, enumerate_products
from yarp.reaction.enum import _resolve_reactive_atoms_for_candidate
from yarp.reaction.filters import filter_enum_products
from yarp.reaction.reaction import reaction
from yarp.yarpecule.hashes import reaction_hash
from yarp.yarpecule.yarpecule import yarpecule
from yarp.reaction.enum import unique_set_partition_generator
import math

def get_unique_yarpecules(ypcules):
    """
    Deduplicate a list of yarpecules based on hash values
    """
    unique = []
    hash_set = set()
    for mol in ypcules:
        if mol.hash in hash_set:
            continue
        unique.append(mol)
        hash_set.add(mol.hash)

    return unique


class TestConcertedClosedShell:
    def test_haa_b2f2_exact(self):
        """
        Test if all concerted b2f2 products are recovered
        """
        haa = yarpecule('CC=O')
        prods = list(bnfn(haa, 2, hashes={haa.hash}))

        assert len(prods) == 10

        unique_prods = get_unique_yarpecules(prods)
        assert len(unique_prods) == 4

        expected_prods = ['C=CO', 'C1CO1', 'C=C=O.[H][H]', 'C.[C-]#[O+]']

        expected_prods_hash = set()
        for smi in expected_prods:
            mol = yarpecule(smi)
            expected_prods_hash.add(mol.hash)

        found_hashes = set()
        for _ in prods:
            if _.hash in expected_prods_hash:
                found_hashes.add(_.hash)

        assert found_hashes == expected_prods_hash

    def test_haa_b3f3_contains_b2f2(self):
        """
        Test that b3f3 products equal b2f2 products.
        HAA doesn't have enough unique bonds to form "true" b3f3 products.

        ERM: Ok, so after turning the lower_score default to OFF,
        b3f3 finds and extra product in this case, but with a pretty high
        Lewis score, which is tossed out after default post-enum filters are applied.
        """
        haa = yarpecule('CC=O')
        co = yarpecule('C.[C-]#[O+]')
        b2f2_prods = list(bnfn(haa, 2, hashes={haa.hash}))
        b3f3_prods = list(bnfn(haa, 3, hashes={haa.hash}))

        assert len(b2f2_prods) == 10
        assert len(b3f3_prods) == 45

        b2f2_unique = get_unique_yarpecules(b2f2_prods)
        assert len(b2f2_unique) == 4
        b3f3_unique = get_unique_yarpecules(b3f3_prods)
        assert len(b3f3_unique) == 4

        b2f2_set = set()
        b3f3_set = set()
        for i in range(len(b2f2_prods)):
            #discard carbon monoxide which is created from legacy shared atom b2f2.
            if b2f2_prods[i].hash == co.hash:
                continue
            b2f2_set.add(b2f2_prods[i].hash)
            b3f3_set.add(b3f3_prods[i].hash)

        assert b2f2_set == b3f3_set
    
    def test_khp_b2f2_target_products(self):
        """
        Test previously reported KHP products are found during b2f2.
        """
        khp = yarpecule('O=CCCOO')

        khp_b2f2 = list(bnfn(khp, 2, hashes={khp.hash}))

        khp_b2f2_hash = set()
        for _ in khp_b2f2:
            khp_b2f2_hash.add(_.hash)

        expected_prods = ['O=CC=C.OO', '[H][H].O=C=CCOO', 'O=CCC=O.O', 'O=COO.C=C', 'O=CC(OO)C', '[H][H].O=CC=COO', 'O=CCC(O)O', 'O=COOCC', "[C-]#[O+].CCOO"]

        expected_prods_hash = set()
        for smi in expected_prods:
            mol = yarpecule(smi)
            expected_prods_hash.add(mol.hash)

        found_hashes = set()
        for _ in khp_b2f2:
            if _.hash in expected_prods_hash:
                found_hashes.add(_.hash)

        assert found_hashes == expected_prods_hash
    
    def test_khp_b3f3_contains_b2f2(self):
        """
        Test b3f3 products contain b2f2 products.
        Generating b3f3 products takes about 5 seconds,
        so this is probably the largest molecule we will ever want to run this test for - ERM
        """

        khp = yarpecule('O=CCCOO')
        co =yarpecule('[C-]#[O+].CCOO')
        khp_b2f2 = list(bnfn(khp, 2, hashes={khp.hash}))
        khp_b2f2_hash = set()
        
        for _ in khp_b2f2:
            khp_b2f2_hash.add(_.hash)
    
        #discard carbon monoxide which is created from legacy shared atom b2f2. 
        khp_b2f2_hash.discard(co.hash)
        khp_b3f3 = list(bnfn(khp, 3, hashes={khp.hash}))
        khp_b3f3_hash = set()
        for _ in khp_b3f3:
            khp_b3f3_hash.add(_.hash)

        khp_overlap = khp_b2f2_hash & khp_b3f3_hash

        assert khp_overlap == khp_b2f2_hash

    def test_da_b2f2_excludes_product(self):
        """
        Test that a b3f3 product does NOT show up in b2f2.
        Generating b3f3 products for DA reactants takes about 30 seconds,
        so I don't think it should be put in the test suite - ERM
        """
        dar = yarpecule('C=CC=C.C=C') # Diels-Alder reactants
        dap = yarpecule('C1C=CCCC1') # Diels-Alder product (from b3f3)

        dar_b2f2 = list(bnfn(dar, 2, hashes={dar.hash}, lower_score=True))

        dar_b2f2_hash = set()
        for _ in dar_b2f2:
            dar_b2f2_hash.add(_.hash)

        assert dap.hash not in dar_b2f2_hash


def raw_b2f2_cycle(seeds):
    """Raw b2f2 output for each seed as (seed, product) pairs, with bnfn called as enumerate_products calls it."""
    return [(s, p) for s in seeds
            for p in bnfn(s, 2, hashes={s.hash}, hash_filter=False, verbose=False)]


def aligned_reaction_hash(r, p):
    """reaction_hash without building a reaction object; bnfn products already share their reactant's atom order."""
    end = lambda y: SimpleNamespace(graph=y, hash=y.hash)
    return reaction_hash(SimpleNamespace(reactant=end(r), product=end(p)))


@pytest.fixture(scope="module")
def khp_two_cycles(khp_parent):
    """Cycle 1 from KHP, then cycle 2 from the first raw occurrence of each unique cycle-1 species."""
    cycle_1 = raw_b2f2_cycle([khp_parent])
    cycle_2 = raw_b2f2_cycle(get_unique_yarpecules([p for _, p in cycle_1]))
    return {1: cycle_1, 2: cycle_2}


class TestKHPTwoCycles:
    """
    Pin two cycles of raw b2f2 enumeration from KHP (O=CCCOO): total products,
    unique species (yarpecule hash) and unique reactions (reaction hash).
    """

    def _counts(self, pairs):
        return (len(pairs), # yarpecules enumerated
                len({p.hash for _, p in pairs}), # unique enumerated species
                len({aligned_reaction_hash(s, p) for s, p in pairs})) # unique enumerated reactions

    def test_cycle_1(self, khp_two_cycles):
        assert self._counts(khp_two_cycles[1]) == (62, 38, 43)

    def test_cycle_2(self, khp_two_cycles):
        assert self._counts(khp_two_cycles[2]) == (2784, 447, 1417)


# RGD1 b2f2 reactions that bnfn only reaches from a kept reactant BEM other than
# fc_ind (the one with the fewest formal charges), as (reaction, reactant, product).
RGD1_OTHER_BEM = [
    # 2 kept BEMs, fc_ind 0: a methyl azirinone loses CO to give acetonitrile
    ("MR_646795_1", "[C:1]([c:3]1[c:2](=[O:5])[n:4]1)([H:6])([H:7])[H:8]",
     "[C-:2]#[O+:5].[C:1]([C:3]#[N:4])([H:6])([H:7])[H:8]"),
    # 3 kept BEMs, fc_ind 1: an N-nitroso amide splits into isocyanic acid and nitrosoformic acid
    ("MR_465454_1", "[N:1]([C:3]([C:2]([O:4][H:9])=[O:7])=[O:8])([N:5][O:6])[H:10]",
     "[C:2]([O:4][H:9])([N:5]=[O:6])=[O:7].[N:1](=[C:3]=[O:8])[H:10]"),
]


@pytest.fixture(scope="module", params=RGD1_OTHER_BEM, ids=[_[0] for _ in RGD1_OTHER_BEM])
def rgd1_other_bem(request):
    """Reactant, RGD1 reaction hash, and bnfn's default and exhaustive b2f2 products, computed once."""
    _, r_smi, p_smi = request.param
    r = yarpecule(r_smi, canon=False)
    p = yarpecule(p_smi, canon=False)
    return SimpleNamespace(
        r=r, rxn_hash=reaction(r, p).hash,
        default=list(bnfn(r, 2, hashes={r.hash}, verbose=False)),
        exhaustive=list(bnfn(r, 2, hashes={r.hash}, verbose=False, exhaustive=True)),
    )


class TestExhaustive:
    """bnfn(exhaustive=True) breaks and forms bonds on every kept BEM, not only fc_ind."""

    def _adj(self, products):
        return [p.adj_mat.astype(int).tobytes() for p in products]

    def _rxn_hashes(self, r, products):
        return {aligned_reaction_hash(r, p) for p in products}

    def test_single_bem_matches_default(self):
        """With one kept BEM, exhaustive and default yield the same products, in the same order."""
        haa = yarpecule('CC=O')
        assert len(haa.bond_mats) == 1
        default = list(bnfn(haa, 2, hashes={haa.hash}, verbose=False))
        exhaustive = list(bnfn(haa, 2, hashes={haa.hash}, verbose=False, exhaustive=True))
        assert self._adj(exhaustive) == self._adj(default)

    def test_contains_default(self, rgd1_other_bem):
        default, exhaustive = self._adj(rgd1_other_bem.default), self._adj(rgd1_other_bem.exhaustive)
        assert set(default) <= set(exhaustive)
        assert len(exhaustive) > len(default)

    def test_recovers_reaction_default_misses(self, rgd1_other_bem):
        r = rgd1_other_bem.r
        assert rgd1_other_bem.rxn_hash not in self._rxn_hashes(r, rgd1_other_bem.default)
        assert rgd1_other_bem.rxn_hash in self._rxn_hashes(r, rgd1_other_bem.exhaustive)

    def test_enumerate_products_passes_exhaustive(self, rgd1_other_bem):
        r = rgd1_other_bem.r
        products = enumerate_products(r, n_break=2, n_form=2, mode="concerted", exhaustive=True)
        assert rgd1_other_bem.rxn_hash in self._rxn_hashes(r, products)


# RGD1 b2f2 reactions that bnfn only reaches by forming a bond with a lone pair on a charged
# or non-octet atom, one per donor element, as (reaction, reactant, product).
RGD1_LONE_PAIR = [
    # C2- (HNC carbene) inserts into a C-C bond
    ("MR_167120_0", "[C-:2]#[N+:6][H:8].[C:1](/[C:4](=[C:3](/[O:5][H:7])[H:9])[H:10])([H:11])([H:12])[H:13]",
     "[C:1]([C:2](/[C:4](=[C:3](/[O:5][H:7])[H:9])[H:10])=[N:6]\\[H:8])([H:11])([H:12])[H:13]"),
    # N6- (methyl azide's terminal N) inserts into ethane's C-C bond
    ("MR_315928_2", "[C:1]([C:3]([H:13])([H:14])[H:15])([H:8])([H:9])[H:10].[C:2]([N:4]=[N+:5]=[N-:6])([H:7])([H:11])[H:12]",
     "[C:1]([N:6]([C:3]([H:13])([H:14])[H:15])/[N:5]=[N:4]/[C:2]([H:7])([H:11])[H:12])([H:8])([H:9])[H:10]"),
    # O7- (alkoxide) forms C=O as the azetidinium ring opens and a methyl moves from N to C
    ("MR_120626_1", "[C:1]1([H:10])([H:11])[N@+:4]([C:3]([H:14])([H:15])[H:16])([H:9])[C:2]([H:12])([H:13])[C@@:5]1([O:6][H:8])[O-:7]",
     "[C:1]([C:3]([H:14])([H:15])[H:16])([N:4]([C:2]([C:5]([O:6][H:8])=[O:7])([H:12])[H:13])[H:9])([H:10])[H:11]"),
]


class TestLonePairs:
    """bnfn forms bonds with lone pairs on charged or non-octet atoms (e.g., carbenes, anions)."""

    @pytest.mark.parametrize("rid, r_smi, p_smi", RGD1_LONE_PAIR, ids=[_[0] for _ in RGD1_LONE_PAIR])
    def test_recovers_lone_pair_reaction(self, rid, r_smi, p_smi):
        r = yarpecule(r_smi, canon=False)
        p = yarpecule(p_smi, canon=False)
        products = bnfn(r, 2, hashes={r.hash}, verbose=False)
        assert reaction(r, p).hash in {aligned_reaction_hash(r, _) for _ in products}


# Dimethyl sulfide + H2O2 -> dimethyl sulfoxide + water. The thioether S is a neutral octet atom, so by
# default it never donates its lone pair and bnfn cannot form the S-O bond (methionine oxidation).
DMS_H2O2 = "CSC.OO"           # atoms: C0 S1 C2 O3 O4, then H; atom maps equal indices
DMSO_WATER = "CS(=O)C.O"
DMS_H2O2_TWO_WATERS = "CSC.OO.O.O"  # C0 S1 C2 O3 O4 O5 O6, H7-H12 on C, H13 on O3, H14 on O4, H15-H16 on O5, H17-H18 on O6
# S1-O3 forms and O3-O4 breaks while O3's proton is passed along two waters to O4 (break 4, form 4)
TWO_WATER_RELAY = [(3, 4, 0), (3, 13, 0), (5, 15, 0), (6, 17, 0), (1, 3, 1), (13, 5, 1), (15, 6, 1), (17, 4, 1)]


def edited_adj(y, edits):
    adj = np.array(y.adj_mat).copy()
    for i, j, order in edits:
        adj[i][j] = adj[j][i] = order
    return adj


class TestLonePairOptions:
    """bnfn(lone_pair_elements=..., lone_pair_atoms=...) admit chosen neutral octet atoms as lone pair donors."""

    def _adj(self, products):
        return [p.adj_mat.astype(int).tobytes() for p in products]

    @pytest.mark.parametrize("smi", ["CC=O", "O=CCCOO", DMS_H2O2, RGD1_LONE_PAIR[1][1]])
    def test_empty_options_match_default(self, smi):
        """Empty options (and an element the molecule lacks) give the default products, in the same order."""
        r = yarpecule(smi, canon=False)
        default = self._adj(bnfn(r, 2, hashes={r.hash}, verbose=False))
        assert self._adj(bnfn(r, 2, hashes={r.hash}, verbose=False, lone_pair_elements=(), lone_pair_atoms=[])) == default
        assert self._adj(bnfn(r, 2, hashes={r.hash}, verbose=False, lone_pair_elements=("P",))) == default

    def test_thioether_oxidation_needs_sulfur_donor(self):
        r = yarpecule(DMS_H2O2, canon=False)
        target = yarpecule(DMSO_WATER).hash
        assert target not in {p.hash for p in bnfn(r, 2, hashes={r.hash}, verbose=False)}
        assert target in {p.hash for p in bnfn(r, 2, hashes={r.hash}, verbose=False, lone_pair_elements=("S",))}

    @pytest.mark.parametrize("options", [{"lone_pair_elements": ("s",)}, {"lone_pair_elements": "S"},
                                         {"lone_pair_atoms": [{1}]}], ids=["lower_case", "bare_string", "atom"])
    def test_other_ways_to_admit_sulfur(self, options):
        r = yarpecule(DMS_H2O2, canon=False)
        assert yarpecule(DMSO_WATER).hash in {p.hash for p in bnfn(r, 2, hashes={r.hash}, verbose=False, **options)}

    def test_admitting_sulfur_keeps_every_default_product(self):
        r = yarpecule(DMS_H2O2, canon=False)
        default = self._adj(bnfn(r, 2, hashes={r.hash}, verbose=False))
        with_s = self._adj(bnfn(r, 2, hashes={r.hash}, verbose=False, lone_pair_elements=("S",)))
        assert set(default) < set(with_s)

    def test_admitted_atom_outside_react_does_not_donate(self):
        r = yarpecule(DMS_H2O2, canon=False)
        target = yarpecule(DMSO_WATER).hash
        no_s = enumerate_products(r, 2, 2, react=[{0, 2, 3, 4, 11, 12}], lone_pair_elements=["S"])
        with_s = enumerate_products(r, 2, 2, react=[{1, 3, 4, 11, 12}], lone_pair_elements=["S"])
        assert target not in {p.hash for p in no_s}
        assert target in {p.hash for p in with_s}

    def test_two_water_relay_at_n4(self):
        """The prepared Gly-Met-Gly-style step: S-O forms while the proton is relayed through two waters."""
        r = yarpecule(DMS_H2O2_TWO_WATERS, canon=False)
        relay = edited_adj(r, TWO_WATER_RELAY).astype(int).tobytes()
        react = [{1, 3, 4, 5, 6, 13, 15, 17}]
        assert relay not in self._adj(bnfn(r, 4, react=react, hashes={r.hash}, verbose=False))
        assert relay in self._adj(bnfn(r, 4, react=react, hashes={r.hash}, verbose=False, lone_pair_elements=("S",)))

    def test_exhaustive_with_sulfur_contains_sulfur_alone(self):
        r = yarpecule(DMS_H2O2, canon=False)
        alone = self._adj(bnfn(r, 2, hashes={r.hash}, verbose=False, lone_pair_elements=("S",)))
        both = self._adj(bnfn(r, 2, hashes={r.hash}, verbose=False, lone_pair_elements=("S",), exhaustive=True))
        assert set(alone) <= set(both)

    def test_enumerate_products_passes_options(self):
        r = yarpecule(DMS_H2O2, canon=False)
        target = yarpecule(DMSO_WATER).hash
        assert target not in {p.hash for p in enumerate_products(r, 2, 2)}
        assert target in {p.hash for p in enumerate_products(r, 2, 2, lone_pair_elements=["S"])}
        assert target in {p.hash for p in enumerate_products(r, 2, 2, lone_pair_atoms={1})}
        assert target not in {p.hash for p in enumerate_products(r, 2, 2, lone_pair_atoms={999})}

    @pytest.mark.parametrize("options", [{"lone_pair_elements": ["S"]}, {"lone_pair_atoms": {1}}])
    def test_sequential_mode_rejects_options(self, options):
        r = yarpecule(DMS_H2O2, canon=False)
        with pytest.raises(ValueError, match="only available for concerted"):
            enumerate_products(r, 2, 2, mode="sequential", **options)

    def test_lone_pair_atoms_need_one_set_per_yarpecule(self):
        r = yarpecule(DMS_H2O2, canon=False)
        with pytest.raises(ValueError, match="one set of atom indices per yarpecule"):
            list(bnfn(r, 2, verbose=False, lone_pair_atoms=[{1}, {3}]))

    @pytest.mark.parametrize("flat", [{1}, [1]])
    def test_flat_lone_pair_atoms_in_bnfn_are_rejected(self, flat):
        r = yarpecule(DMS_H2O2, canon=False)
        with pytest.raises(ValueError, match=r"one set of local atom indices per yarpecule, e\.g\. \[\{3\}\]"):
            list(bnfn(r, 2, verbose=False, lone_pair_atoms=flat))

    @pytest.mark.parametrize("elements", [("Sx",), "Q", ["S", "xx"]])
    def test_unknown_element_is_rejected(self, elements):
        r = yarpecule(DMS_H2O2, canon=False)
        with pytest.raises(ValueError, match="Unknown element symbol"):
            list(bnfn(r, 2, verbose=False, lone_pair_elements=elements))

    def test_lone_pair_atoms_are_atom_maps_not_indices(self):
        """S has atom map 9 at index 3; map 3 is a hydrogen (index 8). [9] admits S, [3] does not."""
        r = yarpecule("[OH:4][OH:5].[CH3:7][S:9][CH3:8]", canon=False)
        assert r.elements[3] == "s" and r.atom_info[3]["atom_map"] == 9
        target = yarpecule(DMSO_WATER).hash
        assert target in {p.hash for p in enumerate_products(r, 2, 2, lone_pair_atoms=[9])}
        assert target not in {p.hash for p in enumerate_products(r, 2, 2, lone_pair_atoms=[3])}

    def test_sequential_check_comes_before_the_react_early_return(self):
        """No map in `react` is present, which would return [] early; the option error still comes first."""
        r = yarpecule(DMS_H2O2, canon=False)
        with pytest.raises(ValueError, match="only available for concerted"):
            enumerate_products(r, 2, 2, react=[{999}], mode="sequential", lone_pair_elements=["S"])

    def test_verbose_notes_ignored_lone_pair_atoms(self, capsys):
        r = yarpecule(DMS_H2O2, canon=False)
        enumerate_products(r, 1, 1, react=[{0, 1}], lone_pair_atoms={3, 999}, verbose=True)
        out = capsys.readouterr().out
        assert "lone_pair_atoms maps [999] are not in this candidate" in out
        assert "lone_pair_atoms maps [3] are outside the reactive atoms" in out
        enumerate_products(r, 1, 1, react=[{0, 1}], lone_pair_atoms={3, 999}, verbose=False)
        assert "lone_pair_atoms" not in capsys.readouterr().out


class TestConcertedOpenShell:
    def test_liec_b1f1_all(self):
        '''
        Test if all b1f1 products are formed (regardless of score)
        '''
        liec = yarpecule('[Li]O[C]1OCCO1')
        prods = list(bnfn(liec, 1, hashes={liec.hash}, lower_score=False))

        assert len(prods) == 16

        unique_prods = get_unique_yarpecules(prods)
        assert len(unique_prods) == 7

        expected_prods = ['[Li][O][C@@]1(O[CH2])CO1',
                            '[Li][O][C@]1([O])CCO1',
                            '[Li][O]C(=O)OC[CH2]',
                            '[H].[Li][O][C@@]12OC[C@@H]1O2',
                            '[Li][O][C@@H]1O[CH]CO1',
                            'O=C1OCCO1.[Li]',
                            '[Li][C]1([O])OCCO1']
        
        expected_prods_hash = set()
        for smi in expected_prods:
            mol = yarpecule(smi)
            expected_prods_hash.add(mol.hash)

        found_hashes = set()
        for _ in prods:
            if _.hash in expected_prods_hash:
                found_hashes.add(_.hash)
            
        assert found_hashes == expected_prods_hash

    def test_liec_b2f2(self):
        """
        Test if all b2f2 products from doi: 10.1021/acs.jpclett.5c01123n are formed
        --> Also include all b1f1 products
        """
        
        liec = yarpecule('[Li]O[C]1OCCO1')
        b1f1_prods = list(bnfn(liec, 1, hashes={liec.hash}, lower_score=False))
        b2f2_prods = list(bnfn(liec, 2, hashes={liec.hash}, lower_score=False))

        paper_prods = ['[Li][O][C@@H]1O[CH]CO1',    # product R2-2 (also b1f1 product)
                       '[Li][O]C(=O)OC[CH2]',       # product R2-1 (also b1f1 product)
                       '[Li][O]C(=O)O[CH]C',        # product R3-3
                       'C=C.[Li][O]C([O])=O'        # product R3-1 (only shows up if lower_score=False) 3.609 > 2.538
                       ]
        
        # get set of paper products
        paper_prods_hash = set()
        for smi in paper_prods:
            mol = yarpecule(smi)
            paper_prods_hash.add(mol.hash)

        # get set of b1f1 products
        b1f1_prods_hash = set()
        for _ in b1f1_prods:
            b1f1_prods_hash.add(_.hash)

        # get found hashes for each
        found_paper_hash = set()
        found_b1f1_hash = set()
        for _ in b2f2_prods:
            # look for paper products
            if _.hash in paper_prods_hash:
                found_paper_hash.add(_.hash)
            
            # look for b1f1 products
            if _.hash in b1f1_prods_hash:
                found_b1f1_hash.add(_.hash)
            
        assert found_paper_hash == paper_prods_hash

        assert found_b1f1_hash == b1f1_prods_hash

class TestPartitionGenerator:
    def test_unique_set_partition_generator(self):
        N_list = [5, 8, 11, 14]
        n_list = [2, 4]

        uspg_length_set = set()
        confirmation_set = set()
        for N in N_list:
            sequence = list(range(1, N+1))
            for n in n_list:
                # get the length of unique_set_partition generator and add to set
                uspg = list(unique_set_partition_generator(sequence, n))
                uspg_length_set.add(len(uspg))

                # statistical determination of how many partitions should have been generated
                x = N//n
                result = 1
                for i in range(x):
                    result *= math.comb(N-(i)*n, n)
                result /= math.factorial(x)
                confirmation_set.add(result)

        assert uspg_length_set == confirmation_set


class TestSequentialPhoto:
    def test_cb_b2f0(self):
        cb = yarpecule('C1(=O)CCC1')
        c2 = yarpecule('C=C.C=C=O')
        c3 = yarpecule('[C-]#[O+].C1CC1')

        b2f0 = enumerate_products(cb, n_break=2, n_form=0, mode="sequential", verbose=False)

        b2f0_hash = set()
        for _ in b2f0:
            b2f0_hash.add(_.hash)

        assert c2.hash in b2f0_hash
        assert c3.hash not in b2f0_hash

        b2f0_filtered = filter_enum_products(b2f0, l_cutoff=0.0, fc_cutoff=2.0, ring_filter=False, verbose=False)

        assert len(b2f0_filtered) == 1
        assert b2f0_filtered[0].hash == c2.hash

    def test_cb_b2f1(self):
        cb = yarpecule('C1(=O)CCC1')
        c2 = yarpecule('C=C.C=C=O')
        c3 = yarpecule('[C-]#[O+].C1CC1')

        b2f1 = enumerate_products(cb, n_break=2, n_form=1, mode="sequential", verbose=False)

        b2f1_hash = set()
        for _ in b2f1:
            b2f1_hash.add(_.hash)

        assert c2.hash in b2f1_hash
        assert c3.hash in b2f1_hash

        b2f1_filtered = filter_enum_products(b2f1, l_cutoff=1.0, fc_cutoff=2.5, ring_filter=False, verbose=False)
        b2f1_filt_hash = set()
        for _ in b2f1_filtered:
            b2f1_filt_hash.add(_.hash)

        assert c2.hash in b2f1_filt_hash
        assert c3.hash in b2f1_filt_hash


class TestReactiveAtomMaps:
    def test_missing_reactive_map_skips_candidate(self):
        mol = yarpecule('O=CCCOO')

        products = enumerate_products(
            mol,
            n_break=1,
            n_form=1,
            react=[set([999])],
            mode="concerted",
            verbose=False,
        )

        assert products == []

    def test_empty_reactive_map_intersection_skips_candidate(self):
        mol = yarpecule('[C:0]([H:1])([H:2])[H:3]', canon=False)

        products = enumerate_products(
            mol,
            n_break=1,
            n_form=1,
            react=[set([999])],
            mode="concerted",
            verbose=False,
        )

        assert products == []

    def test_reactive_map_skip_logs_only_when_verbose(self, capsys):
        mol = yarpecule('[C:0]([H:1])([H:2])[H:3]', canon=False)

        products = enumerate_products(
            mol,
            n_break=1,
            n_form=1,
            react=[set([999])],
            mode="concerted",
            verbose=False,
        )

        assert products == []
        assert "Molecule contains no atoms in reactive set" not in capsys.readouterr().out

        products = enumerate_products(
            mol,
            n_break=1,
            n_form=1,
            react=[set([999])],
            mode="concerted",
            verbose=True,
        )

        assert products == []
        assert "Molecule contains no atoms in reactive set" in capsys.readouterr().out

    def test_partial_reactive_map_intersection_enumerates_present_maps(self, capsys):
        mol = yarpecule('[C:0][O:1]', canon=False)

        enumerate_products(
            mol,
            n_break=1,
            n_form=0,
            react=[set([0, 999])],
            mode="concerted",
            verbose=True,
        )

        output = capsys.readouterr().out
        assert "Reactive atoms defined as: map [0]" in output
        assert "candidate missing maps [999]" in output

    def test_nonprefix_reactive_maps_resolve_to_local_indices(self):
        mol = yarpecule('O=CCCOO')
        local_react, present, missing = _resolve_reactive_atoms_for_candidate(
            mol,
            react=[set([0, 4, 5])],
        )

        assert present == [0, 4, 5]
        assert missing == []
        assert len(local_react) == 1
        assert len(local_react[0]) == 3


class TestGeometryInheritance:
    """
    Products carry their parent's coordinates, index-aligned.

    This is the invariant the whole pre-optimization design rests on: bnfn
    builds products with `canon=False` and hands them `y.geo.copy()`, so a
    geometry relaxed for the parent is a valid starting point for every product
    enumerated from it. If canonicalization ever creeps back in, atom indices
    stop lining up and the failure is silent -- the elements list still matches,
    so nothing downstream notices.
    """

    def test_products_inherit_parent_geometry(self, khp_parent, khp_products):
        assert khp_products, "no products enumerated"
        for smi, prod in khp_products.items():
            assert np.array_equal(prod.geo, khp_parent.geo), (
                f"product {smi} did not inherit the parent geometry exactly"
            )

    def test_products_preserve_parent_atom_order(self, khp_parent, khp_products):
        for smi, prod in khp_products.items():
            assert prod.elements == khp_parent.elements, (
                f"product {smi} reordered its atoms relative to the parent"
            )

    def test_products_differ_from_parent_only_in_bonding(self, khp_parent, khp_products):
        """Same atoms and coordinates, different graph -- otherwise it is not a reaction."""
        for smi, prod in khp_products.items():
            assert not np.array_equal(prod.adj_mat, khp_parent.adj_mat), (
                f"product {smi} has the parent's adjacency matrix"
            )


class TestEnumerationReproducibility:
    """
    Enumeration must be a pure function of its input.

    This test will not catch hash-randomization (PYTHONHASHSEED)
    sensitivity, but it does catch a set or dict iteration order being
    introduced into the enumeration path.
    """

    def _fingerprint(self, products):
        return [p.adj_mat.astype(int).tobytes() for p in products]

    def test_repeated_enumeration_is_identical(self, khp_parent):
        first = list(bnfn(yarpecules=khp_parent, n=2, hashes={khp_parent.hash},
                          hash_filter=True, lower_score=True, verbose=False))
        second = list(bnfn(yarpecules=khp_parent, n=2, hashes={khp_parent.hash},
                           hash_filter=True, lower_score=True, verbose=False))

        assert len(first) == len(second)
        assert self._fingerprint(first) == self._fingerprint(second), (
            "two identical bnfn calls yielded different products, or the same "
            "products in a different order"
        )
