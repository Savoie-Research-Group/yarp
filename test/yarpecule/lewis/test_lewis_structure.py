"""
Integration testing for Lewis structure generation in the Yarpecule package.
Assumption: that the 20JAN (tag v0.1.0) version of the Find Lewis code in YARP is correct.
"""
import pytest 
import numpy as np
from yarp.yarpecule.yarpecule import yarpecule as ypcule
from yarp.yarpecule.lewis.lewis_structure import lewis_struct
from yarp.yarpecule.lewis.bem_score import return_formals
from yarp.yarpecule.lewis.find_lewis import _bond_distances

#Define a test function to apply to all test cases
def assert_invariants(yp_mol, tol=1e-4):
    """
    Test basic invariants of find-lewis outputs. Also tests that all attribute generate as not None.

    Assumes:
    - yp.bond_mats is a list of NxN float arrays
    - yp.atom_neighbors is a list of sets 
    - yp.fc formal charge on each atom, as integers
    - yp.q is total charge of the molecule as an integer
    """
    
    # --- attribute presence / non-null ---
    required_attrs = [
        "elements",
        "bond_mats",
        "atom_neighbors",
        "fc",
        "rings",
        "bond_mat_scores",
        "n_e_accept",
        "n_e_donate",
        "q"
    ]

    for attr in required_attrs:
        assert hasattr(yp_mol, attr), f"missing attribute yp_mol.{attr}"
        val = getattr(yp_mol, attr)
        assert val is not None, f"yp_mol.{attr} is None"

    # --- basic sizes ---
    n = len(yp_mol.elements)
    assert n > 0, "empty elements"
    assert len(yp_mol.fc) == n, "len(fc) != len(elements)"
    assert len(yp_mol.atom_neighbors) == n, "len(atom_neighbors) != len(elements)"

    # --- bond matrices (No Nan, square, symmetric) ---
    assert isinstance(yp_mol.bond_mats, (list, tuple)) and len(yp_mol.bond_mats) > 0, "bond_mats empty/non-list"
    for i, bm in enumerate(yp_mol.bond_mats):
        B = np.asarray(bm)
        assert B.ndim == 2 and B.shape[0] == B.shape[1], f"bond_mats[{i}] not square: {B.shape}"
        assert B.shape[0] == n, f"bond_mats[{i}] size {B.shape[0]} != n_atoms {n}"
        assert np.isfinite(B).all(), f"bond_mats[{i}] has NaN/Inf"
        assert np.allclose(B, B.T, atol=tol), f"bond_mats[{i}] not symmetric"
        assert (B >= -tol).all(), f"bond_mats[{i}] has negative entries"

    # --- neighbors consistency ---
    for i, neigh in enumerate(yp_mol.atom_neighbors):
        assert isinstance(neigh, (set, frozenset)), f"atom_neighbors[{i}] not a set"
        assert all(0 <= j < n for j in neigh), f"atom_neighbors[{i}] out-of-range index"

    # --- charge consistency ---
    assert hasattr(yp_mol, "q"), "missing total charge yp.q"
    total_fc = float(np.sum(np.asarray(yp_mol.fc)))
    assert int(round(total_fc)) == int(yp_mol.q), f"sum(fc)={total_fc} != q={yp_mol.q}"


#Define test class for Lewis structure generation
class TestLewisStructureGeneration:
    """========== Find Lewis Structures Tests for Ions =========="""
    def test_methyl_3_buteneium_xyz(self, methyl_3_buteneium_xyz):
        yp_mol = ypcule(methyl_3_buteneium_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.fc[2] == 1.0
        assert yp_mol.fc[3] == 0.0
        assert yp_mol.fc[13] == 0.0
        assert yp_mol.n_e_accept[3] == 2.0
        assert yp_mol.n_e_accept[4] == 2.0
        assert yp_mol.n_e_accept[5] == 0.0
        assert yp_mol.n_e_donate[3] == 2.0
        assert yp_mol.n_e_donate[4] == 2.0
        assert yp_mol.n_e_donate[5] == 0.0
        
        
    def test_methyl_4_chloro_3_buteneium_xyz(self, methyl_4_chloro_3_buteneium_xyz):
        yp_mol = ypcule(methyl_4_chloro_3_buteneium_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.n_e_donate[5] == 2.0
        assert yp_mol.n_e_donate[6] == 6.0
        assert yp_mol.n_e_donate[7] == 0.0
        assert yp_mol.atom_neighbors[2] == {2, 4, 14, 15, 16}
        assert yp_mol.atom_neighbors[3] == {0, 3, 5, 6}
        assert yp_mol.atom_neighbors[4] == {1, 2, 4, 5}
        
    def test_methyl_4_fluoro_3_buteneium_xyz(self, methyl_4_fluoro_3_buteneium_xyz):
        yp_mol = ypcule(methyl_4_fluoro_3_buteneium_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.atom_neighbors[1] == {1, 2, 11, 12, 13}
        assert yp_mol.atom_neighbors[8] == {8, 0}
        assert yp_mol.atom_neighbors[13] == {1, 13}
        assert yp_mol.bond_mats[0][0][10] == 1.0
        assert yp_mol.bond_mats[0][3][5] == 2.0
        assert yp_mol.bond_mats[0][13][12] == 0.0

    def test_propanenitrene_xyz(self, propanenitrene_xyz):
        yp_mol = ypcule(propanenitrene_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.fc[3] == -1.0
        assert yp_mol.fc[4] == 0.0
        assert yp_mol.fc[9] == 0.0
        assert yp_mol.bond_mat_scores[0] < 0.0
        
    def test_cp_anion_xyz(self, cp_anion_xyz):
        yp_mol = ypcule(cp_anion_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.fc[0] == -1.0
        assert yp_mol.fc[1] == 0.0
        assert yp_mol.fc[9] == 0.0
        assert yp_mol.bond_mat_scores[0] ==  yp_mol.bond_mat_scores[4]
        
    def test_cyclopropenium_xyz(self, cyclopropenium_xyz):
        yp_mol = ypcule(cyclopropenium_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert len(yp_mol.bond_mats) == 3
        assert yp_mol.bond_mat_scores[0] < 0.0
        assert yp_mol.bond_mat_scores[1] == yp_mol.bond_mat_scores[2]
        assert yp_mol.fc[0] == 1.0
        assert yp_mol.fc[1] == 0.0
        assert yp_mol.fc[5] == 0.0
        
    def test_ketonate_xyz(self, ketonate_xyz): 
        yp_mol = ypcule(ketonate_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.fc[3] == -1.0
        assert yp_mol.fc[4] == 0.0
        assert yp_mol.atom_neighbors[0] == {0, 1, 4, 5, 6}
        assert yp_mol.atom_neighbors[1] == {0, 1, 2, 3}
        assert yp_mol.atom_neighbors[2] == {8, 1, 2, 7}
        
    def test_methylmethyleneoxide_xyz(self, methylmethyleneoxide_xyz):
        yp_mol = ypcule(methylmethyleneoxide_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.bond_mats[0][2][2] == 2.0
        assert yp_mol.n_e_accept[1] == 2.0
        assert yp_mol.n_e_accept[2] == 2.0
        assert yp_mol.n_e_donate[1] == 2.0
        assert yp_mol.n_e_donate[2] == 4.0
        assert yp_mol.bond_mat_scores[0] > 0.0
        assert yp_mol.fc[2] == 1.0
        
    def test_pyrylium_xyz(self, pyrylium_xyz):
        yp_mol = ypcule(pyrylium_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.rings[0][0] == 0
        assert yp_mol.rings[0][1] == 2
        assert yp_mol.rings[0][2] == 4
        assert yp_mol.rings[0][3] == 3
        assert yp_mol.rings[0][4] == 1
        assert yp_mol.rings[0][5] == 5
        assert yp_mol.n_e_accept[0] == 2.0
        assert yp_mol.n_e_accept[1] == 2.0
        assert yp_mol.n_e_accept[2] == 2.0
        
    def test_toluenium_xyz(self, toluenium_xyz):
        yp_mol = ypcule(toluenium_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.fc[6] == 1.0
        assert yp_mol.fc[7] == 0.0
        assert yp_mol.bond_mat_scores[0] == yp_mol.bond_mat_scores[1]
        assert yp_mol.bond_mat_scores[0] > 0.0
        assert yp_mol.n_e_accept[6] == 2.0
        assert yp_mol.n_e_accept[7] == 0.0

    def test_quinolizinium_smi(self):
        yp_mol = ypcule('C1=CC=[N+]2C=CC=CC2=C1')
        assert_invariants(yp_mol)
        assert len(yp_mol.bond_mats) == 3
        assert all(score < 0.0 for score in yp_mol.bond_mat_scores)

    """=========== Find Lewis Structures Tests for Radicals ==========="""
    def test_methyl_3_butene_radical_xyz(self, methyl_3_butene_radical_xyz):
        yp_mol = ypcule(methyl_3_butene_radical_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert len(yp_mol.bond_mats) == 2
        assert yp_mol.bond_mat_scores[0] > 0.0
        assert yp_mol.bond_mat_scores[1] > 0.0
        #Heuristic for organic radicals
        assert yp_mol.bond_mat_scores[0] < 5.0
        assert yp_mol.bond_mat_scores[1] < 5.0
        assert yp_mol.fc[2] == 0.0
        assert yp_mol.fc[3] == 0.0
        assert yp_mol.fc[4] == 0.0
        assert yp_mol.fc[5] == 0.0
        assert np.trace(yp_mol.bond_mats[0]) == 1.0
        assert np.trace(yp_mol.bond_mats[1]) == 1.0
        
    def test_propene_radical_xyz(self, propene_radical_xyz):
        yp_mol = ypcule(propene_radical_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.bond_mat_scores[0] > 0.0
        assert yp_mol.bond_mat_scores[1] > 0.0
        #Heuristic for organic radicals
        assert yp_mol.bond_mat_scores[0] < 5.0
        assert yp_mol.bond_mat_scores[1] < 5.0
        assert yp_mol.atom_neighbors[0] == {0, 1, 2, 3}
        assert yp_mol.atom_neighbors[1] == {0, 1, 6, 7}
        assert yp_mol.atom_neighbors[2] == {0, 2, 4, 5}
        assert yp_mol.atom_neighbors[3] == {0, 3}
        assert yp_mol.atom_neighbors[4] == {2, 4}
        assert yp_mol.atom_neighbors[5] == {2, 5}
        assert yp_mol.atom_neighbors[6] == {1, 6}
        assert yp_mol.atom_neighbors[7] == {1, 7}
        assert np.trace(yp_mol.bond_mats[0]) == 1.0
        assert np.trace(yp_mol.bond_mats[1]) == 1.0
        
    """=========== Find Lewis Structures Tests for Ring Structures ==========="""
    def test_adamantum_xyz(self, adamantum_xyz):
        yp_mol = ypcule(adamantum_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.rings[0][0] == 0
        assert yp_mol.rings[0][1] == 3
        assert yp_mol.rings[0][2] == 2
        assert yp_mol.rings[1][0] == 0
        assert yp_mol.rings[1][1] == 3
        assert yp_mol.rings[1][2] == 2
        assert yp_mol.rings[1][3] == 1
        assert yp_mol.rings[1][4] == 7
        assert yp_mol.rings[1][5] == 6
        assert yp_mol.rings[2][0] == 0
        assert yp_mol.rings[2][1] == 4
        assert yp_mol.rings[2][2] == 5
        assert yp_mol.bond_mat_scores[0] < 0.1
        assert yp_mol.fc[19] == 0.0
        assert yp_mol.fc[20] == 0.0
        assert yp_mol.fc[21] == 0.0
        assert yp_mol.n_e_accept[19] == 0.0
        assert yp_mol.n_e_accept[20] == 0.0
        assert yp_mol.n_e_accept[21] == 0.0
        assert yp_mol.n_e_donate[9] == 0.0
        assert yp_mol.n_e_donate[10] == 0.0
        assert yp_mol.n_e_donate[11] == 0.0
        assert yp_mol.atom_neighbors[7] == {1, 6, 7, 19, 20}
        assert yp_mol.atom_neighbors[8] == {8, 0}
        assert yp_mol.atom_neighbors[9] == {9, 1}
        
    def test_anthracene_xyz(self, anthracene_xyz):
        yp_mol = ypcule(anthracene_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.rings[0][0] == 0
        assert yp_mol.rings[0][1] == 2
        assert yp_mol.rings[0][2] == 5
        assert yp_mol.rings[0][3] == 1
        assert yp_mol.rings[0][4] == 3
        assert yp_mol.rings[0][5] == 4
        assert yp_mol.rings[1][0] == 0
        assert yp_mol.rings[1][1] == 2
        assert yp_mol.rings[1][2] == 7
        assert yp_mol.rings[1][3] == 11
        assert yp_mol.rings[1][4] == 10
        assert yp_mol.rings[1][5] == 6
        assert yp_mol.rings[2][0] == 1
        assert yp_mol.rings[2][1] == 3
        assert yp_mol.rings[2][2] == 9
        assert yp_mol.rings[2][3] == 13
        assert yp_mol.rings[2][4] == 12
        assert yp_mol.rings[2][5] == 8
        assert len(yp_mol.bond_mats) == 4
        assert yp_mol.bond_mat_scores[0] == yp_mol.bond_mat_scores[1]
        assert all(score < 0.0 for score in yp_mol.bond_mat_scores)
        assert len(yp_mol.rings) == 3
        
    def test_azulene_xyz(self, azulene_xyz):
        yp_mol = ypcule(azulene_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert len(yp_mol.bond_mats) == 2
        assert yp_mol.bond_mat_scores[0] == yp_mol.bond_mat_scores[1]
        assert yp_mol.rings[0][0] == 0
        assert yp_mol.rings[0][1] == 1
        assert yp_mol.rings[0][2] == 3
        assert yp_mol.rings[0][3] == 6
        assert yp_mol.rings[1][2] == 5
        assert yp_mol.rings[1][3] == 7
        assert yp_mol.rings[1][4] == 9
        assert yp_mol.rings[1][5] == 8
        assert yp_mol.rings[1][6] == 4
        assert yp_mol.n_e_accept[9] == 2.0
        assert yp_mol.n_e_accept[10] == 0.0
        assert yp_mol.n_e_donate[9] == 2.0
        assert yp_mol.n_e_donate[10] == 0.0
        assert len(yp_mol.rings) == 2
        
        
    def test_benzene_xyz(self, benzene_xyz):
        yp_mol = ypcule(benzene_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.fc[8] == 0.0
        assert yp_mol.fc[9] == 0.0
        assert yp_mol.fc[10] == 0.0
        assert yp_mol.bond_mat_scores[0] == yp_mol.bond_mat_scores[1]
        assert all(score < 0.0 for score in yp_mol.bond_mat_scores)
        assert len(yp_mol.bond_mats) == 2
        assert yp_mol.bond_mats[0][1][7] == 1.0
        assert yp_mol.bond_mats[1][5][1] == 2.0
        assert yp_mol.bond_mats[1][5][2] == 0.0
        #Confirm only 1 ring
        assert yp_mol.rings[0][0] == 0
        assert yp_mol.rings[0][1] == 1
        assert yp_mol.rings[0][2] == 5
        assert yp_mol.rings[0][3] == 4
        assert yp_mol.rings[0][4] == 3
        assert yp_mol.rings[0][5] == 2
        assert len(yp_mol.rings) == 1
        
    def test_biphenylene_xyz(self, biphenylene_xyz):
        yp_mol = ypcule(biphenylene_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.rings[1][1] == 1
        assert yp_mol.rings[1][2] == 5
        assert yp_mol.rings[1][3] == 8
        assert yp_mol.rings[2][1] == 3
        assert yp_mol.rings[2][4] == 10
        assert yp_mol.rings[2][5] == 6
        assert yp_mol.n_e_accept[0] == 2.0
        assert yp_mol.n_e_accept[1] == 2.0
        assert yp_mol.n_e_accept[19] == 0.0
        assert len(yp_mol.rings) == 3
        
        
    def test_bis_cyclohexane_xyz(self, bis_cyclohexane_xyz):
        yp_mol = ypcule(bis_cyclohexane_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.fc[16] == 0.0
        assert yp_mol.fc[17] == 0.0
        assert yp_mol.fc[18] == 0.0
        assert yp_mol.bond_mat_scores[0] < 0.5
        assert yp_mol.rings[0][0] == 0
        assert yp_mol.rings[1][0] == 0
        assert yp_mol.rings[1][3] == 10
        assert yp_mol.n_e_accept[13] == 0.0
        assert yp_mol.n_e_accept[14] == 0.0
        assert yp_mol.n_e_accept[15] == 0.0
        assert yp_mol.n_e_donate[23] == 0.0
        assert yp_mol.n_e_donate[24] == 0.0
        assert yp_mol.n_e_donate[25] == 0.0
        assert yp_mol.atom_neighbors[8] == {3, 8, 10, 25, 26}
        assert yp_mol.atom_neighbors[9] == {5, 6, 9, 27, 28}
        assert yp_mol.atom_neighbors[10] == {7, 8, 10, 29, 30}
        assert yp_mol.bond_mats[0][1][19] == 0.0
        assert yp_mol.bond_mats[0][1][20] == 0.0
        assert yp_mol.bond_mats[0][30][26] == 0.0
        assert len(yp_mol.bond_mats) == 1
        assert len(yp_mol.rings) == 2
        
    def test_napthalene_xyz(self, napthalene_xyz):
        yp_mol = ypcule(napthalene_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.fc[7] == 0.0
        assert yp_mol.fc[8] == 0.0
        assert yp_mol.fc[9] == 0.0
        assert len(yp_mol.bond_mats) == 3
        assert all(score < 0.0 for score in yp_mol.bond_mat_scores)
        assert len(yp_mol.rings) == 2
        
    def test_o_xylene_xyz(self, o_xylene_xyz):
        yp_mol = ypcule(o_xylene_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.fc[8] == 0.0
        assert yp_mol.fc[9] == 0.0
        assert yp_mol.fc[10] == 0.0
        assert yp_mol.bond_mat_scores[0] == yp_mol.bond_mat_scores[1]
        assert yp_mol.bond_mat_scores[0] < 0.0
        assert len(yp_mol.bond_mats) == 2
        assert len(yp_mol.rings) == 1
        
    def test_pyridine_aldehyde_bond_matrix(self, pyridine_aldehyde_xyz):
        yp_mol = ypcule(pyridine_aldehyde_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.n_e_accept[5] == 2.0
        assert yp_mol.n_e_accept[6] == 2.0
        assert yp_mol.n_e_accept[8] == 0.0
        assert yp_mol.atom_neighbors[4] == {0, 11, 4, 5}
        assert yp_mol.atom_neighbors[5] == {12, 3, 4, 5}
        assert yp_mol.atom_neighbors[6] == {2, 3, 6}
        assert len(yp_mol.rings) == 1
        
    def test_thiopehene_bond_matrix(self, thiophene_xyz):
        yp_mol = ypcule(thiophene_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.n_e_donate[3] == 2.0
        assert yp_mol.n_e_donate[4] == 4.0
        assert yp_mol.n_e_donate[5] == 0.0
        assert yp_mol.atom_neighbors[2] == {0, 2, 3, 7}
        assert yp_mol.atom_neighbors[3] == {8, 1, 2, 3}
        assert yp_mol.atom_neighbors[4] == {0, 1, 4}
        assert len(yp_mol.rings) == 1
        
    """=========== Find Lewis Structures Tests for Zwitterions ==========="""
    def test_co_xyz(self, co_xyz):
        yp_mol = ypcule(co_xyz, mode='yarp')        
        assert_invariants(yp_mol)
        assert yp_mol.fc[0] == 1.0
        assert yp_mol.fc[1] == -1.0
        assert yp_mol.bond_mat_scores[0] > 0.0
        assert yp_mol.atom_neighbors[0] == {0, 1}
        assert yp_mol.atom_neighbors[1] == {0, 1}
        assert yp_mol.n_e_donate[0] == 6.0
        assert yp_mol.n_e_donate[1] == 6.0
        assert yp_mol.n_e_accept[0] == 2.0
        assert yp_mol.n_e_accept[1] == 2.0
        
    def test_cyclopenteneamine_xyz(self, cyclopenteneamine_xyz):
        yp_mol = ypcule(cyclopenteneamine_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.n_e_accept[8] == 2.0
        assert yp_mol.n_e_accept[9] == 0.0
        assert yp_mol.n_e_accept[10] == 0.0
        assert yp_mol.bond_mats[4][5][11] == 1.0
        assert yp_mol.bond_mats[4][5][14] == 0.0
        assert len(yp_mol.bond_mats) == 5
        
    def test_diazomethane_xyz(self, diazomethane_xyz):
        yp_mol = ypcule(diazomethane_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.fc[1] == 1.0
        assert yp_mol.fc[2] == -1.0
        assert yp_mol.atom_neighbors[0] == {0, 1, 3, 4}
        assert yp_mol.atom_neighbors[1] == {0, 1, 2}
        assert len(yp_mol.bond_mats) == 1
        assert yp_mol.bond_mats[0][2][0] == 0.0
        assert yp_mol.bond_mats[0][2][1] == 2.0
        assert yp_mol.bond_mats[0][2][2] == 4.0
        
    def test_sulfoxide_xyz(self, sulfoxide_xyz):
        yp_mol = ypcule(sulfoxide_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.fc[2] == 1.0
        assert yp_mol.fc[3] == -1.0
        assert yp_mol.n_e_accept[2] == 2.0
        assert yp_mol.n_e_accept[3] == 0.0
        assert yp_mol.n_e_donate[2] == 2.0
        assert yp_mol.n_e_donate[3] == 6.0
        
    def test_trimethyl_phosphine_oxide_xyz(self, trimethyl_phosphine_oxide_xyz):
        yp_mol = ypcule(trimethyl_phosphine_oxide_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.fc[0] == 1.0
        assert yp_mol.fc[2] == 0.0
        assert yp_mol.fc[4] == -1.0
        assert yp_mol.n_e_accept[0] == 2.0
        assert yp_mol.n_e_accept[1] == 0.0
        assert yp_mol.n_e_donate[4] == 6.0
        assert yp_mol.n_e_donate[5] == 0.0

    def test_amide_smi(self):
        yp_mol = ypcule('CC(N)=O')
        assert_invariants(yp_mol)
        assert len(yp_mol.bond_mats) == 2
        assert yp_mol.fc[0] == 0.0
        assert yp_mol.fc[1] == 0.0
        assert yp_mol.fc[2] == 1.0
        assert yp_mol.fc[3] == -1.0
        assert yp_mol.n_e_accept[0] == 0.0
        assert yp_mol.n_e_accept[1] == 2.0
        assert yp_mol.n_e_accept[2] == 2.0
        assert yp_mol.n_e_accept[3] == 0.0
        assert yp_mol.n_e_donate[0] == 0.0
        assert yp_mol.n_e_donate[1] == 2.0
        assert yp_mol.n_e_donate[2] == 2.0
        assert yp_mol.n_e_donate[3] == 6.0
    
    def test_benzopyrilium_salt_smi(self):
        yp_mol = ypcule('C1=CC=C(C=C1)C2=[O+]C3=CC=CC=C3C=C2.[Cl-]')
        assert_invariants(yp_mol)
        assert len(yp_mol.bond_mats) == 6
        assert all(score < 0.0 for score in yp_mol.bond_mat_scores)
    
    def test_benzothiazole_smi(self):
        yp_mol = ypcule('C1=C2C(=CC3=C1SC(=N3)N)SC(=N2)N')
        assert_invariants(yp_mol)
        assert len(yp_mol.bond_mats) == 2
        assert all(score < 0.0 for score in yp_mol.bond_mat_scores)

    """=========== Find Lewis Structures Tests for Neutral Structures ==========="""
    def test_chloroform_xyz(self, chloroform_xyz):
        yp_mol = ypcule(chloroform_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.n_e_accept[0] == 0.0
        assert yp_mol.n_e_accept[1] == 2.0
        assert yp_mol.n_e_accept[2] == 2.0
        assert yp_mol.n_e_donate[2] == 6.0
        assert yp_mol.n_e_donate[3] == 6.0
        assert yp_mol.n_e_donate[4] == 0.0
        assert yp_mol.atom_neighbors[0] == {0, 1, 2, 3, 4}
        
    def test_ec_xyz(self, ec_xyz):
        yp_mol = ypcule(ec_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.fc[2] == 0.0
        assert yp_mol.fc[3] == 0.0
        assert yp_mol.rings[0][0] == 0
        assert yp_mol.rings[0][1] == 1
        assert yp_mol.rings[0][2] == 4
        assert yp_mol.rings[0][3] == 2
        assert yp_mol.rings[0][4] == 3
        assert yp_mol.n_e_accept[2] == 2.0
        assert yp_mol.n_e_accept[3] == 0.0
        assert yp_mol.n_e_accept[4] == 0.0
        assert yp_mol.n_e_donate[3] == 4.0
        assert yp_mol.n_e_donate[4] == 4.0
        assert yp_mol.n_e_donate[5] == 6.0
        
    def test_ester_xyz(self, ester_xyz):
        yp_mol = ypcule(ester_xyz, mode='yarp')
        assert_invariants(yp_mol)
        assert yp_mol.fc[5] == 0.0
        assert yp_mol.fc[6] == 0.0
        assert yp_mol.fc[7] == 0.0
        assert yp_mol.atom_neighbors[1] == {1, 4, 8, 9, 10}
        assert yp_mol.atom_neighbors[2] == {0, 2, 11, 12, 13}
        assert yp_mol.atom_neighbors[3] == {0, 3, 4, 5}
        assert len(yp_mol.bond_mats) == 1
        
        
    """=========== Find Lewis Structures Tests for Comparing B_Mat Scores (Relative) ==========="""
    def test_relative_bmat_scores(self, benzene_xyz, propene_radical_xyz):
        benzene = ypcule(benzene_xyz, mode='yarp')
        radical = ypcule(propene_radical_xyz, mode='yarp')
        
        benzene_score = benzene.bond_mat_scores[0]
        radical_score = radical.bond_mat_scores[0]
        
        assert benzene_score < radical_score
        assert benzene_score < 0
        assert radical_score > 0
        
    """=========== Find Lewis Structures Tests for Multi-Molecular Structures ==========="""
    def test_multi_structure_xyz(self,  bimole1_far_xyz, 
                                        bimole1_one_xyz, 
                                        bimole1_two_xyz):
        both = ypcule(bimole1_far_xyz, mode='yarp')
        one = ypcule(bimole1_one_xyz, mode='yarp')
        two = ypcule(bimole1_two_xyz, mode='yarp')
        assert_invariants(one)
        assert_invariants(both)
        assert_invariants(two)

        # --- 1) Size Check ---
        assert len(one.elements)  == 9
        assert len(two.elements)  == 10
        assert len(both.elements) == len(one.elements) + len(two.elements)

        # --- 2) Element placement check ---
        assert one.elements.count("n")  == 1
        assert two.elements.count("n")  == 0
        assert both.elements.count("n") == one.elements.count("n") + two.elements.count("n")

        # --- 3) Ring count and placement ---
        assert len(one.rings)  == 1
        assert len(two.rings)  == 0
        assert len(both.rings) == len(one.rings) + len(two.rings)

        # --- 4) confirm two disconnected fragments in `both` by checking cross-block zeros ---
        # Atoms 0-9 belong to fragment "two", atoms 10-18 belong to fragment "one"
        B = both.bond_mats[0]
        assert B[0][10] == 0.0
        assert B[2][12] == 0.0
        assert B[3][11] == 0.0
        assert B[9][18] == 0.0
        assert B[10][0] == 0.0
        assert B[12][2] == 0.0

        # --- 5) confirm there ARE bonds inside each fragment (not all zeros) ---
        assert B[0][1] > 0.0
        assert B[2][3] > 0.0
        assert B[10][11] > 0.0
        assert B[11][12] > 0.0

        


def _best_under_permutation(smiles, seed):
    """Run lewis_struct on `smiles` with its atoms renumbered by a seeded permutation (seed 0 = original order)."""
    mol = ypcule(smiles)
    adj = np.array(mol.adj_mat)
    el = [e.lower() for e in mol.elements]
    perm = np.arange(len(el)) if seed == 0 else np.random.default_rng(seed).permutation(len(el))
    adj = adj[np.ix_(perm, perm)]
    el = [el[k] for k in perm]
    ls = lewis_struct(adj, el, int(mol.q))
    bmat = np.array(ls._bond_mats[0])
    return float(ls._scores[0]), return_formals(bmat, el), adj, el


class TestExpandedOctetSeed:
    """
    gen_init's expanded-octet correction hands each over-full atom's electron to the nearest deficient atom.
    It used to take the lowest-index deficient atom anywhere in the molecule, so the result depended on atom
    numbering: depending on the order, a sulfoxide S could donate to a distant carbonyl O or nitrile N, leaving
    S(2+) with no lone pair plus a carbanion that the greedy search could not repair.
    """

    @pytest.mark.parametrize("smiles", [
        "CC(=O)CS(C)=O",                          # sulfoxide + ketone
        "CS(=O)CC=CC=O",                          # sulfoxide + enal
        "CS(=O)CC#N",                             # sulfoxide + nitrile
        "[NH3+]CC(=O)NC(CCS(C)=O)C(=O)[O-]",      # Gly-Met(O) zwitterion fragment
    ])
    def test_sulfoxide_is_s_plus_o_minus_in_every_atom_order(self, smiles):
        scores = set()
        for seed in range(10):
            score, fc, adj, el = _best_under_permutation(smiles, seed)
            scores.add(round(score, 6))
            s = el.index("s")
            assert fc[s] == 1, f"seed {seed}: sulfoxide S should be +1, got {fc[s]}"
            assert [fc[j] for j in range(len(el)) if el[j] == "o" and adj[s][j]] == [-1]
            assert not any(fc[j] < 0 for j in range(len(el)) if el[j] == "c"), f"seed {seed}: carbanion"
            assert sum(fc) == 0
        assert len(scores) == 1, f"best score depends on atom order: {sorted(scores)}"

    def test_sulfoxide_with_nitro_keeps_both_octet_forms(self):
        # YARP's scorer rates S(2+) with a doubly anionic nitro N slightly better (-0.109 vs -0.087), but that
        # structure is only reached through the index-order seed; the octet forms must be returned in every order.
        for seed in range(10):
            _, fc, _, el = _best_under_permutation("CS(=O)CC[N+](=O)[O-]", seed)
            assert fc[el.index("s")] == 1 and fc[el.index("n")] == 1, f"seed {seed}"

    @pytest.mark.parametrize("smiles,score", [
        ("C[N+](=O)[O-]", -0.0196),               # nitromethane
        ("CS(C)(=O)=O", -0.1087),                 # dimethyl sulfone
        ("COP(=O)(OC)OC", -0.1016),               # trimethyl phosphate
        ("C[N+](C)(C)[O-]", -0.0196),             # trimethylamine N-oxide
    ])
    def test_unaffected_classes_keep_their_scores(self, smiles, score):
        for seed in range(5):
            assert _best_under_permutation(smiles, seed)[0] == pytest.approx(score, abs=1e-4)

    @pytest.mark.xfail(strict=True, reason="aryl sulfoxide with a para carbonyl is still atom-order dependent "
                       "(same before and after the seed fix): after S donates to its O, valid_bonds lets S "
                       "pi-bond to the ipso C and pass 1 moves the charge across the ring. Separate issue.")
    def test_aryl_sulfoxide_para_carbonyl_known_order_dependence(self):
        for seed in range(12):
            _, fc, _, el = _best_under_permutation("CS(=O)c1ccc(cc1)C=O", seed)
            assert fc[el.index("s")] == 1, f"seed {seed}"

    def test_bond_distances(self):
        # chain 0-1-2-3, ring 4-5-6, isolated atom 7
        adj = np.zeros((8, 8), dtype=int)
        for a, b in [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 4)]:
            adj[a, b] = adj[b, a] = 1
        assert _bond_distances(adj, 0) == {0: 0, 1: 1, 2: 2, 3: 3}
        assert _bond_distances(adj, 4) == {4: 0, 5: 1, 6: 1}
        assert _bond_distances(adj, 7) == {7: 0}



def _lewis_under_permutation(smiles, seed):
    """Like _best_under_permutation, but returns the lewis_struct object, adjacency and elements."""
    mol = ypcule(smiles)
    adj = np.array(mol.adj_mat)
    el = [e.lower() for e in mol.elements]
    perm = np.arange(len(el)) if seed == 0 else np.random.default_rng(seed).permutation(len(el))
    adj = adj[np.ix_(perm, perm)]
    el = [el[k] for k in perm]
    return lewis_struct(adj, el, int(mol.q)), adj, el


class TestCrossFragmentChargeRepair:
    """
    Move 7 may move an electron from a negatively charged atom to an electron-deficient, more electronegative atom in
    another fragment during the first (global) search pass. Before, electrons only moved between fragments in the seed
    and in Move 4, so a guanidinium carbon that received an electron there (a carbanion) could not hand it on to a
    carboxylate O radical in another fragment. Neutral clusters of separate Arg/Lys and Glu/Asp side chains then came
    out, depending on atom order, as carbanions plus O radicals (M-CSA entry 81 model: two C(-) and four O radicals).
    """

    def test_guanidinium_ammonium_carboxylate_cluster_in_every_atom_order(self):
        # Atom orders 11, 18, 23, 24, 31 and 32 gave carbanion + O radical structures before the fix.
        smiles = "NC(=[NH2+])N.C[NH3+].CC(=O)[O-].CC(=O)[O-]"
        scores = set()
        for seed in range(34):
            ls, adj, el = _lewis_under_permutation(smiles, seed)
            bmat = np.array(ls._bond_mats[0])
            fc = return_formals(bmat, el)
            assert not any(int(bmat[j, j]) % 2 for j in range(len(el))), f"seed {seed}: radicals"
            assert sorted(int(fc[j]) for j in range(len(el)) if fc[j]) == [-1, -1, 1, 1], f"seed {seed}"
            assert all(el[j] == "o" for j in range(len(el)) if fc[j] < 0), f"seed {seed}: carbanion"
            scores.add(round(float(ls._scores[0]), 4))
        assert scores == {-0.0393}

    @pytest.mark.parametrize("smiles,score,n_unpaired", [
        ("[CH3].[OH]", 6.1672, 2),             # radical pair: no negative charge to move, stays as before
        ("CN(C)C.[OH]", 3.6143, 1),            # neutral lone pair donor: not moved across fragments
        ("[Na+].CC(=O)[O-]", -0.2396, 0),      # metal: never part of a cross-fragment transfer
        ("C[NH3+].CC(=O)[O-]", -0.0196, 0),
        ("NC(=[NH2+])N.CC(=O)[O-]", -0.0196, 0),
    ])
    def test_other_multi_fragment_inputs_unchanged(self, smiles, score, n_unpaired):
        for seed in range(5):
            ls, adj, el = _lewis_under_permutation(smiles, seed)
            bmat = np.array(ls._bond_mats[0])
            assert float(ls._scores[0]) == pytest.approx(score, abs=1e-4), f"seed {seed}"
            assert sum(int(bmat[j, j]) % 2 for j in range(len(el))) == n_unpaired, f"seed {seed}"
