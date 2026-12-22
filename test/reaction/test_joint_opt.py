"""
Tests for `joint_optimize`, the force-field patch of a geometry onto another
bonding (the product pre-opt's starting structure, and the biased partners
in GSM pair selection).

UFF has no chirality term. Patched from beta-D-glucopyranose (its g-xTB
reactant pre-opt) onto its b2f2 products, the unrestrained patch inverts a
tetrahedral centre the reaction does not touch in about a third of them.
These tests pin that no patch does, and that patches which never inverted
anything are unchanged.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import yarp as yp
from yarp.reaction.enum import enumerate_products
from yarp.reaction.conf_sampling import joint_opt
from yarp.reaction.conf_sampling.joint_opt import (
    joint_optimize, untouched_centres, inverted_centres, handedness_restraints, _signed_volume,
)
from yarp.util.rdkit import rdkit_joint_opt
from yarp.yarpecule.graph.adjacency import compare_adjacency

GLUCOSE_XYZ = Path(__file__).resolve().parents[1] / "molecules" / "glucose_bD_preopt_gxtb.xyz"


@pytest.fixture(scope="module")
def glucose_b2f2():
    """The relaxed glucose conformer and its b2f2 products (index-aligned)."""
    glucose = yp.yarpecule(str(GLUCOSE_XYZ), canon=False)
    conf = SimpleNamespace(elements=glucose.elements, geo=np.array(glucose.geo), type="preopt")
    products = enumerate_products(glucose, 2, 2, mode="concerted")
    assert len(products) > 300
    return glucose, conf, products


def _unrestrained_rdkit(conf, product):
    """What `joint_optimize`'s first attempt returns, if it reproduces the product bonding."""
    geo = rdkit_joint_opt(conf, product.bond_mats[0], product.adj_mat, lot="uff")
    if geo is None or not compare_adjacency(conf.elements, geo, product.adj_mat)[0]:
        return None
    return geo


def test_mirror_image_inverts_every_untouched_centre(glucose_b2f2):
    glucose, conf, _ = glucose_b2f2
    centres = untouched_centres(glucose.adj_mat, glucose.adj_mat)
    assert len(centres) == 6           # C1-C5 and the CH2
    assert inverted_centres(conf.geo, conf.geo, glucose.adj_mat, centres) == []
    mirror = conf.geo * np.array([-1.0, 1.0, 1.0])
    assert inverted_centres(conf.geo, mirror, glucose.adj_mat, centres) == centres


def test_patch_keeps_untouched_centres(glucose_b2f2):
    """
    Every product the patch reaches keeps the handedness of every centre whose
    four neighbours the reaction leaves alone. Without the handedness retry
    about 135 of the ~400 products fail this.
    """
    glucose, conf, products = glucose_b2f2
    inverted, patched = [], 0
    for idx, product in enumerate(products):
        biased = joint_optimize(conf, product.bond_mats[0])
        if biased is None:
            continue
        patched += 1
        assert compare_adjacency(conf.elements, biased.geo, product.adj_mat)[0]
        held = untouched_centres(glucose.adj_mat, product.adj_mat)
        bad = inverted_centres(conf.geo, biased.geo, product.adj_mat, held)
        if bad:
            inverted.append((idx, bad))
    assert inverted == [], f"{len(inverted)} of {patched} patches invert an untouched centre: {inverted[:5]}"
    assert patched >= 0.95 * len(products)   # the retry drops a few (11 of 398), not many


def test_patch_without_inversion_is_unchanged(glucose_b2f2):
    """A product whose unrestrained RDKit patch inverts nothing gets exactly that patch."""
    glucose, conf, products = glucose_b2f2
    n_checked = 0
    for product in products:
        free = _unrestrained_rdkit(conf, product)
        if free is None:
            continue
        held = untouched_centres(glucose.adj_mat, product.adj_mat)
        if inverted_centres(conf.geo, free, product.adj_mat, held):
            continue
        biased = joint_optimize(conf, product.bond_mats[0])
        assert np.array_equal(biased.geo, free)
        n_checked += 1
        if n_checked == 25:
            break
    assert n_checked == 25


def test_retry_used_only_on_inversion(glucose_b2f2, monkeypatch):
    """The restrained rerun runs for an inverting patch, and only then."""
    glucose, conf, products = glucose_b2f2
    calls = []
    real = joint_opt.rdkit_joint_opt

    def spy(*args, **kwargs):
        calls.append(bool(kwargs.get("torsion_restraints")))
        return real(*args, **kwargs)

    monkeypatch.setattr(joint_opt, "rdkit_joint_opt", spy)
    seen = {"inverting": False, "clean": False}
    for product in products:
        free = _unrestrained_rdkit(conf, product)
        if free is None:
            continue
        held = untouched_centres(glucose.adj_mat, product.adj_mat)
        kind = "inverting" if inverted_centres(conf.geo, free, product.adj_mat, held) else "clean"
        if seen[kind]:
            continue
        seen[kind] = True
        calls.clear()
        joint_optimize(conf, product.bond_mats[0])
        # free run; then, on inversion only, the restrained rerun (and its release, if it held)
        assert calls[:2] == ([False, True] if kind == "inverting" else [False])
        assert not any(calls[2:])
        if all(seen.values()):
            break
    assert all(seen.values())


def test_patch_holds_without_restraints(glucose_b2f2):
    """
    No returned patch relies on the restraints: optimized again, unrestrained,
    it still inverts nothing. Without the release step in the retry, some
    restrained geometries are held hundreds of kcal/mol above the inverted
    minimum and fall into it here (7 of glucose's products).
    """
    glucose, conf, products = glucose_b2f2
    fell = []
    for idx, product in enumerate(products):
        biased = joint_optimize(conf, product.bond_mats[0])
        if biased is None:
            continue
        again = rdkit_joint_opt(biased, product.bond_mats[0], product.adj_mat, lot="uff", maxiter=1000)
        held = untouched_centres(glucose.adj_mat, product.adj_mat)
        bad = inverted_centres(conf.geo, again, product.adj_mat, held)
        if bad:
            fell.append((idx, bad))
    assert fell == [], f"{len(fell)} patches invert once relaxed without restraints: {fell}"


def test_handedness_restraints_cover_every_face(glucose_b2f2):
    glucose, conf, _ = glucose_b2f2
    centres = untouched_centres(glucose.adj_mat, glucose.adj_mat)
    restraints = handedness_restraints(conf.geo, glucose.adj_mat, centres)
    assert len(restraints) == 4 * len(centres)      # no face of a relaxed sp3 centre is near planar
    for i, j, k, c, lo, hi in restraints:
        assert c in centres and lo < hi and (lo > 0 or hi < 0)


# --- the handedness test itself, on a hand-built centre -----------------------
# Atom 0 is the centre; its neighbours 1-4 sit at x, y, z and the origin, so the
# signed volume of (1, 2, 3, 4) is x . (y x z) = +1 exactly.
TETRA_GEO = np.array([[0.25, 0.25, 0.25],
                      [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
TETRA_ADJ = np.zeros((5, 5))
TETRA_ADJ[0, 1:] = TETRA_ADJ[1:, 0] = 1
MIRROR_X = np.array([-1.0, 1.0, 1.0])


def _random_rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))      # proper rotation: det = +1


def test_signed_volume_known_values():
    assert _signed_volume(TETRA_GEO, [1, 2, 3, 4]) == 1.0
    assert _signed_volume(TETRA_GEO * MIRROR_X, [1, 2, 3, 4]) == -1.0   # mirror image
    assert _signed_volume(TETRA_GEO, [2, 1, 3, 4]) == -1.0              # two neighbours swapped
    assert _signed_volume(TETRA_GEO, [2, 3, 1, 4]) == 1.0               # cyclic permutation of three
    assert _signed_volume(TETRA_GEO * 2.0, [1, 2, 3, 4]) == 8.0         # a volume: scales as length^3


def test_signed_volume_ignores_rotation_and_translation():
    rng = np.random.default_rng(0)
    for _ in range(20):
        moved = TETRA_GEO @ _random_rotation(rng).T + rng.normal(scale=5.0, size=3)
        assert _signed_volume(moved, [1, 2, 3, 4]) == pytest.approx(1.0)
        assert inverted_centres(TETRA_GEO, moved, TETRA_ADJ, [0]) == []
        assert inverted_centres(TETRA_GEO, moved * MIRROR_X, TETRA_ADJ, [0]) == [0]


def test_inverted_centres_skips_near_planar_neighbours():
    """A centre whose neighbours are within `tol` of coplanar, in either geometry, has no handedness."""
    flat = TETRA_GEO.copy()
    flat[1] = [0.01, 1.0, 1.0]                 # signed volume is now 0.01 A^3
    assert _signed_volume(flat, [1, 2, 3, 4]) == pytest.approx(0.01)
    assert _signed_volume(flat * MIRROR_X, [1, 2, 3, 4]) == pytest.approx(-0.01)
    # the sign flips, but both volumes are inside the default tol of 0.05
    assert inverted_centres(flat, flat * MIRROR_X, TETRA_ADJ, [0]) == []
    assert inverted_centres(flat, flat * MIRROR_X, TETRA_ADJ, [0], tol=0.001) == [0]
    # near-planar on one side only is skipped too
    assert inverted_centres(flat, TETRA_GEO * MIRROR_X, TETRA_ADJ, [0]) == []
    assert inverted_centres(TETRA_GEO, flat * MIRROR_X, TETRA_ADJ, [0]) == []
