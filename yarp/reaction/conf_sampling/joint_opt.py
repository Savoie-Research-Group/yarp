import copy
import itertools
import os
import numpy as np
from openbabel import pybel
from rdkit.Chem import AllChem

from yarp.yarpecule.graph.adjacency import compare_adjacency, table_generator
from yarp.util.rdkit import rdkit_joint_opt
from yarp.util.obabel import obabel_joint_opt

# Handedness keeping (see `joint_optimize`).
HANDEDNESS_MARGIN_DEG = 5.0   # improper dihedrals must stay at least this far from planar
RETRY_MAXITER = 1000          # the restrained retry converges more slowly than the free run


def joint_optimize(conformer, target_bem, lot="uff"):
    """
    Biases a conformer's geometry toward a target BEM via low-level force
    field optimization. Returns a NEW conformer object with the biased
    geometry, or None if no optimizer could produce a geometry consistent
    with the target BEM's connectivity and with the handedness of the
    tetrahedral centres the bonding change leaves alone.

    Uses the RDKit-first / Open Babel fallback pattern:
    RDKit is tried first, and its
    result is only kept if the resulting geometry's connectivity matches
    target_bem; otherwise Open Babel is tried as a fallback, and if that also
    fails to reproduce the target connectivity, None is returned so the
    caller can skip the pair.

    Neither force field has a chirality term, so a bond-forming pull can drag
    a neighbour through a tetrahedral centre and invert it. A centre with the
    same four neighbours in the conformer's perceived bonding and in the
    target is untouched by the reaction and must keep its handedness. This
    means EVERY such 4-coordinate atom, stereocentre or not: a CH2 or CH3
    carbon is held too, because inverting it swaps its hydrogens' atom labels
    in space even though the molecule is the same. If the
    result above inverts one, RDKit is rerun once with each untouched centre's
    improper dihedrals restrained to their starting side, and then once more
    from that geometry without the restraints, which must not be what holds
    the centre (then Open Babel, if it was not tried yet); if no result keeps
    them all, None is returned.
    Results that invert nothing are exactly what they were before.
    """
    target_adj = bondmat_to_adjmat(target_bem)
    held = untouched_centres(table_generator(conformer.elements, conformer.geo), target_adj)

    # First, attempt to bias the geometry with RDKit
    rd_opt_g = rdkit_joint_opt(conformer, target_bem, target_adj, lot=lot)

    # Check if optimization reproduced the target connectivity
    rd_ok = rd_opt_g is not None and compare_adjacency(conformer.elements, rd_opt_g, target_adj)[0]

    if not rd_ok:
        # If RDKit generated a garbage geom (or failed outright), try Open Babel
        ob_opt_g = obabel_joint_opt(conformer, target_bem, target_adj, lot=lot)

        # If Open Babel fails too, we return None
        if ob_opt_g is None:
            return None
        if not compare_adjacency(conformer.elements, ob_opt_g, target_adj)[0]:
            return None

        opt_geo = ob_opt_g

    # Otherwise, if RDKit gave a valid geom, use that one
    else:
        opt_geo = rd_opt_g

    if inverted_centres(conformer.geo, opt_geo, target_adj, held):
        opt_geo = _retry_keeping_handedness(conformer, target_bem, target_adj, lot, held,
                                            obabel_tried=not rd_ok)
        if opt_geo is None:
            return None

    biased_conf = copy.deepcopy(conformer)
    biased_conf.geo = opt_geo
    biased_conf.type = f"biased_{conformer.type}"

    return biased_conf


def _retry_keeping_handedness(conformer, target_bem, target_adj, lot, held, obabel_tried):
    """A geometry with the target connectivity that inverts no `held` centre, or None."""
    def keeps(geo):
        return (geo is not None and compare_adjacency(conformer.elements, geo, target_adj)[0]
                and not inverted_centres(conformer.geo, geo, target_adj, held))

    restraints = handedness_restraints(conformer.geo, target_adj, held)
    rd_opt_g = rdkit_joint_opt(conformer, target_bem, target_adj, lot=lot,
                               maxiter=RETRY_MAXITER, torsion_restraints=restraints)
    if keeps(rd_opt_g):
        # Release the restraints. They can hold a centre against the force
        # field, hundreds of kcal/mol above the minimum it falls to (inverting)
        # once they are gone, so only a geometry that keeps its handedness
        # without them is returned.
        restrained = copy.copy(conformer)
        restrained.geo = rd_opt_g
        released_g = rdkit_joint_opt(restrained, target_bem, target_adj, lot=lot)
        if keeps(released_g):
            return released_g
    if not obabel_tried:
        ob_opt_g = obabel_joint_opt(conformer, target_bem, target_adj, lot=lot)
        if keeps(ob_opt_g):
            return ob_opt_g
    return None


def untouched_centres(source_adj, target_adj):
    """
    Atoms with four neighbours in `source_adj` and the same four in `target_adj`.

    Purely a neighbour count: no stereo perception is done, so this returns
    non-stereogenic centres (CH2, CH3, CMe2, ...) along with true stereocentres.
    """
    source_adj, target_adj = np.asarray(source_adj) != 0, np.asarray(target_adj) != 0
    return [i for i in range(len(source_adj))
            if source_adj[i].sum() == 4 and np.array_equal(source_adj[i], target_adj[i])]


def _signed_volume(geo, neighbours):
    a, b, c, d = geo[neighbours]
    return float(np.dot(a - d, np.cross(b - d, c - d)))


def inverted_centres(source_geo, geo, adj, centres, tol=0.05):
    """
    The `centres` whose four neighbours (in `adj`) have the opposite signed
    volume in `geo` to `source_geo`. Volumes within `tol` (A^3) of zero have no
    handedness and are skipped.
    """
    source_geo, geo, adj = np.asarray(source_geo, float), np.asarray(geo, float), np.asarray(adj)
    out = []
    for c in centres:
        nb = np.flatnonzero(adj[c])
        v0, v1 = _signed_volume(source_geo, nb), _signed_volume(geo, nb)
        if abs(v0) > tol and abs(v1) > tol and np.sign(v0) != np.sign(v1):
            out.append(int(c))
    return out


def _dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - np.dot(b0, b1) * b1, b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def handedness_restraints(geo, adj, centres, margin=HANDEDNESS_MARGIN_DEG):
    """
    Flat-bottom restraints, as `rdkit_joint_opt(torsion_restraints=...)` takes
    them, that keep each centre from inverting.

    `centres` is restrained as given, and `joint_optimize` passes every
    untouched 4-coordinate atom (see `untouched_centres`), not only
    stereocentres: CH2 and CH3 carbons get restraints as well.

    A centre's four neighbours form a tetrahedron with four faces, one per
    neighbour triple (i, j, k). The improper dihedral i-j-k-centre is the
    angle between the face and the plane j-k-centre: its sign says which side
    of the face the centre is on, and it is 0 or +/-180 when the centre lies
    in the face. To invert, a centre has to cross one of its faces, so each
    face gets one restraint that keeps the dihedral's starting sign:

        started positive:  allowed in [margin, 180 - margin]
        started negative:  allowed in [-180 + margin, -margin]

    Inside its window a restraint adds no energy or force, so the centre is
    free to distort; it only pushes back near a crossing. A face that starts
    within `margin` of planar has no side to keep and gets no restraint.

    Returns a list of (i, j, k, centre, min_deg, max_deg), four per centre
    unless a face is skipped.
    """
    geo, adj = np.asarray(geo, float), np.asarray(adj)
    out = []
    for c in centres:
        for i, j, k in itertools.combinations(np.flatnonzero(adj[c]), 3):
            theta = _dihedral(geo[i], geo[j], geo[k], geo[c])
            if theta >= margin:
                out.append((i, j, k, c, margin, 180.0 - margin))
            elif theta <= -margin:
                out.append((i, j, k, c, -180.0 + margin, -margin))
    return out


def bondmat_to_adjmat(bond_mat):
    adj_mat = copy.deepcopy(bond_mat)
    for count_i, i in enumerate(bond_mat):
        for count_j, j in enumerate(i):
            if j and count_i != count_j:
                adj_mat[count_i][count_j] = 1.0
            if count_i == count_j:
                adj_mat[count_i][count_i] = 0.0
    return adj_mat
