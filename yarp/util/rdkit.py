"""
Helper functions for integration with RDKit
"""
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdchem
from rdkit.Geometry import Point3D
from yarp.util.properties import el_mass
import numpy as np
import warnings
import re

BOND_MAP = {
    1: rdchem.BondType.SINGLE,
    2: rdchem.BondType.DOUBLE,
    3: rdchem.BondType.TRIPLE,
    4: rdchem.BondType.QUADRUPLE,
    5: rdchem.BondType.QUINTUPLE,
    6: rdchem.BondType.HEXTUPLE,
}
# TODO: How to handle dative bonds for organometallics?

EXPLICIT_MAPPED_H_PATTERN = re.compile(r"\[(?:\d+)?H[^\]]*:\d+[^\]]*\]")


def has_explicit_mapped_hydrogen(smiles):
    return EXPLICIT_MAPPED_H_PATTERN.search(smiles) is not None


def smiles_to_rdmol(smiles, preserve_explicit_h=False):
    
    """
    Converts a SMILES string to an RDKIT Mol object. If hydrogen atoms are explicityly mapped then 
    they are preserved. Otherwise, default RDKit behavior is used to remove hydrogens and then add them back in. 

    """
    preserve_h = preserve_explicit_h or has_explicit_mapped_hydrogen(smiles)

    if preserve_h:
        params = Chem.SmilesParserParams()
        params.removeHs = False
        mol = Chem.MolFromSmiles(smiles, params)

    else:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            mol = Chem.AddHs(mol)

    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles}")

    return mol


def adj_from_rdmol(mol):
    adj_mat = np.zeros((mol.GetNumAtoms(), mol.GetNumAtoms()))
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        adj_mat[i, j] = adj_mat[j, i] = 1
    return adj_mat


def el_from_rdmol(mol):
    return [atom.GetSymbol() for atom in mol.GetAtoms()]


def atom_info_from_rdmol(mol):
    atom_info = {}
    for i, atom in enumerate(mol.GetAtoms()):
        element = atom.GetSymbol().lower()
        isotope = atom.GetIsotope()
        atom_map = int(atom.GetProp("molAtomMapNumber")) if atom.HasProp("molAtomMapNumber") else None

        atom_info[i] = {
            "atom_map": atom_map,
            "element": element,
            "formal_charge": atom.GetFormalCharge(),
            "mass": float(isotope) if isotope else el_mass[element],
            "stereo": {"atom": None, "bonds": {}},
            "aromatic_input": atom.GetIsAromatic(),
        }

    return atom_info

def yarpecule_to_rdmol(elements, adj, bond_orders, atom_info=None, geo=None, sanitize=True):
    """
    Convert yarpecule graph data directly into an RDKit mol object.

    This is the single conversion path shared by SMILES generation and bond
    matrix drawing. Hydrogens are added explicitly (one atom per element entry)
    and implicit-H perception is disabled, so RDKit never invents "ghost"
    hydrogens that are absent from the yarpecule bond-electron matrix.

    Parameters:
    -----------
    elements : list
        List of element symbols (length N).

    adj : ndarray (N x N)
        Adjacency matrix with 1 for connected atoms and 0 for non-connected atoms.

    bond_orders : ndarray (N x N)
        Bond order / bond-electron matrix for the molecule. Off-diagonal entries
        are bond orders; diagonal entries encode lone/unpaired electrons.

    atom_info : dict, optional
        Optional atom metadata dictionary keyed by atom index. If present, the
        per-atom ``atom_map`` is attached as ``molAtomMapNumber``.

    geo : ndarray (N x 3), optional
        Optional 3D coordinates. When supplied, a conformer is attached and
        stereochemistry (atom chirality and double-bond E/Z) is perceived from
        the geometry, matching the behavior of the legacy MOL-file round trip.

    sanitize : bool, default=True
        Whether RDKit sanitization should be applied prior to return.

    Returns:
    --------
    mol : RDKit mol object
    """
    N = len(elements)
    if adj.shape != (N, N):
        raise ValueError(f"adj shape {adj.shape} does not match ({N}, {N})")
    if bond_orders.shape != (N, N):
        raise ValueError(f"bond_orders shape {bond_orders.shape} does not match ({N}, {N})")

    element_lower = [el.lower() for el in elements]
    elements = [el.capitalize() for el in element_lower]  # RDKit wants e.g. "Se", not "SE"
    is_radical = np.diag(bond_orders) % 2 == 1

    # Use Lewis-derived formal charges so that charged atoms get the correct
    # explicit valence (imported lazily to avoid a circular import at module
    # load time).
    try:
        from yarp.yarpecule.lewis.bem_score import return_formals
        formal_charges = np.array(return_formals(bond_orders, element_lower), dtype=int)
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        warnings.warn(
            "Unable to infer formal charges from bond matrix; defaulting to zeros. "
            f"Error: {type(exc).__name__}: {exc}"
        )
        formal_charges = np.zeros(N, dtype=int)

    rw = Chem.RWMol()
    for idx, el in enumerate(elements):
        atom = Chem.Atom(el)
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
        atom.SetFormalCharge(int(formal_charges[idx]))
        atom.SetNumRadicalElectrons(int(is_radical[idx]))
        rw.AddAtom(atom)

    for i in range(N):
        for j in range(i + 1, N):
            if adj[i, j]:
                bo = int(round(bond_orders[i, j]))
                if bo == 0:
                    # dative / metal bonds are stored with zero order; draw as single
                    # ERM: there *is* an rdchem.BondType.DATIVE option,
                    # but I'm not sure if that's what we want.
                    # Should consult with Zhao down the road on this question.
                    bo = 1
                btype = BOND_MAP.get(bo)
                if btype is None:
                    raise ValueError(f"Unknown bond order value at {i},{j}: {bond_orders[i, j]}")
                rw.AddBond(i, j, btype)

    mol = rw.GetMol()
    for atom in mol.GetAtoms():
        atom.UpdatePropertyCache(strict=False)

    if sanitize:
        try:
            Chem.SanitizeMol(mol)
        except (rdchem.KekulizeException, rdchem.AtomValenceException, ValueError, RuntimeError) as e:
            warnings.warn(
                f"Sanitization failed for elements {''.join(elements)}: {type(e).__name__}: {e}"
            )

    # Perceive stereochemistry from the 3D geometry when it is available.
    if geo is not None:
        geo = np.asarray(geo, dtype=float)
        conf = Chem.Conformer(N)
        for idx in range(N):
            conf.SetAtomPosition(idx, Point3D(float(geo[idx][0]), float(geo[idx][1]), float(geo[idx][2])))
        conf.Set3D(True)
        mol.RemoveAllConformers()
        mol.AddConformer(conf, assignId=True)
        Chem.AssignStereochemistryFrom3D(mol)
        # AssignStereochemistryFrom3D tags every center with a definable
        # handedness, including symmetric (non-stereogenic) ones. Re-run the
        # CIP assignment with cleanIt=True so spurious tags on atoms/bonds that
        # are not real stereocenters are stripped, matching the legacy MOL-file path.
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)

    # Attach atom-map labels AFTER stereo perception. Map numbers make otherwise
    # symmetric substituents (e.g. the three H of a methyl group) distinguishable,
    # which would make RDKit treat non-stereogenic centers as stereocenters.
    if atom_info is not None:
        for idx, atom in enumerate(mol.GetAtoms()):
            if idx in atom_info and atom_info[idx].get("atom_map") is not None:
                atom.SetProp("molAtomMapNumber", str(atom_info[idx]["atom_map"]))

    return mol

def geom_from_rdmol(mol, conf_index=0):
    """
    Extract 3D conformer data from RDKit mol object

    Parameters:
    -----------
    mol : RDKit mol object
        The molecule to convert.

    Returns:
    --------
    geo : ndarray (N x 3) or None
        3D coordinates if a conformer is present, otherwise None.
    """
    geo = None
    N = mol.GetNumAtoms()
    if mol.GetNumConformers() > 0:
        conf = mol.GetConformer(conf_index)
        geo = np.zeros((N, 3), dtype=float)
        for idx in range(N):
            pos = conf.GetAtomPosition(idx)
            geo[idx] = [pos.x, pos.y, pos.z]

    return geo

TORSION_RESTRAINT_K = 100.0   # force constant for `torsion_restraints`, in RDKit's units


def rdkit_joint_opt(source, target_bem, target_adj, lot="uff", maxiter=200, torsion_restraints=None):
    '''
    Attempt to bias a geometry toward a target bond-electron matrix (BEM)
    using RDKit.

    Passing a molecule's own BEM and adjacency matrix performs a plain
    force-field relaxation under its existing bonding, which is what the
    former `rdkit_ff_opt` did.

    Parameters:
    ----------
    source : conformer or yarpecule object
        Supplies the starting coordinates. Only `.elements` and `.geo` are
        read, so any object carrying those works.

    target_bem : nd array (N x N)
        target bond-electron matrix to bias the geometry toward

    target_adj : nd array (N x N)
        adjacency matrix derived from target_bem

    lot : string
        Level of theory used for optimization

    maxiter : int
        Maximum number of optimization steps

    torsion_restraints : list of (i, j, k, l, min_deg, max_deg), optional
        Flat-bottom restraints on the dihedral i-j-k-l, which costs nothing
        between min_deg and max_deg (absolute, in degrees). `joint_optimize`
        uses them on improper dihedrals to hold the handedness of tetrahedral
        centres, which neither UFF nor MMFF has a term for. With none given
        the optimization is exactly the unrestrained one.

    Returns:
    --------
    opt_geom : nd array (N x 3) or None
        optimized geometry, or None if RDKit could not build/optimize a mol
        from the imposed (possibly non-physical, mid-reaction) target bonding
    '''
    try:
        rdmol = yarpecule_to_rdmol(elements=source.elements, adj=target_adj,
                                    bond_orders=target_bem, geo=source.geo)

        if not torsion_restraints:
            if lot == "uff":
                AllChem.UFFOptimizeMolecule(rdmol, maxIters=maxiter, ignoreInterfragInteractions=False)
            elif lot == "mmff94":
                AllChem.MMFFOptimizeMolecule(rdmol, maxIters=maxiter, ignoreInterfragInteractions=False)
            return geom_from_rdmol(rdmol)

        # Same force fields and settings as the *OptimizeMolecule calls above,
        # plus the restraints.
        if lot == "uff":
            ff = AllChem.UFFGetMoleculeForceField(rdmol, ignoreInterfragInteractions=False)
            add_restraint = ff.UFFAddTorsionConstraint
        elif lot == "mmff94":
            props = AllChem.MMFFGetMoleculeProperties(rdmol)
            if props is None:
                raise ValueError("MMFF94 has no parameters for this molecule")
            ff = AllChem.MMFFGetMoleculeForceField(rdmol, props, ignoreInterfragInteractions=False)
            add_restraint = ff.MMFFAddTorsionConstraint
        else:
            return geom_from_rdmol(rdmol)
        for i, j, k, l, lo, hi in torsion_restraints:
            add_restraint(int(i), int(j), int(k), int(l), False, float(lo), float(hi), TORSION_RESTRAINT_K)
        ff.Initialize()
        ff.Minimize(maxIts=maxiter)

        return geom_from_rdmol(rdmol)
    except (ValueError, RuntimeError):
        return None
