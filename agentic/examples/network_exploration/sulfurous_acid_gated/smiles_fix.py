"""
Rewrite YARP's charge-separated SMILES in the usual neutral form, e.g.
    O=[S+][O-] -> O=S=O      C[S+](C)[O-] -> CS(C)=O      C[SH+2]([O-])[O-] -> C[SH](=O)=O
    C[S+](=O)[O-] -> C[S](=O)=O (CH3SO2 radical)          C[S+]([O-])([O-])[O+]=O -> CS(=O)(=O)O[O]

YARP's Lewis structures keep an octet on sulfur, so every S=O is written S+ - O-. That is a drawing
convention, not a different molecule. neutral_smiles() applies three rules until nothing changes; none
of them moves an atom or a hydrogen, or changes the number of unpaired electrons:
  1. bonded (+)(-) pair: raise the bond order by one, remove both charges;
  2. (+) atom with a double bond to a terminal atom, next to an atom carrying an unpaired electron
     (X.-[O+]=O): the double bond becomes single with the unpaired electron on the terminal atom, and
     the charge moves to X (which rule 1 then usually removes);
  3. (+) atom carrying an unpaired electron and a (-) atom that are not bonded: one electron goes from
     the anion to the cation (C[S+](=O)C[O-] -> CS(=O)C[O]).
Stereochemistry is removed. A SMILES RDKit cannot read, or whose rewritten form RDKit rejects, is
returned unchanged. A closed-shell molecule whose charges sit on atoms that are not bonded
(a true zwitterion such as the persulfoxide C[SH+]O[O-]) keeps its charges.
"""
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
UP = {Chem.BondType.SINGLE: Chem.BondType.DOUBLE, Chem.BondType.DOUBLE: Chem.BondType.TRIPLE}


def _step(rw):
    for b in rw.GetBonds():                                                    # rule 1
        a, c = b.GetBeginAtom(), b.GetEndAtom()
        if a.GetFormalCharge() < 0:
            a, c = c, a
        if a.GetFormalCharge() > 0 and c.GetFormalCharge() < 0 and b.GetBondType() in UP:
            b.SetBondType(UP[b.GetBondType()])
            a.SetFormalCharge(a.GetFormalCharge() - 1); c.SetFormalCharge(c.GetFormalCharge() + 1)
            return True
    for a in rw.GetAtoms():                                                    # rule 2
        if a.GetFormalCharge() <= 0 or a.GetNumRadicalElectrons():
            continue
        for b in a.GetBonds():
            t = b.GetOtherAtom(a)
            if b.GetBondType() != Chem.BondType.DOUBLE or t.GetDegree() != 1 or t.GetFormalCharge():
                continue
            for x in a.GetNeighbors():
                if x.GetIdx() != t.GetIdx() and x.GetNumRadicalElectrons() > 0:
                    b.SetBondType(Chem.BondType.SINGLE)
                    t.SetNumRadicalElectrons(t.GetNumRadicalElectrons() + 1)
                    a.SetFormalCharge(a.GetFormalCharge() - 1)
                    x.SetNumRadicalElectrons(x.GetNumRadicalElectrons() - 1); x.SetFormalCharge(x.GetFormalCharge() + 1)
                    return True
    pos = [a for a in rw.GetAtoms() if a.GetFormalCharge() > 0 and a.GetNumRadicalElectrons() > 0]       # rule 3
    neg = [a for a in rw.GetAtoms() if a.GetFormalCharge() < 0]
    if pos and neg:
        a, c = pos[0], neg[0]
        a.SetFormalCharge(a.GetFormalCharge() - 1); a.SetNumRadicalElectrons(a.GetNumRadicalElectrons() - 1)
        c.SetFormalCharge(c.GetFormalCharge() + 1); c.SetNumRadicalElectrons(c.GetNumRadicalElectrons() + 1)
        return True
    return False


def _plain(part):
    try:
        m = Chem.MolFromSmiles(part)
        Chem.RemoveStereochemistry(m)
        return Chem.MolToSmiles(m)
    except Exception:
        return part


def _one(part):
    mol = Chem.MolFromSmiles(part)                     # sanitized: hydrogens and unpaired electrons as RDKit reads them
    if mol is None:
        mol = Chem.MolFromSmiles(part, sanitize=False)
        if mol is None:
            return part
        mol.UpdatePropertyCache(strict=False)
        Chem.AssignRadicals(mol)
    if not any(a.GetFormalCharge() for a in mol.GetAtoms()):
        return _plain(part)
    try:
        n_rad = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
        rw = Chem.RWMol(mol)
        for a in rw.GetAtoms():                        # freeze hydrogens and unpaired electrons as written
            a.SetNumExplicitHs(a.GetTotalNumHs()); a.SetNoImplicit(True)
        for _ in range(50):
            if not _step(rw):
                break
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        Chem.RemoveStereochemistry(out)
        if sum(a.GetNumRadicalElectrons() for a in out.GetAtoms()) != n_rad:
            return _plain(part)
        return Chem.MolToSmiles(Chem.MolFromSmiles(Chem.MolToSmiles(out)) or out)
    except Exception:
        return _plain(part)


def neutral_smiles(smi):
    """Every molecule of a dot-separated SMILES rewritten, molecules sorted."""
    return ".".join(sorted(_one(p) for p in smi.split(".")))


if __name__ == "__main__":
    import sys
    for s in sys.argv[1:]:
        print(s, "->", neutral_smiles(s))
