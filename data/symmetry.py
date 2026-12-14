from __future__ import annotations

from math import isfinite

from rdkit import Chem
from rdkit.Chem import AllChem
from pymatgen.core import Molecule
from pymatgen.symmetry.analyzer import PointGroupAnalyzer

POINT_GROUP_TOLERANCE = 0.3
N_SYMMETRY_CONFORMERS = 25


def embed_mol_robust(mol: Chem.Mol) -> Chem.Mol | None:
    mh = Chem.AddHs(Chem.Mol(mol))
    for seed in (42, 0, 1, 2, 3, 4, 5):
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.numThreads = 1
        if AllChem.EmbedMolecule(mh, params) == 0:
            return mh
    for seed in range(40):
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.numThreads = 1
        if AllChem.EmbedMolecule(mh, params) == 0:
            return mh
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.numThreads = 1
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mh, params) == 0:
            return mh
    m_ns = Chem.Mol(mh)
    Chem.RemoveStereochemistry(m_ns)
    for seed in range(20):
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.numThreads = 1
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(m_ns, params) == 0:
            return m_ns
    params = AllChem.ETKDGv3()
    params.randomSeed = 0
    params.numThreads = 1
    params.useRandomCoords = True
    params.useBasicKnowledge = False
    if AllChem.EmbedMolecule(m_ns, params) == 0:
        return m_ns
    return None


def compute_symmetry_number(mol: Chem.Mol) -> int:
    if mol is None:
        raise ValueError("Molecule is None")
    # Pool path: fresh H-added mol, seeded conformers (deterministic for the vast majority).
    pool = Chem.AddHs(Chem.Mol(mol))
    if pool.GetNumAtoms() <= 1:
        return 1
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.numThreads = 1
    params.useRandomCoords = True
    conformer_ids = list(
        AllChem.EmbedMultipleConfs(pool, numConfs=N_SYMMETRY_CONFORMERS, params=params)
    )

    if not conformer_ids:
        pool = embed_mol_robust(mol)
        if pool is None:
            raise RuntimeError("RDKit could not generate a 3-D conformer for symmetry analysis")
        conformer_ids = [pool.GetConformers()[-1].GetId()]

    if AllChem.MMFFHasAllMoleculeParams(pool):
        results = AllChem.MMFFOptimizeMoleculeConfs(pool, numThreads=1, maxIters=1000)
    elif AllChem.UFFHasAllMoleculeParams(pool):
        results = AllChem.UFFOptimizeMoleculeConfs(pool, numThreads=1, maxIters=1000)
    else:
        raise RuntimeError("No RDKit force field can optimize this molecule for symmetry analysis")

    energies = [energy for _, energy in results]
    best_idx = min(
        (i for i, energy in enumerate(energies) if isfinite(energy)),
        key=energies.__getitem__,
        default=None,
    )
    if best_idx is None:
        raise RuntimeError("RDKit force-field optimization returned no finite conformer energy")
    conformer = pool.GetConformer(conformer_ids[best_idx])
    molecule = Molecule(
        [atom.GetSymbol() for atom in pool.GetAtoms()],
        conformer.GetPositions(),
    )
    sigma = PointGroupAnalyzer(
        molecule,
        tolerance=POINT_GROUP_TOLERANCE,
    ).get_rotational_symmetry_number()
    if sigma < 1:
        raise ValueError(f"Invalid rotational symmetry number returned: {sigma}")
    return int(sigma)

if __name__ == "__main__":
    ref = {
        "C": 12, "CC": 6, "CCC": 2, "CC(C)C": 3, "CCCCC": 2,
        "c1ccccc1": 12, "O": 2, "N": 3, "O=C=O": 2, "C#C": 2,
        "C1CCCCC1": 6,
    }
    import time
    for smi, expected in ref.items():
        t0 = time.time()
        try:
            got = compute_symmetry_number(Chem.MolFromSmiles(smi))
        except Exception as e:
            got = f"ERROR {e}"
        flag = "" if got == expected else "   <-- check"
        print(f"{smi:12s} expected {expected:>4}  got {got!s:>6}  ({(time.time() - t0) * 1000:.0f} ms){flag}")