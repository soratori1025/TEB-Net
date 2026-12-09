from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "models" / "tebnet-v3"))
sys.path.insert(0, str(ROOT / "data"))

from symmetry import compute_symmetry_number
from tebnet.data.featurizer import compute_v15_features, is_linear_fast


class SymmetryFeatureTests(unittest.TestCase):
    def test_rotational_symmetry_uses_3d_point_group(self):
        self.assertEqual(compute_symmetry_number(Chem.MolFromSmiles("N")), 3)
        self.assertEqual(compute_symmetry_number(Chem.MolFromSmiles("C1CCCCC1")), 6)
        self.assertEqual(compute_symmetry_number(Chem.MolFromSmiles("O=C=O")), 2)

    def test_existing_input_conformers_do_not_change_symmetry(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("C1CCCCC1"))
        self.assertEqual(AllChem.EmbedMolecule(mol, randomSeed=7), 0)
        self.assertEqual(compute_symmetry_number(mol), 6)

    def test_failed_symmetry_is_marked_invalid(self):
        mol = Chem.MolFromSmiles("N")
        with patch("tebnet.data.featurizer.compute_symmetry_number", side_effect=RuntimeError):
            features = compute_v15_features(mol, use_3d=False)
        self.assertEqual(features["log_sigma"], 0.0)
        self.assertEqual(features["sigma_valid"], 0.0)

    def test_linear_classification_reference_molecules(self):
        self.assertEqual(is_linear_fast(Chem.MolFromSmiles("O=C=O")), 1.0)
        self.assertEqual(is_linear_fast(Chem.MolFromSmiles("C#N")), 1.0)
        self.assertEqual(is_linear_fast(Chem.MolFromSmiles("O")), 0.0)


if __name__ == "__main__":
    unittest.main()
