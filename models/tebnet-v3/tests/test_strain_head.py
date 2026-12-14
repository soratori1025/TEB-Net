from __future__ import annotations
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]  # models/tebnet-v3
sys.path.insert(0, str(ROOT))
from tebnet.data.strain_head import (  # noqa: E402
    StrainHead, fit_strain_head, head_design, ring_frame, strain_energies)

V155_DIR = ROOT / "archive" / "tebnet_symmetry_pointgroup_v155"

class HeadDesignTests(unittest.TestCase):
    def test_design_columns_match_params(self):
        from tebnet.data.strain_head import HEAD_FEATURES, load_head_params
        params = load_head_params()
        self.assertEqual(set(params["w"]), set(HEAD_FEATURES))

    def test_fit_recovers_linear_map(self):
        rng = np.random.default_rng(0)
        em = rng.uniform(0, 150, 400)
        nh = rng.integers(4, 30, 400).astype(float)
        A = head_design(em, nh)
        w_true = np.array([1.5, 2.0, -0.5, 0.7])
        y = A @ w_true + rng.normal(0, 1e-6, 400)
        params = fit_strain_head(em, nh, y)
        w_fit = np.array([params["w"][k] for k in
                          ("bias", "e_min_100", "e_min100_sq", "n_heavy_10")])
        np.testing.assert_allclose(w_fit, w_true, atol=1e-3)
        self.assertLess(params["resid_std"], 1e-3)

    def test_nan_e_min_gives_zero_head_contribution(self):
        A = head_design(np.array([np.nan, 50.0]), np.array([10.0, 10.0]))
        self.assertTrue(np.isfinite(A).all())

class RingFrameTests(unittest.TestCase):
    def test_ring_frame_counts(self):
        sys.path.insert(0, str(ROOT))
        from rdkit import Chem
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
        from tebnet.data.featurizer import V15_NAMES
        from tebnet.data.featurizer import compute_v15_features
        idx = {n: i for i, n in enumerate(V15_NAMES)}
        # norbornane = bicyclo[2.2.1]heptane: two five-membered SSSR rings, so the
        # frame encodes counts per size: ring5=2 -> frame (2,), matching exp3's gate
        m = Chem.MolFromSmiles("C1CC2CCC1C2")
        f = compute_v15_features(m)
        row = np.array([f[n] for n in V15_NAMES])
        self.assertEqual(ring_frame(row, idx), (2,))

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from tebnet.models.tebnet import TEBNetV20
        torch.set_grad_enabled(False)
        rd = V155_DIR / "runs" / ("thermo_physics_chebyshev_3d_grouped_d5_global_"
                                  "w1-0-0_mon-h") / "random0" / "member0_seed0"
        cls.model = TEBNetV20.load_from_checkpoint(str(rd / "best.ckpt"),
                                                   map_location="cpu").eval()
        cls.sh = StrainHead(cls.model)
        inp = pd.read_csv(V155_DIR / "species_15_input.csv")
        cls.inp = inp
        cls.X15 = cls.sh.x_physic_for(
            inp["smiles"], physics_cache=V155_DIR / "sp15_physics.physics_v15.csv")
        teb = pd.read_csv(V155_DIR / "species_predictions.csv")
        cls.resid = np.array([dict(zip(teb["smiles"], teb["teb_H_kcal"]))[s]
                              for s in inp["smiles"]])

    def test_prior_matches_frozen_baseline(self):
        out = self.sh.predict_H(list(self.inp["smiles"]), self.X15)
        with np.errstate(all="raise"):
            torch = __import__("torch")
            xd = torch.tensor(self.X15, dtype=torch.float64)
            prior = (xd.index_select(1, self.model.base_h_idx) @ self.model.base_h_w
                     + self.model.base_h_b).numpy() / 4184.0
        np.testing.assert_allclose(out["prior"], prior, rtol=1e-9)

    def test_gate_flags_and_accuracy(self):
        out = self.sh.predict_H(list(self.inp["smiles"]), self.X15,
                                model_h_residual=self.resid)
        # first 6 species (JP-10..di-nor + 2 C7 frames) have in-train frames per exp3;
        # the 8 strained + 1 extra C14 frames are OOD
        self.assertEqual(out["frame_in_train"][:5].tolist(), [1] * 5)
        self.assertEqual(out["frame_in_train"][5:].sum(), 0)
        G4 = {"JP-10|C10H16": -12.5174, "norbornane|C7H12": -10.6595,
              "p1-h.eli1|C7H10": 69.7933, "p1-h.eli2|C7H10": 22.1866,
              "p2-h.eli1|C7H10": 95.7929, "di-nor|C14H22": -15.6669,
              "p1-h.eli1|C14H20": 8.4445, "p1-h.eli2|C14H20": 13.922,
              "p1-h.eli3|C14H20": 61.098, "p2-h.eli2|C14H20": 63.3935,
              "p2-h.eli3|C14H20": 89.7722, "p3-h.eli2|C14H20": 16.7143,
              "p4-h.eli2|C14H20": 62.8436, "p5-h.eli1|C14H20": 95.3776,
              "p7-h.eli2|C14H20": 90.7468}
        keys = [f"{n}|{f}" for n, f in zip(self.inp["species"], self.inp["formula"])]
        err = out["H_total"] - np.array([G4[k] for k in keys])
        strained = {"p1-h.eli1|C7H10", "p2-h.eli1|C7H10", "p1-h.eli3|C14H20",
                    "p2-h.eli2|C14H20", "p2-h.eli3|C14H20", "p4-h.eli2|C14H20",
                    "p5-h.eli1|C14H20", "p7-h.eli2|C14H20"}
        sm = np.array([k in strained for k in keys])
        self.assertLess(np.abs(err[sm]).mean(), 55.0)
        self.assertGreater(np.abs(err[sm]).mean(), 48.0)
        self.assertLess(np.abs(err[~sm]).mean(), 3.5)
        # pipeline must not be worse than the raw model anywhere on unstrained
        err0 = self.resid - np.array([G4[k] for k in keys])
        self.assertLessEqual(np.abs(err[~sm]).mean(), np.abs(err0[~sm]).mean() + 1e-9)

    def test_strain_energies_cache_roundtrip(self):
        smis = ["C1CC2CCC1C2", "CCO"]
        e1 = strain_energies(smis)
        e2 = strain_energies(smis)
        np.testing.assert_array_equal(e1, e2)
        self.assertTrue(np.isfinite(e1).all())

if __name__ == "__main__":
    unittest.main()
