from __future__ import annotations
import importlib.util
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog("rdApp.*")
SYM_PATH = Path(__file__).resolve().parents[4] / "data" / "symmetry.py"
_spec = importlib.util.spec_from_file_location("tebnet_symmetry_sh", SYM_PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
embed_mol_robust = _mod.embed_mol_robust
HEAD_PARAMS = Path(__file__).resolve().parents[2] / "archive" / \
    "tebnet_symmetry_pointgroup_v155" / "strain_head_params.json"
STRAIN_CACHE = Path(__file__).resolve().parents[2] / "archive" / \
    "tebnet_symmetry_pointgroup_v155" / "ff_strain_all.csv"
HEAD_FEATURES = ["bias", "e_min_100", "e_min100_sq", "n_heavy_10"]

def load_head_params(path: Path | None = None) -> dict:
    p = path or HEAD_PARAMS
    params = json.loads(p.read_text())
    missing = [k for k in HEAD_FEATURES if k not in params["w"]]
    if missing:
        raise KeyError(f"strain head params missing {missing}")
    return params

def strain_energy(smiles: str, n_conf: int = 25, max_iters: int = 2000) -> tuple[float, float] | None:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    mh = embed_mol_robust(m)
    if mh is None:
        return None
    if AllChem.MMFFHasAllMoleculeParams(mh):
        res = AllChem.MMFFOptimizeMoleculeConfs(mh, numThreads=1, maxIters=max_iters)
    elif AllChem.UFFHasAllMoleculeParams(mh):
        res = AllChem.UFFOptimizeMoleculeConfs(mh, numThreads=1, maxIters=max_iters)
    else:
        return None
    e = np.array([x[1] for x in res], dtype=np.float64)
    e[~np.isfinite(e)] = np.inf
    if not np.isfinite(e).any():
        return None
    return float(e.min()), float(e[e < np.inf].std())

def strain_energies(smiles_list, cache_path: Path | None = STRAIN_CACHE) -> np.ndarray:
    smiles_list = [str(s).strip() for s in smiles_list]
    emap: dict[str, float] = {}
    if cache_path is not None and Path(cache_path).exists():
        old = pd.read_csv(cache_path).drop_duplicates("smiles")
        emap = dict(zip(old["smiles"], old["e_min"]))
    todo = sorted({s for s in smiles_list if not np.isfinite(emap.get(s, np.nan))})
    if todo and cache_path is not None:
        rows = []
        for s in todo:
            r = strain_energy(s)
            if r is not None:
                emap[s] = r[0]
                rows.append({"smiles": s, "e_min": r[0], "e_std": r[1]})
        if rows:
            old = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) \
                .drop_duplicates("smiles")
            old.to_csv(cache_path, index=False)
    return np.array([emap.get(s, np.nan) for s in smiles_list], dtype=np.float64)

def head_design(e_min: np.ndarray, n_heavy: np.ndarray) -> np.ndarray:
    e = np.nan_to_num(np.asarray(e_min, dtype=np.float64) / 100.0)
    nh = np.asarray(n_heavy, dtype=np.float64) / 10.0
    return np.column_stack([np.ones(len(e)), e, e ** 2, nh])

def fit_strain_head(e_min, n_heavy, y_residual, lam: float = 1e-6) -> dict:
    A = head_design(e_min, n_heavy)
    y = np.asarray(y_residual, dtype=np.float64)
    ok = np.isfinite(A).all(1) & np.isfinite(y)
    w = np.linalg.solve(A[ok].T @ A[ok] + lam * int(ok.sum()) * np.eye(A.shape[1]),
                        A[ok].T @ y[ok])
    resid = y[ok] - A[ok] @ w
    return {
        "w": {k: float(v) for k, v in zip(HEAD_FEATURES, w)},
        "n_fit": int(ok.sum()),
        "resid_std": float(resid.std()),
        "corr_e_min": float(np.corrcoef(e_min[ok], y[ok])[0, 1]),
    }

def ring_frame(x_physic_row: np.ndarray, idx: dict[str, int]) -> tuple[int, ...]:
    counts = [int(x_physic_row[idx[f"ring{k}"]]) for k in (3, 4, 5, 6)]
    counts.append(int(x_physic_row[idx["ring7p"]]))
    return tuple(sorted(c for c in counts if c > 0))

class StrainHead:

    def __init__(self, model, train_frames: list[tuple[int, ...]] | None = None,
                 params_path: Path | None = None):
        from tebnet.data.featurizer import V15_NAMES
        self.model = model.eval()
        self.idx = {n: i for i, n in enumerate(V15_NAMES)}
        self.params = load_head_params(params_path)
        self.w = np.array([self.params["w"][k] for k in HEAD_FEATURES])
        if train_frames is None:
            train_frames = self._train_frames_from_checkpoint()
        self.frame_counts = Counter(train_frames)

    def _train_frames_from_checkpoint(self) -> list[tuple[int, ...]]:
        rd = getattr(self.model, "source_run_dir", None)
        cache = Path(__file__).resolve().parents[2] / "archive" / \
            "tebnet_symmetry_pointgroup" / "deeptherm_data.physics_v15.csv"
        from tebnet.data.featurizer import V15_NAMES
        from tebnet.data.splits import deeptherm_split
        dt = pd.read_csv(cache.with_name("deeptherm_data.csv"))
        cc = pd.read_csv(cache)
        cc = cc[cc["features_version"].astype(str) == "v15.5"].set_index("smiles")
        X = cc.loc[dt["smiles"], V15_NAMES].to_numpy(np.float64)
        tr, _, _ = deeptherm_split(list(dt["smiles"]), "random", (0.81, 0.09, 0.1), seed=0)
        return [ring_frame(X[i], self.idx) for i in np.asarray(tr)]

    def x_physic_for(self, smiles_list, physics_cache: Path | None = None) -> np.ndarray:
        from tebnet.data.featurizer import V15_NAMES, physics_cache_path
        if physics_cache is None:
            raise ValueError("physics_cache (a *.physics_v15.csv) is required")
        cc = pd.read_csv(physics_cache)
        cc = cc[cc["features_version"].astype(str) == "v15.5"].set_index("smiles")
        return cc.reindex([str(s).strip() for s in smiles_list])[V15_NAMES].to_numpy(np.float64)

    def predict_H(self, smiles_list, x_physic: np.ndarray, model_h_residual: np.ndarray | None = None) -> dict:
        J_TO_KCAL = 1.0 / 4184.0
        xd = torch.tensor(x_physic, dtype=torch.float64)
        prior = (xd.index_select(1, self.model.base_h_idx) @ self.model.base_h_w
                 + self.model.base_h_b).numpy() * J_TO_KCAL
        e_min = strain_energies(list(smiles_list))
        nh = x_physic[:, [self.idx[c] for c in
                          ("n_C", "n_N", "n_O", "n_F", "n_P", "n_S", "n_Cl",
                           "n_Br", "n_I", "n_other")]].sum(1)
        head_corr = head_design(e_min, nh) @ self.w
        head_corr[~np.isfinite(e_min)] = 0.0
        frames = [ring_frame(x_physic[i], self.idx) for i in range(len(x_physic))]
        in_train = np.array([self.frame_counts.get(f, 0) > 0 for f in frames])
        if model_h_residual is None:
            total = prior + head_corr
        else:
            total = np.where(in_train, np.asarray(model_h_residual, dtype=np.float64),
                             prior + head_corr)
        return {
            "H_total": total,
            "prior": prior,
            "strain_corr": head_corr,
            "e_min": e_min,
            "frame_in_train": in_train,
        }

def build_train_frames(pool_csv: Path, physics_csv: Path, split_seed: int = 0) -> list[tuple[int, ...]]:
    from tebnet.data.featurizer import V15_NAMES
    from tebnet.data.splits import deeptherm_split
    idx = {n: i for i, n in enumerate(V15_NAMES)}
    dt = pd.read_csv(pool_csv)
    cc = pd.read_csv(physics_csv)
    cc = cc[cc["features_version"].astype(str) == "v15.5"].set_index("smiles")
    X = cc.loc[dt["smiles"], V15_NAMES].to_numpy(np.float64)
    tr, _, _ = deeptherm_split(list(dt["smiles"]), "random", (0.81, 0.09, 0.1), seed=split_seed)
    return [ring_frame(X[i], idx) for i in np.asarray(tr)]
