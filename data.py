"""
data.py – Dataset loaders and stratified splits for the
Accuracy-Budgeted Calibration framework.

Supported datasets: HIGGS, Covertype (binarised 1-vs-2), EPSILON.
"""

from __future__ import annotations

import argparse
import pathlib
import bz2
from typing import Dict, Tuple

import numpy as np
from sklearn.datasets import load_svmlight_file
from sklearn.model_selection import train_test_split

DATA_DIR = pathlib.Path(__file__).resolve().parent / "datasets"
COVERTYPE_OPENML_ID = 150


# ──────────────────────────── helpers ─────────────────────────────

def _ensure_dir(path: pathlib.Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _is_binary01(y: np.ndarray) -> bool:
    vals = np.unique(y.astype(np.int32, copy=False))
    return vals.size == 2 and int(vals[0]) == 0 and int(vals[1]) == 1


def _to_int_labels(targets: np.ndarray) -> np.ndarray:
    arr = np.asarray(targets)
    if arr.dtype.kind in {"i", "u"}:
        return arr.astype(np.int32, copy=False)
    try:
        return arr.astype(np.int32)
    except (TypeError, ValueError):
        return np.array([int(float(v)) for v in arr], dtype=np.int32)


def stratified_split(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 42,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Return train (80%), val (10%), test (10%) with stratification."""
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.50, random_state=seed, stratify=y_rest,
    )
    return {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }


# ──────────────────────────── HIGGS ──────────────────────────────

def load_higgs(seed: int = 42) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Fetch HIGGS from OpenML (ID 23512) and return stratified splits."""
    cache = DATA_DIR / "higgs"
    _ensure_dir(cache)
    npz = cache / "higgs.npz"

    if npz.exists():
        data = np.load(npz)
        X, y = data["X"], data["y"]
    else:
        import openml

        print("[data] Downloading HIGGS from OpenML …")
        dataset = openml.datasets.get_dataset(23512)
        df, targets, _, _ = dataset.get_data(
            dataset_format="dataframe", target=dataset.default_target_attribute,
        )
        X = df.values.astype(np.float32)
        y = targets.values.astype(np.int32)
        np.savez_compressed(str(npz), X=X, y=y)
        print(f"[data] HIGGS saved to {npz}  ({X.shape[0]} samples, {X.shape[1]} features)")

    return stratified_split(X, y, seed=seed)


# ──────────────────────── Covertype ──────────────────────────────

def load_covertype(seed: int = 42) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Fetch Covertype from OpenML and return binary class 1-vs-2 splits."""
    cache = DATA_DIR / "covertype"
    _ensure_dir(cache)
    npz = cache / "covertype.npz"

    if npz.exists():
        data = np.load(npz)
        X, y = data["X"], data["y"]
        if not _is_binary01(y):
            print("[data] Cached Covertype labels are invalid; rebuilding cache.")
            X = y = None
    else:
        X = y = None

    if X is None or y is None:
        import openml

        print("[data] Downloading Covertype from OpenML …")
        dataset = openml.datasets.get_dataset(COVERTYPE_OPENML_ID)
        df, targets, _, _ = dataset.get_data(
            dataset_format="dataframe", target=dataset.default_target_attribute,
        )
        X_full = df.values.astype(np.float32)
        y_full = _to_int_labels(targets.values if hasattr(targets, "values") else targets)

        classes = set(np.unique(y_full).tolist())
        if classes <= {0, 1}:
            # Some OpenML variants are already binary.
            X = X_full
            y = y_full.astype(np.int32, copy=False)
        else:
            # Canonical protocol: keep classes 1 and 2 only.
            mask = np.isin(y_full, [1, 2])
            X = X_full[mask]
            y = (y_full[mask] == 2).astype(np.int32)

        if not _is_binary01(y):
            raise RuntimeError(
                "Covertype preprocessing failed to produce binary labels {0,1}. "
                f"Observed labels: {np.unique(y)}",
            )
        np.savez_compressed(str(npz), X=X, y=y)
        print(f"[data] Covertype saved to {npz}  ({X.shape[0]} samples)")

    return stratified_split(X, y, seed=seed)


# ──────────────────────── EPSILON ────────────────────────────────

EPSILON_TRAIN_URL = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/epsilon_normalized.bz2"
EPSILON_TEST_URL = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/epsilon_normalized.t.bz2"


def _download_file(url: str, dest: pathlib.Path) -> None:
    """Download *url* to *dest* using requests with a progress bar."""
    import requests
    from tqdm import tqdm

    resp = requests.get(url, stream=True, timeout=600)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(dest, "wb") as fout, tqdm(
        total=total, unit="B", unit_scale=True, desc=dest.name,
    ) as pbar:
        for chunk in resp.iter_content(chunk_size=1 << 20):
            fout.write(chunk)
            pbar.update(len(chunk))


def load_epsilon(seed: int = 42) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Download EPSILON from LIBSVM and return stratified splits.

    The original LIBSVM split (400k train / 100k test) is merged and
    re-split 80/10/10 with stratification for consistency.
    """
    cache = DATA_DIR / "epsilon"
    _ensure_dir(cache)
    npz = cache / "epsilon.npz"

    if npz.exists():
        data = np.load(npz)
        X, y = data["X"], data["y"]
    else:
        tr_bz2 = cache / "epsilon_normalized.bz2"
        te_bz2 = cache / "epsilon_normalized.t.bz2"

        if not tr_bz2.exists():
            print("[data] Downloading EPSILON train …")
            _download_file(EPSILON_TRAIN_URL, tr_bz2)
        if not te_bz2.exists():
            print("[data] Downloading EPSILON test …")
            _download_file(EPSILON_TEST_URL, te_bz2)

        print("[data] Decompressing & parsing EPSILON train …")
        with bz2.open(tr_bz2, "rb") as f:
            X_tr, y_tr = load_svmlight_file(f, n_features=2000)
        print("[data] Decompressing & parsing EPSILON test …")
        with bz2.open(te_bz2, "rb") as f:
            X_te, y_te = load_svmlight_file(f, n_features=2000)

        X = np.vstack([X_tr.toarray(), X_te.toarray()]).astype(np.float32)
        y_raw = np.concatenate([y_tr, y_te])
        # Labels are {-1, +1}; map to {0, 1}
        y = ((y_raw + 1) / 2).astype(np.int32)
        np.savez_compressed(str(npz), X=X, y=y)
        print(f"[data] EPSILON saved to {npz}  ({X.shape[0]} samples)")

    return stratified_split(X, y, seed=seed)


# ──────────────────────── dispatcher ─────────────────────────────

DATASET_LOADERS = {
    "HIGGS": load_higgs,
    "Covertype": load_covertype,
    "EPSILON": load_epsilon,
}


def load_dataset(
    name: str, seed: int = 42,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load and split a dataset by name (case-insensitive)."""
    key = {k.lower(): k for k in DATASET_LOADERS}.get(name.lower())
    if key is None:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {list(DATASET_LOADERS)}")
    return DATASET_LOADERS[key](seed=seed)


# ──────────────────────── CLI ────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Download / prepare datasets.")
    parser.add_argument(
        "--download_all", action="store_true",
        help="Download and cache every supported dataset.",
    )
    parser.add_argument(
        "--dataset", type=str, default=None,
        help="Download a single dataset by name.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.download_all:
        for name in DATASET_LOADERS:
            print(f"\n{'='*60}\n  {name}\n{'='*60}")
            splits = load_dataset(name, seed=args.seed)
            for split_name, (X, y) in splits.items():
                print(f"  {split_name:>5s}: X {X.shape}, y {y.shape}  (pos-rate {y.mean():.3f})")
    elif args.dataset:
        splits = load_dataset(args.dataset, seed=args.seed)
        for split_name, (X, y) in splits.items():
            print(f"  {split_name:>5s}: X {X.shape}, y {y.shape}  (pos-rate {y.mean():.3f})")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
