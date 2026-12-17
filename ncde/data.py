"""CharacterTrajectories UCI MATLAB or UEA .ts loader; reproducible disjoint splits.

Every transformation (including normalisation) is learnt using MODEL-TRAIN only.
The UCI MATLAB archive is not the UEA official split.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split


@dataclass
class Dataset:
    train: list[np.ndarray]
    y_train: np.ndarray
    val: list[np.ndarray]
    y_val: np.ndarray
    cal: list[np.ndarray]
    y_cal: np.ndarray
    test: list[np.ndarray]
    y_test: np.ndarray
    labels: list[str]
    norm_mean: list[float]
    norm_std: list[float]
    split_kind: str


def _read_ts(payload: bytes, channels: int = 3):
    xs, labels = [], []
    started = False
    for raw in payload.decode("utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if not started:
            if line.lower() == "@data":
                started = True
            continue
        fields = line.split(":")
        if len(fields) < 3:
            raise ValueError("Malformed CharacterTrajectories .ts line")
        values = [
            np.fromstring(fields[k].replace("?", "nan"), sep=",", dtype=np.float32)
            for k in range(channels)
        ]
        if min(map(len, values)) < 8:
            raise ValueError("Empty or too-short channel")
        n = min(map(len, values))
        x = np.column_stack([v[:n] for v in values])
        if not np.isfinite(x).all():
            for col in range(channels):
                good = np.flatnonzero(np.isfinite(x[:, col]))
                if len(good) < 2:
                    raise ValueError("Too many missing values")
                x[:, col] = np.interp(np.arange(n), good, x[good, col])
        xs.append(x.astype(np.float32))
        labels.append(fields[-1].strip())
    return xs, labels


def read_zip(path: Path, channels: int = 3):
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset ZIP not found: {path}. Put CharacterTrajectories.zip in data/."
        )
    with ZipFile(path) as z:
        names = z.namelist()
        matlab = next((n for n in names if Path(n).name.lower() == "mixoutall_shifted.mat"), None)
        if matlab:
            d = loadmat(BytesIO(z.read(matlab)))
            raw = d["mixout"].reshape(-1)
            meta = d["consts"][0, 0]
            lab_idx = np.asarray(meta["charlabels"]).reshape(-1).astype(int)
            letters = [str(v.reshape(-1)[0]) for v in meta["key"].reshape(-1)]
            paths = []
            lab = []
            for seq, label in zip(raw, lab_idx):
                seq = np.asarray(seq)
                ok = np.flatnonzero(np.any(np.abs(seq) > 1e-12, axis=0))
                if len(ok) < 8:
                    raise ValueError("Too-short MATLAB record")
                path = seq[:channels, ok[0] : ok[-1] + 1].T.astype(np.float32)
                if not np.isfinite(path).all():
                    raise ValueError("Invalid numeric record")
                paths.append(path)
                lab.append(letters[label - 1])
            ids = np.arange(len(paths))
            ni = 1422 if len(ids) == 2858 else int(len(ids) * 0.5)
            itr, ite = train_test_split(ids, train_size=ni, stratify=lab, random_state=20261105)
            return (
                [paths[i] for i in itr],
                [lab[i] for i in itr],
                [paths[i] for i in ite],
                [lab[i] for i in ite],
                "UCI_MATLAB_fixed_stratified_NOT_UEA_official",
            )
        files = [n for n in names if n.lower().endswith(".ts")]

        def retrieve(split):
            want = f"charactertrajectories_{split}.ts"
            source = next((n for n in files if Path(n).name.lower() == want), None)
            if source is None:
                raise ValueError(
                    f"ZIP has neither UCI .mat nor official UEA .ts files. Contents: {names[:20]}"
                )
            return _read_ts(z.read(source), channels=channels)

        tr, ytr = retrieve("train")
        te, yte = retrieve("test")
        return tr, ytr, te, yte, "UEA_TRAIN_TEST_official"


def make_position(path: np.ndarray) -> np.ndarray:
    y = np.zeros_like(path, dtype=np.float64)
    y[1:] = np.cumsum(0.5 * (path[1:] + path[:-1]) / (len(path) - 1), axis=0)
    return y.astype(np.float32)


def load_data(data_zip: Path, seed: int, driver: str = "velocity", channels: int = 3) -> Dataset:
    train_raw, ytr, test_raw, yte, kind = read_zip(data_zip, channels=channels)
    if driver == "position":
        if channels != 2:
            raise ValueError("position driver only supported for d=2; use velocity for d=3")
        train_raw = [make_position(x) for x in train_raw]
        test_raw = [make_position(x) for x in test_raw]
    elif driver != "velocity":
        raise ValueError(driver)
    labels = sorted(set(ytr))
    enc = {v: i for i, v in enumerate(labels)}
    ytr = np.array([enc[a] for a in ytr], dtype=np.int64)
    yte = np.array([enc[a] for a in yte], dtype=np.int64)
    n = np.arange(len(train_raw))
    rest, cal = train_test_split(n, test_size=0.20, stratify=ytr, random_state=seed + 101)
    train, val = train_test_split(rest, test_size=0.15, stratify=ytr[rest], random_state=seed + 102)
    pooled = np.concatenate([train_raw[j] for j in train]).astype(np.float64)
    mean = pooled.mean(0)
    std = np.maximum(pooled.std(0), 1e-6)
    norm = lambda ids, xs: [((xs[int(i)] - mean) / std).astype(np.float32) for i in ids]
    return Dataset(
        norm(train, train_raw),
        ytr[train],
        norm(val, train_raw),
        ytr[val],
        norm(cal, train_raw),
        ytr[cal],
        norm(np.arange(len(test_raw)), test_raw),
        yte,
        labels,
        mean.tolist(),
        std.tolist(),
        kind,
    )


def init_indices(n: int, k: int, regime: str, seed: int) -> np.ndarray:
    k = min(k, n)
    if regime == "uniform":
        ix = np.unique(np.rint(np.linspace(0, n - 1, k)).astype(int))
        if len(ix) < k:
            remaining = np.setdiff1d(np.arange(n), ix)
            ix = np.sort(np.concatenate([ix, remaining[: k - len(ix)]]))
        return ix
    if regime == "irregular":
        rng = np.random.default_rng(seed)
        return np.r_[
            0, np.sort(rng.choice(np.arange(1, n - 1), size=k - 2, replace=False)), n - 1
        ].astype(int)
    raise ValueError(regime)


def dense_slope(path: np.ndarray, left: int = 0, right: int | None = None) -> float:
    if right is None:
        right = len(path) - 1
    if right <= left:
        return 0.0
    return float(
        np.linalg.norm(np.diff(path[left : right + 1], axis=0), axis=1).max() * (len(path) - 1)
    )


def observed_slopes(x_obs: np.ndarray, idx: np.ndarray, n: int) -> np.ndarray:
    return np.linalg.norm(np.diff(x_obs, axis=0), axis=1) * (n - 1) / np.diff(idx)


def synthetic(seed: int = 2026, channels: int = 3):
    rng = np.random.default_rng(seed)
    paths = []
    labels = []
    for i in range(100):
        n = int(rng.integers(42, 72))
        t = np.linspace(0, 1, n)
        lab = i % 4
        x = np.column_stack(
            [np.sin((lab + 1) * 2 * np.pi * t), np.cos((lab + 2) * 2 * np.pi * t)]
        ).astype(np.float32)
        if channels == 3:
            x = np.column_stack([x, 0.35 * np.sin(2 * np.pi * (lab + 3) * t + 1)]).astype(
                np.float32
            )
        x += rng.normal(0, 0.02, size=x.shape).astype(np.float32)
        paths.append(x)
        labels.append(str(lab))
    return paths, labels


def load_synthetic(seed: int = 2026, channels: int = 3, *, extra_cal=0):
    p, l = synthetic(seed, channels=channels)
    a, b = train_test_split(np.arange(len(p)), train_size=70, stratify=l, random_state=seed)
    # Synthetic split for test only. Internal calibration is formed as usual.
    # no need to create ZIP: replicate load_data split logic
    rawtrain = [p[i] for i in a]
    rawtest = [p[i] for i in b]
    ytr = np.array([int(l[i]) for i in a])
    yte = np.array([int(l[i]) for i in b])
    ids = np.arange(len(a))
    rest, cal = train_test_split(ids, test_size=0.2, stratify=ytr, random_state=seed + 101)
    train, val = train_test_split(rest, test_size=0.2, stratify=ytr[rest], random_state=seed + 102)
    vals = np.concatenate([rawtrain[i] for i in train])
    mean = vals.mean(0)
    std = vals.std(0).clip(1e-6)
    norm = lambda idx, pp: [((pp[i] - mean) / std).astype(np.float32) for i in idx]
    if extra_cal:
        # Independent synthetic paths keep calibration separate in smoke tests.
        for batch in range((extra_cal + 99) // 100):
            paths, targets = synthetic(seed + 9000 + batch, channels)
            size = min(100, extra_cal - batch * 100)
            cal = np.r_[cal, np.arange(len(rawtrain), len(rawtrain) + size)]
            rawtrain.extend(paths[:size])
            ytr = np.r_[ytr, np.array(targets[:size], int)]
    return Dataset(
        norm(train, rawtrain),
        ytr[train],
        norm(val, rawtrain),
        ytr[val],
        norm(cal, rawtrain),
        ytr[cal],
        norm(np.arange(len(b)), rawtest),
        yte,
        [str(i) for i in range(4)],
        mean.tolist(),
        std.tolist(),
        "SYNTHETIC_SMOKE_ONLY",
    )
