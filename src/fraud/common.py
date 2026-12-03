"""Shared data loading, metrics and XGBoost helper for the Elliptic experiments."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)

SEED = 42
TRAIN_END = 24  # time steps 1..24  -> train
VAL_END = 34    # time steps 25..34 -> validation, 35..49 -> test
REPORT_DIR = Path("reports")
MODEL_DIR = Path("models")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


@dataclass
class EllipticData:
    X: np.ndarray           # (N, F) features for ALL nodes, labelled or not
    y: np.ndarray           # (N,) 1 = illicit, 0 = licit, -1 = unknown
    time: np.ndarray        # (N,) time step 1..49
    edge_index: np.ndarray  # (2, E) row indices into X
    train: np.ndarray       # boolean masks, LABELLED nodes only
    val: np.ndarray
    test: np.ndarray


def load_elliptic(data_dir: str = "data/raw/elliptic") -> EllipticData:
    """Load the raw Elliptic CSVs. If Member 1 ships a processed format,
    replace only this function; everything else stays the same."""
    d = Path(data_dir)
    feats = pd.read_csv(d / "elliptic_txs_features.csv", header=None)  # no header row
    classes = pd.read_csv(d / "elliptic_txs_classes.csv")
    edges = pd.read_csv(d / "elliptic_txs_edgelist.csv")

    tx_ids = feats.iloc[:, 0].to_numpy()
    time = feats.iloc[:, 1].to_numpy().astype(int)
    X = feats.iloc[:, 2:].to_numpy(dtype=np.float32)

    # VERIFY against the dataset page: class "1" = illicit, "2" = licit.
    label_map = {"1": 1, "2": 0, "unknown": -1}
    cls = classes.set_index("txId")["class"].astype(str).map(label_map)
    y = cls.reindex(tx_ids).fillna(-1).astype(int).to_numpy()

    idx = pd.Series(np.arange(len(tx_ids)), index=tx_ids)
    src = edges.iloc[:, 0].map(idx)
    dst = edges.iloc[:, 1].map(idx)
    keep = src.notna() & dst.notna()
    edge_index = np.vstack(
        [src[keep].to_numpy(dtype=np.int64), dst[keep].to_numpy(dtype=np.int64)]
    )

    labelled = y != -1
    train = labelled & (time <= TRAIN_END)
    val = labelled & (time > TRAIN_END) & (time <= VAL_END)
    test = labelled & (time > VAL_END)

    print(f"nodes={len(y)} edges={edge_index.shape[1]} features={X.shape[1]}")
    for name, m in [("train", train), ("val", val), ("test", test)]:
        print(f"  {name}: {int(m.sum())} labelled, {int((y[m] == 1).sum())} illicit")
    return EllipticData(X, y, time, edge_index, train, val, test)


def load_processed(processed_dir: str = "data/processed") -> EllipticData:
    """Load the cleaned files written by scripts/make_dataset.py (same split, same format as load_elliptic)."""
    d = Path(processed_dir)
    nodes = pd.read_parquet(d / "nodes.parquet").sort_values("node_idx")
    edges = pd.read_parquet(d / "edges.parquet")
    feat_cols = [c for c in nodes.columns if c.startswith("f")]

    X = nodes[feat_cols].to_numpy(dtype=np.float32)
    y = nodes["label"].to_numpy()
    time = nodes["time_step"].to_numpy()
    edge_index = np.vstack([edges["src"].to_numpy(dtype=np.int64), edges["dst"].to_numpy(dtype=np.int64)])
    split = nodes["split"].to_numpy()
    train, val, test = split == "train", split == "val", split == "test"

    print(f"nodes={len(y)} edges={edge_index.shape[1]} features={X.shape[1]}")
    for name, m in [("train", train), ("val", val), ("test", test)]:
        print(f"  {name}: {int(m.sum())} labelled, {int((y[m] == 1).sum())} illicit")
    return EllipticData(X, y, time, edge_index, train, val, test)


def fit_xgb(X_tr, y_tr, X_va, y_va, **overrides) -> xgb.XGBClassifier:
    """XGBoost with class weighting; early stopping on validation PR-AUC (xgboost >= 2.0)."""
    params = dict(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1)),
        eval_metric="aucpr",
        early_stopping_rounds=50,
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1,
    )
    params.update(overrides)
    model = xgb.XGBClassifier(**params)
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return model


def recall_at_fpr(y_true, scores, target_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(tpr[fpr <= target_fpr].max())


def best_f1_threshold(y_true, scores) -> float:
    p, r, t = precision_recall_curve(y_true, scores)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.argmax(f1))])


def evaluate(y_true, scores, threshold: float) -> dict:
    pred = (scores >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "recall_at_1pct_fpr": recall_at_fpr(y_true, scores, 0.01),
        "illicit_precision": float(precision_score(y_true, pred, zero_division=0)),
        "illicit_recall": float(recall_score(y_true, pred, zero_division=0)),
        "illicit_f1": float(f1_score(y_true, pred, zero_division=0)),
        "false_alarm_rate": float(pred[y_true == 0].mean()),
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "n_illicit": int(y_true.sum()),
    }


def per_step_f1(y_true, scores, time, threshold: float) -> dict:
    """Illicit-class F1 for each test time step (skips steps with no illicit rows)."""
    out = {}
    for step in np.unique(time):
        m = time == step
        if y_true[m].sum() == 0:
            continue
        pred = (scores[m] >= threshold).astype(int)
        out[int(step)] = float(f1_score(y_true[m], pred, zero_division=0))
    return out


def report(name: str, d: EllipticData, val_scores, test_scores, extra: dict | None = None) -> dict:
    """Pick the threshold on validation, score the test set once, append to reports/results.json."""
    yv, yt = d.y[d.val], d.y[d.test]
    thr = best_f1_threshold(yv, val_scores)
    res = evaluate(yt, test_scores, thr)
    res["val_pr_auc"] = float(average_precision_score(yv, val_scores))
    res["f1_by_time_step"] = per_step_f1(yt, test_scores, d.time[d.test], thr)
    if extra:
        res.update(extra)

    REPORT_DIR.mkdir(exist_ok=True)
    path = REPORT_DIR / "results.json"
    allres = json.loads(path.read_text()) if path.exists() else {}
    allres[name] = res
    path.write_text(json.dumps(allres, indent=2))

    print(
        f"[{name}] test PR-AUC={res['pr_auc']:.3f} "
        f"recall@1%FPR={res['recall_at_1pct_fpr']:.3f} "
        f"F1={res['illicit_f1']:.3f} (threshold {thr:.3f})"
    )
    return res
