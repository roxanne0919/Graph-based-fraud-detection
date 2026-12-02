"""Clean the raw Elliptic files and write the shared processed dataset + temporal split.

Usage (from repo root):
    python scripts/make_dataset.py --raw-dir data/raw/elliptic --out-dir data/processed

Outputs in --out-dir:
    nodes.parquet       one row per transaction: node_idx, txId, time_step, label, period, split, f0..fN
    edges.parquet       src, dst as node_idx (row positions), cleaned
    data_report.json    every check and count, so the team can see what was done
Also writes data/sample/ (a tiny subset, safe to commit) unless --sample-size 0.

Labels: 1 = illicit, 0 = licit, -1 = unknown (unknown is NEVER treated as licit).
Split (by time, never random): steps 1-24 train, 25-34 val, 35-49 test.
Scaling is deliberately NOT done here: fit scalers on training rows inside each model script.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_END, VAL_END = 24, 34
LABEL_MAP = {"1": 1, "2": 0, "unknown": -1}  # VERIFY against the dataset page


def load_raw(raw_dir: Path):
    feats = pd.read_csv(raw_dir / "elliptic_txs_features.csv", header=None)  # no header row
    classes = pd.read_csv(raw_dir / "elliptic_txs_classes.csv")
    edges = pd.read_csv(raw_dir / "elliptic_txs_edgelist.csv")
    n_feat = feats.shape[1] - 2
    feats.columns = ["txId", "time_step"] + [f"f{i}" for i in range(n_feat)]
    classes.columns = ["txId", "class"]
    edges.columns = ["txId1", "txId2"]
    feats["txId"] = feats["txId"].astype("int64")
    classes["txId"] = classes["txId"].astype("int64")
    return feats, classes, edges


def clean(feats, classes, edges):
    rep = {}

    # 1. Duplicate IDs: fail loudly, silently dropping would hide a real problem
    dup = int(feats["txId"].duplicated().sum())
    rep["duplicate_tx_ids"] = dup
    if dup:
        raise ValueError(f"{dup} duplicate txIds in features file")

    # 2. Missing values in features
    feat_cols = [c for c in feats.columns if c.startswith("f")]
    n_null = int(feats[feat_cols].isna().sum().sum())
    rep["null_feature_cells"] = n_null
    if n_null:
        raise ValueError(f"{n_null} missing feature values; decide how to handle before continuing")

    # 3. Time steps
    steps = feats["time_step"].astype(int)
    rep["time_step_min"], rep["time_step_max"] = int(steps.min()), int(steps.max())
    feats["time_step"] = steps

    # 4. Labels: map, never default unknown to licit
    classes["class"] = classes["class"].astype(str)
    bad = sorted(set(classes["class"]) - set(LABEL_MAP))
    if bad:
        raise ValueError(f"Unexpected class values: {bad}")
    classes["label"] = classes["class"].map(LABEL_MAP)
    df = feats.merge(classes[["txId", "label"]], on="txId", how="left")
    rep["nodes_missing_from_classes_file"] = int(df["label"].isna().sum())
    df["label"] = df["label"].fillna(-1).astype(int)

    counts = df["label"].value_counts().to_dict()
    n_illicit, n_licit, n_unknown = (int(counts.get(k, 0)) for k in (1, 0, -1))
    rep["label_counts"] = {"illicit": n_illicit, "licit": n_licit, "unknown": n_unknown}
    print(f"labels: illicit={n_illicit} licit={n_licit} unknown={n_unknown}  (compare with the dataset page)")
    if n_illicit >= n_licit:
        raise ValueError("More illicit than licit: the label mapping is probably flipped.")

    # 5. Node index = row position (graph libraries need 0..N-1)
    df = df.reset_index(drop=True)
    df["node_idx"] = np.arange(len(df))
    idx = pd.Series(df["node_idx"].to_numpy(), index=df["txId"].to_numpy())

    # 6. Edges: map to indices, drop dangling edges, self-loops and duplicates
    e = pd.DataFrame({"src": edges["txId1"].map(idx), "dst": edges["txId2"].map(idx)})
    n0 = len(e)
    e = e.dropna()
    rep["edges_total"] = int(n0)
    rep["edges_dropped_unknown_id"] = int(n0 - len(e))
    e = e.astype(np.int64)
    loops = int((e["src"] == e["dst"]).sum())
    e = e[e["src"] != e["dst"]]
    rep["edges_dropped_self_loop"] = loops
    dups = int(e.duplicated().sum())
    e = e.drop_duplicates()
    rep["edges_dropped_duplicate"] = dups
    rep["edges_kept"] = int(len(e))

    # 7. Do edges cross time steps? (decides how safe a time split is for the graph)
    t = df["time_step"].to_numpy()
    cross = int((t[e["src"].to_numpy()] != t[e["dst"].to_numpy()]).sum())
    rep["edges_crossing_time_steps"] = cross
    print(f"edges crossing time steps: {cross} of {len(e)}")

    # 8. Temporal split
    df["period"] = np.where(df["time_step"] <= TRAIN_END, "train",
                    np.where(df["time_step"] <= VAL_END, "val", "test"))
    df["split"] = np.where(df["label"] == -1, "unlabelled", df["period"])

    meta = ["node_idx", "txId", "time_step", "label", "period", "split"]
    df = df[meta + feat_cols]

    rep["split_counts"] = {}
    for s in ("train", "val", "test"):
        sub = df[df["split"] == s]
        n_ill = int((sub["label"] == 1).sum())
        rep["split_counts"][s] = {
            "labelled": int(len(sub)),
            "illicit": n_ill,
            "illicit_rate": round(n_ill / max(len(sub), 1), 4),
        }
    print(json.dumps(rep["split_counts"], indent=2))
    return df, e.reset_index(drop=True), rep


def make_sample(df, e, n, seed=42):
    """Tiny committed subset (random nodes from the first 3 time steps) for tests and demos."""
    rng = np.random.default_rng(seed)
    pool = df[df["time_step"] <= 3]
    keep = rng.choice(pool["node_idx"].to_numpy(), size=min(n, len(pool)), replace=False)
    keep_set = set(keep.tolist())
    sdf = df[df["node_idx"].isin(keep_set)].copy()
    remap = {old: new for new, old in enumerate(sdf["node_idx"])}
    se = e[e["src"].isin(keep_set) & e["dst"].isin(keep_set)].copy()
    se["src"], se["dst"] = se["src"].map(remap), se["dst"].map(remap)
    sdf["node_idx"] = sdf["node_idx"].map(remap)
    return sdf.reset_index(drop=True), se.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw/elliptic")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--sample-dir", default="data/sample")
    ap.add_argument("--sample-size", type=int, default=500)
    args = ap.parse_args()

    feats, classes, edges = load_raw(Path(args.raw_dir))
    df, e, rep = clean(feats, classes, edges)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "nodes.parquet", index=False)
    e.to_parquet(out / "edges.parquet", index=False)
    (out / "data_report.json").write_text(json.dumps(rep, indent=2))
    print(f"wrote {out}/nodes.parquet, edges.parquet, data_report.json")

    if args.sample_size > 0:
        sdf, se = make_sample(df, e, args.sample_size)
        sd = Path(args.sample_dir)
        sd.mkdir(parents=True, exist_ok=True)
        sdf.to_parquet(sd / "nodes_sample.parquet", index=False)
        se.to_parquet(sd / "edges_sample.parquet", index=False)
        print(f"wrote sample ({len(sdf)} nodes, {len(se)} edges) to {sd}/")


if __name__ == "__main__":
    main()
