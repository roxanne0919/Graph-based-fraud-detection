"""Train the logistic regression baseline and XGBoost on Elliptic.

Usage: python train_xgboost.py --data-dir data/raw/elliptic
"""
import argparse
import json

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import MODEL_DIR, fit_xgb, load_elliptic, load_processed, report, set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw/elliptic")
    ap.add_argument("--processed", default=None, help="folder from make_dataset.py (e.g. data/processed); if set, used instead of --data-dir")
    args = ap.parse_args()

    set_seed()
    d = load_processed(args.processed) if args.processed else load_elliptic(args.data_dir)
    X_tr, y_tr = d.X[d.train], d.y[d.train]
    X_va, y_va = d.X[d.val], d.y[d.val]
    X_te = d.X[d.test]

    # Baseline: logistic regression (scaler fit on TRAIN rows only)
    scaler = StandardScaler().fit(X_tr)
    lr = LogisticRegression(class_weight="balanced", max_iter=2000)
    lr.fit(scaler.transform(X_tr), y_tr)
    report(
        "logistic_regression",
        d,
        lr.predict_proba(scaler.transform(X_va))[:, 1],
        lr.predict_proba(scaler.transform(X_te))[:, 1],
    )

    # Core model: XGBoost
    model = fit_xgb(X_tr, y_tr, X_va, y_va)
    res = report(
        "xgboost",
        d,
        model.predict_proba(X_va)[:, 1],
        model.predict_proba(X_te)[:, 1],
        extra={"best_iteration": int(model.best_iteration)},
    )

    MODEL_DIR.mkdir(exist_ok=True)
    model.save_model(MODEL_DIR / "xgb.json")
    joblib.dump(scaler, MODEL_DIR / "scaler_lr.joblib")
    (MODEL_DIR / "xgb_threshold.json").write_text(json.dumps({"threshold": res["threshold"]}))
    print("saved models/xgb.json and models/xgb_threshold.json")


if __name__ == "__main__":
    main()
