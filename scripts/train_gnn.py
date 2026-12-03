"""Train GraphSAGE on Elliptic, and optionally the hybrid (GNN embeddings -> XGBoost).

Usage: python train_gnn.py --data-dir data/raw/elliptic --hybrid
Needs: torch and torch_geometric.
"""
import argparse
import copy
import json

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import SAGEConv

from common import MODEL_DIR, fit_xgb, load_elliptic, load_processed, report, set_seed


class GraphSAGE(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.out = nn.Linear(hidden, 2)
        self.dropout = dropout

    def embed(self, x, edge_index):
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, self.dropout, self.training)
        return F.relu(self.conv2(h, edge_index))

    def forward(self, x, edge_index):
        h = F.dropout(self.embed(x, edge_index), self.dropout, self.training)
        return self.out(h)


@torch.no_grad()
def predict_proba(model, x, edge_index) -> np.ndarray:
    model.eval()
    return F.softmax(model(x, edge_index), dim=1)[:, 1].cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw/elliptic")
    ap.add_argument("--processed", default=None, help="folder from make_dataset.py (e.g. data/processed); if set, used instead of --data-dir")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--patience", type=int, default=15, help="in units of 5 epochs")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = load_processed(args.processed) if args.processed else load_elliptic(args.data_dir)

    # Scale features (fit on TRAIN rows only), then build tensors for the whole graph
    scaler = StandardScaler().fit(d.X[d.train])
    x = torch.tensor(scaler.transform(d.X), dtype=torch.float32, device=device)
    ei = np.concatenate([d.edge_index, d.edge_index[::-1]], axis=1)  # make undirected
    ei = torch.tensor(ei, dtype=torch.long, device=device)
    y = torch.tensor(d.y, dtype=torch.long, device=device)

    train_idx = torch.tensor(np.where(d.train)[0], device=device)
    val_idx_np = np.where(d.val)[0]
    test_idx_np = np.where(d.test)[0]
    y_val = d.y[d.val]

    n_pos = int((d.y[d.train] == 1).sum())
    n_neg = int((d.y[d.train] == 0).sum())
    class_w = torch.tensor([1.0, n_neg / max(n_pos, 1)], device=device)

    model = GraphSAGE(x.shape[1], args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)

    best_ap, best_state, best_epoch, bad = -1.0, None, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(x, ei)
        # Loss uses labelled TRAIN nodes only; unknown nodes still pass messages
        loss = F.cross_entropy(out[train_idx], y[train_idx], weight=class_w)
        loss.backward()
        opt.step()

        if epoch % 5 == 0:
            val_ap = average_precision_score(y_val, predict_proba(model, x, ei)[val_idx_np])
            print(f"epoch {epoch:3d} loss {loss.item():.4f} val PR-AUC {val_ap:.4f}")
            if val_ap > best_ap:
                best_ap, best_epoch, bad = val_ap, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= args.patience:
                    print("early stopping")
                    break

    model.load_state_dict(best_state)
    probs = predict_proba(model, x, ei)
    report(
        "graphsage",
        d,
        probs[val_idx_np],
        probs[test_idx_np],
        extra={"best_epoch": best_epoch},
    )

    MODEL_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODEL_DIR / "graphsage.pt")
    joblib.dump(scaler, MODEL_DIR / "scaler_gnn.joblib")

    if args.hybrid:
        # Hybrid: raw features + GNN embeddings -> XGBoost.
        # Caution: train-node embeddings come from a model fit on train labels, so
        # they look cleaner than val/test embeddings. Compare against plain XGBoost
        # and report honestly if the gain is small.
        model.eval()
        with torch.no_grad():
            emb = model.embed(x, ei).cpu().numpy()
        X_h = np.hstack([d.X, emb])
        hyb = fit_xgb(X_h[d.train], d.y[d.train], X_h[d.val], d.y[d.val])
        res = report(
            "hybrid_graphsage_xgboost",
            d,
            hyb.predict_proba(X_h[d.val])[:, 1],
            hyb.predict_proba(X_h[d.test])[:, 1],
            extra={"best_iteration": int(hyb.best_iteration)},
        )
        hyb.save_model(MODEL_DIR / "hybrid_xgb.json")
        (MODEL_DIR / "hybrid_threshold.json").write_text(json.dumps({"threshold": res["threshold"]}))


if __name__ == "__main__":
    main()
