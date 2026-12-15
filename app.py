import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).parent
FEATURES = [f"f{i}" for i in range(165)]
LABELS = {1: "illicit", 0: "licit", -1: "unknown"}
MODEL_NAMES = {
    "logistic_regression": "Logistic regression",
    "xgboost": "XGBoost",
    "graphsage": "GraphSAGE",
    "hybrid_graphsage_xgboost": "Hybrid (GraphSAGE + XGBoost)",
}

st.set_page_config(page_title="Transaction Risk Scoring", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_model():
    model = xgb.Booster()
    model.load_model(ROOT / "models" / "xgb.json")
    return model


@st.cache_data
def load_data():
    results = json.loads((ROOT / "reports" / "results.json").read_text())
    nodes = pd.read_parquet(ROOT / "processed" / "nodes.parquet", filters=[("period", "==", "test")])
    edges = pd.read_parquet(ROOT / "processed" / "edges.parquet")
    rounds = results["xgboost"]["best_iteration"] + 1
    nodes["score"] = load_model().predict(xgb.DMatrix(nodes[FEATURES].to_numpy()), iteration_range=(0, rounds))
    return results, nodes, edges


model = load_model()
results, nodes, edges = load_data()
rounds = results["xgboost"]["best_iteration"] + 1
threshold = results["xgboost"]["threshold"]

st.title("🛡️ Transaction Risk-Scoring Service")
st.caption(f"XGBoost model · flag threshold {threshold:.3f} · test period: time steps 35–49")
tab_replay, tab_inv, tab_perf = st.tabs(["📡 Replay", "🔍 Investigate a transaction", "📊 Model performance"])

with tab_replay:
    step = st.slider("Time step", 35, 49, 35)
    batch = nodes[nodes.time_step == step]
    flagged = batch[batch.score >= threshold].sort_values("score", ascending=False)
    labelled = batch[batch.label >= 0]
    caught = int(((labelled.score >= threshold) & (labelled.label == 1)).sum())
    n_flagged = int((labelled.score >= threshold).sum())
    n_illicit = int((labelled.label == 1).sum())

    c = st.columns(4)
    c[0].metric("Transactions", f"{len(batch):,}")
    c[1].metric("Flagged", f"{len(flagged):,}")
    c[2].metric("Precision", f"{caught / n_flagged:.0%}" if n_flagged else "–")
    c[3].metric("Recall", f"{caught / n_illicit:.0%}" if n_illicit else "–")

    st.dataframe(
        flagged[["txId", "score", "label"]].assign(label=flagged.label.map(LABELS)),
        hide_index=True,
        use_container_width=True,
        column_config={
            "txId": st.column_config.NumberColumn("txId", format="%d"),
            "score": st.column_config.ProgressColumn("risk score", min_value=0, max_value=1, format="%.3f"),
        },
    )

with tab_inv:
    tx_text = st.text_input("Transaction ID", placeholder=f"e.g. {int(flagged.txId.iloc[0]) if len(flagged) else 97068677}")
    match = nodes[nodes.txId == int(tx_text)] if tx_text.strip().isdigit() else nodes.iloc[0:0]

    if not tx_text:
        st.info("Enter a transaction ID from time steps 35–49, for example one from the Replay tab.")
    elif match.empty:
        st.error("That transaction ID is not in the test period (time steps 35–49).")
    else:
        row = match.iloc[0]
        c = st.columns(4)
        c[0].metric("Risk score", f"{row.score:.3f}")
        c[1].metric("Decision", "🚩 FLAG" if row.score >= threshold else "✅ pass")
        c[2].metric("True label", LABELS[int(row.label)])
        c[3].metric("Time step", int(row.time_step))

        left, right = st.columns(2)
        with left:
            contrib = model.predict(xgb.DMatrix(match[FEATURES].to_numpy()), pred_contribs=True,
                                    iteration_range=(0, rounds))[0][:-1]
            reasons = pd.DataFrame({"feature": FEATURES, "impact": contrib})
            reasons = reasons.reindex(reasons.impact.abs().sort_values(ascending=False).index).head(10)
            reasons["direction"] = np.where(reasons.impact > 0, "raises risk", "lowers risk")
            st.altair_chart(alt.Chart(reasons).mark_bar().encode(
                x=alt.X("impact:Q", title="contribution to score (SHAP)"),
                y=alt.Y("feature:N", sort=None, title=None),
                color=alt.Color("direction:N", title=None, legend=alt.Legend(orient="bottom"),
                                scale=alt.Scale(domain=["raises risk", "lowers risk"], range=["#d62728", "#2ca02c"])),
            ), use_container_width=True)

        with right:
            links = edges[(edges.src == row.node_idx) | (edges.dst == row.node_idx)]
            neighbours = nodes[nodes.node_idx.isin(set(links.src) | set(links.dst) | {row.node_idx})]
            dot = ['digraph { rankdir=LR; node [shape=circle, style=filled, label="", width=0.4];']
            for n in neighbours.itertuples():
                fill = "#d62728" if n.score >= threshold else "#9ecae1"
                outline = "black" if n.label == 1 else "white"
                dot.append(f'{n.node_idx} [fillcolor="{fill}", color="{outline}", penwidth=2, '
                           f'tooltip="tx {n.txId} | score {n.score:.3f} | {LABELS[n.label]}"];')
            dot += [f"{a} -> {b};" for a, b in links[["src", "dst"]].itertuples(index=False)]
            dot.append(f"{row.node_idx} [width=0.7, penwidth=4];")
            st.graphviz_chart("\n".join(dot) + "}")
            st.caption("Direct connections · red = flagged · blue = not flagged · "
                       "black outline = known illicit · larger node = this transaction")

with tab_perf:
    table = pd.DataFrame([{
        "Model": MODEL_NAMES.get(key, key),
        "PR-AUC": r["pr_auc"],
        "Recall @ 1% FPR": r["recall_at_1pct_fpr"],
        "Illicit precision": r["illicit_precision"],
        "Illicit recall": r["illicit_recall"],
        "Illicit F1": r["illicit_f1"],
    } for key, r in results.items()])
    st.dataframe(table.style.format(precision=3), hide_index=True, use_container_width=True)

    by_step = pd.DataFrame([{"Model": MODEL_NAMES.get(key, key), "time step": int(t), "illicit F1": f1}
                            for key, r in results.items() for t, f1 in r["f1_by_time_step"].items()])
    st.altair_chart(alt.Chart(by_step).mark_line(point=True).encode(
        x="time step:O",
        y=alt.Y("illicit F1:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Model:N", legend=alt.Legend(orient="bottom", title=None, labelLimit=250),
                        scale=alt.Scale(domain=list(MODEL_NAMES.values()),
                                        range=["#9e9e9e", "#1f77b4", "#ff7f0e", "#2ca02c"])),
    ), use_container_width=True)