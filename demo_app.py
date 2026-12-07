"""Live demo: Privacy-Preserving FL for multi-tenant cloud. Run:  streamlit run demo_app.py"""
import time, numpy as np, pandas as pd, streamlit as st, tenseal as ts
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, f1_score
import logging; logging.getLogger("absl").setLevel(logging.ERROR)
import main as core                      # your main.py (functions + settings)

st.set_page_config(page_title="PPML for Multi-Tenant Cloud", layout="wide")
st.title("Privacy-Preserving ML for Multi-Tenant Cloud Systems")
st.caption("UCI Heart Disease | Federated Learning + Differential Privacy (DP-SGD) + Homomorphic Encryption (CKKS)")

# ---------------- sidebar ----------------
st.sidebar.header("Settings")
core.TENANTS = st.sidebar.slider("Tenants (clients)", 3, 8, 5)
core.ROUNDS = st.sidebar.slider("Federated rounds", 5, 30, 20)
core.SIGMA = st.sidebar.select_slider("DP noise multiplier σ (higher = more private)", [1.2, 2.0, 4.0, 8.0], value=4.0)
seed = st.sidebar.number_input("Random seed", 0, 99, 0)

@st.cache_resource
def ctxs(): return core.make_ctx()

def prepare(seed):
    X, y = core.load(); idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    tri, cal = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=seed)
    Xa, (Xc, Xt) = core.prep(X.iloc[tri], [X.iloc[cal], X.iloc[te]])
    ya, yc, yt = y[tri], y[cal], y[te]; d = Xa.shape[1]
    rng = np.random.default_rng(100 + seed); w0 = core.flat(core.init(d, rng))
    while True:
        parts = core.dirichlet_split(ya, core.TENANTS, rng)
        if min(map(len, parts)) >= 40: break
    shards = [(Xa[p], ya[p].astype(float)) for p in parts]
    return dict(shards=shards, d=d, w0=w0, Xc=Xc, yc=yc, Xt=Xt, yt=yt, ya=ya, Xa=Xa)

def evaluate(w, D):
    p = core.unflat(w, D["d"]); pc = core.fwd(p, D["Xc"])[1]; pt = core.fwd(p, D["Xt"])[1]
    fpr, tpr, th = roc_curve(D["yc"], pc); thr = th[np.argmax(tpr - fpr)]
    yh = (pt >= thr).astype(int); fp, tp, _ = roc_curve(D["yt"], pt)
    return dict(Accuracy=accuracy_score(D["yt"], yh), AUC=roc_auc_score(D["yt"], pt), F1=f1_score(D["yt"], yh)), (fp, tp)

def run_method(m, D):
    if m == "Centralized":
        t0 = time.perf_counter(); w = D["w0"].copy(); r = np.random.default_rng(seed)
        for _ in range(core.ROUNDS): w, _ = core.local_train(w, D["Xa"], D["ya"].astype(float), D["d"], r, False)
        return w, time.perf_counter() - t0, float("nan")
    return core.federated(m, D["shards"], D["d"], D["w0"], 7 + seed, ctxs())

tab1, tab2, tab3, tab4 = st.tabs(["1. Tenants & data", "2. Run & compare", "3. What the server sees", "4. Privacy vs accuracy"])

# ---------------- tab 1 ----------------
with tab1:
    D = prepare(seed)
    st.write("Each tenant keeps its own records. Only model weights ever leave a tenant. "
             "Tenants are deliberately **non-IID** (different class mix), like real organizations.")
    st.dataframe(pd.DataFrame({"Tenant": [f"T{i+1}" for i in range(core.TENANTS)],
                               "Records": [len(s[1]) for s in D["shards"]],
                               "% with heart disease": [round(100 * s[1].mean(), 1) for s in D["shards"]]}), hide_index=True)
    st.info(f"Test set (never used in training): {len(D['yt'])} records | features per record: {D['d']}")

# ---------------- tab 2 ----------------
with tab2:
    if st.button("Run FL, FL+DP and FL+DP+HE", type="primary"):
        rows, rocs = [], {}
        with st.spinner("Training tenants..."):
            for m in ["Centralized", "FL", "FL+DP", "FL+DP+HE"]:
                w, el, eps = run_method(m, D); met, rc = evaluate(w, D)
                rows.append({"Method": m, **{k: round(v, 3) for k, v in met.items()},
                             "Time (s)": round(el, 2), "ε (privacy budget)": None if np.isnan(eps) else round(eps, 1)}); rocs[m] = rc
        st.session_state["res"] = (pd.DataFrame(rows), rocs)
    if "res" in st.session_state:
        df, rocs = st.session_state["res"]; st.dataframe(df, hide_index=True)
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(4.5, 3.5))
            for m, (fp, tp) in rocs.items(): ax.plot(fp, tp, label=m)
            ax.plot([0, 1], [0, 1], "k:"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(fontsize=7); ax.set_title("ROC curves"); st.pyplot(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(4.5, 3.5)); f = df[df.Method != "Centralized"]
            ax.bar(f.Method, f["Time (s)"], color=["#a569bd", "#f5a623", "#4a9fdc"]); ax.set_ylabel("Training time (s)"); ax.set_title("Cost of each privacy layer"); st.pyplot(fig)
        st.success("Key point: FL+DP+HE gives the same accuracy as FL+DP. Encryption protects the updates at a time cost, not an accuracy cost.")

# ---------------- tab 3 ----------------
with tab3:
    st.write("One round, one tenant: what leaves the tenant in plaintext FL versus encrypted FL.")
    if st.button("Show one tenant's update"):
        rng = np.random.default_rng(1); X, y = D["shards"][0]
        w, _ = core.local_train(D["w0"], X, y, D["d"], rng, True)
        ctx, pub = ctxs(); blob = ts.ckks_vector(ctx, w.tolist()).serialize()
        c1, c2 = st.columns(2)
        c1.subheader("Plain FL: server sees"); c1.code(np.array2string(w[:8], precision=4) + "  ...  (all %d weights readable)" % len(w))
        c2.subheader("FL + HE: server sees"); c2.code(blob[:120].hex() + "...\n(%d bytes of ciphertext, unreadable without the secret key)" % len(blob))
        ws = [core.local_train(D["w0"], s[0], s[1], D["d"], rng, True)[0] for s in D["shards"]]; ns = [len(s[1]) for s in D["shards"]]
        plain = sum(a / sum(ns) * x for a, x in zip(ns, ws)); enc = core.he_fedavg(ws, ns, ctx, pub)
        st.metric("Max difference: encrypted aggregate vs plaintext aggregate", f"{np.abs(plain - enc).max():.2e}")
        st.caption("The server averaged the encrypted weights without decrypting them; the result matches the plaintext average to ~1e-7.")

# ---------------- tab 4 ----------------
with tab4:
    st.write("Smaller ε means stronger privacy. We sweep the noise multiplier σ and measure FL+DP.")
    if st.button("Run sweep (about 10 s)"):
        rows = []; old = core.SIGMA
        for s in [1.2, 2.0, 4.0, 8.0]:
            core.SIGMA = s; w, el, eps = core.federated("FL+DP", D["shards"], D["d"], D["w0"], 7 + seed, ctxs()); met, _ = evaluate(w, D)
            rows.append({"σ": s, "ε": round(eps, 1), "Accuracy": round(met["Accuracy"], 3), "AUC": round(met["AUC"], 3)})
        core.SIGMA = old; st.session_state["sweep"] = pd.DataFrame(rows)
    if "sweep" in st.session_state:
        sw = st.session_state["sweep"]; st.dataframe(sw, hide_index=True); st.line_chart(sw.set_index("ε")[["Accuracy", "AUC"]])
