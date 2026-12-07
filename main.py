"""Privacy-preserving federated learning on the UCI Heart Disease dataset.
FL vs FL+DP (DP-SGD, Gaussian) vs FL+DP+HE (CKKS via TenSEAL), stratified 5-fold CV.
NumPy MLP so that per-sample gradients for DP-SGD are explicit."""
import time, json, numpy as np, pandas as pd, tenseal as ts
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, f1_score, recall_score
from dp_accounting.rdp import rdp_privacy_accountant as rdp
from dp_accounting import dp_event as dpe
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

DATA, OUT = "data", "outputs"
TENANTS, ROUNDS, EPOCHS, BATCH, LR = 5, 20, 2, 32, 0.1
CLIP, SIGMA, DELTA, ALPHA, FOLDS = 1.0, 4.0, 1e-5, 0.5, 5
COLS = ['age','sex','cp','trestbps','chol','fbs','restecg','thalch','exang','oldpeak','slope','ca','thal','num']
CONT, CAT, BIN = ['age','trestbps','chol','thalch','oldpeak'], ['cp','restecg','slope','thal'], ['sex','fbs','exang']

def load():
    fs = ['cleveland','hungarian','switzerland','va']
    d = pd.concat([pd.read_csv(f"{DATA}/processed.{f}.data", header=None, names=COLS, na_values='?') for f in fs], ignore_index=True)
    d = d.drop(columns=['ca'])                       # 66% missing
    d.loc[d.chol == 0, 'chol'] = np.nan; d.loc[d.trestbps == 0, 'trestbps'] = np.nan   # invalid zeros
    y = (d.num > 0).astype(int).values
    return d.drop(columns=['num']), y

def prep(Xtr, Xte_list):
    ci = SimpleImputer(strategy='median').fit(Xtr[CONT]); ki = SimpleImputer(strategy='most_frequent').fit(Xtr[CAT + BIN])
    sc = StandardScaler().fit(ci.transform(Xtr[CONT])); cats = {c: sorted(ki.transform(Xtr[CAT+BIN])[:, (CAT+BIN).index(c)].astype(int).tolist() and set(ki.transform(Xtr[CAT+BIN])[:, (CAT+BIN).index(c)].astype(int))) for c in CAT}
    def tf(X):
        c = sc.transform(ci.transform(X[CONT])); k = pd.DataFrame(ki.transform(X[CAT+BIN]), columns=CAT+BIN).astype(int)
        parts = [c, k[BIN].values.astype(float)] + [np.stack([(k[col].values == v).astype(float) for v in sorted(cats[col])], 1) for col in CAT]
        return np.hstack(parts)
    return tf(Xtr), [tf(X) for X in Xte_list]

# ---------------- NumPy MLP ----------------
H = 16
def init(d, rng):
    return [rng.normal(0, np.sqrt(2/d), (d, H)), np.zeros(H), rng.normal(0, np.sqrt(2/H), H), np.zeros(1)]
def flat(p): return np.concatenate([q.ravel() for q in p])
def unflat(w, d):
    i = 0; out = []
    for s in [(d, H), (H,), (H,), (1,)]:
        n = int(np.prod(s)); out.append(w[i:i+n].reshape(s)); i += n
    return out
def fwd(p, X):
    h = np.maximum(X @ p[0] + p[1], 0); z = h @ p[2] + p[3][0]
    return h, 1/(1+np.exp(-np.clip(z, -30, 30)))
def per_sample_grads(p, X, y):
    h, pr = fwd(p, X); d2 = pr - y; d1 = d2[:, None] * p[2][None, :] * (h > 0)
    gW1 = X[:, :, None] * d1[:, None, :]
    return np.concatenate([gW1.reshape(len(X), -1), d1, d2[:, None]*h, d2[:, None]], 1)

def local_train(w, X, y, d, rng, dp):
    """Local SGD (plain) or DP-SGD (Poisson sampling, per-sample clipping, Gaussian noise)."""
    n = len(X); p = unflat(w.copy(), d); steps = 0; w = w.copy()
    if dp:
        q = BATCH / n
        for _ in range(EPOCHS * int(round(1/q))):
            m = rng.random(n) < q
            g = per_sample_grads(unflat(w, d), X[m], y[m]) if m.any() else np.zeros((0, len(w)))
            if len(g):
                g = g / np.maximum(1, np.linalg.norm(g, axis=1, keepdims=True) / CLIP)
            g = (g.sum(0) + rng.normal(0, SIGMA * CLIP, len(w))) / BATCH
            w = w - LR * g; steps += 1
    else:
        for _ in range(EPOCHS):
            idx = rng.permutation(n)
            for s in range(0, n, BATCH):
                b = idx[s:s+BATCH]; g = per_sample_grads(unflat(w, d), X[b], y[b]).mean(0); w = w - LR * g
    return w, steps

def epsilon(n, steps_total):
    acc = rdp.RdpAccountant(); acc.compose(dpe.PoissonSampledDpEvent(min(1, BATCH/n), dpe.GaussianDpEvent(SIGMA)), steps_total)
    return acc.get_epsilon(DELTA)

# ---------------- CKKS aggregation ----------------
def make_ctx():
    c = ts.context(ts.SCHEME_TYPE.CKKS, 8192, coeff_mod_bit_sizes=[60, 40, 40, 60]); c.global_scale = 2**40
    pub = c.copy(); pub.make_context_public(); return c, pub
def he_fedavg(ws, ns, ctx, pub):
    wts = np.array(ns) / sum(ns)
    blobs = [ts.ckks_vector(ctx, w.tolist()).serialize() for w in ws]               # tenants encrypt
    acc = None
    for b, a in zip(blobs, wts):                                                     # server: ciphertext-only
        v = ts.ckks_vector_from(pub, b) * float(a); acc = v if acc is None else acc + v
    return np.array(ts.ckks_vector_from(ctx, acc.serialize()).decrypt())            # tenants decrypt

# ---------------- federation ----------------
def dirichlet_split(y, n_t, rng):
    parts = [[] for _ in range(n_t)]
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0]); pr = rng.dirichlet([ALPHA]*n_t)
        for t, ch in enumerate(np.split(idx, (np.cumsum(pr)[:-1]*len(idx)).astype(int))): parts[t] += ch.tolist()
    return parts

def federated(method, shards, d, w0, seed, ctxs):
    rng = np.random.default_rng(seed); dp = method != 'FL'; he = method == 'FL+DP+HE'
    w = w0.copy(); ns = [len(s[1]) for s in shards]; steps = np.zeros(len(shards)); t0 = time.perf_counter()
    for r in range(ROUNDS):
        outs = [local_train(w, X, y, d, rng, dp) for X, y in shards]
        ws = [o[0] for o in outs]; steps += [o[1] for o in outs]
        w = he_fedavg(ws, ns, *ctxs) if he else sum(a/sum(ns)*x for a, x in zip(ns, ws))
    el = time.perf_counter() - t0
    eps = max(epsilon(n, int(s)) for n, s in zip(ns, steps)) if dp else float('nan')
    return w, el, eps

def main():
    X, y = load(); skf = StratifiedKFold(FOLDS, shuffle=True, random_state=42); ctxs = make_ctx()
    M = ['Centralized', 'FL', 'FL+DP', 'FL+DP+HE']; R = {m: dict(acc=[], auc=[], f1=[], rec=[], time=[], eps=[]) for m in M}
    grid = np.linspace(0, 1, 101); roc = {m: [] for m in M}
    for f, (tr, te) in enumerate(skf.split(X, y)):
        Xtr, ytr = X.iloc[tr], y[tr]; tri, cal = train_test_split(np.arange(len(tr)), test_size=0.15, stratify=ytr, random_state=f)
        Xa, (Xc, Xt) = prep(Xtr.iloc[tri], [Xtr.iloc[cal], X.iloc[te]]); ya, yc, yt = ytr[tri], ytr[cal], y[te]
        d = Xa.shape[1]; rng = np.random.default_rng(100+f); w0 = flat(init(d, rng))
        while True:
            parts = dirichlet_split(ya, TENANTS, rng)
            if min(map(len, parts)) >= 40: break
        shards = [(Xa[p], ya[p].astype(float)) for p in parts]
        for m in M:
            if m == 'Centralized':
                t0 = time.perf_counter(); w = w0.copy(); r2 = np.random.default_rng(f)
                for _ in range(ROUNDS): w, _ = local_train(w, Xa, ya.astype(float), d, r2, False)
                el, eps = time.perf_counter() - t0, float('nan')
            else: w, el, eps = federated(m, shards, d, w0, 7+f, ctxs)
            p = unflat(w, d); pc = fwd(p, Xc)[1]; pt = fwd(p, Xt)[1]
            fpr, tpr, th = roc_curve(yc, pc); thr = th[np.argmax(tpr - fpr)]          # Youden-J threshold on calibration set
            yh = (pt >= thr).astype(int); fp, tp, _ = roc_curve(yt, pt)
            for k, v in dict(acc=accuracy_score(yt, yh), auc=roc_auc_score(yt, pt), f1=f1_score(yt, yh), rec=recall_score(yt, yh), time=el, eps=eps).items(): R[m][k].append(v)
            roc[m].append(np.interp(grid, fp, tp))
        print(f"fold {f+1}/{FOLDS} done", {m: round(R[m]['auc'][-1], 3) for m in M}, flush=True)
    S = {m: {k: (float(np.nanmean(v)), float(np.nanstd(v))) for k, v in R[m].items()} for m in M}
    json.dump(dict(summary=S, raw=R, args=vars(A)), open(f"{OUT}/results.json", "w"), indent=1)
    print(pd.DataFrame({m: {k: f"{a:.4f}±{b:.4f}" for k, (a, b) in S[m].items()} for m in M}).T.to_string())
    # ---- figures ----
    col = {'Centralized': '#7f7f7f', 'FL': '#a569bd', 'FL+DP': '#f5a623', 'FL+DP+HE': '#4a9fdc'}; fm = M[1:]
    for key, yl, fn, ttl in [('time', 'Training time (s)', 'fig_time', 'Training Time Comparison'), ('acc', 'Test accuracy', 'fig_acc', 'Accuracy Comparison'), ('auc', 'ROC-AUC', 'fig_auc', 'AUC Comparison')]:
        fig, ax = plt.subplots(figsize=(5, 3.2)); mu = [S[m][key][0] for m in fm]; sd = [S[m][key][1] for m in fm]
        ax.bar(fm, mu, yerr=sd, color=[col[m] for m in fm], capsize=4)
        for i, v in enumerate(mu): ax.text(i, v + sd[i] + (0.01 if key != 'time' else max(mu)*0.02), f"{v:.3f}", ha='center', fontsize=8)
        if key != 'time': ax.set_ylim(0.5, 1.0)
        ax.set_ylabel(yl); ax.set_title(ttl + " (5-fold mean ± std)", fontsize=9); ax.grid(axis='y', alpha=.3); fig.tight_layout(); fig.savefig(f"{OUT}/{fn}.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    for m in M:
        mt = np.mean(roc[m], 0); ax.plot(grid, mt, label=f"{m} (AUC={S[m]['auc'][0]:.3f})", color=col[m], ls='--' if m == 'Centralized' else '-')
    ax.plot([0, 1], [0, 1], ':', color='k', label='Random'); ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate')
    ax.set_title('ROC Curve Comparison (mean over 5 folds)', fontsize=9); ax.legend(fontsize=7, loc='lower right'); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(f"{OUT}/fig_roc.png", dpi=200)
if __name__ == "__main__":
    main()
