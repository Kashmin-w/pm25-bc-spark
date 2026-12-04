# %% [markdown]
# # 02. PyTorch model and evaluation
# Task: predict whether PM2.5 will be >= THRESHOLD three hours ahead.
# Compared: persistence baseline, logistic regression, MLP without weather, MLP with weather.
# Split is chronological: train 2020-2021, validation 2022, test 2023-2024.

# %%
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_score, recall_score, f1_score, confusion_matrix)

import config as cfg
from pipeline import PM_FEATS, WX_FEATS

torch.set_num_threads(max(1, torch.get_num_threads()))
H, THR = cfg.HORIZON, cfg.THRESHOLD
df = pd.read_parquet(cfg.OUT_DIR / "features.parquet")
tgt = f"pm_future_h{H}"
df = df.dropna(subset=[tgt]).copy()
df["y"] = (df[tgt] >= THR).astype(np.float32)
split = {"train": cfg.TRAIN_YEARS, "val": cfg.VAL_YEARS, "test": cfg.TEST_YEARS}
parts = {k: df[df["year"].isin(v)].reset_index(drop=True) for k, v in split.items()}
rows = [{"split": k, "years": str(split[k]), "rows": len(p), "high_%": round(100 * p["y"].mean(), 2)}
        for k, p in parts.items()]
split_tbl = pd.DataFrame(rows); print(split_tbl.to_string(index=False))
split_tbl.to_csv(cfg.TAB_DIR / "split_summary.csv", index=False)

# %% [markdown]
# ## Metrics helper

# %%
def metrics(y, score, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0), "pr_auc": average_precision_score(y, score),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def best_threshold(y, score):
    p, r, t = precision_recall_curve(y, score)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-9)
    return float(t[int(np.nanargmax(f))]) if len(t) else 0.5

# %% [markdown]
# ## Models

# %%
class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x): return self.net(x).squeeze(-1)


def train_mlp(Xtr, ytr, Xva, yva, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = MLP(Xtr.shape[1])
    pos_w = torch.tensor((1 - ytr.mean()) / max(ytr.mean(), 1e-6), dtype=torch.float32).clamp(max=20)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xv = torch.from_numpy(Xva)
    best, best_state, bad = -1, None, 0
    for ep in range(cfg.MAX_EPOCHS):
        model.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 1024):
            idx = perm[i:i + 1024]
            opt.zero_grad(); loss_fn(model(Xt[idx]), yt[idx]).backward(); opt.step()
        model.eval()
        with torch.no_grad(): sv = torch.sigmoid(model(Xv)).numpy()
        ap = average_precision_score(yva, sv)
        if ap > best: best, bad, best_state = ap, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 4: break
    model.load_state_dict(best_state); model.eval()
    return model, ep + 1


def predict(model, X):
    with torch.no_grad(): return torch.sigmoid(model(torch.from_numpy(X))).numpy()


def prep(feats):
    mu = parts["train"][feats].mean(); sd = parts["train"][feats].std().replace(0, 1)
    return {k: ((p[feats] - mu) / sd).to_numpy(np.float32) for k, p in parts.items()}

# %% [markdown]
# ## Run all experiments (test set = 2023-2024, plus the 2023 smoke year alone)

# %%
y = {k: p["y"].to_numpy(np.float32) for k, p in parts.items()}
results, curves = [], {}
def add(name, score, thr, seed=None, extra=None):
    for sub, mask in (("test 2023-2024", np.ones(len(y["test"]), bool)),
                      ("test 2023 only", (parts["test"]["year"] == 2023).to_numpy())):
        m = metrics(y["test"][mask], score[mask], (score[mask] >= thr).astype(int))
        results.append({"model": name, "subset": sub, "seed": seed, **m, **(extra or {})})

# persistence: "high in 3h" if high now
cur = parts["test"]["pm25"].to_numpy()
add("Persistence", cur, THR)
curves["Persistence"] = (y["test"], cur)

# logistic regression (sklearn) with weather
Xw = prep(PM_FEATS + WX_FEATS)
lr = LogisticRegression(max_iter=300, class_weight="balanced").fit(Xw["train"], y["train"])
s_val, s_te = lr.predict_proba(Xw["val"])[:, 1], lr.predict_proba(Xw["test"])[:, 1]
add("Logistic regression (+weather)", s_te, best_threshold(y["val"], s_val))

# MLP without / with weather, several seeds
for name, feats in (("MLP (PM2.5 only)", PM_FEATS), ("MLP (+weather)", PM_FEATS + WX_FEATS)):
    X = prep(feats); scores = []
    for s in range(cfg.N_SEEDS):
        model, ep = train_mlp(X["train"], y["train"], X["val"], y["val"], cfg.SEED + s)
        sv, st = predict(model, X["val"]), predict(model, X["test"])
        add(name, st, best_threshold(y["val"], sv), seed=s, extra={"epochs": ep})
        scores.append(st)
        print(f"{name} seed {s}: epochs={ep}")
    curves[name] = (y["test"], np.mean(scores, axis=0))

res = pd.DataFrame(results); res.to_csv(cfg.TAB_DIR / "results_all_runs.csv", index=False)
num = ["precision", "recall", "f1", "pr_auc"]
summ = res.groupby(["subset", "model"])[num + ["tp", "fp", "fn", "tn"]].mean().round(3)
std = res.groupby(["subset", "model"])[["f1", "pr_auc"]].std().round(3).add_suffix("_sd")
summ = summ.join(std).reset_index()
summ.to_csv(cfg.TAB_DIR / "results_summary.csv", index=False)
print(summ.to_string(index=False))

# %% [markdown]
# ## Charts

# %%
order = ["Persistence", "Logistic regression (+weather)", "MLP (PM2.5 only)", "MLP (+weather)"]
t = summ[summ["subset"] == "test 2023-2024"].set_index("model").loc[order]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
for name, (yy, sc) in curves.items():
    p, r, _ = precision_recall_curve(yy, sc)
    ax[0].plot(r, p, label=f"{name} (AP {average_precision_score(yy, sc):.2f})")
ax[0].set_xlabel("Recall"); ax[0].set_ylabel("Precision"); ax[0].set_title("Precision-recall, test 2023-2024"); ax[0].legend(fontsize=8)
w = 0.25; xs = np.arange(len(order))
for i, m in enumerate(["precision", "recall", "f1"]):
    ax[1].bar(xs + (i - 1) * w, t[m], w, label=m)
ax[1].set_xticks(xs); ax[1].set_xticklabels([o.replace(" (", "\n(") for o in order], fontsize=8)
ax[1].set_ylim(0, 1); ax[1].set_title(f"High-PM2.5 detection at +{H}h (threshold {THR:g})"); ax[1].legend()
plt.tight_layout(); plt.savefig(cfg.FIG_DIR / "fig2_model_comparison.png", dpi=160); plt.show()

# confusion matrices (persistence vs best MLP) on the 2023-2024 test set
fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
for a, n in zip(ax, ["Persistence", "MLP (+weather)"]):
    r0 = t.loc[n]; cm = np.array([[r0.tn, r0.fp], [r0.fn, r0.tp]])
    a.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm): a.text(j, i, f"{int(v):,}", ha="center", va="center", fontsize=9)
    a.set_xticks([0, 1]); a.set_xticklabels(["pred low", "pred high"]); a.set_yticks([0, 1]); a.set_yticklabels(["low", "high"])
    a.set_title(n, fontsize=10)
plt.tight_layout(); plt.savefig(cfg.FIG_DIR / "fig3_confusion.png", dpi=160); plt.show()

# %%
json.dump({"horizon_h": H, "threshold": THR, "split": split, "seeds": cfg.N_SEEDS,
           "summary": summ.to_dict("records")}, open(cfg.OUT_DIR / "results.json", "w"), indent=1, default=str)
print("saved results")
