"""
Fox / hedgehog check: can the Vendi score tell broad PIs (foxes) from specialised PIs
(hedgehogs), and does that distinction relate to ICLR acceptance?

Uses the same sample definitions as pivot_index.ipynb (via scripts/specialization.py):
2021+ papers, PI = last author (OpenReview id), resubmissions deduplicated with
"accepted_or_latest", PI needs >= 5 prior papers, decided = accept/reject.

Run from the repo root:  python fox_hedgehog_check.py
(master.parquet is looked up in ../embeddings or data/, or set FH_MASTER=/path/to/master.parquet)

Sections
    1. Reliability   split-half and across-year stability of a PI's Vendi
    2. Confounds     how much of Vendi is history size / career / team size / coauthors
    3. Typology      one or two groups? face validity (Levine, Abbeel, Bengio), keyword labels
    4. Association   between-PI LPMs (no PI dummies) for acceptance and mean score
    5. Prediction    AUC for PIs never seen in training (GroupKFold by PI; 2025 new PIs)
Figures: figures/fox_hedgehog_*.png
"""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture

from scripts import specialization as sp

RNG_SEED = 0
MIN_PRIOR = 5
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "text.color": TEXT,
    "axes.labelcolor": TEXT, "axes.edgecolor": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "lines.linewidth": 2,
})
EXEMPLARS = {"~Sergey_Levine1": "Levine (hedgehog)", "~Pieter_Abbeel2": "Abbeel (hedgehog)",
             "~Yoshua_Bengio1": "Bengio (fox)"}


def header(text):
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


# ---------------------------------------------------------------------------
# 0. Data, measures and samples (same as pivot_index.ipynb)
# ---------------------------------------------------------------------------
master_path = os.environ.get("FH_MASTER") or next(
    p for p in ["../embeddings/master.parquet", "data/master.parquet"] if Path(p).exists())
papers, embeddings = sp.load_master(master_path, min_year=2021)
chain = sp.find_resubmission_chains(papers, embeddings, similarity_threshold=0.90)
drop = sp.resubmissions_to_drop(papers, chain, rule="accepted_or_latest")
author_papers = sp.build_author_papers(papers, drop)
measures = sp.compute_pi_measures(author_papers, embeddings)

# History of every author: their paper indices and years (any position), dropped papers excluded
hist = {a: (g["paper_idx"].to_numpy(), g["year"].to_numpy()) for a, g in author_papers.groupby("author_id")}
authors_of = author_papers.groupby("paper_idx")["author_id"].apply(list).to_dict()


def history_stats(pi_id, year):
    idx, yrs = hist[pi_id]
    prior = idx[yrs < year]
    coauthors = {a for p in prior for a in authors_of[p]} - {pi_id}
    return len(coauthors)


measures["n_coauthors"] = [history_stats(a, y) if n > 0 else 0
                           for a, y, n in zip(measures["pi_id"], measures["year"], measures["n_prior"])]

outcomes = papers[["decision_group", "accepted", "mean_score", "n_authors"]]
sample = measures.merge(outcomes, left_on="paper_idx", right_index=True)
sample = sample[sample["n_prior"] >= MIN_PRIOR].copy()
sample["accepted"] = sample["accepted"].astype(int)
sample["log_n_prior"] = np.log(sample["n_prior"])
sample["log_coauthors"] = np.log1p(sample["n_coauthors"])
decided = sample[sample["decision_group"].isin(["accept", "reject"])].copy()
scored = sample.dropna(subset=["mean_score"]).copy()
print(f"Decided: {len(decided):,} papers, {decided['pi_id'].nunique():,} PIs, "
      f"{decided['accepted'].mean():.1%} accepted | scored: {len(scored):,} papers")

# ---------------------------------------------------------------------------
# 1. Reliability
# ---------------------------------------------------------------------------
header("1. RELIABILITY")
rng = np.random.default_rng(RNG_SEED)

# One history per PI: the history at their latest decided paper (largest pool)
last = decided.sort_values("year").groupby("pi_id").tail(1)
pi_hist = {}
for pi_id, year in zip(last["pi_id"], last["year"]):
    idx, yrs = hist[pi_id]
    pi_hist[pi_id] = embeddings[idx[yrs < year]]
big = {a: e for a, e in pi_hist.items() if len(e) >= 10}

# (a) one draw of 5 vs a disjoint draw of 5, repeated 20 times
single_r = []
for _ in range(20):
    a_scores, b_scores = [], []
    for e in big.values():
        perm = rng.permutation(len(e))
        a_scores.append(sp.vendi_score(e[perm[:5]]))
        b_scores.append(sp.vendi_score(e[perm[5:10]]))
    single_r.append(stats.pearsonr(a_scores, b_scores)[0])
single_r = np.array(single_r)

# (b) the history split once into two disjoint halves, rarefied Vendi (20 draws of 5) in each half
half_a, half_b = [], []
for e in big.values():
    perm = rng.permutation(len(e))
    h = len(e) // 2
    half_a.append(sp.rarefied_vendi(e[perm[:h]], 5, 20, rng))
    half_b.append(sp.rarefied_vendi(e[perm[h:2 * h]], 5, 20, rng))
half_a, half_b = np.array(half_a), np.array(half_b)
r_half = stats.pearsonr(half_a, half_b)[0]
boot = []
for _ in range(1000):
    i = rng.integers(0, len(half_a), len(half_a))
    boot.append(stats.pearsonr(half_a[i], half_b[i])[0])
r_half_ci = np.percentile(boot, [2.5, 97.5])
print(f"PIs with >= 10 prior papers: {len(big):,}")
print(f"Single 5-paper draw vs disjoint 5-paper draw: r = {single_r.mean():.3f} "
      f"(range over 20 repeats {single_r.min():.3f}-{single_r.max():.3f})")
print(f"Split-half, rarefied Vendi in each half: r = {r_half:.3f} "
      f"[{r_half_ci[0]:.3f}, {r_half_ci[1]:.3f}], Spearman = {stats.spearmanr(half_a, half_b)[0]:.3f}")

# (c) across years: PI-year mean Vendi, adjacent years (histories overlap, so this is an upper bound)
pi_year = decided.groupby(["pi_id", "year"])["vendi"].mean().unstack()
year_r = {}
for y0, y1 in [(2023, 2024), (2024, 2025), (2023, 2025)]:
    both = pi_year[[y0, y1]].dropna()
    year_r[(y0, y1)] = (stats.pearsonr(both[y0], both[y1])[0], len(both))
    print(f"Vendi {y0} vs {y1} (same PI): r = {year_r[(y0, y1)][0]:.3f}, N = {len(both)} PIs")

# (d) disjoint-window check: Vendi of papers from 2021-2022 only vs 2023-2024 only
win_a, win_b = [], []
for a, (idx, yrs) in hist.items():
    early, late = idx[yrs <= 2022], idx[(yrs >= 2023) & (yrs <= 2024)]
    if a in pi_hist and len(early) >= 5 and len(late) >= 5:
        win_a.append(sp.rarefied_vendi(embeddings[early], 5, 20, rng))
        win_b.append(sp.rarefied_vendi(embeddings[late], 5, 20, rng))
r_win = stats.pearsonr(win_a, win_b)[0]
print(f"Disjoint time windows (2021-22 papers vs 2023-24 papers): r = {r_win:.3f}, N = {len(win_a)} PIs")

# ---------------------------------------------------------------------------
# 2. Mechanical confounds
# ---------------------------------------------------------------------------
header("2. MECHANICAL CONFOUNDS (decided papers)")
conf_terms = ["log_n_prior", "career_years", "n_authors", "log_coauthors"]
for t in conf_terms:
    print(f"  Spearman(vendi, {t:13s}) = {stats.spearmanr(decided['vendi'], decided[t])[0]: .3f}")
conf_fit = smf.ols("vendi ~ " + " + ".join(conf_terms) + " + C(year)", decided).fit(
    cov_type="cluster", cov_kwds={"groups": pd.factorize(decided["pi_id"])[0]})
print(conf_fit.summary().tables[1])
print(f"R^2 of Vendi on history size, career, team size, coauthors, year: {conf_fit.rsquared:.3f}")


def add_resid(df):
    df = df.copy()
    df["vendi_resid"] = df["vendi"] - conf_fit.predict(df)
    return df


decided, scored = add_resid(decided), add_resid(scored)
for col in ["vendi", "vendi_resid", "pivot"]:
    m, s = decided[col].mean(), decided[col].std()
    decided[col + "_z"] = (decided[col] - m) / s
    scored[col + "_z"] = (scored[col] - m) / s

# PI-level traits: mean over the PI's decided papers
pi = decided.groupby("pi_id").agg(vendi=("vendi", "mean"), vendi_resid=("vendi_resid", "mean"),
                                  n_prior=("n_prior", "max"), n_papers=("paper_idx", "size"),
                                  accept_rate=("accepted", "mean"))
print(f"PI level: Spearman(mean Vendi, max n_prior) = {stats.spearmanr(pi['vendi'], pi['n_prior'])[0]:.3f}")

# ---------------------------------------------------------------------------
# 3. Typology or continuum
# ---------------------------------------------------------------------------
header("3. TYPOLOGY OR CONTINUUM (one value per PI)")
for col in ["vendi", "vendi_resid"]:
    x = pi[col].to_numpy().reshape(-1, 1)
    bics = [GaussianMixture(k, n_init=5, random_state=0).fit(x).bic(x) for k in (1, 2, 3)]
    line = f"{col:12s} BIC k=1/2/3: {bics[0]:.1f} / {bics[1]:.1f} / {bics[2]:.1f} (best k={np.argmin(bics) + 1})"
    skew, kurt = stats.skew(x.ravel()), stats.kurtosis(x.ravel())
    n = len(x)
    bc = (skew ** 2 + 1) / (kurt + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
    line += f" | skew {skew:.2f}, bimodality coef {bc:.3f} (>0.555 suggests bimodal)"
    g2 = GaussianMixture(2, n_init=5, random_state=0).fit(x)
    order = np.argsort(g2.means_.ravel())
    line += (f"\n{'':12s} 2-comp means {np.round(g2.means_.ravel()[order], 2)}, "
             f"SDs {np.round(np.sqrt(g2.covariances_.ravel()[order]), 2)}, weights {np.round(g2.weights_[order], 2)}")
    try:
        import diptest
        dip, p = diptest.diptest(x.ravel())
        line += f" | Hartigan dip p = {p:.3f}"
    except ImportError:
        pass
    print(line)

# Terciles of the PI-level trait: a convention, not a natural split
for col in ["vendi", "vendi_resid"]:
    pi[col + "_type"] = pd.qcut(pi[col], 3, labels=["hedgehog", "middle", "fox"])
print("Tercile cut points (raw Vendi):", np.round(pi["vendi"].quantile([1 / 3, 2 / 3]).to_numpy(), 3))

print("\nFace validity (percentile among the decided-sample PIs; 0 = most specialised):")
face = {}
for pid, name in EXEMPLARS.items():
    if pid in pi.index:
        face[name] = {c: stats.percentileofscore(pi[c], pi.loc[pid, c]) for c in ["vendi", "vendi_resid"]}
        print(f"  {name:18s} raw Vendi pct {face[name]['vendi']:5.1f} | residual pct "
              f"{face[name]['vendi_resid']:5.1f} | n_prior {pi.loc[pid, 'n_prior']}")
    else:
        print(f"  {name}: not in the decided sample")

# Keyword labels: rarefied number of distinct labels among 5 labelled past papers
labels = papers["labels"]
rows = []
for pid, year in zip(last["pi_id"], last["year"]):
    idx, yrs = hist[pid]
    lab = labels.reindex(idx[yrs < year])
    lab = lab[lab.notna() & (lab != "unlabeled")].to_numpy()
    if len(lab) < 5:
        continue
    distinct = np.mean([len(set(rng.choice(lab, 5, replace=False))) for _ in range(20)])
    p = pd.Series(lab).value_counts(normalize=True).to_numpy()
    rows.append({"pi_id": pid, "label_distinct5": distinct, "label_entropy": -(p * np.log(p)).sum(),
                 "n_labelled": len(lab)})
lab_df = pd.DataFrame(rows).set_index("pi_id").join(pi[["vendi", "vendi_resid"]])
lab_df["vendi_last"] = [rv for rv in last.set_index("pi_id").loc[lab_df.index, "vendi"]]
for target in ["label_distinct5", "label_entropy"]:
    r1 = stats.spearmanr(lab_df["vendi_last"], lab_df[target])
    r2 = stats.spearmanr(lab_df["vendi_resid"], lab_df[target])
    print(f"Spearman(Vendi, {target}) = {r1[0]:.3f} (p={r1[1]:.1e}); residual Vendi: {r2[0]:.3f} "
          f"(p={r2[1]:.1e}); N = {len(lab_df)} PIs with >= 5 labelled past papers")

# ---------------------------------------------------------------------------
# 4. Between-PI association with outcomes (no PI dummies)
# ---------------------------------------------------------------------------
header("4. BETWEEN-PI ASSOCIATION (LPM, SEs clustered by PI)")
for df in (decided, scored):
    for col in ["vendi", "vendi_resid"]:
        df[col + "_type"] = df["pi_id"].map(pi[col + "_type"]).astype(str)
scored = scored[scored["pi_id"].isin(pi.index)]  # PIs with a decided paper (for the type labels)


def fit(formula, data):
    return smf.ols(formula, data).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(data["pi_id"])[0]})


def term(f, t, scale=1):
    ci = f.conf_int().loc[t]
    return f"{f.params[t] * scale:+.3f} [{ci[0] * scale:+.3f}, {ci[1] * scale:+.3f}], p={f.pvalues[t]:.3f}"


CTRL = "log_n_prior + n_authors + C(year)"
assoc = {}
for v in ["vendi_z", "vendi_resid_z"]:
    fa = fit(f"accepted ~ {v} + {CTRL}", decided)
    fs = fit(f"mean_score ~ {v} + {CTRL}", scored)
    assoc[v] = (fa, fs)
    print(f"{v:14s} acceptance (pp/SD): {term(fa, v, 100)}  N={int(fa.nobs)}")
    print(f"{'':14s} mean score (pts/SD): {term(fs, v)}  N={int(fs.nobs)}")
fa0 = fit(f"accepted ~ vendi_z + C(year)", decided)
print(f"vendi_z, year dummies only (pp/SD): {term(fa0, 'vendi_z', 100)}")

types = {}
for col in ["vendi_type", "vendi_resid_type"]:
    ft = fit(f"accepted ~ C({col}, Treatment('middle')) + {CTRL}", decided)
    fst = fit(f"mean_score ~ C({col}, Treatment('middle')) + {CTRL}", scored)
    types[col] = (ft, fst)
    for g in ["hedgehog", "fox"]:
        t = f"C({col}, Treatment('middle'))[T.{g}]"
        print(f"{col:16s} {g:8s} vs middle: acceptance {term(ft, t, 100)} pp | score {term(fst, t)}")
raw_rates = decided.groupby("vendi_type")["accepted"].agg(["mean", "size"])
print("Raw acceptance by tercile:\n", raw_rates.round(3))

print(f"Spearman(vendi, pivot) paper level = {stats.spearmanr(decided['vendi'], decided['pivot'])[0]:.3f}")
inter = {}
for v in ["vendi_z", "vendi_resid_z"]:
    fi = fit(f"accepted ~ pivot_z * {v} + {CTRL}", decided)
    fis = fit(f"mean_score ~ pivot_z * {v} + {CTRL}", scored)
    inter[v] = (fi, fis)
    print(f"pivot x {v:13s}: acceptance pivot {term(fi, 'pivot_z', 100)}, inter {term(fi, f'pivot_z:{v}', 100)} pp")
    print(f"{'':23s} score      pivot {term(fis, 'pivot_z')}, inter {term(fis, f'pivot_z:{v}')}")

# ---------------------------------------------------------------------------
# 5. Prediction for NEW PIs
# ---------------------------------------------------------------------------
header("5. PREDICTION FOR PIs NOT SEEN IN TRAINING")
year_d = pd.get_dummies(decided["year"], prefix="y", drop_first=True).astype(float)
base = pd.concat([year_d, decided[["log_n_prior", "n_authors"]]], axis=1)
feature_sets = {
    "controls": [],
    "+ vendi": ["vendi_z"],
    "+ vendi_resid": ["vendi_resid_z"],
    "+ pivot": ["pivot_z"],
    "+ vendi + pivot": ["vendi_z", "pivot_z"],
}
y = decided["accepted"].to_numpy()
groups = decided["pi_id"].to_numpy()


def design(cols):
    X = pd.concat([base, decided[cols]], axis=1).to_numpy(dtype=float)
    return (X - X.mean(0)) / X.std(0)


def oof_predictions(seed):
    """5-fold CV with folds made of whole PIs (random PI-to-fold assignment)."""
    uniq = np.unique(groups)
    fold_of = dict(zip(uniq, np.random.default_rng(seed).integers(0, 5, len(uniq))))
    folds = np.array([fold_of[g] for g in groups])
    preds = {name: np.zeros(len(y)) for name in feature_sets}
    for name, cols in feature_sets.items():
        X = design(cols)
        for k in range(5):
            tr, te = folds != k, folds == k
            m = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
            preds[name][te] = m.predict_proba(X[te])[:, 1]
    return preds


def boot_gain(preds, mask, n_boot=1000, seed=1):
    """AUC of each feature set and bootstrap (resampling PIs) 95% CI of the gain over controls."""
    yy, gg = y[mask], groups[mask]
    uniq = np.unique(gg)
    rows_of = {g: np.where(gg == g)[0] for g in uniq}
    r = np.random.default_rng(seed)
    out = {}
    base_auc = roc_auc_score(yy, preds["controls"][mask])
    gains = {n: [] for n in feature_sets if n != "controls"}
    for _ in range(n_boot):
        pick = np.concatenate([rows_of[g] for g in r.choice(uniq, len(uniq))])
        b = roc_auc_score(yy[pick], preds["controls"][mask][pick])
        for n in gains:
            gains[n].append(roc_auc_score(yy[pick], preds[n][mask][pick]) - b)
    for n in feature_sets:
        auc = roc_auc_score(yy, preds[n][mask])
        if n == "controls":
            out[n] = (auc, np.nan, np.nan, np.nan)
        else:
            lo, hi = np.percentile(gains[n], [2.5, 97.5])
            out[n] = (auc, auc - base_auc, lo, hi)
    return out


cv_runs = [oof_predictions(s) for s in range(5)]
cv_mean = {n: np.mean([roc_auc_score(y, run[n]) for run in cv_runs]) for n in feature_sets}
cv = boot_gain(cv_runs[0], np.ones(len(y), bool))
print(f"GroupKFold by PI (5 folds), N = {len(y):,} papers, {len(np.unique(groups)):,} PIs")
for n, (auc, g, lo, hi) in cv.items():
    print(f"  {n:16s} AUC {auc:.4f} (mean over 5 fold splits {cv_mean[n]:.4f})"
          + ("" if np.isnan(g) else f" | gain {g:+.4f} [{lo:+.4f}, {hi:+.4f}]"))

# Temporal: train 2022-2024, test 2025 papers by PIs with no decided paper in 2022-2024
train = (decided["year"] <= 2024).to_numpy()
test = ((decided["year"] == 2025) & ~decided["pi_id"].isin(decided.loc[train, "pi_id"])).to_numpy()
temp_preds = {}
for name, cols in feature_sets.items():
    X = pd.concat([decided[["log_n_prior", "n_authors"]], decided[cols]], axis=1).to_numpy(dtype=float)
    mu, sd = X[train].mean(0), X[train].std(0)
    X = (X - mu) / sd
    m = LogisticRegression(max_iter=2000).fit(X[train], y[train])
    temp_preds[name] = m.predict_proba(X)[:, 1]
temporal = boot_gain(temp_preds, test)
print(f"Train 2022-24 ({train.sum():,} papers) -> test 2025 new PIs ({test.sum():,} papers, "
      f"{decided.loc[test, 'pi_id'].nunique():,} PIs)")
for n, (auc, g, lo, hi) in temporal.items():
    print(f"  {n:16s} AUC {auc:.4f}" + ("" if np.isnan(g) else f" | gain {g:+.4f} [{lo:+.4f}, {hi:+.4f}]"))

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))

# A. Split-half reliability
ax = axs[0]
ax.scatter(half_a, half_b, s=8, color=BLUE, alpha=0.35, linewidth=0)
lims = [min(half_a.min(), half_b.min()), max(half_a.max(), half_b.max())]
ax.plot(lims, lims, color=MUTED, linewidth=1, linestyle="--")
ax.set(xlabel="Vendi, random half A of past papers", ylabel="Vendi, disjoint half B",
       title=f"A. Only moderately reliable (split-half r = {r_half:.2f})")

# B. Distribution with exemplars
ax = axs[1]
ax.hist(pi["vendi"], bins=40, color=BLUE, edgecolor="white", linewidth=0.5)
for q in pi["vendi"].quantile([1 / 3, 2 / 3]):
    ax.axvline(q, color=MUTED, linewidth=1, linestyle=":")
ymax = ax.get_ylim()[1]
hedgehog_txt, fox_txt, hedgehog_x, fox_x = [], [], [], []
for pid, name in EXEMPLARS.items():
    if pid in pi.index:
        v = pi.loc[pid, "vendi"]
        ax.axvline(v, color=ORANGE, linewidth=1.5)
        txt = f"{name.split()[0]}: {face[name]['vendi']:.0f}th pct"
        (fox_txt if "fox" in name else hedgehog_txt).append(txt)
        (fox_x if "fox" in name else hedgehog_x).append(v)
box = dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5)
if hedgehog_x:
    ax.text(min(hedgehog_x) - 0.03, ymax * 0.97, "\n".join(hedgehog_txt), color=ORANGE, fontsize=8,
            ha="right", va="top", bbox=box)
if fox_x:
    ax.text(max(fox_x) + 0.03, ymax * 0.97, "\n".join(fox_txt), color=ORANGE, fontsize=8,
            ha="left", va="top", bbox=box)
ax.set(xlabel="PI's mean Vendi score (5 past papers); dotted = terciles", ylabel="PIs",
       title="B. One continuum, no natural split")

# C. Acceptance by tercile (adjusted, relative to middle) for raw and residual Vendi
ax = axs[2]
labels_c, est, lo_, hi_ = [], [], [], []
for col, nice in [("vendi_type", "raw"), ("vendi_resid_type", "residual")]:
    ft = types[col][0]
    for g in ["hedgehog", "fox"]:
        t = f"C({col}, Treatment('middle'))[T.{g}]"
        ci = ft.conf_int().loc[t] * 100
        labels_c.append(f"{g} vs middle\n({nice} Vendi)")
        est.append(ft.params[t] * 100)
        lo_.append(ci[0])
        hi_.append(ci[1])
pos = np.arange(len(est))[::-1]
ax.axvline(0, color=MUTED, linewidth=1)
ax.hlines(pos, lo_, hi_, color=BLUE, linewidth=2)
ax.plot(est, pos, "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=2)
ax.set_yticks(pos, labels_c, fontsize=8)
ax.grid(axis="y", visible=False)
ax.set(xlabel="Acceptance difference (pp), between PIs",
       title="C. No clear hedgehog/fox acceptance gap")
plt.tight_layout()
fig.savefig(FIG_DIR / "fox_hedgehog_summary.png", bbox_inches="tight")

# Prediction figure
fig, ax = plt.subplots(figsize=(6.5, 3))
names = [n for n in feature_sets if n != "controls"]
pos = np.arange(len(names))[::-1]
for off, (res, col, lab) in zip([0.15, -0.15], [(cv, BLUE, "GroupKFold by PI"),
                                                  (temporal, ORANGE, "2025, new PIs")]):
    g = np.array([res[n][1] for n in names]) * 100
    lo = np.array([res[n][2] for n in names]) * 100
    hi = np.array([res[n][3] for n in names]) * 100
    ax.hlines(pos + off, lo, hi, color=col, linewidth=2)
    ax.plot(g, pos + off, "o", color=col, markersize=7, markeredgecolor="white", markeredgewidth=1.5, label=lab)
ax.axvline(0, color=MUTED, linewidth=1)
ax.set_yticks(pos, names)
ax.grid(axis="y", visible=False)
ax.legend(frameon=False, fontsize=8)
ax.set(xlabel="AUC gain over controls-only (x100), 95% PI-bootstrap CI",
       title="New PIs: Vendi adds nothing, pivot adds a little")
plt.tight_layout()
fig.savefig(FIG_DIR / "fox_hedgehog_prediction.png", bbox_inches="tight")
print("\nSaved figures/fox_hedgehog_summary.png and figures/fox_hedgehog_prediction.png")
