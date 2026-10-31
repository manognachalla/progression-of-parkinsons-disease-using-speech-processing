import os
import sys
import warnings
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.svm import SVR
from sklearn.linear_model import Lasso, ElasticNet, BayesianRidge, Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import SelectKBest, VarianceThreshold
from sklearn.metrics import mean_squared_error, mean_absolute_error, make_scorer
from sklearn.model_selection import (LeaveOneGroupOut, GridSearchCV,
                                     GroupKFold, LeaveOneOut)
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin, clone

warnings.filterwarnings("ignore")
np.random.seed(42)

METADATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "PCGITA_metadata.xlsx")
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "results", "fresh_run", "feature_cache")

ALL_TASKS = ["DDK analysis", "read text", "monologue", "modulated vowels","Vowels", "sentences", "sentences2", "Words"]
STRONG_TASKS = ["Vowels", "DDK analysis", "read text", "Words"]
FEATURE_VERSIONS = {"v1_108feat": "v30ms_50ov_rqa_13mfcc","v6_311feat": "v30ms_50ov_rqa_praat_13mfcc_v6_7func",}#getting features from previous runs where these methods proved useful

#Score features by |Spearman ρ| with target (for SelectKBest)
def spearman_score_func(X, y):
    scores = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        if np.std(X[:, j]) < 1e-10:
            scores[j] = 0.0
        else:
            rho, _ = spearmanr(X[:, j], y)
            scores[j] = abs(rho) if np.isfinite(rho) else 0.0
    return scores, np.ones(X.shape[1])


def _spearman_scorer(y_true, y_pred):
    if len(y_true) < 3 or np.std(y_pred) < 1e-10:
        return 0.0
    rho, _ = spearmanr(y_true, y_pred)
    return rho if np.isfinite(rho) else 0.0

SCORER = make_scorer(_spearman_scorer)


class CorrelationFilter(BaseEstimator, TransformerMixin):#Remove redundant features with |r| > threshold.
    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        n = X.shape[1]
        self.keep_ = np.ones(n, dtype=bool)
        if n <= 1:
            return self
        corr = np.abs(np.corrcoef(X.T))
        np.fill_diagonal(corr, 0)
        for i in range(n):
            if not self.keep_[i]:
                continue
            for j in range(i + 1, n):
                if self.keep_[j] and corr[i, j] > self.threshold:
                    self.keep_[j] = False
        return self

    def transform(self, X):
        return X[:, self.keep_]


def load_metadata(path):
    df = pd.read_excel(path, sheet_name="PD+HC", header=None)
    records = []
    for i in range(1, len(df)):
        row = df.iloc[i]
        code = str(row.iloc[0]).strip()
        if code in ("nan", "", "Mean", "STD", "Mean  - HC", "STD - HC") \
           or "UDEAC" in code:
            continue
        try:
            m_fda = float(row.iloc[10])
            gender = 1.0 if str(row.iloc[4]).strip().upper() == "M" else 0.0
            age = float(row.iloc[5]) if not pd.isna(row.iloc[5]) else 0.0
            records.append({"code": code, "m_fda": m_fda,
                            "gender": gender, "age": age})
        except Exception:
            continue
    return pd.DataFrame(records).dropna().reset_index(drop=True)


def load_cached_features(cache_dir, tasks, version_suffix, meta):#Load per-(task, subject) feature vectors from cache.
    feats = {}
    for _, row in meta.iterrows():
        code = row["code"]
        feats[code] = {}
        for task in tasks:
            candidates = [f"{task}__{code}__{version_suffix}.npz"]
            if task == "modulated vowels":
                candidates.append(
                    f"Modulated vowels__{code}__{version_suffix}.npz")
            for fname in candidates:
                fpath = os.path.join(cache_dir, fname)
                if os.path.exists(fpath):
                    feats[code][task] = np.load(fpath)["vec"]
                    break
    return feats

def build_concatenated(feats, meta, tasks):#Concatenate per-task vectors → one wide vector per subject.
    complete = [row["code"] for _, row in meta.iterrows()
                if all(t in feats.get(row["code"], {}) for t in tasks)]
    X, y, groups, genders = [], [], [], []
    for _, row in meta.iterrows():
        code = row["code"]
        if code not in complete:
            continue
        cat = np.concatenate([feats[code][t] for t in tasks])
        X.append(np.concatenate([cat, [row["age"], row["gender"]]]))
        y.append(row["m_fda"])
        groups.append(code)
        genders.append(row["gender"])
    return np.array(X), np.array(y), np.array(groups), np.array(genders)


def build_per_task(feats, meta, task):#Build dataset for a single task.
    X, y, groups = [], [], []
    for _, row in meta.iterrows():
        code = row["code"]
        if task in feats.get(code, {}):
            vec = feats[code][task]
            X.append(np.concatenate([vec, [row["age"], row["gender"]]]))
            y.append(row["m_fda"])
            groups.append(code)
    if not X:
        return None
    return np.array(X), np.array(y), np.array(groups)

def get_models_and_grids(n_sel):#get models and grids
    max_c = max(1, min(8, n_sel - 1))
    models = {
        "BRR":        BayesianRidge(max_iter=500),
        "Ridge":      Ridge(),
        "LASSO":      Lasso(max_iter=10000, random_state=42),
        "ElasticNet": ElasticNet(max_iter=10000, random_state=42),
        "Linear-SVR": SVR(kernel="linear"),
        "RBF-SVR":    SVR(kernel="rbf"),
        "KRR":        KernelRidge(kernel="rbf"),
        "PLS":        PLSRegression(scale=False),
        "GBR":        GradientBoostingRegressor(
                          n_estimators=100, max_depth=2, subsample=0.8,
                          learning_rate=0.05, min_samples_leaf=5,
                          random_state=42),
    }
    grids = {
        "BRR":        {},
        "Ridge":      {"model__alpha": [0.01, 0.1, 1, 10, 100]},
        "LASSO":      {"model__alpha": [0.01, 0.05, 0.1, 0.5, 1, 5]},
        "ElasticNet": {"model__alpha": [0.01, 0.1, 0.5, 1],
                       "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]},
        "Linear-SVR": {"model__C": [0.01, 0.1, 1, 10],
                       "model__epsilon": [0.01, 0.1, 0.5]},
        "RBF-SVR":    {"model__C": [0.1, 1, 10, 50],
                       "model__gamma": ["scale", 0.001, 0.01, 0.1]},
        "KRR":        {"model__alpha": [0.01, 0.1, 1, 10],
                       "model__gamma": ["scale", 0.001, 0.01, 0.1]},
        "PLS":        {"model__n_components":
                           [c for c in [2, 3, 5, 7] if c <= max_c]
                           or [max_c]},
        "GBR":        {"model__n_estimators": [50, 100, 200],
                       "model__learning_rate": [0.01, 0.05, 0.1]},
    }
    return models, grids

def _select(X_tr, y_tr, X_te, k):#Variance → correlation filter → top-K Spearman, fitted on train.
    vt = VarianceThreshold(threshold=1e-4)
    X_tr = vt.fit_transform(X_tr)
    X_te = vt.transform(X_te)

    cf = CorrelationFilter(threshold=0.95)
    X_tr = cf.fit_transform(X_tr, y_tr)
    X_te = cf.transform(X_te)

    actual_k = max(2, min(k, X_tr.shape[1]))
    kb = SelectKBest(score_func=spearman_score_func, k=actual_k)
    X_tr = kb.fit_transform(X_tr, y_tr)
    X_te = kb.transform(X_te)
    return X_tr, X_te


def evaluate_logo(X, y, groups, k=20, model_names=None, verbose=True):#LOGO-CV with feature selection inside each fold
    logo = LeaveOneGroupOut()
    n_folds = len(np.unique(groups))
    models, grids = get_models_and_grids(k)

    if model_names:
        models = {n: models[n] for n in model_names if n in models}
        grids = {n: grids[n] for n in model_names if n in grids}

    res = {nm: {"yt": [], "yp": [], "fe": []} for nm in models}

    for fi, (tr, te) in enumerate(logo.split(X, y, groups)):
        if verbose and fi % 10 == 0:
            sys.stdout.write(f"\r    fold {fi+1}/{n_folds}")
            sys.stdout.flush()

        X_tr, X_te = X[tr], X[te]
        y_tr, y_te = y[tr], y[te]
        g_tr = groups[tr]

        Xs_tr, Xs_te = _select(X_tr, y_tr, X_te, k)

        for nm, base in models.items():
            pipe = Pipeline([("scaler", RobustScaler()),
                             ("model", clone(base))])
            g = dict(grids[nm])

            if nm == "PLS":
                mc = max(1, min(8, Xs_tr.shape[1] - 1))
                g = {"model__n_components":
                     [c for c in [2, 3, 5, 7] if c <= mc] or [mc]}

            try:
                if g:
                    n_inner = max(2, min(5, len(np.unique(g_tr))))
                    gs = GridSearchCV(pipe, g,
                                     cv=GroupKFold(n_splits=n_inner),
                                     scoring=SCORER, n_jobs=-1, refit=True)
                    gs.fit(Xs_tr, y_tr, groups=g_tr)
                    pred = np.ravel(gs.predict(Xs_te))
                else:
                    pipe.fit(Xs_tr, y_tr)
                    pred = np.ravel(pipe.predict(Xs_te))
            except Exception:
                pred = np.array([np.mean(y_tr)])

            pred = np.clip(pred, y_tr.min(), y_tr.max())
            res[nm]["yt"].extend(y_te)
            res[nm]["yp"].extend(pred)
            res[nm]["fe"].append(float(abs(y_te[0] - pred[0])))

    if verbose:
        sys.stdout.write("\r" + " " * 40 + "\r")

    summary = {}
    for nm in models:
        yt, yp = np.array(res[nm]["yt"]), np.array(res[nm]["yp"])
        rho, rp = spearmanr(yt, yp)
        r, _ = pearsonr(yt, yp)
        summary[nm] = dict(
            rho=rho, rho_p=rp, r=r,
            rmse=np.sqrt(mean_squared_error(yt, yp)),
            mae=mean_absolute_error(yt, yp),
            y_true=yt, y_pred=yp,
            fold_errors=np.array(res[nm]["fe"]))
    return summary

def late_fusion(feats, meta, tasks, k=15):#Per-task OOF predictions → Ridge meta-model (LOO)
    y_map = dict(zip(meta["code"], meta["m_fda"]))
    task_oof = {}
    task_info = {}

    for task in tasks:
        ds = build_per_task(feats, meta, task)
        if ds is None:
            continue
        X_t, y_t, g_t = ds
        if len(np.unique(g_t)) < 10:
            continue

        sys.stdout.write(f"\r    {task:<22}")
        sys.stdout.flush()

        s = evaluate_logo(X_t, y_t, g_t, k=k,
                          model_names=["BRR", "LASSO", "PLS", "KRR", "Ridge"],
                          verbose=False)
        best = max(s, key=lambda n: s[n]["rho"])
        rho = s[best]["rho"]
        if rho > 0.10:
            task_oof[task] = dict(zip(g_t, s[best]["y_pred"]))
            task_info[task] = (best, rho)
            print(f"\r    {task:<22} → {best:<10} ρ={rho:.3f}")

    if len(task_oof) < 2:
        print("\n    Not enough tasks for fusion.")
        return None

    common = sorted(set.intersection(
        *(set(o.keys()) for o in task_oof.values())))
    if len(common) < 10:
        print(f"\n    Only {len(common)} common subjects.")
        return None

    tnames = list(task_oof.keys())
    meta_X = np.array([[task_oof[t][s] for t in tnames] for s in common])
    y_true = np.array([y_map[s] for s in common])

    loo = LeaveOneOut()
    y_pred = np.zeros(len(y_true))
    for tr, te in loo.split(meta_X):
        m = Ridge(alpha=1.0, positive=True)
        m.fit(meta_X[tr], y_true[tr])
        y_pred[te] = m.predict(meta_X[te])

    rho, rp = spearmanr(y_true, y_pred)
    r, _ = pearsonr(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)

    print(f"\n    FUSED ({len(tnames)} tasks, {len(common)} subj): "
          f"ρ={rho:.4f}  p={rp:.4f}  r={r:.4f}  "
          f"RMSE={rmse:.3f}  MAE={mae:.3f}")
    return dict(rho=rho, tasks=tnames, info=task_info)

def print_table(summary, title):
    print(f"\n  {'═'*70}")
    print(f"  {title}")
    print(f"  {'═'*70}")
    print(f"  {'Model':<13} {'ρ':>8} {'p':>8} {'r':>8} {'RMSE':>7} {'MAE':>7}  Sig")
    print(f"  {'─'*70}")
    best_rho, best_nm = -1, ""
    for nm in sorted(summary, key=lambda n: summary[n]["rho"], reverse=True):
        s = summary[nm]
        sig = "**" if s["rho_p"] < 0.01 and s["rho"] > 0 \
              else ("*" if s["rho_p"] < 0.05 and s["rho"] > 0 else "")
        print(f"  {nm:<13} {s['rho']:>8.4f} {s['rho_p']:>8.4f} "
              f"{s['r']:>8.4f} {s['rmse']:>7.3f} {s['mae']:>7.3f}  {sig}")
        if s["rho"] > best_rho:
            best_rho, best_nm = s["rho"], nm
    print(f"  {'─'*70}")
    print(f"  Best: {best_nm} → ρ = {best_rho:.4f}")
    print(f"  {'═'*70}")
    return best_nm, best_rho

def run():
    t0 = time.time()
    print("=" * 72)
    print("  m-FDA Prediction Pipeline v8.0")
    print("  Concatenated multi-task + Feature Selection + Spearman scoring")
    print("=" * 72)

    meta = load_metadata(METADATA_PATH)
    print(f"\n  Subjects: {len(meta)}  |  m-FDA: "
          f"{meta.m_fda.min():.0f}–{meta.m_fda.max():.0f}  |  "
          f"mean: {meta.m_fda.mean():.1f} ± {meta.m_fda.std():.1f}")

    best_overall = {}

    for ver_label, ver_suffix in FEATURE_VERSIONS.items():
        print(f"\n{'━'*72}")
        print(f"  Feature version: {ver_label}")
        print(f"{'━'*72}")

        feats = load_cached_features(CACHE_DIR, ALL_TASKS, ver_suffix, meta)
        n_per_task = {t: sum(1 for c in feats if t in feats[c])
                      for t in ALL_TASKS}
        for t, n in n_per_task.items():
            print(f"    {t:<22} → {n} subjects")

        #strat A
        print(f"\n  ▸ Strategy A: Per-task baselines (K=15)")
        for task in ALL_TASKS:
            ds = build_per_task(feats, meta, task)
            if ds is None:
                continue
            X_t, y_t, g_t = ds
            s = evaluate_logo(X_t, y_t, g_t, k=15,
                              model_names=["BRR", "LASSO", "PLS", "KRR"],
                              verbose=False)
            bn, br = max(s.items(), key=lambda x: x[1]["rho"])
            sig = "**" if s[bn]["rho_p"] < 0.01 else \
                  ("*" if s[bn]["rho_p"] < 0.05 else "")
            print(f"    {task:<22} → {bn:<8} ρ={br['rho']:.4f} {sig}")
            best_overall[f"A:{task}|{ver_label}"] = br["rho"]

        #strat B
        for task_set, label in [(ALL_TASKS, "all-8-tasks"),
                                 (STRONG_TASKS, "strong-4-tasks")]:
            X, y, groups, genders = build_concatenated(feats, meta, task_set)
            if len(X) < 10:
                continue

            print(f"\n  ▸ Strategy B: Concatenated {label} "
                  f"({X.shape[0]}×{X.shape[1]})")

            for k in [10, 15, 20, 30]:
                if k > X.shape[1]:
                    continue
                print(f"\n    K = {k}")
                s = evaluate_logo(X, y, groups, k=k)
                bn, br = print_table(
                    s, f"Concat {label} | {ver_label} | K={k}")
                best_overall[f"B:{label}|{ver_label}|K={k}"] = br

            #gender stratified
            best_k = max([10, 15, 20, 30],
                         key=lambda kk: best_overall.get(
                             f"B:{label}|{ver_label}|K={kk}", -1))
            print(f"\n    Gender-stratified (K={best_k}):")
            for g_val, g_name in [(1.0, "Male"), (0.0, "Female")]:
                mask = genders == g_val
                if mask.sum() < 5:
                    continue
                s = evaluate_logo(X[mask], y[mask], groups[mask],
                                  k=min(best_k, X.shape[1]),
                                  model_names=["BRR", "LASSO", "PLS",
                                                "Ridge", "KRR"],
                                  verbose=False)
                bn, br = max(s.items(), key=lambda x: x[1]["rho"])
                sig = "**" if s[bn]["rho_p"] < 0.01 else \
                      ("*" if s[bn]["rho_p"] < 0.05 else "")
                print(f"      {g_name} (n={mask.sum()}): "
                      f"{bn:<8} ρ={br['rho']:.4f} {sig}")
                best_overall[f"D:{g_name}|{label}|{ver_label}"] = br["rho"]

        #strat C
        print(f"\n  ▸ Strategy C: Late Fusion")
        fr = late_fusion(feats, meta, ALL_TASKS, k=15)
        if fr:
            best_overall[f"C:fusion|{ver_label}"] = fr["rho"]

    print(f"Summary:")
    print(f"{'═'*72}")
    print(f"  {'Config':<50} {'ρ':>7}")
    print(f"  {'─'*60}")
    for lbl in sorted(best_overall, key=best_overall.get, reverse=True):
        v = best_overall[lbl]
        print(f"  {lbl:<50} {v:>7.4f}")
    print(f"  {'─'*60}")

    top = max(best_overall, key=best_overall.get)
    print(f"\n   BEST: {top}  →  ρ = {best_overall[top]:.4f}")

    print(f"\n  Runtime: {time.time()-t0:.0f}s ({(time.time()-t0)/60:.1f} min)")
    print("=" * 72)


if __name__ == "__main__":
    run()
