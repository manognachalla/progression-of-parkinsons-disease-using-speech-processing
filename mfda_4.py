import os
import sys
import glob
import warnings
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import resample_poly, butter, lfilter
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, pearsonr
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import LeaveOneGroupOut, GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
import logging
logging.getLogger("pyunicorn").setLevel(logging.ERROR)
import os
import sys
from contextlib import contextmanager

@contextmanager
def suppress_stdout():
    """Temporarily redirects stdout to devnull to silence hardcoded print statements."""
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout


try:
    from xgboost import XGBRegressor
except ImportError:
    pass

try:
    from pyunicorn.timeseries import RecurrencePlot, RecurrenceNetwork
except ImportError:
    pass

DATA_ROOT = "/Users/manogna/Downloads/PC-GITA_per_task_44100Hz/PC-GITA_per_task_44100Hz"
SPEECH_TASKS = ["Vowels", "modulated vowels"]
METADATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PCGITA_metadata.xlsx")
TARGET_SR = 16000
FRAME_LEN = int(0.05 * TARGET_SR)
HOP_LEN = int(FRAME_LEN * 0.5)
RECURRENCE_RATE = 0.05
LOWCUT = 60.0
HIGHCUT = 4000.0

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"run_{RUN_ID}")
FEATURE_CACHE_DIR = os.path.join(RESULTS_DIR, "fresh_cache")

def load_metadata(path):
    df = pd.read_excel(path, sheet_name="PD+HC", header=None)
    records = []
    for i in range(1, len(df)):
        row = df.iloc[i]
        code = str(row.iloc[0]).strip()
        if code in ("nan", "", "Mean", "STD", "Mean  - HC", "STD - HC") or "UDEAC" in code:
            continue
        try:
            m_fda = float(row.iloc[10])
            records.append({"code": code, "m_fda": m_fda})
        except:
            continue
    return pd.DataFrame(records).dropna().reset_index(drop=True)

def find_wavs(data_root, task, code):
    found = []
    patterns = [
        f"{task}/Patologicas/*/{code}*.wav",
        f"{task}/pd/*/{code}*.wav",
        f"{task}/PD/*/{code}*.wav"
    ]
    for tmpl in patterns:
        found.extend(glob.glob(os.path.join(data_root, tmpl)))
    if not found:
        task_dir = os.path.join(data_root, task)
        if os.path.isdir(task_dir):
            for root, _, files in os.walk(task_dir):
                if any(hc in root.lower() for hc in ["control", "hc", "sano", "normal", "udeac"]):
                    continue
                for f in files:
                    if f.lower().endswith(".wav") and code in f:
                        found.append(os.path.join(root, f))
    return sorted(list(set(found)))

def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='bandpass')
    return b, a

def preprocess_audio(wav_path):
    try:
        fs, sig = wavfile.read(wav_path)
    except:
        return None
    sig = sig.astype(np.float64)
    if sig.ndim > 1:
        sig = sig[:, 0]
    if fs != TARGET_SR:
        from math import gcd
        common = gcd(int(fs), int(TARGET_SR))
        sig = resample_poly(sig, TARGET_SR // common, fs // common)
    b, a = butter_bandpass(LOWCUT, HIGHCUT, TARGET_SR)
    sig = lfilter(b, a, sig)
    peak = np.max(np.abs(sig))
    if peak > 0:
        sig /= peak
    return sig

def ami_tau(sig, max_tau=50, bins=10):
    n = len(sig)
    amis = []
    for tau in range(1, min(max_tau, n // 4) + 1):
        x, y = sig[:-tau], sig[tau:]
        h2d, _, _ = np.histogram2d(x, y, bins=bins)
        pxy = h2d / float(h2d.sum())
        px = pxy.sum(axis=1, keepdims=True)
        py = pxy.sum(axis=0, keepdims=True)
        denom = px * py
        nz = (pxy > 0) & (denom > 0)
        amis.append(float(np.sum(pxy[nz] * np.log2(pxy[nz] / denom[nz]))))
    for i in range(1, len(amis) - 1):
        if amis[i] < amis[i - 1] and amis[i] < amis[i + 1]:
            return i + 1
    return max(1, int(np.argmin(amis)) + 1)

def fnn_dim(sig, tau, max_dim=6, rt=15.0, ra_thresh=2.0):
    ra = np.std(sig)
    for d in range(1, max_dim + 1):
        n = len(sig) - d * tau
        if n < 10:
            return d
        emb = np.array([sig[i: i + d * tau: tau] for i in range(n)])
        n1 = len(sig) - (d + 1) * tau
        if n1 < 10:
            return d
        emb = emb[:n1]
        tree = cKDTree(emb)
        dists, idx = tree.query(emb, k=2)
        dd = dists[:, 1]
        nn = idx[:, 1]
        extra = np.abs(sig[d * tau: d * tau + n1] - sig[np.clip(nn + d * tau, 0, len(sig) - 1)])
        dd_safe = np.where(dd == 0, 1e-10, dd)
        d1 = np.sqrt(dd ** 2 + extra ** 2)
        fnn = (extra / dd_safe > rt) | ((d1 / (ra + 1e-10)) > ra_thresh)
        if fnn.mean() < 0.05:
            return d
    return max_dim

def extract_rqa_features(sig):
    features = {k: 0.0 for k in ["DET", "LAM", "TT", "L_max", "ENTR", "Clustering", "Efficiency", "Path_Length"]}
    frames = []
    for start in range(0, len(sig) - FRAME_LEN + 1, HOP_LEN):
        f = sig[start: start + FRAME_LEN]
        if np.sqrt(np.mean(f ** 2)) >= 0.01:
            frames.append(f)
    if not frames:
        return features
    
    frame_feats = []
    for frame in frames:
        tau = ami_tau(frame)
        dim = fnn_dim(frame, tau)
        if len(frame) < (dim - 1) * tau + 1:
            continue
        feat = {}
        try:
            # Wrap the pyunicorn calls to block all terminal spam
            with suppress_stdout(), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                
                rp = RecurrencePlot(time_series=frame, dim=dim, tau=tau, metric="euclidean", normalize=False, recurrence_rate=RECURRENCE_RATE)
                feat["DET"] = rp.determinism()
                feat["LAM"] = rp.laminarity()
                feat["TT"] = rp.trapping_time()
                feat["L_max"] = rp.max_diaglength()
                feat["ENTR"] = rp.diag_entropy()
                
                rn = RecurrenceNetwork(time_series=frame, dim=dim, tau=tau, metric="euclidean", normalize=False, recurrence_rate=RECURRENCE_RATE)
                feat["Clustering"] = rn.global_clustering()
                feat["Efficiency"] = rn.global_efficiency()
                feat["Path_Length"] = rn.average_path_length()
        except:
            continue
        
        valid_feat = {k: (v if np.isfinite(v) else 0.0) for k, v in feat.items()}
        if valid_feat:
            frame_feats.append(valid_feat)
            
    if frame_feats:
        for k in features.keys():
            features[k] = np.mean([f.get(k, 0.0) for f in frame_feats])
    return features

def extract_all_subjects(meta, tasks):
    os.makedirs(FEATURE_CACHE_DIR, exist_ok=True)
    X_list, y_list, groups = [], [], []
    total_subjects = len(meta)
    
    print(f"Starting feature extraction for {total_subjects} subjects...")
    
    for idx, row in meta.iterrows():
        code = row["code"]
        print(f"  [{idx + 1}/{total_subjects}] Processing {code}...") # Progress tracker
        
        wavs = []
        for t in tasks:
            wavs.extend(find_wavs(DATA_ROOT, t, code))
        if not wavs:
            print(f"    -> No audio files found for {code}, skipping.")
            continue
        
        subject_feats = []
        for w in wavs:
            cache_path = os.path.join(FEATURE_CACHE_DIR, f"{os.path.basename(w)}.npz")
            if os.path.exists(cache_path):
                data = np.load(cache_path, allow_pickle=True)
                subject_feats.append(data["features"].item())
            else:
                sig = preprocess_audio(w)
                if sig is not None:
                    feats = extract_rqa_features(sig)
                    np.savez_compressed(cache_path, features=feats)
                    subject_feats.append(feats)
                    
        if subject_feats:
            avg_feats = {k: np.mean([f[k] for f in subject_feats]) for k in subject_feats[0].keys()}
            X_list.append(list(avg_feats.values()))
            y_list.append(row["m_fda"])
            groups.append(code)
            
    print("\nFeature extraction complete. Moving to model training...\n")
    return np.array(X_list), np.array(y_list), np.array(groups), list(subject_feats[0].keys()) if X_list else []

def get_models():
    models = {
        "RBF-SVR": SVR(kernel="rbf"),
        "RandomForest": RandomForestRegressor(random_state=42)
    }
    grids = {
        "RBF-SVR": {"model__C": [0.1, 1.0, 10.0, 100.0], "model__gamma": ["scale", 0.01, 0.1]},
        "RandomForest": {"model__n_estimators": [50, 100, 200], "model__max_depth": [None, 5, 10]}
    }
    if "xgboost" in sys.modules:
        models["XGBoost"] = XGBRegressor(random_state=42)
        grids["XGBoost"] = {"model__n_estimators": [50, 100], "model__learning_rate": [0.01, 0.1], "model__max_depth": [3, 5]}
    return models, grids

def run_pipeline():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    meta = load_metadata(METADATA_PATH)
    X, y, groups, feat_names = extract_all_subjects(meta, SPEECH_TASKS)
    
    if len(X) < 5:
        return
        
    models, grids = get_models()
    logo = LeaveOneGroupOut()
    
    for name, base_model in models.items():
        y_true, y_pred = [], []
        for train_idx, test_idx in logo.split(X, y, groups):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]
            
            pipe = Pipeline([
                ("scaler", RobustScaler()),
                ("model", base_model)
            ])
            
            inner_cv = GroupKFold(n_splits=min(5, len(np.unique(groups[train_idx]))))
            gs = GridSearchCV(pipe, param_grid=grids[name], cv=inner_cv, scoring="neg_mean_squared_error", n_jobs=-1)
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gs.fit(X_tr, y_tr, groups=groups[train_idx])
                
            preds = gs.predict(X_te)
            y_true.extend(y_te)
            y_pred.extend(np.clip(preds, y_tr.min(), y_tr.max()))
            
        rho, _ = spearmanr(y_true, y_pred)
        r, _ = pearsonr(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        
        print(f"Model: {name}")
        print(f"  Spearman rho: {rho:.4f}")
        print(f"  Pearson r:    {r:.4f}")
        print(f"  RMSE:         {rmse:.4f}")
        print(f"  MAE:          {mae:.4f}\n")
        
        if name in ["RandomForest", "XGBoost"]:
            pipe.fit(X, y)
            importances = pipe.named_steps["model"].feature_importances_
            top_idx = np.argsort(importances)[::-1]
            print(f"  Top Features for {name}:")
            for i in range(min(5, len(feat_names))):
                print(f"    {feat_names[top_idx[i]]}: {importances[top_idx[i]]:.4f}")
            print()

if __name__ == "__main__":
    run_pipeline()