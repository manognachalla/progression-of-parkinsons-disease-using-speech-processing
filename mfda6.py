import os
import sys
import glob
import warnings
import uuid
from contextlib import contextmanager
import numpy as np
import pandas as pd
from math import gcd
import librosa
from scipy.io import wavfile
from scipy.signal import resample_poly, butter, filtfilt
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, pearsonr, skew, kurtosis
from sklearn.svm import SVR
from sklearn.linear_model import Lasso, ElasticNet, BayesianRidge
from sklearn.cross_decomposition import PLSRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import LeaveOneGroupOut, GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline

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
RUN_ID = uuid.uuid4().hex[:8]
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"run_{RUN_ID}")
FEATURE_CACHE_DIR = os.path.join(RESULTS_DIR, "fresh_cache")

@contextmanager
def suppress_stdout():
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout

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
            gender = 1.0 if str(row.iloc[4]).strip().upper() == "M" else 0.0
            age = float(row.iloc[5]) if not pd.isna(row.iloc[5]) else 0.0
            records.append({"code": code, "m_fda": m_fda, "gender": gender, "age": age})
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
        common = gcd(int(fs), int(TARGET_SR))
        sig = resample_poly(sig, TARGET_SR // common, fs // common)
    b, a = butter_bandpass(LOWCUT, HIGHCUT, TARGET_SR)
    sig = filtfilt(b, a, sig)
    peak = np.max(np.abs(sig))
    if peak > 0:
        sig /= peak
    return sig

def _estimate_f0_period(sig, sr, f0_min=75, f0_max=300):
    s = sig - np.mean(sig)
    norm = np.dot(s, s)
    if norm < 1e-10:
        return 0, None
    min_p = max(1, int(sr / f0_max))
    max_p = min(len(s) - 1, int(sr / f0_min))
    if min_p >= max_p:
        return 0, None
    acf = np.correlate(s, s, mode='full')[len(s) - 1:]
    acf /= norm
    peak_idx = int(np.argmax(acf[min_p: max_p + 1]))
    period = peak_idx + min_p
    if acf[period] > 0.30:
        return period, acf
    return 0, acf

def _jitter(sig, sr, period=None):
    if period is None:
        period, _ = _estimate_f0_period(sig, sr)
    if period == 0 or period * 2 >= len(sig):
        return 0.0
    local_p = []
    for start in range(0, len(sig) - 2 * period, period):
        seg = sig[start: start + 2 * period]
        sc = seg - seg.mean()
        sub = np.correlate(sc, sc, mode='full')
        half = len(sub) // 2
        lo, hi = max(1, period - 10), min(2 * period - 1, period + 10)
        if hi <= lo or half + hi >= len(sub):
            continue
        local_p.append(int(np.argmax(sub[half + lo: half + hi])) + lo)
    if len(local_p) < 2:
        return 0.0
    mp = np.mean(local_p)
    return float(np.mean(np.abs(np.diff(local_p))) / mp) if mp > 0 else 0.0

def _shimmer(sig, sr, period=None):
    if period is None:
        period, _ = _estimate_f0_period(sig, sr)
    if period == 0 or period >= len(sig):
        return 0.0
    amps = [np.max(np.abs(sig[s: s + period])) for s in range(0, len(sig) - period, period)]
    if len(amps) < 2:
        return 0.0
    a = np.array(amps)
    ma = np.mean(a)
    return float(np.mean(np.abs(np.diff(a))) / ma) if ma > 0 else 0.0

def _hnr(sig, sr, period=None, acf=None):
    if period is None:
        period, acf = _estimate_f0_period(sig, sr)
    if period == 0 or acf is None:
        return 0.0
    r0 = acf[0]
    if r0 <= 0 or period >= len(acf):
        return 0.0
    rT = acf[period]
    if rT <= 0 or (r0 - rT) <= 0:
        return 0.0
    return float(10.0 * np.log10(rT / (r0 - rT)))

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

def extract_frame_features(frame):
    feat = {}
    period, acf = _estimate_f0_period(frame, TARGET_SR)
    feat["Jitter"] = _jitter(frame, TARGET_SR, period)
    feat["Shimmer"] = _shimmer(frame, TARGET_SR, period)
    feat["HNR"] = _hnr(frame, TARGET_SR, period, acf)
    feat["ZCR"] = float(np.sum(np.abs(np.diff(np.sign(frame)))) / (2 * max(len(frame), 1)))
    feat["RMS"] = float(np.sqrt(np.mean(frame ** 2)))
    
    rqa_keys = ["DET", "LAM", "TT", "L_max", "ENTR", "Clustering", "Efficiency", "Path_Length"]
    for k in rqa_keys:
        feat[k] = 0.0
        
    tau = ami_tau(frame)
    dim = fnn_dim(frame, tau)
    if len(frame) >= (dim - 1) * tau + 1:
        try:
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
            pass
            
    for k, v in feat.items():
        if not np.isfinite(v):
            feat[k] = 0.0
    return feat

def get_functionals(arr):
    if len(arr) == 0:
        return np.zeros(0)
    res = []
    res.extend(np.mean(arr, axis=0))
    res.extend(np.std(arr, axis=0))
    res.extend(np.percentile(arr, 10, axis=0))
    res.extend(np.percentile(arr, 90, axis=0))
    res.extend(np.nan_to_num(skew(arr, axis=0, nan_policy='omit')))
    res.extend(np.nan_to_num(kurtosis(arr, axis=0, nan_policy='omit')))
    res.extend(np.percentile(arr, 90, axis=0) - np.percentile(arr, 10, axis=0))
    return np.array(res)

def extract_subject_data(wavs):
    all_frame_feats = []
    mfcc_means = []
    mfcc_stds = []
    
    for w in wavs:
        sig = preprocess_audio(w)
        if sig is None or len(sig) == 0:
            continue
            
        frames = [sig[i: i + FRAME_LEN] for i in range(0, len(sig) - FRAME_LEN + 1, HOP_LEN)]
        if not frames:
            continue
            
        rms_vals = [np.sqrt(np.mean(f ** 2)) for f in frames]
        dynamic_thresh = np.percentile(rms_vals, 90) * 0.1
        
        for f, r in zip(frames, rms_vals):
            if r >= dynamic_thresh:
                all_frame_feats.append(list(extract_frame_features(f).values()))
                
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mfccs = librosa.feature.mfcc(y=sig, sr=TARGET_SR, n_mfcc=13, n_fft=min(512, len(sig)), hop_length=HOP_LEN)
            mfcc_means.append(np.mean(mfccs, axis=1))
            mfcc_stds.append(np.std(mfccs, axis=1))
            
    if not all_frame_feats:
        return None
        
    frame_matrix = np.array(all_frame_feats)
    functional_vec = get_functionals(frame_matrix)
    
    m_mean = np.mean(mfcc_means, axis=0) if mfcc_means else np.zeros(13)
    m_std = np.mean(mfcc_stds, axis=0) if mfcc_stds else np.zeros(13)
    
    return np.concatenate([functional_vec, m_mean, m_std])

def extract_all_subjects(meta, tasks):
    os.makedirs(FEATURE_CACHE_DIR, exist_ok=True)
    X_list, y_list, groups = [], [], []
    total = len(meta)
    
    print(f"Starting Phase 1-4 Feature Extraction for {total} subjects...")
    
    for idx, row in meta.iterrows():
        code = row["code"]
        sys.stdout.write(f"\r  Processing {code} [{idx + 1}/{total}]")
        sys.stdout.flush()
        
        wavs = []
        for t in tasks:
            wavs.extend(find_wavs(DATA_ROOT, t, code))
        if not wavs:
            continue
            
        cache_path = os.path.join(FEATURE_CACHE_DIR, f"{code}_features.npz")
        if os.path.exists(cache_path):
            data = np.load(cache_path)
            subject_vec = data["vec"]
        else:
            subject_vec = extract_subject_data(wavs)
            if subject_vec is not None:
                np.savez_compressed(cache_path, vec=subject_vec)
                
        if subject_vec is not None:
            final_vec = np.concatenate([subject_vec, [row["age"], row["gender"]]])
            X_list.append(final_vec)
            y_list.append(row["m_fda"])
            groups.append(code)
            
    print("\nFeature extraction complete. Initiating ML Pipeline...\n")
    return np.array(X_list), np.array(y_list), np.array(groups)

def get_models(n_features):
    models = {
        "LASSO": Lasso(max_iter=10000, random_state=42),
        "Linear-SVR": SVR(kernel="linear"),
        "RBF-SVR": SVR(kernel="rbf"),
        "LRR": ElasticNet(max_iter=10000, random_state=42),
        "KRR": KernelRidge(kernel="rbf"),
        "BRR": BayesianRidge(max_iter=500),
        "PLS": PLSRegression(scale=False)
    }
    
    max_comp = min(15, max(1, int(n_features * 0.5)))
    
    grids = {
        "LASSO": {"model__alpha": [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]},
        "Linear-SVR": {"model__C": [0.01, 0.1, 1.0, 10.0, 100.0], "model__epsilon": [0.01, 0.1, 0.5]},
        "RBF-SVR": {"model__C": [0.1, 1.0, 10.0, 100.0], "model__gamma": ["scale", 0.001, 0.01, 0.1]},
        "LRR": {"model__alpha": [0.001, 0.01, 0.1, 0.5, 1.0], "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]},
        "KRR": {"model__alpha": [0.001, 0.01, 0.1, 1.0, 10.0], "model__gamma": ["scale", 0.001, 0.01, 0.1]},
        "BRR": {},
        "PLS": {"model__n_components": [c for c in [3, 5, 7, 10, 15] if c <= max_comp] or [max_comp]}
    }
    return models, grids

def run_pipeline():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    meta = load_metadata(METADATA_PATH)
    X, y, groups = extract_all_subjects(meta, SPEECH_TASKS)
    
    if len(X) < 5:
        return
        
    models, grids = get_models(X.shape[1])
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
            
            if grids[name]:
                inner_cv = GroupKFold(n_splits=min(5, len(np.unique(groups[train_idx]))))
                gs = GridSearchCV(pipe, param_grid=grids[name], cv=inner_cv, scoring="neg_mean_squared_error", n_jobs=-1)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    gs.fit(X_tr, y_tr, groups=groups[train_idx])
                preds = np.ravel(gs.predict(X_te))
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pipe.fit(X_tr, y_tr)
                preds = np.ravel(pipe.predict(X_te))
                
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

if __name__ == "__main__":
    run_pipeline()