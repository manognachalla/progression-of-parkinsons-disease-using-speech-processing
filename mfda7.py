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
from sklearn.linear_model import Lasso, ElasticNet, BayesianRidge, Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import LeaveOneGroupOut, GridSearchCV, GroupKFold, LeaveOneOut
from sklearn.pipeline import Pipeline

try:
    from pyunicorn.timeseries import RecurrencePlot, RecurrenceNetwork
except ImportError:
    pass

try:
    import parselmouth
    from parselmouth.praat import call as praat_call
except ImportError:
    pass

DATA_ROOT = "/Users/manogna/Downloads/PC-GITA_per_task_44100Hz/PC-GITA_per_task_44100Hz"
SPEECH_TASKS = ["Vowels", "modulated vowels", "DDK analysis", "monologue", "read text"]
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
        f"{task}/PD/*/{code}*.wav",
        f"{task}/*/sin normalizar/pd/{code}*.wav",
        f"{task}/*/sin normalizar/PD/{code}*.wav",
        f"{task}/sin normalizar/pd/{code}*.wav",
        f"{task}/sin normalizar/PD/{code}*.wav"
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
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='bandpass')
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

def extract_praat_features(wav_path):
    result = [0.0] * 9
    if "parselmouth" not in sys.modules:
        return result
    try:
        snd = parselmouth.Sound(wav_path)
        pitch = snd.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=300.0)
        f0_vals = pitch.selected_array['frequency']
        f0_vals = f0_vals[f0_vals > 0]
        if len(f0_vals) > 1:
            result[0] = float(np.mean(f0_vals))
            result[1] = float(np.std(f0_vals))
            
        pp = praat_call(snd, "To PointProcess (periodic, cc)", 75.0, 300.0)
        result[2] = float(praat_call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
        result[3] = float(praat_call(pp, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3))
        result[4] = float(praat_call(pp, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3))
        result[5] = float(praat_call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
        result[6] = float(praat_call([snd, pp], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
        result[7] = float(praat_call([snd, pp], "Get shimmer (apq5)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
        
        harm = praat_call(snd, "To Harmonicity (cc)", 0.01, 75.0, 0.1, 1.0)
        hnr_val = praat_call(harm, "Get mean", 0, 0)
        if np.isfinite(hnr_val):
            result[8] = float(hnr_val)
    except:
        pass
        
    return [v if np.isfinite(v) else 0.0 for v in result]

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
    feat = [0.0] * 8
    tau = ami_tau(frame)
    dim = fnn_dim(frame, tau)
    if len(frame) >= (dim - 1) * tau + 1:
        try:
            with suppress_stdout(), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rp = RecurrencePlot(time_series=frame, dim=dim, tau=tau, metric="euclidean", normalize=False, recurrence_rate=RECURRENCE_RATE)
                feat[0] = rp.determinism()
                feat[1] = rp.laminarity()
                feat[2] = rp.trapping_time()
                feat[3] = rp.max_diaglength()
                feat[4] = rp.diag_entropy()
                
                rn = RecurrenceNetwork(time_series=frame, dim=dim, tau=tau, metric="euclidean", normalize=False, recurrence_rate=RECURRENCE_RATE)
                feat[5] = rn.global_clustering()
                feat[6] = rn.global_efficiency()
                feat[7] = rn.average_path_length()
        except:
            pass
    return [v if np.isfinite(v) else 0.0 for v in feat]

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

def extract_recording_features(wav_path):
    sig = preprocess_audio(wav_path)
    if sig is None or len(sig) == 0:
        return None
        
    frames = [sig[i: i + FRAME_LEN] for i in range(0, len(sig) - FRAME_LEN + 1, HOP_LEN)]
    if not frames:
        return None
        
    rms_vals = [np.sqrt(np.mean(f ** 2)) for f in frames]
    dynamic_thresh = np.percentile(rms_vals, 90) * 0.1
    
    frame_feats = []
    for f, r in zip(frames, rms_vals):
        if r >= dynamic_thresh:
            frame_feats.append(extract_frame_features(f))
            
    if not frame_feats:
        return None
        
    func_vec = get_functionals(np.array(frame_feats))
    praat_vec = np.array(extract_praat_features(wav_path))
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mfccs = librosa.feature.mfcc(y=sig, sr=TARGET_SR, n_mfcc=13, n_fft=min(512, len(sig)), hop_length=HOP_LEN)
        mfcc_mean = np.mean(mfccs, axis=1)
        mfcc_std = np.std(mfccs, axis=1)
        
    return np.concatenate([func_vec, praat_vec, mfcc_mean, mfcc_std])

def build_task_dataset(meta, task):
    os.makedirs(FEATURE_CACHE_DIR, exist_ok=True)
    X, y, groups = [], [], []
    for _, row in meta.iterrows():
        code = row["code"]
        wavs = find_wavs(DATA_ROOT, task, code)
        for w in wavs:
            file_id = os.path.basename(w)
            cache_path = os.path.join(FEATURE_CACHE_DIR, f"{file_id}.npz")
            if os.path.exists(cache_path):
                rec_vec = np.load(cache_path)["vec"]
            else:
                rec_vec = extract_recording_features(w)
                if rec_vec is not None:
                    np.savez_compressed(cache_path, vec=rec_vec)
            
            if rec_vec is not None:
                final_vec = np.concatenate([rec_vec, [row["age"], row["gender"]]])
                X.append(final_vec)
                y.append(row["m_fda"])
                groups.append(code)
    
    if len(X) == 0:
        return None
    return np.array(X), np.array(y), np.array(groups)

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

def evaluate_task(X, y, groups):
    models, grids = get_models(X.shape[1])
    logo = LeaveOneGroupOut()
    task_results = {}
    
    unique_groups = np.unique(groups)
    
    for name, base_model in models.items():
        oof_preds = {g: [] for g in unique_groups}
        oof_targets = {g: 0 for g in unique_groups}
        
        for train_idx, test_idx in logo.split(X, y, groups):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]
            test_group = groups[test_idx][0]
            oof_targets[test_group] = y_te[0]
            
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
                
            oof_preds[test_group] = np.mean(np.clip(preds, y_tr.min(), y_tr.max()))
            
        y_true = [oof_targets[g] for g in unique_groups]
        y_pred = [oof_preds[g] for g in unique_groups]
        rho, _ = spearmanr(y_true, y_pred)
        task_results[name] = {"rho": rho, "y_pred": oof_preds, "y_true": oof_targets}
        
    best_model_name = max(task_results, key=lambda k: task_results[k]["rho"])
    return task_results[best_model_name]

def run_pipeline():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    meta = load_metadata(METADATA_PATH)
    
    task_predictions = {}
    all_subjects = set(meta["code"].tolist())
    
    for task in SPEECH_TASKS:
        sys.stdout.write(f"\rExtracting and modeling task: {task}...         ")
        sys.stdout.flush()
        dataset = build_task_dataset(meta, task)
        if dataset is not None:
            X, y, groups = dataset
            if len(np.unique(groups)) >= 5:
                best_model_res = evaluate_task(X, y, groups)
                task_predictions[task] = best_model_res["y_pred"]
                print(f"\n  Task: {task} | Best Base Rho: {best_model_res['rho']:.4f}")

    if len(task_predictions) < 2:
        print("\nNot enough valid tasks for Late Fusion.")
        return

    common_subjects = sorted(list(set.intersection(*(set(preds.keys()) for preds in task_predictions.values()))))
    
    if len(common_subjects) < 5:
        print("\nInsufficient overlapping subjects for fusion.")
        return
        
    meta_X = []
    y_true = []
    task_list = list(task_predictions.keys())
    
    # First subject to grab true targets
    first_task = task_list[0]
    raw_dataset = build_task_dataset(meta, first_task)
    true_dict = dict(zip(raw_dataset[2], raw_dataset[1]))
    
    for subj in common_subjects:
        meta_X.append([task_predictions[t][subj] for t in task_list])
        y_true.append(true_dict[subj])
        
    meta_X = np.array(meta_X)
    y_true = np.array(y_true)
    
    loo = LeaveOneOut()
    y_pred_fusion = np.zeros(len(y_true))
    
    for tr, te in loo.split(meta_X):
        meta_model = Ridge(positive=True, alpha=1.0)
        meta_model.fit(meta_X[tr], y_true[tr])
        y_pred_fusion[te] = meta_model.predict(meta_X[te])
        
    fused_rho, _ = spearmanr(y_true, y_pred_fusion)
    fused_r, _ = pearsonr(y_true, y_pred_fusion)
    fused_rmse = np.sqrt(mean_squared_error(y_true, y_pred_fusion))
    fused_mae = mean_absolute_error(y_true, y_pred_fusion)
    
    print("\n" + "=" * 40)
    print("  MULTI-TASK LATE FUSION (Stacking)")
    print("=" * 40)
    print(f"  Fused Tasks:  {task_list}")
    print(f"  Spearman rho: {fused_rho:.4f}")
    print(f"  Pearson r:    {fused_r:.4f}")
    print(f"  RMSE:         {fused_rmse:.4f}")
    print(f"  MAE:          {fused_mae:.4f}")

if __name__ == "__main__":
    run_pipeline()