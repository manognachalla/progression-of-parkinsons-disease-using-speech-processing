import os
import sys
import glob
import warnings
import copy
import concurrent.futures

# unicode for windows
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    sys.stderr = io.TextIOWrapper(
        sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True)

import numpy as np
import pandas as pd
from math import gcd
from datetime import datetime
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.stats import spearmanr, pearsonr, skew as _scipy_skew, kurtosis as _scipy_kurtosis
from scipy.fftpack import dct
from scipy.spatial import cKDTree

from sklearn.svm import SVR
from sklearn.linear_model import Lasso, ElasticNet, BayesianRidge
from sklearn.cross_decomposition import PLSRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import Pipeline

try:
    from pyunicorn.timeseries import RecurrencePlot, RecurrenceNetwork
    _PYUNICORN_AVAILABLE = True
except ImportError:
    _PYUNICORN_AVAILABLE = False
    print("[Warning] pyunicorn not found — nonlinear (RQA/RN) features skipped.")

try:
    import parselmouth
    from parselmouth.praat import call as praat_call
    _PARSELMOUTH_AVAILABLE = True
except ImportError:
    _PARSELMOUTH_AVAILABLE = False
    print("[Warning] parselmouth not found — using ACF-based Jitter/Shimmer (less accurate).")

# ==============================================================================
# CONFIGURATION
# ==============================================================================
# ← VERIFY THIS PATH MATChes YOUR MACHINE
DATA_ROOT      = "/Users/manogna/Downloads/PC-GITA_per_task_44100Hz/PC-GITA_per_task_44100Hz"
SPEECH_TASKS   = ["DDK analysis", "read text", "monologue", "modulated vowels", "Vowels", "sentences", "sentences2", "Words"]
METADATA_PATH  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PCGITA_metadata.xlsx")

TARGET_SR      = 16000
FRAME_LEN_MS   = 30
FRAME_OVERLAP  = 0.50
RECURRENCE_RATE = 0.05
SILENCE_THRESH = 0.01

Z_CLIP = 5.0
RESULTS_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "fresh_run")
FEATURE_CACHE_DIR = os.path.join(RESULTS_DIR, "feature_cache")

FRAME_LEN = int(FRAME_LEN_MS / 1000 * TARGET_SR)
HOP_LEN   = int(FRAME_LEN * (1 - FRAME_OVERLAP))

_N_MFCC = 13
_CACHE_VER = (f"v{FRAME_LEN_MS}ms"
              f"_{int(FRAME_OVERLAP*100)}ov"
              f"_{'rqa' if _PYUNICORN_AVAILABLE else 'norqa'}"
              f"_{'praat' if _PARSELMOUTH_AVAILABLE else 'npraat'}"
              f"_{_N_MFCC}mfcc_v6_7func")

# ==============================================================================
# MODEL CONFIGURATION
# ==============================================================================
def _get_models():
    """Base estimators wrapped with SelectKBest for distance-based models."""
    return {
        "LASSO":      Lasso(max_iter=10000),
        "Linear-SVR": Pipeline([("select", SelectKBest(score_func=f_regression)), ("model", SVR(kernel="linear"))]),
        "RBF-SVR":    Pipeline([("select", SelectKBest(score_func=f_regression)), ("model", SVR(kernel="rbf"))]),
        "LRR":        ElasticNet(max_iter=10000),
        "KRR":        Pipeline([("select", SelectKBest(score_func=f_regression)), ("model", KernelRidge(kernel="rbf"))]),
        "BRR":        BayesianRidge(max_iter=500),
        "PLS":        PLSRegression(n_components=10, scale=False),
    }

def _get_param_grids():
    """Hyperparameter search spaces including dynamic feature counts."""
    return {
        "LASSO":      {"model__alpha":    [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]},
        "Linear-SVR": {"select__k":       [10, 20, 50, 100],
                       "model__C":        [0.01, 0.1, 1.0, 10.0, 100.0],
                       "model__epsilon":  [0.01, 0.1, 0.5]},
        "RBF-SVR":    {"select__k":       [10, 20, 50, 100],
                       "model__C":        [0.1, 1.0, 10.0, 100.0],
                       "model__gamma":    ["scale", "auto", 0.001, 0.01, 0.1],
                       "model__epsilon":  [0.01, 0.1, 0.5]},
        "LRR":        {"model__alpha":    [0.001, 0.01, 0.1, 0.5, 1.0],
                       "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]},
        "KRR":        {"select__k":       [10, 20, 50, 100],
                       "model__alpha":    [0.001, 0.01, 0.1, 1.0, 10.0],
                       "model__gamma":    ["scale", 0.001, 0.01, 0.1]},
        "BRR":        {},
        "PLS":        {"model__n_components": [3, 5, 7, 10, 15, 20]},
    }

class TeeLogger:
    def __init__(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self._terminal = sys.stdout
        self._log = open(filepath, "w", encoding="utf-8", buffering=1)
        self.filepath = filepath

    def write(self, msg):
        self._log.write(msg)
        try:
            self._terminal.write(msg)
        except (UnicodeEncodeError, UnicodeDecodeError):
            safe = msg.encode("ascii", errors="replace").decode("ascii")
            self._terminal.write(safe)

    def flush(self):
        self._terminal.flush()
        self._log.flush()

    def close(self):
        sys.stdout = self._terminal
        self._log.close()

# ==============================================================================
# AUDIO PROCESSING & FEATURES
# ==============================================================================
def _resample(signal, orig_sr, target_sr):
    if orig_sr == target_sr:
        return signal
    common = gcd(int(orig_sr), int(target_sr))
    return resample_poly(signal, target_sr // common, orig_sr // common)

def load_wav(wav_path, target_sr=TARGET_SR):
    try:
        fs, sig = wavfile.read(wav_path)
    except Exception as e:
        print(f"  [WARN] Cannot read {os.path.basename(wav_path)}: {e}")
        return None
    sig = sig.astype(np.float64)
    if sig.ndim > 1:
        sig = sig[:, 0]
    sig = _resample(sig, fs, target_sr)
    peak = np.max(np.abs(sig))
    if peak > 0:
        sig /= peak
    return sig

def split_frames(signal, frame_len=FRAME_LEN, hop_len=HOP_LEN):
    frames = []
    for start in range(0, len(signal) - frame_len + 1, hop_len):
        f = signal[start: start + frame_len]
        if np.sqrt(np.mean(f ** 2)) >= SILENCE_THRESH:
            frames.append(f)
    return frames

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
        sc  = seg - seg.mean()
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

def _f0_stats(sig, sr, period=None):
    if period is None:
        period, _ = _estimate_f0_period(sig, sr)
    if period == 0:
        return 0.0, 0.0
    f0 = sr / period
    window = FRAME_LEN // 4
    periods = []
    for start in range(0, len(sig) - window, window):
        p, _ = _estimate_f0_period(sig[start: start + window], sr)
        if p > 0:
            periods.append(sr / p)
    if len(periods) < 2:
        return float(f0), 0.0
    return float(np.mean(periods)), float(np.std(periods))

def _ami_tau(sig, max_tau=50, bins=10):
    n = len(sig)
    amis = []
    for tau in range(1, min(max_tau, n // 4) + 1):
        x, y = sig[:-tau], sig[tau:]
        h2d, _, _ = np.histogram2d(x, y, bins=bins)
        pxy = h2d / float(h2d.sum())
        px  = pxy.sum(axis=1, keepdims=True)
        py  = pxy.sum(axis=0, keepdims=True)
        denom = px * py
        nz = (pxy > 0) & (denom > 0)
        amis.append(float(np.sum(pxy[nz] * np.log2(pxy[nz] / denom[nz]))))
    for i in range(1, len(amis) - 1):
        if amis[i] < amis[i - 1] and amis[i] < amis[i + 1]:
            return i + 1
    return max(1, int(np.argmin(amis)) + 1)

def _fnn_dim(sig, tau, max_dim=8, rt=15.0, ra_thresh=2.0):
    ra = np.std(sig)
    for d in range(1, max_dim + 1):
        n = len(sig) - d * tau
        if n < 10:
            return d
        emb  = np.array([sig[i: i + d * tau: tau] for i in range(n)])
        n1   = len(sig) - (d + 1) * tau
        if n1 < 10:
            return d
        emb  = emb[:n1]
        tree = cKDTree(emb)
        dists, idx = tree.query(emb, k=2)
        dd  = dists[:, 1]
        nn  = idx[:, 1]
        extra = np.abs(sig[d * tau: d * tau + n1] -
                       sig[np.clip(nn + d * tau, 0, len(sig) - 1)])
        dd_safe = np.where(dd == 0, 1e-10, dd)
        d1  = np.sqrt(dd ** 2 + extra ** 2)
        fnn = (extra / dd_safe > rt) | ((d1 / (ra + 1e-10)) > ra_thresh)
        if fnn.mean() < 0.05:
            return d
    return max_dim

def extract_frame_features(frame, sr=TARGET_SR, n_mfcc=13):
    feats = {}
    period, acf = _estimate_f0_period(frame, sr)

    feats["Jitter"]  = _jitter(frame, sr, period=period)
    feats["Shimmer"] = _shimmer(frame, sr, period=period)
    feats["HNR"]     = _hnr(frame, sr, period=period, acf=acf)
    f0_mean, f0_std  = _f0_stats(frame, sr, period=period)
    feats["F0_mean"] = f0_mean
    feats["F0_std"]  = f0_std
    feats["Voiced_Frac"] = float(period > 0) 
    feats["ZCR"] = float(np.sum(np.abs(np.diff(np.sign(frame)))) / (2 * max(len(frame), 1)))
    feats["RMS"] = float(np.sqrt(np.mean(frame ** 2)))

    if _PYUNICORN_AVAILABLE:
        rqa_keys = ["RR","DET","LAM","L_max","L_mean","V_max","V_mean","TT","ENTR",
                    "Avg_Degree","Transitivity","Global_Clustering","Local_Clustering",
                    "Density","Assortativity","Avg_Path_Length","Efficiency"]
        for k in rqa_keys:
            feats[k] = 0.0
            
        if period > 0:
            tau = _ami_tau(frame)
            dim = _fnn_dim(frame, tau)
            min_len = (dim - 1) * tau + 1
            if len(frame) >= min_len:
                try:
                    rp = RecurrencePlot(
                        time_series=frame, dim=dim, tau=tau,
                        metric="euclidean", normalize=False,
                        recurrence_rate=RECURRENCE_RATE, silence_level=2)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        for k, v in {
                            "RR": rp.recurrence_rate(), "DET": rp.determinism(),
                            "LAM": rp.laminarity(),     "L_max": rp.max_diaglength(),
                            "L_mean": rp.average_diaglength(), "V_max": rp.max_vertlength(),
                            "V_mean": rp.average_vertlength(), "TT": rp.trapping_time(),
                            "ENTR": rp.diag_entropy(),
                        }.items():
                            if np.isfinite(v): feats[k] = float(v)
                except Exception:
                    pass
                
                try:
                    rn = RecurrenceNetwork(
                        time_series=frame, dim=dim, tau=tau,
                        metric="euclidean", normalize=False,
                        recurrence_rate=RECURRENCE_RATE, silence_level=2)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        for k, v in {
                            "Avg_Degree": float(np.mean(rn.degree())),
                            "Transitivity": rn.transitivity(),
                            "Global_Clustering": rn.global_clustering(),
                            "Local_Clustering": float(np.mean(rn.local_clustering())),
                            "Density": rn.link_density,
                            "Assortativity": rn.assortativity(),
                            "Avg_Path_Length": rn.average_path_length(),
                            "Efficiency": rn.global_efficiency(),
                        }.items():
                            if np.isfinite(v): feats[k] = float(v)
                except Exception:
                    pass

    return feats


def _praat_voice_features(wav_path, sr=TARGET_SR):
    result = {
        "Praat_F0_mean":        0.0, "Praat_F0_std":         0.0, "Praat_Jitter_local":   0.0,
        "Praat_Jitter_RAP":     0.0, "Praat_Jitter_PPQ5":    0.0, "Praat_Shimmer_local":  0.0,
        "Praat_Shimmer_APQ3":   0.0, "Praat_Shimmer_APQ5":   0.0, "Praat_Shimmer_APQ11":  0.0,
        "Praat_HNR":            0.0,
    }
    if not _PARSELMOUTH_AVAILABLE:
        return result
    try:
        snd = parselmouth.Sound(wav_path)
        pitch = snd.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=300.0)
        f0_vals = pitch.selected_array['frequency']
        f0_vals = f0_vals[f0_vals > 0]
        if len(f0_vals) > 1:
            result["Praat_F0_mean"] = float(np.mean(f0_vals))
            result["Praat_F0_std"]  = float(np.std(f0_vals))

        pp = praat_call(snd, "To PointProcess (periodic, cc)", 75.0, 300.0)
        result["Praat_Jitter_local"] = float(praat_call(pp, "Get jitter (local)",  0, 0, 0.0001, 0.02, 1.3))
        result["Praat_Jitter_RAP"]   = float(praat_call(pp, "Get jitter (rap)",    0, 0, 0.0001, 0.02, 1.3))
        result["Praat_Jitter_PPQ5"]  = float(praat_call(pp, "Get jitter (ppq5)",   0, 0, 0.0001, 0.02, 1.3))
        result["Praat_Shimmer_local"] = float(praat_call([snd, pp], "Get shimmer (local)",  0, 0, 0.0001, 0.02, 1.3, 1.6))
        result["Praat_Shimmer_APQ3"]  = float(praat_call([snd, pp], "Get shimmer (apq3)",   0, 0, 0.0001, 0.02, 1.3, 1.6))
        result["Praat_Shimmer_APQ5"]  = float(praat_call([snd, pp], "Get shimmer (apq5)",   0, 0, 0.0001, 0.02, 1.3, 1.6))
        result["Praat_Shimmer_APQ11"] = float(praat_call([snd, pp], "Get shimmer (apq11)",  0, 0, 0.0001, 0.02, 1.3, 1.6))

        harm = praat_call(snd, "To Harmonicity (cc)", 0.01, 75.0, 0.1, 1.0)
        hnr_val = praat_call(harm, "Get mean", 0, 0)
        if np.isfinite(hnr_val):
            result["Praat_HNR"] = float(hnr_val)

    except Exception:
        pass 

    for k in result:
        if not np.isfinite(result[k]):
            result[k] = 0.0
    return result

def extract_subject_features(wav_paths, sr=TARGET_SR, cache_key=None):
    if cache_key is not None:
        os.makedirs(FEATURE_CACHE_DIR, exist_ok=True)
        cache_path = os.path.join(FEATURE_CACHE_DIR, f"{cache_key}__{_CACHE_VER}.npz")
        if os.path.exists(cache_path):
            data = np.load(cache_path, allow_pickle=True)
            return data["vec"], list(data["keys"])

    import librosa
    n_mfcc = 13
    all_frame_feats, feat_keys = [], None
    per_file_mfcc_means, per_file_mfcc_stds = [], []
    per_file_dmfcc_means, per_file_dmfcc_stds = [], []
    per_file_sc_means, per_file_sc_stds = [], []
    per_file_sb_means, per_file_sb_stds = [], []
    per_file_sro_means, per_file_sro_stds = [], []
    per_file_praat, praat_keys = [], None

    for wav_path in wav_paths:
        signal = load_wav(wav_path, target_sr=sr)
        if signal is None or len(signal) == 0:
            continue

        for frame in split_frames(signal):
            fd = extract_frame_features(frame, sr=sr)
            if feat_keys is None:
                feat_keys = sorted(fd.keys())
            all_frame_feats.append([fd[k] for k in feat_keys])

        sig32 = signal.astype(np.float32)
        n_fft = min(512, len(sig32))
        if n_fft < 64:
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mfccs = librosa.feature.mfcc(y=sig32, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=160)
            n_f = mfccs.shape[1]
            if n_f >= 3:
                dw = min(9, n_f)
                dw = dw if dw % 2 == 1 else dw - 1
                delta = librosa.feature.delta(mfccs, width=dw)
            else:
                delta = np.zeros_like(mfccs)

            sc  = librosa.feature.spectral_centroid(y=sig32, sr=sr, n_fft=n_fft, hop_length=160)
            sb  = librosa.feature.spectral_bandwidth(y=sig32, sr=sr, n_fft=n_fft, hop_length=160)
            sro = librosa.feature.spectral_rolloff(y=sig32, sr=sr, n_fft=n_fft, hop_length=160)

        per_file_mfcc_means.append(np.mean(mfccs, axis=1))
        per_file_mfcc_stds.append(np.std(mfccs, axis=1))
        per_file_dmfcc_means.append(np.mean(delta, axis=1))
        per_file_dmfcc_stds.append(np.std(delta, axis=1))
        per_file_sc_means.append(np.mean(sc, axis=1))
        per_file_sc_stds.append(np.std(sc, axis=1))
        per_file_sb_means.append(np.mean(sb, axis=1))
        per_file_sb_stds.append(np.std(sb, axis=1))
        per_file_sro_means.append(np.mean(sro, axis=1))
        per_file_sro_stds.append(np.std(sro, axis=1))

        pf = _praat_voice_features(wav_path, sr)
        if praat_keys is None:
            praat_keys = sorted(pf.keys())
        per_file_praat.append([pf[k] for k in praat_keys])

    if not all_frame_feats or not per_file_mfcc_means:
        return None, None

    arr = np.array(all_frame_feats)
    frame_skew = _scipy_skew(arr, axis=0, nan_policy='omit')
    frame_kurt = _scipy_kurtosis(arr, axis=0, nan_policy='omit')
    frame_skew = np.where(np.isfinite(frame_skew), frame_skew, 0.0)
    frame_kurt = np.where(np.isfinite(frame_kurt), frame_kurt, 0.0)

    frame_functionals = [
        ("mean", np.mean(arr, axis=0)), ("std",  np.std(arr, axis=0)), ("p10",  np.percentile(arr, 10, axis=0)),
        ("p90",  np.percentile(arr, 90, axis=0)), ("skew", frame_skew), ("kurt", frame_kurt),
        ("iqr",  np.percentile(arr, 75, axis=0) - np.percentile(arr, 25, axis=0)),
    ]
    frame_vec  = np.concatenate([v for _, v in frame_functionals])
    frame_keys = [f"{k}_{suffix}" for suffix, _ in frame_functionals for k in feat_keys]

    def _cross_file(means_list, stds_list):
        m = np.array(means_list)
        s = np.array(stds_list)
        return np.concatenate([np.mean(m, axis=0), np.std(m,  axis=0), np.mean(s, axis=0), np.std(s,  axis=0)])

    mfcc_agg  = _cross_file(per_file_mfcc_means,  per_file_mfcc_stds)
    dmfcc_agg = _cross_file(per_file_dmfcc_means, per_file_dmfcc_stds)
    sc_agg    = _cross_file(per_file_sc_means,    per_file_sc_stds)
    sb_agg    = _cross_file(per_file_sb_means,    per_file_sb_stds)
    sro_agg   = _cross_file(per_file_sro_means,   per_file_sro_stds)

    ac_vec = np.concatenate([mfcc_agg, dmfcc_agg, sc_agg, sb_agg, sro_agg])

    def _ac_keys_block(prefix, n):
        return ([f"{prefix}_{i+1:02d}_mm" for i in range(n)] + [f"{prefix}_{i+1:02d}_sm" for i in range(n)] +
                [f"{prefix}_{i+1:02d}_ms" for i in range(n)] + [f"{prefix}_{i+1:02d}_ss" for i in range(n)])

    ac_keys = (_ac_keys_block("MFCC", n_mfcc) + _ac_keys_block("DMFCC", n_mfcc) +
               _ac_keys_block("SC", 1) + _ac_keys_block("SB", 1) + _ac_keys_block("SRO", 1))

    if per_file_praat and praat_keys:
        pa        = np.array(per_file_praat)
        praat_vec = np.concatenate([np.mean(pa, axis=0), np.std(pa, axis=0)])
        praat_kv  = ([f"{k}_mean" for k in praat_keys] + [f"{k}_std"  for k in praat_keys])
    else:
        n_pk      = 10
        praat_vec = np.zeros(n_pk * 2)
        praat_kv  = ([f"Praat_{i}_mean" for i in range(n_pk)] + [f"Praat_{i}_std"  for i in range(n_pk)])

    combined_vec  = np.concatenate([frame_vec, ac_vec, praat_vec])
    combined_keys = frame_keys + ac_keys + praat_kv
    assert len(combined_vec) == len(combined_keys)

    if cache_key is not None:
        np.savez_compressed(cache_path, vec=combined_vec, keys=np.array(combined_keys, dtype=object))
    return combined_vec, combined_keys

# ==============================================================================
# DATA LOADER
# ==============================================================================
def load_metadata(path=METADATA_PATH):
    try:
        df = pd.read_excel(path, sheet_name="PD+HC", header=None)
    except Exception as e:
        raise RuntimeError(f"Could not read {path}: {e}")

    records = []
    for i in range(1, len(df)):
        row  = df.iloc[i]
        code = str(row.iloc[0]).strip()
        if code in ("nan", "", "Mean", "STD", "Mean  - HC", "STD - HC") or "UDEAC" in code:
            continue

        def sf(v):
            try: return float(v)
            except: return float("nan")

        records.append({
            "code":   code,
            "gender": str(row.iloc[4]).strip().upper(),
            "age":    sf(row.iloc[5]),
            "updrs":  sf(row.iloc[1]),
            "hy":     sf(row.iloc[3]),
            "m_fda":  sf(row.iloc[10]),
        })

    meta = pd.DataFrame(records).dropna(subset=["m_fda"]).reset_index(drop=True)
    print(f"Metadata: {len(meta)} PD subjects (m-FDA MEDIAN range {meta['m_fda'].min():.0f}–{meta['m_fda'].max():.0f})")
    return meta

_TASK_PD_PATTERNS = {
    "Vowels":           ["Vowels/Patologicas/*/{code}*.wav"],
    "DDK analysis":     ["DDK analysis/*/sin normalizar/pd/{code}*.wav", "DDK analysis/*/sin normalizar/PD/{code}*.wav"],
    "read text":        ["read text/*/sin normalizar/pd/{code}*.wav", "read text/*/sin normalizar/PD/{code}*.wav"],
    "monologue":        ["monologue/sin normalizar/pd/{code}*.wav", "monologue/sin normalizar/PD/{code}*.wav"],
    "modulated vowels": ["modulated vowels/pd/*/{code}*.wav", "modulated vowels/PD/*/{code}*.wav"],
    "Words":            ["Words/Sin normalizar/Patologica/*/{code}*.wav", "Words/Sin normalizar/Patologicas/*/{code}*.wav"],
    "sentences":        ["sentences/*/sin normalizar/PD/{code}*.wav", "sentences/*/sin normalizar/pd/{code}*.wav"],
    "sentences2":       ["sentences2/*/non-normalized/pd/{code}*.wav", "sentences2/*/non-normalized/PD/{code}*.wav"],
}

def find_wavs(data_root, task, code):
    patterns = _TASK_PD_PATTERNS.get(task, [])
    found = []
    for tmpl in patterns:
        pat = os.path.join(data_root, tmpl.replace("{code}", code))
        found.extend(glob.glob(pat))

    if not found:
        task_dir = os.path.join(data_root, task)
        if os.path.isdir(task_dir):
            for root, _, files in os.walk(task_dir):
                root_lower = root.lower()
                if any(hc in root_lower for hc in ["control", "hc", "sano", "normal", "udeac"]):
                    continue
                for f in files:
                    if f.lower().endswith(".wav") and code in f:
                        found.append(os.path.join(root, f))

    return sorted(set(f for f in found if f.lower().endswith(".wav")))

# ==============================================================================
# PIPELINE TRAINING
# ==============================================================================
def _compute_metrics(y_true, y_pred, n_clip=None):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    rho, rho_p = spearmanr(yt, yp)
    r,   r_p   = pearsonr(yt, yp)
    return {"rho": rho, "p": rho_p, "r": r,
            "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
            "mae":  float(mean_absolute_error(yt, yp)),
            "n_clip": n_clip, "y_pred": yp.tolist(), "y_true": yt.tolist()}

def run_all_models_cv(X, y, subject_codes):
    """
    Replaces LOOCV with 10-Fold CV. 
    Models that struggle with high dimensions use SelectKBest within a pipeline.
    """
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    models = _get_models()
    param_grids = _get_param_grids()
    results = {name: {"y_pred": np.zeros(len(y)), "y_true": y.copy(), "n_clip": 0} for name in models}

    for train_idx, test_idx in kf.split(X):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr = y[train_idx]

        scaler   = StandardScaler()
        X_tr_s   = np.clip(scaler.fit_transform(X_tr), -Z_CLIP, Z_CLIP)
        X_te_s   = np.clip(scaler.transform(X_te),     -Z_CLIP, Z_CLIP)

        n_inner = min(5, len(y_tr) - 2)

        for name, base_model in models.items():
            grid = param_grids.get(name, {})

            if isinstance(base_model, Pipeline):
                pipe = copy.deepcopy(base_model)
            else:
                pipe = Pipeline([("model", copy.deepcopy(base_model))])

            if name == "PLS" and grid:
                max_comp = max(1, min(X_tr_s.shape[1], int(len(y_tr) * (n_inner - 1) / n_inner) - 1))
                grid = {"model__n_components": [c for c in grid["model__n_components"] if c <= max_comp] or [max_comp]}

            if grid: 
                gs = GridSearchCV(
                    pipe, param_grid=grid, cv=n_inner, scoring="neg_mean_squared_error", n_jobs=-1, refit=True
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    gs.fit(X_tr_s, y_tr)
                preds = np.ravel(gs.predict(X_te_s))
            else:  
                m = copy.deepcopy(pipe)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m.fit(X_tr_s, y_tr)
                preds = np.ravel(m.predict(X_te_s))

            lo, hi = float(y_tr.min()), float(y_tr.max())
            clipped_preds = np.clip(preds, lo, hi)
            results[name]["n_clip"] += np.sum(preds != clipped_preds)
            results[name]["y_pred"][test_idx] = clipped_preds

    metrics = {}
    for name in models:
        metrics[name] = _compute_metrics(results[name]["y_true"], results[name]["y_pred"], results[name]["n_clip"])
        metrics[name]["y_pred"] = results[name]["y_pred"].tolist()

    return metrics

MODEL_NAMES = ["LASSO", "Linear-SVR", "RBF-SVR", "LRR", "KRR", "BRR", "PLS"]

def _print_task_results(task, results, names=None):
    print(f"\n  {'─'*71}")
    print(f"  Task: {task}")
    print(f"  {'─'*71}")
    print(f"  {'Model':<14} {'Spearman ρ':>11} {'p-value':>9} {'Pearson r':>10} {'RMSE':>8} {'MAE':>8} {'Clip':>5} Sig?")
    print(f"  {'─'*71}")
    for name in (names or MODEL_NAMES):
        if name not in results: continue
        r = results[name]
        sig  = "✓" if (r["p"] < 0.05 and r["rho"] > 0) else " "
        clip = r.get("n_clip")
        clip_s = f"{clip:>5d}" if clip is not None else f"{'-':>5}"
        print(f"  {name:<14} {r['rho']:>11.4f} {r['p']:>9.4f} {r['r']:>10.4f} {r['rmse']:>8.3f} {r['mae']:>8.3f} {clip_s}  {sig}")
    print(f"  {'─'*71}")

def _print_summary_table(task_results):
    print("\n" + "═" * 94)
    print("  SUMMARY TABLE: Spearman ρ  (task × model)")
    print("═" * 94)
    header = f"  {'Task':<20}" + "".join(f" {name:>10}" for name in MODEL_NAMES)
    print(header)
    print(f"  {'─'*92}")

    best_rho_global, best_config = -999, ("", "")
    for task in SPEECH_TASKS:
        if task not in task_results: continue
        res, row = task_results[task], f"  {task:<20}"
        for name in MODEL_NAMES:
            if name not in res:
                row += f" {'N/A':>10}"
                continue
            rho, p = res[name]["rho"], res[name]["p"]
            sig = ("**" if p < 0.01 else ("*" if p < 0.05 else "")) if rho > 0 else ""
            row += f" {rho:>7.3f}{sig:<3}"
            if rho > best_rho_global:
                best_rho_global, best_config = rho, (task, name)
        print(row)

    print(f"  {'─'*92}")
    if best_config[0]:
        print(f"  Best: {best_config[0]} × {best_config[1]}  →  ρ = {best_rho_global:.4f}")
    print("═" * 94)

def run_stacked_fusion(task_results, task_data, speech_tasks):
    """
    Late fusion via unweighted average of the top 3 single-task models.
    Prevents overfitting caused by Ridge meta-models on highly correlated N=50 datasets.
    """
    tasks = [t for t in speech_tasks if t in task_results]
    if len(tasks) < 2: return {}

    common = sorted(set.intersection(*[set(task_data[t]["codes"]) for t in tasks]))
    n = len(common)
    if n < 5: return {}

    code_to_y = dict(zip(task_data[tasks[0]]["codes"], task_data[tasks[0]]["y"]))
    y_true = np.array([code_to_y[c] for c in common], dtype=float)

    print(f"\n{'='*80}")
    print(f"  LATE FUSION (Top-3 Ensemble Average)")
    print(f"  {n} common subjects -> Mean of top 3 out-of-fold predictors")
    print(f"{'='*80}")

    all_rhos = []
    for task in tasks:
        for mn in MODEL_NAMES:
            rho = task_results[task].get(mn, {}).get("rho", np.nan)
            if np.isfinite(rho) and rho > 0:
                all_rhos.append((rho, task, mn))
                
    all_rhos.sort(reverse=True)
    top_3 = all_rhos[:3]
    
    preds_matrix = []
    print("  Selected Models:")
    for rank, (rho, task, mn) in enumerate(top_3, 1):
        print(f"    {rank}. {task:20s} {mn:15s} (rho = {rho:.3f})")
        idx_map = {c: i for i, c in enumerate(task_data[task]["codes"])}
        oof_preds = task_results[task][mn]["y_pred"]
        aligned_preds = [oof_preds[idx_map[c]] for c in common]
        preds_matrix.append(aligned_preds)

    preds_matrix = np.array(preds_matrix)
    ensemble_preds = np.mean(preds_matrix, axis=0)

    fused = {"Ensemble-Average": _compute_metrics(y_true, ensemble_preds)}
    _print_task_results("LATE-FUSION", fused, names=["Ensemble-Average"])
    
    return {"LATE-FUSION": fused}

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(RESULTS_DIR, f"mfda_v4_kfold_{ts}.txt")

    logger = TeeLogger(out_path)
    sys.stdout = logger

    try:
        print("=" * 70)
        print("  m-FDA Automatic Scoring Pipeline  v4.0  (Feature Selection + 10-Fold CV)")
        print("=" * 70)

        meta = load_metadata(METADATA_PATH)
        print(f"  Tasks: {SPEECH_TASKS}\n")

        task_data = {}

        for task in SPEECH_TASKS:
            print(f"\n── Extracting: {task} {'─'*50}")
            X_list, y_list, codes = [], [], []
            skipped, errors = 0, 0
            
            futures = {}
            with concurrent.futures.ProcessPoolExecutor(max_workers=8) as executor:
                for _, row in meta.iterrows():
                    code = row["code"]
                    wavs = find_wavs(DATA_ROOT, task, code)
                    if not wavs: continue
                    cache_key = f"{task}__{code}"
                    futures[code] = executor.submit(extract_subject_features, wavs, TARGET_SR, cache_key)
                
                for _, row in meta.iterrows():
                    code, mfda = row["code"], row["m_fda"]
                    if code not in futures:
                        skipped += 1
                        print(f"  [SKIP] {code:20s}  (No WAV files found)")
                        continue
                        
                    try: 
                        feat_vec, keys = futures[code].result()
                    except Exception as e: 
                        print(f"  [ERROR] {code} failed during extraction: {e}")
                        feat_vec, keys = None, None

                    if feat_vec is None:
                        errors += 1
                        continue

                    age    = row["age"] if not np.isnan(row["age"]) else 0.0
                    gender = 1.0 if row["gender"] == "M" else 0.0
                    feat_vec = np.append(feat_vec, [age, gender])

                    X_list.append(feat_vec)
                    y_list.append(mfda)
                    codes.append(code)
                    
                    print(f"  [OK] {code:20s}  m-FDA={mfda:.1f}  feat={len(feat_vec)}")

            if len(X_list) < 5: 
                print(f"  [SKIP] {task} aborted — only {len(X_list)} valid subjects processed (need ≥5).")
                continue

            task_data[task] = {
                "X": np.array(X_list), "y": np.array(y_list), "codes": codes,
                "n_feat": np.array(X_list).shape[1], "skipped": skipped, "errors": errors
            }

        print("\n\n" + "=" * 70)
        print("  REGRESSION RESULTS (10-Fold CV)")
        print("=" * 70)

        task_results = {}
        for task, tdata in task_data.items():
            print(f"\n  Running {task}  [{len(tdata['codes'])} subjects × {tdata['X'].shape[1]} features]")
            results = run_all_models_cv(tdata["X"], tdata["y"], tdata["codes"])
            task_results[task] = results
            _print_task_results(task, results)

        _print_summary_table(task_results)
        stacked_results = run_stacked_fusion(task_results, task_data, SPEECH_TASKS)

    finally:
        logger.close()

if __name__ == "__main__":
    main()