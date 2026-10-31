
import os
import sys
import glob
import warnings

#unicode for windows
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
from sklearn.linear_model import Lasso, ElasticNet, BayesianRidge, Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import LeaveOneOut, GridSearchCV
# (SelectKBest removed — PLS / regularised models handle high-dim data internally)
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
    print("[Warning] parselmouth not found — using ACF-based Jitter/Shimmer (less accurate). Run: pip install parselmouth")

#DATA_ROOT: root folder of the PC-GITA_per_task_44100Hz dataset (inner folder)
#  e.g. "/Users/.../PC-GITA_per_task_44100Hz/PC-GITA_per_task_44100Hz"
#SPEECH_TASKS: must exactly match subfolder names inside DATA_ROOT (case-sensitive)
DATA_ROOT      = "/Users/manogna/Downloads/PC-GITA_per_task_44100Hz/PC-GITA_per_task_44100Hz"   # ← CHANGE THIS
SPEECH_TASKS   = [ "DDK analysis", "read text", "monologue", "modulated vowels","Vowels","sentences","sentences2","Words"]

# PCGITA_metadata.xlsx also a placeholder
METADATA_PATH  = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "PCGITA_metadata.xlsx")

#PC-GITA task folder names are case sensitive-verify these aswell

TARGET_SR      = 16000
FRAME_LEN_MS   = 30
FRAME_OVERLAP  = 0.50
RECURRENCE_RATE = 0.05
SILENCE_THRESH = 0.01

# (Feature selection removed — PLS / regularised models handle high-dim data internally)

# Late fusion: regularisation strength of the Ridge meta-model that combines
# the per-task predictions (kept simple / low-variance on purpose).
META_RIDGE_ALPHA = 1.0

# Robustness (applied inside every LOO fold, using TRAINING data only):
#  * z-scores are clipped to [-Z_CLIP, +Z_CLIP]. Skew/kurtosis/percentile features are
#    heavy-tailed, so a held-out subject can sit hundreds of std-devs outside the training
#    range; linear models then extrapolate to absurd predictions (RMSE in the 1000s).
#  * predictions are clipped to the training fold's [min, max] m-FDA (a score outside the
#    observed range is meaningless); the number clipped is reported as 'Clip'.
Z_CLIP = 5.0

RESULTS_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "fresh_run")

FRAME_LEN = int(FRAME_LEN_MS / 1000 * TARGET_SR)
HOP_LEN   = int(FRAME_LEN * (1 - FRAME_OVERLAP))

# Cache version string — changing any feature extraction setting bumps this
# automatically, so stale caches are never silently reused.
# Format: v{frame_ms}ms_{overlap}ov_{rqa}rqa_{praat}_{n_mfcc}mfcc_v{layout}_{n}func
# v6: frame-level features now aggregated with all 7 functionals (was mean+std only).
_N_MFCC = 13
_CACHE_VER = (f"v{FRAME_LEN_MS}ms"
              f"_{int(FRAME_OVERLAP*100)}ov"
              f"_{'rqa' if _PYUNICORN_AVAILABLE else 'norqa'}"
              f"_{'praat' if _PARSELMOUTH_AVAILABLE else 'npraat'}"
              f"_{_N_MFCC}mfcc_v6_7func")

def _get_models():
    """Base estimators (defaults — will be overridden by GridSearchCV)."""
    return {
        "LASSO":      Lasso(max_iter=10000),
        "Linear-SVR": SVR(kernel="linear"),
        "RBF-SVR":    SVR(kernel="rbf"),
        "LRR":        ElasticNet(max_iter=10000),
        "KRR":        KernelRidge(kernel="rbf"),
        "BRR":        BayesianRidge(max_iter=500),
        # PLS = dimensionality reduction + regression in one step. Unlike PCA it
        # picks components that maximise covariance with m-FDA. scale=False because
        # run_all_models_loso already applies StandardScaler (fit on train only).
        "PLS":        PLSRegression(n_components=10, scale=False),
    }

def _get_param_grids():
    """Hyperparameter search spaces (mirrors ranges explored in the paper)."""
    return {
        "LASSO":      {"model__alpha":    [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]},
        "Linear-SVR": {"model__C":        [0.01, 0.1, 1.0, 10.0, 100.0],
                       "model__epsilon":  [0.01, 0.1, 0.5]},
        "RBF-SVR":    {"model__C":        [0.1, 1.0, 10.0, 100.0],
                       "model__gamma":    ["scale", "auto", 0.001, 0.01, 0.1],
                       "model__epsilon":  [0.01, 0.1, 0.5]},
        "LRR":        {"model__alpha":    [0.001, 0.01, 0.1, 0.5, 1.0],
                       "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]},
        "KRR":        {"model__alpha":    [0.001, 0.01, 0.1, 1.0, 10.0],
                       "model__gamma":    ["scale", 0.001, 0.01, 0.1]},
        "BRR":        {},   # BayesianRidge tunes its own hyperparameters internally
        "PLS":        {"model__n_components": [3, 5, 7, 10, 15, 20]},
    }

class TeeLogger:
    def __init__(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self._terminal = sys.stdout
        self._log = open(filepath, "w", encoding="utf-8", buffering=1)
        self.filepath = filepath

    def write(self, msg):
        # Write to log file (always UTF-8, no issues)
        self._log.write(msg)
        # Write to terminal — fall back gracefully if encoding can't handle Unicode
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
    """Return (period_samples, normalised_acf) — compute ONCE per frame."""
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
    """Accept precomputed period to avoid redundant autocorrelation."""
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
    """Accept precomputed period to avoid redundant autocorrelation."""
    if period is None:
        period, _ = _estimate_f0_period(sig, sr)
    if period == 0 or period >= len(sig):
        return 0.0
    amps = [np.max(np.abs(sig[s: s + period]))
            for s in range(0, len(sig) - period, period)]
    if len(amps) < 2:
        return 0.0
    a = np.array(amps)
    ma = np.mean(a)
    return float(np.mean(np.abs(np.diff(a))) / ma) if ma > 0 else 0.0


def _hnr(sig, sr, period=None, acf=None):
    """Accept precomputed period+acf to avoid redundant autocorrelation."""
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
    """Accept precomputed period to avoid redundant autocorrelation."""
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


def _mfcc_scipy(sig, sr, n_mfcc=13, n_fft=512, n_mels=40):
    """Fully vectorised mel filterbank — no Python loops over mel bins."""
    pre  = np.append(sig[0], sig[1:] - 0.97 * sig[:-1])
    win  = np.hamming(len(pre))
    spec = np.abs(np.fft.rfft(pre * win, n=n_fft)) ** 2  # shape: (n_fft//2+1,)

    mel_lo  = 2595 * np.log10(1 + 0 / 700)
    mel_hi  = 2595 * np.log10(1 + (sr / 2) / 700)
    mel_pts = np.linspace(mel_lo, mel_hi, n_mels + 2)
    hz_pts  = 700 * (10 ** (mel_pts / 2595) - 1)
    bins    = np.clip(np.floor((n_fft + 1) * hz_pts / sr).astype(int), 0, len(spec) - 1)

    # Vectorised filterbank construction
    fbank = np.zeros((n_mels, len(spec)))
    for m in range(1, n_mels + 1):
        l, c, r = bins[m-1], bins[m], bins[m+1]
        if c > l:
            k = np.arange(l, c)
            fbank[m-1, k] = (k - l) / (c - l)
        if r > c:
            k = np.arange(c, r)
            fbank[m-1, k] = (r - k) / (r - c)

    fe = fbank @ spec
    fe = np.where(fe == 0, np.finfo(float).eps, fe)
    return dct(np.log(fe), type=2, n=n_mfcc, norm='ortho')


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
    """
    Extract features from a single 30 ms frame.
    F0/ACF is computed ONCE and reused by all voice quality functions.
    """
    feats = {}

    # ── Compute F0 exactly ONCE ───────────────────────────────────────────────
    period, acf = _estimate_f0_period(frame, sr)

    feats["Jitter"]  = _jitter(frame, sr, period=period)
    feats["Shimmer"] = _shimmer(frame, sr, period=period)
    feats["HNR"]     = _hnr(frame, sr, period=period, acf=acf)
    f0_mean, f0_std  = _f0_stats(frame, sr, period=period)
    feats["F0_mean"] = f0_mean
    feats["F0_std"]  = f0_std
    feats["Voiced_Frac"] = float(period > 0)   # reuse period, no extra call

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

# Disk feature cache
FEATURE_CACHE_DIR = os.path.join(RESULTS_DIR, "feature_cache")


def _praat_voice_features(wav_path, sr=TARGET_SR):
    """
    Extract Praat-accurate voice quality features using parselmouth.
    Returns 10 features per file: Jitter (local/RAP/PPQ5), Shimmer (local/APQ3/APQ5/APQ11),
    HNR, F0 mean, F0 std.  All zeros if parselmouth is unavailable or extraction fails.
    """
    result = {
        "Praat_F0_mean":        0.0,
        "Praat_F0_std":         0.0,
        "Praat_Jitter_local":   0.0,
        "Praat_Jitter_RAP":     0.0,
        "Praat_Jitter_PPQ5":    0.0,
        "Praat_Shimmer_local":  0.0,
        "Praat_Shimmer_APQ3":   0.0,
        "Praat_Shimmer_APQ5":   0.0,
        "Praat_Shimmer_APQ11":  0.0,
        "Praat_HNR":            0.0,
    }
    if not _PARSELMOUTH_AVAILABLE:
        return result
    try:
        snd = parselmouth.Sound(wav_path)

        # F0 pitch tracking
        pitch = snd.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=300.0)
        f0_vals = pitch.selected_array['frequency']
        f0_vals = f0_vals[f0_vals > 0]
        if len(f0_vals) > 1:
            result["Praat_F0_mean"] = float(np.mean(f0_vals))
            result["Praat_F0_std"]  = float(np.std(f0_vals))

        # PointProcess — true cycle-by-cycle period tracking
        pp = praat_call(snd, "To PointProcess (periodic, cc)", 75.0, 300.0)

        result["Praat_Jitter_local"] = float(praat_call(pp, "Get jitter (local)",  0, 0, 0.0001, 0.02, 1.3))
        result["Praat_Jitter_RAP"]   = float(praat_call(pp, "Get jitter (rap)",    0, 0, 0.0001, 0.02, 1.3))
        result["Praat_Jitter_PPQ5"]  = float(praat_call(pp, "Get jitter (ppq5)",   0, 0, 0.0001, 0.02, 1.3))

        result["Praat_Shimmer_local"] = float(praat_call([snd, pp], "Get shimmer (local)",  0, 0, 0.0001, 0.02, 1.3, 1.6))
        result["Praat_Shimmer_APQ3"]  = float(praat_call([snd, pp], "Get shimmer (apq3)",   0, 0, 0.0001, 0.02, 1.3, 1.6))
        result["Praat_Shimmer_APQ5"]  = float(praat_call([snd, pp], "Get shimmer (apq5)",   0, 0, 0.0001, 0.02, 1.3, 1.6))
        result["Praat_Shimmer_APQ11"] = float(praat_call([snd, pp], "Get shimmer (apq11)",  0, 0, 0.0001, 0.02, 1.3, 1.6))

        # HNR via cross-correlation (most accurate Praat method)
        harm = praat_call(snd, "To Harmonicity (cc)", 0.01, 75.0, 0.1, 1.0)
        hnr_val = praat_call(harm, "Get mean", 0, 0)
        if np.isfinite(hnr_val):
            result["Praat_HNR"] = float(hnr_val)

    except Exception:
        pass  # Return zeros on any Praat failure

    for k in result:
        if not np.isfinite(result[k]):
            result[k] = 0.0
    return result


def extract_subject_features(wav_paths, sr=TARGET_SR, cache_key=None):
    """
    Extract features for one subject across all their WAVs.

    Strategy:
      - Frame-level (Jitter/Shimmer/RQA via ACF): aggregate ALL frames across files -> 7 functionals
        (mean, std, p10, p90, skew, kurtosis, IQR)
      - MFCC/Spectral: computed PER FILE -> mean+std within file, then aggregated ACROSS files
        as mean-of-means / std-of-means / mean-of-stds / std-of-stds.
        This preserves inter-file variability (critical for DDK's 6 distinct syllable files).
      - Praat voice features: computed per file, then mean+std across files.
    """
    # --- CACHE LOAD ---
    if cache_key is not None:
        os.makedirs(FEATURE_CACHE_DIR, exist_ok=True)
        cache_path = os.path.join(FEATURE_CACHE_DIR,
                                  f"{cache_key}__{_CACHE_VER}.npz")
        if os.path.exists(cache_path):
            data = np.load(cache_path, allow_pickle=True)
            return data["vec"], list(data["keys"])
    # --- END CACHE LOAD ---

    import librosa
    n_mfcc = 13

    all_frame_feats = []
    feat_keys = None

    # Per-file acoustic summaries
    per_file_mfcc_means  = []; per_file_mfcc_stds   = []
    per_file_dmfcc_means = []; per_file_dmfcc_stds  = []
    per_file_sc_means    = []; per_file_sc_stds      = []
    per_file_sb_means    = []; per_file_sb_stds      = []
    per_file_sro_means   = []; per_file_sro_stds     = []

    # Per-file Praat features
    per_file_praat = []
    praat_keys     = None

    for wav_path in wav_paths:
        signal = load_wav(wav_path, target_sr=sr)
        if signal is None or len(signal) == 0:
            continue

        # 1. Frame-level features (RQA, ACF-based Jitter/Shimmer, ZCR, RMS)
        for frame in split_frames(signal):
            fd = extract_frame_features(frame, sr=sr)
            if feat_keys is None:
                feat_keys = sorted(fd.keys())
            all_frame_feats.append([fd[k] for k in feat_keys])

        # 2. Per-file MFCC / Spectral features
        sig32 = signal.astype(np.float32)
        n_fft = min(512, len(sig32))
        if n_fft < 64:
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mfccs = librosa.feature.mfcc(y=sig32, sr=sr, n_mfcc=n_mfcc,
                                         n_fft=n_fft, hop_length=160)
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

        # Store per-file summaries (mean and std over time frames within the file)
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

        # 3. Praat voice features (per file, cycle-by-cycle accuracy)
        pf = _praat_voice_features(wav_path, sr)
        if praat_keys is None:
            praat_keys = sorted(pf.keys())
        per_file_praat.append([pf[k] for k in praat_keys])

    if not all_frame_feats or not per_file_mfcc_means:
        return None, None

    # ── Aggregate frame-level features (all frames across all files) ─────────
    # 7 functionals per frame-level feature: central tendency (mean), spread (std),
    # lower/upper tail (p10/p90), asymmetry (skew), tail weight (kurtosis), IQR.
    arr        = np.array(all_frame_feats)
    frame_skew = _scipy_skew(arr, axis=0, nan_policy='omit')
    frame_kurt = _scipy_kurtosis(arr, axis=0, nan_policy='omit')
    # Replace NaN from skew/kurtosis (constant-valued features) with 0
    frame_skew = np.where(np.isfinite(frame_skew), frame_skew, 0.0)
    frame_kurt = np.where(np.isfinite(frame_kurt), frame_kurt, 0.0)

    # Single ordered list drives BOTH the vector and its key names (can't drift apart)
    frame_functionals = [
        ("mean", np.mean(arr, axis=0)),
        ("std",  np.std(arr, axis=0)),
        ("p10",  np.percentile(arr, 10, axis=0)),
        ("p90",  np.percentile(arr, 90, axis=0)),
        ("skew", frame_skew),
        ("kurt", frame_kurt),
        ("iqr",  np.percentile(arr, 75, axis=0) - np.percentile(arr, 25, axis=0)),
    ]
    frame_vec  = np.concatenate([v for _, v in frame_functionals])
    frame_keys = [f"{k}_{suffix}" for suffix, _ in frame_functionals for k in feat_keys]

    # ── Aggregate per-file acoustic features ────────────────────────────────
    # Each gives 4 statistics: mean-of-means, std-of-means (inter-file variability),
    # mean-of-stds (avg intra-file spread), std-of-stds.
    def _cross_file(means_list, stds_list):
        m = np.array(means_list)   # shape: (n_files, n_feat)
        s = np.array(stds_list)
        return np.concatenate([
            np.mean(m, axis=0),
            np.std(m,  axis=0),
            np.mean(s, axis=0),
            np.std(s,  axis=0),
        ])

    mfcc_agg  = _cross_file(per_file_mfcc_means,  per_file_mfcc_stds)
    dmfcc_agg = _cross_file(per_file_dmfcc_means, per_file_dmfcc_stds)
    sc_agg    = _cross_file(per_file_sc_means,    per_file_sc_stds)
    sb_agg    = _cross_file(per_file_sb_means,    per_file_sb_stds)
    sro_agg   = _cross_file(per_file_sro_means,   per_file_sro_stds)

    ac_vec = np.concatenate([mfcc_agg, dmfcc_agg, sc_agg, sb_agg, sro_agg])

    def _ac_keys_block(prefix, n):
        return ([f"{prefix}_{i+1:02d}_mm" for i in range(n)] +   # mean-of-means
                [f"{prefix}_{i+1:02d}_sm" for i in range(n)] +   # std-of-means
                [f"{prefix}_{i+1:02d}_ms" for i in range(n)] +   # mean-of-stds
                [f"{prefix}_{i+1:02d}_ss" for i in range(n)])    # std-of-stds

    ac_keys = (_ac_keys_block("MFCC",  n_mfcc) +
               _ac_keys_block("DMFCC", n_mfcc) +
               _ac_keys_block("SC",    1) +
               _ac_keys_block("SB",    1) +
               _ac_keys_block("SRO",   1))

    # ── Aggregate Praat features (mean + std across files) ───────────────────
    if per_file_praat and praat_keys:
        pa        = np.array(per_file_praat)
        praat_vec = np.concatenate([np.mean(pa, axis=0), np.std(pa, axis=0)])
        praat_kv  = ([f"{k}_mean" for k in praat_keys] +
                     [f"{k}_std"  for k in praat_keys])
    else:
        n_pk      = 10
        praat_vec = np.zeros(n_pk * 2)
        praat_kv  = ([f"Praat_{i}_mean" for i in range(n_pk)] +
                     [f"Praat_{i}_std"  for i in range(n_pk)])

    # ── Final concatenation ──────────────────────────────────────────────────
    combined_vec  = np.concatenate([frame_vec, ac_vec, praat_vec])
    combined_keys = frame_keys + ac_keys + praat_kv
    assert len(combined_vec) == len(combined_keys), "feature vector / key length mismatch"

    # --- CACHE SAVE ---
    if cache_key is not None:
        np.savez_compressed(cache_path,
                            vec=combined_vec,
                            keys=np.array(combined_keys, dtype=object))
    # --- END CACHE SAVE ---
    return combined_vec, combined_keys

def load_metadata(path=METADATA_PATH):
    try:
        df = pd.read_excel(path, sheet_name="PD+HC", header=None)
    except Exception as e:
        raise RuntimeError(f"Could not read {path}: {e}")

    records = []
    for i in range(1, len(df)):
        row  = df.iloc[i]
        code = str(row.iloc[0]).strip()
        if code in ("nan", "", "Mean", "STD", "Mean  - HC", "STD - HC"):
            continue
        # Skip HC subjects (their codes contain 'UDEAC')
        if "UDEAC" in code:
            continue

        def sf(v):
            try: return float(v)
            except: return float("nan")

        rec = {
            "code":   code,                 # AVPEPUDEA0001, etc.
            "gender": str(row.iloc[4]).strip().upper(),
            "age":    sf(row.iloc[5]),
            "updrs":  sf(row.iloc[1]),
            "hy":     sf(row.iloc[3]),
            "m_fda":  sf(row.iloc[10]),     # MEDIAN of three raters
        }
        records.append(rec)

    meta = pd.DataFrame(records)
    meta = meta.dropna(subset=["m_fda"]).reset_index(drop=True)
    print(f"Metadata: {len(meta)} PD subjects  "
          f"(m-FDA MEDIAN range {meta['m_fda'].min():.0f}–{meta['m_fda'].max():.0f})")
    return meta

# ── Per-task PD glob patterns ─────────────────────────────────────────────────
# Each entry maps a task name → list of glob templates.
# {code} is replaced with the subject code (e.g. AVPEPUDEA0001) at runtime.
# Patterns are tried in order; all matches are collected.
_TASK_PD_PATTERNS = {
    # Vowels/Patologicas/{A,E,I,O,U}/AVPEPUDEA0001a1.wav
    "Vowels":           ["Vowels/Patologicas/*/{code}*.wav"],
    # DDK analysis/{syllable}/sin normalizar/pd/AVPEPUDEA0001_pataka.wav
    "DDK analysis":     ["DDK analysis/*/sin normalizar/pd/{code}*.wav",
                         "DDK analysis/*/sin normalizar/PD/{code}*.wav"],
    # read text/ayerfuialmedico/sin normalizar/pd/AVPEPUDEA0001_readtext.wav
    "read text":        ["read text/*/sin normalizar/pd/{code}*.wav",
                         "read text/*/sin normalizar/PD/{code}*.wav"],
    # monologue/sin normalizar/pd/AVPEPUDEA0001-Monologo-NR.wav
    "monologue":        ["monologue/sin normalizar/pd/{code}*.wav",
                         "monologue/sin normalizar/PD/{code}*.wav"],
    # modulated vowels/pd/{A,E,I,O,U}/AVPEPUDEA0001_a.wav
    "modulated vowels": ["modulated vowels/pd/*/{code}*.wav",
                         "modulated vowels/PD/*/{code}*.wav"],
    # Words/Sin normalizar/Patologica/{word}/AVPEPUDEA0001reina.wav
    "Words":            ["Words/Sin normalizar/Patologica/*/{code}*.wav",
                         "Words/Sin normalizar/Patologicas/*/{code}*.wav"],
    # sentences/{sentence}/sin normalizar/PD/AVPEPUDEA0001_omar.wav
    "sentences":        ["sentences/*/sin normalizar/PD/{code}*.wav",
                         "sentences/*/sin normalizar/pd/{code}*.wav"],
    # sentences2/{sentence}/non-normalized/pd/AVPEPUDEA0001_juan.wav
    "sentences2":       ["sentences2/*/non-normalized/pd/{code}*.wav",
                         "sentences2/*/non-normalized/PD/{code}*.wav"],
}

def find_wavs(data_root, task, code):
    """
    Find all PD WAV files for a given subject code and task.
    Uses _TASK_PD_PATTERNS to handle each task's unique folder layout.
    Falls back to a recursive search if no pattern matches.
    """
    patterns = _TASK_PD_PATTERNS.get(task, [])
    found = []
    for tmpl in patterns:
        pat = os.path.join(data_root, tmpl.replace("{code}", code))
        found.extend(glob.glob(pat))

    # Fallback: recursive search anywhere under task folder for files containing code
    if not found:
        task_dir = os.path.join(data_root, task)
        if os.path.isdir(task_dir):
            for root, _, files in os.walk(task_dir):
                # Only descend into PD-labelled folders (skip HC/Control)
                root_lower = root.lower()
                if any(hc in root_lower for hc in
                       ["control", "hc", "sano", "normal", "udeac"]):
                    continue
                for f in files:
                    if f.lower().endswith(".wav") and code in f:
                        found.append(os.path.join(root, f))

    return sorted(set(f for f in found if f.lower().endswith(".wav")))

def _compute_metrics(y_true, y_pred, n_clip=None):
    """Spearman rho / Pearson r / RMSE / MAE for one set of LOO predictions."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    rho, rho_p = spearmanr(yt, yp)
    r,   r_p   = pearsonr(yt, yp)
    return {"rho": rho, "p": rho_p, "r": r,
            "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
            "mae":  float(mean_absolute_error(yt, yp)),
            "n_clip": n_clip,
            "y_pred": yp.tolist(), "y_true": yt.tolist()}


def run_all_models_loso(X, y, subject_codes):
    """
    Run all 7 models (LASSO, Lin-SVR, RBF-SVR, LRR, KRR, BRR, PLS) with Leave-One-Out CV.
    Each fold applies in order (all fit on TRAINING data only):
      1. StandardScaler       — zero-mean, unit-variance normalisation, then z-scores
                                clipped to +/-Z_CLIP (guards against heavy-tailed features)
      2. GridSearchCV (inner) — find best hyperparameters via 5-fold CV on train set
      3. Prediction clipped to the training fold's m-FDA range
    No separate feature-selection step: PLS and the regularised models (LASSO,
    ElasticNet) handle high-dimensional input internally, so no information is
    thrown away up front.
    """
    import copy
    loo        = LeaveOneOut()
    models     = _get_models()
    param_grids = _get_param_grids()
    results    = {name: {"y_pred": [], "y_true": [], "n_clip": 0} for name in models}

    # Inner CV folds: use min(5, n_train-1) to handle very small datasets
    n_inner = min(5, len(y) - 2)

    for fold_i, (train_idx, test_idx) in enumerate(loo.split(X)):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr        = y[train_idx]

        # Scale (fit on train only)
        scaler   = StandardScaler()
        X_tr_s   = np.clip(scaler.fit_transform(X_tr), -Z_CLIP, Z_CLIP)
        X_te_s   = np.clip(scaler.transform(X_te),     -Z_CLIP, Z_CLIP)

        for name, base_model in models.items():
            grid = param_grids.get(name, {})

            if name == "PLS" and grid:
                # n_components can't exceed the rank available in an inner-CV
                # training fold (matters only for very small tasks).
                max_comp = max(1, min(X_tr_s.shape[1],
                                      int(len(y_tr) * (n_inner - 1) / n_inner) - 1))
                grid = {"model__n_components":
                        [c for c in grid["model__n_components"] if c <= max_comp] or [max_comp]}

            if grid:  # GridSearchCV on training fold
                pipe = Pipeline([("model", copy.deepcopy(base_model))])
                gs   = GridSearchCV(
                    pipe,
                    param_grid=grid,
                    cv=n_inner,
                    scoring="neg_mean_squared_error",
                    n_jobs=-1,
                    refit=True,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    gs.fit(X_tr_s, y_tr)
                pred = float(np.ravel(gs.predict(X_te_s))[0])   # ravel: PLS may return (1,1)
            else:  # BRR — no grid needed, fits own hyperparams
                m = copy.deepcopy(base_model)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m.fit(X_tr_s, y_tr)
                pred = float(np.ravel(m.predict(X_te_s))[0])

            lo, hi = float(y_tr.min()), float(y_tr.max())
            if pred < lo or pred > hi:
                results[name]["n_clip"] += 1
                pred = min(max(pred, lo), hi)

            results[name]["y_pred"].append(pred)
            results[name]["y_true"].append(float(y[test_idx[0]]))

    # Compute metrics
    return {name: _compute_metrics(results[name]["y_true"], results[name]["y_pred"],
                                   results[name]["n_clip"])
            for name in models}

MODEL_NAMES = ["LASSO", "Linear-SVR", "RBF-SVR", "LRR", "KRR", "BRR", "PLS"]

def _print_task_results(task, results, names=None):
    """Print results for one task (or the fused model) for the given model names."""
    print(f"\n  {'─'*71}")
    print(f"  Task: {task}")
    print(f"  {'─'*71}")
    print(f"  {'Model':<14} {'Spearman ρ':>11} {'p-value':>9} {'Pearson r':>10} "
          f"{'RMSE':>8} {'MAE':>8} {'Clip':>5} Sig?")
    print(f"  {'─'*71}")
    for name in (names or MODEL_NAMES):
        if name not in results:
            continue
        r = results[name]
        # significant AND positive: a significantly NEGATIVE rho is not a good result
        # (e.g. an intercept-only model gives rho = -1 under LOO — see LASSO rows)
        sig  = "✓" if (r["p"] < 0.05 and r["rho"] > 0) else " "
        clip = r.get("n_clip")
        clip_s = f"{clip:>5d}" if clip is not None else f"{'-':>5}"
        print(f"  {name:<14} {r['rho']:>11.4f} {r['p']:>9.4f} {r['r']:>10.4f} "
              f"{r['rmse']:>8.3f} {r['mae']:>8.3f} {clip_s}  {sig}")
    print(f"  {'─'*71}")


def _print_summary_table(task_results):
    print("\n" + "═" * 94)
    print("  SUMMARY TABLE: Spearman ρ  (task × model)")
    print("  (* = p < 0.05,  ** = p < 0.01; marks shown for positive rho only)")
    print("═" * 94)

    # Header
    header = f"  {'Task':<20}"
    for name in MODEL_NAMES:
        header += f" {name:>10}"
    print(header)
    print(f"  {'─'*92}")

    # Rows
    best_rho_global = -999
    best_config = ("", "")
    for task in SPEECH_TASKS:
        if task not in task_results:
            continue
        res  = task_results[task]
        row  = f"  {task:<20}"
        for name in MODEL_NAMES:
            if name not in res:
                row += f" {'N/A':>10}"
                continue
            rho = res[name]["rho"]
            p   = res[name]["p"]
            sig = ("**" if p < 0.01 else ("*" if p < 0.05 else "")) if rho > 0 else ""
            row += f" {rho:>7.3f}{sig:<3}"
            if rho > best_rho_global:
                best_rho_global = rho
                best_config = (task, name)
        print(row)

    print(f"  {'─'*92}")
    if best_config[0]:
        print(f"  Best: {best_config[0]} × {best_config[1]}  →  ρ = {best_rho_global:.4f}")
    print("═" * 94)

def run_stacked_fusion(task_results, task_data, speech_tasks):
    """
    Late (decision-level) fusion via stacking — replaces early fusion
    (concatenating all tasks into ~1500 features for ~50 subjects).

      1. For every task, pick the best base model (highest LOO Spearman rho).
      2. Take that model's out-of-fold LOO predictions. Each subject now has
         ONE predicted m-FDA score per task (e.g. 8) instead of ~1500 features.
      3. Train a NON-NEGATIVE Ridge meta-model on those per-task predictions with a
         second LOO-CV -> final m-FDA prediction.

    Why non-negative: under LOO, a base model that collapses to its intercept outputs
    (sum(y) - y_i)/(n-1), which is perfectly ANTI-correlated with y_i. A free-sign
    meta-model can exploit that with a negative weight and report a near-perfect but
    fake score (leakage through the LOO mean). Constraining weights >= 0 (as in
    Breiman's stacked regression) removes that route.

    No base-model re-training is needed: the out-of-fold predictions already
    come from run_all_models_loso. Subjects are aligned by code, because
    different tasks can have slightly different subject sets.
    """
    tasks = [t for t in speech_tasks if t in task_results]
    if len(tasks) < 2:
        print("  [SKIP] Late fusion requires >= 2 tasks")
        return {}

    # Subjects present in every task, aligned by code
    common = sorted(set.intersection(*[set(task_data[t]["codes"]) for t in tasks]))
    n = len(common)
    if n < 5:
        print(f"  [SKIP] Late fusion: only {n} subjects present in all tasks")
        return {}

    code_to_y = dict(zip(task_data[tasks[0]]["codes"], task_data[tasks[0]]["y"]))
    y_true = np.array([code_to_y[c] for c in common], dtype=float)

    print(f"\n{'='*80}")
    print(f"  LATE FUSION (stacking)")
    print(f"  {n} subjects x {len(tasks)} per-task predictions -> non-negative Ridge meta-model")
    print(f"{'='*80}")

    # Step 1+2: best model per task -> its out-of-fold predictions = 1 meta-feature
    meta_cols, best_per_task = [], {}
    for task in tasks:
        best_rho, best_mn = -np.inf, None
        for mn in MODEL_NAMES:
            rho = task_results[task].get(mn, {}).get("rho", np.nan)
            if np.isfinite(rho) and rho > best_rho:
                best_rho, best_mn = rho, mn
        if best_mn is None:   # every model gave NaN rho (constant predictions)
            print(f"    {task:20s} -> no valid model, task excluded from fusion")
            continue
        best_per_task[task] = (best_mn, best_rho)

        idx   = {c: i for i, c in enumerate(task_data[task]["codes"])}
        preds = np.asarray(task_results[task][best_mn]["y_pred"], dtype=float)
        meta_cols.append(preds[[idx[c] for c in common]])

    fused_tasks = list(best_per_task)
    if len(fused_tasks) < 2:
        print("  [SKIP] Late fusion requires >= 2 valid tasks")
        return {}
    meta_X = np.column_stack(meta_cols)

    print(f"\n  Meta-features: {meta_X.shape[1]} (best model per task)")
    for task in fused_tasks:
        mn, rho = best_per_task[task]
        print(f"    {task:20s} -> {mn:<10s} (single-task rho = {rho:.3f})")

    # Step 3: Ridge meta-model, evaluated with LOO-CV
    y_pred = np.zeros(n)
    for tr, te in LeaveOneOut().split(meta_X):
        meta_model = Ridge(alpha=META_RIDGE_ALPHA, positive=True)
        meta_model.fit(meta_X[tr], y_true[tr])
        y_pred[te] = meta_model.predict(meta_X[te])

    fused = {"Ridge-Meta": _compute_metrics(y_true, y_pred)}
    _print_task_results("LATE-FUSION", fused, names=["Ridge-Meta"])

    # Which tasks does the meta-model rely on? (fit on all subjects — for
    # interpretation only; it is NOT used for the LOO score above)
    final = Ridge(alpha=META_RIDGE_ALPHA, positive=True).fit(meta_X, y_true)
    print("  Meta-model weights (interpretation only):")
    for task, w in zip(fused_tasks, final.coef_):
        print(f"    {task:20s} {w:+.3f}")
    print(f"    {'intercept':20s} {final.intercept_:+.3f}")

    best_single = max(best_per_task.values(), key=lambda v: v[1])[1]
    print(f"\n  Best single task rho : {best_single:.4f}")
    print(f"  Late-fusion rho      : {fused['Ridge-Meta']['rho']:.4f}")
    print(f"{'='*80}")

    return {"LATE-FUSION": fused}


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(RESULTS_DIR, f"mfda_v3_{ts}.txt")

    logger = TeeLogger(out_path)
    sys.stdout = logger

    try:
        print("=" * 70)
        print("  m-FDA Automatic Scoring Pipeline  v3.0  (PLS + late fusion)")
        print("  Vásquez-Correa et al. 2018 — LASSO/Lin-SVR/RBF-SVR/LRR/KRR/BRR + PLS")
        print(f"  Run: {ts}   Output: {out_path}")
        print("=" * 70)

        meta = load_metadata(METADATA_PATH)
        print(f"  Frame: {FRAME_LEN_MS} ms | Overlap: {int(FRAME_OVERLAP*100)}% | "
              f"Nonlinear: {_PYUNICORN_AVAILABLE}")
        print(f"  Tasks: {SPEECH_TASKS}")
        print()

        task_data   = {}

        import concurrent.futures

        for task in SPEECH_TASKS:
            print(f"\n── Extracting: {task} {'─'*50}")
            X_list, y_list, codes = [], [], []
            skipped = 0
            
            futures = {}
            with concurrent.futures.ProcessPoolExecutor(max_workers=8) as executor:
                for _, row in meta.iterrows():
                    code = row["code"]
                    wavs = find_wavs(DATA_ROOT, task, code)
                    if not wavs:
                        continue
                    cache_key = f"{task}__{code}"
                    futures[code] = executor.submit(extract_subject_features, wavs, TARGET_SR, cache_key)
                
                for _, row in meta.iterrows():
                    code = row["code"]
                    mfda = row["m_fda"]
                    
                    if code not in futures:
                        skipped += 1
                        continue
                        
                    try:
                        feat_vec, keys = futures[code].result()
                    except Exception as e:
                        print(f"  [ERROR] {code} failed: {e}")
                        feat_vec, keys = None, None

                    if feat_vec is None:
                        skipped += 1
                        continue

                    age    = row["age"] if not np.isnan(row["age"]) else 0.0
                    gender = 1.0 if row["gender"] == "M" else 0.0
                    feat_vec = np.append(feat_vec, [age, gender])

                    X_list.append(feat_vec)
                    y_list.append(mfda)
                    codes.append(code)

                    print(f"  [OK] {code:20s}  m-FDA={mfda:.1f}  feat={len(feat_vec)}")

            if len(X_list) < 5:
                print(f"  [SKIP] {task} — only {len(X_list)} subjects, need ≥5")
                continue

            task_data[task] = {
                "X":      np.array(X_list),
                "y":      np.array(y_list),
                "codes":  codes,
                "n_feat": np.array(X_list).shape[1],
                "skipped": skipped,
            }
            print(f"  → {len(X_list)} subjects × {np.array(X_list).shape[1]} features "
                  f"({skipped} skipped)")

        # 3. Run regression models with LOO-CV (per task, no early fusion) ──
        print("\n\n" + "=" * 70)
        print("  REGRESSION RESULTS (Leave-One-Out CV)")
        print("=" * 70)

        task_results = {}
        for task, tdata in task_data.items():
            X = tdata["X"]
            y = tdata["y"]
            codes = tdata["codes"]

            print(f"\n  Running {task}  [{len(codes)} subjects × {X.shape[1]} features]")
            results = run_all_models_loso(X, y, codes)
            task_results[task] = results
            _print_task_results(task, results)

        # 4. Summary table ──────────────────────────────────────────────────
        _print_summary_table(task_results)

        # 5. Late fusion: best model per task -> per-task preds -> Ridge meta-model ──
        stacked_results = run_stacked_fusion(task_results, task_data, SPEECH_TASKS)

        # # 6. Paper comparison ───────────────────────────────────────────────
        # print("\n" + "═" * 80)
        # print("  PAPER COMPARISON: Vásquez-Correa et al. 2018 (best per task)")
        # print("  (approximate values from paper Table 2 / Table 3)")
        # print("═" * 80)
        # PAPER_RESULTS = {
        #     "Vowels":   {"LASSO": 0.71, "Linear-SVR": 0.68, "RBF-SVR": 0.82,
        #                  "LRR": 0.69,  "KRR": 0.78,         "BRR": 0.72},
        #     "DDK1":     {"LASSO": 0.61, "Linear-SVR": 0.59, "RBF-SVR": 0.74,
        #                  "LRR": 0.63,  "KRR": 0.71,         "BRR": 0.65},
        #     "ReadText":  {"LASSO": 0.55, "Linear-SVR": 0.52, "RBF-SVR": 0.68,
        #                  "LRR": 0.57,  "KRR": 0.64,         "BRR": 0.59},
        # }
        # header = f"  {'Task':<20}"
        # for name in MODEL_NAMES:
        #     header += f" {name:>10}"
        # print(header)
        # print(f"  {'─'*78}")
        # for task, pr in PAPER_RESULTS.items():
        #     row = f"  {task+' (paper)':<20}"
        #     for name in MODEL_NAMES:
        #         row += f" {pr.get(name, 0.0):>10.3f}"
        #     print(row)
        #     if task in task_results:
        #         row2 = f"  {task+' (ours)':<20}"
        #         for name in MODEL_NAMES:
        #             rho = task_results[task].get(name, {}).get("rho", float("nan"))
        #             row2 += f" {rho:>10.3f}"
        #         print(row2)
        #         print()
        # print("═" * 80)
        # print("\n  Pipeline complete.")
        # print("=" * 70)

    finally:
        logger.close()
        print(f"\n✓ Results saved to: {out_path}")


if __name__ == "__main__":
    main()
