import os
import glob
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd
from recurrence_features import extract_all_features
from ml_pipeline import run_progression_pipeline, run_ml_pipeline


# Configuration
DATA_ROOT       = "/Users/manogna/Downloads/DataAditional-PD-HC"
METADATA_PATH   = os.path.join(DATA_ROOT, "Data.xlsx")
SPEECH_TASK     = "Vowels"

TARGET_SR       = 16000            # Resample all audio to 16 kHz
FRAME_LEN_MS    = 30               # Frame length in milliseconds
FRAME_OVERLAP   = 0.5              # 50% overlap
RECURRENCE_RATE = 0.05             # Fixed recurrence rate for RP/RN

# Derived frame parameters (in samples at 16 kHz)
FRAME_LEN  = int(FRAME_LEN_MS / 1000 * TARGET_SR)   # 480 samples
HOP_LEN    = int(FRAME_LEN * (1 - FRAME_OVERLAP))    # 240 samples


# Metadata Parsing
def load_metadata(metadata_path: str) -> pd.DataFrame:
    """
    Parse Data.xlsx (HC and PD sheets) and return a unified DataFrame.

    Columns: code, group, gender, age, updrs_total, updrs_speech, time_post_diagnosis
    """
    wb_hc = pd.read_excel(metadata_path, sheet_name="HC", header=None)
    wb_pd = pd.read_excel(metadata_path, sheet_name="PD", header=None)

    # ── HC sheet (data starts at row 2) ──
    hc_records = []
    for _, row in wb_hc.iloc[2:].iterrows():
        code = str(row.iloc[0]).strip()
        if not code or code == "nan":
            continue
        hc_records.append({
            "code":                code,
            "group":               "HC",
            "gender":              str(row.iloc[3]).strip().upper(),
            "age":                 float(row.iloc[4]) if row.iloc[4] is not None else float("nan"),
            "updrs_total":         float("nan"),
            "updrs_speech":        float("nan"),
            "time_post_diagnosis": float("nan"),
        })

    # ── PD sheet (data starts at row 3) ──
    pd_records = []
    for _, row in wb_pd.iloc[3:].iterrows():
        code = str(row.iloc[0]).strip()
        if not code or code == "nan":
            continue
        pd_records.append({
            "code":                code,
            "group":               "PD",
            "gender":              str(row.iloc[1]).strip().upper(),
            "age":                 float(row.iloc[2]) if row.iloc[2] is not None else float("nan"),
            "updrs_total":         float(row.iloc[4]) if row.iloc[4] is not None else float("nan"),
            "updrs_speech":        float(row.iloc[5]) if row.iloc[5] is not None else float("nan"),
            "time_post_diagnosis": float(row.iloc[3]) if row.iloc[3] is not None else float("nan"),
        })

    df = pd.DataFrame(hc_records + pd_records).reset_index(drop=True)
    print(f"Metadata loaded: {len(hc_records)} HC + {len(pd_records)} PD subjects")
    return df


# Audio helpers
def _resample(signal: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample signal to target_sr using scipy rational resampling."""
    if orig_sr == target_sr:
        return signal
    common = gcd(orig_sr, target_sr)
    up   = target_sr // common
    down = orig_sr   // common
    return resample_poly(signal, up, down)


def load_wav(wav_path: str, target_sr: int = TARGET_SR) -> np.ndarray | None:
    """
    Read a WAV file, convert to mono float64, resample to target_sr,
    and normalise amplitude to [-1, 1].
    Returns None on failure.
    """
    try:
        fs, sig = wavfile.read(wav_path)
    except Exception as e:
        print(f"  Warning: Could not read {wav_path}: {e}")
        return None

    sig = sig.astype(np.float64)
    if sig.ndim > 1:
        sig = sig[:, 0]

    sig = _resample(sig, fs, target_sr)

    # Normalise amplitude
    peak = np.max(np.abs(sig))
    if peak > 0:
        sig = sig / peak

    return sig


def split_into_frames(signal: np.ndarray, frame_len: int = FRAME_LEN,
                      hop_len: int = HOP_LEN) -> list[np.ndarray]:
    frames = []
    for start in range(0, len(signal) - frame_len + 1, hop_len):
        frame = signal[start : start + frame_len]
        # Skip near-silent frames (energy < 1% of max possible)
        if np.sqrt(np.mean(frame ** 2)) < 0.01:
            continue
        frames.append(frame)
    return frames


# Severity label helpers
#UPDRS Total → 3 classes: 0=Mild(≤25), 1=Moderate(26-40), 2=Severe(>40
def get_severity_updrs_total(score: float) -> int:
    if score <= 25:
        return 0
    elif score <= 40:
        return 1
    else:
        return 2

#UPDRS Speech → 2 classes: 0=Mild(0-1), 1=Impaired(2-3)
def get_severity_updrs_speech(score: float) -> int:
    if score <= 1:
        return 0
    else:
        return 1



# Dataset loader — Frame-based (PD only, for progression)
def find_subject_folder(task_root: str, group: str, code: str) -> str | None:
    group_dir = os.path.join(task_root, group)
    if not os.path.isdir(group_dir):
        return None
    matches = glob.glob(os.path.join(group_dir, f"{code}_*"))
    if not matches:
        matches = glob.glob(os.path.join(group_dir, f"{code}"))
    return matches[0] if matches else None


def load_dataset_frames(data_root: str = DATA_ROOT,
                        metadata_path: str = METADATA_PATH,
                        speech_task: str = SPEECH_TASK) -> dict:
    """
    For each PD subject:
        1. Locate all WAV files
        2. Split each WAV into 30ms overlapping frames
        3. Extract RN + RQA features per frame
        4. Track which subject each frame belongs to
    """
    df = load_metadata(metadata_path)
    df_pd = df[df["group"] == "PD"].reset_index(drop=True)
    task_root = os.path.join(data_root, speech_task)

    X_frames        = []
    y_updrs_total   = []
    y_updrs_speech  = []
    subject_ids     = []
    subject_codes   = []
    subject_metadata = {}
    feature_names   = None
    skipped         = 0

    print(f"\nProcessing speech task: '{speech_task}' (PD subjects only)")
    print(f"Frame: {FRAME_LEN_MS}ms ({FRAME_LEN} samples), "
          f"Overlap: {int(FRAME_OVERLAP*100)}%, Hop: {HOP_LEN} samples\n")

    for subj_idx, row in df_pd.iterrows():
        code = row["code"]
        sev_total  = get_severity_updrs_total(row["updrs_total"])
        sev_speech = get_severity_updrs_speech(row["updrs_speech"])

        # Locate audio folder
        subj_folder = find_subject_folder(task_root, "PD", code)
        if subj_folder is None:
            print(f"  [SKIP] Folder not found for {code}")
            skipped += 1
            continue

        wav_files = sorted(glob.glob(os.path.join(subj_folder, "*.wav")))
        if not wav_files:
            print(f"  [SKIP] No WAV files in {subj_folder}")
            skipped += 1
            continue

        subject_id = len(subject_codes)
        subject_codes.append(code)
        subject_metadata[code] = {
            "updrs_total": row["updrs_total"],
            "updrs_speech": row["updrs_speech"],
            "age": row["age"],
            "gender": row["gender"],
            "time_post_diagnosis": row["time_post_diagnosis"],
            "sev_total_label": sev_total,
            "sev_speech_label": sev_speech,
        }

        n_frames_subject = 0
        n_failed = 0

        for wav_path in wav_files:
            signal = load_wav(wav_path)
            if signal is None:
                continue

            frames = split_into_frames(signal)

            for frame in frames:
                feats = extract_all_features(frame, recurrence_rate=RECURRENCE_RATE)
                if feats is None:
                    n_failed += 1
                    continue

                if feature_names is None:
                    feature_names = sorted(feats.keys())

                X_frames.append([feats[k] for k in sorted(feats.keys())])
                y_updrs_total.append(sev_total)
                y_updrs_speech.append(sev_speech)
                subject_ids.append(subject_id)
                n_frames_subject += 1

        print(f"  [OK] {code}  UPDRS_T={int(row['updrs_total']):>3d} (stage {sev_total})  "
              f"UPDRS_S={int(row['updrs_speech'])} (stage {sev_speech})  "
              f"frames={n_frames_subject}  failed={n_failed}")

    print(f"\nDone. {len(subject_codes)} subjects, "
          f"{len(X_frames)} total frames, {skipped} subjects skipped.")

    return {
        "X_frames":         np.array(X_frames) if X_frames else np.array([]),
        "y_updrs_total":    np.array(y_updrs_total),
        "y_updrs_speech":   np.array(y_updrs_speech),
        "subject_ids":      np.array(subject_ids),
        "subject_codes":    subject_codes,
        "subject_metadata": subject_metadata,
        "feature_names":    feature_names or [],
    }


# Dataset loader — Whole-signal (all subjects, for binary PD/HC)
def load_dataset_binary(data_root: str = DATA_ROOT,
                        metadata_path: str = METADATA_PATH,
                        speech_task: str = SPEECH_TASK) -> tuple:
    from scipy.signal import resample

    df = load_metadata(metadata_path)
    task_root = os.path.join(data_root, speech_task)

    X_all, y_binary, feature_names = [], [], None
    RP_POINTS = 500  # downsample for speed in whole-signal mode

    print(f"\nProcessing speech task: '{speech_task}' (all subjects, whole-signal)")

    for _, row in df.iterrows():
        code, group = row["code"], row["group"]
        subj_folder = find_subject_folder(task_root, group, code)
        if subj_folder is None:
            continue

        wav_files = sorted(glob.glob(os.path.join(subj_folder, "*.wav")))
        if not wav_files:
            continue

        subject_features = []
        for wav_path in wav_files:
            signal = load_wav(wav_path)
            if signal is None:
                continue
            # Take central 0.5s and downsample
            chunk_len = int(0.5 * TARGET_SR)
            if len(signal) > chunk_len:
                start = (len(signal) - chunk_len) // 2
                signal = signal[start: start + chunk_len]
            if len(signal) > RP_POINTS:
                signal = resample(signal, RP_POINTS)

            feats = extract_all_features(signal, recurrence_rate=RECURRENCE_RATE)
            if feats is None:
                continue
            if feature_names is None:
                feature_names = sorted(feats.keys())
            subject_features.append([feats[k] for k in sorted(feats.keys())])

        if subject_features:
            avg = np.mean(subject_features, axis=0).tolist()
            age = row["age"] if not np.isnan(row["age"]) else 0.0
            gender = 1.0 if row["gender"] == "M" else 0.0
            avg.extend([age, gender])
            X_all.append(avg)
            y_binary.append(0 if group == "HC" else 1)

    if feature_names:
        feature_names = feature_names + ["Age", "Gender"]

    return np.array(X_all), np.array(y_binary), feature_names or []


# Entry point
def main():
    print("=" * 65)
    print(" PD Severity Progression via Frame-Based Recurrence Analysis")
    print(" Speech → Frames → Phase Space → RP/RN → Staging → ML")
    print("=" * 65)
    #  PRIMARY TASK: PD Severity Staging (frame-based)
    data = load_dataset_frames()

    if len(data["X_frames"]) == 0:
        print("\nNo valid frame data extracted. Exiting.")
        return

    X       = data["X_frames"]
    subj_ids = data["subject_ids"]
    n_subj   = len(data["subject_codes"])

    print(f"\nFrame matrix: {X.shape[0]} frames × {X.shape[1]} features")
    print(f"Subjects: {n_subj}")
    print(f"Features: {data['feature_names']}")

    # ── Scheme A: UPDRS Total (3-class) ──
    print("\n" + "═" * 65)
    print(" Scheme A: UPDRS Total Severity (Mild / Moderate / Severe)")
    print("═" * 65)
    y_total = data["y_updrs_total"]
    unique, counts = np.unique(y_total, return_counts=True)
    for u, c in zip(unique, counts):
        label = ["Mild", "Moderate", "Severe"][u]
        n_subj_class = len(set(subj_ids[y_total == u]))
        print(f"  Stage {u} ({label:>8s}): {c:>5d} frames from {n_subj_class} subjects")

    run_progression_pipeline(X, y_total, subj_ids,
                             data["subject_codes"],
                             task_name="UPDRS Total Severity")

    # ── Scheme B: UPDRS Speech (2-class) ──
    print("\n" + "═" * 65)
    print(" Scheme B: UPDRS Speech Severity (Mild / Impaired)")
    print("═" * 65)
    y_speech = data["y_updrs_speech"]
    unique, counts = np.unique(y_speech, return_counts=True)
    for u, c in zip(unique, counts):
        label = ["Mild", "Impaired"][u]
        n_subj_class = len(set(subj_ids[y_speech == u]))
        print(f"  Stage {u} ({label:>8s}): {c:>5d} frames from {n_subj_class} subjects")

    run_progression_pipeline(X, y_speech, subj_ids,
                             data["subject_codes"],
                             task_name="UPDRS Speech Severity")

    #  SECONDARY TASK: Binary PD vs HC (whole-signal, for reference)
    print("\n" + "═" * 65)
    print(" Secondary: Binary PD vs HC Classification")
    print("═" * 65)
    X_bin, y_bin, feat_names_bin = load_dataset_binary()
    if len(X_bin) > 0:
        n_hc = int(np.sum(y_bin == 0))
        n_pd = int(np.sum(y_bin == 1))
        print(f"  {n_hc} HC + {n_pd} PD subjects, {X_bin.shape[1]} features")
        run_ml_pipeline(X_bin, y_bin, task_name="PD vs HC (Binary)")

    print("\n" + "═" * 65)
    print(" Pipeline completed.")
    print("═" * 65)


if __name__ == "__main__":
    main()
