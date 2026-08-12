import numpy as np
import copy
from collections import Counter
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold


# Progression Pipeline — LOSO + Frame-level + Threshold Voting
THRESHOLDS = [0.40, 0.50, 0.60]   # Confidence thresholds for subject-level voting


def _threshold_vote(frame_predictions: np.ndarray, thresholds: list[float]) -> dict:
    if len(frame_predictions) == 0:
        return {t: (None, 0.0, False) for t in thresholds}

    counts = Counter(frame_predictions.tolist())
    majority_class = counts.most_common(1)[0][0]
    confidence = counts[majority_class] / len(frame_predictions)

    results = {}
    for t in thresholds:
        results[t] = (majority_class, confidence, confidence >= t)
    return results


def run_progression_pipeline(X: np.ndarray, y: np.ndarray,
                             subject_ids: np.ndarray,
                             subject_codes: list[str],
                             task_name: str = "Severity",
                             random_state: int = 42):
    n_classes = len(np.unique(y))
    if n_classes < 2:
        print(f"  [{task_name}] Only {n_classes} class present. Need at least 2.")
        return None

    unique_subjects = sorted(set(subject_ids))
    n_subjects = len(unique_subjects)

    classifiers = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_features="sqrt", random_state=random_state),
        "SVM (RBF)": SVC(
            kernel="rbf", C=1.0, gamma="scale", random_state=random_state),
    }

    all_results = {}

    for clf_name, clf in classifiers.items():
        # Per-threshold storage
        subject_true = []  # true label for each subject
        subject_pred = {t: [] for t in THRESHOLDS}  # predicted label per threshold
        subject_classified = {t: [] for t in THRESHOLDS}  # whether classified

        # ── LOSO: leave one subject out at a time ──
        for test_subj_id in unique_subjects:
            train_mask = subject_ids != test_subj_id
            test_mask  = subject_ids == test_subj_id

            X_train, y_train = X[train_mask], y[train_mask]
            X_test           = X[test_mask]
            y_test_true      = y[test_mask][0]   # all frames of same subject share label

            # Standardise
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s  = scaler.transform(X_test)

            # Train & predict at frame level
            model = copy.deepcopy(clf)
            model.fit(X_train_s, y_train)
            frame_preds = model.predict(X_test_s)

            # Threshold voting
            votes = _threshold_vote(frame_preds, THRESHOLDS)

            subject_true.append(y_test_true)
            for t in THRESHOLDS:
                pred_class, conf, is_classified = votes[t]
                subject_pred[t].append(pred_class)
                subject_classified[t].append(is_classified)

        # ── Compute metrics per threshold ──
        clf_results = {}
        for t in THRESHOLDS:
            true_arr = np.array(subject_true)
            pred_arr = np.array(subject_pred[t])
            classified_mask = np.array(subject_classified[t])

            n_classified = int(classified_mask.sum())

            if n_classified > 0:
                t_true = true_arr[classified_mask]
                t_pred = pred_arr[classified_mask]
                acc = accuracy_score(t_true, t_pred)
                f1  = f1_score(t_true, t_pred, average="weighted", zero_division=0)
                uar = recall_score(t_true, t_pred, average="macro", zero_division=0)
            else:
                acc, f1, uar = 0.0, 0.0, 0.0

            clf_results[t] = {
                "accuracy":     acc,
                "f1":           f1,
                "uar":          uar,
                "n_classified": n_classified,
                "n_total":      n_subjects,
            }

        all_results[clf_name] = clf_results

    # ── Print results ──
    print(f"\n  {'─'*62}")
    print(f"  LOSO Results  [{task_name}]  ({n_subjects} subjects)")
    print(f"  {'─'*62}")

    for clf_name, clf_results in all_results.items():
        print(f"\n  {clf_name}:")
        header = f"    {'Threshold':>10} {'Accuracy':>10} {'F1 (W)':>10} {'UAR':>10} {'Classified':>12}"
        print(header)
        print(f"    {'─'*54}")
        for t in THRESHOLDS:
            r = clf_results[t]
            print(f"    {t:>9.0%}  {r['accuracy']:>9.4f}  {r['f1']:>9.4f}  "
                  f"{r['uar']:>9.4f}  {r['n_classified']:>5d}/{r['n_total']}")
        print(f"    {'─'*54}")

    print(f"  {'─'*62}")

    return all_results


# Simple K-Fold pipeline (for binary PD/HC — secondary task)
def run_ml_pipeline(X, y, task_name: str = "Classification", n_splits: int = 5,
                    random_state: int = 42):
    """
    Standard K-fold CV pipeline with RF + SVM, for binary classification.
    """
    n_classes = len(np.unique(y))
    if n_classes < 2:
        print(f"  [{task_name}] Only {n_classes} class. Need at least 2.")
        return None

    if len(X) < n_splits:
        n_splits = len(X)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    classifiers = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_features="sqrt", random_state=random_state),
        "SVM (RBF)": SVC(
            kernel="rbf", C=1.0, gamma="scale", random_state=random_state),
    }

    all_results = {}
    for clf_name, clf in classifiers.items():
        accs, f1s, uars = [], [], []
        for train_idx, test_idx in skf.split(X, y):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test  = scaler.transform(X_test)

            model = copy.deepcopy(clf)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            accs.append(accuracy_score(y_test, y_pred))
            f1s.append(f1_score(y_test, y_pred, average="weighted", zero_division=0))
            uars.append(recall_score(y_test, y_pred, average="macro", zero_division=0))

        all_results[clf_name] = {
            "accuracy_mean": np.mean(accs), "accuracy_std": np.std(accs),
            "f1_mean": np.mean(f1s), "f1_std": np.std(f1s),
            "uar_mean": np.mean(uars), "uar_std": np.std(uars),
        }

    print(f"\n  {'─'*52}")
    print(f"  Results  [{task_name}]  ({n_splits}-Fold Stratified CV)")
    print(f"  {'─'*52}")
    print(f"  {'Classifier':<20} {'Accuracy':>10} {'F1 (W)':>12} {'UAR':>10}")
    print(f"  {'─'*52}")
    for clf_name, res in all_results.items():
        print(f"  {clf_name:<20} "
              f"{res['accuracy_mean']:.4f}±{res['accuracy_std']:.3f}  "
              f"{res['f1_mean']:.4f}±{res['f1_std']:.3f}  "
              f"{res['uar_mean']:.4f}±{res['uar_std']:.3f}")
    print(f"  {'─'*52}")

    return all_results
