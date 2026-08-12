import numpy as np
from pyunicorn.timeseries import RecurrencePlot, RecurrenceNetwork
import warnings


# Phase space reconstruction parameters
DEFAULT_TAU = 3    # Time delay (samples). For 30ms frames at 16kHz, tau=3 ≈ 0.19ms
DEFAULT_DIM = 4    # Embedding dimension (m=4, literature standard for PD speech)


def get_optimal_time_delay(signal, max_tau=50):
    sig = signal - np.mean(signal)
    norm = np.dot(sig, sig)
    if norm == 0:
        return DEFAULT_TAU

    for tau in range(1, min(max_tau, len(signal) // 4)):
        acf = np.dot(sig[:-tau], sig[tau:]) / norm
        if acf <= 0:
            return max(1, tau - 1)
    return DEFAULT_TAU


def get_optimal_embedding_dimension(signal, tau, max_dim=10):
    # TODO: implement FNN for data-driven dimension selection
    return DEFAULT_DIM



# RQA features
def extract_rqa_features(signal, tau=None, dim=None, recurrence_rate=0.05):
    if tau is None:
        tau = get_optimal_time_delay(signal)
    if dim is None:
        dim = get_optimal_embedding_dimension(signal, tau)

    min_len = (dim - 1) * tau + 1
    if len(signal) < min_len:
        return None

    try:
        rp = RecurrencePlot(
            time_series=signal,
            dim=dim,
            tau=tau,
            metric="euclidean",
            normalize=False,
            recurrence_rate=recurrence_rate,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)

            features = {
                "RR":     rp.recurrence_rate(),
                "DET":    rp.determinism(),
                "LAM":    rp.laminarity(),
                "L_max":  rp.max_diaglength(),
                "L_mean": rp.average_diaglength(),
                "V_max":  rp.max_vertlength(),
                "V_mean": rp.average_vertlength(),
                "TT":     rp.trapping_time(),
                "ENTR":   rp.diag_entropy(),
            }

            features = {k: (0.0 if np.isnan(v) else float(v))
                        for k, v in features.items()}

        return features

    except Exception as e:
        return None


# Recurrence Network features
def extract_rn_features(signal, tau=None, dim=None, recurrence_rate=0.05):
    """
    The RP matrix is reinterpreted as a graph adjacency matrix:
    - Each state vector = node
    - Each recurrent pair = edge
    """
    if tau is None:
        tau = get_optimal_time_delay(signal)
    if dim is None:
        dim = get_optimal_embedding_dimension(signal, tau)

    min_len = (dim - 1) * tau + 1
    if len(signal) < min_len:
        return None

    try:
        rn = RecurrenceNetwork(
            time_series=signal,
            dim=dim,
            tau=tau,
            metric="euclidean",
            normalize=False,
            recurrence_rate=recurrence_rate,
            silence_level=2,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)

            features = {
                "Avg_Degree":        float(np.mean(rn.degree())),
                "Transitivity":      rn.transitivity(),
                "Global_Clustering": rn.global_clustering(),
                "Local_Clustering":  float(np.mean(rn.local_clustering())),
                "Density":           rn.link_density,
                "Assortativity":     rn.assortativity(),
                "Avg_Path_Length":   rn.average_path_length(),
                "Efficiency":        rn.global_efficiency(),
            }

            features = {k: (0.0 if np.isnan(v) else float(v))
                        for k, v in features.items()}

        return features

    except Exception as e:
        return None


# Combined extraction
def extract_all_features(signal, tau=None, dim=None, recurrence_rate=0.05):
    """
    Extract both RQA (9) and RN (8) features → 17 total per frame.
    Returns merged dict, or None if either extraction fails.
    """
    rqa = extract_rqa_features(signal, tau, dim, recurrence_rate)
    rn  = extract_rn_features(signal,  tau, dim, recurrence_rate)

    if rqa is None or rn is None:
        return None

    return {**rqa, **rn}
