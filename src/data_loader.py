import os
import glob
import logging
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import List, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.interpolate import interp1d
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Choose seed
np.random.seed(42)

TS_FORMAT = "%d-%m-%Y %H:%M:%S"


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _get_split(path: str, root_path: str) -> str:
    """Return 'train' or 'test' from the folder (then file) name, on any OS."""
    rel = os.path.relpath(path, root_path)
    parts = [p.lower() for p in rel.split(os.sep)]
    for chunk in (parts[:-1], parts[-1:]):  # directories first, then the file name
        for p in chunk:
            if "train" in p:
                return "train"
            if "test" in p:
                return "test"
    raise ValueError(f"Cannot tell whether '{path}' is a train or a test file")


def _find_xml(path: str) -> List[str]:
    return sorted(glob.glob(os.path.join(path, "OhioT1DM", "**", "*.xml"), recursive=True))


def _read_glucose(root) -> pd.DataFrame:
    tag = root.find("glucose_level")
    events = [] if tag is None else [(e.attrib["ts"], float(e.attrib["value"]))
                                     for e in tag.findall("event")]
    df = pd.DataFrame(events, columns=["timestamp", "value"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], format=TS_FORMAT)
    df = (df.drop_duplicates("timestamp", keep="last")
            .sort_values("timestamp").reset_index(drop=True))
    df["value"] = df["value"].astype(np.float32)
    return df


def _read_events(root, tag_name: str, ts_attr: str, val_attr: str) -> Tuple[pd.Series, np.ndarray]:
    tag = root.find(tag_name)
    events = [] if tag is None else [(e.attrib[ts_attr], float(e.attrib.get(val_attr, 0)))
                                     for e in tag.findall("event")]
    df = pd.DataFrame(events, columns=["timestamp", "amount"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], format=TS_FORMAT)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df["timestamp"], df["amount"].to_numpy(dtype=np.float64)


def _seconds(ts: pd.Series, ref: pd.Timestamp) -> np.ndarray:
    return ((ts - ref) / pd.Timedelta(seconds=1)).to_numpy(dtype=np.float64)


# ----------------------------------------------------------------------------
# Segments / sequences
# ----------------------------------------------------------------------------
def process_segments(timestamps: pd.Series, values: np.ndarray,
                     delta_time: float = 5.0, accepted_interval: float = 0.1) -> List[np.ndarray]:
    """Split `values` wherever the gap between two timestamps is not ~delta_time minutes.

    Timestamps must be sorted. Returns a list of arrays (rows = time steps).
    """
    values = np.asarray(values)
    if len(values) == 0:
        return []
    ts = pd.to_datetime(pd.Series(timestamps)).to_numpy()
    diffs_min = np.diff(ts) / np.timedelta64(1, "m")
    lo, hi = (1 - accepted_interval) * delta_time, (1 + accepted_interval) * delta_time
    ok = (diffs_min >= lo) & (diffs_min <= hi)
    breaks = np.flatnonzero(~ok) + 1
    return np.split(values, breaks)


def _make_windows(segments: List[np.ndarray], len_seq: int) -> np.ndarray:
    """All stride-1 windows of length len_seq (including the last one) of every segment."""
    out = []
    for s in segments:
        s = np.asarray(s, dtype=np.float32)
        if len(s) >= len_seq:
            w = sliding_window_view(s, len_seq, axis=0)
            out.append(w.transpose(0, 2, 1) if w.ndim == 3 else w)  # (n, len_seq[, F])
    if not out:
        return np.empty((0, len_seq), dtype=np.float32)
    return np.concatenate(out)


def _split_xy(sequences: np.ndarray, look_back: int, horizon: int) -> Tuple[np.ndarray, np.ndarray]:
    X = sequences[:, :look_back]
    y = sequences[:, look_back:look_back + horizon]
    if y.ndim == 3:       # multi-feature input: the target is glucose (feature 0) only
        y = y[..., 0]
    return X, y


def _split_patient_segments(patient_segments: List[List[np.ndarray]], val_size: float,
                            len_seq: int) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Split each patient's valid segments chronologically into train and val (no window overlap)."""
    train_segs, val_segs = [], []
    for segs in patient_segments:
        valid = [s for s in segs if len(s) >= len_seq]
        if not valid:
            continue
        if val_size <= 0:
            train_segs.extend(valid)
            continue
        n_val = int(np.ceil(val_size * len(valid)))
        if len(valid) > 1 and val_size < 1:
            n_val = min(n_val, len(valid) - 1)
        n_train = len(valid) - n_val
        train_segs.extend(valid[:n_train])
        val_segs.extend(valid[n_train:])
    return train_segs, val_segs


def _generate_sequence(segments: List[np.ndarray], look_back: int, horizon_prediction: int,
                       val_size: float = 0, train: bool = True,
                       patient_segments: List[List[np.ndarray]] = None) -> Tuple:
    len_seq = look_back + horizon_prediction

    if train:
        # split at segment level per patient when patient_segments is provided (no window overlaps)
        if patient_segments is not None:
            segments_train, segments_val = _split_patient_segments(patient_segments, val_size, len_seq)
        else:
            n_val = int(np.ceil(val_size * len(segments)))
            n_train = len(segments) - n_val
            segments_train, segments_val = segments[:n_train], segments[n_train:]

        X_train, y_reg_train = _split_xy(_make_windows(segments_train, len_seq), look_back, horizon_prediction)
        X_val, y_reg_val = _split_xy(_make_windows(segments_val, len_seq), look_back, horizon_prediction)
        logger.info("train windows: %d, val windows: %d", len(X_train), len(X_val))
        return X_train, X_val, y_reg_train, y_reg_val

    X_test, y_reg_test = _split_xy(_make_windows(segments, len_seq), look_back, horizon_prediction)
    logger.info("test windows: %d", len(X_test))
    return X_test, y_reg_test


# ----------------------------------------------------------------------------
# Glucose only
# ----------------------------------------------------------------------------
def load_OhioT1DM(path: str, look_back: int = 30, horizon_prediction: int = 6, train: bool = True,
                  classes: list = [180, 60], val_size: float = 0.2, test_size: float = 0.3,
                  return_segments: bool = False, index: int = None, split: bool = True) -> Tuple:
    """
    Load OhioT1DM dataset (from XML files) and preprocess it into sequences.
    Returns {"train": (X_train, X_val, y_train, y_val), "test": (X_test, y_test)}
    (`train`, `classes`, `test_size`, `index`, `split` are kept for compatibility but unused).
    """
    root_path = path
    data = {"train": [], "test": []}

    for xml_path in _find_xml(root_path):
        root = ET.parse(xml_path).getroot()
        df = _read_glucose(root)
        df["id"] = np.int32(root.attrib.get("id", -1))
        df["weight"] = pd.to_numeric(root.attrib.get("weight"), errors="coerce")
        df["insulin_type"] = root.attrib.get("insulin_type")
        data[_get_split(xml_path, root_path)].append(df)

    patient_segments = {"train": [], "test": []}
    for key, dfs in data.items():
        for df in dfs:  # one patient at a time: windows never cross patients
            patient_segments[key].append(process_segments(df["timestamp"], df["value"].to_numpy()))

    if return_segments:
        return {k: [s for segs in v for s in segs] for k, v in patient_segments.items()}

    test_segments = [s for segs in patient_segments["test"] for s in segs]
    sequences = {}
    sequences["train"] = _generate_sequence(
        [], look_back, horizon_prediction, val_size, train=True, patient_segments=patient_segments["train"]
    )
    sequences["test"] = _generate_sequence(test_segments, look_back, horizon_prediction, train=False)
    return sequences


# ----------------------------------------------------------------------------
# Glucose + carbs + insulin
# ----------------------------------------------------------------------------
def parse_timestamp(ts_str):
    return datetime.strptime(ts_str, TS_FORMAT)


def _two_compartment_response(dt_h: np.ndarray, k_a: float, k_e: float) -> np.ndarray:
    """Plasma insulin after a unit bolus (closed form of the original 2-compartment ODE)."""
    dt_h = np.clip(dt_h, 0, None)
    if np.isclose(k_a, k_e):
        return k_a * dt_h * np.exp(-k_a * dt_h)
    return k_a / (k_a - k_e) * (np.exp(-k_e * dt_h) - np.exp(-k_a * dt_h))


def iap_approximation(t_diff_minutes, onset=0, peak=60, duration=240):
    """Triangular insulin activity profile (works on scalars and arrays)."""
    return np.interp(t_diff_minutes, [onset, peak, duration], [0.0, 1.0, 0.0], left=0.0, right=0.0)


def _window_sum(t_events: np.ndarray, amounts: np.ndarray, t_query: np.ndarray, window_s: float) -> np.ndarray:
    """Sum of `amounts` of events in [t - window, t] for every query time (events sorted)."""
    if len(t_events) == 0:
        return np.zeros(len(t_query))
    cs = np.r_[0.0, np.cumsum(amounts)]
    hi = np.searchsorted(t_events, t_query, side="right")
    lo = np.searchsorted(t_events, t_query - window_s, side="left")
    return cs[hi] - cs[lo]


def _insulin_feature(t_g, t_b, dose, model, decay_rate, k_a, k_e, window_s, chunk=1024):
    if len(t_b) == 0:
        return np.zeros(len(t_g))
    if model == "none":   # raw bolus given in the same short window used for carbs
        return _window_sum(t_b, dose, t_g, window_s)

    out = np.zeros(len(t_g))
    for i in range(0, len(t_g), chunk):   # chunked: avoids a huge (N x M) matrix
        dt_h = (t_g[i:i + chunk, None] - t_b[None, :]) / 3600.0
        past = dt_h >= 0
        if model == "decay":
            w = decay_rate ** np.clip(dt_h, 0, None)
        elif model == "two_compartment":
            w = _two_compartment_response(dt_h, k_a, k_e)
        elif model == "iap":
            w = iap_approximation(dt_h * 60.0)
        else:
            raise ValueError("Invalid insulin_model. Choose from 'none', 'decay', 'two_compartment', or 'iap'.")
        out[i:i + chunk] = (np.where(past, w, 0.0) * dose[None, :]).sum(axis=1)
    return out


def parse_dataset(xml_path, insulin_model='none', decay_rate=0.9, k_a=1.0, k_e=0.1, meal_window_minutes=5):
    root = ET.parse(xml_path).getroot()

    glucose_df = _read_glucose(root).rename(columns={"value": "glucose"})
    if glucose_df.empty:
        return pd.DataFrame(columns=["timestamp", "glucose", "carbs_before", "insulin_before"])

    ref = glucose_df["timestamp"].iloc[0]
    t_g = _seconds(glucose_df["timestamp"], ref)

    bolus_ts, bolus_dose = _read_events(root, "bolus", "ts_begin", "dose")
    meal_ts, meal_carbs = _read_events(root, "meal", "ts", "carbs")
    t_b, t_m = _seconds(bolus_ts, ref), _seconds(meal_ts, ref)

    window_s = meal_window_minutes * 60.0
    carbs = _window_sum(t_m, meal_carbs, t_g, window_s)
    insulin = _insulin_feature(t_g, t_b, bolus_dose, insulin_model, decay_rate, k_a, k_e, window_s)

    return pd.DataFrame({
        "timestamp": glucose_df["timestamp"],
        "glucose": glucose_df["glucose"],
        "carbs_before": carbs,
        "insulin_before": insulin,
    })


def load_ohio_T1DM_insulin_cho(path: str, data_parse_args: dict = None, look_back: int = 30,
                               horizon_prediction: int = 6, max_timestamps: int = 2,
                               train: bool = True, classes: list = [180, 60], val_size: float = 0.2,
                               test_size: float = 0.3, return_segments: bool = False,
                               index: int = None, split: bool = True) -> Tuple:
    # copy: never mutate a (default) dict shared between calls
    parse_args = {"insulin_model": "iap"} if data_parse_args is None else dict(data_parse_args)
    wanted = "train" if train else "test"

    patient_segments = []
    for xml_path in _find_xml(path):
        if _get_split(xml_path, path) != wanted:   # only parse what we need
            continue
        df = parse_dataset(xml_path=xml_path, **parse_args)
        values = df[["glucose", "carbs_before", "insulin_before"]].to_numpy()
        patient_segments.append(process_segments(df["timestamp"], values))

    flat_segments = [s for segs in patient_segments for s in segs]
    if return_segments:
        return flat_segments

    return _generate_sequence(
        flat_segments, look_back, horizon_prediction, val_size=val_size, train=train,
        patient_segments=patient_segments if train else None
    )


# ----------------------------------------------------------------------------
# Generated data and utilities
# ----------------------------------------------------------------------------
def load_generated(file_path, LBW=10, PH=6, classes: list = [180, 60], index: int = None):
    generated_sequences = np.load(file_path)
    assert LBW + PH <= generated_sequences.shape[1]
    # split by columns to features and targets (for classification and regression)
    X = generated_sequences[:, :LBW]
    y_reg = generated_sequences[:, LBW:LBW + PH]
    classes = sorted(classes, reverse=True)   # the labelling below needs descending limits
    num_classes = len(classes) + 1
    y_clf = np.ones_like(y_reg) * int(num_classes)
    for num_class, limit in enumerate(classes):
        y_clf = np.where(y_reg < limit, int(num_classes - 1 - num_class), y_clf)

    if index is None:
        y_clf = y_clf.min(axis=1)
    elif isinstance(index, list):
        y_clf = y_clf[:, index].min(axis=1)
    else:
        assert index < PH
        y_clf = y_clf[:, index]
    y_clf = y_clf - 1

    # train val test split
    return train_test_split(X, y_reg, y_clf, test_size=0.2, shuffle=False)


def add_delta_measure(X: np.ndarray) -> np.ndarray:
    assert len(X.shape) == 2
    return np.stack([X[:, 1:], np.diff(X, axis=1)], axis=2)


def _resample(data: np.ndarray, factor: int = 5) -> np.ndarray:
    """Linear upsampling (no FFT ringing). Output length is factor*(n-1)+1."""
    assert len(data.shape) == 2
    n = data.shape[1]
    x_new = np.arange(0, (n - 1) * factor + 1) / factor
    return interp1d(np.arange(n), data, kind="linear", axis=1)(x_new)


def _get_delay(y: np.ndarray, limit: float, direction: str = "up") -> np.ndarray:
    """First crossing of `limit` per row: 'up' = below -> above (original behaviour), 'down' = above -> below."""
    target = -1 if direction == "up" else 1
    crossings = np.where(np.diff(np.int32(np.signbit(y - limit)), axis=1) == target)
    df = pd.DataFrame(crossings).T
    return df.groupby(0).min().reset_index().values


def get_delay_dataset(X: np.ndarray, y: np.ndarray, limit: float = 70, resample: bool = True,
                      direction: str = "up") -> Tuple[np.ndarray, np.ndarray]:
    if resample:
        X = _resample(X)
        y = _resample(y)

    delay = _get_delay(y, limit, direction)

    X = X[delay[:, 0]]
    y = delay[:, 1]
    return X, y