import os
import tempfile
import unittest
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.data_loader import (
    _generate_sequence,
    _make_windows,
    _split_xy,
    load_generated,
    load_ohio_T1DM_insulin_cho,
    load_OhioT1DM,
    process_segments,
)


def _write_ohio_xml(filepath: str, patient_id: str, glucose_series, boluses=None, meals=None):
    """Write a minimal OhioT1DM-compatible XML file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    lines = [
        f'<patient id="{patient_id}" weight="70" insulin_type="Novolog">',
        "  <glucose_level>",
    ]
    for ts, val in glucose_series:
        lines.append(f'    <event ts="{ts.strftime("%d-%m-%Y %H:%M:%S")}" value="{val}"/>')
    lines.append("  </glucose_level>")
    if boluses is not None:
        lines.append("  <bolus>")
        for ts, dose in boluses:
            lines.append(f'    <event ts_begin="{ts.strftime("%d-%m-%Y %H:%M:%S")}" dose="{dose}"/>')
        lines.append("  </bolus>")
    if meals is not None:
        lines.append("  <meal>")
        for ts, carbs in meals:
            lines.append(f'    <event ts="{ts.strftime("%d-%m-%Y %H:%M:%S")}" carbs="{carbs}"/>')
        lines.append("  </meal>")
    lines.append("</patient>")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _make_segment(start: datetime, length: int, start_val: float) -> list:
    return [(start + timedelta(minutes=5 * i), start_val + i) for i in range(length)]


class TestDataPipeline(unittest.TestCase):
    def test_process_segments_splits_on_gaps(self):
        t0 = datetime(2025, 1, 1, 8, 0, 0)
        # 3 consecutive 5-min points, 1 slightly jittered (5.3 min, within 10%), then a 15-min gap
        timestamps = pd.Series([
            t0,
            t0 + timedelta(minutes=5),
            t0 + timedelta(minutes=10),
            t0 + timedelta(minutes=15, seconds=18),
            t0 + timedelta(minutes=30, seconds=18),
            t0 + timedelta(minutes=35, seconds=18),
        ])
        values = np.array([100, 105, 110, 115, 200, 205], dtype=np.float32)

        segs = process_segments(timestamps, values, delta_time=5.0, accepted_interval=0.1)
        self.assertEqual(len(segs), 2)
        np.testing.assert_array_equal(segs[0], [100, 105, 110, 115])
        np.testing.assert_array_equal(segs[1], [200, 205])

    def test_make_windows_and_split_xy(self):
        seg = np.arange(8, dtype=np.float32)
        windows = _make_windows([seg], len_seq=6)
        # 8 - 6 + 1 = 3 windows, including the last one [2, 3, 4, 5, 6, 7]
        self.assertEqual(windows.shape, (3, 6))
        np.testing.assert_array_equal(windows[-1], [2, 3, 4, 5, 6, 7])

        # Multi-feature segment: y should only contain feature 0 (glucose)
        seg_2d = np.stack([np.arange(8), np.arange(100, 108)], axis=1).astype(np.float32)
        w2d = _make_windows([seg_2d], len_seq=6)
        X, y = _split_xy(w2d, look_back=4, horizon=2)
        self.assertEqual(X.shape, (3, 4, 2))
        self.assertEqual(y.shape, (3, 2))
        np.testing.assert_array_equal(y[-1], [6, 7])

    def test_per_patient_val_split_and_no_overlap(self):
        t0 = datetime(2025, 1, 1, 8, 0, 0)
        with tempfile.TemporaryDirectory() as tmpdir:
            # Patient 1 train: 3 segments (each length 8) separated by 30-min gaps
            # Values in [100..107], [200..207], [300..307]
            p1_train = (
                _make_segment(t0, 8, 100)
                + _make_segment(t0 + timedelta(hours=2), 8, 200)
                + _make_segment(t0 + timedelta(hours=4), 8, 300)
            )
            # Patient 2 train: 3 segments (each length 8)
            # Values in [400..407], [500..507], [600..607]
            p2_train = (
                _make_segment(t0, 8, 400)
                + _make_segment(t0 + timedelta(hours=2), 8, 500)
                + _make_segment(t0 + timedelta(hours=4), 8, 600)
            )
            # Patient 1 test: 1 segment of length 8, values [700..707]
            p1_test = _make_segment(t0 + timedelta(days=1), 8, 700)

            _write_ohio_xml(os.path.join(tmpdir, "OhioT1DM", "train", "559-ws-training.xml"), "559", p1_train)
            _write_ohio_xml(os.path.join(tmpdir, "OhioT1DM", "train", "563-ws-training.xml"), "563", p2_train)
            _write_ohio_xml(os.path.join(tmpdir, "OhioT1DM", "test", "559-ws-testing.xml"), "559", p1_test)

            # look_back=4, horizon=2 => len_seq=6 => 3 windows per 8-step segment
            # With val_size=0.3 on 3 segments per patient: ceil(0.3*3)=1 val segment per patient
            data = load_OhioT1DM(tmpdir, look_back=4, horizon_prediction=2, val_size=0.3)
            X_train, X_val, y_train, y_val = data["train"]
            X_test, y_test = data["test"]

            self.assertEqual(X_train.shape, (12, 4))  # 2 patients * 2 train segs * 3 windows
            self.assertEqual(y_train.shape, (12, 2))
            self.assertEqual(X_val.shape, (6, 4))     # 2 patients * 1 val seg * 3 windows
            self.assertEqual(y_val.shape, (6, 2))
            self.assertEqual(X_test.shape, (3, 4))    # 1 test seg * 3 windows
            self.assertEqual(y_test.shape, (3, 2))

            # Verify each patient's last segment went to val (300s and 600s), earlier to train
            train_prefixes = set((X_train[:, 0] // 100).astype(int).tolist())
            val_prefixes = set((X_val[:, 0] // 100).astype(int).tolist())
            test_prefixes = set((X_test[:, 0] // 100).astype(int).tolist())
            self.assertEqual(train_prefixes, {1, 2, 4, 5})
            self.assertEqual(val_prefixes, {3, 6})
            self.assertEqual(test_prefixes, {7})

            # Verify return_segments=True returns flat dict of arrays
            segs = load_OhioT1DM(tmpdir, return_segments=True)
            self.assertEqual(len(segs["train"]), 6)
            self.assertEqual(len(segs["test"]), 1)

    def test_load_ohio_t1dm_insulin_cho(self):
        t0 = datetime(2025, 1, 1, 8, 0, 0)
        with tempfile.TemporaryDirectory() as tmpdir:
            glucose = _make_segment(t0, 8, 120) + _make_segment(t0 + timedelta(hours=2), 8, 140)
            boluses = [(t0 + timedelta(minutes=5), 4.0)]
            meals = [(t0 + timedelta(minutes=10), 45.0)]
            _write_ohio_xml(
                os.path.join(tmpdir, "OhioT1DM", "train", "559-ws-training.xml"),
                "559",
                glucose,
                boluses=boluses,
                meals=meals,
            )
            _write_ohio_xml(
                os.path.join(tmpdir, "OhioT1DM", "test", "559-ws-testing.xml"),
                "559",
                _make_segment(t0 + timedelta(days=1), 8, 160),
                boluses=[],
                meals=[],
            )

            X_tr, X_val, y_tr, y_val = load_ohio_T1DM_insulin_cho(
                tmpdir,
                data_parse_args={"insulin_model": "iap"},
                look_back=4,
                horizon_prediction=2,
                val_size=0.5,
                train=True,
            )
            self.assertEqual(X_tr.shape, (3, 4, 3))
            self.assertEqual(y_tr.shape, (3, 2))
            self.assertEqual(X_val.shape, (3, 4, 3))
            self.assertEqual(y_val.shape, (3, 2))
            # Carbs and insulin features should be populated (> 0) in the first segment
            self.assertGreater(X_tr[:, :, 1].max(), 0.0)
            self.assertGreater(X_tr[:, :, 2].max(), 0.0)

            X_te, y_te = load_ohio_T1DM_insulin_cho(
                tmpdir, look_back=4, horizon_prediction=2, train=False
            )
            self.assertEqual(X_te.shape, (3, 4, 3))
            self.assertEqual(y_te.shape, (3, 2))

    def test_load_generated(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fpath = os.path.join(tmpdir, "gen.npy")
            # 10 sequences of length 8: first 5 hypo (<70), next 5 hyper (>=180)
            arr = np.full((10, 8), 100.0, dtype=np.float32)
            arr[:5, 6:] = 60.0
            arr[5:, 6:] = 200.0
            np.save(fpath, arr)

            X_tr, X_te, y_reg_tr, y_reg_te, y_clf_tr, y_clf_te = load_generated(
                fpath, LBW=6, PH=2, classes=[180, 70]
            )
            self.assertEqual(X_tr.shape, (8, 6))
            self.assertEqual(X_te.shape, (2, 6))
            self.assertEqual(y_reg_tr.shape, (8, 2))
            self.assertTrue(np.all(y_clf_tr[:5] == 0))  # hypo
            self.assertTrue(np.all(y_clf_te == 2))      # hyper


if __name__ == "__main__":
    unittest.main()
