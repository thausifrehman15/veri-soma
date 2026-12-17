"""Unit tests for scripts/eval_map_against_gt.py (offline SE(2) GT map-generation evaluator)."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image
import yaml

from scripts.eval_map_against_gt import LoadedMap, evaluate_map_against_gt, load_ros_map


def _make_synthetic_loop_map(name: str = "gt_loop", missing_right_wing: bool = False, add_ghost_wall: bool = False) -> LoadedMap:
    """Create a 160x160 @ 0.05m (8m x 8m) rectangular corridor loop map."""
    h, w = 160, 160
    free = np.zeros((h, w), dtype=bool)
    occ = np.zeros((h, w), dtype=bool)

    # Outer corridor loop: x in [20..140], y in [20..140], corridor width 24 px (1.2m), inner island [44..116]
    free[20:44, 20:140] = True     # top corridor
    free[116:140, 20:140] = True   # bottom corridor
    free[20:140, 20:44] = True     # left corridor
    if not missing_right_wing:
        free[20:140, 116:140] = True  # right corridor (closes loop!)

    # Walls are 2 px border around free space
    dil = cv2.dilate(free.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    occ = dil & (~free)
    if add_ghost_wall:
        # Add a fake drifted ghost wall right across the interior of the top corridor
        occ[30:33, 45:115] = True

    return LoadedMap(name=name, resolution=0.05, origin_xy=(0.0, 0.0), free_mask=free, occ_mask=occ)


def _rotate_and_shift_map(m: LoadedMap, deg: float) -> LoadedMap:
    th = math.radians(deg)
    h, w = m.free_mask.shape
    c, s = math.cos(th), math.sin(th)
    M = np.array([[c, -s, 110 - c * 80 + s * 80], [s, c, 95 - s * 80 - c * 80]], dtype=np.float32)
    rf = cv2.warpAffine(m.free_mask.astype(np.uint8) * 255, M, (220, 200), flags=cv2.INTER_NEAREST) > 127
    ro = cv2.warpAffine(m.occ_mask.astype(np.uint8) * 255, M, (220, 200), flags=cv2.INTER_NEAREST) > 127
    return LoadedMap(name=m.name + "_rot", resolution=m.resolution, origin_xy=(-2.0, -1.0), free_mask=rf, occ_mask=ro)


class TestEvalMapAgainstGT(unittest.TestCase):
    def test_exact_se2_recovery_on_rotated_shifted_loop(self) -> None:
        gt = _make_synthetic_loop_map("gt")
        run = _rotate_and_shift_map(gt, deg=97.0)
        with tempfile.TemporaryDirectory() as td:
            ov = Path(td) / "overlay.png"
            res = evaluate_map_against_gt(gt, run, overlay_path=ov)
            self.assertTrue(ov.exists())
        self.assertGreater(res["gt_coverage_pct"], 94.0)
        self.assertGreater(res["wall_f1_15cm_pct"], 94.0)
        self.assertLess(res["chamfer_mean_cm"], 6.0)
        self.assertTrue(res["loop_closed"])
        self.assertEqual(res["gt_loops"], 1)
        self.assertEqual(res["run_loops"], 1)

    def test_partial_map_detects_missing_wing_and_open_loop(self) -> None:
        gt = _make_synthetic_loop_map("gt")
        partial = _rotate_and_shift_map(_make_synthetic_loop_map("partial", missing_right_wing=True), deg=90.0)
        res = evaluate_map_against_gt(gt, partial)
        self.assertLess(res["gt_coverage_pct"], 88.0)
        self.assertGreater(res["gt_coverage_pct"], 60.0)
        self.assertFalse(res["loop_closed"])
        self.assertEqual(res["run_loops"], 0)

    def test_ghost_wall_drops_precision_and_yaml_loader_roundtrip(self) -> None:
        gt = _make_synthetic_loop_map("gt")
        drifted = _make_synthetic_loop_map("drifted", add_ghost_wall=True)
        res = evaluate_map_against_gt(gt, drifted)
        self.assertLess(res["wall_prec_15cm_pct"], 95.0)
        self.assertGreater(res["chamfer_mean_cm"], 1.5)

        # Roundtrip load_ros_map on disk
        with tempfile.TemporaryDirectory() as td:
            img = np.full(gt.free_mask.shape, 205, dtype=np.uint8)
            img[gt.free_mask] = 254
            img[gt.occ_mask] = 0
            pgm = Path(td) / "demo.pgm"
            yml = Path(td) / "demo.yaml"
            Image.fromarray(img).save(pgm)
            yml.write_text(
                yaml.safe_dump({"image": "demo.pgm", "resolution": 0.05, "origin": [0.0, 0.0, 0.0], "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.25}),
                encoding="utf-8",
            )
            loaded = load_ros_map(yml)
            self.assertEqual(int(np.count_nonzero(loaded.free_mask)), int(np.count_nonzero(gt.free_mask)))
            self.assertEqual(int(np.count_nonzero(loaded.occ_mask)), int(np.count_nonzero(gt.occ_mask)))

    def test_paper_metrics_ci95_and_log_parser(self) -> None:
        from scripts.generate_paper_metrics import compute_mean_ci95, infer_mode_from_name, parse_explorer_states_log

        self.assertEqual(infer_mode_from_name("eval_baseline"), "baseline")
        self.assertEqual(infer_mode_from_name("eval_belief2"), "belief")
        self.assertEqual(infer_mode_from_name("eval_chooser2"), "vlm_chooser")

        s1 = compute_mean_ci95([75.0, 77.0, 79.0])
        self.assertEqual(s1["n"], 3)
        self.assertAlmostEqual(s1["mean"], 77.0, places=2)
        self.assertGreater(s1["ci95_half"], 0.0)

        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "explorer_states.log"
            lp.write_text(
                "[17:20:00] [NAV2] +01:30 | state=EXPLORE_FRONTIER | act=WAIT_NAV | goal=(+1,+1) | cov=45.2m2 | T=4\n"
                "[17:25:11] [DONE] Autonomous mapping finished: returned_home (dist_to_home=1.54m, coverage_plateau_mapped) | completed_cleanly=True | dist_to_home=1.54m | cov=182.7m2\n",
                encoding="utf-8",
            )
            parsed = parse_explorer_states_log(lp)
            self.assertEqual(parsed["cov_curve"], [(90.0, 45.2)])
            self.assertTrue(parsed["completed_cleanly"])
            self.assertAlmostEqual(parsed["dist_to_home_m"], 1.54, places=2)


if __name__ == "__main__":
    unittest.main()
