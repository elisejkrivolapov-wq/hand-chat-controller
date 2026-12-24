"""Тесты классификатора жестов, трекера, сглаживания, конфига и HUD (без камеры)."""
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import hand_hello as H

WRIST = (0.50, 0.90, 0.0)


def make_hand(extended: set[str], thumb_dir: str = "up") -> list:
    pts: list = [None] * 21
    pts[0] = WRIST
    xs = {"index": 0.44, "middle": 0.50, "ring": 0.56, "pinky": 0.62}
    mcp_y = 0.60
    for name, x in xs.items():
        mcp, pip, dip, tip = H.FINGER_JOINTS[name]
        pts[mcp] = (x, mcp_y, 0.0)
        if name in extended:
            pts[pip] = (x, 0.50, 0.0)
            pts[dip] = (x, 0.42, 0.0)
            pts[tip] = (x, 0.34, 0.0)
        else:
            pts[pip] = (x, 0.67, 0.0)
            pts[dip] = (x + 0.01, 0.63, 0.02)
            pts[tip] = (x + 0.02, 0.60, 0.04)
    pts[1] = (0.44, 0.74, 0.0)
    if "thumb" in extended:
        if thumb_dir == "up":
            pts[2] = (0.36, 0.68, 0.0)
            pts[3] = (0.31, 0.60, 0.0)
            pts[4] = (0.27, 0.52, 0.0)
        else:
            pts[2] = (0.36, 0.80, 0.0)
            pts[3] = (0.30, 0.86, 0.0)
            pts[4] = (0.26, 0.92, 0.0)
    else:
        pts[2] = (0.45, 0.70, 0.01)
        pts[3] = (0.47, 0.66, 0.02)
        pts[4] = (0.49, 0.63, 0.03)
    return pts


def pinch_hand() -> list:
    pts = make_hand({"middle", "ring", "pinky"})
    pts[6] = (0.44, 0.56, 0.0)
    pts[7] = (0.42, 0.50, 0.0)
    pts[8] = (0.40, 0.44, 0.0)
    pts[2] = (0.40, 0.60, 0.0)
    pts[3] = (0.40, 0.52, 0.0)
    pts[4] = (0.40, 0.45, 0.0)
    return pts


class GestureClassificationTests(unittest.TestCase):
    def test_gestures(self):
        cases = [
            ("open palm", make_hand({"index", "middle", "ring", "pinky"}), None),
            ("middle", make_hand({"middle"}), "middle"),
            ("thumbs up", make_hand({"thumb"}, "up"), "thumbs_up"),
            ("thumbs down", make_hand({"thumb"}, "down"), "thumbs_down"),
            ("victory", make_hand({"index", "middle"}), "victory"),
            ("rock", make_hand({"index", "pinky"}), "rock"),
            ("shaka", make_hand({"thumb", "pinky"}), "shaka"),
            ("pinch", pinch_hand(), "pinch"),
        ]
        for name, pts, expected in cases:
            with self.subTest(name=name):
                self.assertEqual(H.classify_gesture(pts), expected)

    def test_incomplete_landmarks(self):
        self.assertIsNone(H.classify_gesture([]))


class GeometryTests(unittest.TestCase):
    def test_angle(self):
        self.assertTrue(math.isfinite(H._angle((0, 0, 0), (1, 0, 0), (1, 1, 0))))
        self.assertAlmostEqual(H._angle((0, 0, 0), (1, 0, 0), (2, 0, 0)), 180.0)
        self.assertAlmostEqual(H._angle((0, 0, 0), (1, 0, 0), (1, 1, 0)), 90.0)

    def test_degenerate_angle(self):
        self.assertEqual(H._angle((0, 0, 0), (0, 0, 0), (1, 1, 0)), 0.0)


class SmootherTests(unittest.TestCase):
    def test_majority_vote(self):
        smooth = H.GestureSmoother(window=5, min_votes=3)
        self.assertIsNone(smooth.update("victory"))
        self.assertIsNone(smooth.update("victory"))
        self.assertEqual(smooth.update("victory"), "victory")
        self.assertIsNone(smooth.update("rock"))
        self.assertIsNone(smooth.update("rock"))
        self.assertEqual(smooth.update("rock"), "rock")

    def test_none_resets_output(self):
        smooth = H.GestureSmoother(window=5, min_votes=3)
        for _ in range(3):
            smooth.update("pinch")
        self.assertIsNone(smooth.update(None))
        smooth.reset()
        self.assertIsNone(smooth.update("pinch"))


class TrackerTests(unittest.TestCase):
    def test_hold_and_cooldown(self):
        t = H.GestureTracker(hold=0.35, cooldown=3.0)
        self.assertIsNone(t.update("victory", 0.0)[0])
        self.assertIsNone(t.update("victory", 0.2)[0])
        fired, progress, _ = t.update("victory", 0.40)
        self.assertEqual(fired, "victory")
        self.assertEqual(progress, 1.0)
        self.assertIsNone(t.update("victory", 0.80)[0])
        self.assertIsNone(t.update("victory", 3.39)[0])
        self.assertEqual(t.update("victory", 3.50)[0], "victory")
        self.assertIsNone(t.update(None, 4.0)[0])
        self.assertIsNone(t.update("victory", 4.1)[0])
        self.assertIsNone(t.update("victory", 4.5)[0])
        self.assertEqual(t.update("victory", 6.5)[0], "victory")

    def test_zero_hold_fires_immediately(self):
        t = H.GestureTracker(hold=0.0, cooldown=0.0)
        self.assertEqual(t.update("rock", 0.0)[0], "rock")

    def test_switching_gesture_resets_hold(self):
        t = H.GestureTracker(hold=0.5, cooldown=0.0)
        self.assertIsNone(t.update("rock", 0.0)[0])
        self.assertIsNone(t.update("victory", 0.3)[0])
        self.assertIsNone(t.update("victory", 0.6)[0])
        self.assertEqual(t.update("victory", 0.8)[0], "victory")


class ConfigTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.json"
            cfg = H.Config()
            cfg.phrases["pinch"] = "Тестовое сообщение"
            cfg.phrases["middle"] = ""
            cfg.cooldown = 2.5
            cfg.sound = True
            H.save_config(cfg, path)
            loaded = H.load_config(path)
            self.assertEqual(loaded.phrases["pinch"], "Тестовое сообщение")
            self.assertEqual(loaded.phrases["middle"], "")
            self.assertEqual(loaded.cooldown, 2.5)
            self.assertTrue(loaded.sound)

    def test_missing_file_returns_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            loaded = H.load_config(Path(tmp) / "нет.json")
            self.assertEqual(loaded.phrases, H.DEFAULT_PHRASES)

    def test_broken_file_returns_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.json"
            path.write_text("{это не json", encoding="utf-8")
            loaded = H.load_config(path)
            self.assertEqual(loaded.cooldown, 3.0)

    def test_values_are_clamped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.json"
            path.write_text('{"cooldown": 999, "hold": -5, "confidence": 5, '
                            '"camera_index": -2, "auto_enter": "нет"}', encoding="utf-8")
            loaded = H.load_config(path)
            self.assertEqual(loaded.cooldown, 60.0)
            self.assertEqual(loaded.hold, 0.0)
            self.assertEqual(loaded.confidence, 0.95)
            self.assertEqual(loaded.camera_index, 0)
            self.assertTrue(loaded.auto_enter)

    def test_enabled_phrases(self):
        cfg = H.Config()
        cfg.phrases["middle"] = "   "
        cfg.phrases["rock"] = " Рок! "
        active = H.enabled_phrases(cfg)
        self.assertNotIn("middle", active)
        self.assertEqual(active["rock"], "Рок!")

    def test_parse_args(self):
        cfg = H.parse_args(["--camera", "1", "--cooldown", "5", "--no-enter",
                            "--dry-run", "--sound", "--exit-after", "2"])
        self.assertEqual(cfg.camera_index, 1)
        self.assertEqual(cfg.cooldown, 5.0)
        self.assertFalse(cfg.auto_enter)
        self.assertTrue(cfg.dry_run)
        self.assertTrue(cfg.sound)
        self.assertEqual(cfg.exit_after, 2.0)

    def test_parse_args_cli_overrides_config(self):
        base = H.Config()
        base.hold = 0.9
        base.phrases["pinch"] = "Из конфига"
        cfg = H.parse_args(["--hold", "0.1"], base=base)
        self.assertEqual(cfg.hold, 0.1)
        self.assertEqual(cfg.phrases["pinch"], "Из конфига")
        cfg.phrases["pinch"] = "Изменено"
        self.assertEqual(base.phrases["pinch"], "Из конфига")


class HudTests(unittest.TestCase):
    def test_draw_hud_without_camera(self):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        cfg = H.Config()
        state = H.HudState(fps=30.0, paused=False, gesture="victory",
                           progress=0.6, cooldown_left=0.0, show_legend=True)
        renderer = H.HudRenderer()
        renderer.draw(frame, cfg, state)
        self.assertEqual(frame.shape, (540, 960, 3))
        self.assertGreater(int(frame.sum()), 0)

    def test_draw_paused_and_disabled(self):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        cfg = H.Config()
        cfg.phrases["rock"] = ""
        state = H.HudState(fps=12.0, paused=True, gesture="rock",
                           progress=1.0, cooldown_left=1.2, show_legend=False)
        H.draw_hud(frame, cfg, state)
        self.assertEqual(frame.shape, (540, 960, 3))

    def test_transliteration(self):
        self.assertEqual(H._latin("Привет"), "Privet")
        self.assertEqual(H._latin("Рок!"), "Rok!")

    def test_draw_hand(self):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        pts = [(float(x), float(y), 0.0) for x, y, _ in make_hand({"victory"})]
        H.draw_hand(frame, pts, "victory")
        self.assertGreater(int(frame.sum()), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
