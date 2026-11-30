"""Tests GPU FFT Stage-1 template matching parity with OpenCV and end-to-end chunk overlap."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import Config
import eval_template
import main as stage1
from matcher_gpu import GpuMatcher
from template import template_loader

FRAMES = ROOT_DIR / "assets" / "testing"
SAMPLE_VIDEO = ROOT_DIR / "assets" / "sample_inputs" / "videos" / "bu_anaglyph_deck_10-31-26.mp4"


def _prepared(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (image, *stage1._grayscale(image, True))


def _outcome(result: eval_template.EvaluationResult) -> tuple:
    return (result.found, result.clicked, result.box, result.luminance_ratio)


class TestGpuMatcher(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = Config(debug_plot=False, setup_mode=False)
        cls.templates = [
            t
            for t in template_loader(
                cls.config.template_json_path,
                cls.config.template_img_dir,
                cls.config.resolution,
            )
            if t.px_rois
        ]
        cls.device = "cuda" if torch.cuda.is_available() else "cpu"
        cls.matcher = GpuMatcher(cls.device, cls.config)

    def _compare_images(
        self, images: list[np.ndarray]
    ) -> list[dict[str, eval_template.EvaluationResult | None]]:
        frames = [_prepared(image) for image in images]
        out: list[dict[str, eval_template.EvaluationResult | None]] = []
        for (image, gray, half), matched in zip(
            frames, self.matcher.match(frames, self.templates)
        ):
            results: dict[str, eval_template.EvaluationResult | None] = {}
            for template in self.templates:
                opencv = eval_template.eval(
                    template, image, gray, self.config, img_gray_half=half
                )
                results[template.name] = None
                if matched[template.name] is not None:
                    gpu_res = eval_template.eval(
                        template,
                        image,
                        gray,
                        self.config,
                        img_gray_half=half,
                        matched=matched[template.name],
                    )
                    self.assertEqual(_outcome(gpu_res), _outcome(opencv), template.name)
                    if opencv.found and gpu_res.match is not None and opencv.match is not None:
                        self.assertAlmostEqual(
                            gpu_res.match.confidence,
                            opencv.match.confidence,
                            delta=1e-6,
                        )
                    results[template.name] = opencv
            out.append(results)
        return out

    def test_synthetic_buttons_and_variants_match_opencv(self) -> None:
        rng = np.random.default_rng(7)
        screens: list[np.ndarray] = []
        expected_hits: list[tuple[object, int]] = []
        for template in self.templates:
            for v_idx in (0, len(template.images) - 1):
                screen = rng.integers(40, 90, size=(1080, 1920, 3), dtype=np.uint8)
                button, roi = template.images[v_idx], template.px_rois[0]
                bh, bw = button.shape[:2]
                if roi.y_min + bh <= 1080 and roi.x_min + bw <= 1920:
                    area = screen[roi.y_min : roi.y_min + bh, roi.x_min : roi.x_min + bw]
                    if button.shape[2] == 4:
                        alpha = button[:, :, 3] > 0
                        area[alpha] = button[:, :, :3][alpha]
                    else:
                        area[:] = button[:, :, :3]
                    screens.append(screen)
                    expected_hits.append((template, len(screens) - 1))

        compared = self._compare_images(screens)
        found = 0
        for template, s_idx in expected_hits:
            own = compared[s_idx][template.name]
            if own is not None and own.found:
                found += 1
                self.assertEqual(
                    own.box[:2], (template.px_rois[0].x_min, template.px_rois[0].y_min)
                )
        self.assertGreater(found, len(expected_hits) // 2)

    def test_flat_and_black_screens_defer_appropriately(self) -> None:
        flat = self._compare_images(
            [np.full((1080, 1920, 3), level, np.uint8) for level in (60, 128, 230)]
        )
        self.assertTrue(any(r is None for screen in flat for r in screen.values()))
        self.assertFalse(
            any(r.found for screen in flat for r in screen.values() if r is not None)
        )

        (black,) = self._compare_images([np.zeros((1080, 1920, 3), np.uint8)])
        self.assertEqual(set(black.values()), {None})

    @unittest.skipUnless(FRAMES.exists(), "annotated test frames not present")
    def test_annotated_frames_and_process_frame_parity(self) -> None:
        with open(self.config.template_json_path, encoding="utf-8") as f:
            paths = sorted(
                {
                    frame["path"]
                    for data in json.load(f).values()
                    for frame in data.get("test_frames", [])
                    if frame["path"].startswith("assets/testing/")
                }
            )
        images = [cv2.imread(str(ROOT_DIR / p)) for p in paths]
        images = [im for im in images if im is not None and im.shape == (1080, 1920, 3)]
        self.assertGreater(len(images), 50)

        decided = found = 0
        for start in range(0, len(images), 32):
            for results in self._compare_images(images[start : start + 32]):
                decided += sum(r is not None for r in results.values())
                found += sum(r is not None and r.found for r in results.values())
        self.assertGreater(decided, 0.75 * len(images) * len(self.templates))
        self.assertGreater(found, len(images))

        key = {t.name: i for i, t in enumerate(self.templates)}
        logger = logging.getLogger(__name__)
        pressed_paths = sorted(FRAMES.glob("*/*_pressed_true.jpg"))[:32]
        pressed_imgs = [
            im
            for im in (cv2.imread(str(p)) for p in pressed_paths)
            if im is not None and im.shape == (1080, 1920, 3)
        ]
        frames = [_prepared(im) for im in pressed_imgs]
        clicks = 0
        for at, ((img_bgr, gray, half), matched) in enumerate(
            zip(frames, self.matcher.match(frames, self.templates))
        ):
            vf = SimpleNamespace(image=img_bgr, index=at, timestamp_seconds=0.0)
            alone = stage1._process_frame(vf, self.templates, key, self.config, logger)
            helped = stage1._process_frame(
                vf,
                self.templates,
                key,
                self.config,
                logger,
                (img_bgr, gray, half, matched),
            )
            self.assertEqual((alone[0], alone[3], alone[4]), (helped[0], helped[3], helped[4]))
            clicks += int(alone[3] is not None)
        self.assertGreater(clicks, 10)

    @unittest.skipUnless(SAMPLE_VIDEO.exists(), "sample video not present")
    def test_detect_video_actions_gpu_matches_cpu_parity(self) -> None:
        cfg_cpu = Config(
            input_video_path=str(SAMPLE_VIDEO),
            start_timestamp=0.0,
            end_timestamp=10.0,
            skip_frames=3,
            use_hwaccel=False,
            match_device=None,
            run_benchmark=False,
        )
        cfg_gpu = Config(
            input_video_path=str(SAMPLE_VIDEO),
            start_timestamp=0.0,
            end_timestamp=10.0,
            skip_frames=3,
            use_hwaccel=False,
            match_device=self.device,
            run_benchmark=False,
        )
        payload_cpu, _ = stage1.detect_video_actions(
            cfg_cpu, write_output=False, quiet=True
        )
        payload_gpu, _ = stage1.detect_video_actions(
            cfg_gpu, write_output=False, quiet=True
        )
        self.assertEqual(payload_gpu, payload_cpu)


if __name__ == "__main__":
    unittest.main()
