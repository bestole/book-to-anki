"""Exercise both CNN entry points using only generated images and weights."""

import io
import json
import tempfile
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from matplotlib import colormaps
from PIL import Image

HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch

    from experiments import visualize_cnn as views
    from src.detectors import cnn_detector as cnn
    from src.detectors.unet import TinyUNet


@unittest.skipUnless(HAS_TORCH, "Optional PyTorch dependency missing")
class CnnCliTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(folder))
        self.color = np.random.default_rng(19).integers(0, 256, (129, 91, 3), dtype=np.uint8)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            model = TinyUNet()
        torch.nn.init.zeros_(model.out.bias)
        self.weights = Path("custom.pt")
        torch.save(model.state_dict(), self.weights)

    def visualize(self, source, *args):
        before = set(views.OUTPUT.glob("*/diagnostics.json"))
        with redirect_stdout(io.StringIO()):
            views.main([source, *args])
        report, = set(views.OUTPUT.glob("*/diagnostics.json")) - before
        return report.parent, json.loads(report.read_text(encoding="utf-8"))

    def test_color_png_and_jpeg_match_across_clis(self):
        for suffix in ("png", "jpg"):
            with self.subTest(suffix=suffix):
                source = f"pattern.{suffix}"
                self.assertTrue(cv2.imwrite(source, self.color))
                expected = cv2.cvtColor(cv2.imread(source), cv2.COLOR_BGR2GRAY)
                output = f"mask-{suffix}.png"
                # Record both real predictions so an unchanged binary mask cannot
                # hide a difference in grayscale input or raw scores.
                predictions = []
                predict = cnn.predict

                def record(page, model, plan):
                    np.testing.assert_array_equal(page, expected)
                    result = predict(page, model, plan)
                    if plan == "fixed128":
                        predictions.append(result.logits)
                    return result

                with patch.object(cnn, "predict", record):
                    cnn.main([source, str(self.weights), output])
                self.assertEqual(len(predictions), 1)
                with patch.object(views, "predict", record):
                    run, info = self.visualize(source, "--weights", str(self.weights))
                self.assertGreater(len(predictions), 1)
                np.testing.assert_array_equal(predictions[0], predictions[-1])
                full = run / "full"
                np.testing.assert_array_equal(np.array(Image.open(full / "original.png")), expected)
                np.testing.assert_array_equal(np.array(Image.open(full / "mask.png")),
                                              np.array(Image.open(output)))
                self.assertEqual(info["source"], source)
                self.assertEqual(info["weights"], str(self.weights))
                self.assertNotIn("crop", info)

    def test_long_input_name_does_not_overflow_output_directory_name(self):
        source = "x" * 231 + ".png"
        self.assertTrue(cv2.imwrite(source, self.color))
        run, info = self.visualize(source, "--weights", str(self.weights))
        self.assertEqual(info["source"], source)
        self.assertTrue((run / "full/comparison.png").is_file())

    def test_default_weights_and_explicit_crop_without_kit(self):
        Path("models").mkdir()
        self.weights.rename("models/underline.pt")
        self.assertTrue(cv2.imwrite("another.png", self.color))
        run, info = self.visualize("another.png", "--crop", "4", "2", "11", "29")
        self.assertEqual(info["weights"], "models/underline.pt")
        self.assertEqual(info["photo_to_crop"][0][2], -4)
        self.assertEqual(info["photo_to_crop"][1][2], -2)
        crop = np.array(Image.open(run / "crop/original.png"))
        np.testing.assert_array_equal(crop, cv2.cvtColor(self.color, cv2.COLOR_BGR2GRAY)[2:29, 4:11])

    def assert_cli_error(self, source, message):
        for entry, args in [(cnn.main, [source, str(self.weights), "mask.png"]),
                            (views.main, [source, "--weights", str(self.weights)])]:
            with self.subTest(cli=entry.__module__):
                stderr = io.StringIO()
                with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                    entry(args)
                self.assertEqual(error.exception.code, 2)
                self.assertIn(message, stderr.getvalue())
                self.assertFalse(Path("mask.png").exists())
                self.assertFalse(views.OUTPUT.exists())

    def test_reject_16_bit_images(self):
        self.assertTrue(cv2.imwrite("deep.png", self.color.astype(np.uint16) * 257))
        self.assert_cli_error("deep.png", "8-bit")

    def test_bad_checkpoints_fail_before_output(self):
        self.assertTrue(cv2.imwrite("input.png", self.color))
        for bad in (b"", b"not a checkpoint", b"bad checkpoint", b"PK\x03\x04broken", b"\x80\x02X",
                    {"out.bias": torch.ones(2)}, [1], {42: None}):
            with self.subTest(contents=bad):
                if isinstance(bad, bytes):
                    self.weights.write_bytes(bad)
                else:
                    torch.save(bad, self.weights)
                self.assert_cli_error("input.png", "checkpoint")
                with self.assertRaisesRegex(ValueError, "checkpoint"):
                    cnn.load_model(self.weights)

    def test_narrow_panels_keep_pixels_and_legend(self):
        for width in (1, 17, 63, 64):
            with self.subTest(width=width):
                page = self.color[:7, :width, 0]
                result = cnn.Prediction(page.astype(np.float32) / 255 - 0.5)
                folder = Path(str(width))
                views.save_views(folder, page, result, "Narrow input")
                heat = np.array(Image.open(folder / "heatmap.png"))
                scores = torch.sigmoid(torch.from_numpy(result.logits)).numpy()
                colors = colormaps["inferno"]
                np.testing.assert_array_equal(heat[:7, :width], colors(scores, bytes=True)[:, :, :3])
                np.testing.assert_array_equal(np.array(Image.open(folder / "original.png")), page)
                np.testing.assert_array_equal(np.array(Image.open(folder / "mask.png")), result.mask * 255)
                # The legend should span the full scale even for a single pixel.
                for value in (0.0, 1.0):
                    rgb = colors(value, bytes=True)[:3]
                    self.assertTrue(np.all(heat[7:] == rgb, axis=2).any())
