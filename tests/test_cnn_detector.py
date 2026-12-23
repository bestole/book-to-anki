import io
import tempfile
import unittest
from contextlib import redirect_stderr
from importlib.util import find_spec
from pathlib import Path

import cv2
import numpy as np

HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch

    from src.detectors.cnn_detector import Prediction, load_model, main, predict
    from src.detectors.unet import TinyUNet


@unittest.skipUnless(HAS_TORCH, "Optional PyTorch dependency missing")
class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            cls.model = TinyUNet().eval()
        # Remove the random constant offset so the fixture exercises both mask values.
        torch.nn.init.zeros_(cls.model.out.bias)

    def test_model_preserves_spatial_dimensions(self):
        with torch.inference_mode():
            logits = self.model(torch.zeros(2, 1, 12, 20))
        self.assertEqual(logits.shape, (2, 1, 12, 20))

    def test_tiny_blank_and_odd_inputs(self):
        for shape in [(1, 1), (3, 17), (129, 1), (257, 137)]:
            page = np.full(shape, 255, np.uint8)
            original = page.copy()
            for plan in ("page", "fixed128"):
                result = predict(page, self.model, plan)
                self.assertEqual(result.logits.shape, shape)
                self.assertEqual(result.logits.dtype, np.float32)
                self.assertTrue(np.isfinite(result.logits).all())
                self.assertEqual(result.mask.shape, shape)
                self.assertEqual(result.mask.dtype, np.bool_)
                np.testing.assert_array_equal(page, original)

    def test_threshold_includes_zero_and_preserves_scores(self):
        scores = np.array([[-0.01, 0, 0.01]], dtype=np.float32)
        prediction = Prediction(scores.copy())
        np.testing.assert_array_equal(prediction.mask, [[False, True, True]])
        np.testing.assert_array_equal(prediction.logits, scores)

    def test_stitching_preserves_coordinates_and_scale(self):
        # Echo the normalized image so a crop offset changes the expected scores.
        page = np.arange(259 * 13, dtype=np.uint8).reshape(259, 13)
        original = page.copy()
        result = predict(page, torch.nn.Identity())
        np.testing.assert_allclose(result.logits, original.astype(np.float32) / 255)
        np.testing.assert_array_equal(page, original)

    def test_input_windows_replicate_only_outer_edges(self):
        windows = []

        class Recorder(torch.nn.Module):
            def forward(self, x):
                windows.append(x[0, 0].numpy())
                return x

        page = np.arange(259 * 13, dtype=np.uint8).reshape(259, 13)
        predict(page, Recorder())
        padded = np.pad(page, ((0, 1), (0, 3)), mode="edge").astype(np.float32) / 255
        self.assertEqual(len(windows), 3)
        for actual, expected in zip(windows, [padded[:152], padded[104:260], padded[232:]]):
            np.testing.assert_allclose(actual, expected)

    def test_stroke_across_seam_and_odd_edges(self):
        page = np.full((259, 91), 255, np.uint8)
        cv2.line(page, (0, 124), (90, 132), 0, 2)
        cv2.line(page, (70, 250), (90, 258), 40, 2)
        whole = predict(page, self.model, "page")
        tiled = predict(page, self.model)
        self.assertTrue(whole.mask.any() and not whole.mask.all())
        # Float32 convolution reductions can round differently on different shapes.
        np.testing.assert_allclose(tiled.logits, whole.logits, rtol=2e-5, atol=1e-6)
        np.testing.assert_array_equal(tiled.mask, whole.mask)

    def test_reject_invalid_input(self):
        for page in [None, np.zeros((0, 4), np.uint8), np.zeros((4, 0), np.uint8),
                     np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4), np.float32)]:
            with self.assertRaises(ValueError):
                predict(page, self.model)
        with self.assertRaises(ValueError):
            predict(np.zeros((4, 4), np.uint8), self.model, "unknown")

    def test_reject_single_nonfinite_logit(self):
        class BadPixel(torch.nn.Module):
            def forward(self, x):
                scores = x.clone()
                scores[0, 0, -4, -2] = value  # Last original pixel before padding.
                return scores

        page = np.full((129, 11), 255, np.uint8)
        for value in (np.nan, np.inf, -np.inf):
            for plan in ("page", "fixed128"):
                with self.subTest(value=value, plan=plan):
                    with self.assertRaisesRegex(ValueError, "non-finite"):
                        predict(page, BadPixel(), plan)

    def test_cli_rejects_nan_checkpoint_without_writing_mask(self):
        with tempfile.TemporaryDirectory() as folder:
            weights = Path(folder) / "model.pt"
            source = Path(folder) / "blank.png"
            output = Path(folder) / "mask.png"
            state = self.model.state_dict()
            state["out.bias"] = torch.full_like(state["out.bias"], torch.nan)
            torch.save(state, weights)
            self.assertTrue(cv2.imwrite(str(source), np.full((129, 11), 255, np.uint8)))
            stderr = io.StringIO()
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                main([str(source), str(weights), str(output)])
            self.assertEqual(error.exception.code, 2)
            self.assertIn("non-finite", stderr.getvalue())
            self.assertFalse(output.exists())

    def test_local_weights_and_cli_png(self):
        with tempfile.TemporaryDirectory() as folder:
            weights = Path(folder) / "model.pt"
            source = Path(folder) / "page.png"
            output = Path(folder) / "mask.png"
            torch.save(self.model.state_dict(), weights)
            model = load_model(weights)
            self.assertFalse(model.training)
            page = np.arange(17 * 9, dtype=np.uint8).reshape(17, 9)
            self.assertTrue(cv2.imwrite(str(source), page))
            args = [str(source), str(weights), str(output), "--plan", "page"]
            main(args)
            saved = cv2.imread(str(output), cv2.IMREAD_UNCHANGED)
            self.assertEqual(saved.dtype, np.uint8)
            expected = predict(page, self.model, "page").mask.astype(np.uint8) * 255
            np.testing.assert_array_equal(np.unique(saved), [0, 255])
            np.testing.assert_array_equal(saved, expected)
            before = output.read_bytes()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(args)
            self.assertEqual(output.read_bytes(), before)
