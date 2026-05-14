"""
tests/test_equivalence.py
=========================
Comprehensive test suite verifying that the converted ONNX models are
numerically equivalent to the original PyTorch TorchScript (.pt) models.

Test categories:
  1. Graph-level checks   – no custom ops, correct opset, valid schema
  2. Numerical equivalence – PT vs ONNX output with fixed and random inputs
  3. Preprocessing parity  – the Python preprocessing pipeline produces
                             consistent tensors for both backends
  4. Stress tests          – edge-case inputs (zeros, ones, large values)

Usage:
    python -m pytest tests/ -v
    # or run directly:
    python tests/test_equivalence.py
"""

import os
import sys
import glob
import unittest

import numpy as np

# ── Locate project root ─────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR  = os.path.join(PROJECT_ROOT, "src")
PT_DIR   = os.path.join(PROJECT_ROOT, "pt")
ONNX_DIR = os.path.join(PROJECT_ROOT, "onnx")

# ── Import guards ────────────────────────────────────────────────────────────
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import onnx
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    HAS_ORT = False


# ── Helpers ──────────────────────────────────────────────────────────────────

def _model_pairs():
    """Yield (pt_path, onnx_path, short_name) for every model pair."""
    for pt_path in sorted(glob.glob(os.path.join(PT_DIR, "*.pt"))):
        base = os.path.splitext(os.path.basename(pt_path))[0]
        onnx_path = os.path.join(ONNX_DIR, base + ".onnx")
        if os.path.exists(onnx_path):
            yield pt_path, onnx_path, base


def _run_pt(pt_path, input_np):
    """Run PyTorch TorchScript model on a numpy array, return numpy output."""
    model = torch.jit.load(pt_path, map_location="cpu")
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(input_np))
    return out.numpy()


def _run_onnx(onnx_path, input_np):
    """Run ONNX model via ORT on a numpy array, return numpy output."""
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    return sess.run(None, {"input": input_np})[0]


# ═══════════════════════════════════════════════════════════════════════════
# Test Suite
# ═══════════════════════════════════════════════════════════════════════════

@unittest.skipUnless(HAS_ONNX, "onnx package not installed")
class TestOnnxGraphIntegrity(unittest.TestCase):
    """Verify the ONNX graph is clean and Android-compatible."""

    def test_models_exist(self):
        """At least one model pair (PT + ONNX) exists."""
        pairs = list(_model_pairs())
        self.assertGreater(len(pairs), 0,
                           "No model pairs found. Place .pt files in pt/ "
                           "and run convert_to_onnx.py first.")

    def test_no_custom_aten_ops(self):
        """No org.pytorch.aten nodes remain in the ONNX graph."""
        for _, onnx_path, name in _model_pairs():
            with self.subTest(model=name):
                model = onnx.load(onnx_path)
                aten_nodes = [
                    n for n in model.graph.node
                    if n.domain == "org.pytorch.aten"
                ]
                self.assertEqual(
                    len(aten_nodes), 0,
                    f"{name}: {len(aten_nodes)} org.pytorch.aten node(s) found: "
                    f"{set(n.op_type for n in aten_nodes)}"
                )

    def test_no_aten_opset_import(self):
        """The org.pytorch.aten opset declaration is not in opset_import."""
        for _, onnx_path, name in _model_pairs():
            with self.subTest(model=name):
                model = onnx.load(onnx_path)
                domains = [op.domain for op in model.opset_import]
                self.assertNotIn(
                    "org.pytorch.aten", domains,
                    f"{name}: org.pytorch.aten still in opset_import – "
                    f"ORT Android will reject this model."
                )

    def test_opset_version_18(self):
        """The ai.onnx opset is version 18 (required for Col2Im)."""
        for _, onnx_path, name in _model_pairs():
            with self.subTest(model=name):
                model = onnx.load(onnx_path)
                ai_onnx_version = None
                for op in model.opset_import:
                    if op.domain in ("", "ai.onnx"):
                        ai_onnx_version = op.version
                self.assertIsNotNone(ai_onnx_version,
                                     f"{name}: no ai.onnx opset found")
                self.assertEqual(ai_onnx_version, 18,
                                 f"{name}: ai.onnx opset is {ai_onnx_version}, expected 18")

    def test_onnx_checker(self):
        """onnx.checker.check_model passes."""
        for _, onnx_path, name in _model_pairs():
            with self.subTest(model=name):
                model = onnx.load(onnx_path)
                try:
                    onnx.checker.check_model(model)
                except onnx.checker.ValidationError as e:
                    self.fail(f"{name}: ONNX validation error: {e}")

    def test_uses_only_standard_domain(self):
        """Every node uses the standard ai.onnx domain (empty string)."""
        for _, onnx_path, name in _model_pairs():
            with self.subTest(model=name):
                model = onnx.load(onnx_path)
                non_standard = {
                    n.domain for n in model.graph.node
                    if n.domain not in ("", "ai.onnx")
                }
                self.assertEqual(
                    non_standard, set(),
                    f"{name}: non-standard domain(s) found: {non_standard}"
                )

    def test_static_input_shape(self):
        """Input shape is fixed at [1, 3, 256, 256] (no dynamic axes)."""
        for _, onnx_path, name in _model_pairs():
            with self.subTest(model=name):
                model = onnx.load(onnx_path)
                inp = model.graph.input[0]
                dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
                self.assertEqual(dims, [1, 3, 256, 256],
                                 f"{name}: unexpected input shape {dims}")


@unittest.skipUnless(HAS_TORCH and HAS_ORT, "torch and/or onnxruntime not installed")
class TestNumericalEquivalence(unittest.TestCase):
    """Verify PT and ONNX produce numerically identical outputs."""

    ATOL = 1e-4   # absolute tolerance
    RTOL = 1e-3   # relative tolerance

    def test_fixed_seed_equivalence(self):
        """PT vs ONNX with a fixed-seed random input."""
        for pt_path, onnx_path, name in _model_pairs():
            with self.subTest(model=name):
                np.random.seed(42)
                inp = np.random.randn(1, 3, 256, 256).astype(np.float32)

                pt_out   = _run_pt(pt_path, inp)
                onnx_out = _run_onnx(onnx_path, inp)

                self.assertEqual(pt_out.shape, onnx_out.shape,
                                 f"{name}: shape mismatch {pt_out.shape} vs {onnx_out.shape}")
                np.testing.assert_allclose(
                    pt_out, onnx_out,
                    atol=self.ATOL, rtol=self.RTOL,
                    err_msg=f"{name}: numerical divergence (seed=42)"
                )

    def test_multiple_random_inputs(self):
        """PT vs ONNX across 5 different random inputs."""
        for pt_path, onnx_path, name in _model_pairs():
            for seed in range(5):
                with self.subTest(model=name, seed=seed):
                    np.random.seed(seed * 1000 + 7)
                    inp = np.random.randn(1, 3, 256, 256).astype(np.float32)

                    pt_out   = _run_pt(pt_path, inp)
                    onnx_out = _run_onnx(onnx_path, inp)

                    np.testing.assert_allclose(
                        pt_out, onnx_out,
                        atol=self.ATOL, rtol=self.RTOL,
                        err_msg=f"{name}: divergence at seed={seed}"
                    )

    def test_zeros_input(self):
        """Both backends handle all-zero input identically."""
        for pt_path, onnx_path, name in _model_pairs():
            with self.subTest(model=name):
                inp = np.zeros((1, 3, 256, 256), dtype=np.float32)
                pt_out   = _run_pt(pt_path, inp)
                onnx_out = _run_onnx(onnx_path, inp)
                np.testing.assert_allclose(
                    pt_out, onnx_out,
                    atol=self.ATOL, rtol=self.RTOL,
                    err_msg=f"{name}: divergence on zeros input"
                )

    def test_ones_input(self):
        """Both backends handle all-ones input identically."""
        for pt_path, onnx_path, name in _model_pairs():
            with self.subTest(model=name):
                inp = np.ones((1, 3, 256, 256), dtype=np.float32)
                pt_out   = _run_pt(pt_path, inp)
                onnx_out = _run_onnx(onnx_path, inp)
                np.testing.assert_allclose(
                    pt_out, onnx_out,
                    atol=self.ATOL, rtol=self.RTOL,
                    err_msg=f"{name}: divergence on ones input"
                )

    def test_large_values_input(self):
        """Both backends handle large-magnitude inputs identically."""
        for pt_path, onnx_path, name in _model_pairs():
            with self.subTest(model=name):
                np.random.seed(99)
                inp = (np.random.randn(1, 3, 256, 256) * 100).astype(np.float32)
                pt_out   = _run_pt(pt_path, inp)
                onnx_out = _run_onnx(onnx_path, inp)
                np.testing.assert_allclose(
                    pt_out, onnx_out,
                    atol=self.ATOL, rtol=self.RTOL,
                    err_msg=f"{name}: divergence on large-value input"
                )

    def test_output_shape(self):
        """Output shape is consistent and correct across backends."""
        for pt_path, onnx_path, name in _model_pairs():
            with self.subTest(model=name):
                inp = np.random.randn(1, 3, 256, 256).astype(np.float32)
                pt_out   = _run_pt(pt_path, inp)
                onnx_out = _run_onnx(onnx_path, inp)
                self.assertEqual(pt_out.shape, onnx_out.shape)
                # MobileViTV2 classifier output should be 2D
                self.assertEqual(len(pt_out.shape), 2)

    def test_determinism(self):
        """Running the same input twice produces identical results."""
        for pt_path, onnx_path, name in _model_pairs():
            with self.subTest(model=name):
                inp = np.random.randn(1, 3, 256, 256).astype(np.float32)
                out1 = _run_onnx(onnx_path, inp)
                out2 = _run_onnx(onnx_path, inp)
                np.testing.assert_array_equal(
                    out1, out2,
                    err_msg=f"{name}: non-deterministic ONNX output"
                )


@unittest.skipUnless(HAS_TORCH and HAS_ORT, "torch and/or onnxruntime not installed")
class TestPreprocessingPipeline(unittest.TestCase):
    """Verify the preprocessing function produces valid model input."""

    def _make_synthetic_image(self, path, w=512, h=512):
        """Create a synthetic test image on disk."""
        try:
            import cv2
        except ImportError:
            self.skipTest("cv2 not installed")
        img = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
        cv2.imwrite(path, img)
        return path

    def test_preprocessing_output_shape(self):
        """preprocess_image returns a 256×256×3 uint8 RGB image."""
        try:
            import cv2
        except ImportError:
            self.skipTest("cv2 not installed")

        sys.path.insert(0, SRC_DIR)
        from pre_processing_fn import preprocess_image

        img_path = os.path.join(PROJECT_ROOT, "tests", "_synthetic_test.jpg")
        os.makedirs(os.path.dirname(img_path), exist_ok=True)
        self._make_synthetic_image(img_path)

        try:
            result = preprocess_image(img_path)
            self.assertEqual(result.shape, (256, 256, 3))
            self.assertEqual(result.dtype, np.uint8)
        finally:
            if os.path.exists(img_path):
                os.remove(img_path)

    def test_preprocessing_feeds_model(self):
        """Preprocessed image can be converted to a tensor and fed to both backends."""
        try:
            import cv2
            from torchvision import transforms
        except ImportError:
            self.skipTest("cv2 or torchvision not installed")

        sys.path.insert(0, SRC_DIR)
        from pre_processing_fn import preprocess_image

        img_path = os.path.join(PROJECT_ROOT, "tests", "_synthetic_test2.jpg")
        os.makedirs(os.path.dirname(img_path), exist_ok=True)
        self._make_synthetic_image(img_path)

        try:
            rgb_img = preprocess_image(img_path)

            # Convert to model input tensor: [1, 3, 256, 256] float32
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0, 0, 0], [1, 1, 1])
            ])
            tensor = transform(rgb_img).unsqueeze(0).numpy()

            self.assertEqual(tensor.shape, (1, 3, 256, 256))
            self.assertEqual(tensor.dtype, np.float32)

            # Run through all available model pairs
            for pt_path, onnx_path, name in _model_pairs():
                with self.subTest(model=name):
                    pt_out   = _run_pt(pt_path, tensor)
                    onnx_out = _run_onnx(onnx_path, tensor)

                    np.testing.assert_allclose(
                        pt_out, onnx_out,
                        atol=1e-4, rtol=1e-3,
                        err_msg=f"{name}: divergence on preprocessed image"
                    )
        finally:
            if os.path.exists(img_path):
                os.remove(img_path)


# ═══════════════════════════════════════════════════════════════════════════
# New Rewriter Unit Tests
# ═══════════════════════════════════════════════════════════════════════════

@unittest.skipUnless(HAS_ONNX, "onnx not installed")
class TestNewOps(unittest.TestCase):
    """Test each new op rewriter produces valid ONNX nodes."""

    def _import_rewriters(self):
        if SRC_DIR not in sys.path:
            sys.path.insert(0, SRC_DIR)
        from convert_to_onnx import (
            _rewrite_gelu, _rewrite_silu, _rewrite_hardswish,
            _rewrite_hardtanh, _rewrite_layer_norm,
        )
        return {
            "gelu": _rewrite_gelu,
            "silu": _rewrite_silu,
            "hardswish": _rewrite_hardswish,
            "hardtanh": _rewrite_hardtanh,
            "layer_norm": _rewrite_layer_norm,
        }

    def test_gelu_produces_valid_nodes(self):
        """GELU decomposition should produce 5 nodes (Div, Erf, Add, Mul, Mul)."""
        rewriters = self._import_rewriters()
        import onnx.helper as oh
        node = oh.make_node("gelu", inputs=["x", "approx"], outputs=["y"],
                           domain="org.pytorch.aten")
        extra = {}
        result = rewriters["gelu"](node, {}, extra)
        self.assertEqual(len(result), 5)
        op_types = [n.op_type for n in result]
        self.assertIn("Erf", op_types)
        self.assertIn("Div", op_types)
        self.assertEqual(len(extra), 3)  # sqrt2, half, one

    def test_silu_produces_two_nodes(self):
        """SiLU decomposition: Sigmoid + Mul."""
        rewriters = self._import_rewriters()
        import onnx.helper as oh
        node = oh.make_node("silu", inputs=["x"], outputs=["y"],
                           domain="org.pytorch.aten")
        result = rewriters["silu"](node, {}, {})
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].op_type, "Sigmoid")
        self.assertEqual(result[1].op_type, "Mul")

    def test_hardswish_single_node(self):
        """HardSwish maps to a single standard ONNX node."""
        rewriters = self._import_rewriters()
        import onnx.helper as oh
        node = oh.make_node("hardswish", inputs=["x"], outputs=["y"],
                           domain="org.pytorch.aten")
        result = rewriters["hardswish"](node, {}, {})
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].op_type, "HardSwish")

    def test_hardtanh_produces_clip(self):
        """HardTanh maps to Clip with min/max initializers."""
        rewriters = self._import_rewriters()
        import onnx.helper as oh
        node = oh.make_node("hardtanh", inputs=["x"], outputs=["y"],
                           domain="org.pytorch.aten")
        extra = {}
        result = rewriters["hardtanh"](node, {}, extra)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].op_type, "Clip")
        self.assertEqual(len(extra), 2)  # min, max


# ═══════════════════════════════════════════════════════════════════════════
# Metadata Tests
# ═══════════════════════════════════════════════════════════════════════════

@unittest.skipUnless(HAS_ONNX, "onnx not installed")
class TestMetadata(unittest.TestCase):
    """Verify conversion metadata is preserved in output models."""

    def test_doc_string_present(self):
        """Each converted model should have a doc_string with source info."""
        onnx_files = glob.glob(os.path.join(ONNX_DIR, "*.onnx"))
        if not onnx_files:
            self.skipTest("No ONNX models found")
        for onnx_path in onnx_files:
            with self.subTest(model=os.path.basename(onnx_path)):
                model = onnx.load(onnx_path)
                self.assertTrue(
                    len(model.doc_string) > 0,
                    f"doc_string is empty for {os.path.basename(onnx_path)}"
                )


# ═══════════════════════════════════════════════════════════════════════════
# Graph Optimization Tests
# ═══════════════════════════════════════════════════════════════════════════

@unittest.skipUnless(HAS_ORT and HAS_ONNX, "onnxruntime or onnx not installed")
class TestGraphOptimization(unittest.TestCase):
    """Test ORT graph optimization produces valid, equivalent models."""

    def test_optimized_model_runs(self):
        """An optimized model should load and run inference successfully."""
        if SRC_DIR not in sys.path:
            sys.path.insert(0, SRC_DIR)
        from convert_to_onnx import optimize_graph

        onnx_files = glob.glob(os.path.join(ONNX_DIR, "*.onnx"))
        if not onnx_files:
            self.skipTest("No ONNX models found")

        onnx_path = onnx_files[0]
        opt_path = optimize_graph(onnx_path, opt_level=1)
        try:
            sess = ort.InferenceSession(opt_path, providers=["CPUExecutionProvider"])
            inp = np.random.randn(1, 3, 256, 256).astype(np.float32)
            out = sess.run(None, {"input": inp})
            self.assertEqual(len(out), 1)
            self.assertEqual(len(out[0].shape), 2)  # [batch, classes]
        finally:
            if os.path.exists(opt_path):
                os.remove(opt_path)


# ═══════════════════════════════════════════════════════════════════════════
# Edge Case Tests
# ═══════════════════════════════════════════════════════════════════════════

@unittest.skipUnless(HAS_ORT, "onnxruntime not installed")
class TestEdgeCases(unittest.TestCase):
    """Test model behavior with edge-case inputs."""

    def _get_session(self):
        onnx_files = glob.glob(os.path.join(ONNX_DIR, "*.onnx"))
        if not onnx_files:
            self.skipTest("No ONNX models found")
        return ort.InferenceSession(onnx_files[0], providers=["CPUExecutionProvider"])

    def test_zero_input(self):
        """Model should handle all-zero input without crashing."""
        sess = self._get_session()
        inp = np.zeros((1, 3, 256, 256), dtype=np.float32)
        out = sess.run(None, {"input": inp})
        self.assertFalse(np.any(np.isnan(out[0])), "NaN in output for zero input")

    def test_ones_input(self):
        """Model should handle all-ones input without crashing."""
        sess = self._get_session()
        inp = np.ones((1, 3, 256, 256), dtype=np.float32)
        out = sess.run(None, {"input": inp})
        self.assertFalse(np.any(np.isnan(out[0])), "NaN in output for ones input")

    def test_negative_input(self):
        """Model should handle negative inputs without crashing."""
        sess = self._get_session()
        inp = -np.ones((1, 3, 256, 256), dtype=np.float32)
        out = sess.run(None, {"input": inp})
        self.assertFalse(np.any(np.isnan(out[0])), "NaN in output for negative input")

    def test_large_input(self):
        """Model should handle large magnitude inputs without NaN."""
        sess = self._get_session()
        inp = np.full((1, 3, 256, 256), 255.0, dtype=np.float32)
        out = sess.run(None, {"input": inp})
        self.assertFalse(np.any(np.isnan(out[0])), "NaN in output for large input")

    def test_deterministic(self):
        """Same input should produce identical output across two runs."""
        sess = self._get_session()
        inp = np.random.randn(1, 3, 256, 256).astype(np.float32)
        out1 = sess.run(None, {"input": inp})
        out2 = sess.run(None, {"input": inp})
        np.testing.assert_array_equal(out1[0], out2[0])


# ═══════════════════════════════════════════════════════════════════════════
# CLI Tests
# ═══════════════════════════════════════════════════════════════════════════

class TestCLI(unittest.TestCase):
    """Test that the CLI argument parser works correctly."""

    def test_parse_defaults(self):
        """Default args should match original hardcoded behavior."""
        if SRC_DIR not in sys.path:
            sys.path.insert(0, SRC_DIR)
        # Temporarily override sys.argv
        import convert_to_onnx as conv
        old_argv = sys.argv
        try:
            sys.argv = ["convert_to_onnx.py"]
            args = conv._parse_args()
            self.assertEqual(args.pt_dir, "pt")
            self.assertEqual(args.onnx_dir, "onnx")
            self.assertEqual(args.input_shape, [1, 3, 256, 256])
            self.assertIsNone(args.optimize)
            self.assertIsNone(args.quantize)
            self.assertFalse(args.verbose)
        finally:
            sys.argv = old_argv

    def test_parse_custom_args(self):
        """Custom args should be correctly parsed."""
        if SRC_DIR not in sys.path:
            sys.path.insert(0, SRC_DIR)
        import convert_to_onnx as conv
        old_argv = sys.argv
        try:
            sys.argv = [
                "convert_to_onnx.py",
                "--pt-dir", "models/",
                "--optimize", "2",
                "--quantize", "QUInt8",
                "--verbose",
            ]
            args = conv._parse_args()
            self.assertEqual(args.pt_dir, "models/")
            self.assertEqual(args.optimize, 2)
            self.assertEqual(args.quantize, "QUInt8")
            self.assertTrue(args.verbose)
        finally:
            sys.argv = old_argv


# ═══════════════════════════════════════════════════════════════════════════
# Direct execution
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    unittest.main(verbosity=2)

