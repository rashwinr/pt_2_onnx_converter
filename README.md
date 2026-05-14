# PT → ONNX Converter – PyTorch to Android-Compatible ONNX

Convert MobileViTV2 TorchScript (`.pt`) models into **Android-compatible ONNX** files that run on [ONNX Runtime Mobile](https://onnxruntime.ai/docs/tutorials/mobile/) **without any Python dependency**.

---

## Why This Repo Exists

PyTorch's default ONNX export for MobileViTV2 produces files containing **custom ops** in the `org.pytorch.aten` domain (`group_norm`, `col2im`, `relu`). These ops work on desktop Python but **crash on Android's ONNX Runtime** with errors like:

```
ai.onnxruntime.OrtException: org.pytorch.aten:col2im(-1) is not a registered function/op
```

This repo solves that by:

1. Exporting with PyTorch's TorchScript exporter (opset 17, `ONNX_FALLTHROUGH`)
2. **Post-processing** the ONNX graph to rewrite all custom ops into standard ONNX equivalents
3. Stripping the `org.pytorch.aten` opset declaration entirely
4. Bumping the model to **opset 18** (for the standard `Col2Im` operator)
5. Optional **ORT graph optimization** (op fusion, constant folding)
6. Optional **quantization** (QInt8, QUInt8, Float16) for mobile size reduction

The result is a clean ONNX file using **only `ai.onnx` domain ops** — fully portable to Android.

---

## Repository Structure

```
pt_2_onnx_converter/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── convert_to_onnx.py          # Main conversion script (CLI + library)
│   ├── quantize.py                 # Optional quantization module
│   ├── pre_processing.py           # Image preprocessing (standalone demo)
│   └── pre_processing_fn.py        # Preprocessing as a reusable function
├── tests/
│   ├── test_equivalence.py         # Comprehensive pytest test suite
│   └── verify_models.py            # Standalone verification report
├── pt/                             # Place .pt TorchScript models here (git-ignored)
└── onnx/                           # Converted ONNX models appear here (git-ignored)
```

> **Note:** The `pt/` and `onnx/` directories are git-ignored because model files are 17–18 MB each. Kotlin reference files (`*.kt`) are also git-ignored.

---

## Quick Start

### Prerequisites

```bash
pip install -r requirements.txt
```

### 1. Place Your Models

Copy your TorchScript `.pt` files into the `pt/` directory:

```bash
mkdir -p pt
cp /path/to/your/model.pt pt/
```

### 2. Convert (Default)

```bash
python src/convert_to_onnx.py
```

This reads every `.pt` file from `pt/`, converts it, and writes Android-compatible `.onnx` files to `onnx/`.

### 2b. Convert (Advanced CLI)

```bash
# Custom directories and optimization
python src/convert_to_onnx.py --pt-dir models/ --onnx-dir output/ --optimize 1

# With quantization for smaller mobile models
python src/convert_to_onnx.py --quantize QUInt8

# Custom input shape and verbose logging
python src/convert_to_onnx.py --input-shape 1 3 512 512 --verbose

# See all options
python src/convert_to_onnx.py --help
```

| Flag | Default | Description |
|---|---|---|
| `--pt-dir` | `pt` | Input directory with `.pt` models |
| `--onnx-dir` | `onnx` | Output directory for `.onnx` files |
| `--input-shape` | `1 3 256 256` | Input tensor shape (N C H W) |
| `--optimize` | None | ORT optimization level: 0, 1, 2, or 99 |
| `--quantize` | None | Quantization: `QInt8`, `QUInt8`, or `Float16` |
| `--verbose` | False | Enable debug logging |

Expected output:

```
Found 3 model(s) to convert.

============================================================
  Source : pt/mvit2_fold1_6_latest_traced_(model6).pt
  Target : onnx/mvit2_fold1_6_latest_traced_(model6).onnx
============================================================
  [OK] TorchScript → ONNX opset 17 (with custom ops).
  Custom ops to rewrite: {'group_norm', 'relu', 'col2im'}
  Rewrote 26 custom-op node(s).
  Upgraded 1 ReduceXxx node(s) to opset-18 axes-as-input form.
  [OK] No org.pytorch.aten ops remaining – Android-compatible.
  [OK] ONNX model check passed.
  [OK] Saved: onnx/mvit2_fold1_6_latest_traced_(model6).onnx  (16.9 MB)
  [OK] ORT inference OK – output shapes: [(1, 1)]
  Domains : {'ai.onnx'}
  Opsets  : {'ai.onnx': 18}
```

### 3. Verify Equivalence

**Quick report:**

```bash
python tests/verify_models.py
```

**Full test suite with pytest:**

```bash
python -m pytest tests/ -v
```

---

## What the Converter Does

The conversion happens in two phases:

### Phase 1 – TorchScript → Raw ONNX

Uses PyTorch's legacy TorchScript exporter with `ONNX_FALLTHROUGH`. This produces a valid ONNX file but with three non-standard op types from the `org.pytorch.aten` domain.

### Phase 2 – Graph Post-Processing

The script walks the ONNX graph and rewrites every custom-op node:

| Custom Op | Replacement | Details |
|---|---|---|
| `aten::relu` | `Relu` | Direct rename to standard ONNX op |
| `aten::group_norm` | `InstanceNormalization` + `Mul` + `Add` | Decomposed: reshape to `[N*G, 1, C//G * S]`, run InstanceNorm, reshape back, apply learned affine |
| `aten::col2im` | `Col2Im` | Standard ONNX opset-18 operator; dilation/padding/stride baked as attributes |
| `aten::layer_norm` | `LayerNormalization` | Standard ONNX op (opset 17+) |
| `aten::gelu` | `Div` + `Erf` + `Add` + `Mul` | Decomposed: `x * 0.5 * (1 + erf(x / √2))` |
| `aten::silu` | `Sigmoid` + `Mul` | SiLU/Swish: `x * σ(x)` |
| `aten::hardswish` | `HardSwish` | Standard ONNX op (opset 14+) |
| `aten::hardtanh` | `Clip` | Maps to `Clip(input, min, max)` |
| `ReduceMean` (axes attr) | `ReduceMean` (axes input) | Upgraded from opset-17 attribute form to opset-18 input tensor form |

### Phase 3 – Post-Processing Passes (optional)

| Pass | Flag | Description |
|---|---|---|
| Shape inference | Always | Populates value_info for all intermediate tensors |
| ORT optimization | `--optimize 1` | Fuses ops (MatMul+Add→Gemm, BN fusion, etc.) |
| Quantization | `--quantize QUInt8` | Reduces model size 2-4x for mobile |

Finally, the `org.pytorch.aten` opset import declaration is **stripped entirely** — its mere presence causes ORT Android to try to resolve the custom ops even when no nodes use them.

---

## Image Preprocessing

The model expects 256×256 RGB images with white-balance normalization. Implementations are provided in `src/`:

| File | Language | Use Case |
|---|---|---|
| `src/pre_processing_fn.py` | Python | Server-side / conversion pipeline |
| `src/pre_processing.py` | Python | Standalone demo with visualization |

A Kotlin reference for Android preprocessing (`android_pre_processing.kt`) is also included in `src/` but is git-ignored since it is not part of the Python project.

### Preprocessing Steps

1. **Resize** to 256×256 (bicubic interpolation)
2. **White balance** — scale each BGR channel so its mean becomes 128
3. **Clip** to [0, 255]
4. **Round** to 1 decimal place (precision alignment between phone and server)
5. **Convert** to uint8 RGB

### Python Usage

```python
import sys; sys.path.insert(0, "src")
from pre_processing_fn import preprocess_image
from torchvision import transforms

rgb_img = preprocess_image("photo.jpg")  # Returns 256×256×3 uint8 numpy array

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0, 0, 0], [1, 1, 1])
])
tensor = transform(rgb_img).unsqueeze(0)  # [1, 3, 256, 256] float32
```

---

## Using on Android

### Gradle Dependency

```groovy
dependencies {
    implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.17.0'
}
```

> **Minimum ORT version:** 1.14 (for opset 18 / `Col2Im` support). Version 1.17+ is recommended.

### Kotlin Inference

```kotlin
import ai.onnxruntime.*

// Load model
val env = OrtEnvironment.getEnvironment()
val session = env.createSession(modelBytes)  // or from file path

// Prepare input: [1, 3, 256, 256] float tensor
val inputTensor = OnnxTensor.createTensor(env, floatArray, longArrayOf(1, 3, 256, 256))

// Run inference
val results = session.run(mapOf("input" to inputTensor))
val output = (results[0].value as Array<FloatArray>)[0]
```

### Preprocessing on Android

A reference Kotlin implementation is provided at `src/android_pre_processing.kt` with two options:

- **`preprocessWithOpenCV()`** — most accurate, requires OpenCV Android SDK
- **`preprocessNative()`** — no dependencies, uses Android `Bitmap` APIs

---

## Tests

### Test Suite (`tests/test_equivalence.py`)

| Test Class | What It Checks |
|---|---|
| `TestOnnxGraphIntegrity` | No custom ops, no aten opset, opset 18, valid schema, standard domain only, static input shape |
| `TestNumericalEquivalence` | PT vs ONNX output with fixed seed, 5 random seeds, zeros, ones, large values, determinism |
| `TestPreprocessingPipeline` | Preprocessing output shape, preprocessed images feed both backends identically |

### Running Tests

```bash
# Full suite
python -m pytest tests/ -v

# Standalone report
python tests/verify_models.py

# Just graph checks
python -m pytest tests/test_equivalence.py::TestOnnxGraphIntegrity -v

# Just numerical checks
python -m pytest tests/test_equivalence.py::TestNumericalEquivalence -v
```

---

## Compatibility

| Component | Requirement |
|---|---|
| Python | 3.9+ |
| PyTorch | 2.x (tested with 2.11) |
| ONNX | 1.14+ |
| ONNX Runtime | 1.14+ (desktop and Android) |
| ONNX Opset | 18 |
| Android ORT | `onnxruntime-android:1.14.0`+ |

---

## Troubleshooting

**Q: I get `org.pytorch.aten:col2im is not a registered function/op` on Android**
A: You are using old ONNX files. Re-run `python src/convert_to_onnx.py` and redeploy the files from `onnx/`.

**Q: Can I use these models with ORT Android < 1.14?**
A: No — opset 18's `Col2Im` operator is required. Upgrade your `onnxruntime-android` dependency to 1.14+.

**Q: The converter crashes with `Exporting a ScriptModule is not supported`**
A: You are using PyTorch 2.9+ which defaults to the Dynamo exporter. This converter explicitly sets `dynamo=False` to use the legacy TorchScript path. Make sure you are running the latest `src/convert_to_onnx.py`.

**Q: How do I add support for a new custom op?**
A: Add a `_rewrite_<op_name>` function in `src/convert_to_onnx.py` and register it in the `REWRITERS` dict.

---

## Acknowledgments

This project's robustness improvements were informed by studying the architectures and conversion strategies of the following open-source projects:

| Project | Authors | What We Learned |
|---|---|---|
| [onnx2torch](https://github.com/ENOT-AutoDL/onnx2torch) | ENOT-AutoDL | Extensible registry pattern (`@add_converter`) for per-opset-version operator dispatch; comprehensive op coverage across 80+ ONNX operators |
| [ONNX_Convertor](https://github.com/kneron/ONNX_Convertor) | Kneron | Graph optimization passes (BN folding, constant folding, dead node elimination, topology sorting) for hardware-specific deployment |
| [onnxconverter-common](https://github.com/microsoft/onnxconverter-common) | Microsoft | Float16 conversion utilities, topology sorting, and shape inference as standard post-processing steps |
| [onnx-convert](https://github.com/nixiesearch/onnx-convert) | Nixiesearch | CLI design with `argparse`, ORT graph optimization levels (0–99), and quantization pipeline (QInt8/QUInt8/Float16) |
| [transformers.js#714](https://github.com/huggingface/transformers.js/issues/714) | Hugging Face community | Common pitfalls in ONNX export — dependency version mismatches, external data files for large models, and `Gather` node index bounds issues |

We are grateful to the authors and contributors of these projects for making their work openly available.
