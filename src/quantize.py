"""
quantize.py
===========
Optional quantization module for ONNX models.

Supports three quantization formats:
  - QUInt8: Most compatible with ORT Android, ~4x size reduction
  - QInt8:  Slightly better accuracy, similar size reduction
  - Float16: 2x size reduction, needs FP16 hardware support

Usage:
    from quantize import quantize_model
    quantize_model("model.onnx", fmt="QUInt8")
"""

import logging
import os

log = logging.getLogger(__name__)

SUPPORTED_FORMATS = {"QInt8", "QUInt8", "Float16"}


def quantize_model(
    model_path: str,
    fmt: str = "QUInt8",
    per_channel: bool = True,
    reduce_range: bool = True,
    output_path: str | None = None,
) -> str:
    """
    Quantize an ONNX model for mobile deployment.

    Parameters
    ----------
    model_path : str
        Path to the input ONNX model.
    fmt : str
        Quantization format: "QInt8", "QUInt8", or "Float16".
    per_channel : bool
        Whether to quantize weights per channel (better precision).
    reduce_range : bool
        Whether to use 7-bit range (better accuracy on non-VNNI hardware).
    output_path : str or None
        Path for the quantized model. Auto-generated if None.

    Returns
    -------
    str
        Path to the quantized model file.
    """
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported format '{fmt}'. Choose from: {SUPPORTED_FORMATS}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    if output_path is None:
        base, ext = os.path.splitext(model_path)
        output_path = f"{base}_{fmt}{ext}"

    if fmt == "Float16":
        return _quantize_fp16(model_path, output_path)
    else:
        return _quantize_int(model_path, output_path, fmt, per_channel, reduce_range)


def _quantize_int(
    model_path: str,
    output_path: str,
    fmt: str,
    per_channel: bool,
    reduce_range: bool,
) -> str:
    """Dynamic quantization to QInt8 or QUInt8."""
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError:
        raise ImportError(
            "onnxruntime.quantization is required for integer quantization. "
            "Install with: pip install onnxruntime>=1.14"
        )

    quant_type = QuantType.QUInt8 if fmt == "QUInt8" else QuantType.QInt8

    log.info("Quantizing %s → %s (per_channel=%s, reduce_range=%s)",
             os.path.basename(model_path), fmt, per_channel, reduce_range)

    quantize_dynamic(
        model_input=model_path,
        model_output=output_path,
        per_channel=per_channel,
        reduce_range=reduce_range,
        weight_type=quant_type,
    )

    orig_mb = os.path.getsize(model_path) / 1024 / 1024
    quant_mb = os.path.getsize(output_path) / 1024 / 1024
    ratio = orig_mb / quant_mb if quant_mb > 0 else 0
    log.info("Quantized: %.1f MB → %.1f MB (%.1fx reduction)", orig_mb, quant_mb, ratio)

    return output_path


def _quantize_fp16(model_path: str, output_path: str) -> str:
    """Convert float32 weights to float16."""
    try:
        import onnx
        from onnxconverter_common import float16
    except ImportError:
        # Fallback: manual FP16 conversion via onnx
        log.warning("onnxconverter-common not installed, using manual FP16 conversion.")
        return _quantize_fp16_manual(model_path, output_path)

    log.info("Converting %s → Float16", os.path.basename(model_path))
    model = onnx.load(model_path)
    model_fp16 = float16.convert_float_to_float16(model, keep_io_types=True)
    onnx.save(model_fp16, output_path)

    orig_mb = os.path.getsize(model_path) / 1024 / 1024
    fp16_mb = os.path.getsize(output_path) / 1024 / 1024
    ratio = orig_mb / fp16_mb if fp16_mb > 0 else 0
    log.info("FP16: %.1f MB → %.1f MB (%.1fx reduction)", orig_mb, fp16_mb, ratio)

    return output_path


def _quantize_fp16_manual(model_path: str, output_path: str) -> str:
    """Fallback FP16 conversion without onnxconverter-common."""
    import numpy as np
    import onnx
    from onnx import numpy_helper as nph

    model = onnx.load(model_path)
    for init in model.graph.initializer:
        if init.data_type == onnx.TensorProto.FLOAT:
            arr = nph.to_array(init)
            arr_fp16 = arr.astype(np.float16)
            new_tensor = nph.from_array(arr_fp16, name=init.name)
            init.CopyFrom(new_tensor)

    onnx.save(model, output_path)

    orig_mb = os.path.getsize(model_path) / 1024 / 1024
    fp16_mb = os.path.getsize(output_path) / 1024 / 1024
    log.info("FP16 (manual): %.1f MB → %.1f MB", orig_mb, fp16_mb)

    return output_path
