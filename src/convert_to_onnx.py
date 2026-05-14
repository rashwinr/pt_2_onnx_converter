"""
convert_to_onnx.py
==================
Converts MobileViTV2 TorchScript (.pt) models to Android-compatible ONNX.

Strategy
--------
Export using the legacy TorchScript exporter with ONNX_FALLTHROUGH (opset 17).
This produces a valid ONNX file but leaves PyTorch-specific op types in the
"org.pytorch.aten" domain that ONNX Runtime for Android cannot execute.

After export we post-process the graph with onnx.helper to rewrite every
custom-op node in-place, then bump the model opset declaration to 18 so the
Col2Im nodes are valid.  The result contains only standard ai.onnx ops and
runs on ORT Android >= 1.14 without any custom-op registration.

Supported custom-op rewrites:
  • relu, group_norm, col2im, layer_norm, gelu, silu, hardswish, hardtanh

Post-processing passes:
  • Shape inference, dead node elimination, ORT graph optimization
  • Optional quantization (QInt8, QUInt8, Float16)

Usage
-----
    python convert_to_onnx.py                              # defaults
    python convert_to_onnx.py --optimize 1 --quantize QUInt8
    python convert_to_onnx.py --help
"""

import argparse
import glob
import hashlib
import io
import logging
import os
import time
import uuid
import warnings

import numpy as np
import onnx
import onnx.helper as oh
import onnx.numpy_helper as nph
import torch
import torch.onnx

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

log = logging.getLogger("pt2onnx")

_MIN_VERSIONS = {"torch": "2.0", "onnx": "1.14", "onnxruntime": "1.14"}


def _check_deps():
    """Warn if dependency versions are below tested minimums."""
    import importlib
    for pkg, minv in _MIN_VERSIONS.items():
        try:
            mod = importlib.import_module(pkg.replace("-", "_"))
            ver = getattr(mod, "__version__", "0")
            if tuple(int(x) for x in ver.split(".")[:2]) < tuple(int(x) for x in minv.split(".")[:2]):
                log.warning("%s %s < recommended %s", pkg, ver, minv)
        except ImportError:
            log.warning("%s not installed", pkg)


def _sha256(path: str) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Build a comprehensive lookup map for all constant-valued tensors in the graph
# ---------------------------------------------------------------------------

def _build_const_map(graph):
    """
    Return a dict mapping tensor name → numpy array for every constant value
    reachable in the graph.  Sources:
      1. Named initialisers (weights, biases, etc.)
      2. Outputs of Constant nodes (small inline constants not folded into
         initialisers by do_constant_folding)
    """
    m = {}
    # Initialisers
    for init in graph.initializer:
        m[init.name] = nph.to_array(init)
    # Constant nodes
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.HasField("t"):
                    arr = nph.to_array(attr.t)
                    for out_name in node.output:
                        m[out_name] = arr
    return m


# ---------------------------------------------------------------------------
# Node rewriters
# Each receives (node, const_map, extra_inits) and returns a list of new nodes.
# const_map  – read-only lookup of existing constant values
# extra_inits – dict to populate with new TensorProto initialisers you add
# ---------------------------------------------------------------------------

def _rewrite_relu(node, const_map, extra_inits):
    """
    org.pytorch.aten::relu(input) → ai.onnx::Relu(input)
    """
    return [oh.make_node(
        "Relu",
        inputs=list(node.input),
        outputs=list(node.output),
        name=node.name or f"Relu_{uuid.uuid4().hex[:6]}",
    )]


def _rewrite_col2im(node, const_map, extra_inits):
    """
    org.pytorch.aten::col2im(input, output_size, kernel_size,
                              dilation_tensor, padding_tensor, stride_tensor)
      → ai.onnx::Col2Im(input, image_shape, block_shape,
                         dilations=[...], pads=[...], strides=[...])

    dilation/padding/stride are passed as tensor inputs in the FALLTHROUGH
    export; we read their values from const_map and bake them as attributes.
    ONNX pads format for 2D: [top, left, bottom, right].
    """
    inp = list(node.input)
    data_name        = inp[0]
    output_size_name = inp[1]   # [H_out, W_out] – keep as tensor input
    kernel_size_name = inp[2]   # [kH, kW] – keep as tensor input
    dilation_name    = inp[3]
    padding_name     = inp[4]
    stride_name      = inp[5]

    def _read(name):
        if name in const_map:
            return [int(v) for v in np.array(const_map[name]).flatten()]
        return None

    dilations = _read(dilation_name) or [1, 1]
    paddings  = _read(padding_name)  or [0, 0]
    strides   = _read(stride_name)   or [1, 1]

    # ONNX Col2Im pads: [top, left, bottom, right] for 2-D
    onnx_pads = [paddings[0], paddings[-1], paddings[0], paddings[-1]]

    return [oh.make_node(
        "Col2Im",
        inputs=[data_name, output_size_name, kernel_size_name],
        outputs=list(node.output),
        name=node.name or f"Col2Im_{uuid.uuid4().hex[:6]}",
        dilations=dilations,
        pads=onnx_pads,
        strides=strides,
    )]


def _rewrite_group_norm(node, const_map, extra_inits):
    """
    org.pytorch.aten::group_norm(input, num_groups, weight, bias, eps, cudnn)
      → decomposed into standard ONNX ops (opset 17):

      GroupNorm(x, G, w, b, eps)  ≡
        1. Reshape x: [N, C, *S] → [N*G, C//G, prod(S)]
        2. InstanceNormalization  (unit scale & bias → normalise each group)
        3. Reshape back: → [N, C, *S]
        4. Affine: out = normed * w[None, :, None] + b[None, :, None]

    num_groups and eps are passed as tensor inputs (small Constant nodes in
    the exported graph) and are read from const_map at conversion time.
    """
    inp = list(node.input)
    data_name     = inp[0]
    num_groups_nm = inp[1]   # scalar int64 constant
    weight_name   = inp[2]   # [C]
    bias_name     = inp[3]   # [C]
    eps_name      = inp[4]   # scalar float constant
    # inp[5] = cudnn_enabled – ignored

    if num_groups_nm not in const_map:
        raise ValueError(
            f"group_norm: num_groups tensor '{num_groups_nm}' not found in graph constants.\n"
            f"Available keys (sample): {list(const_map.keys())[:5]}"
        )
    if eps_name not in const_map:
        raise ValueError(
            f"group_norm: eps tensor '{eps_name}' not found in graph constants.\n"
            f"Available keys (sample): {list(const_map.keys())[:5]}"
        )

    G   = int(np.array(const_map[num_groups_nm]).flat[0])
    eps = float(np.array(const_map[eps_name]).flat[0])

    pfx = f"gn_{uuid.uuid4().hex[:8]}"  # unique prefix for this node

    nodes = []

    def _n(op, inputs, outputs, **kwargs):
        nodes.append(oh.make_node(op, inputs=inputs, outputs=outputs, **kwargs))

    def _init(name, arr):
        """Add a small constant as an ONNX initialiser."""
        t = nph.from_array(arr.astype(arr.dtype), name=name)
        extra_inits[name] = t
        return name

    G_init    = _init(f"{pfx}_G",    np.array([G],   dtype=np.int64))
    neg1_init = _init(f"{pfx}_neg1", np.array([-1],  dtype=np.int64))
    one_f_i   = _init(f"{pfx}_onef", np.array([1.0], dtype=np.float32))
    zero_f_i  = _init(f"{pfx}_zerof",np.array([0.0], dtype=np.float32))
    one_i64_i = _init(f"{pfx}_one_i64", np.array([1], dtype=np.int64))
    # Scalar indices for Gather (rank-0 → Gather returns 0-D → Unsqueeze gives rank-1 [val])
    ax0_sc    = _init(f"{pfx}_ax0_sc",  np.array(0,   dtype=np.int64))  # scalar
    ax1_sc    = _init(f"{pfx}_ax1_sc",  np.array(1,   dtype=np.int64))  # scalar
    ax0_list  = _init(f"{pfx}_ax0_l",   np.array([0], dtype=np.int64))  # [0] for Unsqueeze

    # ── 1. Get N and C from input shape ──────────────────────────────────
    _n("Shape",   [data_name],       [f"{pfx}_shape"])
    _n("Gather",  [f"{pfx}_shape", ax0_sc], [f"{pfx}_N_sc"], axis=0)   # 0-D scalar N
    _n("Gather",  [f"{pfx}_shape", ax1_sc], [f"{pfx}_C_sc"], axis=0)   # 0-D scalar C
    _n("Unsqueeze", [f"{pfx}_N_sc", ax0_list], [f"{pfx}_N"])            # rank-1: [N]
    _n("Unsqueeze", [f"{pfx}_C_sc", ax0_list], [f"{pfx}_C"])            # rank-1: [C]

    # ── 2. Reshape to [N*G, 1, (C//G)*S] for InstanceNormalization ───────
    #    InstanceNorm on [N*G, 1, L] normalises over all L values for each
    #    (n, g) pair – which is exactly GroupNorm's semantics.
    _n("Mul", [f"{pfx}_N",  G_init], [f"{pfx}_NG"])         # [N*G]
    # Total elements per group = C//G * prod(S)  →  use -1 to infer
    _n("Concat", [f"{pfx}_NG", one_i64_i, neg1_init], [f"{pfx}_inst_sh"], axis=0)
    _n("Reshape", [data_name, f"{pfx}_inst_sh"], [f"{pfx}_x_inst"])     # [N*G, 1, ?]

    # ── 3. InstanceNorm with unit scale/bias (1 channel per N*G group) ───
    _n("InstanceNormalization",
       [f"{pfx}_x_inst", one_f_i, zero_f_i],
       [f"{pfx}_normed_inst"],
       epsilon=eps)

    # ── 4. Reshape back to [N, C, S] (flat; channel always dim-1) ────────
    _n("Concat", [f"{pfx}_N", f"{pfx}_C", neg1_init], [f"{pfx}_flat_sh"], axis=0)
    _n("Reshape", [f"{pfx}_normed_inst", f"{pfx}_flat_sh"], [f"{pfx}_normed_flat"])

    # ── 5. Affine: normed_flat * weight + bias ────────────────────────────
    #    weight/bias are [C]; reshape to [1, C, 1] to broadcast over N and S.
    _n("Concat", [one_i64_i, f"{pfx}_C", one_i64_i], [f"{pfx}_wb_sh"], axis=0)
    _n("Reshape", [weight_name, f"{pfx}_wb_sh"], [f"{pfx}_w_r"])
    _n("Reshape", [bias_name,   f"{pfx}_wb_sh"], [f"{pfx}_b_r"])
    _n("Mul", [f"{pfx}_normed_flat", f"{pfx}_w_r"], [f"{pfx}_scaled"])
    _n("Add", [f"{pfx}_scaled",      f"{pfx}_b_r"], [f"{pfx}_affine"])

    # ── 6. Reshape to original input shape ───────────────────────────────
    _n("Shape",   [data_name],                           [f"{pfx}_orig_sh"])
    _n("Reshape", [f"{pfx}_affine", f"{pfx}_orig_sh"],   [node.output[0]])

    return nodes


# ---------------------------------------------------------------------------
# Additional aten rewriters (defensive – fire only if the ops appear)
# ---------------------------------------------------------------------------

def _rewrite_layer_norm(node, const_map, extra_inits):
    """
    org.pytorch.aten::layer_norm(input, normalized_shape, weight, bias, eps, cudnn)
      → ai.onnx::LayerNormalization (opset 17+)
    """
    inp = list(node.input)
    data_name = inp[0]
    weight_name = inp[2]
    bias_name = inp[3]
    eps_name = inp[4]

    eps = 1e-5
    if eps_name in const_map:
        eps = float(np.array(const_map[eps_name]).flat[0])

    axis = -1

    return [oh.make_node(
        "LayerNormalization",
        inputs=[data_name, weight_name, bias_name],
        outputs=list(node.output)[:1],
        name=node.name or f"LayerNorm_{uuid.uuid4().hex[:6]}",
        axis=axis,
        epsilon=eps,
    )]


def _rewrite_gelu(node, const_map, extra_inits):
    """
    org.pytorch.aten::gelu(input, approximate)
      → decomposed: x * 0.5 * (1 + Erf(x / sqrt(2)))
    """
    inp = list(node.input)
    data_name = inp[0]
    out_name = node.output[0]
    pfx = f"gelu_{uuid.uuid4().hex[:6]}"

    sqrt2 = f"{pfx}_sqrt2"
    extra_inits[sqrt2] = nph.from_array(
        np.array([1.4142135623730951], dtype=np.float32), name=sqrt2)
    half = f"{pfx}_half"
    extra_inits[half] = nph.from_array(
        np.array([0.5], dtype=np.float32), name=half)
    one = f"{pfx}_one"
    extra_inits[one] = nph.from_array(
        np.array([1.0], dtype=np.float32), name=one)

    nodes = []
    nodes.append(oh.make_node("Div", [data_name, sqrt2], [f"{pfx}_div"]))
    nodes.append(oh.make_node("Erf", [f"{pfx}_div"], [f"{pfx}_erf"]))
    nodes.append(oh.make_node("Add", [f"{pfx}_erf", one], [f"{pfx}_erf1"]))
    nodes.append(oh.make_node("Mul", [data_name, f"{pfx}_erf1"], [f"{pfx}_mul1"]))
    nodes.append(oh.make_node("Mul", [f"{pfx}_mul1", half], [out_name]))
    return nodes


def _rewrite_silu(node, const_map, extra_inits):
    """
    org.pytorch.aten::silu(input)  →  x * Sigmoid(x)
    """
    data_name = list(node.input)[0]
    out_name = node.output[0]
    pfx = f"silu_{uuid.uuid4().hex[:6]}"

    return [
        oh.make_node("Sigmoid", [data_name], [f"{pfx}_sig"]),
        oh.make_node("Mul", [data_name, f"{pfx}_sig"], [out_name]),
    ]


def _rewrite_hardswish(node, const_map, extra_inits):
    """
    org.pytorch.aten::hardswish(input)  →  ai.onnx::HardSwish (opset 14+)
    """
    return [oh.make_node(
        "HardSwish",
        inputs=list(node.input)[:1],
        outputs=list(node.output),
        name=node.name or f"HardSwish_{uuid.uuid4().hex[:6]}",
    )]


def _rewrite_hardtanh(node, const_map, extra_inits):
    """
    org.pytorch.aten::hardtanh(input, min_val, max_val)  →  Clip(input, min, max)
    """
    inp = list(node.input)
    data_name = inp[0]
    out_name = node.output[0]
    pfx = f"htanh_{uuid.uuid4().hex[:6]}"

    min_val = -1.0
    max_val = 1.0
    if len(inp) > 1 and inp[1] in const_map:
        min_val = float(np.array(const_map[inp[1]]).flat[0])
    if len(inp) > 2 and inp[2] in const_map:
        max_val = float(np.array(const_map[inp[2]]).flat[0])

    min_name = f"{pfx}_min"
    max_name = f"{pfx}_max"
    extra_inits[min_name] = nph.from_array(
        np.array([min_val], dtype=np.float32), name=min_name)
    extra_inits[max_name] = nph.from_array(
        np.array([max_val], dtype=np.float32), name=max_name)

    return [oh.make_node("Clip", [data_name, min_name, max_name], [out_name],
                         name=node.name or f"Clip_{uuid.uuid4().hex[:6]}")]


# ---------------------------------------------------------------------------
# Dispatch table  (org.pytorch.aten custom-op rewriters)
# ---------------------------------------------------------------------------

REWRITERS = {
    "relu":       _rewrite_relu,
    "col2im":     _rewrite_col2im,
    "group_norm": _rewrite_group_norm,
    "layer_norm": _rewrite_layer_norm,
    "gelu":       _rewrite_gelu,
    "silu":       _rewrite_silu,
    "hardswish":  _rewrite_hardswish,
    "hardtanh":   _rewrite_hardtanh,
}


# ---------------------------------------------------------------------------
# Opset-17 → opset-18 upgrade: ReduceMean axes attribute → input tensor
#
# In opset 18, axes was moved from an attribute to an optional second input.
# The exported model (opset 17 FALLTHROUGH) uses the old attribute form, but
# since we bump the model opset to 18 for Col2Im, ReduceMean must also be
# upgraded, otherwise ORT reports "Unrecognized attribute: axes".
# ---------------------------------------------------------------------------

_REDUCE_OPS_WITH_AXES_INPUT_AT_18 = {
    "ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin",
    "ReduceProd", "ReduceL1", "ReduceL2",
    "ReduceLogSum", "ReduceLogSumExp", "ReduceSumSquare",
}


def upgrade_reduce_ops(model: onnx.ModelProto) -> onnx.ModelProto:
    """
    Walk the graph and upgrade any opset-17 ReduceXxx node that carries an
    `axes` attribute to the opset-18 form where axes is a second input tensor.
    """
    graph = model.graph
    new_nodes  = []
    extra_inits: dict = {}
    upgrades = 0

    for node in graph.node:
        if node.op_type not in _REDUCE_OPS_WITH_AXES_INPUT_AT_18:
            new_nodes.append(node)
            continue

        # Check whether this node uses the old `axes` attribute
        attrs_by_name = {a.name: a for a in node.attribute}
        if "axes" not in attrs_by_name or len(node.input) >= 2:
            # Already in opset-18 form, or no axes specified – keep as-is
            new_nodes.append(node)
            continue

        axes_attr  = attrs_by_name["axes"]
        axes_vals  = list(axes_attr.ints)
        keepdims_v = int(attrs_by_name["keepdims"].i) if "keepdims" in attrs_by_name else 1

        # Create a new constant initialiser for the axes tensor
        axes_init_name = f"_upgrade_axes_{uuid.uuid4().hex[:8]}"
        axes_arr = np.array(axes_vals, dtype=np.int64)
        extra_inits[axes_init_name] = nph.from_array(axes_arr, name=axes_init_name)

        new_node = oh.make_node(
            node.op_type,
            inputs=list(node.input) + [axes_init_name],
            outputs=list(node.output),
            name=node.name,
            keepdims=keepdims_v,
            noop_with_empty_axes=0,
        )
        new_nodes.append(new_node)
        upgrades += 1

    if upgrades:
        log.info("Upgraded %d ReduceXxx node(s) to opset-18 axes-as-input form.", upgrades)
        new_graph = oh.make_graph(
            new_nodes,
            graph.name,
            list(graph.input),
            list(graph.output),
            initializer=list(graph.initializer) + list(extra_inits.values()),
            value_info=list(graph.value_info),
        )
        new_model = oh.make_model(new_graph, opset_imports=list(model.opset_import))
        new_model.ir_version    = model.ir_version
        new_model.producer_name = model.producer_name
        return new_model

    return model


# ---------------------------------------------------------------------------
# Main graph rewriter
# ---------------------------------------------------------------------------

def rewrite_custom_ops(model: onnx.ModelProto) -> onnx.ModelProto:
    """
    Walk the graph and replace every org.pytorch.aten node with
    standard ONNX equivalents.  Returns a new ModelProto with opset 18.
    """
    graph = model.graph
    const_map   = _build_const_map(graph)   # read-only view of all constants
    extra_inits = {}                         # new initialisers added by rewriters

    new_nodes = []
    rewrites  = 0

    # Detect unknown custom ops (fail-fast)
    all_aten = {n.op_type for n in graph.node if n.domain == "org.pytorch.aten"}
    unknown = all_aten - set(REWRITERS.keys())
    if unknown:
        log.error(
            "Unknown org.pytorch.aten ops: %s. "
            "Add rewriters for these in REWRITERS dict.", unknown
        )
        raise ValueError(
            f"Cannot rewrite unknown org.pytorch.aten ops: {unknown}. "
            f"Supported: {set(REWRITERS.keys())}"
        )

    for node in graph.node:
        if node.domain == "org.pytorch.aten" and node.op_type in REWRITERS:
            replacement = REWRITERS[node.op_type](node, const_map, extra_inits)
            new_nodes.extend(replacement)
            rewrites += 1
        else:
            new_nodes.append(node)

    log.info("Rewrote %d custom-op node(s).", rewrites)

    new_graph = oh.make_graph(
        new_nodes,
        graph.name,
        list(graph.input),
        list(graph.output),
        initializer=list(graph.initializer) + list(extra_inits.values()),
        value_info=list(graph.value_info),
    )

    # Build clean opset imports: keep ONLY ai.onnx, bumped to 18.
    # Critically, DROP the org.pytorch.aten opset declaration – even though
    # no nodes use it after rewriting, its mere presence causes ORT Android
    # to attempt resolving custom ops from that domain (col2im, group_norm,
    # relu) which are not registered, producing:
    #   "org.pytorch.aten:col2im(-1) is not a registered function/op"
    opset_imports = [oh.make_opsetid("", 18)]

    new_model = oh.make_model(new_graph, opset_imports=opset_imports)
    new_model.ir_version = model.ir_version
    new_model.producer_name = "ocs_model_conversion"

    # Run shape inference to populate value_info for all intermediate tensors
    try:
        new_model = onnx.shape_inference.infer_shapes(new_model)
        log.info("Shape inference completed.")
    except Exception as exc:
        log.warning("Shape inference failed (non-fatal): %s", exc)

    return new_model


# ---------------------------------------------------------------------------
# ORT graph optimization
# ---------------------------------------------------------------------------

def optimize_graph(model_path: str, opt_level: int = 1) -> str:
    """
    Run ORT graph optimization on a saved model.
    Returns path to the optimized model.
    """
    import onnxruntime as ort
    levels = {
        0: ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        1: ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        2: ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        99: ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }
    opt_path = model_path.replace(".onnx", f"_opt{opt_level}.onnx")
    so = ort.SessionOptions()
    so.graph_optimization_level = levels.get(opt_level, levels[1])
    so.optimized_model_filepath = opt_path
    ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    log.info("ORT optimization level %d → %s", opt_level, os.path.basename(opt_path))
    return opt_path


# ---------------------------------------------------------------------------
# Per-model conversion pipeline
# ---------------------------------------------------------------------------

_SIZE_WARN_MB = 50  # warn if output exceeds this for mobile deployment


def convert_model(
    model_path: str,
    output_dir: str = "onnx",
    input_shape: tuple = (1, 3, 256, 256),
    opt_level: int | None = None,
    quantize_fmt: str | None = None,
) -> bool:
    """
    Export a single TorchScript model to Android-compatible ONNX.
    Returns True on success.
    """
    os.makedirs(output_dir, exist_ok=True)
    basename  = os.path.splitext(os.path.basename(model_path))[0]
    onnx_path = os.path.join(output_dir, basename + ".onnx")

    log.info("=" * 60)
    log.info("  Source : %s", model_path)
    log.info("  Target : %s", onnx_path)
    log.info("  Input  : %s", list(input_shape))
    log.info("=" * 60)

    # Checksum of source model
    src_hash = _sha256(model_path)
    log.info("Source SHA-256: %s", src_hash)

    # ── Step 1: Load TorchScript model ──────────────────────────────────────
    try:
        ts_model = torch.jit.load(model_path, map_location="cpu")
        ts_model.eval()
    except Exception as exc:
        log.error("Could not load model: %s", exc)
        return False

    dummy_input = torch.randn(*input_shape)

    # ── Step 2: Export to ONNX opset 17 with FALLTHROUGH ───────────────────
    buf = io.BytesIO()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(
                ts_model,
                dummy_input,
                buf,
                export_params=True,
                opset_version=17,
                do_constant_folding=True,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes=None,          # static shapes for on-device efficiency
                operator_export_type=torch.onnx.OperatorExportTypes.ONNX_FALLTHROUGH,
                dynamo=False,               # required for ScriptModule in torch 2.x
                verbose=False,
                keep_initializers_as_inputs=False,
            )
        log.info("[OK] TorchScript → ONNX opset 17 (with custom ops).")
    except Exception as exc:
        log.error("ONNX export failed: %s", exc)
        return False

    # ── Step 3: Parse & rewrite custom ops ──────────────────────────────────
    buf.seek(0)
    try:
        raw_model = onnx.load_from_string(buf.getvalue())
    except Exception as exc:
        log.error("Could not parse ONNX buffer: %s", exc)
        return False

    bad_types = {n.op_type for n in raw_model.graph.node if n.domain == "org.pytorch.aten"}
    log.info("Custom ops to rewrite: %s", bad_types)

    try:
        clean_model = rewrite_custom_ops(raw_model)
        clean_model = upgrade_reduce_ops(clean_model)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        log.error("Graph rewrite failed: %s", exc)
        return False

    # ── Step 4: Verify no custom ops remain ─────────────────────────────────
    remaining = [n for n in clean_model.graph.node if n.domain == "org.pytorch.aten"]
    if remaining:
        log.warning("%d custom op(s) still present: %s",
                    len(remaining), {n.op_type for n in remaining})
    else:
        log.info("[OK] No org.pytorch.aten ops remaining – Android-compatible.")

    # ── Step 5: ONNX model validity check ───────────────────────────────────
    try:
        onnx.checker.check_model(clean_model)
        log.info("[OK] ONNX model check passed.")
    except onnx.checker.ValidationError as exc:
        log.warning("ONNX validation: %s", exc)

    # ── Step 6: Add conversion metadata ─────────────────────────────────────
    clean_model.doc_string = (
        f"Converted by pt2onnx | source={os.path.basename(model_path)} "
        f"| sha256={src_hash} | time={time.strftime('%Y-%m-%dT%H:%M:%S')}"
    )

    # ── Step 7: Save (with external data support for large models) ──────────
    try:
        model_size = clean_model.ByteSize()
        if model_size > 2 * 1024 * 1024 * 1024:  # >2GB
            log.info("Model >2GB, saving with external data.")
            onnx.save(clean_model, onnx_path,
                      save_as_external_data=True,
                      all_tensors_to_one_file=True,
                      location=basename + ".onnx_data")
        else:
            onnx.save(clean_model, onnx_path)
        size_mb = os.path.getsize(onnx_path) / 1024 / 1024
        log.info("[OK] Saved: %s  (%.1f MB)", onnx_path, size_mb)
        if size_mb > _SIZE_WARN_MB:
            log.warning("Model is %.1f MB — consider quantization for mobile.", size_mb)
    except Exception as exc:
        log.error("Could not save: %s", exc)
        return False

    # ── Step 8: Quick ORT inference check ───────────────────────────────────
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        inp  = np.random.randn(*input_shape).astype(np.float32)
        out  = sess.run(None, {"input": inp})
        log.info("[OK] ORT inference OK – output shapes: %s", [o.shape for o in out])
    except ImportError:
        log.info("onnxruntime not installed – skipping inference check.")
    except Exception as exc:
        log.warning("ORT inference check: %s", exc)

    # ── Step 9: Optional ORT graph optimization ─────────────────────────────
    final_path = onnx_path
    if opt_level is not None and opt_level > 0:
        try:
            final_path = optimize_graph(onnx_path, opt_level)
            opt_mb = os.path.getsize(final_path) / 1024 / 1024
            log.info("[OK] Optimized: %s (%.1f MB)", final_path, opt_mb)
        except Exception as exc:
            log.warning("ORT optimization failed (non-fatal): %s", exc)

    # ── Step 10: Optional quantization ──────────────────────────────────────
    if quantize_fmt:
        try:
            from quantize import quantize_model as qm
            qm(final_path, fmt=quantize_fmt)
        except ImportError:
            log.warning("quantize module not found – skipping quantization.")
        except Exception as exc:
            log.warning("Quantization failed (non-fatal): %s", exc)

    # Summary
    out_hash = _sha256(onnx_path)
    domains = {n.domain or "ai.onnx" for n in clean_model.graph.node}
    opsets  = {x.domain or "ai.onnx": x.version for x in clean_model.opset_import}
    log.info("Domains : %s", domains)
    log.info("Opsets  : %s", opsets)
    log.info("Output SHA-256: %s", out_hash)

    return not remaining


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def convert_to_onnx(
    pt_dir: str = "pt",
    onnx_dir: str = "onnx",
    input_shape: tuple = (1, 3, 256, 256),
    opt_level: int | None = None,
    quantize_fmt: str | None = None,
):
    """Convert all .pt models in pt_dir to ONNX in onnx_dir."""
    pt_files = glob.glob(os.path.join(pt_dir, "*.pt"))
    if not pt_files:
        pt_files = glob.glob("*.pt")
        onnx_dir = "."
    if not pt_files:
        log.error("No .pt models found. Place TorchScript models in the 'pt/' directory.")
        return

    log.info("Found %d model(s) to convert.", len(pt_files))
    successes = sum(
        convert_model(p, onnx_dir, input_shape, opt_level, quantize_fmt)
        for p in sorted(pt_files)
    )
    log.info("=" * 60)
    log.info("Done: %d/%d model(s) Android-compatible.", successes, len(pt_files))
    log.info("=" * 60)


def _parse_args():
    """Parse CLI arguments with full backward compatibility."""
    p = argparse.ArgumentParser(
        description="Convert TorchScript (.pt) models to Android-compatible ONNX.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--pt-dir", default="pt",
                    help="Directory containing .pt TorchScript models.")
    p.add_argument("--onnx-dir", default="onnx",
                    help="Output directory for converted ONNX models.")
    p.add_argument("--input-shape", nargs=4, type=int, default=[1, 3, 256, 256],
                    metavar=("N", "C", "H", "W"),
                    help="Input tensor shape.")
    p.add_argument("--optimize", type=int, default=None, choices=[0, 1, 2, 99],
                    help="ORT graph optimization level (1=basic, 2=extended, 99=all).")
    p.add_argument("--quantize", type=str, default=None,
                    choices=["QInt8", "QUInt8", "Float16"],
                    help="Quantization format for size reduction.")
    p.add_argument("--verbose", action="store_true",
                    help="Enable debug-level logging.")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    # Configure logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="  %(levelname)-5s %(message)s",
    )

    _check_deps()

    convert_to_onnx(
        pt_dir=args.pt_dir,
        onnx_dir=args.onnx_dir,
        input_shape=tuple(args.input_shape),
        opt_level=args.optimize,
        quantize_fmt=args.quantize,
    )

