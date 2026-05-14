#!/usr/bin/env python3
"""
tests/verify_models.py – Standalone human-readable verification report.
Compares every PT/ONNX model pair with graph checks, numerical equivalence,
and performance benchmarks.

Usage:  python tests/verify_models.py
"""
import os, sys, glob, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PT_DIR = os.path.join(ROOT, "pt")
ONNX_DIR = os.path.join(ROOT, "onnx")

import torch, onnx, onnxruntime as ort

G = "\033[92m"; R = "\033[91m"; B = "\033[1m"; X = "\033[0m"

def ok(m):   print(f"  {G}✓{X} {m}")
def fail(m): print(f"  {R}✗{X} {m}")

def verify(pt_path, onnx_path, name):
    print(f"\n{B}{'─'*60}{X}\n  {B}{name}{X}\n{B}{'─'*60}{X}")
    errs = 0
    m = onnx.load(onnx_path)

    # Opset check
    aten_in_opset = any("aten" in op.domain for op in m.opset_import)
    if aten_in_opset: fail("org.pytorch.aten opset still declared"); errs += 1
    else: ok(f"Opsets: { {(o.domain or 'ai.onnx'): o.version for o in m.opset_import} }")

    # Node check
    bad = [n for n in m.graph.node if n.domain == "org.pytorch.aten"]
    if bad: fail(f"{len(bad)} aten node(s)"); errs += 1
    else: ok("No org.pytorch.aten nodes")

    try: onnx.checker.check_model(m); ok("check_model passed")
    except Exception as e: fail(f"check_model: {e}"); errs += 1

    # Numerical equivalence
    pt = torch.jit.load(pt_path, map_location="cpu"); pt.eval()
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    cases = {
        "random(42)": np.random.RandomState(42).randn(1,3,256,256).astype(np.float32),
        "random(0)":  np.random.RandomState(0).randn(1,3,256,256).astype(np.float32),
        "zeros":      np.zeros((1,3,256,256), dtype=np.float32),
        "ones":       np.ones((1,3,256,256), dtype=np.float32),
        "large":      (np.random.RandomState(7).randn(1,3,256,256)*100).astype(np.float32),
    }
    for label, inp in cases.items():
        with torch.no_grad(): p = pt(torch.from_numpy(inp)).numpy()
        o = sess.run(None, {"input": inp})[0]
        d = np.abs(p - o).max()
        (ok if d < 1e-3 else fail)(f"{label:12s} max_diff={d:.2e}  PT={p.flat[0]:+.4f}  ORT={o.flat[0]:+.4f}")
        if d >= 1e-3: errs += 1

    # Latency
    x = np.random.randn(1,3,256,256).astype(np.float32)
    t0=time.perf_counter()
    for _ in range(10): sess.run(None,{"input":x})
    ort_ms=(time.perf_counter()-t0)/10*1000
    xt=torch.from_numpy(x)
    t0=time.perf_counter()
    for _ in range(10):
        with torch.no_grad(): pt(xt)
    pt_ms=(time.perf_counter()-t0)/10*1000
    ok(f"Latency  PT={pt_ms:.0f}ms  ORT={ort_ms:.0f}ms")
    ok(f"Size     PT={os.path.getsize(pt_path)/1e6:.1f}MB  ONNX={os.path.getsize(onnx_path)/1e6:.1f}MB")
    return errs == 0

def main():
    print(f"\n{B}╔══════════════════════════════════════════════╗{X}")
    print(f"{B}║  PT ↔ ONNX Equivalence Verification Report   ║{X}")
    print(f"{B}╚══════════════════════════════════════════════╝{X}")
    pairs = []
    for p in sorted(glob.glob(os.path.join(PT_DIR, "*.pt"))):
        b = os.path.splitext(os.path.basename(p))[0]
        o = os.path.join(ONNX_DIR, b + ".onnx")
        if os.path.exists(o): pairs.append((p, o, b))
    if not pairs: print(f"\n{R}No model pairs found.{X}"); sys.exit(1)
    print(f"\nFound {len(pairs)} pair(s).")
    results = [(n, verify(p, o, n)) for p, o, n in pairs]
    ok_count = sum(1 for _, v in results if v)
    print(f"\n{B}{'═'*60}{X}")
    print(f"  {ok_count}/{len(results)} model(s) fully verified")
    for n, v in results: print(f"  {G+'✓' if v else R+'✗'}{X} {n}")
    print(f"{B}{'═'*60}{X}\n")
    sys.exit(0 if ok_count == len(results) else 1)

if __name__ == "__main__": main()
