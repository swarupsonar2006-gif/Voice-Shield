"""
Voice Shield — ONNX Dynamic INT8 Quantization & Drift Check
Shrinks ONNX models for mobile/edge deployment and measures:
  - Size reduction (MB & %)
  - CPU latency before vs. after (ms/window)
  - Max logit & probability drift (catches quantization accuracy drops!)
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import MODEL_PRESETS
from preprocess import SAMPLE_RATE, WINDOW_SAMPLES, load_audio, normalize, pad_or_trim


def _softmax(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float32)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def measure_model(
    model_path: Path,
    sample_input: np.ndarray,
    runs: int = 5,
) -> Dict[str, Any]:
    """Run CPU latency & output inspection for an ONNX model."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    # Warm-up run
    out = np.asarray(session.run(None, {input_name: sample_input})[0], dtype=np.float32)
    latencies = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        out = np.asarray(session.run(None, {input_name: sample_input})[0], dtype=np.float32)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    return {
        "model_path": str(model_path),
        "size_mb": round(model_path.stat().st_size / (1024 * 1024), 4),
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "sample_logits": out,
        "sample_probs": _softmax(out),
    }


def compute_drift(fp32_logits: np.ndarray, quant_logits: np.ndarray) -> Dict[str, float]:
    """Compare raw logits and softmax probabilities between FP32 and quantized models."""
    fp32_l = np.asarray(fp32_logits, dtype=np.float32)
    q_l = np.asarray(quant_logits, dtype=np.float32)
    fp32_p = _softmax(fp32_l)
    q_p = _softmax(q_l)
    return {
        "max_abs_logit_diff": round(float(np.max(np.abs(fp32_l - q_l))), 5),
        "max_abs_prob_diff": round(float(np.max(np.abs(fp32_p - q_p))), 5),
        "same_top_class": bool(int(np.argmax(fp32_p[0])) == int(np.argmax(q_p[0]))),
    }


def quantize_onnx_model(
    input_path: str | Path,
    output_path: Optional[str | Path] = None,
    weight_type: str = "qint8",
    audio_path: Optional[str | Path] = None,
    preset: Optional[str] = None,
    op_types: Optional[list[str]] = None,
    runs: int = 5,
    quantizer_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Dynamically quantize an ONNX model to INT8/UINT8 and report size/latency/drift.
    """
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"Input ONNX model not found: {src}")

    dst = Path(output_path) if output_path else src.with_name(f"{src.stem}.{weight_type}.onnx")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(".tmp.onnx")

    if weight_type not in ("qint8", "quint8"):
        raise ValueError(f"Unsupported weight_type '{weight_type}' (choose 'qint8' or 'quint8')")

    # Default Transformer models (Wav2Vec2 / Dhwani) to MatMul/Gemm only:
    # avoids pos_conv_embed WeightNorm Conv crash & keeps audio Conv layers in FP32.
    resolved_op_types = op_types
    if resolved_op_types is None and preset and preset.lower() == "dhwani":
        resolved_op_types = ["MatMul", "Gemm"]

    if quantizer_fn is not None:
        quantizer_fn(str(src), str(tmp_dst), weight_type)
    else:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic
        except ImportError as exc:
            raise RuntimeError(
                "Dynamic quantization requires the 'onnx' package. Install via: pip install onnx"
            ) from exc

        qt = QuantType.QInt8 if weight_type == "qint8" else QuantType.QUInt8
        q_kwargs: Dict[str, Any] = {
            "model_input": str(src),
            "model_output": str(tmp_dst),
            "weight_type": qt,
        }
        if resolved_op_types:
            q_kwargs["op_types_to_quantize"] = resolved_op_types
        quantize_dynamic(**q_kwargs)

    tmp_dst.replace(dst)

    # Determine sample input shape/preprocessing
    cfg = MODEL_PRESETS.get(preset.lower(), {}) if preset else {}
    window_len = int(cfg.get("window_samples", WINDOW_SAMPLES))
    apply_zscore = bool(cfg.get("apply_zscore", True))
    pad_mode = str(cfg.get("pad_mode", "zero"))

    import onnxruntime as ort

    probe_sess = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    in_shape = probe_sess.get_inputs()[0].shape
    if len(in_shape) >= 2 and isinstance(in_shape[1], int) and in_shape[1] > 0:
        window_len = int(in_shape[1])

    if audio_path:
        raw = load_audio(str(audio_path), sr=SAMPLE_RATE)
        chunk = pad_or_trim(raw, window_len, mode=pad_mode)
    else:
        rng = np.random.default_rng(42)
        chunk = (0.1 * rng.standard_normal(window_len)).astype(np.float32)

    sample_input = (normalize(chunk) if apply_zscore else chunk).astype(np.float32).reshape(1, window_len)

    fp32_stats = measure_model(src, sample_input, runs=runs)
    q_stats = measure_model(dst, sample_input, runs=runs)
    drift = compute_drift(fp32_stats["sample_logits"], q_stats["sample_logits"])

    size_reduction_pct = (
        round((1.0 - q_stats["size_mb"] / fp32_stats["size_mb"]) * 100.0, 2)
        if fp32_stats["size_mb"] > 0
        else 0.0
    )

    return {
        "input_model": str(src),
        "output_model": str(dst),
        "weight_type": weight_type,
        "op_types_to_quantize": resolved_op_types or "all",
        "fp32_size_mb": fp32_stats["size_mb"],
        "quant_size_mb": q_stats["size_mb"],
        "size_reduction_pct": size_reduction_pct,
        "fp32_latency_ms": fp32_stats["avg_latency_ms"],
        "quant_latency_ms": q_stats["avg_latency_ms"],
        "drift": drift,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Quantize a Voice Shield ONNX model to INT8")
    parser.add_argument("input_model", help="Path to source FP32 ONNX model")
    parser.add_argument("output_model", nargs="?", default=None, help="Output quantized ONNX path")
    parser.add_argument("--weight-type", choices=["qint8", "quint8"], default="qint8")
    parser.add_argument("--audio", default=None, help="Optional WAV clip for drift check")
    parser.add_argument("--preset", choices=["dhwani", "aasist-l"], default=None)
    parser.add_argument(
        "--op-types",
        default=None,
        help="Comma-separated op types to quantize (e.g. MatMul,Gemm; default for dhwani)",
    )
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()

    parsed_ops = [o.strip() for o in args.op_types.split(",") if o.strip()] if args.op_types else None

    report = quantize_onnx_model(
        input_path=args.input_model,
        output_path=args.output_model,
        weight_type=args.weight_type,
        audio_path=args.audio,
        preset=args.preset,
        op_types=parsed_ops,
        runs=args.runs,
    )
    print(json.dumps(report, indent=2))
