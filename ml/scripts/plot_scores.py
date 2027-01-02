"""
Voice Shield — Score-vs-Time & Benchmark Visualization
Generates SIH-report-ready PNG plots using headless matplotlib (Agg).
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import SAMPLE_RATE


DEFAULT_EVAL_DIR = Path(__file__).resolve().parents[1] / "evaluation"


def find_splice_jumps(
    window_scores: List[Optional[float]],
    jump_threshold: float = 0.45,
) -> List[int]:
    """Return window indices where fake probability jumps sharply vs. previous scored window."""
    jumps: List[int] = []
    prev_score: Optional[float] = None
    for idx, score in enumerate(window_scores):
        if score is None:
            continue
        if prev_score is not None and abs(score - prev_score) >= jump_threshold:
            jumps.append(idx)
        prev_score = score
    return jumps


def plot_timeline(
    result: Dict,
    output_path: str,
    title: Optional[str] = None,
    jump_threshold: float = 0.45,
) -> str:
    """
    Plot per-window spoof probability over time, shading VAD-skipped silence
    windows and marking sharp splice jumps.
    """
    scores = result.get("window_scores", [])
    hop_samples = result.get("hop_samples", 16000)
    window_samples = result.get("window_samples", 48000)
    hop_s = hop_samples / SAMPLE_RATE
    half_win_s = (window_samples / SAMPLE_RATE) / 2.0
    threshold = result.get("threshold", 0.5)

    times = [i * hop_s + half_win_s for i in range(len(scores))]
    scored_t = [t for t, s in zip(times, scores) if s is not None]
    scored_s = [float(s) for s in scores if s is not None]
    jump_indices = find_splice_jumps(scores, jump_threshold=jump_threshold)

    fig, ax = plt.subplots(figsize=(10, 4.5))

    # Shade VAD-skipped silence windows
    for idx, score in enumerate(scores):
        if score is None:
            start_s = idx * hop_s
            ax.axvspan(
                start_s,
                start_s + hop_s,
                color="#d9dde3",
                alpha=0.55,
                label="Skipped (VAD silence)" if idx == scores.index(None) else None,
            )

    if scored_t:
        ax.plot(scored_t, scored_s, "-o", color="#1f6feb", linewidth=2, markersize=5, label="Spoof probability")
    if jump_indices:
        jt = [times[i] for i in jump_indices]
        js = [float(scores[i]) for i in jump_indices]
        ax.scatter(jt, js, marker="*", s=180, color="#d93025", zorder=5, label="Splice jump")

    ax.axhline(threshold, color="#e37400", linestyle="--", linewidth=1.5, label=f"Threshold ({threshold:.2f})")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Time (seconds, window center)")
    ax.set_ylabel("Spoof / Fake Probability")
    ax.grid(True, linestyle=":", alpha=0.6)

    clip_name = Path(result.get("file", "audio")).name
    if len(clip_name) > 42:
        clip_name = clip_name[:39] + "..."
    verdict = "NO SPEECH" if result.get("status") == "no_speech" else ("FAKE" if result.get("is_fake") else "REAL")
    default_title = f"Voice Shield Timeline — {clip_name}\nVerdict: {verdict} (score={result.get('confidence', 0.0):.3f})"
    ax.set_title(title or default_title, fontsize=11)
    ax.legend(loc="best", fontsize=9)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out), dpi=150)
    plt.close(fig)
    return str(out)


def plot_benchmark_comparison(
    entries: List[Dict],
    output_path: str,
) -> str:
    """Create a side-by-side comparison chart for Accuracy, F1, EER, and Latency."""
    if not entries:
        raise ValueError("entries must be non-empty")

    labels = [e["name"] for e in entries]
    acc = [e["metrics"]["accuracy"] * 100 for e in entries]
    f1 = [e["metrics"]["f1_score"] * 100 for e in entries]
    eer = [e["metrics"]["eer"] * 100 for e in entries]
    latency = [e["metrics"].get("avg_latency_ms", 0.0) for e in entries]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(labels))
    w = 0.25

    b1 = ax1.bar(x - w, acc, width=w, label="Accuracy % (↑)", color="#1f6feb")
    b2 = ax1.bar(x, f1, width=w, label="F1 % (↑)", color="#2ea043")
    b3 = ax1.bar(x + w, eer, width=w, label="EER % (↓)", color="#d93025")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Detection Quality")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8)

    max_lat = max(latency, default=1.0)
    ax2.bar(x, latency, width=0.45, color="#8250df")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, max_lat * 1.18 if max_lat > 0 else 1.0)
    ax2.set_ylabel("Avg Latency / Window (ms, ↓)")
    ax2.set_title("CPU Inference Latency")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    for i, val in enumerate(latency):
        ax2.text(i, val + max_lat * 0.03, f"{val:.1f} ms", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Voice Shield — Phase 2 Model Comparison", fontsize=12, fontweight="bold")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out), dpi=150)
    plt.close(fig)
    return str(out)


if __name__ == "__main__":
    import argparse
    from inference import VoiceShieldDetector

    parser = argparse.ArgumentParser(description="Plot Voice Shield per-window score timeline")
    parser.add_argument("model_path", help="Path to ONNX model")
    parser.add_argument("audio_path", help="Path to audio file")
    parser.add_argument("--preset", choices=["dhwani", "aasist-l"], default=None)
    parser.add_argument("--no-vad", action="store_true")
    parser.add_argument("--output", default=None, help="Output PNG path")
    args = parser.parse_args()

    detector = (
        VoiceShieldDetector.from_preset(args.preset, args.model_path, use_vad=not args.no_vad)
        if args.preset
        else VoiceShieldDetector(args.model_path, use_vad=not args.no_vad)
    )
    res = detector.analyze_file(args.audio_path)
    out_png = args.output or str(DEFAULT_EVAL_DIR / f"timeline_{Path(args.audio_path).stem}.png")
    saved = plot_timeline(res, out_png)
    print(f"📊 Saved timeline plot to: {saved}")
    print(f"   status={res['status']}, is_fake={res['is_fake']}, score={res['confidence']}, latency={res['avg_latency_ms']} ms/win")
