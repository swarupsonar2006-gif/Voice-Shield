# Voice Shield — System Architecture

> **SIH26104:** AI-Powered Real-Time Detection and Prevention of Voice Cloning Impersonation Attacks

## 1. High-Level Pipeline

```mermaid
flowchart TD
    IN["Audio Input\n(Upload / Share-to-Scan / Mic-Speakerphone / WebSocket PCM16)"] --> VAD["Silero VAD v5/v6\n(~2.2 MB ONNX, raw [-1, 1], 512+64 frame)"]
    VAD -->|"silence / tone"| SKIP["Skip (0 alerts, low CPU/battery)"]
    VAD -->|"active speech"| WIN["Sliding Window Slicer\n(1s hop; 64.6k raw for AASIST-L / 48k Z-score for Dhwani)"]

    WIN --> SIGA["Signal A: Deepfake Spoof Score\nAASIST-L (~0.73 MB, MIT) or Dhwani (~1.26 GB, MIT)"]
    WIN --> SIGB["Signal B: Speaker Verification\nCAM++ via sherpa-onnx (~27 MB)\nvs. embedding-only voiceprints.json"]
    WIN --> SIGC["Signal C: Scam Intent\nIndicConformer INT8 (hi/mr) / Whisper / text\n+ multilingual rule & urgency engine"]

    SIGA --> FUSION["Risk Fusion & Splice-Jump Engine\n(ml/scripts/fusion.py)"]
    SIGB --> FUSION
    SIGC --> FUSION

    FUSION --> CARD["Explainable Alert Card (0–100)\nLOW / MEDIUM / HIGH + timestamps + reasons + actions"]
    CARD --> PREV["Prevention Layer\nLive Liveness Challenge (en/hi/mr) + Callback Saved #"]
    CARD --> LOG["Metadata-Only SQLite Alert Store\n(NO raw audio saved)"]
```

## 2. Key Architectural Decisions

| Decision | Choice | Why |
|---|---|---|
| **Silence Gatekeeper** | Silero VAD v5/v6 ONNX (`raw [-1, 1]`) | Z-scoring silence amplifies hiss to `std=1.0`, fooling VAD. Running Silero VAD **before** normalization drops silence/tones cleanly. |
| **Model-Agnostic Inference** | `MODEL_PRESETS` (`aasist-l`, `dhwani`) | `AASIST-L` takes `64,600` raw samples, repeat-pad, **`spoof_index=0`** (`Z-score` flips predictions!). `Dhwani` takes `48,000` Z-score samples, zero-pad, `spoof_index=1` (verify empirically in Colab). |
| **Privacy-First Storage** | Embeddings + alert metadata only | `voiceprints.json` stores L2-normalized vectors only; SQLite `alerts` table stores scores/reasons/basenames only; temp uploads are deleted in `finally`. |
| **Anti-Bypass Fusion** | Weighted average + escalation floors + splice check | Catches **real-human scammers** (low spoof, high scam intent), **silent deepfakes** (high spoof, no keywords), and **spliced real+fake clips** (`|Δ| >= 0.45` across adjacent active windows). |
| **Android OS Reality** | Share-to-Scan + Manual Speakerphone Shield | Android 10+ blocks normal apps from capturing downlink cellular call audio directly. No root hacks needed. |
| **Free / Zero-Cloud-Bill Stack** | MIT/Apache-2.0 models + local/on-device runtime | Avoids paid APIs and heavy cloud hosting requirements (`1.26 GB` Dhwani stays on Colab/laptop demo; `0.73 MB` AASIST-L + `2.2 MB` Silero run anywhere). |

## 3. Verified Measurements (Local + Phase 2 Colab Benchmark)

| Component | Size | Verified Result |
|---|---:|---|
| `silero_vad.onnx` | `2.20 MB` | Silence `max_prob=0.039`, raw hiss `0.128`, 220 Hz tone filtered (`0.0635 < 0.15`), shifted `sample_silence_and_speech.wav` timestamps by exact `+2.0s` |
| `best_model.onnx` (**Dhwani FP32**) | `1204.26 MB` | Empirical `spoof_index=1` (margin `10.1244`). With Silero VAD on (20 real WhatsApp `3gp4` vs. 25 fake, 1 silent skipped): **Acc `93.18%`, Prec `100%`, Rec `88%`, F1 `93.62%`, EER `13.89%`**, `2026.1 ms/win` |
| `dhwani.qint8.onnx` (**Dhwani INT8**) | **`339.11 MB`** | **ADOPTED (`MatMul`+`Gemm` only):** **`-71.84%` smaller** (865 MB saved), **0.00% accuracy/F1/EER loss** (`Acc 93.18%`, `Prec 100%`, `Rec 88%`, `F1 93.62%`, `EER 13.89%`, `TP=22 FP=0 FN=3 TN=19`, `1` VAD-skipped), **`1545.9 ms/win`** (`-23.7%` faster; `2.03×` on 3s micro-benchmark) |
| `aasist-l.onnx` (**AASIST-L**) | `0.731 MB` | Same Colab set: **Acc `51.11%`, Prec `53.66%`, Rec `88%`, F1 `66.67%`, EER `64.50%`**, `393.4 ms/win` (`FP=19/20` due to `3gp4` WhatsApp compression domain shift → motivates Phase 4 fine-tuning/distillation!) |
| `aasist-l.qint8.onnx` (**INT8 test**) | `0.749 MB` | **Rejected (keep FP32):** Dynamic INT8 grew size by `+2.55%` and slowed x86 CPU latency **4.9×** (`284.5 → 1397.3 ms/win`) due to QDQ overhead on a tiny 85K-param Conv/GAT graph; save INT8 for **Dhwani (`1.20 GB`)** |
| End-to-end Phase 3 CLI | — | `sample_tts_scam.wav` + mock bank-OTP transcript → `risk_score=98 (HIGH)`, triggered `["spoof", "scam_intent"]` |
