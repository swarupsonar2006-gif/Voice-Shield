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

## 3. Verified Local Measurements (Windows CPU)

| Component | Size | Verified Result |
|---|---:|---|
| `silero_vad.onnx` | `2.20 MB` | Silence `max_prob=0.039`, raw hiss `0.128`, 220 Hz tone filtered (`0.0635 < 0.15`), shifted `sample_silence_and_speech.wav` timestamps by exact `+2.0s` |
| `aasist-l.onnx` | `0.731 MB` | `sample_tts_scam.wav`: raw logits `[[9.7440, -8.8824]]` → fake `1.0`, `~251–273 ms/win` CPU |
| End-to-end Phase 3 CLI | — | `sample_tts_scam.wav` + mock bank-OTP transcript → `risk_score=98 (HIGH)`, triggered `["spoof", "scam_intent"]` |

*(Balanced real-vs-fake Indic EER benchmarks for **AASIST-L vs. Dhwani** remain pending collection of real recorded clips in Phase 2 Colab run.)*
