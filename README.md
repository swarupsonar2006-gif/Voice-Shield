# 🛡️ Voice Shield

### AI-Powered Real-Time Detection and Prevention of Voice Cloning Impersonation Attacks

> **SIH26104** — Smart India Hackathon Problem Statement

[![CI](https://github.com/swarupsonar2006-gif/Voice-Shield/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/swarupsonar2006-gif/Voice-Shield/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Flutter](https://img.shields.io/badge/Flutter-3.x-02569B.svg)](https://flutter.dev/)

---

## 🎯 What Voice Shield Does

Scammers can clone a loved one's voice from a few seconds of audio and call demanding urgent money — or use a real human voice for *"digital arrest"* / OTP vishing.

Voice Shield fuses **3 independent signals + a live prevention layer**, designed to stay **100% free and privacy-first**:

1. **Silence Gatekeeper (`Silero VAD`, ~2.2 MB, MIT):** Skips silence/tones on raw `[-1, 1]` audio before inference.
2. **Signal A — Synthetic Artifact Detection:** Lightweight **`AASIST-L` (`0.731 MB`, MIT)** for edge/local screening + optional **`Dhwani` (`1.26 GB`, MIT)** heavy Indic teacher/verifier.
3. **Signal B — Trusted-Caller Voiceprint (`CAM++`, ~27 MB via `sherpa-onnx`):** Stores **embedding vectors only** (never raw audio) to catch impostors even when no AI clone is used.
4. **Signal C — Multilingual Scam Intent:** Offline **English / Hinglish / Hindi (`हिंदी`) / Marathi (`मराठी`)** pattern + urgency scoring (optional `IndicConformer INT8` or local `Whisper`).
5. **Risk Fusion & Splice Detector:** Dynamic weight renormalization + anti-bypass escalation floors (catches real-human scammers & silent deepfakes) + sharp splice-jump timestamps.
6. **Live Prevention Layer:** Random anti-AI **liveness challenges** (`en`/`hi`/`mr`) + one-tap *"Call Back Saved Number"*.

---

## 📂 Project Structure

```
Voice-Shield/
├── .dockerignore
├── .env.example
├── .gitignore
├── .github/workflows/ci.yml        # Automated compile, notebook & unit/API CI
├── LICENSE
├── README.md
│
├── ml/                             # ML Pipeline (Phases 1–4)
│   ├── requirements.txt
│   ├── notebooks/
│   │   ├── 01_model_experimentation.ipynb
│   │   ├── 02_phase2_benchmark.ipynb
│   │   └── 03_phase4_distill_and_finetune.ipynb
│   ├── scripts/
│   │   ├── preprocess.py           # 16 kHz loading, Z-score, repeat/zero pad, sliding windows
│   │   ├── vad.py                  # Silero VAD v5/v6 ONNX wrapper
│   │   ├── inference.py            # Model-agnostic detector (MODEL_PRESETS: aasist-l, dhwani)
│   │   ├── download_model.py       # --model silero | aasist-l | campplus | dhwani | all
│   │   ├── evaluate.py             # Accuracy, Precision, Recall, F1, EER, latency
│   │   ├── benchmark.py            # Side-by-side compare + empirical --verify-class-order
│   │   ├── plot_scores.py          # Score-vs-time timelines + comparison charts
│   │   ├── prepare_dataset.py      # Dataset audit + ffmpeg/PSTN degradation
│   │   ├── speaker_verify.py       # CAM++ embedding-only voiceprint store & verifier
│   │   ├── scam_intent.py          # Multilingual scam/urgency engine + optional ASR
│   │   ├── fusion.py               # 3-signal risk card + escalation floors + splice jump
│   │   ├── analyze_pipeline.py     # Unified end-to-end CLI runner
│   │   └── quantize_onnx.py        # Dynamic INT8 quantization + drift check
│   ├── models/{pretrained,finetuned}/
│   ├── data/{real,fake,processed}/
│   └── evaluation/
│
├── backend/                        # Modular FastAPI Server (Phase 5)
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py                 # App factory
│   │   ├── core/{config.py,security.py}
│   │   ├── models/schemas.py
│   │   ├── services/{alert_store.py,challenge.py,runtime.py}
│   │   └── api/routes/{system.py,analysis.py,speakers.py,challenge.py}
│   └── tests/                      # 42 automated tests (VAD, API, Phase 2, 3, 4)
│
├── mobile/                         # Flutter 3.x MVP Scaffold (Phase 6)
│   ├── pubspec.yaml
│   ├── README.md
│   └── lib/{main.dart,utils/,models/,providers/,services/,widgets/,screens/}
│
├── docs/
│   ├── VOICE_SHIELD_CHEAT_SHEET.md
│   ├── architecture/SYSTEM_ARCHITECTURE.md
│   ├── api/API_REFERENCE.md
│   └── research/SIH_JUDGE_QA_AND_DEMO_GUIDE.md
│
└── scripts/
    ├── test_suite.ps1              # 89-check PowerShell + Python verification suite
    └── ws_test_client.py           # Live WebSocket PCM16 streaming test client
```

---

## 🚀 Quick Start

```powershell
# 1. Clone & enter repo
git clone https://github.com/swarupsonar2006-gif/Voice-Shield.git
cd Voice-Shield
git checkout develop

# 2. Configure environment (optional — defaults work with AASIST-L + Silero VAD)
Copy-Item .env.example .env

# 3. Install core dependencies & download lightweight models (~3 MB total)
pip install onnxruntime pydantic-settings fastapi uvicorn python-multipart librosa soundfile httpx
python ml/scripts/download_model.py --model silero     # 2.20 MB MIT
python ml/scripts/download_model.py --model aasist-l   # 0.73 MB MIT
# Optional:
python ml/scripts/download_model.py --model campplus   # ~27 MB speaker verification (needs sherpa-onnx)
python ml/scripts/download_model.py --model dhwani     # 1.26 GB Indic teacher (may need HF_TOKEN)

# 4. Run full verification suite
powershell.exe -ExecutionPolicy Bypass -File scripts/test_suite.ps1

# 5. Start the API
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open interactive API docs at `http://localhost:8000/docs`.

---

## 📊 Phase 2 Benchmark Results (Real Colab Run — 20 Real WhatsApp `.mp4`/`3gp4` vs. 25 Fake Clips)

> Measured via [02_phase2_benchmark.ipynb](ml/notebooks/02_phase2_benchmark.ipynb) on Google Colab CPU.  
> **Empirical `spoof_index` check (Cell 5):** **Dhwani confirmed `spoof_index=1`** (`matches_config=true`, separation margin `10.1244`). *(Note: Cell 6 ran with VAD disabled because `benchmark.py` previously did not forward `vad_model_path` — fixed now; `ml/data/fake/` also included 1 duplicate ElevenLabs file and 2 desktop TTS WAVs.)*

| Model | Size (MB) | Window | Accuracy | Precision | Recall | F1 | EER | EER Threshold | Latency/win |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dhwani** (`best_model.onnx`, VAD off) | `1204.26` | `48000` (3.0s) | `93.33%` | `100.00%` | `88.00%` | `93.62%` | `13.50%` | `0.0826` | `2010.0 ms` |
| **Dhwani FP32** (VAD on) | `1204.26` | `48000` (3.0s) | `93.18%` | `100.00%` | `88.00%` | `93.62%` | `13.89%` | `0.0826` | `2026.1 ms` |
| **Dhwani INT8** (`MatMul`+`Gemm`, VAD on) | **`339.11` (-71.8%)** | `48000` (3.0s) | **`93.18%`** | **`100.00%`** | **`88.00%`** | **`93.62%`** | **`13.89%`** | `0.0779` | **`1545.9 ms` (-23.7%)** |
| **AASIST-L** (`aasist-l.onnx`, VAD off) | `0.731` | `64600` (4.04s) | `51.11%` | `53.66%` | `88.00%` | `66.67%` | `64.50%` | `0.9152` | `393.4 ms` |

*Verified via [benchmark_20270102_085040.json](ml/evaluation/benchmark_20270102_085040.json): `dhwani.qint8.onnx` matches FP32 **identically** (`TP=22, FP=0, FN=3, TN=19`, `1` non-speech clip skipped by Silero VAD) while saving **865 MB** (`-71.84%`) and speeding up CPU inference by **23.7%** (`2026.1 → 1545.9 ms/win`, 2.03× on the 3s micro-benchmark). **`dhwani.qint8.onnx` is now the recommended production/demo model.***

![Phase 2 Model Comparison](ml/evaluation/benchmark_20270102_073342.png)

**Key Takeaway:**
- **Dhwani** nailed all 20 real WhatsApp recordings (`TP=22, FP=0, FN=3, TN=20`) — making it the clear **server / demo primary model** (and teacher for Phase 4 distillation).
- **AASIST-L** (`0.731 MB`) flagged 19/20 compressed real WhatsApp clips as fake (`TP=22, FP=19, FN=3, TN=1`), proving studio-trained raw-waveform models confuse heavy `3gp4` compression with spoofing until **fine-tuned on Indic + telephony data** (Phase 4). Do **not** flip `AASIST-L`'s `spoof_index` from `0` — the inverted apparent delta came from real-clip compression domain shift.

**Additional Local Smoke Checks:**
- **`silero_vad.onnx` (`2.20 MB`):** Silence `max_prob=0.039`, raw hiss `0.128`, 220 Hz tone filtered; `sample_silence_and_speech.wav` shifted timestamps by exact `+2.0s`.
- **Phase 3 end-to-end risk card:** `sample_tts_scam.wav` + mock bank-OTP transcript → **`98 / 100 (HIGH)`**.
- **Automated suite:** `95 / 95` checks passing (`41` Python tests passed, `1` skipped awaiting `onnx` package).

---

## 🗓️ Phase Status

- [x] **Phase 1** — `develop` branch, structure fixes, Silero VAD, API tests & green CI
- [x] **Phase 2 (Tooling)** — `AASIST-L` verified, model-agnostic presets, benchmark/plot/dataset scripts & Colab notebook *(manual clip collection + Colab EER run pending)*
- [x] **Phase 3** — `CAM++` speaker verifier, multilingual scam intent (`en`/`hi`/`mr`), risk fusion + splice detector
- [x] **Phase 4 (Tooling)** — INT8 quantization tool + Colab fine-tune/distill notebook *(manual GPU training pending)*
- [x] **Phase 5** — Modular FastAPI API, security, metadata-only SQLite alert store, liveness challenges, `Dockerfile`, WebSocket client
- [x] **Phase 6 (Code Scaffold)** — Complete Flutter 3.x UI/API/WS codebase *(needs Flutter SDK + Android device build)*
- [ ] **Phase 7 (Manual Finalization)** — Real dataset EER benchmark, phone testing, backup demo video, PR `develop` → `main`, tag `v1.0.0`

---

## 👥 Team & License

- **Swarup** — Project Lead, ML & Full-Stack Engineer
- Licensed under the **MIT License** — see [LICENSE](LICENSE).
