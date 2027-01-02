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

## 📊 Verified Local Smoke Results (Not Full Dataset EER)

- **`silero_vad.onnx` (`2.20 MB`):** Silence `max_prob=0.039`, raw hiss `0.128`, 220 Hz tone filtered; `sample_silence_and_speech.wav` shifted detected speech timestamps by exact `+2.0s`.
- **`aasist-l.onnx` (`0.731 MB`):** Caught `sample_tts_scam.wav` at `1.0` spoof probability (`~251–273 ms/win` CPU). Confirmed raw `[-1, 1]` input + `spoof_index=0` (Z-score flips predictions!).
- **Phase 3 end-to-end risk card:** `sample_tts_scam.wav` + mock bank-OTP transcript → **`98 / 100 (HIGH)`**.
- **Automated suite:** `89 / 89` checks passing (`41` Python tests passed, `1` skipped awaiting `onnx` package).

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
