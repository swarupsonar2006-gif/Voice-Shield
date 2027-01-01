# 🛡️ Voice Shield

### AI-Powered Real-Time Detection and Prevention of Voice Cloning Impersonation Attacks

> **SIH26104** — Smart India Hackathon Problem Statement

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Flutter](https://img.shields.io/badge/Flutter-3.x-02569B.svg)](https://flutter.dev/)

---

## 🎯 Problem Statement

With the rapid advancement of AI-powered voice synthesis and cloning technologies, malicious actors can now replicate anyone's voice with just a few seconds of sample audio. This creates critical threats:

- **Financial fraud** — Impersonating bank customers or executives for unauthorized transactions
- **Identity theft** — Bypassing voice-based authentication systems
- **Social engineering** — Scam calls impersonating family members demanding urgent money
- **Misinformation** — Creating fake audio of public figures

**Voice Shield** detects synthetic/cloned voices in real-time during phone calls and audio streams, alerting users before they fall victim to impersonation attacks.

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────┐
│                  MOBILE APP (Flutter)            │
│  ┌───────────┐  ┌──────────┐  ┌──────────────┐  │
│  │ Call       │  │ Audio    │  │ Alert &      │  │
│  │ Monitor   │  │ Recorder │  │ Dashboard    │  │
│  └─────┬─────┘  └────┬─────┘  └──────────────┘  │
│        │              │                          │
│        ▼              ▼                          │
│  ┌─────────────────────────┐                     │
│  │  On-Device ONNX Engine  │ ← Lightweight       │
│  │  (Edge Inference)       │   inference          │
│  └─────────┬───────────────┘                     │
│            │                                     │
│            ▼ (if confidence < threshold)         │
└────────────┼─────────────────────────────────────┘
             │ WebSocket / REST
             ▼
┌─────────────────────────────────────────────────┐
│            BACKEND API (FastAPI)                 │
│  ┌──────────┐  ┌───────────┐  ┌──────────────┐  │
│  │ Deep     │  │ Speaker   │  │ Scam Text    │  │
│  │ Analysis │  │ Verify    │  │ Detection    │  │
│  └──────────┘  └───────────┘  └──────────────┘  │
│                                                  │
│  Models: Dhwani / AASIST / RawNet2 / wav2vec2    │
└─────────────────────────────────────────────────┘
```

---

## 📂 Project Structure

```
Voice-Shield/
├── .env.example              # Environment variables template
├── .gitignore                # Git ignore rules
├── .github/workflows/        # CI/CD workflows (planned)
├── LICENSE                   # MIT License
├── README.md                 # Project overview & setup guide
│
├── mobile/                   # Flutter mobile application (scaffolded; not initialized yet)
│   ├── lib/
│   │   ├── models/           # Data models
│   │   ├── providers/        # State management
│   │   ├── screens/          # UI screens
│   │   ├── services/         # Audio capture, API, ONNX runtime
│   │   ├── utils/            # Helper functions
│   │   └── widgets/          # Reusable UI components
│   └── assets/               # Audio samples & images
│
├── backend/                  # FastAPI backend server
│   ├── requirements.txt      # Backend dependencies
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py           # FastAPI entry point (REST + WebSocket)
│   │   ├── api/routes/       # API route modules
│   │   ├── core/config.py    # Settings loaded from env / repo .env
│   │   ├── models/           # Pydantic schemas & DB models
│   │   ├── services/         # Business logic
│   │   └── utils/            # Audio processing utilities
│   └── tests/                # Backend API tests
│
├── ml/                       # Machine Learning pipeline
│   ├── requirements.txt      # ML dependencies
│   ├── notebooks/
│   │   └── 01_model_experimentation.ipynb  # Colab experimentation notebook
│   ├── models/
│   │   ├── pretrained/       # Pretrained ONNX models (gitignored)
│   │   └── finetuned/        # Fine-tuned models (gitignored)
│   ├── data/                 # Dataset (real/fake/processed; gitignored)
│   ├── scripts/              # Download, preprocess, inference & eval scripts
│   └── evaluation/           # Benchmark results
│
├── docs/                     # Documentation
│   ├── VOICE_SHIELD_CHEAT_SHEET.md  # Architecture & code learning guide
│   ├── architecture/         # System design docs
│   ├── api/                  # API documentation
│   └── research/             # Research papers & notes
│
└── scripts/
    └── test_suite.ps1        # Repository structure & math verification suite
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Flutter 3.x
- ONNX Runtime
- (Optional) CUDA-capable GPU for model training

### Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/swarupsonar2006-gif/Voice-Shield.git
cd Voice-Shield

# 2. Configure environment variables
cp .env.example .env  # PowerShell: Copy-Item .env.example .env

# 3. Set up ML environment & download model
cd ml
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_model.py --model silero  # ~2 MB MIT Silero VAD gatekeeper
python scripts/download_model.py --model dhwani  # ~1.26 GB Dhwani model (requires HF access/token if gated)

# 4. Set up Backend
cd ../backend
pip install -r requirements.txt
uvicorn app.main:app --reload

# 5. Set up Mobile App (once Flutter project is initialized in mobile/)
cd ../mobile
flutter pub get
flutter run
```

---

## 🧠 Core Detection Pipeline

1. **Audio Capture** — Continuous mic/call/shared audio stream (16 kHz mono PCM)
2. **Silence Gating (Silero VAD)** — Drops silence, dial tones, and non-speech before deepfake inference
3. **Preprocessing** — 3-second sliding window (1s hop), Z-score normalization on active speech
4. **Edge Detection** — Lightweight on-device screening model (e.g., AASIST-L / distilled student)
5. **Deep Analysis** — Server-side heavy model (Dhwani) for uncertain cases
6. **Speaker Verification** — Compare against known voice embeddings
7. **Alert System** — Real-time notification with confidence scores

---

## 📊 Models Used

| Model | Purpose | Format |
|-------|---------|--------|
| Dhwani (`ayush2635/Dhwani-Multilingual-Deepfake-Audio-Detection-Model`) | Primary fake/real classifier | ONNX |
| AASIST | Anti-spoofing detection | PyTorch → ONNX |
| ECAPA-TDNN | Speaker verification embeddings | ONNX |
| Custom CNN | Scam pattern detection | TFLite |

---

## 🗓️ Roadmap

- [x] Project structure & GitHub setup
- [ ] **Phase 1** — ML Pipeline & Baseline Benchmark (In Progress)
- [ ] **Phase 2** — Backend API & Real-Time Streaming Hardening
- [ ] **Phase 3** — Mobile App MVP
- [ ] **Phase 4** — Integration, Speaker Verification & Scam-Intent Fusion
- [ ] **Phase 5** — Testing, Polish & Deployment

---

## 👥 Team

- **Swarup** — Project Lead, ML Engineer

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- Smart India Hackathon (SIH) for the problem statement
- Hugging Face community for pretrained models
- ASVspoof challenge organizers for datasets
