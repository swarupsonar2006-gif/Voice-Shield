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
voice-shield/
├── mobile/                 # Flutter mobile application
│   ├── lib/
│   │   ├── main.dart       # App entry point
│   │   ├── screens/        # UI screens
│   │   ├── services/       # Audio capture, API, ONNX runtime
│   │   ├── providers/      # State management
│   │   ├── models/         # Data models
│   │   ├── widgets/        # Reusable UI components
│   │   └── utils/          # Helper functions
│   └── assets/             # Audio samples, images
│
├── backend/                # FastAPI backend server
│   ├── app/
│   │   ├── main.py         # FastAPI entry point
│   │   ├── api/routes/     # API endpoints
│   │   ├── core/           # Config, security, dependencies
│   │   ├── services/       # Business logic
│   │   ├── models/         # Pydantic schemas & DB models
│   │   └── utils/          # Audio processing utilities
│   └── tests/              # API tests
│
├── ml/                     # Machine Learning pipeline
│   ├── notebooks/          # Jupyter/Colab experiments
│   ├── models/             # Pretrained & fine-tuned models
│   ├── data/               # Dataset (real/fake/processed)
│   ├── scripts/            # Training & evaluation scripts
│   └── evaluation/         # Benchmark results
│
├── docs/                   # Documentation
│   ├── architecture/       # System design docs
│   ├── api/                # API documentation
│   └── research/           # Research papers & notes
│
└── scripts/                # Dev & deployment scripts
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
git clone https://github.com/yourusername/voice-shield.git
cd voice-shield

# 2. Set up ML environment
cd ml
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Set up Backend
cd ../backend
pip install -r requirements.txt
uvicorn app.main:app --reload

# 4. Set up Mobile App
cd ../mobile
flutter pub get
flutter run
```

---

## 🧠 Core Detection Pipeline

1. **Audio Capture** — Continuous mic/call audio stream
2. **Preprocessing** — 3-second sliding window, 16kHz resampling, normalization
3. **Edge Detection** — On-device ONNX model for fast initial screening
4. **Deep Analysis** — Server-side ensemble model for uncertain cases
5. **Speaker Verification** — Compare against known voice embeddings
6. **Alert System** — Real-time notification with confidence scores

---

## 📊 Models Used

| Model | Purpose | Format |
|-------|---------|--------|
| Dhwani (deepfake-detect) | Primary fake/real classifier | ONNX |
| AASIST | Anti-spoofing detection | PyTorch → ONNX |
| ECAPA-TDNN | Speaker verification embeddings | ONNX |
| Custom CNN | Scam pattern detection | TFLite |

---

## 🗓️ Roadmap

- [x] Project structure & planning
- [ ] **Phase 1** — ML Pipeline (Nov–Dec 2025)
- [ ] **Phase 2** — Backend API (Jan–Feb 2026)
- [ ] **Phase 3** — Mobile App MVP (Mar–May 2026)
- [ ] **Phase 4** — Integration & Testing (Jun–Aug 2026)
- [ ] **Phase 5** — Polish & Deploy (Sep–Dec 2026)

---

## 👥 Team

- **Your Name** — Project Lead, ML Engineer

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- Smart India Hackathon (SIH) for the problem statement
- Hugging Face community for pretrained models
- ASVspoof challenge organizers for datasets
