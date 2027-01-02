# Voice Shield — SIH Judge Q&A, QA Matrix & Demo Guide

## 1. Quick Judge Q&A

- **Q: How is Voice Shield different from a single Hugging Face deepfake detector?**
  - *A:* Most detectors only print one black-box `"Fake %"` and fail against real-human scammers ("digital arrest"/OTP), spliced clips, and new TTS codecs. Voice Shield fuses **3 signals** (deepfake artifacts + trusted-caller CAM++ voiceprint + Hindi/Marathi/English scam intent) with **anti-bypass escalation floors**, **splice-jump detection**, and a **prevention layer** (live random anti-AI liveness challenges + one-tap callback).
- **Q: Can you really run a 1.26 GB model (Dhwani) on a budget phone?**
  - *A:* No — and that's why we measured! `Dhwani` (`1.26 GB`) is our heavy server/Colab teacher model, while **`AASIST-L` (`0.731 MB`, MIT)** + **`Silero VAD` (`2.20 MB`, MIT)** run in `<3 MB` combined. Phase 4 adds ONNX INT8 quantization and Dhwani-to-student distillation targeting Marathi & telephony compression.
- **Q: What about Android blocking call-recording apps?**
  - *A:* Android 10+ restricts normal apps from reading downlink cellular call audio. Rather than faking background SIM interception, our MVP uses two OS-compliant paths: **Share-to-Scan** (WhatsApp/Telegram voice notes & call recordings) and **manual Speakerphone / Mic Shield Mode** with live WebSocket scoring.
- **Q: How do you protect user privacy?**
  - *A:* Audio uploads are deleted immediately after inference (`finally: os.unlink`), speaker enrollment saves **embedding vectors only**, and SQLite alert history stores **metadata only** (scores, flags, basenames).
- **Q: What caught your biggest real-world bug?**
  - *A:* Testing `aasist-l.onnx` directly revealed it takes **64,600 raw `[-1, 1]` samples**, **repeat-padding**, and **`spoof_index=0`** — Z-score normalization silently inverted its output from `99.99% fake` to `99.99% real`. We built `MODEL_PRESETS` and `benchmark.py --verify-class-order` to eliminate silent preprocessing bugs.

## 2. Real-World QA Matrix (Run After Collecting Clips)

| # | Test Case | Expected Result | Pass? |
|---|---|---|:---:|
| 1 | Pure silence (5s) | `status="no_speech"`, skipped by Silero VAD, `0` false alarms | [ ] |
| 2 | Low background hiss / traffic | Low VAD speech ratio or low spoof risk | [ ] |
| 3 | Real voice (English / Hindi / Marathi, quiet) | `risk_level="LOW"` | [ ] |
| 4 | Real voice + WhatsApp Opus / PSTN degraded | Check EER degradation vs. clean audio | [ ] |
| 5 | Cloned voice (ElevenLabs / XTTS / Bark) | `spoof` triggered, `risk_level="HIGH"` | [ ] |
| 6 | **Real human** reading OTP / digital-arrest script | `scam_intent` triggers `high_scam_intent_floor` → `HIGH` | [ ] |
| 7 | Spliced clip (4s real + 4s fake) | `splice_detected=true` with timestamp near boundary | [ ] |
| 8 | Enrolled contact vs. impostor (CAM++) | Match on enrolled voice, mismatch alert on impostor | [ ] |
| 9 | Benign urgent line (*"finish homework urgently"*) | `scam_intent.score == 0.0` (no false positive) | [ ] |
| 10 | Live `GET /challenge?lang=hi` & `mr` | Unpredictable reversed-digit / personal prompt | [ ] |

## 3. Free Public Datasets (No Paid APIs)
- **ASVspoof 2019 LA** / **ASVspoof 5** — standard TTS & voice-conversion anti-spoofing benchmarks
- **In-the-Wild** — real internet/media deepfakes
- **CodecFake / CodecFake+** — neural-codec synthesis fakes
- **Mozilla Common Voice (Indic)** — real Hindi, Marathi, Tamil, Telugu speech
- **MUSAN + RIR** — noise and room-impulse augmentation for telephony robustness

## 4. Backup Hackathon Demo Script (2 Minutes)
1. Start backend (`uvicorn app.main:app --host 0.0.0.0 --port 8000`) and verify `/health`.
2. Scan `sample_tts_scam.wav` with bank-OTP transcript → show **`98/100 HIGH` explainable risk card** + timeline bar.
3. Run `scripts/ws_test_client.py` on `sample_silence_and_speech.wav` → show live sliding-window output.
4. Call `GET /challenge?lang=mr` & `en` → demonstrate the **Prevention** flow.
5. Keep a pre-recorded screen video ready in case venue Wi-Fi drops.
