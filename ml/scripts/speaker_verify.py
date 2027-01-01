"""
Voice Shield — Signal B: Trusted-Caller Speaker Verification (CAM++ / sherpa-onnx)

Privacy-first design:
  - Enrolls contacts as L2-normalized embedding vectors ONLY (JSON store).
  - Raw reference audio is NEVER written to the voiceprint store.
  - Compares incoming caller voiceprint via cosine similarity.
  - Lower similarity -> higher impersonation risk score in [0.0, 1.0].

Model download:
  python ml/scripts/download_model.py --model campplus
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import SAMPLE_RATE, load_audio


DEFAULT_SPEAKER_MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "pretrained"
    / "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
)
DEFAULT_STORE_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "processed" / "voiceprints.json"
)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 vector (zeros stay zeros)."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32)


def cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Compute cosine similarity in [-1.0, 1.0], returning 0.0 for zero vectors."""
    a = l2_normalize(emb1)
    b = l2_normalize(emb2)
    if float(np.linalg.norm(a)) == 0.0 or float(np.linalg.norm(b)) == 0.0:
        return 0.0
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def similarity_to_risk(similarity: float, match_threshold: float = 0.50) -> float:
    """
    Convert speaker cosine similarity into an impersonation risk score in [0.0, 1.0].
      - similarity >= 0.85 -> 0.0 (strong voice match)
      - similarity == match_threshold -> ~0.50 (borderline)
      - similarity <= 0.15 -> 1.0 (clearly different speaker)
    """
    low = 0.15
    high = max(match_threshold + 0.30, 0.85)
    sim = float(similarity)
    if sim >= high:
        return 0.0
    if sim <= low:
        return 1.0
    # Piecewise linear through (low -> 1.0), (match_threshold -> 0.5), (high -> 0.0)
    if sim >= match_threshold:
        return 0.5 * (high - sim) / max(high - match_threshold, 1e-6)
    return 0.5 + 0.5 * (match_threshold - sim) / max(match_threshold - low, 1e-6)


class VoiceprintStore:
    """Embedding-only JSON store for trusted family/contact voiceprints."""

    def __init__(self, store_path: Union[str, Path] = DEFAULT_STORE_PATH):
        self.store_path = Path(store_path)
        self._records: Dict[str, Dict[str, Any]] = {}
        if self.store_path.exists():
            self.load()

    def load(self) -> None:
        with open(self.store_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self._records = raw if isinstance(raw, dict) else {}

    def save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.store_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._records, f, indent=2)
        tmp.replace(self.store_path)

    def set(self, contact_id: str, embedding: np.ndarray, label: Optional[str] = None) -> Dict[str, Any]:
        cid = contact_id.strip()
        if not cid:
            raise ValueError("contact_id must be non-empty")
        vec = l2_normalize(embedding)
        record = {
            "contact_id": cid,
            "label": (label or cid).strip(),
            "embedding_dim": int(vec.size),
            "embedding": [round(float(x), 6) for x in vec],
        }
        self._records[cid] = record
        self.save()
        return {"contact_id": cid, "label": record["label"], "embedding_dim": record["embedding_dim"]}

    def get(self, contact_id: str) -> Optional[Dict[str, Any]]:
        return self._records.get(contact_id)

    def delete(self, contact_id: str) -> bool:
        if contact_id not in self._records:
            return False
        del self._records[contact_id]
        self.save()
        return True

    def list_contacts(self) -> List[Dict[str, Any]]:
        return [
            {
                "contact_id": r["contact_id"],
                "label": r.get("label", r["contact_id"]),
                "embedding_dim": r["embedding_dim"],
            }
            for r in self._records.values()
        ]


class _SherpaCampPlusExtractor:
    """Thin wrapper over sherpa-onnx SpeakerEmbeddingExtractor."""

    def __init__(self, model_path: Path, num_threads: int = 2):
        import sherpa_onnx

        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model_path),
            num_threads=num_threads,
            provider="cpu",
        )
        if not config.validate():
            raise RuntimeError(f"Invalid sherpa-onnx speaker model config: {model_path}")
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    def extract(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        stream = self._extractor.create_stream()
        stream.accept_waveform(sample_rate, np.asarray(audio, dtype=np.float32).reshape(-1))
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            raise ValueError("Audio clip too short to extract a speaker embedding.")
        return np.asarray(self._extractor.compute(stream), dtype=np.float32)


class SpeakerVerifier:
    """Enroll, verify, and identify trusted callers using embeddings only."""

    def __init__(
        self,
        model_path: Union[str, Path] = DEFAULT_SPEAKER_MODEL_PATH,
        store: Optional[VoiceprintStore] = None,
        store_path: Union[str, Path] = DEFAULT_STORE_PATH,
        match_threshold: float = 0.50,
        extractor: Optional[Any] = None,
        num_threads: int = 2,
    ):
        if not -1.0 <= match_threshold <= 1.0:
            raise ValueError(f"match_threshold must be in [-1.0, 1.0] (got {match_threshold})")

        self.model_path = Path(model_path)
        self.match_threshold = float(match_threshold)
        self.store = store if store is not None else VoiceprintStore(store_path)
        self.extractor = extractor
        self.available = extractor is not None
        self.unavailable_reason: Optional[str] = None

        if self.extractor is None:
            if not self.model_path.exists():
                self.unavailable_reason = (
                    f"CAM++ model not found at {self.model_path}. "
                    "Download via: python ml/scripts/download_model.py --model campplus"
                )
            else:
                try:
                    self.extractor = _SherpaCampPlusExtractor(self.model_path, num_threads=num_threads)
                    self.available = True
                except ImportError:
                    self.unavailable_reason = (
                        "sherpa-onnx is not installed. Install via: pip install sherpa-onnx"
                    )
                except Exception as e:
                    self.unavailable_reason = f"Failed to load CAM++ model: {e}"

    def _load_waveform(self, audio_or_path: Union[str, Path, np.ndarray]) -> np.ndarray:
        if isinstance(audio_or_path, (str, Path)):
            return load_audio(str(audio_or_path), sr=SAMPLE_RATE)
        return np.asarray(audio_or_path, dtype=np.float32).reshape(-1)

    def extract_embedding(self, audio_or_path: Union[str, Path, np.ndarray]) -> np.ndarray:
        if not self.available or self.extractor is None:
            raise RuntimeError(self.unavailable_reason or "Speaker extractor unavailable.")
        audio = self._load_waveform(audio_or_path)
        return l2_normalize(self.extractor.extract(audio, SAMPLE_RATE))

    def enroll(
        self,
        contact_id: str,
        audio_or_path: Union[str, Path, np.ndarray],
        label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Extract and store ONLY the normalized voiceprint embedding (no raw audio)."""
        if not self.available:
            return {"status": "unavailable", "reason": self.unavailable_reason}
        emb = self.extract_embedding(audio_or_path)
        meta = self.store.set(contact_id, emb, label=label)
        return {"status": "enrolled", **meta}

    def verify(
        self,
        contact_id: str,
        audio_or_path: Union[str, Path, np.ndarray],
    ) -> Dict[str, Any]:
        """Verify incoming audio against a specific enrolled contact."""
        if not self.available:
            return {"status": "unavailable", "reason": self.unavailable_reason}
        record = self.store.get(contact_id)
        if record is None:
            return {"status": "contact_not_found", "contact_id": contact_id}

        probe_emb = self.extract_embedding(audio_or_path)
        ref_emb = np.asarray(record["embedding"], dtype=np.float32)
        sim = cosine_similarity(probe_emb, ref_emb)
        risk = similarity_to_risk(sim, self.match_threshold)
        return {
            "status": "verified",
            "contact_id": record["contact_id"],
            "label": record.get("label", record["contact_id"]),
            "matched": bool(sim >= self.match_threshold),
            "similarity": round(sim, 4),
            "threshold": self.match_threshold,
            "risk_score": round(risk, 4),
        }

    def identify(self, audio_or_path: Union[str, Path, np.ndarray]) -> Dict[str, Any]:
        """Find the closest enrolled trusted contact for incoming audio."""
        if not self.available:
            return {"status": "unavailable", "reason": self.unavailable_reason}
        contacts = self.store.list_contacts()
        if not contacts:
            return {"status": "no_contacts_enrolled"}

        probe_emb = self.extract_embedding(audio_or_path)
        best: Optional[Tuple[float, Dict[str, Any]]] = None
        for meta in contacts:
            rec = self.store.get(meta["contact_id"])
            if rec is None:
                continue
            sim = cosine_similarity(probe_emb, np.asarray(rec["embedding"], dtype=np.float32))
            if best is None or sim > best[0]:
                best = (sim, rec)

        assert best is not None
        best_sim, best_rec = best
        risk = similarity_to_risk(best_sim, self.match_threshold)
        return {
            "status": "identified",
            "contact_id": best_rec["contact_id"],
            "label": best_rec.get("label", best_rec["contact_id"]),
            "matched": bool(best_sim >= self.match_threshold),
            "similarity": round(best_sim, 4),
            "threshold": self.match_threshold,
            "risk_score": round(risk, 4),
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Voice Shield CAM++ speaker verification")
    parser.add_argument("--model", default=str(DEFAULT_SPEAKER_MODEL_PATH))
    parser.add_argument("--store", default=str(DEFAULT_STORE_PATH))
    parser.add_argument("--threshold", type=float, default=0.50)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_enroll = sub.add_parser("enroll", help="Enroll a trusted contact voiceprint")
    p_enroll.add_argument("contact_id")
    p_enroll.add_argument("audio_path")
    p_enroll.add_argument("--label", default=None)

    p_verify = sub.add_parser("verify", help="Verify audio against an enrolled contact")
    p_verify.add_argument("contact_id")
    p_verify.add_argument("audio_path")

    p_id = sub.add_parser("identify", help="Match audio against all enrolled contacts")
    p_id.add_argument("audio_path")

    sub.add_parser("list", help="List enrolled contacts")

    args = parser.parse_args()
    verifier = SpeakerVerifier(model_path=args.model, store_path=args.store, match_threshold=args.threshold)

    if args.cmd == "list":
        print(json.dumps(verifier.store.list_contacts(), indent=2))
    elif args.cmd == "enroll":
        print(json.dumps(verifier.enroll(args.contact_id, args.audio_path, label=args.label), indent=2))
    elif args.cmd == "verify":
        print(json.dumps(verifier.verify(args.contact_id, args.audio_path), indent=2))
    elif args.cmd == "identify":
        print(json.dumps(verifier.identify(args.audio_path), indent=2))
