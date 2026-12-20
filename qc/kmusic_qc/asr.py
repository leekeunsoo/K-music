"""가사 검사용 음성 인식 연동 인터페이스.

기존 K-MUSIC 가사 검사(Whisper large-v3 / large-v3-turbo, GPU, 문자오류율 게이트)를
이 검사기에 붙이기 위한 얇은 층. **이 모듈은 모델을 직접 내려받거나 실행하지 않는다.**
실행은 아래 백엔드 중 하나가 맡는다.

1. JsonTranscriptBackend  — 기존 검사기가 만든 받아쓰기 JSON 을 읽기만 함 (GPU 쪽에서 미리 실행).
                             CPU 검사기와 GPU 인식을 분리하는 기본 경로.
2. TransformersWhisperBackend — transformers 파이프라인으로 openai/whisper-large-v3(-turbo) 실행.
                             모델이 로컬 캐시에 있을 때만 (local_files_only=True). 새 다운로드 안 함.
3. FasterWhisperBackend   — faster-whisper (CTranslate2) 모델 경로/이름.

받아쓰기 JSON 형식 (기존 검사기가 이 모양으로 내보내면 됨):
{
  "model": "openai/whisper-large-v3",
  "language": "ko",
  "audio": "K04_vocals.wav",             # 선택
  "segments": [
    {"start": 12.3, "end": 15.8, "text": "바람도 나를 비켜 가고",
     "words": [{"start": 12.3, "end": 12.9, "word": "바람도"}, ...]}   # words 는 선택
  ]
}
"text" 하나만 있는 JSON({"text": "..."})도 받는다 (시각 없음 → 음절 밀도는 계산 안 함).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

HANGUL = re.compile(r"[\uac00-\ud7a3]")


@dataclass
class Segment:
    start: float | None
    end: float | None
    text: str
    words: list[tuple[float, float, str]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "text": self.text, "words": self.words}


class ASRBackend(Protocol):
    name: str

    def transcribe(self, audio: np.ndarray, sr: int) -> list[Segment]:
        ...


class JsonTranscriptBackend:
    """이미 만들어진 받아쓰기 JSON 을 읽는다. 오디오는 쓰지 않는다."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.name = f"json:{self.path.name}"

    def transcribe(self, audio=None, sr=None) -> list[Segment]:
        d = json.loads(self.path.read_text(encoding="utf-8"))
        if "model" in d:
            self.name = f"json:{self.path.name} ({d['model']})"
        segs = d.get("segments")
        if not segs:
            return [Segment(None, None, d.get("text", ""))]
        out = []
        for s in segs:
            words = []
            for w in s.get("words") or []:
                if isinstance(w, dict):
                    words.append((w.get("start"), w.get("end"), w.get("word", "")))
                else:
                    words.append(tuple(w))
            out.append(Segment(s.get("start"), s.get("end"), s.get("text", "").strip(), words))
        return out


class TransformersWhisperBackend:
    """transformers 로 Whisper large-v3 계열 실행. 로컬 캐시 모델만 사용 (새 다운로드 금지)."""

    def __init__(self, model: str = "openai/whisper-large-v3", device: str | int | None = None,
                 chunk_length_s: float = 30.0, batch_size: int = 8):
        self.model, self.device = model, device
        self.chunk_length_s, self.batch_size = chunk_length_s, batch_size
        self.name = f"transformers:{model}"

    def transcribe(self, audio: np.ndarray, sr: int) -> list[Segment]:
        import librosa
        from transformers import pipeline  # 설치돼 있어야 함
        y = librosa.resample(audio, orig_sr=sr, target_sr=16000) if sr != 16000 else audio
        pipe = pipeline("automatic-speech-recognition", model=self.model, device=self.device,
                        chunk_length_s=self.chunk_length_s, batch_size=self.batch_size,
                        model_kwargs={"local_files_only": True})
        r = pipe({"raw": y.astype(np.float32), "sampling_rate": 16000}, return_timestamps=True,
                 generate_kwargs={"language": "korean", "task": "transcribe"})
        chunks = r.get("chunks") or [{"timestamp": (None, None), "text": r.get("text", "")}]
        return [Segment(c["timestamp"][0], c["timestamp"][1], c["text"].strip()) for c in chunks]


class FasterWhisperBackend:
    def __init__(self, model: str = "large-v3", device: str = "cpu", compute_type: str = "int8"):
        self.model, self.device, self.compute_type = model, device, compute_type
        self.name = f"faster-whisper:{model}"

    def transcribe(self, audio: np.ndarray, sr: int) -> list[Segment]:
        import librosa
        from faster_whisper import WhisperModel
        y = librosa.resample(audio, orig_sr=sr, target_sr=16000) if sr != 16000 else audio
        m = WhisperModel(self.model, device=self.device, compute_type=self.compute_type)
        segs, _ = m.transcribe(y.astype(np.float32), language="ko", word_timestamps=True,
                               condition_on_previous_text=False)
        return [Segment(s.start, s.end, s.text.strip(), [(w.start, w.end, w.word) for w in (s.words or [])])
                for s in segs]


def make_backend(spec: str | None, json_path: str | None = None) -> ASRBackend | None:
    """CLI 문자열에서 백엔드 생성.
    --asr-json PATH                         → JsonTranscriptBackend
    --asr-model transformers:openai/whisper-large-v3
    --asr-model faster-whisper:large-v3  (또는 접두어 없이 → faster-whisper)
    """
    if json_path:
        return JsonTranscriptBackend(json_path)
    if not spec:
        return None
    if spec.startswith("transformers:"):
        return TransformersWhisperBackend(spec.split(":", 1)[1])
    if spec.startswith("faster-whisper:"):
        return FasterWhisperBackend(spec.split(":", 1)[1])
    return FasterWhisperBackend(spec)


# ---------- 문자오류율 (기존 가사 게이트와 같은 지표) ----------

def hangul_only(s: str) -> str:
    return "".join(HANGUL.findall(s))


def cer(reference: str, hypothesis: str) -> float:
    """한글 음절 기준 문자오류율 = 편집거리 / 기준 길이. 공백·문장부호·괄호 표기는 무시."""
    r, h = hangul_only(reference), hangul_only(hypothesis)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hc in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1] / len(r)
