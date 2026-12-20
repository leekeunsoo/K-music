"""음원 읽기, 분리 음원 준비, 공통 신호 처리 도구."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import librosa

ANALYSIS_SR = 44100  # 스펙트럼 검사용 공통 표본율


@dataclass
class Audio:
    path: Path
    y: np.ndarray  # (channels, samples) float32, 원래 표본율
    sr: int

    @property
    def mono(self) -> np.ndarray:
        return self.y.mean(axis=0)

    @property
    def duration(self) -> float:
        return self.y.shape[1] / self.sr

    def resampled_mono(self, sr: int = ANALYSIS_SR) -> np.ndarray:
        m = self.mono
        return m if sr == self.sr else librosa.resample(m, orig_sr=self.sr, target_sr=sr)

    def resampled(self, sr: int = ANALYSIS_SR) -> np.ndarray:
        if sr == self.sr:
            return self.y
        return librosa.resample(self.y, orig_sr=self.sr, target_sr=sr)


def load(path: str | Path) -> Audio:
    """원래 표본율·채널을 유지해 읽는다. 원본 파일은 읽기만 한다."""
    path = Path(path)
    y, sr = librosa.load(str(path), sr=None, mono=False)
    if y.ndim == 1:
        y = y[None, :]
    return Audio(path=path, y=y.astype(np.float32), sr=int(sr))


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def separate(path: str | Path, out_dir: str | Path, model: str = "UVR-MDX-NET-Inst_HQ_3.onnx",
             model_dir: str | Path | None = None) -> tuple[Path, Path]:
    """audio-separator(CPU)로 보컬·반주 분리. 같은 출력이 있으면 재사용.

    반환: (보컬 경로, 반주 경로)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(path).stem
    tag = Path(model).stem
    voc = out_dir / f"{stem}_(Vocals)_{tag}.wav"
    ins = out_dir / f"{stem}_(Instrumental)_{tag}.wav"
    if voc.exists() and ins.exists():
        return voc, ins
    exe = shutil.which("audio-separator")
    if exe is None:
        raise RuntimeError("audio-separator 가 설치되지 않았습니다 (pip install 'audio-separator[cpu]').")
    cmd = [exe, str(path), "-m", model, "--output_format", "WAV", "--output_dir", str(out_dir)]
    if model_dir:
        cmd += ["--model_file_dir", str(model_dir)]
    subprocess.run(cmd, check=True, capture_output=True)
    if not (voc.exists() and ins.exists()):
        raise RuntimeError(f"분리 결과 파일을 찾지 못했습니다: {out_dir}")
    return voc, ins


# ---------- 공통 도구 ----------

def db(x: np.ndarray | float, floor: float = 1e-10) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(x, floor))


def frame_rms_db(y: np.ndarray, frame: int, hop: int) -> np.ndarray:
    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop, center=True)[0]
    return 20.0 * np.log10(np.maximum(rms, 1e-8))


def band_power_db(S_pow: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    idx = (freqs >= lo) & (freqs < hi)
    return db(S_pow[idx].sum(axis=0))


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """참(True)이 연속된 구간 [시작, 끝) 목록."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(np.int8))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def merge_segments(times: list[tuple[float, float]], gap: float = 0.5,
                   min_len: float = 0.0) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for s, e in sorted(times):
        if out and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(round(s, 2), round(e, 2)) for s, e in out if e - s >= min_len]


def vocal_activity(vocal_mono: np.ndarray, sr: int, hop: int, rel_db: float = -30.0,
                   frame: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """보컬 활동 프레임. 보컬 상위 5% 음량에서 rel_db 이내면 활동으로 본다."""
    lv = frame_rms_db(vocal_mono, frame, hop)
    ref = np.percentile(lv, 95)
    return lv > ref + rel_db, lv - ref


PITCH_SR = 16000
PITCH_HOP = 320  # 20ms
_pitch_cache: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def vocal_pitch(a: Audio, fmin: float = 65.0, fmax: float = 1000.0):
    """pYIN 보컬 음높이. 반환 (times, f0[Hz, 무성은 nan], voiced_prob). 결과는 캐시."""
    key = (str(a.path), a.y.shape, fmin, fmax)
    if key not in _pitch_cache:
        y = a.resampled_mono(PITCH_SR)
        f0, vflag, vprob = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=PITCH_SR,
                                        frame_length=1024, hop_length=PITCH_HOP)
        f0 = np.where(vflag, f0, np.nan)
        t = librosa.frames_to_time(np.arange(len(f0)), sr=PITCH_SR, hop_length=PITCH_HOP)
        _pitch_cache[key] = (t, f0, vprob)
    return _pitch_cache[key]
