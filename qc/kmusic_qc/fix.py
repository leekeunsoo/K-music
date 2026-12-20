"""음향 보정기 (CPU). 'K04-보정' 작업(k04_abc_process.py, k04_abc_loudness.py)을 곡에 상관없이 쓰도록 옮긴 것.

만드는 파일 3개 (모두 같은 통합 음량으로 맞춤, 리미터·압축 없음):
- A: 원본, 음량만 맞춤
- B: A + 고정 고역 배음 동적 노치 (원본 믹스에 직접 처리)
- C: B + 반주 1~4kHz 감쇠 + 보컬 명료도 보강 (분리 음원으로 '바꿀 양'만 더함, 재합성 아님)

B 조건: 기본음 base 의 정수배 주파수 ±1칸에서, 주변 중앙값보다 trigger_db 이상 높고
min_hold_s 이상 음정이 고정일 때만 깎는다. 비브라토로 흔들리는 목소리는 조건을 통과하지 못한다.
원본 파일은 읽기만 한다.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import librosa
import pyloudnorm as pyln
import soundfile as sf
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import istft, stft

from .audio import ANALYSIS_SR, load, separate
from .checks.tonal_noise import harmonic_base, stationary_tones


@dataclass
class FixParams:
    tone_base_hz: float | None = None  # None 이면 검사기로 자동 추정
    harmonics: tuple[int, int] = (3, 15)  # base 의 몇 배부터 몇 배까지
    n_fft: int = 4096
    hop: int = 1024
    neighborhood_bins: int = 31  # 주변 중앙값 폭 (48kHz/4096 에서 약 360Hz)
    trigger_db: float = 12.0  # 주변보다 이만큼 높으면 후보
    keep_db: float = 6.0  # 주변보다 이만큼 높은 수준까지만 깎음
    max_cut_db: float = 12.0
    min_hold_frames: int = 5  # 48kHz/hop1024 에서 약 107ms
    inst_cut_db: float = 2.5  # C: 반주 감쇠 (종 모양)
    inst_center_hz: float = 2000.0
    inst_width_oct: float = 0.7
    vocal_boost_db: float = 1.5  # C: 보컬 명료도
    vocal_center_hz: float = 3200.0
    vocal_width_oct: float = 0.5
    target_lufs: float = -14.0
    mp3_bitrate: str = "320k"


@dataclass
class FixReport:
    params: dict
    tone_base_hz: float
    tone_base_source: str
    sample_rate: int
    recon_err_db: float
    frames_touched_pct: float
    mean_cut_db_when_active: float
    B_minus_A_db: float
    C_minus_A_db: float | None
    loudness: dict = field(default_factory=dict)
    files: dict = field(default_factory=dict)


def _stft(a, sr, p):
    return stft(a, sr, nperseg=p.n_fft, noverlap=p.n_fft - p.hop)


def _istft(Z, sr, p, L):
    _, y = istft(Z, sr, nperseg=p.n_fft, noverlap=p.n_fft - p.hop)
    y = y[:L]
    return np.pad(y, (0, max(0, L - len(y))))


def estimate_tone_base(x: np.ndarray, sr: int, cfg: dict) -> float | None:
    """검사기의 고정 고역 검출로 배음 기본음 추정. 가장 높은 후보(낮은 약수 제외)."""
    y = librosa.resample(x.mean(axis=0), orig_sr=sr, target_sr=ANALYSIS_SR)
    res = stationary_tones(y, ANALYSIS_SR, cfg["tonal_noise"])
    hb = harmonic_base([t["freq_hz"] for t in res["tones"]], lo=300.0, hi=1200.0)
    return hb["base_hz"] if hb else None


def process(x: np.ndarray, sr: int, p: FixParams, base: float,
            v: np.ndarray | None = None, i: np.ndarray | None = None):
    """x: (2, L) 원본. 반환 (B, C 또는 None, 통계)."""
    L = x.shape[1]
    f, _, _ = _stft(x[0], sr, p)
    X = np.stack([_stft(x[0], sr, p)[2], _stft(x[1], sr, p)[2]])
    mid = np.abs((X[0] + X[1]) / 2)
    P = 20 * np.log10(mid + 1e-9)
    prom = P - median_filter(P, size=(p.neighborhood_bins, 1))
    cand = np.zeros(len(f), bool)
    for n in range(p.harmonics[0], p.harmonics[1] + 1):
        k = int(round(base * n / (sr / p.n_fft)))
        if k < len(f):
            cand[max(0, k - 1):k + 2] = True
    excess = np.where(cand[:, None], prom - p.keep_db, 0.0)
    hit = (prom > p.trigger_db) & cand[:, None]
    sus = uniform_filter1d(hit.astype(float), p.min_hold_frames, axis=1) >= 0.99
    sus = maximum_filter1d(sus.astype(np.uint8), p.min_hold_frames, axis=1).astype(bool)
    red = np.clip(excess, 0, p.max_cut_db) * sus
    red = uniform_filter1d(red, 3, axis=1)
    G = 10 ** (-red / 20)
    B = X * G[None]
    b = np.stack([_istft(B[0], sr, p, L), _istft(B[1], sr, p, L)])
    recon = _istft(X[0], sr, p, L) - x[0]
    stats = {
        "recon_err_db": float(20 * np.log10(np.std(recon) / np.std(x[0]) + 1e-20)),
        "frames_touched_pct": float((red.max(0) > 0.5).mean() * 100),
        "mean_cut_db_when_active": float(red[red > 0.5].mean()) if (red > 0.5).any() else 0.0,
        "B_minus_A_db": float(20 * np.log10(np.std(b - x) / np.std(x))),
        "C_minus_A_db": None,
    }
    c = None
    if v is not None and i is not None:
        V = np.stack([_stft(v[0], sr, p)[2], _stft(v[1], sr, p)[2]])
        I = np.stack([_stft(i[0], sr, p)[2], _stft(i[1], sr, p)[2]])
        fpos = np.maximum(f, 1)
        Gi = 10 ** ((-p.inst_cut_db * np.exp(-0.5 * (np.log2(fpos / p.inst_center_hz) / p.inst_width_oct) ** 2)) / 20)
        Gv = 10 ** ((p.vocal_boost_db * np.exp(-0.5 * (np.log2(fpos / p.vocal_center_hz) / p.vocal_width_oct) ** 2)) / 20)
        C = B + (Gi[None, :, None] - 1) * (I * G[None]) + (Gv[None, :, None] - 1) * (V * G[None])
        c = np.stack([_istft(C[0], sr, p, L), _istft(C[1], sr, p, L)])
        stats["C_minus_A_db"] = float(20 * np.log10(np.std(c - x) / np.std(x)))
    return b, c, stats


def _match_len(a: np.ndarray, L: int) -> np.ndarray:
    a = a[:, :L]
    return np.pad(a, ((0, 0), (0, max(0, L - a.shape[1]))))


def _stereo(a: np.ndarray) -> np.ndarray:
    return np.vstack([a, a]) if a.shape[0] == 1 else a[:2]


def write_outputs(name: str, y: np.ndarray, sr: int, out: Path, p: FixParams) -> dict:
    meter = pyln.Meter(sr)
    l0 = meter.integrated_loudness(y.T)
    g = 10 ** ((p.target_lufs - l0) / 20)
    z = y * g
    wav = out / f"{name}.wav"
    sf.write(wav, z.T, sr, subtype="PCM_24")
    info = {"lufs_before": round(float(l0), 2), "lufs_after": round(float(meter.integrated_loudness(z.T)), 2),
            "gain_db": round(float(20 * np.log10(g)), 2),
            "sample_peak_dbfs": round(float(20 * np.log10(np.abs(z).max())), 2), "wav": str(wav)}
    if np.abs(z).max() >= 1.0:
        info["warning"] = "음량 맞춤 후 표본 피크가 0dBFS 이상. target_lufs 를 낮추세요."
    ff = shutil.which("ffmpeg")
    if ff:
        mp3 = out / f"{name}.mp3"
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(wav), "-codec:a", "libmp3lame",
                        "-b:a", p.mp3_bitrate, str(mp3)], check=True)
        info["mp3"] = str(mp3)
    return info


def fix(target: str | Path, out_dir: str | Path, *, vocals=None, inst=None, separate_stems=False,
        params: FixParams | None = None, cfg: dict | None = None, prefix: str | None = None,
        log=print) -> FixReport:
    from .core import load_config
    p = params or FixParams()
    cfg = cfg or load_config()[0]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prefix = prefix or Path(target).stem
    if separate_stems and (vocals is None or inst is None):
        log("보컬·반주 분리 중 (CPU)...")
        vocals, inst = separate(target, out / "stems")
    A = load(target)
    sr = A.sr
    x = _stereo(A.y).astype(np.float64)
    L = x.shape[1]
    if p.tone_base_hz:
        base, src = p.tone_base_hz, "지정값"
    else:
        base = estimate_tone_base(x, sr, cfg)
        src = "검사기 자동 추정"
        if base is None:
            raise RuntimeError("고정 고역 배음의 기본음을 찾지 못함. --tone-base 로 지정하세요.")
    log(f"배음 기본음 {base}Hz ({src})")
    v = i = None
    if vocals and inst:
        v = _match_len(_stereo(_as2(librosa.load(str(vocals), sr=sr, mono=False)[0])), L)
        i = _match_len(_stereo(_as2(librosa.load(str(inst), sr=sr, mono=False)[0])), L)
    b, c, stats = process(x, sr, p, base, v, i)
    files, loud = {}, {}
    for name, y in [("A_원본_음량맞춤", x), ("B_고역음보정", b), ("C_고역음보정_믹싱개선", c)]:
        if y is None:
            continue
        info = write_outputs(f"{prefix}-{name}", y, sr, out, p)
        files[name[0]] = {k: info[k] for k in ("wav", "mp3") if k in info}
        loud[name[0]] = {k: v_ for k, v_ in info.items() if k not in ("wav", "mp3")}
    rep = FixReport(params=asdict(p), tone_base_hz=base, tone_base_source=src, sample_rate=sr,
                    loudness=loud, files=files, **stats)
    (out / f"{prefix}_fix_report.json").write_text(json.dumps(asdict(rep), ensure_ascii=False, indent=2),
                                                   encoding="utf-8")
    return rep


def _as2(a: np.ndarray) -> np.ndarray:
    return a[None, :] if a.ndim == 1 else a
