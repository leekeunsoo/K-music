"""보컬·반주 충돌 (보컬 명료도 대역에서 반주가 보컬을 덮는 정도). 분리 음원 필요."""
from __future__ import annotations

import numpy as np
import librosa

from ..audio import ANALYSIS_SR, Audio, band_power_db, merge_segments, vocal_activity
from ..verdict import CheckResult


def run(audio: Audio, cfg: dict, rules, vocals: Audio | None, inst: Audio | None) -> CheckResult:
    r = CheckResult("vocal_masking", "보컬·반주 충돌")
    if vocals is None or inst is None:
        return r.skip("분리 음원(보컬·반주)이 없어 검사하지 못함. --vocals/--inst 를 주거나 --separate 사용.")
    c = cfg["vocal_masking"]
    sr = ANALYSIS_SR
    hop, n_fft = 1024, 4096
    v = vocals.resampled_mono(sr)
    a = inst.resampled_mono(sr)
    n = min(len(v), len(a))
    v, a = v[:n], a[:n]
    Sv = np.abs(librosa.stft(v, n_fft=n_fft, hop_length=hop)) ** 2
    Sa = np.abs(librosa.stft(a, n_fft=n_fft, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    lo, hi = c["band_hz"]
    dv = band_power_db(Sv, freqs, lo, hi)
    da = band_power_db(Sa, freqs, lo, hi)
    active, _ = vocal_activity(v, sr, hop, rel_db=c["vocal_active_rel_db"], frame=n_fft)
    m = min(len(active), len(dv))
    active, diff = active[:m], (dv - da)[:m]
    times = librosa.frames_to_time(np.arange(m), sr=sr, hop_length=hop)
    if active.sum() < 10:
        return r.skip("보컬이 거의 검출되지 않아 검사하지 못함.")

    med = float(np.median(diff[active]))
    masked_pct = float(100 * np.mean(diff[active] < c["masked_frame_db"]))
    # 창(window) 단위 중앙값 → 묻히는 구간
    w = c["window_s"]
    win_rows = []
    for s in np.arange(0, times[-1], w):
        sel = active & (times >= s) & (times < s + w)
        if sel.sum() >= max(3, 0.3 * w * sr / hop):
            win_rows.append((float(s), float(np.median(diff[sel]))))
    wins = np.array([x[1] for x in win_rows]) if win_rows else np.array([])
    low = [(s, s + w) for s, val in win_rows if val < c["segment_flag_db"]]

    # 밴드별 대비: 어느 대역이 겹치는지 (보조 정보)
    bands = {}
    for blo, bhi in c["detail_bands_hz"]:
        d2 = (band_power_db(Sv, freqs, blo, bhi) - band_power_db(Sa, freqs, blo, bhi))[:m]
        bands[f"{blo}-{bhi}Hz"] = round(float(np.median(d2[active])), 1)

    r.metrics = {
        "band_hz": [lo, hi],
        "median_vocal_minus_inst_db": round(med, 2),
        "window_median_p10_db": round(float(np.percentile(wins, 10)), 2) if len(wins) else None,
        "masked_frame_pct": round(masked_pct, 1),
        "vocal_active_pct": round(float(100 * active.mean()), 1),
        "per_band_median_db": bands,
        "worst_windows": [{"start": round(s, 1), "end": round(s + w, 1), "diff_db": round(val, 1)}
                          for s, val in sorted(win_rows, key=lambda x: x[1])[:5]],
    }
    r.apply(rules["masking_median_min"], med)
    r.apply(rules["masking_frame_pct_max"], masked_pct)
    for s, e in merge_segments(low, gap=0.1):
        r.segments.append({"start": s, "end": e, "reason": f"{lo}~{hi}Hz 보컬 우위 {c['segment_flag_db']}dB 미만"})
    r.summary = (f"노래 구간에서 {lo}~{hi}Hz 보컬이 반주보다 중앙값 {med:+.1f}dB 큼, "
                 f"묻힘 프레임 {masked_pct:.0f}%")
    r.notes.append("분리 음원 기준 측정. 분리 누출이 있어 실제 믹스의 보컬 우위와 몇 dB 다를 수 있음.")
    return r
