"""고정 고역 잡음 (같은 주파수에 오래 머무는 좁은 고역 성분, '삐' 소리 후보).

방법 (K04 분석과 같은 원리):
1. 긴 FFT 로 주파수 해상도를 높인 스펙트로그램을 만든다.
2. 각 칸이 주변 주파수(중앙값)보다 얼마나 튀는지(돌출도) 계산한다.
3. 돌출도가 기준 이상인 좁은 봉우리가 같은 주파수(±몇 칸)에서
   최소 지속 시간 이상 이어지면 '고정 성분'으로 본다.
   사람 가창은 비브라토·선율 때문에 주파수가 움직여 이 조건을 잘 만족하지 않는다.
4. 고정 성분 주파수들이 공통 기본 주파수의 정수배인지 찾는다 (예: 880Hz 계열).

주의: 패드·현·오르간 같은 지속음도 같은 모양이다. 그래서 이 검사는 혼자서 불합격을 내지 않는다.
"""
from __future__ import annotations

import numpy as np
import librosa
from scipy.ndimage import median_filter, maximum_filter1d

from ..audio import ANALYSIS_SR, Audio, runs, merge_segments
from ..verdict import CheckResult


def stationary_tones(y: np.ndarray, sr: int, c: dict) -> dict:
    n_fft, hop = c["n_fft"], c["hop"]
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, window="hann"))
    S_db = 20 * np.log10(np.maximum(S, 1e-9))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    band = (freqs >= c["f_lo"]) & (freqs <= c["f_hi"])
    S_db = S_db[band]
    fb = freqs[band]
    bin_hz = sr / n_fft
    nb = max(3, int(round(c["neighborhood_hz"] / bin_hz)) | 1)
    med = median_filter(S_db, size=(nb, 1), mode="nearest")
    prom = S_db - med
    # 좁은 봉우리(주파수 방향 국소 최댓값) + 돌출도 기준 + 너무 작은 소리 제외
    local_max = S_db >= maximum_filter1d(S_db, size=5, axis=0)
    loud_enough = S_db > (S_db.max() + c["min_level_db"])
    peak = local_max & (prom >= c["prominence_db"]) & loud_enough
    # 주파수 흔들림 허용: ±tol 칸 팽창 후 시간 방향 연속 구간
    tol = max(1, int(round(c["freq_tolerance_hz"] / bin_hz)))
    dil = maximum_filter1d(peak.astype(np.uint8), size=2 * tol + 1, axis=0).astype(bool)
    min_frames = int(np.ceil(c["min_duration_s"] * sr / hop))
    stable = np.zeros_like(peak)
    for i in range(dil.shape[0]):
        if not peak[i].any():
            continue
        for s, e in runs(dil[i]):
            if e - s >= min_frames:
                stable[i, s:e] = peak[i, s:e]
    n_frames = S_db.shape[1]
    times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop)
    frame_has = stable.any(axis=0)

    # 주파수별 점유율 → 주요 고정 주파수 목록 (인접 칸 묶기)
    occ = stable.mean(axis=1)
    occ_s = maximum_filter1d(occ, size=2 * tol + 1)
    cand = np.flatnonzero((occ == occ_s) & (occ >= c["report_min_occupancy"]))
    tones = []
    for i in cand:
        lo, hi = max(0, i - tol), min(len(fb), i + tol + 1)
        w = stable[lo:hi].sum(axis=1).astype(float)
        f_est = float((fb[lo:hi] * w).sum() / max(w.sum(), 1))
        p = prom[i][stable[i]]
        tones.append({
            "freq_hz": round(f_est, 1),
            "occupancy_pct": round(100 * float(occ[lo:hi].max()), 1),
            "median_prominence_db": round(float(np.median(p)), 1) if len(p) else None,
        })
    tones.sort(key=lambda d: -d["occupancy_pct"])
    tones = tones[: c["max_tones_reported"]]

    # 강한 시점: 고정 성분 돌출도 합이 큰 프레임
    strength = np.where(stable, prom, 0).sum(axis=0)
    top_times = []
    if strength.max() > 0:
        order = np.argsort(-strength)
        for j in order:
            t = float(times[j])
            if strength[j] <= 0:
                break
            if all(abs(t - u) > 4.0 for u in top_times):
                top_times.append(t)
            if len(top_times) >= 6:
                break
    segs = merge_segments(
        [(times[s], times[min(e, n_frames - 1)]) for s, e in runs(frame_has)],
        gap=0.5, min_len=c["min_duration_s"])
    return {
        "frame_fraction": float(frame_has.mean()),
        "tones": tones,
        "strong_times_s": sorted(round(t, 1) for t in top_times),
        "segments": segs,
        "per_tone_mask": stable,
        "freqs": fb,
    }


def harmonic_base(freqs: list[float], lo: float = 100.0, hi: float = 1200.0,
                  tol_cents: float = 30.0) -> dict | None:
    """주파수들을 가장 많이 정수배로 설명하는 기본 주파수."""
    if len(freqs) < 3:
        return None
    f = np.array(freqs)
    cands = []
    for base in np.arange(lo, hi, 0.5):
        k = np.round(f / base)
        cents = np.abs(1200 * np.log2(f / np.maximum(k * base, 1e-9)))
        ok = (k >= 2) & (cents <= tol_cents)
        score = int(ok.sum())
        if score:
            cands.append((score, float(base), k[ok].astype(int).tolist(), float(cents[ok].mean())))
    best = None
    if cands:
        top = max(c[0] for c in cands)
        tops = [c for c in cands if c[0] == top]
        emin = min(c[3] for c in tops)
        # 가장 많이 설명하고 오차가 최소에 가까운 것 중 가장 높은 기본음 (낮은 약수는 늘 설명되므로)
        best = max((c for c in tops if c[3] <= emin + 5.0), key=lambda c: c[1])
    if best is None or best[0] < 3:
        return None
    score, base, mult, _ = best
    note = librosa.hz_to_note(base)
    return {"base_hz": round(base, 1), "note": note, "explained": score,
            "of": len(freqs), "multiples": sorted(set(mult))}


def run(audio: Audio, cfg: dict, rules, vocals: Audio | None = None,
        inst: Audio | None = None) -> CheckResult:
    r = CheckResult("tonal_noise", "고정 고역 잡음")
    c = cfg["tonal_noise"]
    sr = ANALYSIS_SR
    mix = stationary_tones(audio.resampled_mono(sr), sr, c)
    r.metrics["frame_fraction_pct"] = round(100 * mix["frame_fraction"], 1)
    r.metrics["tones"] = mix["tones"]
    r.metrics["strong_times_s"] = mix["strong_times_s"]
    base = harmonic_base([t["freq_hz"] for t in mix["tones"]])
    r.metrics["harmonic_base"] = base
    r.apply(rules["tonal_frame_fraction_max"], 100 * mix["frame_fraction"])
    top_occ = mix["tones"][0]["occupancy_pct"] if mix["tones"] else 0.0
    r.metrics["top_tone_occupancy_pct"] = top_occ
    r.apply(rules["tonal_top_occupancy_max"], top_occ)

    # 분리 음원 양쪽 확인: 같은 주파수가 보컬·반주 둘 다에 있으면 분리 누출 또는 혼합 성분
    if vocals is not None and inst is not None and mix["tones"]:
        v = stationary_tones(vocals.resampled_mono(sr), sr, c)
        i = stationary_tones(inst.resampled_mono(sr), sr, c)
        def occ_at(res, f):
            idx = np.argmin(np.abs(res["freqs"] - f))
            lo, hi = max(0, idx - 2), idx + 3
            return round(100 * float(res["per_tone_mask"][lo:hi].any(axis=0).mean()), 1)
        where = []
        for t in mix["tones"]:
            ov, oi = occ_at(v, t["freq_hz"]), occ_at(i, t["freq_hz"])
            if ov > 0.5 and oi > 0.5:
                side = "양쪽(분리 누출 또는 섞인 성분)"
            elif oi > 0.5:
                side = "반주 쪽"
            elif ov > 0.5:
                side = "보컬 쪽"
            else:
                side = "혼합본에서만 (분리 후 약해짐)"
            where.append({"freq_hz": t["freq_hz"], "vocal_occupancy_pct": ov,
                          "inst_occupancy_pct": oi, "located": side})
        r.metrics["stem_location"] = where

    for s, e in mix["segments"][:40]:
        r.segments.append({"start": s, "end": e, "reason": "고정 주파수 고역 성분 지속"})
    names = ", ".join(f"{t['freq_hz']:.0f}Hz({t['occupancy_pct']}%)" for t in mix["tones"][:6])
    r.summary = (f"고정 성분이 있는 시간 {r.metrics['frame_fraction_pct']}%. 주요 주파수: {names or '없음'}"
                 + (f". 공통 기본음 약 {base['base_hz']}Hz({base['note']})" if base else ""))
    r.notes.append("지속음 악기(패드·현·오르간)도 같은 모양이라 측정만으로 잡음이라고 단정할 수 없음. "
                   "의심 시점을 들어 보고 판정해야 함.")
    if base:
        r.notes.append("고정 성분들이 한 기본음의 정수배이면 조성의 으뜸음 배음(음악 성분)일 수도 있음.")
    return r
