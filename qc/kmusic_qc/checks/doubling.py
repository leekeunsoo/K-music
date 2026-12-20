"""중복 보컬(겹창·코러스·더블링) 의심 구간. 분리 보컬 기준.

한 사람이 한 음을 부르면 소리 에너지가 기본음의 정수배(배음)에 모인다.
다른 음높이의 목소리가 겹치면(화음·코러스) 배음 사이에 에너지가 생기고,
같은 음을 둘이 부르면(더블링) 배음 폭이 넓어지고 좌우 차이가 커진다.

창(window)마다 세 지표를 잰다.
- inharmonic_db: 배음 밖 에너지 / 배음 안 에너지 (dB). 클수록 다른 소리가 섞임.
- side_mid_db: 분리 보컬의 좌우 차이. 클수록 넓게 퍼진 겹소리.
- unpitched_pct: 소리는 큰데 음높이 추적이 실패한 프레임 비율. 여러 음이 겹치면 커짐.
두 가지 이상이 기준을 넘는 창을 의심 구간으로 표시한다.
"""
from __future__ import annotations

import numpy as np
import librosa

from ..audio import PITCH_HOP, PITCH_SR, Audio, db, merge_segments, vocal_pitch
from ..verdict import CheckResult


def inharmonic_ratio_db(S: np.ndarray, freqs: np.ndarray, f0: np.ndarray, c: dict) -> np.ndarray:
    out = np.full(S.shape[1], np.nan)
    lo, hi = c["band_hz"]
    band = (freqs >= lo) & (freqs <= hi)
    tol = 2 ** (c["harmonic_tol_cents"] / 1200)
    for j in range(min(S.shape[1], len(f0))):
        f = f0[j]
        if not np.isfinite(f):
            continue
        k = np.maximum(np.round(freqs / f), 1)
        ratio = freqs / (k * f)
        inside = band & (ratio <= tol) & (ratio >= 1 / tol)
        outside = band & ~inside
        pin = S[inside, j].sum()
        pout = S[outside, j].sum()
        if pin > 0:
            out[j] = float(db(pout) - db(pin))
    return out


def run(audio: Audio, cfg: dict, rules, vocals: Audio | None) -> CheckResult:
    r = CheckResult("vocal_doubling", "중복 보컬 의심 구간")
    if vocals is None:
        return r.skip("분리 보컬이 없어 검사하지 못함.")
    c = cfg["vocal_doubling"]
    t, f0, vprob = vocal_pitch(vocals)
    y = vocals.resampled_mono(PITCH_SR)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=PITCH_HOP, win_length=1024)) ** 2
    freqs = librosa.fft_frequencies(sr=PITCH_SR, n_fft=2048)
    n = min(S.shape[1], len(f0))
    S, f0, vprob, t = S[:, :n], f0[:n], vprob[:n], t[:n]
    level = db(S.sum(axis=0))
    rel = level - np.percentile(level, 95)
    active = rel > c["active_rel_db"]
    inh = inharmonic_ratio_db(S, freqs, f0, c)

    # 좌우 차이 (원래 표본율, 프레임 맞춤)
    yv = vocals.y
    if yv.shape[0] >= 2:
        hop_o = int(round(PITCH_HOP * vocals.sr / PITCH_SR))
        mid = 0.5 * (yv[0] + yv[1])
        side = 0.5 * (yv[0] - yv[1])
        fr = lambda x: librosa.feature.rms(y=x, frame_length=hop_o * 4, hop_length=hop_o)[0] ** 2
        sm = db(fr(side)) - db(fr(mid))
        sm = sm[:n] if len(sm) >= n else np.pad(sm, (0, n - len(sm)), constant_values=np.nan)
    else:
        sm = np.full(n, np.nan)

    w = c["window_s"]
    rows = []
    for s in np.arange(0, t[-1], w):
        sel = active & (t >= s) & (t < s + w)
        if sel.sum() < 0.4 * w * PITCH_SR / PITCH_HOP:
            continue
        voiced = sel & np.isfinite(inh)
        inh_w = float(np.nanmedian(inh[voiced])) if voiced.sum() >= 5 else np.nan
        sm_w = float(np.nanmedian(sm[sel])) if np.isfinite(sm[sel]).any() else np.nan
        unp = float(100 * np.mean(~np.isfinite(f0[sel]) & (rel[sel] > c["loud_rel_db"])))
        flags = []
        if np.isfinite(inh_w) and inh_w > c["inharmonic_flag_db"]:
            flags.append("배음 밖 에너지")
        if np.isfinite(sm_w) and sm_w > c["side_mid_flag_db"]:
            flags.append("좌우 퍼짐")
        if unp > c["unpitched_flag_pct"]:
            flags.append("음높이 추적 실패")
        rows.append({"start": float(s), "end": float(s + w), "inharmonic_db": inh_w,
                     "side_mid_db": sm_w, "unpitched_pct": unp, "flags": flags})
    if not rows:
        return r.skip("보컬 구간이 너무 짧아 검사하지 못함.")
    sus = [x for x in rows if len(x["flags"]) >= c["min_flags"]]
    pct = 100 * len(sus) / len(rows)
    r.metrics = {
        "windows": len(rows),
        "suspect_windows": len(sus),
        "suspect_pct": round(pct, 1),
        "median_inharmonic_db": round(float(np.nanmedian([x["inharmonic_db"] for x in rows])), 2),
        "median_side_mid_db": round(float(np.nanmedian([x["side_mid_db"] for x in rows])), 2)
        if np.isfinite([x["side_mid_db"] for x in rows]).any() else None,
        "median_unpitched_pct": round(float(np.median([x["unpitched_pct"] for x in rows])), 1),
    }
    r.apply(rules["doubling_suspect_pct_max"], pct)
    merged = merge_segments([(x["start"], x["end"]) for x in sus], gap=0.01)
    for s, e in merged[:40]:
        inside = [x for x in sus if x["start"] >= s and x["end"] <= e]
        why = sorted({f for x in inside for f in x["flags"]})
        r.segments.append({"start": s, "end": e, "reason": "중복 보컬 의심: " + ", ".join(why)})
    r.summary = f"보컬 구간 {len(rows)}개 창 중 {len(sus)}개({pct:.0f}%)가 중복 보컬 의심"
    r.notes.append("측정 지표는 간접 신호임. 분리 누출된 반주, 숨소리, 자음도 지표를 올릴 수 있어 "
                   "의심 구간은 반드시 들어서 확인해야 함.")
    return r
