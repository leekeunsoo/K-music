"""과도한 잔향 (분리 보컬 기준).

세 가지를 잰다.
1. 프레이즈 끝 잔류: 보컬이 멈춘 직후(0.1~0.4초) 남는 소리의 크기 (보컬 상위 5% 대비 dB).
2. 감쇠 시간: 프레이즈 끝 최고점에서 -5dB→-25dB 까지 걸린 시간 × 3 (T20 방식 근사 T60, 초). 추정치.
   가수가 음을 끄는 방식도 섞여 실제 공간 잔향 시간보다 길게 나올 수 있다.
3. 분리 보컬 스테레오 폭 (side/mid, dB): 넓은 잔향·딜레이의 흔적.
"""
from __future__ import annotations

import numpy as np

from ..audio import ANALYSIS_SR, Audio, db, frame_rms_db, runs
from ..verdict import CheckResult


def stereo_side_mid_db(y: np.ndarray) -> float | None:
    if y.shape[0] < 2:
        return None
    mid = 0.5 * (y[0] + y[1])
    side = 0.5 * (y[0] - y[1])
    return float(db(np.mean(side ** 2)) - db(np.mean(mid ** 2)))


def phrase_tails(v: np.ndarray, sr: int, c: dict) -> dict:
    hop = 441  # 10ms
    lv = frame_rms_db(v, 1764, hop)
    ref = np.percentile(lv, 95)
    rel = lv - ref
    active = rel > c["active_rel_db"]
    fps = sr / hop
    residuals, t60s, offsets = [], [], []
    min_phrase = int(c["min_phrase_s"] * fps)
    a0, a1 = int(c["tail_start_s"] * fps), int(c["tail_end_s"] * fps)
    # 짧은 끊김(0.15초 미만)은 이어 붙이고, 0.1초 미만 짧은 소리(숨·자음)는 무시
    segs = [(a, b) for a, b in runs(active) if b - a >= int(0.1 * fps)]
    merged: list[list[int]] = []
    for a, b in segs:
        if merged and a - merged[-1][1] < int(0.15 * fps):
            merged[-1][1] = b
        else:
            merged.append([a, b])
    segs = [tuple(x) for x in merged]
    for k, (s, e) in enumerate(segs):
        if e - s < min_phrase:
            continue
        nxt = segs[k + 1][0] if k + 1 < len(segs) else len(rel)
        gap = nxt - e
        if gap < a1:  # 바로 다음 소리가 오면 잔향 꼬리를 볼 수 없음
            continue
        residuals.append(float(np.median(rel[e + a0:e + a1])))
        # 감쇠 시간: 끝 직전 0.4초 안의 최고점에서 -5dB → -25dB 로 떨어지는 시간 × 3 (T20 방식 근사)
        back = max(s, e - int(0.4 * fps))
        k0 = back + int(np.argmax(rel[back:e]))
        peak = rel[k0]
        after = rel[k0:k0 + int(c["decay_search_s"] * fps)]
        i5 = np.flatnonzero(after <= peak - 5)
        i25 = np.flatnonzero(after <= peak - 25)
        if len(i5):
            t20 = ((i25[0] if len(i25) else len(after)) - i5[0]) / fps
            t60s.append(float(3 * t20))
        offsets.append(e / fps)
    return {
        "n_phrase_ends": len(residuals),
        "tail_residual_db": float(np.median(residuals)) if residuals else None,
        "t60_est_s": float(np.median(t60s)) if t60s else None,
        "offsets": offsets,
        "residuals": residuals,
    }


def run(audio: Audio, cfg: dict, rules, vocals: Audio | None) -> CheckResult:
    r = CheckResult("reverb", "과도한 잔향")
    c = cfg["reverb"]
    sm_mix = stereo_side_mid_db(audio.y)
    r.metrics["mix_side_mid_db"] = None if sm_mix is None else round(sm_mix, 2)
    if vocals is None:
        r.notes.append("분리 보컬이 없어 혼합본 스테레오 폭만 측정함. 잔향 판정은 하지 않음.")
        r.status = "SKIP"
        r.summary = "분리 보컬이 없어 검사하지 못함 (혼합본 side/mid만 기록)."
        return r
    sr = ANALYSIS_SR
    v = vocals.resampled_mono(sr)
    tails = phrase_tails(v, sr, c)
    sm_v = stereo_side_mid_db(vocals.y)
    r.metrics.update({
        "vocal_side_mid_db": None if sm_v is None else round(sm_v, 2),
        "phrase_ends_measured": tails["n_phrase_ends"],
        "tail_residual_db": None if tails["tail_residual_db"] is None else round(tails["tail_residual_db"], 2),
        "t60_est_s": None if tails["t60_est_s"] is None else round(tails["t60_est_s"], 2),
    })
    if tails["n_phrase_ends"] < c["min_phrase_ends"]:
        r.notes.append(f"측정 가능한 프레이즈 끝이 {tails['n_phrase_ends']}개뿐이라 잔향 수치는 참고만.")
        r.escalate("REVIEW")
    r.apply(rules["reverb_tail_residual_max"], tails["tail_residual_db"])
    r.apply(rules["reverb_t60_max"], tails["t60_est_s"])
    r.apply(rules["vocal_side_mid_max"], sm_v)
    thr = rules["reverb_tail_residual_max"].value
    for t, res in zip(tails["offsets"], tails["residuals"]):
        if res > thr:
            r.segments.append({"start": round(t, 2), "end": round(t + c["tail_end_s"], 2),
                               "reason": f"프레이즈 끝 잔류 {res:.1f}dB"})
    r.summary = (f"프레이즈 끝 잔류 {r.metrics['tail_residual_db']}dB, 추정 T60 {r.metrics['t60_est_s']}초, "
                 f"보컬 side/mid {r.metrics['vocal_side_mid_db']}dB")
    r.notes.append("분리 보컬의 잔향에는 반주 누출도 섞여 있음. T60은 짧은 구간 기울기로 낸 추정치.")
    return r
