"""기준 음원 대비 선율 유사도.

기준 음원(예: K01)의 보컬 선율이 검사 음원 안에 남아 있는지 본다. 조옮김·빠르기 변화는 허용한다.

1. 두 음원의 보컬 음높이(pYIN)를 반음 단위로 바꾸고 초당 10프레임으로 줄인다.
2. 음높이 분포(12음)를 12가지로 돌려 맞춰 전체 조옮김(반음)을 정한다.
   옥타브는 음높이 중앙값 차이로 정한다.
3. 기준 음원을 8초 조각으로 나누고, 조각마다 검사 음원 전체에서 가장 잘 맞는 위치를
   부분 동적 시간 정합(subsequence DTW)으로 찾는다. 비용은 조옮김을 뺀 음높이 차이(최대 3반음).
4. 맞춘 경로에서 두 쪽 다 노래하는 프레임 중 1반음 이내 비율(원점수)을 잰다.
5. 같은 조각을 시간 역순으로 뒤집어 같은 계산을 한 값(대조값)을 구한다. 음 분포는 같고 선율만 다르므로
   '같은 조의 아무 선율이나 이 정도는 맞는다'는 수준이다.
   조각 점수 = (원점수 - 대조값) / (1 - 대조값), 0 미만은 0. 선율 점수 = 조각 점수 중앙값.
같은 선율을 조옮김·빠르기만 바꾸면 점수가 높게, 같은 조의 다른 선율은 낮게 나와야 한다
(시험 결과: TEST_RESULTS.md).
"""
from __future__ import annotations

import numpy as np
import librosa

from ..audio import Audio, vocal_pitch
from ..verdict import CheckResult

FPS = 10
UNVOICED_COST = 1.5
MAX_COST = 3.0


def midi_contour(a: Audio) -> np.ndarray:
    t, f0, _ = vocal_pitch(a)
    m = librosa.hz_to_midi(f0)
    step = max(1, int(round(1.0 / ((t[1] - t[0]) * FPS)))) if len(t) > 1 else 1
    n = len(m) // step
    blocks = m[: n * step].reshape(n, step)
    with np.errstate(all="ignore"):
        voiced = np.isfinite(blocks).sum(axis=1) >= step / 2
        filled = np.where(voiced[:, None], blocks, 0.0)
        med = np.array([np.nanmedian(row) if v else np.nan for row, v in zip(filled, voiced)])
    return med


def key_offset(ref: np.ndarray, tgt: np.ndarray) -> int:
    """음높이 분포(12음)를 돌려 맞춘 조옮김 + 옥타브 (반음). tgt ≈ ref + 반환값."""
    def hist(m):
        m = m[np.isfinite(m)]
        h = np.bincount(np.round(m).astype(int) % 12, minlength=12).astype(float)
        return h / max(h.sum(), 1)
    hr, ht = hist(ref), hist(tgt)
    k = int(np.argmax([np.dot(hr, np.roll(ht, -s)) for s in range(12)]))
    diff = np.nanmedian(tgt) - np.nanmedian(ref)
    k = k - 12 if k > 6 else k
    oct_ = np.round((diff - k) / 12)
    return int(k + 12 * oct_)


def cost_matrix(r: np.ndarray, t: np.ndarray, k: float) -> np.ndarray:
    d = np.abs((r[:, None] + k) - t[None, :])
    d = np.minimum(np.nan_to_num(d, nan=MAX_COST), MAX_COST)
    both = np.isfinite(r)[:, None] & np.isfinite(t)[None, :]
    return np.where(both, d, UNVOICED_COST)


def _match(Rs: np.ndarray, T: np.ndarray, k: int):
    C = cost_matrix(Rs, T, k)
    _, wp = librosa.sequence.dtw(C=C, subseq=True,
                                 step_sizes_sigma=np.array([[1, 1], [1, 2], [2, 1]]))
    wp = wp[::-1]
    pr, pt = Rs[wp[:, 0]], T[wp[:, 1]]
    ok = np.isfinite(pr) & np.isfinite(pt)
    score = float(np.mean(np.abs(pr[ok] + k - pt[ok]) <= 1.0)) if ok.sum() >= 10 else 0.0
    return score, wp


def run(audio: Audio, cfg: dict, rules, vocals: Audio | None, reference: Audio | None,
        ref_vocals: Audio | None) -> CheckResult:
    r = CheckResult("melody_similarity", "기준 음원 대비 선율 유사도")
    if reference is None:
        return r.skip("기준 음원(--reference)이 없어 검사하지 못함.")
    c = cfg["melody_similarity"]
    tv = vocals or audio
    rv = ref_vocals or reference
    if vocals is None or ref_vocals is None:
        r.notes.append("분리 보컬이 없는 쪽은 혼합본으로 음높이를 잼. 반주 때문에 음높이 추적이 틀릴 수 있음.")
    R = midi_contour(rv)
    T = midi_contour(tv)
    if np.isfinite(R).sum() < 20 or np.isfinite(T).sum() < 20:
        return r.skip("보컬 음높이를 거의 찾지 못함.")
    k = key_offset(R, T)
    seg = int(c["segment_s"] * FPS)
    hop = int(c["segment_hop_s"] * FPS)
    rows = []
    for s in range(0, max(1, len(R) - seg + 1), hop):
        Rs = R[s:s + seg]
        if np.isfinite(Rs).mean() < c["min_voiced_frac"]:
            continue
        score, wp = _match(Rs, T, k)
        # 대조값: 같은 조각을 시간 역순으로 뒤집은 것(음 분포는 같고 선율은 다름)이 얼마나 맞는지
        null, _ = _match(Rs[::-1], T, k)
        norm = (score - null) / max(1 - null, 1e-6)
        rows.append({"ref_start": round(s / FPS, 1), "ref_end": round((s + seg) / FPS, 1),
                     "target_start": round(wp[0, 1] / FPS, 1), "target_end": round(wp[-1, 1] / FPS, 1),
                     "raw": round(score, 3), "null": round(null, 3), "score": round(max(norm, 0.0), 3)})
    if not rows:
        return r.skip("기준 음원에서 보컬 구간을 찾지 못함.")
    scores = np.array([x["score"] for x in rows])
    med = float(np.median(scores))
    thr = rules["melody_score_min"].value
    r.metrics = {
        "segments": len(rows),
        "key_offset_semitones": k,
        "melody_score_median": round(med, 3),
        "raw_within_1st_median": round(float(np.median([x["raw"] for x in rows])), 3),
        "null_within_1st_median": round(float(np.median([x["null"] for x in rows])), 3),
        "melody_score_p25": round(float(np.percentile(scores, 25)), 3),
        "segments_matched_pct": round(float(100 * np.mean(scores >= thr)), 1),
        "ref_pitch_p5_p95_midi": [round(float(np.nanpercentile(R, 5)), 1), round(float(np.nanpercentile(R, 95)), 1)],
        "target_pitch_p5_p95_midi": [round(float(np.nanpercentile(T, 5)), 1), round(float(np.nanpercentile(T, 95)), 1)],
        "per_segment": rows,
    }
    r.apply(rules["melody_score_min"], med)
    for x in rows:
        if x["score"] < thr:
            r.segments.append({"start": x["target_start"], "end": x["target_end"],
                               "reason": f"기준 {x['ref_start']}~{x['ref_end']}초 선율과 일치 낮음 (점수 {x['score']:.2f})"})
    r.summary = (f"기준 보컬 8초 조각 {len(rows)}개의 선율 점수 중앙값 {med:.2f} (1=같음, 0=우연 수준; "
                 f"1반음 이내 {r.metrics['raw_within_1st_median']:.0%}, 대조 {r.metrics['null_within_1st_median']:.0%}) "
                 f"(조옮김 {k:+d}반음 보정), 기준 이상 일치 조각 {r.metrics['segments_matched_pct']:.0f}%")
    r.notes.append("음높이 추적(pYIN)과 분리 품질에 따라 몇 %p 흔들림. 가사·리듬은 보지 않고 음높이 선만 비교.")
    return r
