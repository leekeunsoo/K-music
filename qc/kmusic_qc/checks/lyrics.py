"""한국어 가사 누락·반복·음절 밀집.

두 단계로 동작한다.

A. 음향만 (항상 실행, 분리 보컬 필요)
   - 보컬 프레이즈를 나누고 프레이즈마다 음절 시작점(onset)을 세어 초당 음절 수를 추정한다.
   - 가사 파일(--lyrics)이 있으면 가사 한글 음절 수와 검출 음절 수의 비율을 본다.
     크게 모자라면 누락 의심, 크게 넘치면 반복 의심.
   - 연달아 나오는 두 프레이즈가 소리상 거의 같으면 반복 의심으로 표시한다.
B. 음성 인식 (faster-whisper 가 설치되고 모델이 있을 때만)
   - 분리 보컬을 한국어로 받아 적고, 가사와 줄 단위로 맞춰 누락 줄·추가 반복 줄을 찾는다.
   - 받아 적은 단어 시각으로 초당 음절 수를 다시 잰다.
음성 인식 없이는 가사 내용을 알 수 없으므로 A의 결과는 모두 '사람 확인 필요' 수준이다.
"""
from __future__ import annotations

import difflib
import re
from pathlib import Path

import numpy as np
import librosa

from ..audio import Audio, merge_segments, runs, frame_rms_db
from ..verdict import CheckResult

HANGUL = re.compile(r"[\uac00-\ud7a3]")


# ---------- 가사 텍스트 ----------

def parse_lyrics(text: str) -> list[dict]:
    """줄 목록. [Verse] 같은 태그 줄은 빼고, 괄호 안은 따로 센다."""
    lines = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s or re.fullmatch(r"\[.*\]", s):
            continue
        paren = "".join(re.findall(r"\(([^)]*)\)", s))
        main = re.sub(r"\([^)]*\)", " ", s)
        lines.append({
            "text": s,
            "syllables": len(HANGUL.findall(main)),
            "paren_syllables": len(HANGUL.findall(paren)),
            "hangul": "".join(HANGUL.findall(s)),
        })
    return [l for l in lines if l["syllables"] + l["paren_syllables"] > 0]


# ---------- 음향 ----------

def phrases(v: np.ndarray, sr: int, c: dict) -> list[tuple[float, float]]:
    hop = int(0.01 * sr)
    lv = frame_rms_db(v, 4 * hop, hop)
    active = lv > np.percentile(lv, 95) + c["active_rel_db"]
    segs = [(s * 0.01, e * 0.01) for s, e in runs(active)]
    return merge_segments(segs, gap=c["phrase_gap_s"], min_len=c["min_phrase_s"])


def syllable_onsets(v: np.ndarray, sr: int, c: dict) -> np.ndarray:
    """음절 핵(모음) 추정 시각. 300~3000Hz 에너지 곡선의 봉우리를 센다.

    노래는 자음 시작이 약해 일반 onset 검출이 음절을 많이 놓친다.
    그래서 모음 에너지 봉우리(음절 핵)를 세는 방식(de Jong & Wempe 2009 방식 단순화)을 쓴다.
    """
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import find_peaks
    hop = int(sr / 100)
    S = np.abs(librosa.stft(v, n_fft=4 * hop * 2, hop_length=hop)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=4 * hop * 2)
    e = 10 * np.log10(S[(f > 300) & (f < 3000)].sum(axis=0) + 1e-10)
    e = uniform_filter1d(e, 5)
    e = e - np.percentile(e, 95)
    pk, _ = find_peaks(e, prominence=c["nucleus_prominence_db"],
                       distance=max(1, int(c["min_syllable_gap_s"] * 100)),
                       height=c["active_rel_db"])
    return pk / 100.0


def phrase_similarity(v: np.ndarray, sr: int, a: tuple[float, float], b: tuple[float, float]) -> float:
    def feat(seg):
        y = v[int(seg[0] * sr):int(seg[1] * sr)]
        m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=320)[1:]
        ch = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=320)
        f = np.vstack([librosa.util.normalize(m, axis=0), ch])
        return librosa.util.normalize(f, axis=0)
    A, B = feat(a), feat(b)
    if A.shape[1] < 5 or B.shape[1] < 5:
        return 0.0
    D, wp = librosa.sequence.dtw(X=A, Y=B, metric="cosine")
    return float(1 - D[-1, -1] / len(wp))


# ---------- 음성 인식 (선택) ----------

def try_asr(v: np.ndarray, sr: int, model_name: str | None):
    """faster-whisper 로 받아 적기. 없거나 모델을 못 받으면 (None, 이유)."""
    if not model_name:
        return None, "음성 인식 모델을 지정하지 않음 (--asr-model)"
    try:
        from faster_whisper import WhisperModel  # noqa
    except Exception:
        return None, "faster-whisper 미설치"
    try:
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        y16 = librosa.resample(v, orig_sr=sr, target_sr=16000) if sr != 16000 else v
        segs, _ = model.transcribe(y16.astype(np.float32), language="ko", word_timestamps=True,
                                   vad_filter=False, condition_on_previous_text=False)
        out = []
        for s in segs:
            words = [(w.start, w.end, w.word) for w in (s.words or [])]
            out.append({"start": s.start, "end": s.end, "text": s.text.strip(), "words": words})
        return out, None
    except Exception as e:  # 모델 다운로드 실패 등
        return None, f"음성 인식 실행 실패: {type(e).__name__}: {str(e)[:120]}"


def align_asr_to_lyrics(asr: list[dict], lyr: list[dict], c: dict) -> dict:
    sung_counts = [0] * len(lyr)
    unmatched = []
    for seg in asr:
        h = "".join(HANGUL.findall(seg["text"]))
        if len(h) < 2:
            continue
        best, bi = 0.0, -1
        for i, l in enumerate(lyr):
            ratio = difflib.SequenceMatcher(None, h, l["hangul"]).ratio()
            if ratio > best:
                best, bi = ratio, i
        if best >= c["asr_line_match_min"]:
            sung_counts[bi] += 1
        else:
            unmatched.append({"start": round(seg["start"], 1), "text": seg["text"]})
    expected = {}
    for l in lyr:
        expected[l["hangul"]] = expected.get(l["hangul"], 0) + 1
    missing, extra = [], []
    seen = {}
    for i, l in enumerate(lyr):
        key = l["hangul"]
        if key in seen:
            continue
        seen[key] = True
        sung = sum(sung_counts[j] for j, m in enumerate(lyr) if m["hangul"] == key)
        if sung == 0:
            missing.append(l["text"])
        elif sung > expected[key]:
            extra.append({"line": l["text"], "expected": expected[key], "heard": sung})
    # 전체 음절 일치율
    asr_h = "".join("".join(HANGUL.findall(s["text"])) for s in asr)
    lyr_h = "".join(l["hangul"] for l in lyr)
    sm = difflib.SequenceMatcher(None, lyr_h, asr_h, autojunk=False)
    matched = sum(b.size for b in sm.get_matching_blocks())
    return {"missing_lines": missing, "extra_repeats": extra, "unmatched_asr": unmatched[:20],
            "lyric_syllable_recall_pct": round(100 * matched / max(len(lyr_h), 1), 1)}


def run(audio: Audio, cfg: dict, rules, vocals: Audio | None, lyrics_path: str | None,
        asr_model: str | None) -> CheckResult:
    r = CheckResult("korean_lyrics", "한국어 가사 누락·반복·음절 밀집")
    if vocals is None:
        return r.skip("분리 보컬이 없어 검사하지 못함.")
    c = cfg["korean_lyrics"]
    sr = 16000
    v = vocals.resampled_mono(sr)
    ph = phrases(v, sr, c)
    on = syllable_onsets(v, sr, c)
    rows = []
    for s, e in ph:
        n = int(((on >= s) & (on < e)).sum())
        rows.append({"start": s, "end": e, "onsets": n, "rate": n / max(e - s, 1e-6)})
    total_on = int(sum(x["onsets"] for x in rows))
    sung_time = float(sum(e - s for s, e in ph))
    rates = np.array([x["rate"] for x in rows]) if rows else np.array([0.0])
    dense = [x for x in rows if x["rate"] > rules["syllable_rate_max"].value and x["end"] - x["start"] >= 1.0]
    r.metrics = {
        "phrases": len(ph),
        "sung_time_s": round(sung_time, 1),
        "detected_syllables": total_on,
        "syllables_per_s_median": round(float(np.median(rates)), 2),
        "syllables_per_s_p90": round(float(np.percentile(rates, 90)), 2),
        "dense_phrases": len(dense),
    }
    r.apply(rules["syllable_rate_max"], float(np.percentile(rates, 90)))
    for x in dense[:20]:
        r.segments.append({"start": round(x["start"], 2), "end": round(x["end"], 2),
                           "reason": f"음절 밀집 추정 {x['rate']:.1f}음절/초"})

    # 연속 프레이즈 반복 (소리 기준)
    reps = []
    for a, b in zip(ph, ph[1:]):
        la, lb = a[1] - a[0], b[1] - b[0]
        if min(la, lb) < c["repeat_min_phrase_s"] or max(la, lb) / min(la, lb) > 1.3:
            continue
        sim = phrase_similarity(v, sr, a, b)
        if sim >= c["repeat_similarity"]:
            reps.append((a, b, sim))
    r.metrics["consecutive_repeat_suspects"] = len(reps)
    for a, b, sim in reps[:20]:
        r.segments.append({"start": a[0], "end": b[1], "reason": f"연속 두 프레이즈 소리 유사 {sim:.2f} (반복 의심)"})

    lyr = None
    if lyrics_path:
        lyr = parse_lyrics(Path(lyrics_path).read_text(encoding="utf-8"))
        n_main = sum(l["syllables"] for l in lyr)
        n_paren = sum(l["paren_syllables"] for l in lyr)
        ratio = total_on / max(n_main, 1)
        r.metrics.update({"lyrics_lines": len(lyr), "lyrics_syllables": n_main,
                          "lyrics_paren_syllables": n_paren,
                          "detected_to_lyrics_ratio": round(ratio, 2)})
        r.apply(rules["lyrics_ratio_min"], ratio)
        r.apply(rules["lyrics_ratio_max"], ratio)
        if n_paren:
            r.notes.append(f"괄호 안 음절 {n_paren}개는 코러스로 불릴 수 있어 비율 계산에서 뺌.")
    else:
        r.notes.append("가사 파일이 없어 누락·반복은 소리 패턴으로만 추정함.")

    asr, why = try_asr(v, sr, asr_model)
    if asr is None:
        r.metrics["asr"] = why
        r.notes.append(f"음성 인식 미실행 ({why}). 가사 내용 대조는 하지 않음.")
        r.escalate("REVIEW")
    else:
        asr_rates = []
        for seg in asr:
            n = len(HANGUL.findall(seg["text"]))
            d = seg["end"] - seg["start"]
            if d >= 1.0 and n:
                asr_rates.append(n / d)
        r.metrics["asr_segments"] = len(asr)
        r.metrics["asr_text"] = " / ".join(s["text"] for s in asr)[:2000]
        if asr_rates:
            r.metrics["asr_syllables_per_s_p90"] = round(float(np.percentile(asr_rates, 90)), 2)
        if lyr:
            al = align_asr_to_lyrics(asr, lyr, c)
            r.metrics["asr_alignment"] = al
            r.apply(rules["asr_lyric_recall_min"], al["lyric_syllable_recall_pct"])
            for line in al["missing_lines"]:
                r.segments.append({"start": None, "end": None, "reason": f"가사 줄 누락 의심: {line}"})
            for x in al["extra_repeats"]:
                r.segments.append({"start": None, "end": None,
                                   "reason": f"반복 의심: '{x['line']}' 가사 {x['expected']}회, 인식 {x['heard']}회"})
            if al["missing_lines"] or al["extra_repeats"]:
                r.escalate("REVIEW")
    r.summary = (f"프레이즈 {len(ph)}개, 검출 음절 약 {total_on}개, 초당 음절 중앙값 "
                 f"{r.metrics['syllables_per_s_median']} (상위 10% {r.metrics['syllables_per_s_p90']})"
                 + (f", 가사 음절 대비 {r.metrics['detected_to_lyrics_ratio']}배" if lyr else ""))
    r.notes.append("음절 수는 소리 시작점 검출로 낸 추정치. 연음·긴 모음은 적게, 자음 파열은 많게 셀 수 있음.")
    return r
