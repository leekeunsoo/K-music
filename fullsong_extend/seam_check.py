"""연장본 검증 (CPU): ① 원본 보존 구간 PCM 동일성 ② 연결부 음색 변화 ③ 박자 연속성 ④ 음량 튐 ⑤ 가사 중복·누락(Whisper 결과 연동).
usage:
  python3 seam_check.py --src K01_src48k.wav --out 연장본.wav --junction 70.751 --bpm 76 \
      [--whisper whisper.json --lyrics 가사.txt]
판정은 PASS / FAIL / REVIEW. FAIL은 코드상 확실한 기준(PCM 동일성)에만 쓰고, 나머지는 기준값 미검증이라 REVIEW까지만.
PCM 동일성 전제(코드 확인): repaint_mode가 aggressive가 아니면 보존 구간을 원본 파형으로 교체(repaint_waveform_splice.py),
  교체 구간 = [0, junction - wav_crossfade). enable_normalization=True면 이후 전체 음량이 바뀌어 동일성이 깨짐.
"""
import argparse, difflib, json, re
import numpy as np
import soundfile as sf
import librosa

LSB = 1.0 / 32768


def pcm_identity(src, out, junction, crossfade=0.05):
    a, sra = sf.read(src, dtype="float32", always_2d=True); b, srb = sf.read(out, dtype="float32", always_2d=True)
    if sra != srb:
        return dict(status="FAIL", detail=f"샘플레이트 다름 {sra} vs {srb}")
    n = int((junction - crossfade) * sra)
    n = min(n, len(a), len(b))
    ch = min(a.shape[1], b.shape[1])
    d = np.abs(a[:n, :ch] - b[:n, :ch])
    exact = float(np.mean(d == 0)); within1 = float(np.mean(d <= LSB * 1.01))
    gain = float(np.sum(a[:n, :ch] * b[:n, :ch]) / (np.sum(a[:n, :ch] ** 2) + 1e-12))
    st = "PASS" if within1 == 1.0 else "FAIL"
    return dict(status=st, samples=int(n), seconds=round(n / sra, 3), exact_ratio=round(exact, 6),
                within_1lsb_ratio=round(within1, 6), max_diff_lsb=round(float(d.max() / LSB), 2),
                gain_vs_src_db=round(20 * np.log10(abs(gain) + 1e-12), 3),
                hint=None if st == "PASS" else ("전체 음량이 바뀜: enable_normalization=False로 다시" if abs(gain - 1) > 1e-3 else "보존 구간이 원본과 다름: repaint_mode·src 파일 확인"))


def _mfcc_win(y, sr, t0, t1):
    seg = y[int(t0 * sr):int(t1 * sr)]
    return librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=20)[1:].mean(1) if len(seg) > sr // 2 else None


def timbre_seam(out, junction, win=4.0, sr=22050, vocal=None, vocal_offset=0.0):
    """이음 직전·직후 창의 MFCC 차이를, 보존 구간 안에서 같은 간격 인접 창 차이들과 비교.
    vocal: 연장본의 분리 보컬(권장). vocal_offset: 보컬 파일이 연장본의 몇 초부터 잘린 것인지."""
    y, _ = librosa.load(vocal or out, sr=sr)
    off = vocal_offset if vocal else 0.0
    J = junction - off
    base = []
    for tt in np.arange(win, J - win - 1, 1.0):
        p, q = _mfcc_win(y, sr, tt - win, tt), _mfcc_win(y, sr, tt, tt + win)
        if p is not None and q is not None:
            base.append(np.linalg.norm(p - q))
    p, q = _mfcc_win(y, sr, J - win - 0.5, J - 0.5), _mfcc_win(y, sr, J + 0.5, J + win + 0.5)
    seam = float(np.linalg.norm(p - q)) if p is not None and q is not None else None
    if seam is None or len(base) < 5:
        return dict(status="REVIEW", detail="창 부족")
    pct = float(np.mean(np.array(base) < seam))
    return dict(status="PASS" if pct <= 0.9 else "REVIEW", seam_distance=round(seam, 2),
                baseline_median=round(float(np.median(base)), 2), baseline_p90=round(float(np.percentile(base, 90)), 2),
                percentile_in_baseline=round(pct, 2), source="vocal" if vocal else "mix")


def beat_seam(out, junction, bpm, sr=22050, span=12.0, hop=128):
    """박 위상 연속성: 주기 P=60/bpm 고정, 이음 전·후 각 span초의 어택 강도로 박 위상을 따로 구해 차이를 봄.
    템포 자체 변화는 전·후 각각 자기상관으로 추정."""
    y, _ = librosa.load(out, sr=sr, offset=max(0, junction - span), duration=2 * span)
    t0 = max(0, junction - span)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    t = np.arange(len(env)) * hop / sr + t0
    P = 60.0 / bpm

    Pb = P * 4  # 마디 단위로 접어 리듬 패턴을 비교 (트로트의 뒷박 강세로 박 단위 위상이 흔들리는 문제 회피)
    NB = 128

    def fold(mask):
        e, tt = env[mask], t[mask]
        bins = (((tt - junction) % Pb) / Pb * NB).astype(int) % NB
        pat = np.bincount(bins, weights=e, minlength=NB) / (np.bincount(bins, minlength=NB) + 1e-9)
        return pat - pat.mean()

    def tempo(mask):
        e = env[mask] - env[mask].mean(); ac = np.correlate(e, e, "full")[len(e) - 1:]
        lags = np.arange(len(ac)) * hop / sr; ok = (lags > 60 / (bpm * 1.25)) & (lags < 60 / (bpm * 0.8))
        return 60.0 / lags[ok][np.argmax(ac[ok])]

    pre = (t > junction - span) & (t < junction - 0.3); post = (t > junction + 0.3) & (t < junction + span)
    f1, f2 = fold(pre), fold(post)
    xc = np.array([np.dot(f1, np.roll(f2, -k)) for k in range(NB)])
    k = int(np.argmax(xc)); k = k - NB if k > NB // 2 else k
    d = k / NB * Pb
    sim = float(np.max(xc) / (np.linalg.norm(f1) * np.linalg.norm(f2) + 1e-9))
    b1, b2 = tempo(pre), tempo(post)
    ok = abs(d) * 1000 <= 150 and abs(b1 - b2) <= 1.5  # CPU 모의 시험에서 이음 없는 경우에도 ~100ms 오차가 나와 150ms로 둠(실험 기능)
    if sim < 0.6:
        return dict(status="REVIEW", detail="이음 전·후 리듬 패턴이 달라 위상 판단 불가 (실험 기능)",
                    bpm_before=round(float(b1), 2), bpm_after=round(float(b2), 2), bar_pattern_similarity=round(sim, 2))
    return dict(status="PASS" if ok else "REVIEW", bpm_before=round(float(b1), 2), bpm_after=round(float(b2), 2),
                phase_shift_ms=round(float(d) * 1000, 1), bar_pattern_similarity=round(sim, 2))


def level_seam(out, junction, sr=22050):
    y, _ = librosa.load(out, sr=sr)
    r = 20 * np.log10(librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0] + 1e-9)
    t = np.arange(len(r)) * 512 / sr
    pre = np.median(r[(t > junction - 3) & (t < junction - 0.3)]); post = np.median(r[(t > junction + 0.3) & (t < junction + 3)])
    step = np.abs(np.diff(r[(t > junction - 0.3) & (t < junction + 0.3)]))
    mx = float(step.max()) if len(step) else 0.0
    return dict(status="PASS" if abs(post - pre) <= 3 and mx <= 6 else "REVIEW",
                change_db=round(float(post - pre), 1), max_step_db=round(mx, 1))


def _norm(s):
    return re.sub(r"[^\uac00-\ud7a3a-zA-Z0-9]", "", s)


def lyrics_seam(whisper_json, lyrics_txt, junction):
    """Whisper 결과(JSON: {"segments":[{"start","end","text"}...]} 또는 segments 리스트)와 가사를 대조.
    가사 각 줄을 전사문 위에서 순서대로 찾고, 두 번 이상 불린 줄·안 불린 줄·이음 지점을 걸친 줄을 보고."""
    w = json.load(open(whisper_json, encoding="utf-8"))
    segs = w["segments"] if isinstance(w, dict) else w
    lines = [l.strip() for l in open(lyrics_txt, encoding="utf-8").read().splitlines()
             if l.strip() and not l.strip().startswith("[")]
    lines = [re.sub(r"\s*\(([^)]*)\)", r" \1", l) for l in lines]
    # 전사문을 글자 단위 시간축으로 펼침
    chars, times = [], []
    for s in segs:
        txt = _norm(s.get("text", ""))
        for i, ch in enumerate(txt):
            chars.append(ch); times.append(s["start"] + (s["end"] - s["start"]) * (i + 0.5) / max(1, len(txt)))
    hyp = "".join(chars)
    found = []
    for li, line in enumerate(lines):
        L = _norm(line)
        if not L:
            continue
        hits = []
        for st in range(0, max(1, len(hyp) - len(L) + 1)):
            r = difflib.SequenceMatcher(None, L, hyp[st:st + len(L)]).ratio()
            if r >= 0.75:
                hits.append((st, r))
        # 겹치는 후보 정리
        kept = []
        for st, r in sorted(hits, key=lambda x: -x[1]):
            if all(abs(st - k[0]) >= len(L) * 0.6 for k in kept):
                kept.append((st, r))
        kept.sort()
        found.append(dict(line_no=li + 1, text=line, times=[round(times[st], 2) for st, _ in kept],
                          best_ratio=round(max([r for _, r in kept], default=0), 2)))
    # 가사 안에 비슷한 줄(유사도 0.75 이상)이 몇 번 있는지 = 기대 횟수
    norm = [_norm(l) for l in lines]
    for f in found:
        L = _norm(f["text"])
        f["expected"] = sum(1 for m in norm if m and difflib.SequenceMatcher(None, L, m).ratio() >= 0.75)
    missing = [f for f in found if not f["times"]]
    dup = [f for f in found if len(f["times"]) > f["expected"] and len(_norm(f["text"])) >= 8]  # 짧은 줄은 다른 줄 안에서도 잡혀 제외
    cross = [f for f in found if any(abs(t - junction) < 2.0 for t in f["times"])]
    st = "PASS" if not missing and not dup else "REVIEW"
    return dict(status=st, lines=len(found), missing=[(f["line_no"], f["text"]) for f in missing],
                sung_more_than_expected=[(f["line_no"], f["text"], f["times"], f["expected"]) for f in dup],
                near_junction=[(f["line_no"], f["text"], f["times"]) for f in cross],
                note="가사에 원래 여러 번 있는 줄은 그 횟수까지 정상. 유사도 0.75 기준은 미검증")


def run(a):
    res = dict(junction=a.junction)
    if a.src:
        res["pcm_identity"] = pcm_identity(a.src, a.out, a.junction, a.crossfade)
    res["timbre"] = timbre_seam(a.out, a.junction, vocal=a.out_vocal, vocal_offset=a.out_vocal_offset)
    if a.bpm:
        res["beat"] = beat_seam(a.out, a.junction, a.bpm)
    res["level"] = level_seam(a.out, a.junction)
    if a.whisper and a.lyrics:
        res["lyrics"] = lyrics_seam(a.whisper, a.lyrics, a.junction)
    sts = [v["status"] for v in res.values() if isinstance(v, dict) and "status" in v]
    res["overall"] = "FAIL" if "FAIL" in sts else ("REVIEW" if "REVIEW" in sts else "PASS")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src"); ap.add_argument("--out", required=True); ap.add_argument("--out-vocal", help="연장본 분리 보컬 (음색 비교 권장)"); ap.add_argument("--out-vocal-offset", type=float, default=0.0)
    ap.add_argument("--junction", type=float, required=True); ap.add_argument("--crossfade", type=float, default=0.05)
    ap.add_argument("--bpm", type=float); ap.add_argument("--whisper"); ap.add_argument("--lyrics")
    print(json.dumps(run(ap.parse_args()), ensure_ascii=False, indent=1))
