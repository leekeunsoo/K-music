"""보컬 리얼리티 지표 (CPU 전용). 분리된 보컬 트랙을 입력으로 받는다.

requirements: numpy, librosa, praat-parselmouth
usage: python3 vocal_realism.py <vocal.wav> [--start 0] [--end 0(=끝)] [--label 이름]
출력: JSON. 임계값 판정은 하지 않음 (기준값 미검증). compare()로 기준 음원 대비 차이를 계산.
"""
import argparse, json, sys
import numpy as np
import librosa
import parselmouth

SR = 22050
H = 0.01  # 10 ms


def _runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def analyze(path, start=0.0, end=None, label=None):
    dur = None if not end else end - start
    y, _ = librosa.load(path, sr=SR, mono=True, offset=start, duration=dur)
    snd = parselmouth.Sound(y, SR)
    f0 = snd.to_pitch_ac(time_step=H, pitch_floor=75, pitch_ceiling=900,
                         voicing_threshold=0.45).selected_array["frequency"]
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=220, win_length=1024)) ** 2
    fq = librosa.fft_frequencies(sr=SR, n_fft=2048)
    n = min(len(f0), S.shape[1]); f0 = f0[:n]; S = S[:, :n]
    v = f0 > 0
    c = np.where(v, 1200 * np.log2(np.maximum(f0, 1) / 55.0), np.nan)

    # 고정음(사람 목소리로 보기 어려운 1.5초 이상 흔들림 12 cent 미만)
    drone = np.zeros(n, bool)
    for i in range(0, max(0, n - 150), 10):
        seg = c[i:i + 150]
        if np.mean(~np.isnan(seg)) > 0.95 and np.nanstd(seg) < 12:
            drone[i:i + 150] = True
    sing = v & ~drone & (f0 > 80) & (f0 < 650)
    runs = [(a, b) for a, b in _runs(sing) if b - a >= 3]
    sung_s = sing.sum() * H
    out = dict(label=label or path, start=start, end=end, sung_sec=round(float(sung_s), 1),
               drone_frac_of_voiced=round(float(drone[v].mean()), 3) if v.any() else None)
    if sung_s < 5:
        out["note"] = "가창 구간이 5초 미만이라 지표 생략"
        return out

    def band(a, b, m):
        return S[(fq >= a) & (fq < b)][:, m].sum(0) + 1e-12

    # 1) 비브라토 폭·평평함·기계적 규칙성
    ext, flat, period_cv, amp_cv, onset_ratio = [], [], [], [], []
    for a, b in runs:
        if b - a < 45:
            continue
        cc = c[a:b]; w = 25
        tr = np.convolve(cc, np.ones(w) / w, "valid"); r = cc[w // 2:w // 2 + len(tr)] - tr
        for x in range(0, len(tr) - 40, 20):
            if abs(tr[x + 39] - tr[x]) < 60:
                rr = r[x:x + 40]
                ext.append((np.percentile(rr, 95) - np.percentile(rr, 5)) / 2)
                flat.append(np.std(rr) < 8)
        if b - a >= 60 and abs(tr[-1] - tr[0]) < 80:
            zc = np.where(np.diff(np.sign(r)) != 0)[0]
            if len(zc) >= 6:
                half = np.diff(zc) * H
                ok = (half > 0.05) & (half < 0.15)  # 3.3~10 Hz
                if ok.mean() > 0.7:
                    period_cv.append(np.std(half[ok]) / np.mean(half[ok]))
                    amps = [np.max(np.abs(r[zc[k]:zc[k + 1] + 1])) for k in range(len(zc) - 1)]
                    amp_cv.append(np.std(amps) / (np.mean(amps) + 1e-9))
                    q = len(r) // 4
                    onset_ratio.append(np.std(r[:q]) / (np.std(r[q:]) + 1e-9))
    med = lambda a, d=1: round(float(np.median(a)), d) if len(a) else None
    out.update(vib_extent_cents_med=med(ext), flat_note_frac=med([np.mean(flat)], 3) if flat else None,
               vib_period_cv_med=med(period_cv, 3), vib_amp_cv_med=med(amp_cv, 3),
               vib_onset_ratio_med=med(onset_ratio, 2), vib_notes=len(period_cv))

    # 2) 낭독톤 지표: 지속음 비율, 구절 내 음역, 유성 연속 길이
    sustained = 0
    for a, b in runs:
        cc = c[a:b]
        for x in range(0, len(cc) - 30, 10):
            if np.nanstd(cc[x:x + 30]) < 35:
                sustained += 1
    phrases, cur = [], None
    for a, b in runs:
        if cur and a - cur[1] < 25:
            cur = (cur[0], b)
        else:
            if cur: phrases.append(cur)
            cur = (a, b)
    if cur: phrases.append(cur)
    pr = [(np.nanpercentile(c[a:b], 90) - np.nanpercentile(c[a:b], 10)) / 100 for a, b in phrases if b - a >= 100]
    out.update(sustained_ratio=round(float(sustained * 0.1 / sung_s), 3),
               phrase_range_semitones_med=med(pr), voiced_run_ms_med=med([(b - a) * 10 for a, b in runs], 0),
               phrases=len(phrases))

    # 3) 벌스-후렴 대비: 3초 창 단위 크기·밝기·음높이 결합
    lvl, tilt, pit = [], [], []
    for s in range(0, n - 300, 150):
        m = np.zeros(n, bool); m[s:s + 300] = sing[s:s + 300]
        if m.sum() < 100: continue
        lvl.append(10 * np.log10(np.mean(S[:, m].sum(0))))
        tilt.append(10 * np.log10(np.median(band(2000, 5000, m) / band(200, 1000, m))))
        pit.append(np.nanmedian(c[m]) / 100)
    lvl, tilt, pit = map(np.array, (lvl, tilt, pit))
    if len(lvl) >= 6:
        out.update(level_range_db_p90_p10=round(float(np.percentile(lvl, 90) - np.percentile(lvl, 10)), 1),
                   brightness_per_db=round(float(np.polyfit(lvl, tilt, 1)[0]), 3),
                   semitone_per_db=round(float(np.polyfit(lvl, pit, 1)[0]), 3),
                   windows=len(lvl))

    # 4) 공명·숨결
    m = sing
    hf = S[(fq >= 5000) & (fq < 10000)][:, m] + 1e-12
    out.update(nasal_250_vs_1k_db=round(float(10 * np.log10(np.median(band(200, 320, m) / band(700, 1300, m)))), 1),
               presence_1_4k_vs_150_600_db=round(float(10 * np.log10(np.median(band(1000, 4000, m) / band(150, 600, m)))), 1),
               hf_flatness_5_10k=round(float(np.median(np.exp(np.mean(np.log(hf), 0)) / np.mean(hf, 0))), 3))
    tot = 10 * np.log10(S.sum(0) + 1e-12); ref = np.median(tot[sing])
    gaps = [(b1, a2) for (a1, b1), (a2, b2) in zip(runs[:-1], runs[1:]) if 25 <= a2 - b1 <= 150]
    br = [np.max(10 * np.log10(band(1500, 6000, np.r_[g0:g1]))) - ref for g0, g1 in gaps]
    out.update(breath_rel_db_med=med(br), phrase_breaks_per_min=round(len(gaps) / (n * H) * 60, 1))
    return out


METRIC_DIRECTION = {  # 기준(reference)과의 차이를 어떻게 읽는지. 판정 아님
    "vib_extent_cents_med": "기준과 가까울수록 좋음",
    "flat_note_frac": "기준보다 크게 높으면 평평(기계적)",
    "vib_period_cv_med": "기준보다 크게 낮으면 비브라토가 기계처럼 규칙적",
    "vib_amp_cv_med": "기준보다 크게 낮으면 비브라토 폭이 기계처럼 일정",
    "vib_onset_ratio_med": "1에 가까우면 음 시작부터 비브라토(사람은 보통 1 미만: 곧게 시작해 흔들림)",
    "sustained_ratio": "기준보다 크게 낮으면 낭독톤 의심",
    "phrase_range_semitones_med": "기준보다 크게 좁으면 낭독톤 의심",
    "level_range_db_p90_p10": "작으면 벌스·후렴 대비 부족",
    "brightness_per_db": "0 이하면 커져도 음색이 안 바뀜(볼륨만 키운 소리)",
    "semitone_per_db": "양수가 자연스러움(클라이맥스가 높고 큼)",
    "nasal_250_vs_1k_db": "기준보다 크게 높으면 먹먹·비음",
    "breath_rel_db_med": "기준보다 크게 낮으면 숨소리 부족",
    "drone_frac_of_voiced": "0이 정상",
}


def compare(target, reference):
    rows = {}
    for k, note in METRIC_DIRECTION.items():
        a, b = target.get(k), reference.get(k)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            rows[k] = dict(target=a, reference=b, diff=round(a - b, 3), how_to_read=note)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path"); ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=0.0); ap.add_argument("--label")
    ap.add_argument("--ref", help="기준 보컬 파일"); ap.add_argument("--ref-start", type=float, default=0.0)
    ap.add_argument("--ref-end", type=float, default=0.0)
    a = ap.parse_args()
    t = analyze(a.path, a.start, a.end or None, a.label)
    res = dict(target=t)
    if a.ref:
        r = analyze(a.ref, a.ref_start, a.ref_end or None, "reference")
        res.update(reference=r, comparison=compare(t, r))
    json.dump(res, sys.stdout, ensure_ascii=False, indent=1)
