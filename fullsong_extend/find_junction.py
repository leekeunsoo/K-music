"""합격 짧은 곡을 완곡으로 늘릴 때 repaint 시작점(이음 지점)을 CPU로 고른다.

원리: 곡 끝의 마무리(엔딩) 직전, 보컬이 가장 작아지는 구절 사이 틈을 찾는다.
엔딩부터 이어 그리면 모델이 '끝난 곡'을 이어 붙이므로 엔딩 앞에서 시작한다.
requirements: numpy, librosa
usage: python3 find_junction.py <원곡 mix> --vocal <분리 보컬> --bpm 76   (마디 경계 모드, 권장)
       python3 find_junction.py <원곡 mix> [--vocal <분리 보컬>]           (구절 틈 모드)
"""
import argparse, json, sys
import numpy as np, librosa

def find(mix, vocal=None, search=45.0, tail_guard=4.0, min_gap_db=-10.0, sr=22050, hop=220):
    y, _ = librosa.load(mix, sr=sr)
    total = len(y) / sr
    src = librosa.load(vocal, sr=sr)[0] if vocal else y
    r = 20 * np.log10(librosa.feature.rms(y=src, frame_length=2048, hop_length=hop)[0] + 1e-9)
    rm = 20 * np.log10(librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0] + 1e-9)
    t = np.arange(len(r)) * hop / sr
    k = 30
    s = np.convolve(r, np.ones(k) / k, "same")
    ref = np.percentile(r, 95)
    # 엔딩 감지: 믹스 음량이 마지막에 -10dB 이상 떨어지기 시작하는 시점
    from scipy.ndimage import uniform_filter1d
    sm = uniform_filter1d(rm, 100, mode="nearest")
    ending = total
    for i in range(len(sm) - 1, 0, -1):
        if sm[i] > np.percentile(rm, 90) - 6:
            ending = t[i]; break
    lo, hi = max(0, total - search), min(ending, total) - tail_guard
    cands = []
    for i in range(k, len(s) - k):
        if lo <= t[i] <= hi and s[i] == s[i - k:i + k].min():
            cands.append(dict(time=round(float(t[i]), 2), vocal_rel_db=round(float(s[i] - ref), 1)))
    # 원곡을 최대한 남기려고 '충분히 조용한(min_gap_db 이하) 틈 중 가장 늦은 것'을 고름
    deep = [c for c in cands if c["vocal_rel_db"] <= min_gap_db]
    best = max(deep, key=lambda d: d["time"]) if deep else (min(cands, key=lambda d: d["vocal_rel_db"]) if cands else None)
    cands.sort(key=lambda d: -d["time"])
    return dict(duration=round(total, 2), ending_starts_near=round(float(ending), 2),
                search_window=[round(lo, 2), round(hi, 2)], best=best, min_gap_db=min_gap_db, candidates=cands[:8])




def find_bar(mix, vocal, bpm, beats_per_bar=4, fade_db=-3.0, guard=1.0, sr=22050):
    """마디 경계 이음점. 박자 추적(시작 템포=bpm) → 저음·어택이 가장 강한 위상을 1박으로 → 마디선 목록.
    각 마디선 직전 0.2초의 보컬 무성 비율과 보컬 크기로 점수. 페이드아웃 시작 guard초 전까지만."""
    import parselmouth
    y, _ = librosa.load(mix, sr=sr); v, _ = librosa.load(vocal, sr=sr)
    total = len(y) / sr
    _, beats = librosa.beat.beat_track(y=y, sr=sr, start_bpm=bpm, units="time", tightness=400)
    S = np.abs(librosa.stft(y, n_fft=4096, hop_length=256)); f = librosa.fft_frequencies(sr=sr, n_fft=4096)
    low = S[f < 150].sum(0); tl = np.arange(len(low)) * 256 / sr
    on = librosa.onset.onset_strength(y=y, sr=sr, hop_length=256)
    sc = []
    for ph in range(beats_per_bar):
        idx = np.searchsorted(tl, beats[ph::beats_per_bar]).clip(0, len(low) - 1)
        sc.append(float(np.mean(low[idx]) / np.mean(low) + np.mean(on[idx]) / np.mean(on)))
    bars = beats[int(np.argmax(sc))::beats_per_bar]
    ibi = float(np.median(np.diff(beats)))
    rm = 20 * np.log10(librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0] + 1e-9)
    from scipy.ndimage import uniform_filter1d
    sm = uniform_filter1d(rm, 43, mode="nearest"); tm = np.arange(len(sm)) * 512 / sr
    lvl = np.percentile(rm, 90)
    fade = total
    for i in range(len(sm) - 1, 0, -1):
        if sm[i] > lvl + fade_db:
            fade = float(tm[i]); break
    f0 = parselmouth.Sound(v, sr).to_pitch_ac(time_step=0.01, pitch_floor=75, pitch_ceiling=650,
                                              voicing_threshold=0.45).selected_array["frequency"]
    rv = 20 * np.log10(librosa.feature.rms(y=v, frame_length=1024, hop_length=220)[0] + 1e-9); refv = np.percentile(rv, 95)
    out = []
    for b in bars:
        if b > fade - guard or b < 5:
            continue
        a0, a1 = int((b - 0.2) / 0.01), int(b / 0.01)
        unv = float(np.mean(f0[a0:a1] <= 0)) if a1 <= len(f0) else 0.0
        k0, k1 = int((b - 0.2) * sr / 220), int(b * sr / 220)
        vl = float(np.median(rv[k0:k1]) - refv)
        out.append(dict(bar_time=round(float(b), 3), unvoiced_before=round(unv, 2), vocal_rel_db=round(vl, 1),
                        score=round(unv * 10 - vl / 3, 2)))
    good = [o for o in out if o["unvoiced_before"] >= 0.5]
    best = max(good, key=lambda o: o["bar_time"]) if good else (max(out, key=lambda o: o["score"]) if out else None)
    return dict(duration=round(total, 2), bpm_est=round(60 / ibi, 2), bar_sec=round(ibi * beats_per_bar, 3),
                fade_starts_near=round(fade, 2), best=best, last_bars=out[-6:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mix"); ap.add_argument("--vocal")
    ap.add_argument("--search", type=float, default=45.0); ap.add_argument("--tail-guard", type=float, default=4.0)
    ap.add_argument("--bpm", type=float, help="주면 마디 경계 모드 (--vocal 필요)"); ap.add_argument("--beats-per-bar", type=int, default=4)
    a = ap.parse_args()
    if a.bpm:
        r = find_bar(a.mix, a.vocal, a.bpm, a.beats_per_bar)
    else:
        r = find(a.mix, a.vocal, a.search, a.tail_guard)
    print(json.dumps(r, ensure_ascii=False, indent=1))
