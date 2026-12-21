"""가성(팔세토)·흉성 경향 지표 (CPU). 분리 보컬 입력.
- H1-H2: 1배음과 2배음 크기 차(dB). 가성은 1배음이 강하고 위 배음이 약해 값이 큼(문헌상 경향, 기준값 미검증)
- 고음 비율: 남성 기준 E4(330Hz) 이상에서 부른 시간 비율
- 고음에서의 H1-H2: 높은 음을 진성(벨팅)으로 내는지 가성으로 내는지
usage: python3 register_check.py <vocal.wav> [--start --end --label]
"""
import argparse, json
import numpy as np, librosa, parselmouth

SR = 22050


def analyze(path, start=0.0, end=None, label=None):
    y, _ = librosa.load(path, sr=SR, offset=start, duration=None if not end else end - start)
    f0 = parselmouth.Sound(y, SR).to_pitch_ac(time_step=0.01, pitch_floor=75, pitch_ceiling=650,
                                              voicing_threshold=0.45).selected_array["frequency"]
    S = np.abs(librosa.stft(y, n_fft=4096, hop_length=220, win_length=2048))
    fq = librosa.fft_frequencies(sr=SR, n_fft=4096)
    n = min(len(f0), S.shape[1]); f0 = f0[:n]; S = S[:, :n]
    lv = 20 * np.log10(S.sum(0) + 1e-9); ok = (f0 > 80) & (f0 < 650) & (lv > np.percentile(lv, 40))
    h12, ff = [], []
    for i in np.where(ok)[0]:
        f = f0[i]
        def peak(h):
            m = (fq > h * f * 0.94) & (fq < h * f * 1.06)
            return 20 * np.log10(S[m, i].max() + 1e-9)
        h12.append(peak(1) - peak(2)); ff.append(f)
    h12, ff = np.array(h12), np.array(ff)
    hi = ff >= 330
    return dict(label=label or path, frames=int(len(ff)), f0_median_hz=round(float(np.median(ff)), 1),
                f0_p95_hz=round(float(np.percentile(ff, 95)), 1), high_note_ratio_E4=round(float(hi.mean()), 3),
                h1h2_db_median=round(float(np.median(h12)), 1),
                h1h2_db_high_notes=round(float(np.median(h12[hi])), 1) if hi.sum() > 20 else None,
                h1h2_db_low_notes=round(float(np.median(h12[~hi])), 1) if (~hi).sum() > 20 else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("path"); ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--end", type=float, default=0); ap.add_argument("--label")
    a = ap.parse_args(); print(json.dumps(analyze(a.path, a.start, a.end or None, a.label), ensure_ascii=False))
