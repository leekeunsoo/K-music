"""[CPU] 샘플곡 vs 생성곡 비교: 반주(템포·조성·대역·타악기 규칙성)와 보컬(음역·발성·숨·쉼·자음 선명도).
usage: python3 sample_compare.py --sep <분리폴더> name1:mix1.wav name2:mix2.wav ...
분리 폴더에 <이름>_(Vocals)_*.wav, <이름>_(Instrumental)_*.wav 가 있어야 함.
"""
import argparse, glob, json, os, sys
import numpy as np, librosa
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from register_check import analyze as reg
from vocal_realism import analyze as real

KEYS = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def key_est(y, sr):
    c = librosa.feature.chroma_cqt(y=y, sr=sr).mean(1)
    best = max(((np.corrcoef(np.roll(p, k), c)[0, 1], f"{KEYS[k]} {m}") for p, m in ((MAJ, 'major'), (MIN, 'minor')) for k in range(12)))
    return best[1]


def band_db(y, sr):
    S = np.abs(librosa.stft(y, n_fft=4096, hop_length=1024)) ** 2; f = librosa.fft_frequencies(sr=sr, n_fft=4096)
    tot = S.sum()
    bands = {"저음 <150": (20, 150), "중저 150-500": (150, 500), "중음 500-2k": (500, 2000), "중고 2k-6k": (2000, 6000), "고음 6k+": (6000, 20000)}
    return {k: round(10 * np.log10(S[(f >= a) & (f < b)].sum() / tot + 1e-12), 1) for k, (a, b) in bands.items()}


def tick(y, sr):
    """고음 타악기(탁탁) 규칙성: 3kHz 이상 타악 성분 onset envelope의 자기상관 최대값(0~1)과 세기."""
    _, P = librosa.effects.hpss(y)
    Ph = librosa.effects.preemphasis(P)
    S = np.abs(librosa.stft(Ph, n_fft=2048, hop_length=512)); f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    env = np.maximum(0, np.diff(S[f > 3000].sum(0)))
    env = (env - env.mean()) / (env.std() + 1e-9)
    ac = np.correlate(env, env, 'full')[len(env) - 1:]; ac /= ac[0]
    lo, hi = int(0.2 * sr / 512), int(1.5 * sr / 512)
    k = lo + int(np.argmax(ac[lo:hi]))
    perc_db = 10 * np.log10((P ** 2).sum() / ((y ** 2).sum() + 1e-12))
    return dict(tick_periodicity=round(float(ac[k]), 2), tick_period_s=round(k * 512 / sr, 3), percussive_share_db=round(float(perc_db), 1))


def phrases(v, sr):
    r = librosa.feature.rms(y=v, frame_length=2048, hop_length=512)[0]; db = 20 * np.log10(r + 1e-9)
    act = db > np.percentile(db, 95) - 25; hop = 512 / sr
    idx = np.where(act)[0]
    if not len(idx): return {}
    a = act[idx[0]:idx[-1] + 1]
    runs, cur, val = [], 0, a[0]
    for x in a:
        if x == val: cur += 1
        else: runs.append((val, cur * hop)); val, cur = x, 1
    runs.append((val, cur * hop))
    sing = [d for v_, d in runs if v_ and d > 0.3]; rest = [d for v_, d in runs if not v_ and d > 0.25]
    span = len(a) * hop
    return dict(phrase_med_s=round(float(np.median(sing)), 2) if sing else None, rest_med_s=round(float(np.median(rest)), 2) if rest else None,
                rests_per_min=round(len(rest) / span * 60, 1), rest_share=round(sum(rest) / span, 2))


def consonant(v, sr):
    S = np.abs(librosa.stft(v, n_fft=2048, hop_length=512)) ** 2; f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    e = S.sum(0); on = e > np.percentile(e, 60)
    hf = S[(f > 3000) & (f < 8000)][:, on].sum(); body = S[(f > 100) & (f < 1000)][:, on].sum()
    return round(float(10 * np.log10(hf / body + 1e-12)), 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sep", required=True); ap.add_argument("items", nargs="+")
    a = ap.parse_args(); out = {}
    for it in a.items:
        name, mix = it.split(":", 1)
        voc = glob.glob(os.path.join(a.sep, glob.escape(name) + "_(Vocals)*.wav"))[0]
        ins = glob.glob(os.path.join(a.sep, glob.escape(name) + "_(Instrumental)*.wav"))[0]
        y, sr = librosa.load(ins, sr=22050, mono=True); v, _ = librosa.load(voc, sr=22050, mono=True)
        tempo = float(np.atleast_1d(librosa.beat.beat_track(y=y, sr=sr)[0])[0])
        d = dict(tempo=round(tempo, 1), key=key_est(y, sr), **{"반주_" + k: x for k, x in band_db(y, sr).items()}, **tick(y, sr))
        d.update(phrases(v, sr)); d["consonant_hf_db"] = consonant(v, sr)
        r = dict(reg(voc, 0, None, name)); r.update(real(voc, 0, None, name))
        for k in ("f0_median_hz", "high_note_ratio_E4", "h1h2_db_low_notes", "h1h2_db_high_notes", "drone_frac_of_voiced", "vib_extent_cents_med", "breath_rel_db_med", "brightness_per_db"):
            d[k] = r.get(k)
        out[name] = d
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
