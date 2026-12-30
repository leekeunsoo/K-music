"""사용 금지 (2026-12-30, 대표 청취 불합격: "기계음에 떠듬 떠듬 로보트냐"). 말하는 AI 목소리를 악보에 맞춰 늘이거나 이어 붙여
부르게 하는 방식은 앞으로 쓰지 않는다. 기록으로만 남긴다. 개선이나 추가 시험도 하지 않는다.

TEST 03: 독립 가창 30초 시험과 창법 제어 시험.

    python3 test03.py 작업폴더 결과폴더

작업폴더: seg.json(줄마다 음표와 음절), takes.json(줄마다 고른 말소리 파일), w2v/, vb_chiaki/의 마무리 합성기
"""
import json
import os
import sys

import librosa
import numpy as np
import pyworld as pw
import soundfile as sf

import k_sing as K

KEY = -22
PLAIN = dict(on=False, body=2.)
SONG = dict(on=True, body=2., tension=.45, phrase_db=4., vib_cents=40, vib_hz=5.3, vib_start=.45, kkeok_semitones=1.5, kkeok_ms=140,
            scoop_semitones=1., scoop_ms=110)
CONTROL = [  # 이름, 창법
    ("기본", dict(on=False)), ("꺾기", dict(on=True, plan=dict(kkeok=[8], scoop=[], vib=[]), kkeok_semitones=2.5, kkeok_ms=170, tension=0, phrase_db=0)),
    ("비브라토", dict(on=True, plan=dict(kkeok=[], scoop=[], vib=[8]), vib_cents=70, vib_start=.3, tension=0, phrase_db=0)),
    ("여리게", dict(on=False, gain=-7., base_tension=-.8, base_breath=.6)), ("세게", dict(on=False, gain=3., base_tension=1.)),
    ("굵게", dict(on=False, formant=.92, body=5.))]


def room(x):
    """두 곡에 똑같이 넣는 아주 옅은 울림."""
    from scipy.signal import fftconvolve
    r = np.random.default_rng(1)
    n = int(1.1 * K.SR)
    h = r.standard_normal(n) * np.exp(-np.arange(n) / K.SR * 6.5) * np.clip(np.arange(n) / (.02 * K.SR), 0, 1)
    h = np.convolve(h, np.ones(6) / 6, "same")
    w = fftconvolve(x, h / np.sqrt((h ** 2).sum()))[:len(x)]
    return x + .11 * w


def save(path, x, lufs=-18.):
    x = np.convolve(x, [1], "same") - np.mean(x)
    e = librosa.feature.rms(y=x)[0]
    x = x * 10 ** (lufs / 20) / np.sqrt(np.mean(e[e > e.max() * .1] ** 2))
    p = np.abs(x).max()
    sf.write(path, x * min(1, .89 / p), K.SR)


def measure(x, notes, t0):
    """만든 소리에서 떨림 빠르기와 폭, 꺾기 폭, 크기, 1배음과 2배음 차이를 다시 잰다."""
    f, t = pw.harvest(x.astype(np.float64), K.SR, f0_floor=60, f0_ceil=450, frame_period=5)
    a, d, n = notes[-1]
    m = (t > a - t0 + .05) & (t < a - t0 + d - .08) & (f > 0)
    c = 1200 * np.log2(f[m] / (440 * 2 ** ((n + KEY - 69) / 12)))
    y = c[len(c) // 2:] - np.median(c[len(c) // 2:])
    S = np.abs(np.fft.rfft(y * np.hanning(len(y)), 4096))
    q = np.fft.rfftfreq(4096, .005)
    b = (q > 3) & (q < 9)
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    F = np.fft.rfftfreq(len(x), 1 / K.SR)
    bd = lambda u, v: 10 * np.log10(X[(F >= u) & (F < v)].sum())
    return dict(음정_중앙_센트=round(float(np.median(c))), 최고_센트=round(float(c.max())), 최저_센트=round(float(c.min())),
                떨림_Hz=round(float(q[b][np.argmax(S[b])]), 1), 떨림_폭_센트=round(float(np.std(y) * 2 ** .5)),
                크기_dB=round(float(20 * np.log10(np.sqrt(np.mean(x ** 2)))), 1), 밝기_dB=round(float(bd(1500, 5000) - bd(80, 800)), 1))


def main(root, dst):
    os.makedirs(dst, exist_ok=True)
    seg, take = json.load(open(f"{root}/seg.json")), json.load(open(f"{root}/takes.json"))
    al = K.Aligner(f"{root}/w2v")
    src = []
    for k, o in enumerate(seg):
        y, sr = sf.read(f"{root}/{take[k]}")
        src.append((y, sr, al(librosa.resample(y, orig_sr=sr, target_sr=16000), o["syl"])[0]))
    end = seg[-1]["notes"][-1]
    voc = K.Vocoder(f"{root}/vb_chiaki/Chiaki/dsvocoder/chiaki_vocoder_2026.12.2.onnx")
    for name, st, v in (("1_악보대로", PLAIN, None), ("2_창법넣음", SONG, None), ("1n", PLAIN, voc), ("2n", SONG, voc)):
        out = np.zeros(int((end[0] + end[1] + 1.4) * K.SR))
        for k, (o, (y, sr, t)) in enumerate(zip(seg, src)):
            s = dict(st)
            if st["on"]:                       # 1절은 여리게, 후렴은 힘 있게. 꺾기는 정한 자리에만
                s.update(gain=-2. if k < 4 else 1.5, base_tension=-.25 if k < 4 else .35, base_breath=.2 if k < 4 else 0)
                pl = K_plan(o)
                s["plan"] = {**pl, "kkeok": pl["kkeok"] if k in (1, 3, 5) else [], "scoop": pl["scoop"] if k in (2, 4) else []}
            x, t0, _ = K.line(y, sr, t, o["notes"], o["syl"], style=s, voc=v, key=KEY)
            a = max(0, int(t0 * K.SR))
            out[a:a + len(x)] += x[:len(out) - a]
        save(f"{dst}/{name}.wav", room(out))
        save(f"{dst}/{name}_울림없음.wav", out)
    o, (y, sr, t) = seg[2], src[2]
    rep, parts, base = {}, [], None
    for name, st in CONTROL:
        x, t0, _ = K.line(y, sr, t, o["notes"], o["syl"], style=st, key=KEY)
        rep[name] = measure(x, o["notes"], t0)
        parts += [x, np.zeros(int(.35 * K.SR))]
    save(f"{dst}/3_제어시험.wav", room(np.concatenate(parts)))
    json.dump(rep, open(f"{dst}/제어시험_측정.json", "w"), ensure_ascii=False, indent=1)
    for k, v in rep.items():
        print(k, v)


def K_plan(o):
    import k_expression
    return k_expression.plan(o["notes"], o["syl"])


if __name__ == "__main__":
    main(*sys.argv[1:3])
