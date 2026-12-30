"""사용 금지 (2026-12-30, 대표 청취 불합격: "기계음에 떠듬 떠듬 로보트냐"). 말하는 AI 목소리를 악보에 맞춰 늘이거나 이어 붙여
부르게 하는 방식은 앞으로 쓰지 않는다. 기록으로만 남긴다. 개선이나 추가 시험도 하지 않는다.

TEST 04: 같은 30초를 A(지금 합성), B(파형 조각 연결), C(B에 숨소리·창법·감정)로 불러 반주에 얹는다. CPU만 쓴다.

    python3 test04.py 작업폴더 결과폴더

작업폴더: lines.json(악보 원래 시각의 줄), takes.json, w2v/, mr/inst.wav(목소리를 걷어 낸 반주, 노래 14초부터)
반주는 1절(8~16마디)에서 후렴(21~25마디)으로 바로 건너뛴다. 사이의 두 줄은 아직 부르지 않는다.
"""
import json
import os
import sys

import librosa
import numpy as np
import soundfile as sf
from pedalboard import Compressor, HighpassFilter, HighShelfFilter, Pedalboard, PeakFilter, Reverb, time_stretch
from scipy.signal import butter, sosfilt

import k_expression
import k_sing as K

KEY, SHIFT = -20, -3          # 목소리와 반주. 반주는 솔(G), 악보는 도(C)로 적혀 있어 -20과 -3이 같은 조가 된다
BAR, OFF, CUT = 240 / 82, -.90, 14.   # 실제 노래는 악보보다 0.90초 빠르다(음 78%, 박 세기로 확인)
IN, JUMP, LAND, END = 8, 17, 21, 26
LINES = [0, 1, 2, 3, 6, 7]
SONG = dict(on=True, body=2., phrase_db=4., vib_hz=5.3, vib_start=.45, scoop_semitones=1., scoop_ms=110, kkeok_semitones=1.5, kkeok_ms=140)
FEEL = [  # 줄마다의 감정: 세기, 힘, 숨, 떨림, 꺾기, 밀기. 갈수록 가라앉다가 후렴에서 열린다
    dict(gain=-2.5, base_tension=-.25, base_breath=.25, tension=.3, vib_cents=28, k=0, s=0),
    dict(gain=-2., base_tension=-.2, base_breath=.2, tension=.35, vib_cents=35, k=1, s=0),
    dict(gain=-1., base_tension=-.05, base_breath=.12, tension=.45, vib_cents=38, k=0, s=1),
    dict(gain=-3.5, base_tension=-.4, base_breath=.35, tension=.25, vib_cents=42, k=1, s=0),
    dict(gain=2., base_tension=.4, base_breath=0., tension=.5, vib_cents=45, k=0, s=1),
    dict(gain=1.5, base_tension=.3, base_breath=.05, tension=.5, vib_cents=48, k=1, s=0)]
BREATH = [(.40, -25), (.32, -26), (.34, -25), (.38, -24), (.42, -22), (.34, -22)]   # 길이(초), 크기(dB)


def breath(sec, db, seed):
    """들숨 하나. 잡음을 입과 목의 울림 자리로 거르고, 서서히 커졌다가 노래 직전에 멎게 한다."""
    r = np.random.default_rng(seed)
    n = int(sec * K.SR)
    x = r.standard_normal(n + 4096)
    y = np.zeros(n)
    for f, w, g in ((620, .5, .6), (1500, .35, 1.), (2500, .3, .8), (3900, .35, .5), (6500, .5, .22)):
        f *= r.uniform(.95, 1.05)
        y += g * sosfilt(butter(2, [f * (1 - w / 2), f * (1 + w / 2)], "band", fs=K.SR, output="sos"), x)[4096:]
    u = np.linspace(0, 1, n)
    y *= np.clip(u / .65, 0, 1) ** 1.6 * np.clip((1 - u) / .16, 0, 1) ** 1.2
    y *= 1 + .12 * np.interp(u, np.linspace(0, 1, 9), r.standard_normal(9))
    return y / np.sqrt(np.mean(y ** 2)) * 10 ** (db / 20)


def level(x):
    e = librosa.feature.rms(y=x)[0]
    return np.sqrt(np.mean(e[e > e.max() * .15] ** 2))


def lags(y, x, sec=6.):
    """y가 x보다 얼마나 늦는지(초)를 6초씩 잘라 잰다."""
    e = lambda z: np.diff(np.log(librosa.feature.rms(y=z.mean(1), frame_length=1024, hop_length=64)[0] + 1e-4)).clip(0)
    a, b, h, out = e(y), e(x), 64 / K.SR, []
    n = int(sec / h)
    for i in range(int(1.5 / h), len(b) - n - 200, int(3 / h)):
        c = [np.corrcoef(a[i + k:i + k + n], b[i:i + n])[0, 1] for k in range(-80, 81)]
        out.append(((i + n / 2) * h, (int(np.argmax(c)) - 80) * h))
    return np.array(out)


def straighten(y, x):
    """음높이를 옮기는 도구가 박자를 조금씩 앞당긴다(30초에 약 0.05초). 원본과 견줘 되돌린다."""
    g = lags(y, x)
    k, b = np.polyfit(g[:, 0], g[:, 1], 1)
    t = np.arange(len(y)) / K.SR
    u = (t + k * t + b) * K.SR
    y = np.stack([np.interp(u, np.arange(len(y)), y[:, c]) for c in range(y.shape[1])], 1)
    print("반주 박자 어긋남(초): 고치기 전", np.abs(g[:, 1]).max().round(3), "고친 뒤", np.abs(lags(y, x)[:, 1]).max().round(3))
    return y


def backing(path):
    x, sr = sf.read(path, dtype="float32")
    assert sr == K.SR
    at = lambda b: int((b * BAR + OFF - CUT) * sr)
    f = int(.05 * sr)
    a, b = x[at(IN):at(JUMP)], x[at(LAND) - f:at(END) + int(.35 * sr)]
    t = np.linspace(0, np.pi / 2, f)[:, None]
    y = np.concatenate([a[:-f], a[-f:] * np.cos(t) + b[:f] * np.sin(t), b[f:]])
    y = straighten(time_stretch(y.T.astype(np.float32), sr, 1., SHIFT, high_quality=True).T, y)
    y[:int(.03 * sr)] *= np.linspace(0, 1, int(.03 * sr))[:, None]
    m = int(1.6 * sr)
    y[-m:] *= np.cos(np.linspace(0, np.pi / 2, m))[:, None] ** 1.5
    return y


VER = {   # A: 지금까지의 합성. B: 파형 조각을 옮겨 붙이고 음절을 부드럽게 잇는다. C: B에 숨소리, 창법, 감정
    "A": dict(on=False, body=2.), "B": dict(on=False, body=1., engine="psola", glide=.11, wide=True),
    "C": dict(SONG, body=1., engine="psola", glide=.11)}


def vocal(root, ver, al):
    L, take = json.load(open(f"{root}/lines.json")), json.load(open(f"{root}/takes.json"))
    dur = (JUMP - IN + END - LAND) * BAR + .35
    out, br, times, notes = np.zeros(int(dur * K.SR)), np.zeros(int(dur * K.SR)), [], []
    for k, i in enumerate(LINES):
        o, d = L[i], (IN if i < 4 else IN + LAND - JUMP) * BAR
        ns = [[a - d, b, p] for a, b, p in o["notes"]]
        y, sr = sf.read(f"{root}/{take[k]}")
        t = al(librosa.resample(y, orig_sr=sr, target_sr=16000), o["syl"])[0]
        s = {**VER[ver], **(FEEL[k] if ver == "C" else {})}
        p = k_expression.plan(ns, o["syl"])
        s["plan"] = {**p, "kkeok": p["kkeok"] if s.pop("k", 0) else [], "scoop": p["scoop"] if s.pop("s", 0) else []}
        x, t0, _ = K.line(y, sr, t, ns, o["syl"], style=s, key=KEY)
        a = int(t0 * K.SR)
        out[a:a + len(x)] += x[:len(out) - a]
        e = np.abs(x[:int((ns[0][0] - t0 + .1) * K.SR)])          # 첫소리가 실제로 시작되는 곳
        on = t0 + np.argmax(e > .03 * np.abs(x).max()) / K.SR
        times.append([o["line"], min(on, ns[0][0]), ns[-1][0] + ns[-1][1]])
        notes += ns
    ref = level(out)
    for k, (sec, db) in enumerate(BREATH if ver == "C" else []):
        b = breath(sec, db, 10 + k) * ref
        z = int((times[k][1] - .03) * K.SR)
        br[z - len(b):z] += b
    return out, br, times, notes


def main(root, dst):
    al, m = K.Aligner(f"{root}/w2v"), backing(f"{root}/mr/inst.wav")
    for ver in VER:
        produce(root, f"{dst}/{ver}", ver, al, m)


def produce(root, dst, ver, al, m):
    os.makedirs(dst, exist_ok=True)
    v, br, times, notes = vocal(root, ver, al)
    n = min(len(v), len(m))
    v, br, m = v[:n], br[:n], m[:n]
    g = .1 / level(v)
    dry = (v + br) * g
    fx = Pedalboard([HighpassFilter(75), PeakFilter(2800, 2., .9), HighShelfFilter(8000, 1.5),
                     Compressor(-20, 1.8, 10, 150)])
    c = fx(dry.astype(np.float32), K.SR)
    c *= .1 / level(c)
    pre = np.concatenate([np.zeros(int(.03 * K.SR), np.float32), c])[:n]
    wet = Pedalboard([HighpassFilter(250), Reverb(.55, .45, 1., 0., 1.)])(np.stack([pre, pre]), K.SR).T
    act = np.zeros(n)
    for _, a, b in times:
        act[int(a * K.SR):int(b * K.SR)] = 1
    act = np.convolve(act[::441], np.ones(30) / 30, "same")
    act = np.interp(np.arange(n) / 441, np.arange(len(act)), act)[:, None]
    md = Pedalboard([PeakFilter(2500, -2.5, .8)])(m.T.astype(np.float32), K.SR).T       # 목소리 자리를 비켜 준다
    m = (m * (1 - act) + md * 10 ** (-1. / 20) * act) * (.068 / level(m.mean(1)))
    solo = np.stack([c, c], 1) + .16 * wet
    mix = solo + m
    for name, x in (("반주와_함께", mix), ("목소리만", solo), ("반주만", m)):
        x = x * 10 ** (-14.5 / 20) / np.sqrt(np.mean(x ** 2)) if name == "반주와_함께" else x
        x = np.tanh(x / .95) * .95 if np.abs(x).max() > .95 else x
        sf.write(f"{dst}/{name}.wav", x * min(1, .93 / np.abs(x).max()), K.SR)
    sf.write(f"{dst}/_마른목소리.wav", dry, K.SR)
    sf.write(f"{dst}/_숨만.wav", br * g, K.SR)
    json.dump(times, open(f"{dst}/times.json", "w"), ensure_ascii=False)
    json.dump(notes, open(f"{dst}/notes.json", "w"))


if __name__ == "__main__":
    main(*sys.argv[1:3])
