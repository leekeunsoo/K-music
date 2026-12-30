"""같은 악보로 부른 66초 후보를 합격본과 견주어 불량을 거르고 순서를 매긴다.

    python3 pick66.py 합격본이름 후보이름 [...]      # <이름>.json(k_listen 결과)과 <이름>_voc.wav, 원곡을 PATHS에서 찾는다

배점(2026-12-30 공동 개발 회신): 진성·가슴 울림·중저음 30, 안정성·음색 일관성 25, 발음 20, 감정·후렴 15, 리듬·반주 10.
점수는 합격본과 얼마나 가까운지를 어림한 것이다. 불량을 거르고 들을 순서를 정하는 데만 쓰고, 합격은 사람의 귀로 정한다.
"""
import json
import os
import sys

import librosa
import numpy as np
import soundfile as sf

import voice_check

PATHS = dict(listen=os.environ.get("PICK_LISTEN", "/tmp/k1"), stem=os.environ.get("PICK_STEM", "/tmp/stab"),
             song=os.environ.get("PICK_SONG", "/tmp/out15:/tmp/out18").split(":"))
VERSE, PRE, HOOK = (6.5, 29), (29, 41.8), (41.8, 65.2)
db = lambda q: float(20 * np.log10(np.sqrt((q ** 2).mean()) + 1e-9))


def features(n):
    v, r = sf.read(f"{PATHS['stem']}/{n}_voc.wav", always_2d=True)
    x, s = sf.read(next(p for d in PATHS["song"] if os.path.exists(p := f"{d}/{n}.flac")), always_2d=True)
    x = librosa.resample(x.T, orig_sr=s, target_sr=r).T
    k = min(len(x), len(v))
    x, v = x[:k] * 10 ** ((-20 - db(x)) / 20), v[:k] * 10 ** ((-20 - db(x)) / 20)      # 음량을 맞춰 견준다
    b = x - v
    part = lambda y, t: y[int(t[0] * r):int(t[1] * r)]
    o = dict(이름=n)
    for name, t in (("절", VERSE), ("프리", PRE), ("후렴", HOOK)):
        q = part(v, t).mean(1)
        P, g = np.abs(np.fft.rfft(q)) ** 2, np.fft.rfftfreq(len(q), 1 / r)
        T = P[(g > 80) & (g < 10000)].sum()
        o[f"{name}_중저음"] = 10 * np.log10(P[(g >= 80) & (g < 400)].sum() / T)
        o[f"{name}_코쪽"] = 10 * np.log10(P[(g >= 800) & (g < 1300)].sum() / T)
        o[f"{name}_반주"] = db(part(b, t))
        o[f"{name}_보컬"] = db(part(v, t))
    tmp = f"/tmp/pick_{n}.wav"
    sf.write(tmp, part(v, (6, 65.5)), r)
    m = voice_check.measure(tmp)
    os.remove(tmp)
    o.update({k: float(w) for k, w in m.items()})
    y = librosa.resample(part(v, (6, 65.2)).mean(1), orig_sr=r, target_sr=16000)
    M, e = librosa.feature.mfcc(y=y, sr=16000, n_mfcc=20, hop_length=320), librosa.feature.rms(y=y, hop_length=320)[0]
    k = min(M.shape[1], len(e))
    M = M[1:, :k][:, e[:k] > np.percentile(e, 40)]
    o["_음색"], o["_폭"] = M.mean(1), M.std(1)
    R = json.load(open(f"{PATHS['listen']}/{n}.json"))
    W = R["rows"]
    o["발음"] = float(np.mean([w["right"] for w in W]))
    o["박자"] = R["follows_score"]
    o["빠진줄"] = [w["line"] for w in W if w["right"] < 60]
    o["낱말끊김"] = sum(c["inside_word"] for w in W for c in w["cuts"])
    return o


def judge(o, a):
    """탈락 까닭과 100점 만점의 어림 점수."""
    near = lambda k, span: max(0, 1 - max(0, a[k] - o[k]) / span)            # 합격본보다 모자란 만큼만 깎는다
    off = float(np.mean(np.abs(o["_음색"] - a["_음색"]) / a["_폭"]))
    out = []
    if o["절_코쪽"] > a["절_코쪽"] + 7 or o["후렴_코쪽"] > a["후렴_코쪽"] + 4:
        out.append("콧소리 의심")
    if o["후렴_중저음"] < a["후렴_중저음"] - 4 or o["프리_중저음"] < a["프리_중저음"] - 5:
        out.append("높은 음에서 얇아짐")
    if o["양옆_%"] > 5:
        out.append("겹쳐 부른 소리")
    if o["빠진줄"]:
        out.append("가사 틀림: " + " / ".join(o["빠진줄"]))
    if o["낱말끊김"]:
        out.append("낱말 가운데 끊김")
    if o["찢김_%"] > 3 or o["무너짐_%"] > 7:
        out.append("잡음이나 왜곡")
    lift = (o["후렴_보컬"] - o["절_보컬"], a["후렴_보컬"] - a["절_보컬"])
    p = dict(밀도=30 * np.mean([near("절_중저음", 3), near("프리_중저음", 6), near("후렴_중저음", 5), near("몸통_dB", 9), near("조임_dB", 9)]),
             안정=25 * np.mean([max(0, 1 - off / .8), max(0, 1 - o["찢김_%"] / 3), max(0, 1 - max(0, o["무너짐_%"] - 3) / 6)]),
             발음=20 * max(0, (o["발음"] - 60) / 40), 후렴=15 * max(0, 1 - max(0, lift[1] - lift[0]) / 5),
             균형=10 * np.mean([near("절_반주", 9), max(0, (o["박자"] - 70) / 30)]))
    return out, {k: round(float(v), 1) for k, v in p.items()}, round(float(sum(p.values())), 1), round(off, 2)


if __name__ == "__main__":
    F = [features(n) for n in sys.argv[1:]]
    a, rows = F[0], []
    for o in F:
        rows.append((o["이름"], *judge(o, a)))
    for n, out, p, s, off in sorted(rows, key=lambda r: (bool(r[1]), -r[3])):
        print(f"{n:6} {s:5} {p} 음색차 {off} {'탈락: ' + ', '.join(out) if out else '통과'}")
