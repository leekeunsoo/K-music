"""wik_wav 가창 자료(CC BY 4.0, 실제 사람 한 명이 부른 영어·일본어 소리 10시간)를 재료로 바꾸고, 한국어를 그 소리로 옮긴다.

    python3 lem.py train.parquet 재료폴더 --place abroad

한국어를 부른 자료가 아니다. 한국어 소리를 가장 가까운 영어·일본어 소리로 옮기므로 외국인 억양이 남는다.
우리 엔진이 사람 노래에서 배워 한 곡을 부를 수 있는지 확인하고, 한국어 자료로 이어 배울 바탕을 만드는 데 쓴다.
"""
import argparse
import io
import itertools
import json
import os
import re

import numpy as np

import audio
import rights
import score as S

SAME = {"ja/N": "ja/xn", "en/ja/a": "ja/a", "en/ja/e": "ja/e", "en/ja/i": "ja/i", "en/ja/u": "ja/u", "en/ja/ts": "ja/ts",
        "en/ja/dz": "ja/z", "en/ja/h": "ja/h", "ja/en/hh": "en/hh", "ja/en/ax": "en/ax"}
VOWEL = {"en/" + v for v in "ah ih ae iy ay aa eh ey uw ax aw er ow ao oy uh rr".split()} | {"ja/" + v for v in "aeiou"}
NOTE = {n: i for i, n in enumerate("C C# D D# E F F# G G# A A# B".split())}

# 한국어 → (자음 소리 하나). 앞이 울리는 소리면 두 번째 것을 쓴다(가게의 둘째 ㄱ처럼).
ON = {"ㄱ": ("ja/k", "ja/g"), "ㄲ": ("ja/k",), "ㅋ": ("en/k",), "ㄷ": ("ja/t", "ja/d"), "ㄸ": ("ja/t",), "ㅌ": ("en/t",),
      "ㅂ": ("ja/p", "ja/b"), "ㅃ": ("ja/p",), "ㅍ": ("en/p",), "ㅈ": ("ja/ch", "ja/j"), "ㅉ": ("ja/ch",), "ㅊ": ("en/ch",),
      "ㅅ": ("ja/s",), "ㅆ": ("en/s",), "ㅎ": ("ja/h",), "ㄴ": ("ja/n",), "ㅁ": ("ja/m",), "ㄹ": ("ja/r",)}
CO = {"ㄱ": "en/k", "ㄷ": "en/t", "ㅂ": "en/p", "ㄴ": "en/n", "ㅁ": "en/m", "ㅇ": "en/ng", "ㄹ": "en/l"}
VO = {"ㅏ": ("ja/a",), "ㅐ": ("ja/e",), "ㅔ": ("ja/e",), "ㅓ": ("en/ao",), "ㅗ": ("ja/o",), "ㅜ": ("en/uw",), "ㅡ": ("ja/u",), "ㅣ": ("ja/i",),
      "ㅑ": ("ja/y", "ja/a"), "ㅒ": ("ja/y", "ja/e"), "ㅕ": ("ja/y", "en/ao"), "ㅖ": ("ja/y", "ja/e"), "ㅛ": ("ja/y", "ja/o"),
      "ㅠ": ("ja/y", "en/uw"), "ㅘ": ("ja/w", "ja/a"), "ㅙ": ("ja/w", "ja/e"), "ㅚ": ("ja/w", "ja/e"), "ㅝ": ("ja/w", "en/ao"),
      "ㅞ": ("ja/w", "ja/e"), "ㅟ": ("ja/w", "ja/i"), "ㅢ": ("ja/u", "ja/i")}
WANT = {0: .2, 1: .075, 2: .3, 3: .09, 4: .06}


def korean(tok):
    """한국어 음소 목록을 이 자료의 소리 목록으로."""
    out = []
    for i, x in enumerate(tok):
        p, k = x["p"], S.kind(x)
        if k == 0:
            out.append({**x, "p": "SP", "k": 0})
        elif k == 1:
            c = ON[p[1]]
            prev = tok[i - 1]["p"] if i else "SP"
            ring = prev[0] == "v" or prev in ("cㄴ", "cㅁ", "cㅇ", "cㄹ")
            q = c[-1] if ring else c[0]
            nxt = tok[i + 1]["p"][1]
            if p[1] in "ㅅㅆ" and nxt in "ㅣㅑㅕㅛㅠㅖㅒㅟ":
                q = "ja/sh"
            if p[1] == "ㄹ" and prev == "cㄹ":
                q = "en/l"
            out.append({**x, "p": q, "k": 1})
        elif k == 2:
            v = VO[p[1]]
            if len(v) == 2:
                out.append({**x, "p": v[0], "k": 4})
            out.append({**x, "p": v[-1], "k": 2})
        else:
            out.append({**x, "p": CO[p[1]], "k": 3})
    return out


def num(tok, frames):
    """모음과 쉼에만 길이를 알려 준다. 자음 길이는 모델이 맞혀야 할 답이라 가린다."""
    for x, n in zip(tok, frames):
        d = n / audio.FPS if x["k"] in (0, 2) else .99
        x["a"], x["b"] = 0., d
    return tok


def one(a):
    r, out, k, phones, who, shift = a
    f = os.path.join(out, k)
    import soundfile as sf
    import torch
    import data
    torch.set_num_threads(1)
    if not os.path.exists(f):
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
        assert sr == audio.SR
        x = x.mean(1)
        q = 2 ** (shift / 12)
        if shift:                                     # 빠르기를 바꿔 음높이를 옮긴다. 원본에 없는 음높이를 메우는 용도
            import scipy.signal
            x = scipy.signal.resample(x, int(len(x) / q)).astype("float32")
        m = audio.mel(x)
        sec = np.cumsum([0] + [float(d) / q for d in r["ph_dur"].split()])
        e = np.round(sec * audio.FPS).astype(int)
        T = min(len(m), int(e[-1]))
        e = np.minimum(np.maximum.accumulate(e), T)
        fr = np.diff(e)
        if T < 40 or (fr < 1).any():
            return None
        m = m[:T]
        ns, t = [], 0.
        for name, d in zip(r["note_seq"].split(), map(float, r["note_dur"].split())):
            d /= q
            if name != "rest":
                z = re.fullmatch(r"([A-G]#?)(-?\d)", name)
                ns.append((t, d, 12. * (int(z[2]) + 1) + NOTE[z[1]] + shift, ""))
            t += d
        g, _, _ = data.guide(ns, T)
        p, con = audio.f0(x, g, 3)
        perf = np.stack([np.clip(audio.fill(p, g) - g, -3, 3), audio.energy(m), 1 - con], 1).astype("float32")
        tok = num([dict(p=z, k=0 if z == "SP" else 2 if z in VOWEL else 1) for z in names(r)], fr)
        b = data.item(tok, fr.tolist(), ns, m, perf, who[r["speaker"] + ("" if not shift else "+" if shift > 0 else "-")], phones)
        torch.save(b, f + ".tmp"); os.replace(f + ".tmp", f)
        return k, T
    return k, len(torch.load(f, weights_only=True)["mel"])


def names(r):
    q = [p if p == "SP" else f"{r['language']}/{p}" for p in r["ph_seq"].split()]
    return [SAME.get(p, p) for p in q]


def rows(path, cols=None):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    for i in range(f.num_row_groups):
        yield from f.read_row_group(i, columns=cols).to_pylist()


def prepare(path, out, place, procs=4):
    from multiprocessing import Pool
    credit = rights.train_ok(["lem-corpus"], place)
    os.makedirs(out, exist_ok=True)
    lite = list(rows(path, ["ph_seq", "language", "speaker"]))
    phones = ["<pad>"] + sorted({p for r in lite for p in names(r)})
    base = sorted({r["speaker"] for r in lite})
    who = {n + s: i for i, (s, n) in enumerate((s, n) for s in ("", "+", "-") for n in base)}   # 옮긴 소리는 다른 가수로 친다
    g = np.random.default_rng(0)
    move = [0.] * len(lite) + [float(x) for x in g.uniform(.7, 3.5, len(lite)) * g.choice([-1, 1], len(lite))]
    both = itertools.chain(rows(path), rows(path))
    with Pool(procs) as P:
        got = P.imap(one, ((r, out, f"{i:06d}.pt", phones, who, s) for i, (r, s) in enumerate(zip(both, move))), 8)
        files = [g for g in got if g]
    P = dict(dir=out, files=files, who=who, phones=phones, place=place, credit=credit)
    json.dump(P, open(os.path.join(out, "index.json"), "w"), ensure_ascii=False)
    return P


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parquet"); p.add_argument("out"); p.add_argument("--place", required=True)
    p.add_argument("--train", help="재료를 다 만든 뒤 여기에 모델을 배운다"); p.add_argument("--hours", type=float, default=1)
    p.add_argument("--steps", type=int, default=12000); p.add_argument("--size", default="small"); p.add_argument("--dev", default="cpu")
    p.add_argument("--every", type=int, default=500)
    a = p.parse_args()
    f = os.path.join(a.out, "index.json")
    if os.path.exists(f):
        P = json.load(open(f))
        P["credit"] = rights.train_ok(["lem-corpus"], a.place)
    else:
        P = prepare(a.parquet, a.out, a.place)
    print(len(P["files"]), "개,", round(sum(x[1] for x in P["files"]) / audio.FPS / 3600, 2), "시간, 소리", len(P["phones"]), "가지", flush=True)
    if a.train:
        import train
        train.train(P, a.train, a.size, a.steps, 8, 6e-4, a.dev, a.hours, a.every, workers=1, crop=220,
                    log=lambda x: print(x, flush=True))
