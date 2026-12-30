"""녹음과 악보를 학습 재료로. 재료 목록(manifest.json)의 한 줄:

    {"wav": "a001.wav", "score": "a001.json", "singer": "S01", "consent": "S01-2027-01", "source": "studio"}

consent(허락서 번호)가 없거나 source가 직접 녹음(studio)이 아니면 읽지 않는다. 남의 엔진이 부른 노래가 섞이는 것을 막기 위해서다.
"""
import json
import math
import os

import numpy as np
import torch

import audio
import score as S

ALLOWED = {"studio"}


def manifest(path):
    root, rows = os.path.dirname(os.path.abspath(path)), json.load(open(path, encoding="utf-8"))
    for r in rows:
        if not r.get("consent"):
            raise PermissionError(f"{r['wav']}: 허락서 번호(consent)가 없어 학습에 쓸 수 없습니다")
        if r.get("source") not in ALLOWED:
            raise PermissionError(f"{r['wav']}: 직접 녹음(studio)이 아닌 소리는 학습에 쓸 수 없습니다")
        r["wav"], r["score"] = os.path.join(root, r["wav"]), os.path.join(root, r["score"])
    return rows


def guide(notes, T, hold=True):
    """프레임마다 악보 음높이, 창법, 음표 안의 자리. hold면 쉼도 앞뒤 음높이로 메운다."""
    g, te, pos = np.zeros(T), np.zeros(T, int), np.zeros(T)
    for a, d, m, t in notes:
        i, j = int(round(a * audio.FPS)), min(T, int(round((a + d) * audio.FPS)))
        g[i:j], te[i:j] = m, S.TECH.index(t)
        pos[i:j] = np.arange(max(0, j - i)) / audio.FPS
    if hold:
        nz = np.flatnonzero(g)
        k = np.searchsorted(nz, np.arange(T))
        g = g[nz[np.minimum(k, len(nz) - 1)]]
    return g, te, pos


def text_side(tok, who=0):
    w = [0 if S.kind(x["p"]) == 0 else 1 + (2 if x["last"] else 1 if x["first"] else 0) for x in tok]
    num = [[math.log(x["b"] - x["a"] + .01), (x["b"] - x["a"])] for x in tok]
    return dict(ph=torch.tensor([S.PID[x["p"]] for x in tok]), word=torch.tensor(w), num=torch.tensor(num, dtype=torch.float32),
                who=torch.tensor(who))


def frame_side(tok, frames, notes):
    T = sum(frames)
    ix = np.repeat(np.arange(len(tok)), frames)
    inside = np.concatenate([np.arange(n) / n for n in frames])
    g, te, pos = guide(notes, T)
    return dict(ix=torch.tensor(ix), pos=torch.tensor(np.stack([inside, pos], 1), dtype=torch.float32),
                note=torch.tensor(g, dtype=torch.float32), tech=torch.tensor(te), mask=torch.ones(T))


def features(wav, sc):
    x = audio.load(wav)
    m = audio.mel(x)
    ns, T = S.notes(sc), len(m)
    g, _, _ = guide(ns, T)
    p, con = audio.f0(x, g)
    perf = np.stack([np.clip(audio.fill(p, g) - g, -7, 7), audio.energy(m), 1 - con], 1)
    return m, perf.astype("float32")


def item(tok, frames, notes, m, perf, who=0):
    b = {**text_side(tok, who), **frame_side(tok, frames, notes)}
    b["cons"] = torch.tensor([S.kind(x["p"]) in (1, 3) for x in tok])
    b["logd"] = torch.tensor([math.log(n / audio.FPS) for n in frames], dtype=torch.float32)
    b["mel"], b["perf"] = torch.tensor(m), torch.tensor(perf)
    return b


def collate(xs):
    out = {}
    for k in xs[0]:
        v = [x[k] for x in xs]
        out[k] = torch.stack(v) if v[0].ndim == 0 else torch.nn.utils.rnn.pad_sequence(v, batch_first=True)
    return out
