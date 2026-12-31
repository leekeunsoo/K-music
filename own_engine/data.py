"""녹음과 악보를 학습 재료로. 재료 목록(manifest.json)의 한 줄:

    {"wav": "a001.wav", "score": "a001.json", "singer": "S01", "rights": "권리 장부의 이름"}

권리 장부(rights.json)에서 허락이 확인되지 않은 자료는 읽지 않는다.
"""
import json
import math
import os

import numpy as np
import torch

import audio
import rights
import score as S


def rows(path):
    root, out = os.path.dirname(os.path.abspath(path)), json.load(open(path, encoding="utf-8"))
    for r in out:
        r["wav"], r["score"] = os.path.join(root, r["wav"]), os.path.join(root, r["score"])
    return out


def manifest(path, place, book=None):
    """학습에 써도 되는 목록과, 자료마다 적어야 할 출처."""
    out = rows(path)
    return out, rights.train_ok([r.get("rights") or "" for r in out], place, book)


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


def text_side(tok, who=0, phones=None):
    """phones를 주면 남의 말 소리 목록으로 배운 모델용이다. 그때는 낱말 자리를 쓰지 않는다."""
    pid = {p: i for i, p in enumerate(phones)} if phones else S.PID
    w = [0 if phones or S.kind(x) == 0 else 1 + (2 if x["last"] else 1 if x["first"] else 0) for x in tok]
    num = [[math.log(x["b"] - x["a"] + .01), (x["b"] - x["a"])] for x in tok]
    return dict(ph=torch.tensor([pid[x["p"]] for x in tok]), word=torch.tensor(w), num=torch.tensor(num, dtype=torch.float32),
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


def item(tok, frames, notes, m, perf, who=0, phones=None):
    b = {**text_side(tok, who, phones), **frame_side(tok, frames, notes)}
    b["cons"] = torch.tensor([S.kind(x) in (1, 3, 4) for x in tok])
    b["logd"] = torch.tensor([math.log(n / audio.FPS) for n in frames], dtype=torch.float32)
    b["mel"], b["perf"] = torch.tensor(m), torch.tensor(perf)
    return b


def collate(xs):
    out = {}
    for k in xs[0]:
        v = [x[k] for x in xs]
        out[k] = torch.stack(v) if v[0].ndim == 0 else torch.nn.utils.rnn.pad_sequence(v, batch_first=True)
    return out
