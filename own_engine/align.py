"""녹음에서 음소마다 어디부터 어디까지인지 찾는다. 외부 모델 없이 우리 녹음만으로 배운다.

악보로 어림한 자리에서 시작해, 프레임 판별기를 배우고 자리를 다시 찾는 일을 되풀이한다.
"""
import numpy as np
import torch
import torch.nn as nn

import audio
import score as S

FIRST = {0: .2, 1: .07, 2: .3, 3: .08}


def rough(tok, T):
    return S.place(tok, [FIRST[S.kind(x["p"])] for x in tok], audio.FPS, T)


def viterbi(lp, ids, frames, win=.18):
    """차례를 지키며 가장 그럴듯한 자리를 찾는다. 어림한 자리에서 win초 넘게 벗어나지 않는다."""
    T, N, w = len(lp), len(ids), int(win * audio.FPS)
    b = np.cumsum([0] + list(frames))
    e = lp[:, ids].copy()
    t = np.arange(T)[:, None]
    e[(t < b[:-1] - w) | (t >= b[1:] + w)] = -1e4
    D, back = np.full((T, N), -np.inf), np.zeros((T, N), bool)
    D[0, 0] = e[0, 0]
    for i in range(1, T):
        mv = np.concatenate([[-np.inf], D[i - 1, :-1]])
        back[i] = mv > D[i - 1]
        D[i] = np.where(back[i], mv, D[i - 1]) + e[i]
    n, out = N - 1, np.zeros(N, int)
    for i in range(T - 1, -1, -1):
        out[n] += 1
        n -= back[i, n]
    return out.tolist()


class Ear(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(audio.MELS, d, 5, padding=2), nn.GELU(), nn.Dropout(.1), nn.Conv1d(d, d, 5, padding=2),
                                 nn.GELU(), nn.Dropout(.1), nn.Conv1d(d, len(S.PHONES), 1))

    def forward(self, m):
        return self.net(m.transpose(1, 2)).transpose(1, 2)


def align(clips, rounds=3, steps=200, dev="cpu", seed=0):
    """clips: [(음소 목록, 멜)]. 곡마다 음소별 프레임 수와, 자리를 믿을 만한 정도(0~1)를 돌려준다."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ids = [np.array([S.PID[x["p"]] for x in t]) for t, _ in clips]
    fr = first = [rough(t, len(m)) for t, m in clips]
    allm = np.concatenate([m for _, m in clips])
    mu, sd = allm.mean(0), allm.std(0) + .1
    ms = [torch.tensor((m - mu) / sd, dtype=torch.float32, device=dev) for _, m in clips]
    for _ in range(rounds):
        lab = [torch.tensor(np.repeat(i, f), device=dev) for i, f in zip(ids, fr)]
        cnt = torch.bincount(torch.cat(lab), minlength=len(S.PHONES)).float()
        prior = torch.log((cnt + 1) / cnt.sum())
        net = Ear().to(dev)
        opt = torch.optim.AdamW(net.parameters(), 2e-3)
        for _ in range(steps):
            k = [int(i) for i in rng.integers(len(clips), size=8)]
            L = min(256, min(len(ms[i]) for i in k))
            s = [int(rng.integers(len(ms[i]) - L + 1)) for i in k]
            x, y = torch.stack([ms[i][a:a + L] for i, a in zip(k, s)]), torch.stack([lab[i][a:a + L] for i, a in zip(k, s)])
            loss = nn.functional.cross_entropy(net(x).flatten(0, 1), y.flatten())
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            lp = [(net(m[None])[0].log_softmax(-1) - prior).cpu().numpy() for m in ms]
        fr = [viterbi(a, i, f) for a, i, f in zip(lp, ids, first)]
    sure = [float((a[:, :].argmax(1) == np.repeat(i, f)).mean()) for a, i, f in zip(lp, ids, fr)]
    return fr, sure
