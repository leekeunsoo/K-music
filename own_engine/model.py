"""K-MUSIC 자체 가창 모델. 외부 가중치를 불러오지 않고 처음부터 학습한다.

1) 읽기(Encoder): 음소, 음높이, 음 길이, 낱말 자리, 창법, 가수를 읽는다.
2) 길이(dur): 첫소리와 받침이 얼마나 길지 정한다.
3) 창법(perf): 음높이의 흔들림, 세기, 숨소리를 한꺼번에 만든다 (flow matching).
4) 목소리(voice): 위의 모두를 받아 멜을 만든다 (flow matching).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from audio import MELS, comb
from score import PHONES, TECH

SIZES = dict(small=dict(d=192, enc=3, perf=4, voice=10), tiny=dict(d=96, enc=2, perf=4, voice=6), base=dict(d=256, enc=4, perf=10, voice=20))


def wave(x, d):
    f = torch.exp(torch.arange(d // 2, device=x.device) * -(math.log(10000) / (d // 2 - 1)))
    x = x[..., None] * f
    return torch.cat([x.sin(), x.cos()], -1)


class Flow(nn.Module):
    """잡음에서 목표까지 곧은 길을 배우는 게이트 합성곱 망.

    잡음이 아니라 깨끗한 소리(x)를 맞히게 한다. 잡음을 통째로 옮길 필요가 없어 작은 망과 적은 녹음으로도 배운다.
    """

    def __init__(self, out, d, n, har=False):
        super().__init__()
        self.out, self.d, self.har = out, d, har
        self.inp = nn.Conv1d(out, d, 1)
        self.time = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, d))
        self.conv = nn.ModuleList(nn.Conv1d(d, 2 * d, 3, padding=2 ** (i % 5), dilation=2 ** (i % 5)) for i in range(n))
        self.cond = nn.ModuleList(nn.Conv1d(d, 2 * d, 1) for _ in range(n))
        self.res = nn.ModuleList(nn.Conv1d(d, 2 * d, 1) for _ in range(n))
        self.last = nn.Sequential(nn.Conv1d(d, d, 1), nn.SiLU(), nn.Conv1d(d, out * (1 + har), 1))
        nn.init.zeros_(self.last[-1].weight)
        nn.init.zeros_(self.last[-1].bias)

    def forward(self, x, t, c, mask, har=None):
        m = mask[:, None]
        h, c = F.silu(self.inp(x.transpose(1, 2))) * m, c.transpose(1, 2)
        t, skip = self.time(wave(t * 1000, self.d))[..., None], 0
        for a, b, r in zip(self.conv, self.cond, self.res):
            u, v = (a((h + t) * m) + b(c)).chunk(2, 1)
            p, s = r(u.tanh() * v.sigmoid()).chunk(2, 1)
            h, skip = (h + p) / 2 ** .5 * m, skip + s
        y = self.last(skip / len(self.conv) ** .5).transpose(1, 2)
        if self.har:                                              # 목소리 = 입 모양(매끈한 곡선) + 배음 무늬 x 세기
            y, g = y.chunk(2, -1)
            y = y + (g + .3) * har
        return y * mask[..., None]

    def loss(self, x, c, mask, har=None):
        n = len(x)
        t = (torch.randperm(n, device=x.device) + torch.rand(n, device=x.device)) / n      # 0~1을 고르게
        z = torch.randn_like(x)
        y = z + (x - z) * t[:, None, None]
        w = 1 / (1 - t).clamp(min=.2) ** 2                       # 속도 오차로 바꾼 무게
        e = ((self(y, t, c, mask, har) - x) ** 2).mean(-1) * mask
        return (e * w[:, None]).sum() / mask.sum()

    @torch.no_grad()
    def sample(self, c, mask, steps=24, temp=1., gen=None, har=None):
        x = torch.randn(*c.shape[:2], self.out, device=c.device, generator=gen) * temp
        v = lambda y, a: (self(y, torch.full((len(y),), a, device=c.device), c, mask, har) - y) / (1 - a)
        for i in range(steps):                                   # 중점법
            x = x + v(x + v(x, i / steps) * .5 / steps, (i + .5) / steps) / steps
        return x * mask[..., None]


class Singer(nn.Module):
    def __init__(self, size="base", singers=1, phones=None):
        super().__init__()
        z = SIZES[size]
        d = z["d"]
        self.cfg, self.d = dict(size=size, singers=singers, phones=phones), d
        self.ph, self.word = nn.Embedding(len(phones or PHONES), d, padding_idx=0), nn.Embedding(4, d)
        self.who, self.tech = nn.Embedding(singers, d), nn.Embedding(len(TECH), d)
        self.num = nn.Linear(2, d)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, d * 4, .1, "gelu", batch_first=True, norm_first=True),
                                         z["enc"], enable_nested_tensor=False)
        self.dur = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.pos = nn.Linear(2, d)
        self.pc, self.vc = nn.Linear(d, d), nn.Linear(d, d)
        self.f0, self.ctl, self.har = nn.Linear(d, d), nn.Linear(3, d), nn.Linear(MELS, d)
        self.perf, self.voice = Flow(3, d, z["perf"]), Flow(MELS, d, z["voice"], True)
        self.register_buffer("stat", torch.tensor([[0.] * 3 + [-5.] * MELS, [1.] * 3 + [2.] * MELS]))

    def fit_stat(self, perf, mels):
        x = torch.cat([perf, mels], 1)
        self.stat.copy_(torch.stack([x.mean(0), x.std(0).clamp(min=.05)]))

    def norm(self, x, k):
        s = self.stat[:, :3] if k == "perf" else self.stat[:, 3:]
        return (x - s[0]) / s[1]

    def denorm(self, x, k):
        s = self.stat[:, :3] if k == "perf" else self.stat[:, 3:]
        return x * s[1] + s[0]

    def singer(self, b):
        """가수 번호, 또는 여러 가수를 섞는 비율. 섞으면 어느 한 사람도 아닌 새 음색이 된다."""
        w = b["who"]
        return (w @ self.who.weight if w.is_floating_point() else self.who(w))[:, None]

    def read(self, b):
        pad = b["ph"] == 0
        h = self.ph(b["ph"]) + self.word(b["word"]) + self.num(b["num"]) + self.singer(b)
        h = h + wave(torch.arange(h.shape[1], device=h.device).float(), self.d)
        return self.enc(h, src_key_padding_mask=pad)

    def frames(self, h, b):
        """음소를 프레임으로 펼친다. b[ix]: 프레임마다 음소 번호, b[pos]: 음소 안과 음표 안의 자리."""
        x = torch.gather(h, 1, b["ix"][..., None].expand(-1, -1, self.d))
        return x + self.pos(b["pos"]) + self.tech(b["tech"]) + self.singer(b)

    def near(self, p):
        """배울 때는 음높이 이름표를 조금 흐린다. 녹음에 없던 음높이도 부르게 하려는 것이고, 정확한 음은 배음 무늬가 알려 준다."""
        return p + (torch.rand(len(p), 1, device=p.device) * 2 - 1) if self.training else p

    def cond_perf(self, x, b):
        return self.pc(x + self.f0(wave(self.near(b["note"]) * 4, self.d)))

    def cond_voice(self, x, b, perf):
        p = b["note"] + perf[..., 0]
        with torch.autocast(p.device.type, enabled=False):
            har = comb(p.float()) / 3 + 1
        return self.vc(x + self.f0(wave(self.near(p) * 4, self.d)) + self.har(har) + self.ctl(self.norm(perf, "perf"))), har

    def losses(self, b):
        h = self.read(b)
        x = self.frames(h, b)
        c, har = self.cond_voice(x, b, b["perf"])
        cons = b["cons"].float()
        dur = (((self.dur(h)[..., 0] - b["logd"]) ** 2) * cons).sum() / cons.sum().clamp(min=1)
        return dict(dur=dur, perf=self.perf.loss(self.norm(b["perf"], "perf"), self.cond_perf(x, b), b["mask"]),
                    voice=self.voice.loss(self.norm(b["mel"], "mel"), c, b["mask"], har))
