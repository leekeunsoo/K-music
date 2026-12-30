"""가락 짓기.

줄마다 놓인 리듬 위에 음높이를 얹는다. 비용이 가장 작은 음의 줄기를 2차 동적 계획법으로 찾는다. 비용에 담긴 것:
- 화음: 긴 음과 센박은 화음 안의 음, 지나가는 음은 앞뒤로 한 음씩 움직이기
- 선율: 가까운 음으로 걷고, 크게 뛴 뒤에는 되돌아오기, 같은 음을 읊지 않기
- 되풀이: 뒤에 오는 줄은 앞줄의 가락을 닮거나 한 계단 옮겨 부르기
- 그림: 줄마다 오르내리는 모양, 절은 낮게, 후렴은 높게, 가장 높은 음은 후렴의 정한 줄에서만
- 마침: 반마침과 온마침 자리의 음
부분마다 여러 벌을 지어 critic 점수가 가장 좋은 것을 남긴다. 학습 자료나 남의 곡은 쓰지 않는다.
"""
from dataclasses import dataclass, field

import numpy as np

from . import harmony as H

VOICE = {"남": dict(lo=46, hi=65, 절=54, 올림=57, 후렴=60, 다리=57, 맺음=54),
         "여": dict(lo=55, hi=72, 절=61, 올림=64, 후렴=67, 다리=64, 맺음=61)}
STEP = {0: .5, 1: .05, 2: 0, 3: .22, 4: .3, 5: .5, 6: 3.5, 7: .8, 8: 1.3, 9: 1.4, 10: 2.8, 11: 5, 12: 1.7}
CURVE = {"산": lambda u: np.sin(np.pi * u) * 2 - 1, "오름": lambda u: 2 * u - 1, "내림": lambda u: 1 - 2 * u,
         "골": lambda u: 1 - 2 * np.sin(np.pi * u), "늦은산": lambda u: np.sin(np.pi * u ** 1.8) * 2 - 1,
         "이른산": lambda u: np.sin(np.pi * u ** .55) * 2 - 1}
PENTA = {("major", "ballad"): (0, 2, 4, 7, 9), ("major", "trot"): (0, 2, 4, 7, 9),
         ("minor", "ballad"): (0, 3, 5, 7, 10), ("minor", "trot"): (0, 2, 3, 7, 8)}     # 트로트 단조: 라시도미파


@dataclass
class Plan:
    """한 줄을 어떻게 지을지."""
    shape: str
    center: float
    width: float
    ref: int = None                 # 닮을 줄 번호
    shift: int = 0                  # 몇 계단 옮겨 닮을지
    like: float = 0                 # 닮는 정도
    split: float = 1                # 줄의 앞 몇 할까지 닮을지
    end: str = "열림"               # 열림, 반, 온
    top: bool = False               # 가장 높은 음을 쓰는 줄


@dataclass
class Space:
    key: int
    mode: str
    style: str
    lo: int
    hi: int
    P: np.ndarray = None
    T2: np.ndarray = None
    J: np.ndarray = None

    def __post_init__(self):
        s = set(H.SCALE[self.mode]) | ({11} if self.mode == "minor" else set())
        self.P = np.array([p for p in range(self.lo, self.hi + 1) if (p - self.key) % 12 in s])
        d = self.P[None] - self.P[:, None]                  # [앞, 뒤]
        self.J = d
        self.T1 = np.vectorize(lambda x: STEP.get(abs(x), 6.))(d) + .06 * (d > 7)
        a, b = d[:, :, None], d[None, :, :]
        big = np.abs(a) >= 5
        t = 1.6 * (big & (a * b > 0) & (np.abs(b) > 2)) + .5 * (big & (b == 0)) * 0
        t = t - .35 * (big & (a * b < 0) & (np.abs(b) <= 2))
        t = t + 1.1 * ((a == 0) & (b == 0)) + .5 * ((a + b == 0) & (a != 0) & (np.abs(a) <= 2))
        self.T2 = t + .6 * ((np.abs(a) >= 3) & (np.abs(b) >= 3) & (a * b < 0) & (np.abs(a) + np.abs(b) > 8))


def emission(sp, ons, durs, chord, line_end=True):
    """화음과 음계에서 오는 비용과, 화음 밖의 음 표시."""
    P, n = sp.P, len(ons)
    deg = (P - sp.key) % 12
    penta = np.isin(deg, PENTA[sp.mode, sp.style])
    E = np.zeros((n, len(P)))
    out = np.zeros((n, len(P)), bool)
    for i, (t, d) in enumerate(zip(ons, durs)):
        segs, x = {}, t
        while x < t + max(d, 1):                            # 음이 걸쳐 울리는 화음마다
            c = chord(x)
            segs[c] = segs.get(c, 0) + 1
            x += 1
        strong = 1.0 if t % 8 == 0 else .7 if t % 4 == 0 else .35
        for c, k in segs.items():
            w = k / d
            inn = np.isin(P % 12, c.tones)
            clash = np.isin((P - 1) % 12, c.tones) & ~inn
            nine = (P - c.root) % 12 == 2
            weight = strong * .9 + .28 * max(0, k - 2)
            cost = np.where(inn, 0, weight * np.where(nine, .8, 1.) + .35 * clash * (1 + .35 * k))
            if sp.mode == "minor":
                v = c.root == (sp.key + 7) % 12 and c.qual.startswith("7")
                cost = cost + np.where(deg == 11, 0 if v else 9, 0) + np.where((deg == 10) & v, 4, 0)
            E[i] += cost * (1 if w > .3 else .5)
            out[i] |= ~inn & (w > .4)
        root7 = np.isin((P - chord(t).root) % 12, (10, 11)) & ~out[i]
        E[i] += .3 * root7 * (d >= 6)
        E[i] += np.where(penta, 0, .35 if sp.style == "ballad" else .8) * (1 if (d < 4) else 1.3)
    return E, out


def solve(sp, E, out, words=None, before=None, rng=None, heat=0.):
    """2차 비터비. words[i]는 i번째 음이 앞 음과 같은 낱말 안인지."""
    n, m = E.shape
    if heat:
        E = E + heat * rng.gumbel(size=E.shape)
    leap = np.abs(sp.J) > 2

    def t1(i):
        c = sp.T1 + 1.7 * leap * out[i - 1][:, None] + .9 * leap * out[i][None]
        if words is not None and words[i]:
            c = c + .25 * (np.abs(sp.J) > 4)
        return c

    first = E[0].copy()
    if before is not None:
        first += .45 * np.array([STEP.get(abs(int(p) - before), 5.) for p in sp.P])
    if n == 1:
        return [int(np.argmin(first))], float(first.min())
    D = first[:, None] + t1(1) + E[1][None]
    back = []
    for i in range(2, n):
        A = D[:, :, None] + sp.T2
        k = A.argmin(0)
        back.append(k)
        D = np.take_along_axis(A, k[None], 0)[0] + t1(i) + E[i][None]
    a, b = np.unravel_index(D.argmin(), D.shape)
    path = [int(b), int(a)]
    for k in reversed(back):
        path.append(int(k[path[-1], path[-2]]))
    return path[::-1], float(D.min())


def sounding(ref, u):
    """줄 안의 자리 u에서 울리는 본보기 가락의 음."""
    ons, ps = ref
    k = np.searchsorted(ons, u, side="right") - 1
    return ps[max(0, k)]


def move(sp, p, k):
    """음계를 따라 k계단 옮긴다."""
    if not k:
        return p
    sc = [q for q in range(24, 100) if (q - sp.key) % 12 in H.SCALE[sp.mode]]
    i = min(range(len(sc)), key=lambda j: abs(sc[j] - p))
    return sc[i + k]


def ending(sp, plan, chord):
    """줄 끝 음의 비용."""
    deg = (sp.P - sp.key) % 12
    third = 4 if sp.mode == "major" else 3
    if plan.end == "온":
        return np.where(deg == 0, 0, 6.)
    if plan.end == "반":
        good = {2: 0, 7: 0, 11: .6, 5: 1.2, third: 1.0, 0: 2.2}
    else:
        good = {third: 0, 7: .0, 9: .4, 0: 1.1, 2: .5, 8: 1.0}
    return np.array([good.get(int(d), 1.6) for d in deg])


def sing(sp, line, plan, chord, refs, before, rng, heat, ceil):
    ons, durs = line.on, line.dur
    E, out = emission(sp, ons, durs, chord)
    n = len(ons)
    span = max(1, ons[-1] - ons[0])
    u = np.array([(t - ons[0]) / span for t in ons])
    want = plan.center + plan.width * CURVE[plan.shape](u)
    d = sp.P[None] - want[:, None]
    E += .035 * d ** 2
    E += 5. * (sp.P > (ceil if plan.top else ceil - 2))[None]
    if plan.ref is not None and plan.like:
        for i, t in enumerate(ons):
            if u[i] <= plan.split:
                p = move(sp, sounding(refs[plan.ref], t), plan.shift)
                E[i] += plan.like * np.minimum(np.abs(sp.P - p), 6) * .45
    E[-1] += ending(sp, plan, chord)
    words = [False] + [not s["word_last"] for s in line.syl[:-1]]
    idx, _ = solve(sp, E, out, words, before, rng, heat)
    ps = [int(sp.P[i]) for i in idx]
    clean = sum(E[i][k] for i, k in enumerate(idx)) / n
    return ps, float(clean)


def plans(kind, n, base, rng, last_open, final=False):
    """부분의 줄마다 역할을 정한다. 앞줄을 되받고, 넷째 줄이나 끝줄에서 마친다."""
    pick = lambda *x: str(rng.choice(x))
    w = float(rng.uniform(2.2, 3.6))
    full = "반" if last_open else "온"
    if kind == "후렴":
        form = int(rng.integers(3))
        A = Plan(pick("산", "내림", "이른산", "골"), base + .5, w + .6)
        B = Plan(pick("산", "내림", "늦은산"), base - .5, w, end="반")
        if form == 0:                                       # 되받기: A B A' C
            C = Plan(A.shape, base + 1.5, w + 1, 0, 0, 1.6, .55, "열림", True)
        elif form == 1:                                     # 한 계단씩 올려 부르기: A A↑ ...
            B = Plan(A.shape, base + .5, w, 0, int(rng.choice((1, -1, 2))), 1.5, .8, "반")
            C = Plan(pick("늦은산", "산"), base + 2, w + 1.4, top=True)
        else:
            C = Plan(pick("늦은산", "이른산", "산"), base + 2, w + 1.4, top=True)
        D = Plan(pick("내림", "이른산"), base - 1.5, w + .5, end=full)
        four = [A, B, C, D]
        if n == 6:
            C2 = Plan(A.shape, base + .5, w + .6, 0, 0, 1.8, .7)
            D2 = Plan(B.shape, base - .5, w, 1, 0, 1.2, .5, "반")
            return [A, B, C2, D2, Plan(pick("이른산", "내림", "산"), base + 2.2, w + 1.2, top=True), D]
        if n == 8:
            e = [Plan(p.shape, p.center, p.width, i, 0, 2.2, .9 if i < 2 else .7, p.end, p.top) for i, p in enumerate(four)]
            four[3] = Plan(D.shape, base - .5, w, end="반")
            e[2] = Plan(pick("늦은산", "이른산"), base + 2.4, w + 1.4, top=True)
            e[3] = D
            return four + e
        return four[:n] if n >= 4 else (four[:n - 1] + [D])
    if kind == "올림":                                       # 줄마다 조금씩 올라간다
        A = Plan(pick("오름", "산", "늦은산"), base - 1, w)
        out = [A]
        for i in range(1, n):
            out.append(Plan(pick("오름", "늦은산"), base - 1 + 1.6 * i, w, 0 if i == 1 else None, int(rng.choice((1, 2))),
                            1.4 if i == 1 else 0, .8))
        out[-1].end = "반"
        return out
    if kind == "맺음":
        return [Plan(pick("산", "내림"), base, w) for _ in range(n - 1)] + [Plan("내림", base - 1, w, end="온")]
    if kind == "다리":
        out = [Plan(pick("산", "이른산", "골"), base + 1.2 * i, w) for i in range(n)]
        if n > 1:
            out[1] = Plan(out[0].shape, base + 1.5, w, 0, int(rng.choice((1, 2))), 1.3, .6)
        out[-1].end = "반"
        return out
    A = Plan(pick("산", "오름", "늦은산", "골"), base - .5, w)      # 절
    B = Plan(pick("산", "내림", "이른산"), base - .5, w, end="반")
    C = Plan(A.shape, base + 1, w, 0, int(rng.choice((0, 0, 1, 2))), 1.7, .6)
    D = Plan(pick("내림", "산"), base - 1.2, w, end=full)
    four = [A, B, C, D]
    if n > 4:
        e = [Plan(p.shape, p.center + .8, p.width, i, 0, 1.8, .8, p.end) for i, p in enumerate(four)]
        four[3] = Plan(D.shape, base - .7, w, end="반")
        return (four + e)[:n - 1] + [Plan(D.shape, base - 1, w, 3, 0, .6, .4, full)]
    return four[:n] if n >= 4 else four[:n - 1] + [D] if n > 1 else [D]
