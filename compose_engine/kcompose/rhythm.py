"""말의 박자에서 노래의 리듬을 짓는다.

부분마다 리듬 틀(두 마디에 걸친 음의 자리)을 새로 만들고, 모든 줄이 같은 틀을 나눠 쓰게 해 귀에 익는 되풀이를 만든다.
줄마다 글자 수가 달라도 낱말 첫 글자는 센 자리에, 조사는 여린 자리에, 줄 끝은 길게 놓이도록 동적 계획법으로 맞춘다.
"""
import numpy as np

# 한 박을 채우는 조각: 틱 자리. (이름, 자리, 트로트 확률, 발라드 확률)
CELL = [((0,), 3.2, 2.4), ((0, 2), 3.4, 3.6), ((2,), .9, 1.6), ((0, 3), .0, .8), ((), .4, .9)]
START = {"절": ((0, 3), (4, 1.5), (2, 1.2), (-4, 1), (-2, .8)), "올림": ((0, 2), (4, 1), (2, 1), (-4, 1)),
         "후렴": ((0, 3), (-4, 2), (-2, 1), (-6, .7)), "다리": ((0, 2), (4, 1), (-4, 1)), "맺음": ((0, 1),)}


def template(kind, style, rng, bars=2):
    """리듬 틀: (첫 자리, 자리 집합). 둘째 마디 뒤쪽은 비워 숨과 여운을 남긴다."""
    st = START[kind]
    w = np.array([x[1] for x in st], float)
    start = int(st[rng.choice(len(st), p=w / w.sum())][0])
    p = np.array([c[1 if style == "trot" else 2] for c in CELL], float)
    if kind == "후렴":
        p[0] *= 1.8                                        # 후렴은 길게 뻗는 음을 늘린다
        p[1] *= .8
    slots = {start}
    cells = [CELL[rng.choice(len(CELL), p=p / p.sum())][0] for _ in range(4)]
    beats = bars * 4 - 1
    for b in range(-2, beats):
        c = cells[b % 4] if rng.random() < .6 else CELL[rng.choice(len(CELL), p=p / p.sum())][0]   # 첫 마디 모양을 되풀이
        slots |= {b * 4 + x for x in c if b * 4 + x >= start}
    slots |= {16 * (bars - 1)}
    return start, frozenset(slots)


def metric(t):
    t %= 16
    return 0 if t == 0 else .12 if t == 8 else .25 if t % 4 == 0 else .55 if t % 2 == 0 else 1.0


def fit(line, tpl, end, tick):
    """글자마다 시작 자리를 정한다. end는 늦어도 끝나야 하는 틱, tick은 한 틱의 초. (비용, 자리)"""
    S, N = line.syl, len(line.syl)
    start, slots = tpl
    need = [max(2, int(np.ceil((.2 + .05 * bool(s["coda"]) + .05 * s["word_last"]) / tick - .25))) for s in S]
    lo, T = start - 4, end
    slot = [sum(1 for x in slots if x < t) for t in range(lo, T + 1)]
    short = max(0, 9 - N)                                   # 글자가 적은 줄은 늘여 부른다

    def pos(i, t):
        s = S[i]
        c = 0 if t in slots else .8 + 1.4 * (t % 2)
        m = metric(t)
        if s["word_first"]:
            c += .9 * m
        else:
            c += (.5 if s.get("particle") else .35) * (.55 - m)
        if i == 0:
            c += .35 * abs(t - start)
        if i == N - 1:                                      # 줄 끝 글자는 듬직한 자리에
            c += 0 if t % 8 == 0 else .25 if t % 8 == 6 else .45 if t % 4 == 0 else 1.3
            hold = T - t
            c += .5 * max(0, 8 - hold) + .06 * max(0, hold - 14 - short)
        return c

    def step(i, a, b):
        d = b - a
        c = .3 * (slot[b - lo] - slot[a - lo] - 1)
        s = S[i]
        if s["word_last"]:
            g = line.gaps[s["word"]]
            c += (.0 if d >= 4 else .3) if g == 0 else .15 * max(0, d - 6)
        else:
            c += .3 * max(0, d - 4 - short // 2)
        if d > 8:
            c += .4 * (d - 8)
        return c

    D = {t: (pos(0, t), None) for t in range(lo, T - sum(need) + 1)}
    B = [D]
    for i in range(1, N):
        nx = {}
        tail = sum(need[i:])
        for a, (c, _) in D.items():
            for b in range(a + need[i - 1], min(a + 13, T - tail) + 1):
                v = c + step(i - 1, a, b) + pos(i, b)
                if b not in nx or v < nx[b][0]:
                    nx[b] = (v, a)
        if not nx:
            return 1e9, None
        D = nx
        B.append(D)
    t = min(D, key=lambda q: D[q][0])
    cost, on = D[t][0], [t]
    for i in range(N - 1, 0, -1):
        on.append(B[i][on[-1]][1])
    return cost, on[::-1]


def interest(ons):
    """길고 짧은 음이 섞이고 다 같은 8분음표로 읊지 않는지."""
    c = 0
    for on in ons:
        d = np.diff(on)
        run = best = 0
        for x in d:
            run = run + 1 if x == 2 else 0
            best = max(best, run)
        c += .5 * max(0, best - 4) + (.6 if len(set(d)) < 2 else 0)
    return c / len(ons)


def roles(n):
    """줄마다 쓸 리듬 틀 번호. 홀수 줄과 짝수 줄이 짝을 이루고, 여섯 줄이면 뒤 두 줄은 새 틀을 쓴다."""
    if n in (5, 6):
        return [0, 1, 0, 1, 2, 3][:n]
    return [i % 2 for i in range(n)]


def compose(secs, style, bpm, rng, tries=70):
    """곡 전체의 리듬. 같은 종류의 부분은 같은 틀을 쓴다."""
    tick = 60 / bpm / 4
    kinds = {}
    for s in secs:
        if s.lines:
            kinds.setdefault(s.kind, []).append(s)
    chosen = {}
    for kind, group in kinds.items():
        pool = {}
        need = {r for s in group for r in roles(len(s.lines))}
        for r in sorted(need):
            lines = [ln for s in group for ln, q in zip(s.lines, roles(len(s.lines))) if q == r]
            found = []
            for _ in range(tries):
                tpl = template(kind, style, rng, lines[0].bars)
                res = [fit(ln, tpl, ln.bars * 16 - 3, tick) for ln in lines]
                if any(o is None for _, o in res):
                    continue
                c = float(np.mean([x[0] / len(ln.syl) for x, ln in zip(res, lines)])) * 4 + interest([o for _, o in res])
                if r and kind != "맺음":
                    c += 1.5 * (tpl[0] != pool[0][0][0]) * (r < 2)      # 짝을 이루는 줄은 같은 자리에서 들어간다
                found.append((c + .25 * rng.gumbel(), tpl, res))
            if not found:
                raise ValueError(f"{lines[0].text}: 글자가 너무 많아 두 마디에 넣을 수 없습니다")
            _, tpl, res = min(found, key=lambda x: x[0])
            pool[r] = (tpl, res)
            for ln, (_, on) in zip(lines, res):
                ln.on = [int(x) for x in on]
        chosen[kind] = {r: (v[0][0], sorted(v[0][1])) for r, v in pool.items()}
    # 길이: 다음 글자까지 잇고, 줄 끝에서는 다음 줄 앞에 숨을 둔다
    lines = [ln for s in secs for ln in s.lines]
    breath = max(2, round(.32 / tick))
    tpl = {id(ln): chosen[s.kind][r] for s in secs if s.lines for ln, r in zip(s.lines, roles(len(s.lines)))}
    for ln, nx in zip(lines, lines[1:]):                    # 다음 줄이 일찍 들어와 숨 쉴 틈이 없으면 앞줄을 당겨 다시 맞춘다
        stop = nx.t + nx.on[0] - ln.t - breath
        if stop - ln.on[-1] < 4:
            start, slots = tpl[id(ln)]
            for room in (stop, stop + 2):
                _, on = fit(ln, (start, frozenset(slots)), room, tick)
                if on and stop - on[-1] >= 2:
                    ln.on = [int(x) for x in on]
                    break
            else:
                raise ValueError(f"{ln.text}: 글자가 너무 많아 다음 줄 앞에서 숨 쉴 자리가 없습니다")
    for k, ln in enumerate(lines):
        nxt = lines[k + 1].t + lines[k + 1].on[0] if k + 1 < len(lines) else 10 ** 9
        stop = min(nxt - ln.t - breath, ln.bars * 16 + (0 if nxt - ln.t > ln.bars * 16 + 8 else 0))
        ln.dur = [b - a for a, b in zip(ln.on, ln.on[1:])] + [max(2, min(stop - ln.on[-1], 18))]
        for i, s in enumerate(ln.syl[:-1]):                 # 줄 가운데 긴 음 뒤에서는 짧게 숨 쉴 수 있다
            if s["word_last"] and ln.gaps[s["word"]] == 0 and ln.dur[i] >= 7:
                ln.dur[i] -= 1 if tick > .15 else 2
    return chosen
