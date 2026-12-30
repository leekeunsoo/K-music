"""노래 가락에 어울리는 전주, 간주, 사이 가락, 현의 대선율을 짓는다. 가락 짓기와 같은 계산을 악기 음역에서 쓴다."""
import numpy as np

from . import harmony as H, melody as M


def play(sp, ons, durs, chord, center, width, shape, rng, end=None, before=None, penta=True):
    """악기 가락 한 도막: [(틱, 길이, 음)]"""
    if not ons:
        return []
    E, out = M.emission(sp, ons, durs, chord)
    u = (np.array(ons) - ons[0]) / max(1, ons[-1] - ons[0])
    E += .03 * (sp.P[None] - (center + width * M.CURVE[shape](u))[:, None]) ** 2
    if end is not None:
        E[-1] += .5 * np.abs(sp.P - end)
    idx, _ = M.solve(sp, E, out, None, before, rng, .25)
    return [(t, d, int(sp.P[i])) for t, d, i in zip(ons, durs, idx)]


def theme(lines, first_bar, octave, n):
    """후렴 가락을 악기가 부른다. 첫 마디 앞에서 들어가는 음은 뺀다."""
    out = []
    for i, ln in enumerate(lines):
        off = i * 32
        for t, d, p in zip(ln.on, ln.dur, ln.pitch):
            if 0 <= off + t < n * 16:
                out.append((off + t, d, p + octave))
    return out


def build(tune):
    """부분 이름마다 {악기: [(틱, 길이, 음)]}. 전조는 아직 넣지 않은 음이다."""
    rng = np.random.default_rng(tune.seed + 977)
    trot = tune.style == "trot"
    space = lambda lo, hi: M.Space(tune.key, tune.mode, tune.style, lo, hi)
    fill_sp, high, mid, low = space(69, 88), space(74, 91), space(53, 67), space(45, 60)
    chorus = next((s for s in tune.secs if s.kind == "후렴"), next(s for s in tune.secs if s.lines))
    fit_oct = lambda ps, c: 12 * round((c - np.mean(ps)) / 12)
    octave = fit_oct([p for ln in chorus.lines for p in ln.pitch], 74)
    parts = {}
    for k, s in enumerate(tune.secs):
        out = parts[s.name] = {}
        nxt = tune.secs[k + 1] if k + 1 < len(tune.secs) else None
        turn = nxt.up - s.up if nxt else 0                   # 다음 부분에서 조가 올라가는 반음 수
        if not s.lines:
            L = chorus.lines
            # 전주와 맺음은 후렴의 처음과 끝을 이어 쓴다. 화음도 후렴의 것을 그대로 가져온다
            if s.kind == "맺음":
                use = L[-(s.bars // 2):]
            elif s.bars >= 8 and len(L) >= 4:
                use = L[:2] + L[-2:]
            else:
                use = [L[0], L[-1]]
            use = use[:s.bars // 2]
            s.chords = sum((chorus.chords[ln.bar - chorus.bar:ln.bar - chorus.bar + 2] for ln in use), [])[:s.bars]
            while len(s.chords) < s.bars:
                s.chords.append(s.chords[-1])
            tune_ = theme(use, 0, octave, s.bars)
            if s.kind == "간주":                             # 뒤쪽 절반은 새 가락으로 부풀렸다가 5도 화음에서 노래를 부른다
                s.chords[-1] = [(0, 12, H.Chord("57", tune.key)), (12, 4, H.Chord("57", tune.key + turn))] if turn else H.parse("57", tune.key)[0]
                half = s.bars * 8
                tune_ = [x for x in tune_ if x[0] < half - 2]
                ons = [t for t in range(half, s.bars * 16 - 8, 2) if t % 4 == 0 or rng.random() < (.75 if t % 16 < 12 else .4)]
                durs = [b - a for a, b in zip(ons, ons[1:])] + [8]
                tune_ += play(fill_sp, ons, durs, lambda t: H.at(s.chords, t), 80, 4, "늦은산", rng, before=tune_[-1][2] if tune_ else None)
            out["theme"] = [(t, min(d, 16 - t % 16) if t % 16 + d > 16 else d, p) for t, d, p in tune_]
        else:
            fills = out["fill"] = []
            if turn:                                         # 마지막 한 박에서 새 조의 5도 화음으로 넘어간다
                q, w, c = s.chords[-1][-1]
                s.chords[-1] = s.chords[-1][:-1] + [(q, w - 4, c), (12, 4, H.Chord("57", tune.key + turn))]
            for i, ln in enumerate(s.lines):                 # 노래가 쉬는 자리마다 대답하는 가락
                o = (ln.bar - s.bar) * 16
                a = o + ln.on[-1] + 4
                a += -a % 4
                if i + 1 < len(s.lines):
                    z = (s.lines[i + 1].bar - s.bar) * 16 + s.lines[i + 1].on[0]
                else:
                    z = s.bars * 16 + (nxt.lines[0].on[0] if nxt and nxt.lines else 0)
                if turn and i == len(s.lines) - 1:
                    z = min(z, s.bars * 16 - 4)
                a = max(a, z - 14)
                a += -a % 2
                if z - a < 6 or (s.kind == "절" and i % 2 == 0 and k == 1 and not trot):
                    continue
                q = 1 if trot and tune.bpm < 118 else 2
                ons = [t for t in range(a, z - 1, q) if t == a or rng.random() < .85]
                durs = [y - x for x, y in zip(ons, ons[1:])] + [max(2, min(6, z - ons[-1]))]
                fills += play(fill_sp, ons, durs, lambda t: H.at(s.chords, t), 78 if s.kind != "후렴" else 81, 3.5,
                              str(rng.choice(["오름", "내림", "산", "골"])), rng)
        # 받치는 줄: 두 박마다 화음을 따라 가까이 움직인다
        ch = lambda t: H.at(s.chords, t)
        big = s.kind == "후렴"
        ons = [b * 16 + x for b in range(s.bars) for x in ((0, 8) if len(s.chords[b]) > 1 or big and b % 2 else (0,))]
        durs = [b - a for a, b in zip(ons, ons[1:] + [s.bars * 16])]
        out["strings"] = play(high, ons, durs, ch, 84 if big else 79, 3, "늦은산", rng)
        ons = [t for t in range(0, s.bars * 16, 8)]
        out["cello"] = play(low, ons, [8] * len(ons), ch, 53, 3, "골", rng)
        out["horns"] = play(mid, ons, [8] * len(ons), ch, 60, 3, "산", rng)
        if nxt and (nxt.kind == "후렴" or s.kind == "간주"):    # 후렴으로 달려 올라가는 현
            n = 4 if turn else 8
            t0, home = s.bars * 16 - n, tune.key + turn
            goal = 84
            sc = [p for p in range(60, 96) if (p - home) % 12 in H.SCALE[tune.mode]
                  or tune.mode == "minor" and (p - home) % 12 == 11]
            if tune.mode == "minor":                        # 5도 화음 위에서는 이끎음을 쓴다
                sc = [p for p in sc if (p - home) % 12 != 10]
            j = min(range(len(sc)), key=lambda q: abs(sc[q] - goal))
            keep = [(t, min(d, t0 - t), p) for t, d, p in out["strings"] if t < t0]
            out["strings"] = keep + [(t0 + i, 1, sc[j - n + 1 + i]) for i in range(n)]
    return parts
