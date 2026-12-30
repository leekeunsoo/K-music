"""가사 한 편을 받아 화음, 리듬, 가락이 있는 노래 한 곡으로 만든다."""
import copy
from dataclasses import dataclass

import numpy as np

from . import critic, form, harmony as H, melody as M, rhythm

BPM = {"trot": (122, 136), "ballad": (72, 80)}


@dataclass
class Tune:
    title: str
    style: str
    mode: str
    key: int
    bpm: int
    voice: str
    seed: int
    secs: list
    score: float
    detail: dict

    @property
    def bars(self):
        return self.secs[-1].bar + self.secs[-1].bars

    @property
    def seconds(self):
        return self.bars * 4 * 60 / self.bpm

    @property
    def lines(self):
        return [(s, ln) for s in self.secs for ln in s.lines]

    def notes(self):
        """[(틱, 길이, 음, 글자, 줄 번호, 글자 번호, 창법)] 전조까지 반영한 실제 음."""
        out = []
        for k, (s, ln) in enumerate(self.lines):
            for i, (t, d, p) in enumerate(zip(ln.on, ln.dur, ln.pitch)):
                out.append((ln.t + t, d, p + s.up, ln.syl[i]["char"], k, i, technique(self, s, ln, i)))
        return out


def technique(tune, s, ln, i):
    """창법 표시. 악보의 모양에서 정한다."""
    d, last = ln.dur[i], i == len(ln.on) - 1
    prev = ln.pitch[i - 1] if i else None
    sec = d * 15 / tune.bpm
    if tune.style == "trot" and not last and .4 <= sec <= 1.1 and i + 1 < len(ln.pitch) and 0 < ln.pitch[i] - ln.pitch[i + 1] <= 3 and ln.syl[i]["word_last"]:
        return "꺾기"
    if tune.style == "trot" and last and prev is not None and prev > ln.pitch[i]:
        return "꺾기"
    if sec >= .85:
        return "떨림"
    if prev is not None and ln.pitch[i] - prev >= 5:
        return "밀어올림"
    if s.kind == "맺음" or s.kind == "절" and i == 0:
        return "여리게"
    return "세게" if s.kind == "후렴" and i == 0 else ""


def make_section(sp, kind, group, chords, base, last_open, before, rng, heat, ceil):
    """같은 종류의 부분들을 함께 짓는다. 첫 번째가 본보기이고 나머지는 글자 수에 맞게 되받는다."""
    lead = group[0]
    ps = M.plans(kind, len(lead.lines), base, rng, last_open)
    refs, cost, b = [], 0, before
    done = []
    for ln, plan in zip(lead.lines, ps):
        ch = lambda t, o=(ln.bar - lead.bar) * 16: H.at(chords, o + t)
        ln = copy.copy(ln)
        ln.pitch, c = M.sing(sp, ln, plan, ch, refs, b, rng, heat, ceil)
        refs.append((ln.on, ln.pitch))
        b, cost = ln.pitch[-1], cost + c
        done.append(ln)
    marks = critic.judge(kind, done, sp)
    return done, refs, ps, cost / len(done) + sum(marks.values()), marks


def write(text, title, style, seed=1, voice="남", mode=None, key=None, bpm=None, tries=90, solo=None):
    rng = np.random.default_rng(seed)
    mode = mode or ("major" if style == "ballad" or rng.random() < .3 else "minor")
    bpm = bpm or int(rng.integers(BPM[style][0] // 2, BPM[style][1] // 2 + 1)) * 2
    secs = form.read(text, 8 if style == "trot" else 4, solo or 8)
    chosen = rhythm.compose(secs, style, bpm, rng)
    v = M.VOICE[voice]
    kinds = list(dict.fromkeys(s.kind for s in secs if s.lines))
    order = sorted(kinds, key=lambda k: ("후렴", "절", "올림", "다리", "맺음").index(k))
    up = 0 if sum(s.kind == "후렴" for s in secs) < 2 else 1 if style == "trot" else 2
    best = None
    for k0 in ([key] if key is not None else rng.permutation(12)[:5].tolist()):       # 조마다 지어 보고 가장 잘 맞는 조를 고른다
        sp = M.Space(k0, mode, style, v["lo"], v["hi"] - up)
        total, parts = 0, {}
        for kind in order:
            group = [s for s in secs if s.kind == kind]
            i = secs.index(group[0])
            nxt = secs[i + 1].kind if i + 1 < len(secs) else None
            tops = []
            for _ in range(tries):
                prog = H.choose(kind, group[0].bars, mode, rng)
                ch = H.parse(prog, k0)
                opened = ch[-1][-1][2].root != k0
                got = make_section(sp, kind, group, ch, v[kind] - (up / 2 if kind == "후렴" else 0), opened, None, rng, .35, sp.hi if kind == "후렴" else sp.hi - 2)
                c = got[3]
                if kind == "절" and "후렴" in parts:
                    c += critic.contrast(got[0], parts["후렴"][0][0])
                tops.append((c, got, prog))
            c, got, prog = min(tops, key=lambda x: x[0])
            parts[kind] = (got, prog)
            total += c * (2 if kind == "후렴" else 1)
        if best is None or total < best[0]:
            best = (total, k0, sp, parts)
    total, k0, sp, parts = best
    marks = {}
    for kind, (got, prog) in parts.items():
        lines, refs, ps, _, m = got
        marks[kind] = {a: round(b, 2) for a, b in m.items() if b > .01}
        group = [s for s in secs if s.kind == kind]
        for g, s in enumerate(group):
            full = prog.split(" | ")
            s.chords = H.parse(" | ".join((full * 4)[:s.bars] if s.bars > len(full) else full[:s.bars]), k0)
            ch = lambda t: H.at(s.chords, t)
            b = None
            for i, ln in enumerate(s.lines):
                if g == 0:
                    ln.pitch = lines[i].pitch
                    continue
                q = ps[min(i, len(ps) - 1)]
                r = i if i < len(refs) else len(refs) - 1
                last = s.final and i == len(s.lines) - 1
                pl = copy.copy(q)
                pl.ref, pl.shift, pl.like, pl.split = r, 0, 2.6, .5 if last else 1     # 마지막 줄은 앞만 같고 뒤를 새로 짓는다
                if last:
                    pl.shape, pl.center, pl.top, pl.width = "늦은산", pl.center + 2.5, True, pl.width + 1
                o = (ln.bar - s.bar) * 16
                ln.pitch, _ = M.sing(sp, ln, pl, lambda t, o=o: ch(o + t), refs, b, rng, 0., sp.hi if kind == "후렴" else sp.hi - 2)
                b = ln.pitch[-1]
    for s in secs:
        if not s.lines:
            s.chords = H.parse(H.choose(s.kind, s.bars, mode, rng), k0)
        if s.final:
            s.up = up
    after = False
    for s in secs:                                          # 마지막 후렴에서 올린 조는 끝까지 간다
        after = after or s.final
        if after:
            s.up = up
    return Tune(title, style, mode, k0, bpm, voice, seed, secs, round(total, 3), dict(벌점=marks, 리듬틀=chosen, 화음={k: p[1] for k, p in parts.items()}))


def best_of(text, title, style, seeds, **kw):
    """씨앗마다 한 곡씩 지어 점수 순으로."""
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    with ProcessPoolExecutor() as ex:
        r = list(ex.map(partial(_one, text, title, style, kw), seeds))
    return sorted(r, key=lambda t: t.score)


def _one(text, title, style, kw, seed):
    return write(text, title, style, seed, **kw)
