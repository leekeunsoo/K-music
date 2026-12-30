"""악보(JSON) 읽기와 박자·마디 검사."""
import json
from dataclasses import dataclass
from .theory import Chord, parse_line, pc


@dataclass
class Bar:
    i: int            # 곡 전체 마디 번호
    sec: str          # 구간 이름
    kind: str         # 구간 성격 (전주, 절, 올림, 후렴, 간주, 맺음)
    key: int          # 조 (옮긴 것까지)
    pos: int          # 구간 안 마디 번호
    n: int            # 구간 마디 수
    energy: float
    chords: list      # [(시작박, 길이, Chord)]
    next: Chord = None
    next_sec: str = None
    next_kind: str = None

    @property
    def t(self):
        return self.i * 4.0

    @property
    def last(self):
        return self.pos == self.n - 1

    def at(self, beat):
        return next(c for s, d, c in reversed(self.chords) if beat >= s)


class Song:
    def __init__(self, path):
        d = json.load(open(path, encoding="utf-8"))
        self.title, self.style, self.bpm = d["title"], d["style"], d["bpm"]
        self.key, self.mode, self.seed = pc(d["key"]), d["mode"], d.get("seed", 1)
        defs = {}
        for sec in d["sections"]:
            if sec["name"] in defs:
                raise ValueError("구간 이름이 겹침: " + sec["name"])
            defs[sec["name"]] = sec
        # form이 있으면 그 차례대로 구간을 되풀이한다. 없으면 적힌 차례대로 한 번씩.
        form = [{"name": f.get("name", f["use"]), **f} for f in d.get("form", [{"use": k} for k in defs])]
        if len({f["name"] for f in form}) != len(form):
            raise ValueError("form의 구간 이름이 겹침")
        self.bars, self.lines, self.starts = [], [], {}
        for ln in d.get("lines", []):
            if ln["section"] not in defs:
                raise ValueError("가락이 가리키는 구간이 없음: " + ln["section"])
            for k, bar in enumerate(ln["notes"].split("|")):
                total = sum(x[1] for x in parse_line(bar))
                if abs(total - 4) > 1e-6:
                    raise ValueError(f"{ln['section']} {ln['tracks']} {k + 1}째 마디가 {total}박")
        for f in form:
            sec, tr, first = defs[f["use"]], f.get("transpose", 0), len(self.bars)
            key = pc(sec["key"]) if "key" in sec else self.key
            rows = [b.split() for b in sec["chords"].split("|")]
            e = f.get("energy", sec["energy"])
            e0, e1 = e if isinstance(e, list) else (e, e)
            for k, row in enumerate(rows):
                w = 4.0 / len(row)
                ch = []
                for j, c in enumerate(row):            # 이어지는 같은 코드는 하나로
                    c = Chord(c).moved(tr)
                    if ch and ch[-1][2].name == c.name:
                        ch[-1] = (ch[-1][0], ch[-1][1] + w, ch[-1][2])
                    else:
                        ch.append((j * w, w, c))
                en = e0 + (e1 - e0) * k / max(1, len(rows) - 1)
                self.bars.append(Bar(len(self.bars), f["name"], sec.get("kind", f["use"]), (key + tr) % 12, k, len(rows), en, ch))
            self.starts[f["name"]] = first
            for ln in d.get("lines", []):
                if ln["section"] != f["use"] or f["name"] not in ln.get("only", [f["name"]]):
                    continue
                off = (first + ln.get("bar", 0)) * 4.0
                self.lines.append((ln["tracks"], ln.get("vel", 90),
                                   [(t + off, du, p and p + tr, o) for t, du, p, o in parse_line(ln["notes"])]))
        for a, b in zip(self.bars, self.bars[1:]):
            a.next = b.chords[0][2]
            if b.pos == 0:
                a.next_sec, a.next_kind = b.sec, b.kind
        self.edits = d.get("edits", [])
        self.vocal = d.get("vocal", [])                # 노래 자리: [박, 길이, MIDI 음, 글자, 창법]

    @property
    def seconds(self):
        return len(self.bars) * 4 * 60 / self.bpm
