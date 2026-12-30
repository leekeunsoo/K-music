"""악보(JSON) 읽기와 박자·마디 검사."""
import json
from dataclasses import dataclass
from .theory import Chord, parse_line, pc


@dataclass
class Bar:
    i: int            # 곡 전체 마디 번호
    sec: str          # 구간 이름
    pos: int          # 구간 안 마디 번호
    n: int            # 구간 마디 수
    energy: float
    chords: list      # [(시작박, 길이, Chord)]
    next: Chord = None
    next_sec: str = None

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
        self.bars, start = [], {}
        for s in d["sections"]:
            if s["name"] in start:
                raise ValueError("구간 이름이 겹침: " + s["name"])
            start[s["name"]] = len(self.bars)
            rows = [b.split() for b in s["chords"].split("|")]
            e0, e1 = s["energy"] if isinstance(s["energy"], list) else (s["energy"],) * 2
            for k, row in enumerate(rows):
                w = 4.0 / len(row)
                ch = []
                for j, c in enumerate(row):            # 이어지는 같은 코드는 하나로
                    if ch and ch[-1][2].name == c:
                        ch[-1] = (ch[-1][0], ch[-1][1] + w, ch[-1][2])
                    else:
                        ch.append((j * w, w, Chord(c)))
                e = e0 + (e1 - e0) * k / max(1, len(rows) - 1)
                self.bars.append(Bar(len(self.bars), s["name"], k, len(rows), e, ch))
        for a, b in zip(self.bars, self.bars[1:]):
            a.next = b.chords[0][2]
            a.next_sec = b.sec if b.sec != a.sec else None
        self.lines = []
        for ln in d.get("lines", []):
            notes = parse_line(ln["notes"])
            for k, bar in enumerate(ln["notes"].split("|")):
                total = sum(x[1] for x in parse_line(bar))
                if abs(total - 4) > 1e-6:
                    raise ValueError(f"{ln['section']} {ln['tracks']} {k + 1}째 마디가 {total}박")
            off = (start[ln["section"]] + ln.get("bar", 0)) * 4.0
            self.lines.append((ln["tracks"], ln.get("vel", 90),
                               [(t + off, du, p, o) for t, du, p, o in notes]))

    @property
    def seconds(self):
        return len(self.bars) * 4 * 60 / self.bpm
