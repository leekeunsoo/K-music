"""화음 진행. 도수로 적은 널리 쓰이는 진행을 부분의 역할(머무름, 끌어올림, 터짐, 마침)에 맞게 고르고 잇는다.

도수는 으뜸음을 1로 센 장음계 기준이다. 6m은 6도 단화음, b6은 반음 내린 6도, 5/7은 7도가 낮은음인 5도 화음.
"""
import re

DEG = {1: 0, 2: 2, 3: 4, 4: 5, 5: 7, 6: 9, 7: 11}
QUAL = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "m7": (0, 3, 7, 10), "maj7": (0, 4, 7, 11), "sus4": (0, 5, 7),
        "7sus4": (0, 5, 7, 10), "dim": (0, 3, 6), "m7b5": (0, 3, 6, 10), "add9": (0, 4, 7, 14), "6": (0, 4, 7, 9)}
SHARP = "C C# D D# E F F# G G# A A# B".split()
FLAT = "C Db D Eb E F Gb G Ab A Bb B".split()
SCALE = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10)}

P = {
 "major": {
  "절": ["1 | 5/7 | 6m | 3m | 4 | 1/3 | 2m7 | 57sus4 57", "1 | 3m | 4 | 5 | 1/3 | 6m | 2m7 | 57",
        "1 | 6m | 4 | 5 | 3m | 6m | 2m7 | 57sus4 57", "1 | 5/7 | 6m | 1/5 | 4 | 1/3 | 2m7 | 57",
        "1 | 1maj7 | 4 | 5/7 | 6m | 3m | 4 | 57"],
  "올림": ["6m | 3m | 4 | 57sus4 57", "4 | 5/4 | 3m 6m | 2m7 57", "2m7 | 3m | 4 | 57sus4 57", "4 | 3m | 2m7 | 57"],
  "후렴": ["4 | 5 | 3m | 6m | 2m7 | 57 | 1 | 1", "1 | 5/7 | 6m | 3m | 4 | 1/3 | 2m7 57 | 1",
         "1 | 5 | 6m | 4 | 1/3 | 4 | 2m7 57 | 1", "4 | 5/4 | 3m | 6m | 2m7 | 57sus4 57 | 1 | 1"],
  "꼬리": ["4 | 3m 6m | 2m7 57 | 1", "6m | 4 | 2m7 57 | 1"],
  "다리": ["6m | 3m | 4 | 57sus4 57", "b6 | b7 | 1/5 | 57", "4 | 3m | 2m7 | 57sus4 57"],
  "전주": ["1 | 5/7 | 6m 4 | 57sus4 57", "4 | 5/4 | 3m 6m | 2m7 57"], "맺음": ["4 | 4m | 1/5 57 | 1", "4 | 5/4 | 2m7 57 | 1"],
  "간주": ["4 | 5 | 3m | 6m | 2m7 | 57 | 1 | 57", "1 | 5/7 | 6m | 3m | 4 | 1/3 | 2m7 | 57"]},
 "minor": {
  "절": ["1m | 4m | 57 | 1m | b6 | 4m | 57 | 1m", "1m | 1m | 4m | 1m | 4m | 1m | 2m7b5 | 57",
        "1m | b7 | b3 | b6 | 4m | 1m | 57 | 1m", "1m | 4m | b7 | b3 | 4m | 1m | 57 | 1m"],
  "올림": ["4m | 1m | b6 | 57", "b6 | b7 | 4m | 57", "4m | b7 | b3 | 57"],
  "후렴": ["1m | 4m | b7 | b3 | 4m | 1m | 57 | 1m", "4m | b7 | b3 | b6 | 4m | 1m | 57 | 1m",
         "b6 | b7 | b3 | 1m | 4m | 1m | 57 | 1m", "1m | b7 | b6 | 57 | 4m | 1m | 57 | 1m"],
  "꼬리": ["b6 | b3 | 57 | 1m", "4m | 1m | 57 | 1m", "4m | b7 b3 | 57 | 1m"],
  "다리": ["b6 | b3 | 2m7b5 | 57", "4m | b7 | b3 | 57"],
  "전주": ["1m | 4m | 57 | 1m", "4m | 1m | 57 | 1m"], "맺음": ["4m | 1m | 57 | 1m", "b6 | 4m | 57 | 1m"],
  "간주": ["1m | 4m | b7 | b3 | b6 | 4m | 57 | 57", "4m | 1m | 57 | 1m | b6 | b3 | 2m7b5 | 57"]},
}


class Chord:
    def __init__(self, deg, key):
        m = re.fullmatch(r"([b#]?)([1-7])([^/]*)(?:/([b#]?)([1-7]))?", deg)
        if not m or m[3] not in QUAL:
            raise ValueError(f"모르는 화음: {deg}")
        off = lambda a, d: DEG[int(d)] + (a == "#") - (a == "b")
        self.deg, self.root = deg, (key + off(m[1], m[2])) % 12
        self.tones = [(self.root + i) % 12 for i in QUAL[m[3]]]
        self.bass = (key + off(m[4], m[5])) % 12 if m[5] else self.root
        self.qual = m[3]

    def name(self, flat, up=0):
        n = FLAT if flat else SHARP
        return n[(self.root + up) % 12] + self.qual + ("/" + n[(self.bass + up) % 12] if self.bass != self.root else "")


def flat_key(key, mode):
    return (key + (3 if mode == "minor" else 0)) % 12 in (5, 10, 3, 8, 1)


def parse(text, key):
    out = []
    for b in text.split("|"):
        c = b.split()
        w = 16 // len(c)
        out.append([(i * w, w, Chord(x, key)) for i, x in enumerate(c)])
    return out


def choose(kind, bars, mode, rng, last=False):
    """마디 수에 맞게 진행을 골라 잇는다. 도수 글로 돌려준다."""
    pool = P[mode]
    if kind == "후렴" and bars == 4:
        return str(rng.choice(pool["꼬리"]))
    first = str(rng.choice(pool[kind])).split(" | ")
    if len(first) >= bars:
        return " | ".join(first[:bars] if kind != "후렴" else first[:bars - 4] + first[-4:])
    if kind == "후렴":
        # 앞 여덟 마디를 되풀이하고 네 마디 꼬리로 마친다
        n = bars - len(first)
        rest = first if n >= 8 else []
        return " | ".join((first + rest * (n // 8) + (str(rng.choice(pool["꼬리"])).split(" | ") if n % 8 else []))[:bars])
    while len(first) < bars:
        first = first + (first if len(first) == 8 else str(rng.choice(pool[kind])).split(" | "))
    return " | ".join(first[:bars])


def at(chords, tick):
    """부분 안의 틱에서 울리는 화음."""
    bar = max(0, min(len(chords) - 1, tick // 16))
    return next(c for s, d, c in reversed(chords[bar]) if tick - bar * 16 >= s or s == 0)
