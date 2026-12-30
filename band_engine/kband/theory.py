"""코드 이름 해석, 자리바꿈(보이싱), 악보 글자 표기 해석."""
import re

PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
QUAL = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "m7": (0, 3, 7, 10),
        "maj7": (0, 4, 7, 11), "sus4": (0, 5, 7), "7sus4": (0, 5, 7, 10),
        "dim": (0, 3, 6), "m7b5": (0, 3, 6, 10), "add9": (0, 4, 7, 14), "6": (0, 4, 7, 9)}
SCALE = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10)}


def pc(name):
    return (PC[name[0]] + name.count("#") - name[1:].count("b")) % 12


class Chord:
    def __init__(self, name):
        m = re.fullmatch(r"([A-G][#b]?)([^/]*)(?:/([A-G][#b]?))?", name)
        if not m or m[2] not in QUAL:
            raise ValueError(f"모르는 코드: {name}")
        self.name, self.root = name, pc(m[1])
        self.tones = [(self.root + i) % 12 for i in QUAL[m[2]]]
        self.third, self.fifth = self.tones[1], self.tones[2]
        self.bass = pc(m[3]) if m[3] else self.root

    def moved(self, k):
        """k반음 옮긴 코드."""
        if not k:
            return self
        c = Chord.__new__(Chord)
        c.name = f"{self.name}{k:+d}"
        c.root, c.bass, c.third, c.fifth = ((x + k) % 12 for x in (self.root, self.bass, self.third, self.fifth))
        c.tones = [(x + k) % 12 for x in self.tones]
        return c


def near(pitch_class, target):
    """target에 가장 가까운, 그 음이름의 MIDI 번호."""
    return target + (pitch_class - target + 6) % 12 - 6


def voice(chord, center, n, prev=None):
    """center 부근 n성부. 앞 화음에서 덜 움직이는 자리바꿈을 고른다."""
    pcs = sorted(set(chord.tones))
    pool = [p for p in range(center - 14, center + 15) if p % 12 in pcs]
    best, score = None, 1e9
    for i in range(len(pool) - n + 1):
        v = pool[i:i + n]
        s = abs(sum(v) / n - center)
        if prev and len(prev) == n:
            s = s * .5 + sum(abs(a - b) for a, b in zip(v, prev))
        if len({p % 12 for p in v}) < min(n, len(pcs)):
            s += 6
        if s < score:
            best, score = v, s
    return best


def parse_line(text):
    """'E5/.5 A5/1~ r/2' → [(시작박, 길이, 음 또는 None, 꺾기)]. '~'는 꺾는 꾸밈음."""
    out, t = [], 0.0
    for tok in text.replace("|", " ").split():
        orn = tok.endswith("~")
        name, dur = tok.rstrip("~").split("/")
        dur = float(dur)
        if name == "r":
            p = None
        else:
            m = re.fullmatch(r"([A-G][#b]*)(\d)", name)
            p = PC[m[1][0]] + m[1].count("#") - m[1][1:].count("b") + 12 * (int(m[2]) + 1)
        out.append((t, dur, p, orn))
        t += dur
    return out
