"""가사를 읽어 곡의 짜임을 정한다: 부분, 줄마다 두 마디, 부분마다 네 마디 단위.

시간 단위는 16분음표(틱)이고 한 마디는 16틱이다. 4/4 박자만 다룬다.
"""
import re
from dataclasses import dataclass, field

from . import k_lyric

BAR = 16
KIND = [("final chorus", "후렴"), ("pre", "올림"), ("chorus", "후렴"), ("verse", "절"), ("bridge", "다리"), ("intro", "전주"),
        ("outro", "맺음"), ("solo", "간주"), ("interlude", "간주"), ("instrumental", "간주"), ("break", "간주"),
        ("마지막 후렴", "후렴"), ("후렴", "후렴"), ("프리", "올림"), ("절", "절"), ("브리지", "다리"), ("전주", "전주"),
        ("간주", "간주"), ("아웃트로", "맺음"), ("후주", "맺음")]


@dataclass
class Line:
    text: str
    syl: list                       # K-LYRIC 음절
    gaps: list
    bar: int = 0                    # 곡 전체에서 이 줄이 시작하는 마디
    bars: int = 2
    on: list = field(default_factory=list)      # 음절마다 시작 틱(줄 첫 마디 기준, 앞당겨 들어가면 음수)
    dur: list = field(default_factory=list)
    pitch: list = field(default_factory=list)

    @property
    def t(self):
        return self.bar * BAR


@dataclass
class Section:
    kind: str
    name: str
    lines: list
    bar: int = 0
    bars: int = 0
    final: bool = False             # 마지막 후렴
    up: int = 0                     # 전조(반음)
    chords: list = field(default_factory=list)  # 마디마다 [(틱, 길이, 화음)]


def kind_of(tag):
    t = tag.lower()
    for k, v in KIND:
        if k in t:
            return v
    raise ValueError(f"모르는 부분 이름: [{tag}]")


def read(text, intro=4, solo=8, outro=4):
    """가사 글을 부분 목록으로. 가사는 한 글자도 바꾸지 않는다."""
    secs = []
    for raw in text.splitlines():
        s = raw.strip()
        m = re.match(r"\[(.+?)\]", s)
        if m:
            secs.append(Section(kind_of(m[1]), "", []))
        elif re.search("[가-힣]", s):
            if re.search("[A-Za-z0-9]", s):
                raise ValueError(f"숫자나 영어는 소리 나는 대로 한글로 적어 주세요: {s}")
            if not secs:
                secs.append(Section("절", "", []))
            p = k_lyric.pronounce(s)
            secs[-1].lines.append(Line(s, p["syllables"], p["gaps"]))
    if not any(s.lines for s in secs):
        raise ValueError("가사가 없습니다")
    if secs[0].kind != "전주":
        secs.insert(0, Section("전주", "", []))
    if secs[-1].kind != "맺음":
        secs.append(Section("맺음", "", []))
    bar, seen = 0, {}
    for s in secs:
        seen[s.kind] = seen.get(s.kind, 0) + 1
        s.name = f"{s.kind}{seen[s.kind]}"
        s.bar, b = bar, bar
        for ln in s.lines:
            ln.bar, ln.bars = b, 2 if len(ln.syl) <= 15 else 4
            b += ln.bars
        n = b - bar
        s.bars = -(-n // 4) * 4 if s.lines else {"전주": intro, "간주": solo, "맺음": outro}.get(s.kind, 4)
        bar += s.bars
    ch = [s for s in secs if s.kind == "후렴"]
    if len(ch) > 1:
        ch[-1].final = True
    return secs
