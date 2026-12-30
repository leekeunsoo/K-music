"""악기 파일 없이 도는 시험.  python3 -m pytest tests"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from kcompose import export, form, melody, song  # noqa: E402

CASES = [("첫차가올때까지", "trot", "남", "minor"), ("돌담에기대어", "ballad", "여", "major"), ("하늘에닿는길", "ballad", "남", "major"),
         ("첫차가올때까지", "trot", "여", "major"), ("돌담에기대어", "ballad", "여", "minor")]


@pytest.fixture(scope="module", params=CASES, ids=lambda c: "-".join(c))
def tune(request):
    f, style, voice, mode = request.param
    text = (ROOT / "songs" / f"{f}.txt").read_text(encoding="utf-8")
    return text, song.write(text, f, style, 3, voice, mode, tries=8)


def test_lyrics_kept(tune):
    text, t = tune
    want = "".join(re.findall("[가-힣]", re.sub(r"\[.*?\]", "", text)))
    assert "".join(n[3] for n in t.notes()) == want
    assert len(re.findall("[가-힣]", "".join(re.findall(r"^w: (.*)$", export.abc(t), re.M)))) == len(want)


def test_singable(tune):
    _, t = tune
    ns, v = t.notes(), melody.VOICE[t.voice]
    for a, b in zip(ns, ns[1:]):
        assert a[0] + a[1] <= b[0]                          # 겹치지 않는다
    assert all(v["lo"] <= n[2] <= v["hi"] for n in ns)      # 전조한 뒤에도 음역 안
    assert min(n[1] for n in ns) * 15 / t.bpm > .15
    for x, y in zip(t.lines, t.lines[1:]):                  # 줄 사이에 숨
        gap = y[1].t + y[1].on[0] - x[1].t - x[1].on[-1] - x[1].dur[-1]
        assert gap * 15 / t.bpm >= .2


def test_chorus_lifts(tune):
    _, t = tune
    mean = lambda k: (lambda p: sum(p) / len(p))([q for s, ln in t.lines if s.kind == k for q in ln.pitch])
    assert mean("후렴") > mean("절") + 2


def test_band_score(tune):
    _, t = tune
    d = export.band(t)
    names = [s["name"] for s in d["sections"]]
    assert len(set(names)) == len(names)
    size = {s["name"]: len(s["chords"].split("|")) for s in d["sections"]}
    assert sum(size.values()) == t.bars + 1
    for ln in d["lines"]:
        rows = ln["notes"].split("|")
        assert len(rows) == size[ln["section"]]
        for r in rows:
            assert abs(sum(float(x.rstrip("~").split("/")[1]) for x in r.split()) - 4) < 1e-6


def test_singer_score(tune):
    _, t = tune
    for ln in export.singer(t)["lines"]:
        n = len(re.findall("[가-힣]", ln["text"]))
        assert [x[3] for x in ln["notes"]] == list(range(n))
        assert {x[4] for x in ln["notes"]} <= {"", "꺾기", "떨림", "밀어올림", "여리게", "세게", "가성"}


def test_same_seed_same_song():
    text = (ROOT / "songs/첫차가올때까지.txt").read_text(encoding="utf-8")
    a, b, c = (song.write(text, "x", "trot", s, tries=5) for s in (4, 4, 5))
    assert a.notes() == b.notes() != c.notes()


def test_bad_lyrics():
    with pytest.raises(ValueError):
        form.read("[Verse]\nLove 너를")
    with pytest.raises(ValueError):
        form.read("[Verse 1]\n")
