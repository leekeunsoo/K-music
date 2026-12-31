import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import midi_score as M, score as S

TXT = "\n".join(M.EXAMPLE)


@pytest.fixture
def mid(tmp_path):
    f = str(tmp_path / "a.mid"); M.write(f, M.EXAMPLE_NOTES, 76)
    return f


def test_midi_and_lyrics_line_up(mid):
    sc, info = M.convert(mid, TXT)
    q = 60 / 76
    assert [x["text"] for x in sc["lines"]] == M.EXAMPLE
    a = sc["lines"][0]["notes"]
    assert a[0][:4] == [pytest.approx(4 * q, abs=1e-3), pytest.approx(.5 * q, abs=1e-3), 55, 0]
    assert a[-2][3] == a[-1][3] == 6                               # 끄는 음표는 앞 글자에 붙는다
    assert info["빠르기"] == [76] and info["박자"] == ["4/4"] and info["음역"] == [55, 62]
    assert sc["lines"][1]["loud"][0] > 0
    S.tokens(sc)
    assert [len(x["notes"]) for x in M.convert(mid)[0]["lines"]] == [8, 6]      # 가사 파일이 없으면 쉼에서 줄을 나눈다


def test_mistakes_are_located(mid, tmp_path):
    with pytest.raises(ValueError, match="3마디 4박: 가사 파일은 '비이"):
        M.convert(mid, TXT.replace("꽃잎", "꽃비"))
    f, L = str(tmp_path / "b.mid"), [(4, [(1, 55, "바람", 80), (1, 57, "이", 80)])]
    M.write(f, L, 76)
    with pytest.raises(ValueError, match="2마디 1박: '바람'"):
        M.convert(f)


def test_plain_midi_with_text(tmp_path, mid, monkeypatch):
    real = M.read
    def bare(p):
        m = real(p)
        for t in m["tracks"]:
            t["lyrics"] = []
        return m
    monkeypatch.setattr(M, "read", bare)
    sc, _ = M.convert(mid, "바람 부는 언덕에-\n꽃잎이 날리네")
    assert sc["lines"][0]["text"] == "바람 부는 언덕에" and len(sc["lines"][0]["notes"]) == 8
    with pytest.raises(ValueError, match="음표는 14개"):
        M.convert(mid, "바람 부는 언덕에\n꽃잎이 날리네")


def test_tempo_change(tmp_path):
    m = dict(div=480, tempo=[(0, 500000), (960, 1000000)], sig=[(0, (3, 4)), (1440, (4, 4))])
    s, w = M.clock(m)
    assert s(960) == 1 and s(1440) == 2
    assert w(1440) == "2마디 1박" and w(1440 + 1920) == "3마디 1박"


def test_headings_and_notes_are_not_lyrics(mid):
    a = M.convert(mid, "[1절] 2~3마디\n바람 부는 언덕에   # 2마디, 길게\n\n꽃잎이 날리네\n")[0]
    assert a == M.convert(mid, TXT)[0]
