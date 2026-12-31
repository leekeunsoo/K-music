import os
import sys

import numpy as np
import pytest
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import audio, demo, express, lem, score as S, song
from model import Singer

PH = ["<pad>", "SP"] + sorted({v for x in lem.ON.values() for v in x} | set(lem.CO.values()) | {v for x in lem.VO.values() for v in x} | {"ja/sh"})


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    torch.manual_seed(0); torch.set_num_threads(2)
    f = str(tmp_path_factory.mktemp("m") / "last.pt")
    net = Singer("tiny", 2, PH)
    torch.save(dict(ema=net.state_dict(), cfg=net.cfg, who={"A": 0, "B": 1}, credit={"시험": "시험 모델"}), f)
    return f


def voc(m):
    return np.repeat(np.tanh(m.mean(1)), audio.HOP).astype("float32")


def test_korean_sounds_map():
    sc = {"lines": [dict(text="왜 그래 꽃밭을 떠나 새처럼 희망은 없는 걸", notes=[])]}
    n = len(S.k_lyric.pronounce(sc["lines"][0]["text"])["syllables"])
    sc["lines"][0]["notes"] = [[.5 * i, .5, 60, i] for i in range(n)]
    t = lem.korean(S.tokens(sc))
    assert {x["p"] for x in t} <= set(PH)
    fr = S.place(t, [lem.WANT[x["k"]] for x in t], audio.FPS)
    assert min(fr) >= 1 and sum(fr) == round(t[-1]["b"] * audio.FPS)
    g = [x["p"] for x in lem.korean(S.tokens({"lines": [dict(text="가가", notes=[[0, .5, 60, 0], [.5, .5, 60, 1]])]}))]
    assert g[0] == "ja/k" and g[2] == "ja/g"                      # 낱말 첫 ㄱ과 모음 사이 ㄱ은 다른 소리


def test_expression_follows_score():
    ln = demo.score()["lines"][1]
    T = int(12 * audio.FPS)
    p, db, br = express.curves(ln, T, 1)
    for a, d, m, *_ in ln["notes"]:                               # 표정을 넣어도 음정은 음표에 있다
        i, j = int((a + d * .45) * audio.FPS), int((a + d * .8) * audio.FPS)
        assert abs(np.median(p[i:j]) - m) < .3
    assert np.abs(np.diff(p)).max() < 1.2                         # 음에서 음으로 갑자기 뛰지 않는다
    q = express.curves({**ln, "emotion": "속삭임"}, T, 1)
    assert q[1].mean() < db.mean() and q[2].mean() > br.mean()
    with pytest.raises(ValueError):
        express.knobs({"control": {"vib": 500}})
    with pytest.raises(ValueError):
        express.knobs({"emotion": "없는감정"})


def test_resing_one_phrase_only(model, tmp_path):
    sc = {"lines": demo.score()["lines"][:3]}
    said = []
    a, t1 = song.perform(model, sc, str(tmp_path), voc, "A", log=said.append)
    assert len(said) == 3
    b, t2 = song.perform(model, sc, str(tmp_path), voc, "A", again=[2], log=said.append)
    assert len(said) == 4 and "[2]" in said[-1]
    x0, x1 = int((t1[1]["start"] - song.HEAD) * audio.SR), int((t1[2]["start"] - song.HEAD) * audio.SR)
    assert np.array_equal(a[:x0 - 1], b[:x0 - 1]) and np.array_equal(a[x1 + audio.SR:], b[x1 + audio.SR:])
    assert not np.array_equal(a[x0:x1], b[x0:x1])
    sc["lines"][2]["emotion"] = "슬픔"                             # 감정만 고치면 그 소절만 새로 부른다
    song.perform(model, sc, str(tmp_path), voc, "A", log=said.append)
    assert len(said) == 5 and "[3]" in said[-1]
    c, _ = song.perform(model, sc, str(tmp_path), voc, "A", log=said.append)
    assert len(said) == 5 and np.array_equal(c, sf.read(str(tmp_path / "vocal.wav"), dtype="float32")[0])


def test_joined_lines_are_sung_in_one_breath():
    ls = demo.score()["lines"][:2]
    end = ls[0]["notes"][-1][0] + ls[0]["notes"][-1][1]
    assert len(song.blocks({"lines": ls})) == 2
    assert len(song.blocks({"lines": [ls[0], song.move(ls[1], end - ls[1]["notes"][0][0])]})) == 1


def test_length_matches_band(model, tmp_path):
    sc = {"lines": [song.move(demo.score()["lines"][0], -demo.score()["lines"][0]["notes"][0][0])]}      # 0초에 시작
    x, t = song.perform(model, sc, str(tmp_path), voc, "A", samples=300001)
    assert len(x) == 300001 and .05 < t[0]["start"] <= .1
