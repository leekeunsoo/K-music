import json
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from kband import mix, rights
from kband.arrange import Arranger
from kband.check import clashes
from kband.render import DRUMS, PATCH
from kband.song import Song
from kband.theory import Chord, near, parse_line, voice

SONGS = ["trot", "ballad"]


def arranged(name):
    s = Song(ROOT / f"songs/{name}.json")
    return s, Arranger(s).run()


def test_theory():
    assert Chord("D/F#").bass == 6 and Chord("Am7").tones == [9, 0, 4, 7]
    with pytest.raises(ValueError):
        Chord("Hm")
    assert near(0, 59) == 60 and near(11, 60) == 59
    assert {p % 12 for p in voice(Chord("E7"), 64, 4)} == {4, 8, 11, 2}
    assert parse_line("A4/1~ r/.5 Eb5/.5")[0] == (0, 1, 69, True)
    assert parse_line("Eb5/.5 D#5/.5")[0][2] == parse_line("D#5/.5")[0][2] == 75


@pytest.mark.parametrize("name", SONGS)
def test_song(name):
    s, a = arranged(name)
    assert s.seconds == pytest.approx(60)
    assert clashes(s, a.p) == []
    assert all(t in DRUMS or t in PATCH[s.style] for t in a.p)
    assert all(t in mix.MIX[s.style] for t in a.p)
    end = len(s.bars) * 4
    for part in a.p.values():
        assert all(0 <= t < end and 1 <= v <= 127 and 0 < p < 128 for t, d, p, v in part.notes)
    chorus = {n[2] for k, p in a.p.items() if k not in DRUMS for b in s.bars if b.sec == "후렴"
              for n in p.notes if b.t <= n[0] < b.t + 4}
    assert min(chorus) <= 33 and max(chorus) >= 96          # 후렴은 다섯 옥타브 넘게 벌어진다
    hits = {sec: sum(len([1 for n in p.notes if b.t <= n[0] < b.t + 4]) for p in a.p.values() for b in s.bars if b.sec == sec)
            / sum(b.sec == sec for b in s.bars) for sec in ("절", "후렴")}
    assert hits["후렴"] > 1.5 * hits["절"]              # 후렴이 실제로 더 두껍다


def test_same_seed_same_music():
    assert arranged("trot")[1].p["bass"].notes == arranged("trot")[1].p["bass"].notes


def test_clash_is_found():
    s, a = arranged("ballad")
    a.p["violins"].notes.append((0.0, 2.0, 68, 90))        # G 화음 위의 G#
    assert clashes(s, a.p)


def test_bad_bar_length_rejected(tmp_path):
    d = json.loads((ROOT / "songs/trot.json").read_text(encoding="utf-8"))
    d["lines"] = [{"tracks": ["accordion"], "section": "절", "notes": "A4/3"}]
    f = tmp_path / "x.json"
    f.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError):
        Song(f)


def test_rights_gate(tmp_path):
    font = tmp_path / "a.sf2"
    font.write_bytes(b"x")
    e = {"path": str(font), "install": "-", "status": "pending", "sha256": "0"}
    led = tmp_path / "l.json"
    for change in ({}, {"status": "allowed"}):               # 미확인, 내용이 다른 파일 모두 거부
        led.write_text(json.dumps({"instruments": {"a": {**e, **change}}}))
        with pytest.raises(rights.RightsError):
            rights.cleared("a", led)
    with pytest.raises(rights.RightsError):
        rights.cleared("없는악기", led)


def test_limiter():
    x = np.random.default_rng(0).standard_normal((48000, 2)) * .5
    assert np.abs(mix.limit(x)).max() <= 10 ** (-1.8 / 20) * 1.02
