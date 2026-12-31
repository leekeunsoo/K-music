import json
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from kband import mix, players, realise, rights
from kband.arrange import Arranger
from kband.check import clashes
from kband.render import DRUMS, PATCH
from kband.song import Song
from kband.theory import Chord, near, parse_line, voice

SONGS = ["trot", "ballad", "trot_full", "ballad_full"]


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
    assert s.seconds == pytest.approx(60) if "full" not in name else 185 < s.seconds < 235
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
    assert np.abs(mix.limit(x)).max() <= 10 ** (-2.4 / 20) * 1.02


def test_guitar_shapes_are_playable():
    from kband.players import STRINGS, fingering
    for name in "C C#m D/F# Em Fm F#7 G/B Am7 Bm7 Eb7 D7sus4 Bbm G#7 Am/E".split():
        for region in (0, 1):
            c = Chord(name)
            f = fingering(c, region)
            on = [(s, p) for s, p in enumerate(f) if p is not None]
            frets = [p - STRINGS[s] for s, p in on if p != STRINGS[s]]
            assert len(on) >= 4 and max(frets) - min(frets) <= 3
            assert c.third in {p % 12 for _, p in on} and {p % 12 for _, p in on} <= {*c.tones, c.bass}


def test_form_repeats_and_transposes():
    s = Song(ROOT / "songs/ballad_full.json")
    a, b = s.starts["후렴"], s.starts["후렴3"]
    assert (s.bars[b].chords[0][2].root - s.bars[a].chords[0][2].root) % 12 == 2
    line = {round(n[0][0] / 4): [p for _, _, p, _ in n if p] for tr, _, n in s.lines if "violins" in tr}
    assert [p + 2 for p in line[a]] == line[b]


def test_edit_touches_only_one_track_and_section():
    s = Song(ROOT / "songs/ballad.json")
    s.edits = [{"track": "snare", "sections": ["후렴"], "gain": -6}, {"track": "harp", "mute": True}]
    n, at = int(60 * 48000), lambda bar: int((bar + .5) * 4 * 60 / 84 * 48000)
    assert mix.gate(s, "piano", n) is None
    g = mix.gate(s, "snare", n)[:, 0]
    assert g[at(6)] == pytest.approx(1) and g[at(14)] == pytest.approx(.501, abs=.01)
    assert mix.gate(s, "harp", n).max() < 1e-4


def test_unlisted_sample_library_is_refused(tmp_path):
    from kband.sampler import cleared_repo
    for name in ("없는악기", "AVL_Drumkits", "FSS_SteelStringGuitar"):
        with pytest.raises(rights.RightsError):
            cleared_repo(name, tmp_path)


def test_numbered_sections_use_kind_and_key(tmp_path):
    """작곡 엔진이 내보내는 악보: 이름에 번호가 붙고 kind와 key가 따로 있다."""
    d = {"title": "x", "style": "trot", "bpm": 120, "key": "A", "mode": "minor", "vocal": [[0, 1, 60, "가", ""]],
         "sections": [{"name": "올림1", "kind": "올림", "key": "A", "energy": .7, "chords": "Am | Dm | E7 | F7"},
                      {"name": "후렴2", "kind": "후렴", "key": "Bb", "energy": 1.0, "chords": "Bbm | Ebm | F7 | Bbm"}]}
    f = tmp_path / "x.json"
    f.write_text(json.dumps(d), encoding="utf-8")
    s = Song(f)
    a = Arranger(s).run()
    assert [s.bars[0].key, s.bars[4].key] == [9, 10] and s.vocal[0][3] == "가"
    assert a.p["brass"].notes and not [n for n in a.p["bass"].notes if 15.2 < n[0] < 15.9]      # 올림 편성과 후렴 앞 멈춤
    assert {n[2] % 12 for n in a.p["harp"].notes} <= {(10 + i) % 12 for i in (0, 2, 3, 5, 7, 8, 10)}   # 새 조로 훑는다


def test_every_track_uses_a_cleared_recording():
    led = json.loads((ROOT / "sampled_instruments.json").read_text(encoding="utf-8"))
    for name in SONGS:
        song = Song(ROOT / "songs" / f"{name}.json")
        for k in Arranger(song).run().p:
            kind = realise.kind_of(k, song.style)
            assert kind and led[realise.REPO[kind][0]]["status"] == "allowed", k


def test_sax_files_are_named_an_octave_low(tmp_path):
    d = tmp_path / "Aerophones/Reed Aerophones/Tenor Saxophone/Vibrato"
    d.mkdir(parents=True)
    (d / "BrettTenor_Vib_Main_A#3_var1.wav").touch()
    assert players.sax_zones(tmp_path, "Vibrato")[0][:3] == (70, 70, 70)


def test_bend_holds_until_the_next_gesture():
    t, v = players.bends([(0, -1), (.1, 0), (4, -1), (4.1, 0)], 60)
    assert abs(np.interp(3.9, t, v)) < 1e-9 and np.interp(4, t, v) == -1


def test_drum_body_lands_on_the_beat():
    y = players.body([(1, .1, 36, 100), (2, .1, 38, 100)], 60, 3 * players.SR)
    assert np.abs(y[:players.SR]).max() == 0 and np.abs(y[players.SR:players.SR + 2000]).max() > .3
