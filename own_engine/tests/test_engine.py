"""사람 노래가 아니라 만들어 낸 신호로 코드가 맞게 도는지만 본다. 소리의 좋고 나쁨은 알려 주지 않는다."""
import hashlib
import json
import os
import struct
import types
import sys

import numpy as np
import pytest
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import align, audio, check_recording, data, make_script, prepare_data, rights, sing, train, voice_range  # noqa: E401
import score as S

torch.set_num_threads(4)
LINES = ["항구 끝에 등대 불빛이", "밤새 나를 깨우네요", "파도야 너는 좋겠구나", "그 사람 곁에 가니까", "낙엽이 묻는 말", "잘 있나요"]


def fake(sc, seed):
    """음소마다 다른 공명을 가진 배음 신호. 정답 자리도 함께 돌려준다."""
    rng, sc = np.random.default_rng(seed), json.loads(json.dumps(sc))
    ns = sc["lines"][0]["notes"]
    e = [0, *rng.uniform(-.06, .06, len(ns) - 1), 0]                      # 사람처럼 박자가 조금씩 어긋남
    for q, a, b in zip(ns, e, e[1:]):
        q[0], q[1] = q[0] + a, q[1] + b - a
    tok = S.tokens(sc)
    fr = S.place(tok, [{1: .09, 3: .1}.get(S.kind(x["p"]), 0) * rng.uniform(.6, 1.4) for x in tok], audio.FPS)
    T = sum(fr) * audio.HOP
    g, _, _ = data.guide(S.notes(sc), sum(fr))
    f = np.interp(np.arange(T), (np.arange(len(g)) + .5) * audio.HOP, 440 * 2 ** ((g - 69) / 12))
    ph, x, i = np.cumsum(2 * np.pi * f / audio.SR), np.zeros(T), 0
    for t, n in zip(tok, fr):
        j, r = i + n * audio.HOP, np.random.default_rng(S.PID[t["p"]])
        F, k = r.uniform([250, 900, 2300], [900, 2300, 4000]), S.kind(t["p"])
        if k in (2, 3):
            for h in range(1, 30):
                q = h * f[i:j]
                x[i:j] += np.sin(h * ph[i:j]) * sum(np.exp(-((q - c) / 150) ** 2) for c in F) * (.2 if k == 2 else .07)
        elif k == 1:
            z = np.fft.rfft(rng.normal(size=j - i)); q = np.fft.rfftfreq(j - i, 1 / audio.SR)
            x[i:j] += np.fft.irfft(z * np.exp(-((q - F[2] * 2) / 900) ** 2), j - i) * .1
        elif t["p"] == "AP":                                             # 숨소리
            z = np.fft.rfft(rng.normal(size=j - i)); q = np.fft.rfftfreq(j - i, 1 / audio.SR)
            x[i:j] += np.fft.irfft(z * np.exp(-((q - 1800) / 900) ** 2), j - i) * .01
        i = j
    return (x + rng.normal(size=T) * 1e-4).astype("float32") * .5, tok, fr


def permit(d, name, **ok):
    """시험용 권리 장부."""
    (d / "허락.txt").write_text("허락")
    b = {name: dict(name=name, credit="출처 " + name, proof="허락.txt", ok=ok,
                    proof_sha256=hashlib.sha256((d / "허락.txt").read_bytes()).hexdigest())}
    json.dump(b, open(d / "rights.json", "w"))
    return str(d / "rights.json")


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    d = tmp_path_factory.mktemp("c")
    r = make_script.make(LINES, str(d), 48, 64, 2.2)
    rows, true = json.load(open(d / "manifest.json")), []
    for i, q in enumerate(rows):
        x, _, fr = fake(json.load(open(d / q["score"])), i)
        sf.write(d / q["wav"], x, audio.SR, subtype="PCM_24")
        q.update(singer="T", rights="시험신호")
        true.append(fr)
    json.dump(rows, open(d / "manifest.json", "w"))
    assert r["takes"] == len(rows)
    return d, rows, true


def test_tokens_follow_pronunciation():
    sc = {"lines": [{"text": "낙엽이", "notes": [[1, .5, 60, 0], [1.5, .5, 62, 1], [2, .5, 64, 2], [2.5, .5, 62, 2, "꺾기"]]}]}
    assert S.check(sc) == []
    t = S.tokens(sc)
    assert [x["p"] for x in t] == ["SP", "AP", "oㄴ", "vㅏ", "oㄱ", "vㅕ", "oㅂ", "vㅣ", "SP"]
    f = S.place(t, [.08] * len(t), audio.FPS)
    assert sum(f) == round(3.3 * audio.FPS) and min(f) > 0
    assert abs(sum(f[:3]) / audio.FPS - 1) < .02                          # 모음이 음표 시작에 온다
    sc["lines"][0]["notes"].pop(1)
    assert S.check(sc)


def test_f0_accuracy():
    t = np.arange(audio.SR * 2) / audio.SR
    for m in (45, 57.3, 69):
        x = sum(np.sin(2 * np.pi * h * 440 * 2 ** ((m - 69) / 12) * t) / h for h in range(1, 9)) * .1
        p, _ = audio.f0(x, np.full(170, round(m)))
        assert np.abs(p[5:-5] - m).max() < .1


def test_mel_shape_and_filter():
    x = np.sin(2 * np.pi * 1000 * np.arange(audio.SR) / audio.SR).astype("float32")
    m = audio.mel(x)
    assert m.shape == (audio.SR // audio.HOP, 128)
    assert abs(int(m[40].argmax()) - int(audio.FB[:, round(1000 * audio.NFFT / audio.SR)].argmax())) <= 1


def test_real_book_blocks_everything():
    b, _ = rights.book()
    assert {"aihub-465", "aihub-473", "flash", "tts"} <= set(b)
    for n in [*(k for k in b if k != "lem-corpus"), "처음 보는 자료", ""]:
        for place in rights.PLACES:
            with pytest.raises(rights.Blocked):
                rights.train_ok([n], place)
        with pytest.raises(rights.Blocked):
            rights.release_ok([n])


def test_open_corpus_is_credited():
    assert "wik_wav" in rights.train_ok(["lem-corpus"], "abroad")["lem-corpus"]
    assert "CC BY 4.0" in rights.release_ok(["lem-corpus"])[0]


def test_rights_need_place_and_proof(tmp_path):
    p = permit(tmp_path, "자료", train_kr=True, train_abroad=None)
    assert rights.train_ok(["자료"], "kr", p)
    for bad in (lambda: rights.train_ok(["자료"], "abroad", p), lambda: rights.train_ok(["자료"], "어디", p),
                lambda: rights.train_ok(["자료", "모름"], "kr", p), lambda: rights.release_ok(["자료"], p), lambda: rights.release_ok([], p)):
        with pytest.raises(rights.Blocked):
            bad()
    (tmp_path / "허락.txt").write_text("바뀐 글")
    with pytest.raises(rights.Blocked):
        rights.train_ok(["자료"], "kr", p)


def smf(notes, words=()):
    ev = sorted([(int(a * 960), 1, bytes([0x90, m, 90])) for a, b, m in notes] + [(int(b * 960), 0, bytes([0x90, m, 0])) for a, b, m in notes]
                + [(int(a * 960), 1, b"\xff\x05" + bytes([len(w.encode())]) + w.encode()) for a, w in words])
    t, body = 0, b""
    for q, _, x in ev:
        d = q - t; t = q
        body += (bytes([d >> 7 | 128, d & 127]) if d > 127 else bytes([d])) + x
    return b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480) + b"MTrk" + struct.pack(">I", len(body) + 4) + body + b"\0\xff\x2f\0"


def test_aihub_formats(tmp_path):
    src = tmp_path / "src"; src.mkdir()
    N = [(1, 1.5, 60, "항"), (1.5, 2, 62, "구"), (2, 2.4, 64, ""), (3, 3.5, 60, "끝"), (3.5, 4.2, 59, "에")]
    f = lambda a, b, m, l, br=False: dict(start_time=str(a), end_time=str(b), length=str(b - a), midi_num=m, note_name="", lyric=l,
                                           is_bending=False, is_vibrt=a == 3.5, is_breath=br)
    sf.write(src / "ba_S07_1.wav", np.zeros(48000 * 5, "f4"), 48000)
    js = dict(data_info={}, notes=[*[f(*n) for n in N], f(2.6, 2.9, 0, "", True)])
    json.dump(js, open(src / "ba_S07_1.json", "w"))
    with pytest.raises(rights.Blocked):
        prepare_data.convert("aihub-473", str(src), str(tmp_path / "x"), "kr")           # 진짜 장부는 막는다
    assert not (tmp_path / "x").exists()
    r = prepare_data.convert("aihub-473", str(src), str(tmp_path / "o"), "kr", permit(tmp_path, "aihub-473", train_kr=True))
    assert len(r) == 2 and {x["singer"] for x in r} == {"S07"}
    a, b = (json.load(open(tmp_path / "o" / x["score"]))["lines"][0] for x in r)
    assert a["text"] == "항구" and [n[3] for n in a["notes"]] == [0, 1, 1] and abs(a["notes"][0][0] - .4) < 1e-6
    assert b["text"] == "끝에" and b["notes"][1][4] == "떨림"
    # 465: 가사 없는 MIDI + 전사 글, 가사 있는 MIDI
    s2 = tmp_path / "s2"; s2.mkdir()
    M = [n[:3] for n in N if n[3]]
    for n, mid, txt in (("a", smf(M), "항구 끝에"), ("b", smf([n[:3] for n in N], [(n[0], n[3]) for n in N if n[3]]), ""), ("c", smf(M), "항구")):
        (s2 / (n + ".mid")).write_bytes(mid)
        json.dump({"speaker": {"SpeakerName": "07"}, "text": {"LabelText": txt}}, open(s2 / (n + ".json"), "w"))
        sf.write(s2 / (n + ".wav"), np.zeros(48000 * 5, "f4"), 48000)
    out = []
    r = prepare_data.convert("aihub-465", str(s2), str(tmp_path / "o2"), "kr", permit(tmp_path, "aihub-465", train_kr=True), out.append)
    assert [x["wav"] for x in r] == ["a_000.flac", "a_001.flac", "b_000.flac", "b_001.flac"] and "글자" in " ".join(out)
    assert json.load(open(tmp_path / "o2" / "b_000.json"))["lines"] == json.load(open(tmp_path / "o" / r[0]["score"].replace("a_", "ba_S07_1_")))["lines"]


def test_range(corpus):
    d, rows, _ = corpus
    R = voice_range.ranges(data.rows(str(d / "manifest.json")))["T"]
    assert 48 <= R["low"] < R["easy_high"] <= R["high"] <= 64
    sc = {"lines": [{"text": "잘 있나요", "notes": [[i, 1, m, i] for i, m in enumerate((R["low"] + 7, R["high"] + 5, R["high"] + 4, R["low"] + 9))]}]}
    f = voice_range.fit(sc, R)
    assert f["keys"] <= -5 and f["inside"] == 1


def test_recording_check(corpus):
    d, rows, _ = corpus
    sc = json.load(open(d / rows[0]["score"]))
    x, _ = sf.read(d / rows[0]["wav"])
    ok = check_recording.one(str(d / rows[0]["wav"]), sc)
    assert ok["ok"], ok
    n = np.random.default_rng(0).normal(size=len(x))
    for y, w in ((np.clip(x * 50, -1, 1), "넘쳐"), (x + n * .01, "잡음"), (x[:len(x) // 2], "끊김"), (n * 1e-4, "작음")):
        sf.write(d / "bad.wav", y, audio.SR, subtype="PCM_24")
        assert w in " ".join(check_recording.one(str(d / "bad.wav"), sc)["why"]), w
    up = json.loads(json.dumps(sc))
    for q in up["lines"][0]["notes"]:
        q[2] += 2
    assert "음이 악보와" in " ".join(check_recording.one(str(d / rows[0]["wav"]), up)["why"])


def test_learns_and_sings(corpus, tmp_path):
    d, rows, true = corpus
    book = permit(tmp_path, "시험신호", train_kr=True)
    P = train.prepare(str(d / "manifest.json"), str(tmp_path / "clips"), "kr", book=book)
    items = train.Clips(P["dir"], P["files"])
    assert len(items) == len(rows)
    edge = lambda f: np.cumsum(f)[:-1]
    got = [np.bincount(items[i]["ix"].numpy()) for i in range(len(items))]
    err = np.concatenate([np.abs(edge(a) - edge(b)) for a, b in zip(got, true)])
    r0 = np.concatenate([np.abs(edge(align.rough(S.tokens(json.load(open(d / q["score"]))), sum(b))) - edge(b)) for q, b in zip(rows, true)])
    print("자리 오차(프레임)", r0.mean(), "->", err.mean())
    assert err.mean() < r0.mean()
    kw = dict(size="tiny", steps=500, batch=4, lr=2e-3, every=50)
    train.train(P, str(tmp_path), stop=150, **kw)                         # 멈췄다가
    p = train.train(P, str(tmp_path), **kw)                               # 이어 한다
    h = torch.load(p, weights_only=True)["hist"]
    print(h[0], h[-1])
    assert h[-1]["step"] == 500 and h[-1]["val"] < h[0]["val"] * .7
    # 학습에서 뺀 첫 녹음을 불러 정답과 견준다. 평균 소리를 뺀 뒤 재므로 늘 같은 소리를 내면 0점이다.
    net, who, credit = sing.load(p)
    assert credit == {"시험신호": "출처 시험신호"}
    sc, ref = json.load(open(d / rows[0]["score"])), items[0]["mel"].numpy()
    m, pit = sing.sing(net, sc, sing.voice(who, "T"), steps=12, temp=.6)
    m2, _ = sing.sing(net, sc, steps=12, temp=.6)
    assert np.allclose(m, m2, atol=1e-4) and np.isfinite(m).all() and abs(len(m) - S.tokens(sc)[-1]["b"] * audio.FPS) < 2
    other = json.loads(json.dumps(sc))
    other["lines"][0]["text"] = "".join("라" if "가" <= c <= "힣" else c for c in sc["lines"][0]["text"])
    w, _ = sing.sing(net, other, steps=12, temp=.6)
    mu, n = net.stat[0, 3:].numpy(), min(len(m), len(ref))
    sung = data.guide(S.notes(sc), n, hold=False)[0] > 0
    like = lambda a: np.corrcoef((a[:n] - mu)[sung].ravel(), (ref[:n] - mu)[sung].ravel())[0, 1]
    g, _, _ = data.guide(S.notes(sc), len(m), hold=False)
    q, _ = audio.f0(audio.griffinlim(m), g[:len(m) - 1])
    v = (q > 0) & (g[:len(q)] > 0)
    near = (np.abs(q[v] - g[:len(q)][v]) < 1).mean()
    print("정답과 닮음", like(m), "가사를 바꾸면", like(w), "음 맞음", near, "울림", v.sum() / (g > 0).sum())
    assert like(m) > .6 and like(m) > like(w) + .1 and near > .6          # 아무 음이나 내면 약 .14
    with pytest.raises(rights.Blocked):                                   # 판매 허락이 없으면 발매용은 막힌다
        sing.main(types.SimpleNamespace(model=p, dev="cpu", release=True))
    with pytest.raises(ValueError):
        sing.voice(who, "없는가수")


def test_mixes_singers():
    torch.manual_seed(0)
    net = sing.Singer("tiny", 3).eval()
    who, sc = {"A": 0, "B": 1, "C": 2}, {"lines": [{"text": "잘 있나요", "notes": [[.5 + i * .4, .4, 60 + i, i] for i in range(4)]}]}
    a = [sing.sing(net, sc, sing.voice(who, t), steps=2)[0] for t in ("A", "A:1,B:0", "B", "A:0.5,B:0.5")]
    n = min(map(len, a))
    assert np.allclose(a[0], a[1]) and len({x.shape for x in a}) >= 1 and np.isfinite(a[3][:n]).all()


@pytest.mark.skipif(not os.environ.get("BIGVGAN"), reason="BIGVGAN=<폴더>를 주면 소리까지 만들어 본다")
def test_real_vocoder():
    t = np.arange(audio.SR) / audio.SR
    x = (sum(np.sin(2 * np.pi * h * 220 * t) / h for h in range(1, 20)) * .1).astype("float32")
    with torch.no_grad():
        y = sing.bigvgan(os.environ["BIGVGAN"], "cpu")(audio.mel(x))
    p, _ = audio.f0(y, np.full(80, 57))
    assert np.abs(p[8:-8] - 57).max() < .1
