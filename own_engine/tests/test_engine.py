"""사람 노래가 아니라 만들어 낸 신호로 코드가 맞게 도는지만 본다. 소리의 좋고 나쁨은 알려 주지 않는다."""
import json
import os
import sys

import numpy as np
import pytest
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import align, audio, check_recording, data, make_script, sing, train  # noqa: E401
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


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    d = tmp_path_factory.mktemp("c")
    r = make_script.make(LINES, str(d), 48, 64, 2.2)
    rows, true = json.load(open(d / "manifest.json")), []
    for i, q in enumerate(rows):
        x, _, fr = fake(json.load(open(d / q["score"])), i)
        sf.write(d / q["wav"], x, audio.SR, subtype="PCM_24")
        q.update(singer="T", consent="시험신호")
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


def test_refuses_unlicensed(tmp_path):
    for r in (dict(source="studio"), dict(source="flash", consent="x"), dict(consent="x")):
        json.dump([dict(wav="a.wav", score="a.json", singer="a", **r)], open(tmp_path / "m.json", "w"))
        with pytest.raises(PermissionError):
            data.manifest(str(tmp_path / "m.json"))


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
    items, who = train.prepare(str(d / "manifest.json"))
    # 자리 찾기: 처음 어림보다 나아야 한다
    edge = lambda f: np.cumsum(f)[:-1]
    got = [np.bincount(x["ix"].numpy()) for x in items]
    err = np.concatenate([np.abs(edge(a) - edge(b)) for a, b in zip(got, true)])
    r0 = np.concatenate([np.abs(edge(align.rough(S.tokens(json.load(open(d / q["score"]))), sum(b))) - edge(b)) for q, b in zip(rows, true)])
    print("자리 오차(프레임)", r0.mean(), "->", err.mean())
    assert err.mean() < r0.mean()
    # 학습하고, 멈췄다 이어 하고, 부른다
    train.train(items, who, str(tmp_path), "tiny", 500, 4, 2e-3, every=50, stop=150)
    p = train.train(items, who, str(tmp_path), "tiny", 500, 4, 2e-3, every=50)
    h = torch.load(p, weights_only=False)["hist"]
    print(h[0], h[-1])
    assert h[-1]["step"] == 500 and h[-1]["val"] < h[0]["val"] * .7
    # 학습에서 뺀 첫 녹음을 불러 정답과 견준다. 평균 소리를 뺀 뒤 재므로 늘 같은 소리를 내면 0점이다.
    net, _ = sing.load(p)
    sc, ref = json.load(open(d / rows[0]["score"])), items[0]["mel"].numpy()
    m, pit = sing.sing(net, sc, steps=12, temp=.6)
    m2, _ = sing.sing(net, sc, steps=12, temp=.6)
    assert np.array_equal(m, m2) and np.isfinite(m).all() and abs(len(m) - S.tokens(sc)[-1]["b"] * audio.FPS) < 2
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
    assert like(m) > .6 and like(m) > like(w) + .1 and near > .6      # 아무 음이나 내면 약 .14
