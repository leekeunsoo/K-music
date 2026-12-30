"""carry.py를 Flash의 실제 코드(Computation, Session.fork)로 시험한다. GPU와 모델은 필요 없다.

    PYTHONPATH=<ACE-Music-V1-Flash 폴더> python3 test_carry.py
"""
import tempfile
from pathlib import Path

import numpy as np
from acemusic.engine import Computation
from acemusic.options import validate_options

import carry

FIRST = 200000


def song(root, key, seconds, prefix, seed, made=None):
    n = int((made or seconds) * 25)
    r = np.random.default_rng(seed)
    o = validate_options(dict(caption=key, lyrics="가", duration=seconds, seed=seed, abc=True))
    c = Computation(root, o, key, "a" + key, lambda _: None)
    tok = [int(t) for t in r.integers(0, 1000, n)]
    ids = [FIRST + t for t in tok]
    if key == "short":
        ids.insert(100, 7)                                        # 음악이 아닌 구분 토큰이 섞여도 자리를 지키는지
    c.state = dict(stage="music", prefix=prefix, ids=ids, music_tokens=tok, music_id_range=[FIRST, FIRST + 20000],
                   lm_complete=True, plan="", metadata={}, abc="X:1", condition={})
    c.timeline.latent = r.normal(size=(n, 128)).astype("f4")
    pcm = r.normal(size=(n * 1920, 2)).astype("<f4")
    c.pcm.write_bytes(pcm.tobytes())
    c.timeline.committed = len(pcm)
    if made:                                                       # 첫 소리만 나온 채 멈춘 노래
        c.state.pop("lm_complete")
        c.timeline.first_packet_latent, c.timeline.latent = c.timeline.latent, np.empty((0, 128), "f4")
        c.timeline.pending = pcm[:500]
    c.status = "paused" if made else "complete"
    c.save()
    return c, pcm


for made in (3, 150):
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        s, sp = song(root, "short", 66, [1, 2], 1)
        f, fp = song(root, "full", 150, [3, 4, 5], 2, made)
        assert carry.carry(root / "short", root / "full") == 66
        again = Computation(root, f.options, "full", "afull", lambda _: None)
        again.load(f.checkpoint.name)
        again.status = "complete"
        again.branch_spec = ("new", "anew")
        b = again.fork(root, 9, 65.0)
        cut = 65 * 25 // 2 * 2
        assert b.state["prefix"] == [3, 4, 5]                          # 긴 노래의 가사와 악보
        assert b.state["music_tokens"] == s.state["music_tokens"][:cut]  # 짧은 노래의 목소리
        assert b.state["ids"] == s.state["ids"][:cut + 1]
        assert np.array_equal(b.timeline.latent, s.timeline.latent[:cut])
        assert b.pcm.read_bytes() == sp[:cut * 1920].tobytes()          # 소리도 한 표본까지 같다
        assert b.timeline.committed == cut * 1920 and b.options["duration"] == 150
        assert "lm_complete" not in b.state
print("통과: 짧은 노래의 토큰, 잠재 벡터, 소리를 그대로 두고 긴 악보로 이어 부를 상태가 만들어졌다")
