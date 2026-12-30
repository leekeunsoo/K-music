"""우리가 만든 짧은 노래의 목소리 그대로, 긴 악보를 따라 뒤를 이어 부르게 준비한다.

    python3 carry.py 짧은노래폴더 긴노래폴더

두 폴더는 Flash가 남긴 생성 기록(versions/<id>)이고, 두 악보는 짧은 노래가 끝나는 곳까지 같아야 한다.
긴 노래의 지시문(가사, 악보, 계획)은 그대로 두고 앞부분의 음악 토큰, 잠재 벡터, 소리만 짧은 노래의 것으로 바꾼다.
그 다음 Flash의 정식 기능인 retake(seconds)를 긴 노래에 부르면, 모델은 짧은 노래를 자기가 방금 부른 것으로 알고 이어 부른다.

바깥 음원을 토큰으로 바꾸는 인코더(연구·개인용 허락뿐)는 쓰지 않는다. 그래서 생성 기록이 없는 음원에는 쓸 수 없다.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

SAMPLES = 1920                                                    # 토큰 하나 = 0.04초 = 48kHz 소리 1920개


def newest(folder):
    f = sorted(Path(folder).glob("compute-*.npz"), key=os.path.getmtime)
    f = [p for p in f if ".tmp" not in p.name]
    if not f:
        raise ValueError(f"생성 기록이 없다: {folder}")
    return f[-1]


def read(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    return json.loads(d.pop("metadata").item()), d


def positions(state):
    a, b = state["music_id_range"]
    return [i for i, t in enumerate(state["ids"]) if a <= t <= b]


def carry(short, full):
    sp, fp = newest(short), newest(full)
    (sm, sd), (fm, fd) = read(sp), read(fp)
    s, f = sm["state"], fm["state"]
    if s["stage"] != "music" or f["stage"] != "music" or s["music_id_range"] != f["music_id_range"]:
        raise ValueError("두 노래 모두 같은 모델로 음악 단계까지 만들어져 있어야 한다")
    n = len(s["music_tokens"]) // 2 * 2
    if not (len(sd["latent"]) >= n and len(f["music_tokens"]) >= n and len(fd["latent"]) >= n):
        raise ValueError("긴 노래가 짧은 노래보다 짧거나 기록이 모자란다")
    f["ids"] = s["ids"][:positions(s)[n - 1] + 1] + f["ids"][positions(f)[n - 1] + 1:]
    f["music_tokens"] = s["music_tokens"][:n] + f["music_tokens"][n:]
    fd["latent"] = np.concatenate((sd["latent"][:n], fd["latent"][n:]))
    pcm = np.fromfile(Path(short) / "audio.f32", "<f4", n * SAMPLES * 2)
    if len(pcm) != n * SAMPLES * 2:
        raise ValueError("짧은 노래의 소리가 모자란다")
    with open(Path(full) / "audio.f32", "r+b") as o:
        o.write(pcm.tobytes())
    tmp = fp.with_suffix(".new.npz")
    np.savez(tmp, metadata=json.dumps(fm, ensure_ascii=False), **fd)
    os.replace(tmp, fp)
    return n / 25


if __name__ == "__main__":
    print(f"앞 {carry(sys.argv[1], sys.argv[2]):.2f}초를 바꿨다")
