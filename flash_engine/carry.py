"""우리가 만든 짧은 노래의 목소리 그대로, 긴 악보를 따라 뒤를 이어 부르게 준비한다.

    python3 carry.py 짧은노래폴더 긴노래폴더

두 폴더는 Flash가 남긴 생성 기록(versions/<id>)이고, 두 악보는 짧은 노래가 끝나는 곳까지 같아야 한다.
긴 노래의 지시문(가사, 악보, 계획)은 그대로 두고 음악 토큰, 잠재 벡터, 소리를 짧은 노래의 것으로 바꾼다.
긴 노래는 소리가 나기 시작한 뒤 바로 멈춰(pause) 두면 되므로 끝까지 부를 필요가 없다.
그 다음 Flash의 정식 기능인 retake(seconds)를 긴 노래에 부르면, 모델은 짧은 노래를 자기가 방금 부른 것으로 알고 이어 부른다.

생성 기록이 없는 음원은 Flash에 올려 encode한 폴더를 짧은 노래로 쓸 수 있다. 다만 그 인코더를 만든 사람들은
연구·학습·개인용이라고 적어 두었으므로, 허락을 확인하기 전에는 내부 시험에만 쓴다.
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
    if len(sd["latent"]) < n:
        raise ValueError("짧은 노래의 잠재 벡터가 모자란다")
    pcm = np.fromfile(Path(short) / "audio.f32", "<f4")
    pcm = np.pad(pcm, (0, max(0, n * SAMPLES * 2 - len(pcm))))[:n * SAMPLES * 2]
    f["ids"], f["music_tokens"] = s["ids"][:positions(s)[n - 1] + 1], s["music_tokens"][:n]
    f.pop("lm_complete", None)
    fd.update(latent=sd["latent"][:n], pending=np.empty((0, 2), "f4"), first_packet_latent=np.empty((0, sd["latent"].shape[1]), "f4"))
    fm.update(committed=n * SAMPLES, retake=False, first_pcm=True)
    pcm.astype("<f4").tofile(Path(full) / "audio.f32")
    tmp = fp.with_suffix(".new.npz")
    np.savez(tmp, metadata=json.dumps(fm, ensure_ascii=False), **fd)
    os.replace(tmp, fp)
    return n / 25


if __name__ == "__main__":
    print(f"앞 {carry(sys.argv[1], sys.argv[2]):.2f}초를 옮겼다")
