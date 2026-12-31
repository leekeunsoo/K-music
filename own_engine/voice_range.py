"""음역 검사기. 가수마다 어느 높이를 얼마나 불렀는지 재고, 새 곡이 그 음역에 맞는지와 옮길 반음 수를 알려 준다.

    python3 voice_range.py manifest.json                       # 가수별 음역
    python3 voice_range.py manifest.json --song 악보.json       # 곡에 맞는 가수와 조옮김
"""
import argparse
import collections
import json

import numpy as np

import data
import score as S

NAMES = "C C# D D# E F F# G G# A A# B".split()


def name(m):
    return f"{NAMES[int(round(m)) % 12]}{int(round(m)) // 12 - 1}"


def ranges(rows):
    """배운 음역. 1초도 안 되는 높이는 믿지 않으므로, 가장자리는 2초 넘게 부른 음까지만 센다."""
    H = collections.defaultdict(lambda: np.zeros(128))
    for r in rows:
        for _, d, m, _ in S.notes(json.load(open(r["score"], encoding="utf-8"))):
            H[r["singer"]][int(m)] += d
    out = {}
    for w, h in sorted(H.items()):
        ok = np.flatnonzero(h >= 2)
        if len(ok):
            c = np.cumsum(h) / h.sum()
            out[w] = dict(low=int(ok[0]), high=int(ok[-1]), easy_low=int(np.searchsorted(c, .1)),
                          easy_high=int(np.searchsorted(c, .9)), minutes=round(h.sum() / 60, 1), hist=h)
    return out


def fit(sc, r, most=7):
    """곡을 몇 반음 옮기면 배운 음을 가장 많이 쓰는가. (옮길 반음, 배운 음역 안의 비율, 벗어나는 최고·최저 음)"""
    ns = S.notes(sc)
    best = None
    for k in sorted(range(-most, most + 1), key=abs):
        m = np.array([int(n[2]) + k for n in ns]); d = np.array([n[1] for n in ns])
        inside = ((m >= r["low"]) & (m <= r["high"])) @ d / d.sum()
        # 음역 안에 들어오면, 많이 불러 본 높이일수록 낫다
        dens = (r["hist"][np.clip(m, 0, 127)] / r["hist"].max()) @ d / d.sum()
        v = (round(float(inside), 3), round(float(dens), 3) - .02 * abs(k))
        if best is None or v > best[0]:
            best = (v, k, int(m.min()), int(m.max()))
    return dict(keys=best[1], inside=best[0][0], low=best[2], high=best[3])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest"); p.add_argument("--song")
    a = p.parse_args()
    R = ranges(data.rows(a.manifest))
    if a.song:
        sc = json.load(open(a.song, encoding="utf-8"))
        for w, f in sorted(((w, fit(sc, r)) for w, r in R.items()), key=lambda x: (-x[1]["inside"], abs(x[1]["keys"]))):
            print(f"{w}: {f['keys']:+d}반음 옮기면 배운 음역 안 {f['inside']:.0%} ({name(f['low'])}~{name(f['high'])})")
    else:
        for w, r in R.items():
            print(f"{w}: {name(r['low'])}~{name(r['high'])}, 편한 높이 {name(r['easy_low'])}~{name(r['easy_high'])}, {r['minutes']}분")
