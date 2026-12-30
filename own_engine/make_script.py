"""가수에게 드릴 녹음 대본을 만든다. 가락은 이 코드가 규칙으로 새로 짓는다(남의 곡이나 남의 엔진 악보를 쓰지 않음).

    python3 make_script.py 가사.txt 결과폴더 --low 45 --high 67 --minutes 60 [--guide]
가사.txt는 한 줄에 한 소절. 소리가 고루 나오도록 줄을 고르고, 음높이, 빠르기, 창법을 바꿔 가며 되풀이한다.
--guide를 주면 귀로 들을 박자와 가락 안내음도 만든다(이어폰으로만 듣고 녹음에 섞이면 안 됨).
"""
import argparse
import collections
import json
import os

import numpy as np
import soundfile as sf

import audio
import k_lyric
import score as S

EXTRA = ["웬일인지 오늘 밤엔", "외로운 뒤뜰의 의자", "얘기해 봐요 걔 이야기", "왜 이리 쉬운가요"]      # 노랫말에 드문 소리
MAJ, MIN = [0, 2, 4, 7, 9], [0, 3, 5, 7, 10]       # 5음 음계


def units(line):
    """이 줄에 나오는 소리와 이어지는 소리 짝."""
    p = []
    for s in k_lyric.pronounce(line)["syllables"]:
        p += ["o" + s["onset"]] * bool(s["onset"]) + ["v" + s["nucleus"]] + ["c" + s["coda"]] * bool(s["coda"])
    return p, list(zip(p, p[1:]))


def order(lines):
    """아직 덜 나온 소리가 많은 줄부터 차례로 고른다."""
    U, seen, left, out = {l: units(l) for l in lines}, collections.Counter(), list(lines), []
    while left:
        b = max(left, key=lambda l: sum(1 / (1 + seen[u]) ** 2 for u in U[l][1]) / len(U[l][0]) ** .5)
        left.remove(b); out.append(b); seen.update(U[b][1])
    return out


def melody(line, rng, lo, hi, bpm, tech):
    """소절 하나의 가락. 이웃한 음으로 움직이고 끝은 길게."""
    syl = k_lyric.pronounce(line)["syllables"]
    n, beat, sc = len(syl), 60 / bpm, (MAJ, MIN)[int(rng.integers(2))]
    root = int(rng.integers(lo, lo + 12))
    ladder = [m for m in range(lo, hi + 1) if (m - root) % 12 in sc]
    k, t, ns = int(rng.integers(len(ladder) // 2 + 1)), 2 * beat + .5, []
    peak = rng.integers(n // 2, n) if n > 1 else 0
    for i, s in enumerate(syl):
        last = i == n - 1
        d = 3. if last else 1. if s["word_last"] and rng.random() < .6 else .5
        k += int(rng.integers(-1, 3) if i <= peak else rng.integers(-2, 2))
        k = -k if k < 0 else 2 * len(ladder) - 2 - k if k >= len(ladder) else k      # 끝에 닿으면 되돌아온다
        k = int(np.clip(k, 0, len(ladder) - 1))
        long = last or d == 1. and rng.random() < .3
        te = tech if long or tech in ("여리게", "세게", "가성") else ""
        if last and tech == "꺾기" and k:                                 # 끄는 음을 넣어 한 글자에 두 음
            ns += [[t, beat, ladder[k], i, te], [t + beat, 2 * beat, ladder[k - 1], i, te]]
        else:
            ns.append([t, d * beat, ladder[k], i, te])
        t += d * beat
    return {"bpm": bpm, "lines": [{"text": line, "notes": [[round(a, 4), round(b, 4), int(m), i, e] for a, b, m, i, e in ns]}]}


def guide(sc):
    ns, beat = S.notes(sc), 60 / sc["bpm"]
    T = int((ns[-1][0] + ns[-1][1] + 1) * audio.SR)
    x = np.zeros(T)
    for a, d, m, _ in ns:
        t = np.arange(int(d * audio.SR)) / audio.SR
        w = 440 * 2 ** ((m - 69) / 12) * 2 * np.pi * t
        y = (np.sin(w) + .4 * np.sin(2 * w) + .2 * np.sin(3 * w)) * np.exp(-1.5 * t) * .2 * np.minimum(1, (t[::-1]) / .02)
        i = int(a * audio.SR); x[i:i + len(y)] += y[:T - i]
    t = np.arange(int(.03 * audio.SR)) / audio.SR
    for q in np.arange(.5, T / audio.SR - .1, beat):
        i = int(q * audio.SR); x[i:i + len(t)] += .3 * np.sin(2 * np.pi * 1500 * t) * np.exp(-150 * t)
    return x.astype("float32")


def make(lines, out, lo, hi, minutes, guides=False, seed=1):
    os.makedirs(out, exist_ok=True)
    rng, rows, sec, book = np.random.default_rng(seed), [], 0., []
    lines, i = order(sorted(set(lines) | set(EXTRA))), 0
    span = max(7, (hi - lo) // 2)
    while sec < minutes * 60:
        tech = S.TECH[(i + i // len(lines)) % len(S.TECH)]
        band = (i * 5 + i // len(lines)) % 3                             # 낮은, 가운데, 높은 음역을 고루
        band = 2 if tech == "가성" else max(1, band) if tech == "세게" else band     # 가성은 높은 데서, 세게는 낮은 데를 빼고
        a = lo + (hi - lo - span) * band // 2
        l = lines[i % len(lines)]
        sc = melody(l, rng, a, a + span, int(rng.choice([66, 76, 88, 104])), tech)
        bad = S.check(sc)
        if bad:
            raise ValueError(bad)
        n = f"a{i + 1:04d}"
        json.dump(sc, open(os.path.join(out, n + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
        if guides:
            sf.write(os.path.join(out, n + "_안내음.flac"), guide(sc), audio.SR)
        rows.append(dict(wav=n + ".wav", score=n + ".json", singer="", consent="", source="studio"))
        book.append(f"| {n} | {l} | {sc['bpm']} | {tech or '기본'} | {('낮게', '가운데', '높게')[band]} |")
        sec += sum(x[1] for x in S.notes(sc)); i += 1
    json.dump(rows, open(os.path.join(out, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    with open(os.path.join(out, "대본.md"), "w", encoding="utf-8") as f:
        f.write("| 번호 | 가사 | 빠르기 | 부르는 법 | 음역 |\n|---|---|---|---|---|\n" + "\n".join(book) + "\n")
    have = {u for l in lines[:i] for u in units(l)[0]}
    miss = [p for p in S.PHONES[3:] if p not in have]
    return dict(takes=i, minutes=round(sec / 60, 1), missing=miss)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("lyrics"); p.add_argument("out")
    p.add_argument("--low", type=int, default=45); p.add_argument("--high", type=int, default=67)
    p.add_argument("--minutes", type=float, default=60); p.add_argument("--guide", action="store_true")
    a = p.parse_args()
    L = [l.strip() for l in open(a.lyrics, encoding="utf-8") if len(k_lyric.words(l)) and l.strip()[0] not in "[#"]
    print(json.dumps(make(L, a.out, a.low, a.high, a.minutes, a.guide), ensure_ascii=False))
