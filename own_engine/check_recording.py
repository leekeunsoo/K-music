"""가수 녹음을 받은 자리에서 검사한다. 하나라도 걸리면 다시 부를 까닭을 적는다.

    python3 check_recording.py manifest.json 결과.json
"""
import json
import os
import sys

import numpy as np
import soundfile as sf

import audio
import data
import score as S


def one(wav, sc):
    why, i = list(S.check(sc)), sf.info(wav)
    if why:
        return dict(ok=False, why=why)
    if i.samplerate < 44100:
        why.append(f"표본율 {i.samplerate}Hz (44100 이상이어야 함)")
    if "16" not in i.subtype and "24" not in i.subtype and "FLOAT" not in i.subtype:
        why.append(f"저장 형식 {i.subtype} (WAV 24비트로 저장)")
    x = audio.load(wav)
    if len(x) < S.tokens(sc)[-1]["a"] * audio.SR:
        return dict(ok=False, why=why + ["노래가 끝나기 전에 녹음이 끊김"])
    peak = float(np.abs(x).max())
    if peak >= .999:
        why.append("소리가 넘쳐 찌그러짐")
    if peak < .05:
        why.append("소리가 너무 작음")
    ns, T = S.notes(sc), audio.mel(x).shape[0]
    g, _, _ = data.guide(ns, T, hold=False)
    r = np.sqrt(np.convolve(x ** 2, np.ones(audio.HOP) / audio.HOP, "same")[audio.HOP // 2::audio.HOP][:T] + 1e-12)
    g = g[:len(r)]
    snr = 20 * np.log10(np.median(r[g > 0]) / np.percentile(r, 3))      # 노래와 가장 조용한 곳의 차이
    if snr < 40:
        why.append(f"잡음이 큼 (노래와 배경의 차이 {snr:.0f}dB, 40 이상이어야 함)")
    p, _ = audio.f0(x, g)
    v = (p > 0) & (g > 0)
    voiced = v.sum() / max(1, (g > 0).sum())
    off = float(np.median(p[v] - g[v])) if v.any() else 0.
    near = float((np.abs(p[v] - g[v]) < 1).mean()) if v.any() else 0.
    if voiced < .5:
        why.append("노래가 악보 자리에 없음 (박자나 파일을 확인)")
    elif abs(off) > .4 or near < .7:
        why.append(f"음이 악보와 다름 (평균 {off * 100:+.0f}센트, 맞은 비율 {near:.0%})")
    return dict(ok=not why, why=why, snr=round(float(snr), 1), peak=round(peak, 3), pitch_ok=round(near, 3),
                sec=round(float((g > 0).sum() / audio.FPS), 1))


def main(man, out):
    rows, res = data.manifest(man), {}
    for r in rows:
        res[os.path.basename(r["wav"])] = one(r["wav"], json.load(open(r["score"], encoding="utf-8")))
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    good = sum(v["sec"] for v in res.values() if v["ok"])
    print(f"통과 {sum(v['ok'] for v in res.values())}/{len(res)}, 쓸 수 있는 노래 {good / 60:.1f}분")
    for k, v in res.items():
        if not v["ok"]:
            print("다시:", k, "/ ".join(v["why"]))


if __name__ == "__main__":
    main(*sys.argv[1:3])
