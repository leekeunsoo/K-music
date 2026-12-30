"""사용 금지 (2026-12-30, 대표 청취 불합격: "기계음에 떠듬 떠듬 로보트냐"). 말하는 AI 목소리를 악보에 맞춰 늘이거나 이어 붙여
부르게 하는 방식은 앞으로 쓰지 않는다. 기록으로만 남긴다. 개선이나 추가 시험도 하지 않는다.

줄마다 만들어 둔 말소리를 모두 불러 보고, 가사가 들리고 덜 긁히는 것을 고른다.

    python3 pick_takes.py 작업폴더 말소리폴더 [줄번호...]     # 점수를 picks_{줄}.json에 남긴다
"""
import difflib
import glob
import json
import re
import sys

import librosa
import numpy as np
import parselmouth
import soundfile as sf

import k_sing as K

KEY = -22


def heard(a, b):
    p, q = (re.sub("[^가-힣]", "", t) for t in (a, b))
    return sum(k.size for k in difflib.SequenceMatcher(None, p, q, autojunk=False).get_matching_blocks()) / max(len(p), len(q), 1)


def clean(x, notes, t0):
    """음표 가운데에서 맑게 울리는 시간의 비율과, 튀는 소리의 크기(dB)."""
    h = parselmouth.Sound(x / np.abs(x).max(), K.SR).to_harmonicity_cc(time_step=.02, minimum_pitch=75, silence_threshold=.003)
    t, v, ok, lv = h.xs() + t0, h.values[0], [], []
    for a, d, _ in notes:
        ok += list(v[(t > a + .04) & (t < a + d - .06)] > 8)
        s = x[int((a - t0 + .03) * K.SR):int((a - t0 + d - .05) * K.SR)]
        lv.append(np.sqrt(np.mean(s ** 2)))
    return float(np.mean(ok)), float(20 * np.log10(np.abs(x).max() / np.median(lv)))


def main(root, src, only):
    from faster_whisper import WhisperModel
    W = WhisperModel("deepdml/faster-whisper-large-v3-turbo-ct2", device="cpu", compute_type="int8", cpu_threads=2)
    al, voc = K.Aligner(f"{root}/w2v"), K.Vocoder(f"{root}/vb_chiaki/Chiaki/dsvocoder/chiaki_vocoder_2026.12.2.onnx")
    seg = json.load(open(f"{root}/seg.json"))
    for k in only or range(len(seg)):
        o, r = seg[k], []
        for f in sorted(glob.glob(f"{src}/L{k}_*.wav")):
            y, sr = sf.read(f)
            t, c = al(librosa.resample(y, orig_sr=sr, target_sr=16000), o["syl"])
            for kind, v in (("w", None), ("n", voc)):
                x, t0, _ = K.line(y, sr, t, o["notes"], o["syl"], style=dict(body=2.), voc=v, key=KEY)
                z = librosa.resample(x.astype(np.float32), orig_sr=K.SR, target_sr=16000)
                h = "".join(g.text for g in W.transcribe(z, language="ko", beam_size=5, temperature=0, max_new_tokens=40)[0])
                q, p = clean(x, o["notes"], t0)
                r.append(dict(take=f, kind=kind, lyric=round(heard(o["line"], h), 2), clean=round(q, 2), peak=round(p, 1), align=round(c, 2), heard=h))
        r.sort(key=lambda d: -(d["lyric"] * 2 + d["clean"] - max(0, d["peak"] - 16) * .03))
        json.dump(r, open(f"{root}/picks_{k}.json", "w"), ensure_ascii=False, indent=1)
        for kind in "wn":
            for d in [d for d in r if d["kind"] == kind][:3]:
                print(k, kind, d["take"].split("/")[-1], d["lyric"], d["clean"], d["peak"], d["align"], d["heard"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]])
