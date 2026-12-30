"""여러 번 부른 노래를 재고, 가사마다 가장 잘 부른 것만 학습용으로 고른다.

    python3 pick.py /root/o /root/data --keep 3

우리 엔진이 부른 노래끼리만 견준다. 다른 서비스 노래나 합격곡에 맞추지 않는다. 최종 합격은 사람의 귀로 정한다.
"""
import argparse
import collections
import difflib
import glob
import json
import os
import re
import shutil
import sys

import numpy as np
import parselmouth
import soundfile as sf
import torch
from scipy.signal import resample_poly

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../kvocal"))
from voice_check import failures, measure


def melody(voice, sr):
    """후렴 쪽이 얼마나 올라가는지(반음), 길게 끄는 음의 몫(%), 1초에 부르는 음 수."""
    p = parselmouth.Sound(voice.astype("f8"), sr).to_pitch_ac(
        time_step=.01, pitch_floor=75, pitch_ceiling=650, voicing_threshold=.45)
    f, t = p.selected_array["frequency"], p.xs()
    total = np.cumsum(np.r_[0, voice.astype("f8") ** 2])
    at = lambda s: np.clip((s * sr).astype(int), 0, len(voice))
    db = 10 * np.log10((total[at(t + .025)] - total[at(t - .025)]) / (.05 * sr) + 1e-10)
    on = (f > 0) & (db > np.percentile(db[f > 0], 95) - 25)
    semi = np.where(on, 12 * np.log2(np.maximum(f, 1) / 440) + 69, np.nan)
    length, i = [], 0
    while i < len(semi):
        if np.isnan(semi[i]):
            i += 1
            continue
        j = i + 1
        while j < len(semi) and not np.isnan(semi[j]) and abs(semi[j] - np.median(semi[i:j])) < .9:
            j += 1
        if j - i >= 10:
            length.append((j - i) / 100)
        i = j
    length = np.array(length)
    part = [np.nanmedian(semi[k:k + 1000]) for k in range(0, len(semi) - 1000, 1000) if on[k:k + 1000].mean() > .3]
    return (float(np.ptp(np.percentile(part, [10, 90]))), float(100 * length[length > .6].sum() / length.sum()),
            float(len(length) / (on.sum() / 100)))


def band(x, sr):
    """반주에서 또렷한 음의 수와 2~5kHz의 몫(dB)."""
    n, count, power = 16384, [], 0
    for i in range(0, len(x) - n, sr):
        s = np.abs(np.fft.rfft(x[i:i + n] * np.hanning(n)))
        power = power + s ** 2
        d = 20 * np.log10(s[15:1500] + 1e-9)
        count.append(((d[1:-1] > d[:-2]) & (d[1:-1] > d[2:]) & (d[1:-1] > d.max() - 35)).sum())
    q = np.fft.rfftfreq(n, 1 / sr)
    return float(np.median(count)), float(10 * np.log10(power[(q >= 2000) & (q < 5000)].sum() / power.sum()))


def words(lyrics, heard):
    clean = lambda s: re.sub(r"[^가-힣]", "", re.sub(r"\[.*?\]", "", s))
    a, b = clean(lyrics), clean(heard)
    return 100 * sum(m.size for m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()) / len(a)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("songs")
    a.add_argument("data")
    a.add_argument("--keep", type=int, default=3)
    a.add_argument("--whisper", default="large-v3")
    q = a.parse_args()
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    from faster_whisper import WhisperModel

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    split = get_model("htdemucs").eval()
    ear = WhisperModel(q.whisper, device=dev, compute_type="float16" if dev == "cuda" else "int8")
    groups = collections.defaultdict(list)
    os.makedirs(q.data, exist_ok=True)
    for f in sorted(glob.glob(q.songs + "/*.flac")):
        base = f[:-5]
        j = json.load(open(base + ".json", encoding="utf-8"))
        if "result" not in j:
            x, sr = sf.read(f, dtype="float32", always_2d=True)
            x = torch.nn.functional.interpolate(torch.from_numpy(x.T)[None], scale_factor=44100 / sr, mode="linear")[0]
            mu, sd = x.mean(), x.std()
            with torch.no_grad():
                z = apply_model(split, ((x - mu) / sd)[None], device=dev, overlap=.1)[0].cpu() * sd + mu
            v = z[split.sources.index("vocals")].numpy()
            b = (z.sum(0).numpy() - v).mean(0)
            sf.write("/tmp/pick_voice.wav", v.T, 44100)
            r = measure("/tmp/pick_voice.wav")
            low = resample_poly(v.mean(0), 160, 441).astype("f4")
            heard = " ".join(s.text for s in ear.transcribe(low, language="ko", vad_filter=True)[0])
            lift, hold, rate = melody(v.mean(0), 44100)
            notes, clear = band(b, 44100)
            j["result"] = dict(r, bad=failures(r), words=words(j["lyrics"], heard), lift=lift, hold=hold,
                               rate=rate, notes=notes, clear=clear)
            json.dump(j, open(base + ".json", "w", encoding="utf-8"), ensure_ascii=False)
        print(os.path.basename(base), j["ended"], j["result"], flush=True)
        groups[j["name"]].append((base, j))
    for name, takes in groups.items():
        good = [(b, j) for b, j in takes if j["ended"] and not j["result"]["bad"] and j["result"]["words"] >= 80]
        if not good:
            print(name, "고를 것이 없음")
            continue
        rank = lambda k, way=1: np.argsort(np.argsort([way * j["result"][k] for _, j in good])) / max(1, len(good) - 1)
        score = rank("lift") + rank("hold") + rank("rate", -1) + rank("notes") + rank("clear") / 2
        for i in np.argsort(-score)[:q.keep]:
            b, j = good[i]
            shutil.copy(b + ".npy", q.data)
            json.dump({k: j[k] for k in ("tags", "lyrics")},
                      open(f"{q.data}/{os.path.basename(b)}.json", "w", encoding="utf-8"), ensure_ascii=False)
            print("고름", os.path.basename(b), round(float(score[i]), 2))


if __name__ == "__main__":
    main()
