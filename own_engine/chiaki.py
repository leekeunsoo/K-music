"""CHiAKi(무료 공개 가창 음원, DiffSinger)로 가창 악보를 부른다. 서버 없이 CPU에서 돈다.

    python3 chiaki.py CHiAKi폴더 가창악보.json 결과.wav [--shift 12] [--gender 0]
조건(음원에 든 terms.txt, 2026-12-07): 부른 노래는 팔 수 있고, "Vocal: CHiAKi (DiffSinger)" 표시가 필요하다.
모델 파일에서 가중치를 꺼내 다른 모델에 쓰는 것, 이 소리로 배운 모델을 상업용으로 쓰는 것은 안 된다. 그래서 우리 엔진 학습에는 넣지 않는다.
말하는 AI 목소리나 녹음 조각을 잇지 않는다. 악보와 가사로 노래 소리를 새로 만든다.
"""
import argparse
import json
import os
import re

import numpy as np
import onnxruntime as ort
import soundfile as sf

import k_lyric

SR, HOP = 44100, 512
FPS = SR / HOP
HEAD, TAIL = .6, .5


class Singer:
    def __init__(self, root, threads=4):
        o = ort.SessionOptions(); o.intra_op_num_threads = threads
        load = lambda p: ort.InferenceSession(os.path.join(root, p), o, providers=["CPUExecutionProvider"])
        self.m = {k: load(f"files/{k}.onnx") for k in ("linguistic-dur", "dur", "linguistic-pitch", "pitch", "linguistic-variance", "variance", "acoustic")}
        v = [f for f in os.listdir(os.path.join(root, "dsvocoder")) if f.endswith(".onnx")][0]
        self.m["voc"] = load("dsvocoder/" + v)
        rd = lambda p: json.load(open(os.path.join(root, p), encoding="utf-8"))
        self.idv, self.ida, self.lang = rd("files/phonemes-variance.json"), rd("files/phonemes.json"), rd("files/languages.json")["ko"]
        emb = lambda p: np.fromfile(os.path.join(root, p), "<f4")
        self.emb = {k: emb(p + "embeds/chiaki.emb") for k, p in (("dur", "dsdur/"), ("pitch", "dspitch/"), ("variance", "dsvariance/"), ("acoustic", ""))}
        self.dict = {}
        for g, p in re.findall(r"grapheme: \"?([가-힣])\"?, phonemes: \[([^\]]*)\]", open(os.path.join(root, "dsdur/dsdict-ko.yaml"), encoding="utf-8").read()):
            self.dict[g] = p.split(", ")

    def spk(self, k, n):
        return np.repeat(self.emb[k][None, None], n, 1).astype("float32")

    def run(self, k, **x):
        have = {i.name for i in self.m[k].get_inputs()}
        return self.m[k].run(None, {a: b for a, b in x.items() if a in have})

    def line(self, text, notes, shift=0, gender=0., expr=1., steps=20, breath=.35):
        """한 줄을 부른다. (소리, 첫 음 앞의 여유 초, 잰 값)"""
        syl = k_lyric.pronounce(text)["syllables"]
        t0 = notes[0][0] - HEAD
        F = lambda t: int(round((t - t0) * FPS))
        # 묶음: 모음이 음표 자리에 오고, 그 앞 자음은 앞 묶음의 끝에 들어간다
        words = [dict(ph=["SP"], a=0, midi=None)]
        end = None
        for i, s in enumerate(syl):
            ns = [n for n in notes if n[3] == i]
            a, z = F(ns[0][0]), F(ns[-1][0] + ns[-1][1])
            if end is not None and a - end >= 4:                          # 줄 안의 쉼
                words.append(dict(ph=["SP"], a=end, midi=None))
            elif end is not None:
                a = max(a, end)
            ph = self.dict[s["sound"]]
            v = next(k for k, p in enumerate(ph) if p[3:] in "a e i o u eu eo".split())
            k = v - 1 if v > 1 and ph[v - 1] in ("ko/y", "ko/w") else v
            words[-1]["ph"] += ph[:k]
            words.append(dict(ph=ph[k:], a=a, midi=ns[0][2] + shift))
            end = z
        words.append(dict(ph=["SP"], a=end, midi=None))
        T = end + int(TAIL * FPS)
        if breath and F(notes[0][0]) > breath * FPS + 8:                  # 첫 음 앞에서 숨을 쉰다
            b = F(notes[0][0]) - int(breath * FPS)
            on = words[0]["ph"][1:]
            words[0]["ph"] = ["SP"]
            words.insert(1, dict(ph=["AP"] + on, a=b, midi=None))
        for i, w in enumerate(words):                                     # 쉼의 음은 옆 음을 따른다
            if w["midi"] is None:
                nx = [x["midi"] for x in words[i:] if x["midi"]] or [x["midi"] for x in words[:i] if x["midi"]][-1:]
                w["midi"] = nx[0]
        st = [w["a"] for w in words] + [T]
        wd = np.diff(st)
        ph = [p for w in words for p in w["ph"]]
        div = np.array([len(w["ph"]) for w in words])
        tok = lambda d: np.array([[d[p] for p in ph]], "int64")
        lang = np.array([[self.lang if p.startswith("ko/") else 0 for p in ph]], "int64")
        enc, mask = self.run("linguistic-dur", tokens=tok(self.idv), languages=lang, word_div=div[None].astype("int64"), word_dur=wd[None].astype("int64"))
        midi = np.repeat([w["midi"] for w in words], div)[None].astype("int64")
        pd = self.run("dur", encoder_out=enc, x_masks=mask, ph_midi=midi, spk_embed=self.spk("dur", len(ph)))[0][0]
        dur, i = [], 0
        for n, W in zip(div, wd):
            d = np.maximum(pd[i:i + n], .5); i += n
            cut = np.round(np.cumsum(d) / d.sum() * W).astype(int)
            for q in range(n):                                            # 소리마다 적어도 한 칸
                cut[q] = min(max(cut[q], (cut[q - 1] if q else 0) + 1), W - (n - 1 - q))
            dur += list(np.diff(np.r_[0, cut]))
        dur = np.array(dur, "int64")[None]
        assert dur.sum() == T and dur.min() > 0
        # 가락
        nm, nd, p = [], [], 0
        for a, d, m, *_ in notes:
            a, z = F(a), F(a + d)
            if a > p:
                nm.append(m + shift if not nm else nm[-1]); nd.append(a - p)
            nm.append(m + shift); nd.append(z - max(a, p)); p = z
        nm.append(nm[-1]); nd.append(T - p)
        enc, _ = self.run("linguistic-pitch", tokens=tok(self.idv), languages=lang, ph_dur=dur)
        base = np.repeat(nm, nd).astype("float32")[None]
        pit = self.run("pitch", encoder_out=enc, ph_dur=dur, note_midi=np.array([nm], "float32"), note_dur=np.array([nd], "int64"), pitch=base,
                       expr=np.full((1, T), expr, "float32"), retake=np.ones((1, T), bool), spk_embed=self.spk("pitch", T), steps=np.array(10, "int64"))[0]
        enc, _ = self.run("linguistic-variance", tokens=tok(self.idv), languages=lang, ph_dur=dur)
        z = np.zeros((1, T), "float32")
        br, te = self.run("variance", encoder_out=enc, ph_dur=dur, pitch=pit, breathiness=z, tension=z, retake=np.ones((1, T, 2), bool),
                          spk_embed=self.spk("variance", T), steps=np.array(max(steps, 20), "int64"))
        f0 = (440 * 2 ** ((pit - 69) / 12)).astype("float32")
        mel = self.run("acoustic", tokens=tok(self.ida), languages=lang, durations=dur, f0=f0, tension=te, breathiness=br, gender=np.full((1, T), gender, "float32"),
                       velocity=np.ones((1, T), "float32"), spk_embed=self.spk("acoustic", T), depth=np.array(.3, "float32"), steps=np.array(steps, "int64"))[0]
        y = self.run("voc", mel=mel, f0=f0)[0][0]
        return y, HEAD, dict(ph=ph, dur=dur[0], pitch=pit[0], base=base[0])


def sing(root, score, total=None, log=print, **kw):
    S, L = Singer(root), score["lines"]
    total = total or L[-1]["notes"][-1][0] + 3
    out, info = np.zeros(int(total * SR), "float32"), []
    for i, l in enumerate(L):
        y, head, q = S.line(l["text"], l["notes"], **kw)
        a = int(round((l["notes"][0][0] - head) * SR))
        y = y[max(0, -a):]; a = max(0, a)
        y = y[:len(out) - a]
        out[a:a + len(y)] += y
        info.append(q); log(i + 1, l["text"])
    return out, info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root"); p.add_argument("score"); p.add_argument("out")
    p.add_argument("--shift", type=int, default=12); p.add_argument("--gender", type=float, default=0.); p.add_argument("--steps", type=int, default=20)
    p.add_argument("--total", type=float)
    a = p.parse_args()
    x, _ = sing(a.root, json.load(open(a.score, encoding="utf-8")), a.total, shift=a.shift, gender=a.gender, steps=a.steps)
    sf.write(a.out, x, SR, subtype="PCM_24")
