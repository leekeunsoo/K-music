"""K-VOCAL 시험판: 음표와 한국어 음소를 직접 지정해 무반주 독창을 합성한다(DiffSinger ONNX, CPU).

목소리 파일은 저장소에 넣지 않는다. OpenUtau용 DiffSinger 목소리(한국어 음소 ko/ 포함) 폴더를 준다.
필요한 패키지: numpy, onnxruntime, soundfile, pyyaml
"""
import json
import os

import numpy as np

GLIDE = {"ㅑ": "ya", "ㅒ": "ye", "ㅕ": "yeo", "ㅖ": "ye", "ㅘ": "wa", "ㅙ": "we", "ㅚ": "we", "ㅛ": "yo", "ㅝ": "weo", "ㅞ": "we",
         "ㅟ": "wi", "ㅠ": "yu"}
VOWEL = {"ㅏ": "a", "ㅐ": "e", "ㅓ": "eo", "ㅔ": "e", "ㅗ": "o", "ㅜ": "u", "ㅡ": "eu", "ㅣ": "i"}
ONSET = dict(zip("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅈㅉㅊㅋㅌㅍㅎ", "g kk n d tt r m b pp s ss j jj ch k t p h".split()))
CODA = dict(zip("ㄱㄴㄷㄹㅁㅂㅇ", "K N T L M P NG".split()))


def phones(s, prev_coda=""):
    """한 음절의 (앞 자음, 모음과 받침). 반모음은 음표가 시작하는 자리에 둔다."""
    on = [("l" if s["onset"] == "ㄹ" and prev_coda == "ㄹ" else ONSET[s["onset"]])] if s["onset"] else []
    v = s["nucleus"]
    if v == "ㅢ":
        nu = ["eu", "i"]
    elif v in GLIDE:
        nu = [GLIDE[v][0], GLIDE[v][1:]]
    else:
        nu = [VOWEL[v]]
    return on, nu + ([CODA[s["coda"]]] if s["coda"] else [])


class Singer:
    def __init__(self, root, threads=4):
        import onnxruntime as ort
        import yaml
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        f = lambda p: ort.InferenceSession(os.path.join(root, p), o, providers=["CPUExecutionProvider"])
        c = yaml.safe_load(open(os.path.join(root, "dsconfig.yaml")))
        self.sr, self.hop, self.depth = c["sample_rate"], c["hop_size"], c["max_depth"]
        voc = yaml.safe_load(open(os.path.join(root, c["vocoder"], "vocoder.yaml")))
        self.m = {k: f(f"files/{v}.onnx") for k, v in dict(ld="linguistic-dur", dur="dur", lp="linguistic-pitch", pitch="pitch",
                                                          lv="linguistic-variance", var="variance", ac="acoustic").items()}
        self.m["voc"] = f(os.path.join(c["vocoder"], voc["model"]))
        self.ids = [json.load(open(os.path.join(root, "files", n))) for n in ("phonemes-variance.json", "phonemes.json")]
        self.lang = json.load(open(os.path.join(root, "files/languages.json")))["ko"]
        emb = lambda p: np.fromfile(os.path.join(root, p), "<f4")[None, None]
        self.spk = {k: emb(p) for k, p in dict(dur="dsdur/embeds/chiaki.emb", pitch="dspitch/embeds/chiaki.emb",
                                              var="dsvariance/embeds/chiaki.emb", ac="embeds/chiaki.emb").items()}

    def run(self, k, **x):
        return self.m[k].run(None, x)

    def phrase(self, notes, syl, lead=.5, tail=.4, style=None, steps=(10, 40, 20)):
        """notes: [(시작초, 길이초, MIDI)], syl: K-LYRIC 음절. 소리와 기록을 돌려준다. 소리는 첫 음 lead초 앞에서 시작한다."""
        fps, st = self.sr / self.hop, style or {}
        t0 = notes[0][0] - lead
        fr = lambda t: int(round((t - t0) * fps))
        # 낱말 묶음: 음표가 시작하는 모음부터 다음 음표의 앞 자음까지
        tok, div, dur, midi = ["SP"], [1], [], []
        n_midi, n_dur = [notes[0][2]], [fr(notes[0][0])]
        cur, last = notes[0][2], fr(notes[0][0])
        dur.append(last)
        midi.append(cur)
        own = [-1]
        prev = ""
        for i, ((a, d, p), s) in enumerate(zip(notes, syl)):
            on, nu = phones(s, prev)
            prev = s["coda"]
            if i and fr(a) > fr(notes[i - 1][0] + notes[i - 1][1]):       # 줄 안의 쉼
                r = fr(notes[i - 1][0] + notes[i - 1][1])
                dur[-1] -= fr(a) - r
                n_dur[-1] -= fr(a) - r
                tok.append("SP"), div.append(1), dur.append(fr(a) - r), midi.append(p), own.append(-1)
                n_midi.append(p), n_dur.append(fr(a) - r)
            tok += ["ko/" + x for x in on]
            div[-1] += len(on)
            midi += [p] * len(on)
            own += [i] * len(on)
            tok += ["ko/" + x for x in nu]
            midi += [p] * len(nu)
            own += [i] * len(nu)
            end = fr(notes[i + 1][0]) if i + 1 < len(notes) else fr(a + d)
            div.append(len(nu)), dur.append(end - fr(a))
            n_midi.append(p), n_dur.append(end - fr(a))
        e = int(tail * fps)
        tok.append("SP"), div.append(1), dur.append(e), midi.append(notes[-1][2]), own.append(-1)
        n_midi.append(notes[-1][2]), n_dur.append(e)
        I = lambda x: np.array([x], np.int64)
        idv, ida = (I([q[t] for t in tok]) for q in self.ids)
        lang = I([self.lang if t.startswith("ko/") else 0 for t in tok])
        T, N = sum(dur), len(tok)
        E = lambda k, n: np.repeat(self.spk[k], n, 1)
        enc, mask = self.run("ld", tokens=idv, languages=lang, word_div=I(div), word_dur=I(dur))
        pr = np.maximum(self.run("dur", encoder_out=enc, x_masks=mask, ph_midi=I(midi), spk_embed=E("dur", N))[0][0], .5)
        # 예측한 음소 길이를 낱말 묶음 길이에 맞춘다
        ph, k = [], 0
        for n, d in zip(div, dur):
            q = pr[k:k + n].copy()
            t = tok[k:k + n]
            keep = np.array([x.split("/")[-1] not in VOWEL.values() and x != "SP" for x in t])
            cap = np.array([.08 if x[3:] in ("y", "w") else .14 if x[3:] in ("N", "M", "NG", "L") else .1 for x in t]) * fps
            q[keep] = np.clip(q[keep], .03 * fps, cap[keep])
            fixed = q[keep].sum()
            if (~keep).any() and fixed < d * .6:      # 모음과 쉼표가 남는 길이를 받는다
                q[~keep] *= (d - fixed) / q[~keep].sum()
            else:
                q *= d / q.sum()
            b = np.round(np.cumsum(q)).astype(int)
            b[-1] = d
            ph += list(np.diff(np.r_[0, b]))
            k += n
        ph = [max(1, x) for x in ph]
        while sum(ph) > T:
            ph[int(np.argmax(ph))] -= 1
        pd = I(ph)
        base = np.repeat(np.array(n_midi, np.float32), n_dur)[None]
        on = np.ones((1, T), bool)
        enc, _ = self.run("lp", tokens=idv, languages=lang, ph_dur=pd)
        pitch = self.run("pitch", encoder_out=enc, ph_dur=pd, note_midi=np.array([n_midi], np.float32), note_dur=I(n_dur), pitch=base,
                         expr=np.full((1, T), st.get("expr", 1.), np.float32), retake=on, spk_embed=E("pitch", T), steps=np.array(steps[0]))[0]
        import k_expression
        start = np.r_[0, np.cumsum(ph)]
        pitch, dten, dbre, gain = k_expression.apply(pitch[0], notes, syl, fr, fps, st)
        pitch = pitch[None].astype(np.float32)
        enc, _ = self.run("lv", tokens=idv, languages=lang, ph_dur=pd)
        z = np.zeros((1, T), np.float32)
        bre, ten = self.run("var", encoder_out=enc, ph_dur=pd, pitch=pitch, breathiness=z, tension=z, retake=np.ones((1, T, 2), bool),
                            spk_embed=E("var", T), steps=np.array(steps[1]))
        ten, bre = (ten + dten[None]).astype(np.float32), (bre + dbre[None]).astype(np.float32)
        f0 = (440 * 2 ** ((pitch - 69) / 12)).astype(np.float32)
        mel = self.run("ac", tokens=ida, languages=lang, durations=pd, f0=f0, tension=ten, breathiness=bre, gender=z + np.float32(st.get("gender", 0)),
                       velocity=z + 1, spk_embed=E("ac", T), depth=np.array(self.depth, np.float32), steps=np.array(steps[2]))[0]
        y = self.run("voc", mel=mel, f0=f0)[0][0]
        g = np.interp(np.arange(len(y)) / self.hop, np.arange(T), 10 ** (gain / 20))
        info = [dict(phone=t, start=round(t0 + a / fps, 3), dur=round(b / fps, 3), note=o) for t, a, b, o in zip(tok, start, ph, own)]
        return y * g, dict(t0=t0, phones=info, pitch=pitch[0], tension=ten[0], breathiness=bre[0], fps=fps)


def sing(singer, lines, style=None, **kw):
    """lines: [(notes, syl)]. 줄마다 합성해 제자리에 더한다."""
    out = np.zeros(int((lines[-1][0][-1][0] + lines[-1][0][-1][1] + 1.5) * singer.sr), np.float32)
    log = []
    for i, (n, s) in enumerate(lines):
        room = n[0][0] - (lines[i - 1][0][-1][0] + lines[i - 1][0][-1][1]) if i else 1
        y, q = singer.phrase(n, s, style=style(i) if callable(style) else style, **kw)
        a = int(round(q["t0"] * singer.sr))
        y = y[max(0, -a):]
        a = max(a, 0)
        out[a:a + len(y)] += y[:len(out) - a]
        log.append(q)
    return out, log
