"""사용 금지 (2026-12-30, 대표 청취 불합격: "기계음에 떠듬 떠듬 로보트냐"). 말하는 AI 목소리를 악보에 맞춰 늘이거나 이어 붙여
부르게 하는 방식은 앞으로 쓰지 않는다. 기록으로만 남긴다. 개선이나 추가 시험도 하지 않는다.

K-SING: 한국어로 또렷이 말한 소리를 악보의 음높이와 길이에 맞춰 노래로 바꾼다(CPU).

말소리에서 음절 자리를 찾고(CTC 정렬), 모음을 음표 시작에 놓고, 모음만 늘여 음표 길이를 채운다.
음높이 곡선과 발성(긴장, 숨, 몸통, 크기)은 우리가 직접 그린다. 창법은 k_expression.py를 쓴다.
필요한 패키지: numpy, scipy, librosa, pyworld, torch, torchaudio, transformers, onnxruntime
"""
import numpy as np

SR, HOP = 44100, 512
FPS = 200.                      # WORLD 분석 간격 5ms
HARD = set("ㄱㄲㄷㄸㅂㅃㅅㅆㅈㅉㅊㅋㅌㅍㅎ")


class Aligner:
    """음절마다 소리가 나는 시각(초)을 찾는다. 모델: kresnik/wav2vec2-large-xlsr-korean (Apache-2.0)"""

    def __init__(self, path):
        import json
        import torch
        from transformers import Wav2Vec2ForCTC
        self.torch, self.m = torch, Wav2Vec2ForCTC.from_pretrained(path).eval()
        self.v = json.load(open(f"{path}/vocab.json"))
        self.blank = self.m.config.pad_token_id

    def __call__(self, x16, syl):
        from torchaudio.functional import forced_align
        t = self.torch
        x = t.tensor((x16 - x16.mean()) / (x16.std() + 1e-7), dtype=t.float32)[None]
        with t.no_grad():
            lp = self.m(x).logits.log_softmax(-1)
        ids = [self.v.get(s["char"], self.v.get(s["sound"], self.v.get("[UNK]"))) for s in syl]
        a, sc = forced_align(lp, t.tensor([ids]), blank=self.blank)
        a, out, k, prev = a[0].tolist(), [], 0, self.blank
        for i, q in enumerate(a):
            if q != self.blank and q != prev:
                out.append(i * .02 + .0125)
            prev = q
        return np.array(out), float(sc[0][t.tensor(a) != self.blank].exp().mean())


def analyse(y, sr):
    """소리를 음높이, 울림 틀, 숨소리 비율로 나눈다. 목이 긁혀 음높이가 끊긴 곳은 이어 준다."""
    import librosa
    import pyworld as pw
    y = librosa.resample(y.astype(np.float64), orig_sr=sr, target_sr=SR) if sr != SR else y.astype(np.float64)
    y = np.pad(y, int(.15 * SR))
    f0, t = pw.harvest(y, SR, f0_floor=55, f0_ceil=420, frame_period=5)
    f0 = pw.stonemask(y, f0, t, SR)
    v = f0 > 0
    f = np.interp(t, t[v], f0[v])
    return dict(y=y, f0=f0, sp=pw.cheaptrick(y, f, t, SR), ap=pw.d4c(y, f, t, SR), t=t)


def segment(A, tok, syl):
    """음절마다 (자음 시작, 모음 시작, 끝) 프레임. tok은 정렬기가 준 시각."""
    fq = np.linspace(0, SR / 2, A["sp"].shape[1])
    low = 10 * np.log10(A["sp"][:, (fq > 150) & (fq < 3500)].mean(1) + 1e-12)
    low = np.convolve(low, np.hanning(7) / np.hanning(7).sum(), "same")
    bands = np.log(np.stack([A["sp"][:, (fq >= a) & (fq < b)].mean(1) + 1e-12 for a, b in
                             zip((150, 400, 700, 1100, 1600, 2300, 3200), (400, 700, 1100, 1600, 2300, 3200, 5000))], 1))
    shape = bands - bands.mean(1, keepdims=True)
    flux = np.r_[np.zeros(4), np.abs(shape[8:] - shape[:-8]).mean(1), np.zeros(4)]
    c = ((tok + .15) * FPS).astype(int)
    n, T = len(syl), len(low)
    top = np.percentile(low, 97)
    loud = np.where(low > top - 28)[0]
    first, last = loud[0], min(T - 2, loud[-1] + 6)
    cut = [max(0, first - 4)]
    peak = []
    for i in range(n):
        a = c[i] if i else first
        b = c[i + 1] if i + 1 < n else last
        a, b = min(a, b - 4), max(b, a + 4)
        peak.append(a + int(np.argmax(low[a:b])))
    for i in range(1, n):
        a, b = peak[i - 1], max(peak[i], peak[i - 1] + 6)
        w = low[a:b]
        dip = min(w[0], w[-1]) - w.min()
        cut.append(a + int(np.argmin(w)) if dip > 3 else a + 2 + int(np.argmax(flux[a + 2:b - 1])))
    cut.append(last)
    seg = []
    for i in range(n):
        a, b = cut[i], max(cut[i + 1], cut[i] + 6)
        # 음절 앞뒤에 낀 무음(말하다 쉰 곳)은 쓰지 않는다
        pk = min(max(peak[i], a), b - 1)
        quiet = low < top - 26
        q = np.where(quiet[pk:b])[0]
        if len(q) and b - pk - q[0] > 16:
            b = max(a + 6, pk + int(q[0]) + 2)
        q = np.where(quiet[a:pk])[0]
        if len(q) > 30:
            a = min(pk - 4, a + int(q[-1]) - 10)
        if not syl[i]["onset"]:
            seg.append((a, a, b))
            continue
        w = low[a:max(a + 3, min(b, peak[i] + 1))]
        lo, hi = w.min(), w.max()
        q = np.where(w >= lo + .7 * (hi - lo))[0]
        seg.append((a, min(a + int(q[0]) + 1, b - 4), b))
    return seg


def timing(seg, notes, syl, t0, T):
    """나온 소리의 프레임마다 원래 소리의 어느 프레임을 쓸지 정한다."""
    fr = lambda t: (t - t0) * FPS
    n, dst, src = len(seg), [0.], [max(0., seg[0][0] - 12.)]
    cons = []
    for i, (a, v, b) in enumerate(seg):
        room = notes[i][0] - (notes[i - 1][0] if i else t0)
        cons.append(min(v - a, .16 * FPS, .45 * room * FPS) if v > a else 0)
    for i, (a, v, b) in enumerate(seg):
        s, e = fr(notes[i][0]), fr(notes[i][0] + notes[i][1])
        nxt = fr(notes[i + 1][0]) - cons[i + 1] if i + 1 < n else e
        gap = i + 1 == n or fr(notes[i + 1][0]) - e > 1
        e = min(e, nxt) if gap else nxt
        head = min(.05 * FPS, .25 * (b - v), .25 * (e - s))
        tail = min((.11 if syl[i]["coda"] else .035) * FPS, .5 * (b - v), .4 * (e - s))
        P = [(s - cons[i], a), (s, v), (s + head, v + head), (e - tail, b - tail), (e, b - .5)]
        for d, q in P:
            if d > dst[-1] + 1e-3:
                dst.append(d), src.append(max(q, src[-1]) if len(src) > 1 else q)
    dst.append(max(T - 1., dst[-1] + 20)), src.append(src[-1] + 8.)
    return np.interp(np.arange(T), dst, src), cons


def curve(notes, cons, t0, T, glide=.075):
    """음표를 이은 음높이 곡선(반음). 다음 음으로 자음이 나는 동안 미끄러진다."""
    p, t = np.full(T, float(notes[0][2])), np.arange(T) / FPS + t0
    for i in range(1, len(notes)):
        a = notes[i][0]
        g = max(glide, .03 + .012 * abs(notes[i][2] - notes[i - 1][2]))
        x = np.clip((t - (a - g * .65)) / g, 0, 1)
        p += (notes[i][2] - notes[i - 1][2]) * x * x * (3 - 2 * x)
    r = np.random.default_rng(3)
    d = np.convolve(r.standard_normal(T + 400), np.hanning(81) / np.sqrt((np.hanning(81) ** 2).sum()), "same")[:T]
    return p + .05 * d                       # 사람 목소리의 작은 흔들림(약 5센트)


def shape_voice(sp, ap, ten, bre, body, formant):
    """발성: 긴장(+단단하게, -부드럽게), 숨, 가슴 울림, 목소리 굵기(formant<1이면 굵게)."""
    n = sp.shape[1]
    fq = np.linspace(0, SR / 2, n)
    if formant != 1:
        sp = np.stack([np.interp(fq / formant, fq, s) for s in sp])
    oc = np.log2(np.maximum(fq, 50) / 500)
    tilt = np.clip(oc, -1, 3)[None] * 2.2 * ten[:, None]            # 옥타브당 dB
    ring = 3. * np.exp(-((fq - 2700) / 500) ** 2)[None] * np.clip(ten, 0, 2)[:, None]
    chest = body * np.exp(-((np.log2(np.maximum(fq, 20) / 210)) / .7) ** 2)[None]
    sp = sp * 10 ** ((tilt + ring + chest) / 10)
    hi = np.clip((fq - 800) / 4000, 0, 1)[None]
    return sp, np.clip(ap + hi * bre[:, None] * .5, 1e-4, 1)


class Vocoder:
    """마무리 합성기. chiaki_vocoder(Apache-2.0)만 쓰고 CHiAKi 목소리 모델은 쓰지 않는다."""

    def __init__(self, path):
        import librosa
        import onnxruntime as ort
        self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.b = librosa.filters.mel(sr=SR, n_fft=2048, n_mels=128, fmin=40, fmax=16000)

    def __call__(self, y, f0):
        import librosa
        z = np.pad(y, (2048 - HOP) // 2, mode="reflect")
        m = np.log(np.maximum(self.b @ np.abs(librosa.stft(z.astype(np.float32), n_fft=2048, hop_length=HOP, center=False)), 1e-5)).T
        g = np.interp(np.arange(len(m)) * HOP / SR + HOP / 2 / SR, np.arange(len(f0)) / FPS, f0)
        return self.s.run(None, dict(mel=m[None].astype(np.float32), f0=g[None].astype(np.float32)))[0].reshape(-1)


def line(y, sr, tok, notes, syl, style=None, voc=None, lead=.35, tail=.35, key=0):
    """한 줄을 부른다. (소리, 시작 시각, 기록)을 돌려준다. style은 k_expression의 값과 tension, breath, body, formant, gain."""
    import pyworld as pw
    import k_expression
    st = style or {}
    A = analyse(y, sr)
    seg = segment(A, tok, syl)
    notes = [(a, d, p + key) for a, d, p in notes]
    t0 = notes[0][0] - lead
    T = int((notes[-1][0] + notes[-1][1] + tail - t0) * FPS)
    m, cons = timing(seg, notes, syl, t0, T)
    i = np.clip(m.astype(int), 0, len(A["sp"]) - 2)
    w = (m - i)[:, None]
    sp = np.exp((1 - w) * np.log(A["sp"][i]) + w * np.log(A["sp"][i + 1]))
    ap = (1 - w) * A["ap"][i] + w * A["ap"][i + 1]
    fr = lambda t: int(round((t - t0) * FPS))
    # 음절마다 모음 크기를 고르게
    fz = np.linspace(0, SR / 2, sp.shape[1])
    lv = 10 * np.log10(sp[:, (fz > 150) & (fz < 3500)].mean(1) + 1e-14)
    top = [np.percentile(lv[fr(a):max(fr(a) + 3, fr(a + d))], 80) for a, d, _ in notes]
    want = np.median(top)
    pts = [fr(a + d * .4) for a, d, _ in notes]
    sp *= 10 ** (np.interp(np.arange(T), pts, .75 * (want - np.array(top))) / 10)[:, None]
    # 소리 내는 곳: 모음과 받침은 늘 울리고, 거센 첫소리는 원래대로
    voiced = np.zeros(T, bool)
    for (a, d, _), s, c in zip(notes, syl, cons):
        voiced[fr(a) if s["onset"] in HARD else int(fr(a) - c):fr(a + d)] = True
    voiced |= (A["f0"][i] > 0) & (lv > want - 30)
    for (a, d, _), s, c in zip(notes, syl, cons):
        if s["onset"] in HARD:
            u, v = max(0, int(fr(a) - c)), fr(a)
            voiced[u:v] = A["f0"][i[u:v]] > 0
            if s["onset"] not in "ㄱㄷㅂㅈ":
                voiced[u:max(u, v - 2)] = False
    fq = np.linspace(0, SR / 2, ap.shape[1])
    ap[voiced] = np.minimum(ap[voiced], .06 + .8 * np.clip((fq - 1200) / 7000, 0, 1))
    # 말소리의 긁힘(목 울림 소리)을 펴려고 모음 가운데만 시간축으로 고르게 한다
    from scipy.ndimage import gaussian_filter1d
    even = np.exp(gaussian_filter1d(np.log(sp), 5, axis=0))
    mix = np.zeros(T)
    for a, d, _ in notes:
        mix[fr(a + min(.07, d * .3)):fr(a + d - min(.1, d * .3))] = 1
    mix = np.convolve(mix, np.hanning(9) / np.hanning(9).sum(), "same")[:, None]
    sp = sp * (1 - mix) + even * mix
    p = curve(notes, cons, t0, T, st.get("glide", .075))
    p, ten, bre, db = k_expression.apply(p, notes, syl, fr, FPS, st)
    ten, bre = ten + st.get("base_tension", 0.), bre + st.get("base_breath", 0.)
    sp, ap = shape_voice(sp, ap, ten, bre, st.get("body", 0.), st.get("formant", 1.))
    f0 = 440 * 2 ** ((p - 69) / 12)
    x = pw.synthesize(np.where(voiced, f0, 0.), sp.copy(order="C"), ap.copy(order="C"), SR, 5)
    if st.get("engine") == "psola":            # 합성 대신 실제 파형 조각을 옮겨 붙인다. 크기 곡선만 위의 것을 쓴다
        import k_psola
        ref = x
        x = k_psola.render(A, m, f0, voiced, seg, len(x), marks=k_psola.epochs(ref, np.where(voiced, f0, 0.)))
        x = k_psola.level_like(k_psola.colour(x, ten, bre, st.get("body", 0.)), ref)
        x = k_psola.join(k_psola.align(x, ref, f0), ref, notes, t0, syl, st.get("wide", False))
    e = fr(notes[-1][0] + notes[-1][1])
    env = np.interp(np.arange(T), [0, 10, max(11, e - 14), e + 10, T], [1, 1, 1, 0, 0])
    g = np.interp(np.arange(len(x)) / SR * FPS, np.arange(T), 10 ** ((db + st.get("gain", 0.)) / 20) * env)
    k = .08 / (np.sqrt(np.mean(x ** 2)) + 1e-9)
    x = x * k
    if voc:
        x = voc(x, f0)
        g = np.interp(np.arange(len(x)) / SR * FPS, np.arange(T), 10 ** ((db + st.get("gain", 0.)) / 20) * env)
    return x[:len(g)] * g[:len(x)], t0, dict(seg=[[round(q / FPS - .15, 3) for q in s] for s in seg], f0=f0, voiced=voiced)
