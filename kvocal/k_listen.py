"""K-LISTEN: 실제로 부른 보컬을 가사 글자마다 맞춰, 말과 어긋난 곳을 찾는다.

    python3 k_listen.py 보컬만.wav Flash결과.json 결과.json

- 연음·받침: 한 줄씩 따로 받아 적은 글을 K-LYRIC의 실제 발음과 견준다.
- 음절 길이: 글자마다 부른 길이를 재어 악보의 길이, 낱말 끝 규칙과 견준다.
- 호흡: 낱말 가운데나 이어야 할 자리에서 소리가 끊긴 곳을 센다.
- 강박: 낱말 첫 글자가 여린 자리에 있거나 조사와 어미가 센박에 있는 곳을 센다.
torch, transformers, faster-whisper, librosa, numpy가 필요하다. 문제를 찾는 도구이며, 합격은 사람의 귀로 정한다.
"""
import argparse
import json
import os

import numpy as np

import k_lyric
import k_score as K

MODEL = os.environ.get("KVOCAL_CTC", "kresnik/wav2vec2-large-xlsr-korean")
HOP = 50                      # 1초에 50칸
CLOSED = set("ㄱㄲㄷㄸㅂㅃㅅㅆㅈㅉㅊㅋㅌㅍㅎ")   # 앞에서 잠깐 소리가 멎는 것이 자연스러운 첫소리


class Ear:
    def __init__(self):
        import torch
        from transformers import Wav2Vec2ForCTC
        self.torch, self.m = torch, Wav2Vec2ForCTC.from_pretrained(MODEL).eval()
        path = MODEL if os.path.isdir(MODEL) else __import__("huggingface_hub").snapshot_download(MODEL)
        self.v = json.load(open(os.path.join(path, "vocab.json")))
        self.blank = self.m.config.pad_token_id
        from faster_whisper import WhisperModel
        self.w = WhisperModel("deepdml/faster-whisper-large-v3-turbo-ct2", device="cpu", compute_type="int8")

    def logp(self, y):
        out = []
        for a in range(0, len(y), 320000):                       # 20초씩, 앞뒤 2초를 겹쳐 듣는다
            s = max(0, a - 32000)
            x = y[s:a + 352000]
            x = (x - x.mean()) / (x.std() + 1e-7)
            with self.torch.no_grad():
                g = self.m(self.torch.tensor(x[None], dtype=self.torch.float32)).logits[0].log_softmax(-1).numpy()
            out.append(g[(a - s) // 320:(a - s) // 320 + 1000])
        return np.concatenate(out)

    def write(self, y):
        return "".join(x.text for x in self.w.transcribe(y, language="ko", beam_size=5, temperature=0)[0]).strip()


def align(g, ids, blank, pen=None):
    """글자 순서에 맞춘 가장 그럴듯한 시각. 글자마다 (첫 칸, 끝 칸). pen[칸, 글자]는 그때 시작하기 어색한 정도."""
    n = 2 * len(ids) + 1
    e = np.full(n, blank)
    e[1::2] = ids
    skip = np.zeros(n, bool)
    skip[3::2] = np.array(ids[1:]) != np.array(ids[:-1])
    d = np.full(n, -1e9)
    d[:2] = g[0, e[:2]]
    if pen is not None:
        d[1] -= pen[0, 0]
    back = np.zeros((len(g), n), "i1")
    for t in range(1, len(g)):
        c = np.stack([d, np.r_[-1e9, d[:-1]], np.where(skip, np.r_[-1e9, -1e9, d[:-2]], -1e9)])
        if pen is not None:                                       # 새 글자로 들어갈 때만 셈한다
            c[1:, 1::2] -= pen[t]
        b = c.argmax(0)
        back[t], d = b, c[b, np.arange(n)] + g[t, e]
    s, r = (n - 1 if d[-1] > d[-2] else n - 2), {}
    for t in range(len(g) - 1, -1, -1):
        if s % 2:
            r.setdefault(s // 2, [t, t])[0] = t
        s -= int(back[t, s])
    return [r[i] for i in range(len(ids))]


def voiced(path):
    """50분의 1초마다 소리가 나는지. 노래의 큰 소리보다 26dB 넘게 작으면 쉰 것으로 본다."""
    import librosa
    y = librosa.load(path, sr=16000)[0]
    e = 20 * np.log10(librosa.feature.rms(y=y, frame_length=640, hop_length=320)[0] + 1e-6)
    return y, e, e > np.percentile(e, 95) - 26


def study(L, on, end, db, live, notes, bpm, heard):
    S, r, sec = L["syllables"], dict(line=L["text"], sound=L["sound"], heard=heard), 60 / bpm / 8
    stop = [min(b, end) for b in on[1:]] + [end]
    cut, sung = [], []
    for i, s in enumerate(S):
        a, b = on[i], max(on[i] + 1, stop[i])
        quiet = np.flatnonzero(~live[a:b])
        rest = 0
        if i < len(S) - 1 and len(quiet):                         # 다음 글자 직전에 이어지는 빈 시간
            run = np.split(quiet, np.flatnonzero(np.diff(quiet) > 1) + 1)
            rest = max(len(x) for x in run) / HOP
        free = s["word_last"] and i < len(S) - 1 and L["gaps"][s["word"]] < 2
        limit = .22 if i < len(S) - 1 and S[i + 1]["onset"] in CLOSED else .12
        if rest > limit and not free:
            cut.append(dict(at=s["char"] + "/" + S[i + 1]["char"], sec=round(rest, 2), inside_word=not s["word_last"]))
        sung.append(round((b - a) / HOP - rest, 2))
    r["sung"], r["cuts"] = sung, cut
    d = k_lyric.compare(L["text"], heard)
    hard = {x["sound"] for x in S if x["rules"]}
    miss = "".join(d["missing"]) + "".join(a for a, _ in d["wrong"])
    r["wrong"] = d
    r["liaison"] = sorted({c for c in miss if c in hard})
    r["coda"] = sorted({x["char"] for x in S if x["coda"] and x["sound"] in miss})
    r["right"] = round(100 * (1 - len(miss) / len(S)))
    mid = [t for t, s in zip(sung[:-1], S[:-1])]
    last = [t for t, s in zip(sung[:-1], S[:-1]) if s["word_last"]]
    inner = [t for t, s in zip(sung[:-1], S[:-1]) if not s["word_last"]]
    r["even"] = round(float(np.std(np.log(np.maximum(mid, .04)))), 2)           # 0에 가까울수록 글자 길이가 다 같다
    r["word_end"] = round(float(np.median(last) / np.median(inner)), 2) if last and inner and np.median(inner) else None
    r["short"] = [s["char"] for s, t in zip(S, sung) if t < (.16 if s["coda"] else .12)]
    r["tail"] = sung[-1]
    peak = [float(db[a:max(a + 1, b)].max()) for a, b in zip(on, stop)]
    first = [p for p, s in zip(peak, S) if s["word_first"]]
    josa = [p for p, s in zip(peak, S) if s.get("particle")]
    r["stress"] = round(float(np.mean(first) - np.mean(josa)), 1) if josa else None  # 낱말 첫 글자가 조사보다 센 정도
    if notes and len(notes) == len(S):
        q = K.audit(L, notes, bpm)
        r["score_weak"], r["score_strong_josa"], r["score_split"] = q["weak_word"], q["nonfirst_strong"], q["split"]
        r["score_sec"] = [round(x[1] * sec, 2) for x in notes]
    elif notes:
        r["score_notes"] = len(notes) - len(S)
    return r


def listen(wav, job, ear):
    y, db, live = voiced(wav)
    g = ear.logp(y)
    n = min(len(g), len(db))
    Ls = [k_lyric.pronounce(l) for l in K.lyric_lines(job["job"]["lyrics"])]
    ids, own = [], []
    for i, L in enumerate(Ls):
        for k, s in enumerate(L["syllables"]):
            ids.append(ear.v.get(s["char"], ear.v.get("[UNK]", 0)))
            own.append((i, k))
    g = g[:n]
    T = align(g, ids, ear.blank)
    P, bpm = K.parse(job["score"]), K.tempo(job["score"])
    A = K.assign(P["notes"], [len(L["syllables"]) for L in Ls])
    # 엔진은 악보의 박자를 지키므로, 악보 자리를 어림으로 삼아 줄마다 다시 맞춘다. 길게 끄는 글자에서 밀리는 것을 막는다.
    sec = 60 / bpm / 8
    want = [[m[0] * sec * HOP for m in K.melody(P["notes"][a:b], len(L["syllables"]))] for L, (a, b) in zip(Ls, A)]
    free = np.array([x[0] for x in T], float)
    late = free - np.concatenate(want)
    cut = np.cumsum([0] + [len(w) for w in want])
    # 노래 빠르기가 조금씩 밀리므로 앞뒤 두 줄씩 다섯 줄의 가운뎃값으로 줄마다 어긋난 시간을 잡는다.
    shift = [float(np.median(late[cut[max(0, i - 2)]:cut[min(len(want), i + 3)]])) for i in range(len(want))]
    shift = [float(np.median(late[u:v][np.abs(late[u:v] - m) < 15])) if (np.abs(late[u:v] - m) < 15).sum() > 3 else m
             for u, v, m in zip(cut, cut[1:], shift)]
    out, at = [], 0
    for i, L in enumerate(Ls):
        k = len(L["syllables"])
        exp = np.array(want[i]) + shift[i]
        x, y1 = int(max(0, exp[0] - 40)), int(min(n, exp[-1] + 60))
        pen = ((np.arange(x, y1)[:, None] - exp[None]) / 8) ** 2
        t = [(u + x, v + x) for u, v in align(g[x:y1], ids[at:at + k], ear.blank, np.minimum(pen, 400))]
        at += k
        nxt = int(want[i + 1][0] + shift[i + 1]) if i + 1 < len(Ls) else n
        end = t[-1][1] + 1
        while end < min(nxt, n) and live[end]:                    # 끝 글자는 소리가 멎을 때까지
            end += 1
        lo, hi = max(0, t[0][0] - 15), min(n, end + 5)
        a, b = A[i]
        r = study(L, [max(0, x[0] - 2) for x in t], end, db, live, P["notes"][a:b], bpm, ear.write(y[lo * 320:hi * 320]))
        r["on"] = [round(float(x[0] - e) / HOP, 2) for x, e in zip(t, exp)]    # 악보보다 늦게 나온 시간
        r["time"] = [round(lo / HOP, 2), round(hi / HOP, 2)]
        out.append(r)
    lag = np.abs([v for r in out if not r.get("score_notes") for v in r["on"]])
    return dict(follows_score=round(100 * float(np.mean(lag < .1))), rows=out)


def summary(rows):
    f = lambda k: [r[k] for r in rows if r.get(k) is not None]
    syl = sum(len(r["sung"]) for r in rows)
    return {"줄": len(rows), "들린 글자 %": round(np.mean(f("right"))), "연음 틀림": sum(map(len, f("liaison"))),
            "받침 틀림": sum(map(len, f("coda"))), "끊김": sum(map(len, f("cuts"))),
            "낱말 안 끊김": sum(c["inside_word"] for r in rows for c in r["cuts"]),
            "너무 짧은 글자 %": round(100 * sum(map(len, f("short"))) / syl, 1), "길이 변화": round(float(np.median(f("even"))), 2),
            "낱말 끝 길이비": round(float(np.nanmedian(f("word_end"))), 2), "줄 끝 초": round(float(np.median(f("tail"))), 2),
            "첫 글자 강세 dB": round(float(np.median(f("stress"))), 1),
            "여린 자리 낱말": sum(map(len, f("score_weak"))), "센박 조사·어미": sum(map(len, f("score_strong_josa")))}


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("wav")
    a.add_argument("job")
    a.add_argument("out")
    q = a.parse_args()
    rows = listen(q.wav, json.load(open(q.job)), Ear())
    json.dump(rows, open(q.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary(rows["rows"]), ensure_ascii=False))
