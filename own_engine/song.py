"""한 곡을 소절마다 따로 불러 모은다. 한 소절만 다시 불러도 나머지는 한 표본도 바뀌지 않는다.

    python3 song.py out/last.pt 악보.json 노래폴더 --bigvgan <BigVGAN 폴더> --singer Quoll
    python3 song.py ... --again 3            3번째 소절만 새로 부른다(다른 해석)
    python3 song.py ... --again 3 --seed 12  그 소절을 정한 번호로 부른다
소절의 가사, 음표, 감정을 고친 뒤 그대로 다시 돌리면 고친 소절만 새로 부른다.
노래폴더: vocal.wav(노래만), take_*.wav(소절), song.json(소절마다 쓴 번호)
"""
import argparse
import hashlib
import json
import os

import numpy as np
import soundfile as sf
import torch

import audio
import data
import express
import rights
import score as S
from sing import bigvgan, load, voice

HEAD, TAIL = .3, .45                                    # 소절 앞뒤에 두는 여유(초)
MIN_REST = .1                                          # 쉼이 이보다 짧으면 앞뒤 줄을 한 번에 부른다


def blocks(sc):
    """따로 불러도 되는 단위로 묶는다. 쉼 없이 이어지는 줄은 한 숨에 불러야 하므로 묶는다."""
    out = []
    for ln in sc["lines"]:
        if out and ln["notes"][0][0] - (out[-1][-1]["notes"][-1][0] + out[-1][-1]["notes"][-1][1]) < MIN_REST:
            out[-1].append(ln)
        else:
            out.append([ln])
    return out


def move(line, t):
    return {**line, "notes": [[n[0] + t, *n[1:]] for n in line["notes"]]}


@torch.no_grad()
def render(net, lines, who, seed, vocode, keys=0, steps=16, temp=.25, dev="cpu", loose=.5):
    """한 덩이를 부른다. (소리, 첫 음표보다 앞선 시간)"""
    t0 = lines[0]["notes"][0][0]
    ls = [express.shift(move(ln, HEAD - t0)) for ln in lines]
    ls = [{**ln, "notes": [[n[0], n[1], n[2] + keys, *n[3:]] for n in ln["notes"]]} for ln in ls]
    sc = {"lines": ls}
    phones = net.cfg.get("phones")
    tok, ns = S.tokens(sc), S.notes(sc)
    if phones:
        import lem
        tok = lem.korean(tok)
    tok[-1]["b"] = tok[-1]["a"] + TAIL
    gen = torch.Generator(dev).manual_seed(seed)
    up = lambda d: {k: v[None].to(dev) for k, v in d.items()}
    # 모델이 배울 때 자음 길이는 가렸으므로 부를 때도 가린다
    seen = [{**x} for x in tok]
    if phones:
        want = [lem.WANT[x["k"]] for x in tok]
        for x, n in zip(seen, S.place(tok, want, audio.FPS)):
            x["a"], x["b"] = 0., n / audio.FPS if x["k"] in (0, 2) else .99
    b = up(data.text_side(seen, 0, phones))
    b["who"] = who[None].to(dev)
    h = net.read(b)
    want = net.dur(h)[0, :, 0].clamp(np.log(.02), np.log(.22)).exp().tolist()
    # 배운 자료는 글자마다 0.55초쯤이다. 그보다 빠른 노래에서는 자음을 줄여야 모음이 들린다
    want = [w * min(1., max(.5, ((x["b"] - x["a"]) / .55) ** .6)) if S.kind(x) in (1, 3, 4) else w for w, x in zip(want, tok)]
    fr = S.place(tok, want, audio.FPS)
    T = sum(fr)
    b.update(up(data.frame_side(tok, fr, ns)))
    if phones:
        b["tech"].zero_()                                  # 이 자료에는 창법 표시가 없어 모델이 모른다
        b["pos"][0, :, 1] = notes_like_corpus(tok, fr, T)
    x = net.frames(h, b)
    perf = net.denorm(net.perf.sample(net.cond_perf(x, b), b["mask"], steps, temp, gen), "perf")
    p, db, br = join(ls, T, seed)
    f = lambda v: torch.tensor(v[None], dtype=torch.float32, device=dev)
    loud = (b["ix"] >= 0) & torch.tensor([S.kind(x) != 0 for x in tok], device=dev)[b["ix"][0]][None]
    perf[..., 0] = perf[..., 0].clamp(-1.5, 1.5) * loose       # 모델이 배운 자연스러운 흔들림은 남긴다
    perf[..., 1] += f(db) * loud
    perf[..., 2] = (perf[..., 2] + f(br) * loud).clamp(0, 1)
    b["note"] = f(p)
    c, har = net.cond_voice(x, b, perf)
    m = net.denorm(net.voice.sample(c, b["mask"], steps, temp, gen, har), "mel")[0].cpu().numpy()
    y = vocode(m)[:T * audio.HOP]
    n = int(.03 * audio.SR)
    y[:n] *= np.linspace(0, 1, n); y[-n:] *= np.linspace(1, 0, n)
    return y.astype("float32"), (b["note"] + perf[..., 0])[0].cpu().numpy(), tok, fr


def notes_like_corpus(tok, fr, T):
    """배운 자료에서 음표 안의 자리는 글자마다 새로 센다. 부를 때도 똑같이 센다."""
    pos, t = torch.zeros(T), 0
    for i, (x, n) in enumerate(zip(tok, fr)):
        if S.kind(x) == 0:
            c = None
        elif i == 0 or S.kind(tok[i - 1]) == 0 or S.kind(x) == 1 or x["a"] != tok[i - 1]["a"] and S.kind(tok[i - 1]) != 1:
            c = 0
        if c is not None:
            pos[t:t + n] = torch.arange(c, c + n) / audio.FPS
            c += n
        t += n
    return pos


def join(ls, T, seed):
    """이어 부르는 여러 줄: 줄마다 곡선을 만들어 다음 줄 첫 음에서 갈아탄다."""
    out = [express.curves(ln, T, seed * 1000 + i) for i, ln in enumerate(ls)]
    got = [c.copy() for c in out[0]]
    for ln, c in zip(ls[1:], out[1:]):
        i = int(ln["notes"][0][0] * audio.FPS) - 6
        w = np.clip((np.arange(T) - i) / 6, 0, 1)
        got = [a * (1 - w) + b * w for a, b in zip(got, c)]
    return got


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def perform(model, sc, out, vocode, singer="", keys=0, again=(), seed=None, dev="cpu", log=print, samples=None):
    """소절을 부르고 곡으로 모은다. 앞서 부른 것과 조건이 같은 소절은 저장된 소리를 그대로 쓴다."""
    bad = S.check(sc)
    if bad:
        raise ValueError("; ".join(bad))
    first = sc["lines"][0]["notes"][0]
    if first[0] < .1:                                   # 0초에 시작하는 노래는 첫소리가 잘리므로 아주 조금 늦춘다
        ln = sc["lines"][0]
        z = min(.1, first[0] + first[1] * .4)
        sc = {"lines": [{**ln, "notes": [[z, first[0] + first[1] - z, *first[2:]], *ln["notes"][1:]]}, *sc["lines"][1:]]}
    net, who, credit = load(model, dev)
    w, mid = voice(who, singer), sha(model)
    os.makedirs(out, exist_ok=True)
    f = os.path.join(out, "song.json")
    old = json.load(open(f, encoding="utf-8"))["takes"] if os.path.exists(f) else []
    bl, takes, k = blocks(sc), [], 1
    if any(not 1 <= n <= len(sc["lines"]) for n in again):
        raise ValueError(f"소절 번호는 1~{len(sc['lines'])}")
    for ls in bl:
        no = list(range(k, k + len(ls))); k += len(ls)
        was = next((t for t in old if t["lines"] == no), None)
        s = was["seed"] if was else no[0]
        if set(no) & set(again):
            s = seed if seed is not None else s + 100
        t0 = ls[0]["notes"][0][0]
        want = dict(score=[move(x, -t0) for x in ls], singer=singer, keys=keys, seed=s, model=mid)
        want["score"] = json.loads(json.dumps(want["score"]), parse_float=lambda v: round(float(v), 4))
        key = hashlib.sha256(json.dumps(want, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
        wav = os.path.join(out, f"take_{no[0]:02d}_{key}.wav")
        if not os.path.exists(wav):
            log(f"{no}번째 소절을 부름 (번호 {s})")
            y = render(net, ls, w, s, vocode, keys, dev=dev)[0]
            sf.write(wav + ".tmp", y, audio.SR, subtype="FLOAT", format="WAV"); os.replace(wav + ".tmp", wav)
        takes.append(dict(lines=no, seed=s, start=round(t0, 4), file=os.path.basename(wav), text=" ".join(x["text"] for x in ls)))
    end = sc["lines"][-1]["notes"][-1]
    mix = np.zeros(samples or int((end[0] + end[1] + 1.5) * audio.SR), "float32")
    for i, t in enumerate(takes):
        y = sf.read(os.path.join(out, t["file"]), dtype="float32")[0]
        a = int(round((t["start"] - HEAD) * audio.SR))
        if a < 0:
            y, a = y[-a:], 0
        nxt = int(round((takes[i + 1]["start"] - .03) * audio.SR)) if i + 1 < len(takes) else len(mix)
        if a + len(y) > nxt:                              # 다음 소절 첫 음이 나오기 전에 여운을 줄인다
            y = y[:max(0, nxt - a)].copy(); n = min(len(y), int(.04 * audio.SR)); y[len(y) - n:] *= np.linspace(1, 0, n)
        y = y[:len(mix) - a]
        mix[a:a + len(y)] += y
    sf.write(os.path.join(out, "vocal.wav"), mix, audio.SR, subtype="FLOAT")
    json.dump(dict(takes=takes, singer=singer, keys=keys, 배운자료=list(credit), 출처표시=list(credit.values()),
                   보코더="nvidia/bigvgan_v2_44khz_128band_512x (MIT)"), open(f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return mix, takes


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model"); p.add_argument("score"); p.add_argument("out"); p.add_argument("--bigvgan", required=True)
    p.add_argument("--dev", default="cpu"); p.add_argument("--singer", default=""); p.add_argument("--keys", type=int, default=0)
    p.add_argument("--again", type=int, nargs="*", default=[]); p.add_argument("--seed", type=int)
    p.add_argument("--samples", type=int, help="반주와 길이를 맞출 때 만들 표본 수")
    p.add_argument("--release", action="store_true", help="발매용. 배운 자료 모두에 판매 허락이 확인돼야 한다")
    a = p.parse_args()
    if a.release:
        rights.release_ok(load(a.model)[2])
    perform(a.model, json.load(open(a.score, encoding="utf-8")), a.out, bigvgan(a.bigvgan, a.dev), a.singer, a.keys, a.again, a.seed, a.dev, samples=a.samples)
