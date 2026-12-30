"""학습한 목소리로 악보를 부른다.

    python3 sing.py out/last.pt 악보.json 노래.wav --bigvgan <BigVGAN 폴더> [--seed 1] [--singer S01:0.6,S07:0.4] [--release]
--release는 발매용이다. 모델이 배운 자료 모두에 판매 허락이 확인돼야 돌아간다. 노래 옆에 출처 기록(.json)을 남긴다.
"""
import argparse
import json
import math
import os

import numpy as np
import soundfile as sf
import torch

import audio
import data
import rights
import score as S
from model import Singer


def load(path, dev="cpu"):
    c = torch.load(path, map_location=dev, weights_only=True)
    net = Singer(**c["cfg"]).to(dev)
    net.load_state_dict(c["ema"])
    return net.eval(), c["who"], c["credit"]


def voice(who, text):
    """"S01" 또는 "S01:0.6,S07:0.4"를 섞는 비율로."""
    w = torch.zeros(len(who))
    for x in text.split(",") if text else [next(iter(who))]:
        n, _, v = x.partition(":")
        if n not in who:
            raise ValueError(f"모르는 가수 {n}. 있는 가수: {', '.join(who)}")
        w[who[n]] = float(v or 1)
    return w / w.sum()


@torch.no_grad()
def sing(net, sc, who=0, seed=0, steps=24, temp=.8, dev="cpu", keys=0):
    bad = S.check(sc)
    if bad:
        raise ValueError("; ".join(bad))
    if keys:
        sc = {"lines": [{**l, "notes": [[n[0], n[1], n[2] + keys, *n[3:]] for n in l["notes"]]} for l in sc["lines"]]}
    gen = torch.Generator(dev).manual_seed(seed)
    tok, ns = S.tokens(sc), S.notes(sc)
    up = lambda d: {k: v[None].to(dev) for k, v in d.items()}
    b = up(data.text_side(tok))
    b["who"] = (torch.eye(net.cfg["singers"])[who] if isinstance(who, int) else who)[None].to(dev)
    h = net.read(b)
    want = net.dur(h)[0, :, 0].clamp(math.log(.015), math.log(.3)).exp().tolist()
    b.update(up(data.frame_side(tok, S.place(tok, want, audio.FPS), ns)))
    x = net.frames(h, b)
    perf = net.denorm(net.perf.sample(net.cond_perf(x, b), b["mask"], steps, temp, gen), "perf")
    c, har = net.cond_voice(x, b, perf)
    m = net.denorm(net.voice.sample(c, b["mask"], steps, temp, gen, har), "mel")
    return m[0].cpu().numpy(), (b["note"] + perf[..., 0])[0].cpu().numpy()


BIGVGAN = {"bigvgan_generator.pt": "d9fe7ec6bd0b44ed9d66973d5012d8181c1570b01e5c72df51973e241dccd357",
           "config.json": "65b7f487bfaf15256056a75f6667ef5f640214c981922a111927873705ea4ddb"}


def bigvgan(folder, dev):
    """nvidia/bigvgan_v2_44khz_128band_512x. 기록한 판과 다른 파일이면 쓰지 않는다(VOCODER.md)."""
    import hashlib
    import sys
    for f, h in BIGVGAN.items():
        if hashlib.sha256(open(os.path.join(folder, f), "rb").read()).hexdigest() != h:
            raise ValueError(f"{f}: 이용 조건을 확인한 판과 다릅니다")
    sys.path.insert(0, folder)
    import bigvgan as B
    from env import AttrDict
    v = B.BigVGAN(AttrDict(json.load(open(os.path.join(folder, "config.json")))), use_cuda_kernel=False)
    v.load_state_dict(torch.load(os.path.join(folder, "bigvgan_generator.pt"), map_location="cpu", weights_only=True)["generator"])
    v.remove_weight_norm()
    v = v.eval().to(dev)
    return lambda m: v(torch.tensor(m.T[None], device=dev))[0, 0].float().cpu().numpy()


def main(a):
    net, who, credit = load(a.model, a.dev)
    lines = rights.release_ok(credit) if a.release else list(credit.values())
    sc = json.load(open(a.score, encoding="utf-8"))
    m, _ = sing(net, sc, voice(who, a.singer), a.seed, dev=a.dev, keys=a.keys)
    with torch.no_grad():
        x = bigvgan(a.bigvgan, a.dev)(m)
    sf.write(a.out, x / max(1, np.abs(x).max() / .95), audio.SR, subtype="PCM_24")
    json.dump(dict(발매용=a.release, 배운자료=list(credit), 출처표시=lines, 가수=a.singer, 시드=a.seed, 조옮김=a.keys,
                   보코더="nvidia/bigvgan_v2_44khz_128band_512x (MIT)"),
              open(os.path.splitext(a.out)[0] + ".출처.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model"); p.add_argument("score"); p.add_argument("out")
    p.add_argument("--bigvgan", required=True); p.add_argument("--dev", default="cuda")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--singer", default=""); p.add_argument("--keys", type=int, default=0)
    p.add_argument("--release", action="store_true")
    main(p.parse_args())
