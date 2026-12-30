"""학습한 목소리로 악보를 부른다.

    python3 sing.py out/last.pt 악보.json 노래.wav --bigvgan <BigVGAN 폴더> [--seed 1]
"""
import argparse
import json
import math

import numpy as np
import soundfile as sf
import torch

import audio
import data
import score as S
from model import Singer


def load(path, dev="cpu"):
    c = torch.load(path, map_location=dev, weights_only=False)
    net = Singer(**c["cfg"]).to(dev)
    net.load_state_dict(c["ema"])
    return net.eval(), c["who"]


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
    b = up(data.text_side(tok, who))
    h = net.read(b)
    want = net.dur(h)[0, :, 0].clamp(math.log(.015), math.log(.3)).exp().tolist()
    b.update(up(data.frame_side(tok, S.place(tok, want, audio.FPS), ns)))
    x = net.frames(h, b)
    perf = net.denorm(net.perf.sample(net.cond_perf(x, b), b["mask"], steps, temp, gen), "perf")
    c, har = net.cond_voice(x, b, perf)
    m = net.denorm(net.voice.sample(c, b["mask"], steps, temp, gen, har), "mel")
    return m[0].cpu().numpy(), (b["note"] + perf[..., 0])[0].cpu().numpy()


def bigvgan(folder, dev):
    """BigVGAN v2 44khz_128band_512x (NVIDIA, MIT). 저장소를 받은 폴더를 준다."""
    import sys
    sys.path.insert(0, folder)
    import bigvgan as B
    v = B.BigVGAN.from_pretrained("nvidia/bigvgan_v2_44khz_128band_512x", use_cuda_kernel=False)
    v.remove_weight_norm()
    v = v.eval().to(dev)
    return lambda m: v(torch.tensor(m.T[None], device=dev))[0, 0].float().cpu().numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model"); p.add_argument("score"); p.add_argument("out")
    p.add_argument("--bigvgan", required=True); p.add_argument("--dev", default="cuda")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--singer"); p.add_argument("--keys", type=float, default=0)
    a = p.parse_args()
    net, who = load(a.model, a.dev)
    m, _ = sing(net, json.load(open(a.score, encoding="utf-8")), who[a.singer] if a.singer else 0, a.seed, dev=a.dev, keys=a.keys)
    with torch.no_grad():
        x = bigvgan(a.bigvgan, a.dev)(m)
    sf.write(a.out, x / max(1, np.abs(x).max() / .95), audio.SR, subtype="PCM_24")
