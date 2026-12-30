"""학습. 처음부터 배우며 외부 가중치를 쓰지 않는다.

    python3 train.py manifest.json out/ --size base --steps 200000 --dev cuda --hours 10
중간에 멈춰도 out/last.pt에서 이어 한다. --hours가 지나면 저장하고 스스로 멈춘다.
"""
import argparse
import json
import os
import time

import torch

import align
import data
import score as S
from model import Singer


def prepare(man, dev="cpu", cache=None, log=print):
    if cache and os.path.exists(cache):
        return torch.load(cache, weights_only=False)
    rows = data.manifest(man)
    who = {s: i for i, s in enumerate(sorted({r["singer"] for r in rows}))}
    raw = []
    for r in rows:
        sc = json.load(open(r["score"], encoding="utf-8"))
        bad = S.check(sc)
        if bad:
            raise ValueError(f"{r['score']}: " + "; ".join(bad))
        raw.append((S.tokens(sc), S.notes(sc), *data.features(r["wav"], sc)))
    fr, sure = align.align([(t, m) for t, _, m, _ in raw], dev=dev)
    for r, s in zip(rows, sure):
        if s < .5:
            log(f"확인 필요: {os.path.basename(r['wav'])} 가사와 소리가 잘 맞지 않음 ({s:.0%})")
    out = [data.item(t, f, n, m, p, who[r["singer"]]) for (t, n, m, p), f, r in zip(raw, fr, rows)]
    if cache:
        torch.save((out, who), cache)
    return out, who


def train(items, who, out, size="base", steps=200000, batch=16, lr=4e-4, dev="cpu", hours=1e9, every=2000, seed=0, log=print, stop=None):
    torch.manual_seed(seed)
    os.makedirs(out, exist_ok=True)
    hold = max(1, len(items) // 50) if len(items) >= 20 else 0       # 학습에 안 쓰고 확인만 하는 녹음
    val, tr = items[:hold], items[hold:]
    net = Singer(size, len(who)).to(dev)
    net.fit_stat(torch.cat([x["perf"] for x in tr]).to(dev), torch.cat([x["mel"] for x in tr]).to(dev))
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), lr, betas=(.9, .98), weight_decay=.01)
    path, i, t0, hist = os.path.join(out, "last.pt"), 0, time.time(), []
    if os.path.exists(path):
        c = torch.load(path, map_location=dev, weights_only=False)
        net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); ema, i, hist = c["ema"], c["step"], c["hist"]
    g = torch.Generator().manual_seed(seed + i)

    def save():
        torch.save(dict(net=net.state_dict(), ema=ema, opt=opt.state_dict(), step=i, hist=hist, cfg=net.cfg, who=who), path + ".tmp")
        os.replace(path + ".tmp", path)

    while i < min(steps, stop or steps) and time.time() - t0 < hours * 3600:
        k = torch.randint(len(tr), (batch,), generator=g).tolist()
        b = {a: v.to(dev) for a, v in data.collate([tr[j] for j in k]).items()}
        for q in opt.param_groups:
            q["lr"] = lr * min(1, (i + 1) / min(1000, steps / 10)) * .5 ** (i / max(steps / 4, 1))
        net.train()
        with torch.autocast(dev.split(":")[0], torch.bfloat16, enabled=dev != "cpu"):
            L = net.losses(b)
        loss = sum(L.values())
        if not torch.isfinite(loss):
            raise RuntimeError(f"{i}번째에서 값이 깨짐")
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step(); i += 1
        r = min(.9995, (1 + i) / (10 + i))
        with torch.no_grad():
            for a, v in net.state_dict().items():
                ema[a].lerp_(v, 1 - r) if v.is_floating_point() else ema[a].copy_(v)
        if i % every == 0 or i == steps:
            h = dict(step=i, **{a: round(v.item(), 4) for a, v in L.items()})
            if val:
                net.eval()
                with torch.no_grad():
                    h["val"] = round(float(sum(net.losses({a: v.to(dev) for a, v in data.collate(val).items()}).values())), 4)
            hist.append(h); log(json.dumps(h)); save()
    save()
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest"); p.add_argument("out")
    p.add_argument("--size", default="base"); p.add_argument("--dev", default="cuda")
    p.add_argument("--steps", type=int, default=200000); p.add_argument("--batch", type=int, default=16)
    p.add_argument("--hours", type=float, default=1e9)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    items, who = prepare(a.manifest, a.dev, os.path.join(a.out, "features.pt"))
    train(items, who, a.out, a.size, a.steps, a.batch, dev=a.dev, hours=a.hours)
