"""학습. 처음부터 배우며 외부 가중치를 쓰지 않는다.

    python3 train.py manifest.json out/ --place kr --size base --steps 200000 --dev cuda --hours 10
권리 장부에서 막힌 자료가 하나라도 있으면 시작하지 않는다. 무엇으로 배웠는지는 모델 파일에 함께 남는다.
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


def prepare(man, out, place, dev="cpu", book=None, log=print):
    """소절마다 재료 파일을 하나씩 만든다. 가수별로 나눠 하므로 자료가 커도 메모리가 넘치지 않고, 멈추면 이어 한다."""
    rows, credit = data.manifest(man, place, book)
    os.makedirs(out, exist_ok=True)
    names = sorted({r["singer"] for r in rows})
    index = []
    for w, name in enumerate(names):
        mine = [r for r in rows if r["singer"] == name]
        for part in range(0, len(mine), 1500):
            f = os.path.join(out, f"index_{w:04d}_{part:06d}.json")
            if not os.path.exists(f):
                raw, use = [], []
                for r in mine[part:part + 1500]:
                    sc = json.load(open(r["score"], encoding="utf-8"))
                    bad = S.check(sc)
                    if bad:
                        log(f"뺌: {os.path.basename(r['wav'])} " + "; ".join(bad))
                        continue
                    raw.append((S.tokens(sc), S.notes(sc), *data.features(r["wav"], sc))); use.append(r)
                if not raw:
                    continue
                fr, sure = align.align([(t, m) for t, _, m, _ in raw], dev=dev)
                got = []
                for (t, n, m, p), a, s, r in zip(raw, fr, sure, use):
                    k = f"{w:04d}_{len(got) + part:06d}.pt"
                    if s < .5:
                        log(f"뺌: {os.path.basename(r['wav'])} 가사와 소리가 잘 맞지 않음 ({s:.0%})")
                        continue
                    torch.save(data.item(t, a, n, m, p, w), os.path.join(out, k))
                    got.append((k, len(m)))
                json.dump(got, open(f + ".tmp", "w")); os.replace(f + ".tmp", f)
            index += json.load(open(f))
    return dict(dir=out, files=index, who={n: i for i, n in enumerate(names)}, place=place, credit=credit)


class Clips(torch.utils.data.Dataset):
    """crop을 주면 소절에서 그 길이만큼만 아무 데나 잘라 쓴다. 음소는 다 읽으므로 앞뒤 가사는 그대로 안다."""

    def __init__(self, d, files, crop=0):
        self.d, self.files, self.crop = d, files, crop

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        b = torch.load(os.path.join(self.d, self.files[i][0]), weights_only=True)
        T = len(b["mel"])
        if self.crop and T > self.crop:
            a = int(torch.randint(T - self.crop + 1, (1,)))
            b.update({k: b[k][a:a + self.crop].clone() for k in ("ix", "pos", "note", "tech", "mask", "mel", "perf")})
        return b


class Buckets(torch.utils.data.Sampler):
    """길이가 비슷한 소절끼리 묶는다. 한 묶음의 총길이도 제한해 메모리를 지킨다."""

    def __init__(self, files, batch, frames, seed, skip, steps):
        self.f, self.batch, self.frames, self.seed, self.skip, self.steps = files, batch, frames, seed, skip, steps

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.skip)
        order = sorted(range(len(self.f)), key=lambda i: self.f[i][1])
        for _ in range(self.skip, self.steps):
            a = int(torch.randint(len(order), (1,), generator=g))
            near = order[max(0, a - self.batch * 4):a + self.batch * 4 + 1]
            k = [near[int(j)] for j in torch.randint(len(near), (self.batch,), generator=g)]
            while len(k) > 1 and max(self.f[i][1] for i in k) * len(k) > self.frames:
                k.pop()
            yield k


def train(P, out, size="base", steps=200000, batch=16, lr=4e-4, dev="cpu", hours=1e9, every=2000, seed=0, log=print, stop=None,
          frames=24000, workers=0, crop=0):
    torch.manual_seed(seed)
    os.makedirs(out, exist_ok=True)
    files = P["files"]
    step = max(2, min(50, len(files) // 4))
    val = files[::step][:32] if len(files) >= 20 else []           # 학습에 안 쓰고 확인만 하는 소절
    held = {f[0] for f in val}
    tr = [f for f in files if f[0] not in held]
    net = Singer(size, len(P["who"]), P.get("phones")).to(dev)
    some = [Clips(P["dir"], tr)[i] for i in range(0, len(tr), max(1, len(tr) // 400))]
    net.fit_stat(torch.cat([x["perf"] for x in some]).to(dev), torch.cat([x["mel"] for x in some]).to(dev))
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), lr, betas=(.9, .98), weight_decay=.01)
    path, i, t0, hist = os.path.join(out, "last.pt"), 0, time.time(), []
    if os.path.exists(path):
        c = torch.load(path, map_location=dev, weights_only=True)
        if c["who"] != P["who"] or c["cfg"] != net.cfg:
            raise ValueError("이 폴더의 모델은 다른 가수 구성이나 크기로 배운 것입니다. 새 폴더를 쓰세요")
        net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); ema, i, hist = c["ema"], c["step"], c["hist"]

    def save():
        torch.save(dict(net=net.state_dict(), ema=ema, opt=opt.state_dict(), step=i, hist=hist, cfg=net.cfg, who=P["who"],
                        credit=P["credit"], place=P["place"]), path + ".tmp")
        os.replace(path + ".tmp", path)

    last = min(steps, stop or steps)
    load = torch.utils.data.DataLoader(Clips(P["dir"], tr, crop), batch_sampler=Buckets(tr, batch, frames, seed, i, last),
                                       collate_fn=data.collate, num_workers=workers)
    vb = [data.collate([Clips(P["dir"], val)[j] for j in range(a, min(a + 4, len(val)))]) for a in range(0, len(val), 4)]
    for b in load:
        b = {a: v.to(dev) for a, v in b.items()}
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
        late = time.time() - t0 > hours * 3600
        if i % every == 0 or i == last or late:
            h = dict(step=i, **{a: round(v.item(), 4) for a, v in L.items()})
            if vb:
                net.eval()
                keep = torch.get_rng_state()
                torch.manual_seed(1)                               # 잴 때마다 같은 잡음을 써야 견줄 수 있다
                with torch.no_grad():
                    h["val"] = round(sum(sum(net.losses({a: v.to(dev) for a, v in x.items()}).values()).item() for x in vb) / len(vb), 4)
                torch.set_rng_state(keep)
            hist.append(h); log(json.dumps(h)); save()
        if late:
            log(f"정한 {hours}시간이 지나 {i}번째에서 저장하고 멈춤")
            break
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest"); p.add_argument("out")
    p.add_argument("--place", required=True, choices=["kr", "abroad"])
    p.add_argument("--size", default="base"); p.add_argument("--dev", default="cuda")
    p.add_argument("--steps", type=int, default=200000); p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4); p.add_argument("--hours", type=float, required=True)
    a = p.parse_args()
    P = prepare(a.manifest, os.path.join(a.out, "clips"), a.place, a.dev)
    train(P, a.out, a.size, a.steps, a.batch, dev=a.dev, hours=a.hours, workers=a.workers)
