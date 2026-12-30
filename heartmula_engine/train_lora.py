"""HeartMuLa 3B를 고른 노래로 가르친다(LoRA).

data 폴더: 이름.npy([T, 8] 소리 토큰)와 이름.json({"tags", "lyrics"}). 이름이 val_로 시작하면 확인용.
"""
import argparse
import glob
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from tokenizers import Tokenizer

from sequence import losses, text_ids

TARGETS = ("q_proj", "v_proj", "output_proj")


class LoRA(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.scale = base.requires_grad_(False), alpha / rank
        kw = dict(device=base.weight.device, dtype=torch.float32)
        self.A = nn.Parameter(torch.empty(rank, base.in_features, **kw))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, **kw))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)

    def forward(self, x):
        y = self.base(x)
        return y + ((x.to(self.A.dtype) @ self.A.T) @ self.B.T * self.scale).to(y.dtype)


def attach(model, rank=16, alpha=16):
    model.requires_grad_(False)
    for part in (model.backbone, model.decoder):
        for parent in list(part.modules()):
            for name, child in list(parent.named_children()):
                if name in TARGETS and isinstance(child, nn.Linear):
                    setattr(parent, name, LoRA(child, rank, alpha))
    return [p for p in model.parameters() if p.requires_grad]


def lora_state(model):
    return {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}


def merge(model, path, strength=1.0, rank=16, alpha=16):
    """배운 내용을 원래 모델에 합친다. 이후에는 평소처럼 생성하면 된다."""
    attach(model, rank, alpha)
    state = torch.load(path, map_location="cpu", weights_only=True)
    missing = set(lora_state(model)) ^ set(state)
    assert not missing, f"맞지 않는 항목: {sorted(missing)[:3]}"
    model.load_state_dict(state, strict=False)
    with torch.no_grad():
        for parent in list(model.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, LoRA):
                    w = child.base.weight
                    w += (child.B @ child.A * child.scale * strength).to(w.device, w.dtype)
                    setattr(parent, name, child.base)
    return model


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True)
    a.add_argument("--tokenizer", required=True)
    a.add_argument("--data", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--epochs", type=int, default=4)
    a.add_argument("--lr", type=float, default=1e-4)
    a.add_argument("--accum", type=int, default=4)
    a.add_argument("--minutes", type=float, default=60, help="이 시간이 지나면 저장하고 끝낸다")
    q = a.parse_args()
    from heartlib.heartmula.modeling_heartmula import HeartMuLa

    random.seed(0)
    torch.manual_seed(0)
    model = HeartMuLa.from_pretrained(q.model, dtype=torch.bfloat16, device_map="cuda")
    params = attach(model)
    for part in (model.backbone, model.decoder):
        for i, layer in enumerate(part.layers):
            fn = layer.forward
            layer.forward = lambda x, _f=fn, **k: torch.utils.checkpoint.checkpoint(_f, x, use_reentrant=False, **k)
    tok = Tokenizer.from_file(q.tokenizer)
    train, val = [], []
    for f in sorted(glob.glob(q.data + "/*.npy")):
        j = json.load(open(f[:-4] + ".json", encoding="utf-8"))
        item = (*text_ids(tok, j["tags"], j["lyrics"]), torch.from_numpy(np.load(f)).long())
        (val if f.split("/")[-1].startswith("val_") else train).append(item)
    print("학습", len(train), "확인", len(val), flush=True)

    def check():
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            torch.manual_seed(1)
            r = [[float(v) for v in losses(model, t, l, f.cuda())] for t, l, f in val]
        return np.mean(r, 0).round(4).tolist() if r else None

    opt = torch.optim.AdamW(params, lr=q.lr, weight_decay=0.01)
    start, best, step = time.time(), None, 0
    print("시작 전", check(), flush=True)
    for epoch in range(q.epochs):
        random.shuffle(train)
        total = []
        for i, (t, l, f) in enumerate(train):
            with torch.autocast("cuda", torch.bfloat16):
                a0, a1 = losses(model, t, l, f.cuda(), uncond=random.random() < 0.1, checkpoint=True)
            ((a0 + a1) / q.accum).backward()
            total.append(float(a0 + a1))
            if (i + 1) % q.accum == 0 or i + 1 == len(train):
                step += 1
                for g in opt.param_groups:
                    g["lr"] = q.lr * min(1, step / 20)
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if time.time() - start > q.minutes * 60:
                break
        now = check()
        print(epoch, round(float(np.mean(total)), 4), now, round(time.time() - start), flush=True)
        torch.save(lora_state(model), f"{q.out}/lora_{epoch}.pt")
        if now and (best is None or sum(now) < best):
            best = sum(now)
            torch.save(lora_state(model), f"{q.out}/lora_best.pt")
        if time.time() - start > q.minutes * 60:
            break


if __name__ == "__main__":
    main()
