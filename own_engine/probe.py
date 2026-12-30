"""학습을 시작하기 전에 이 컴퓨터로 얼마나 걸리고 얼마가 드는지 잰다. 자료 없이 돌아가며 1~2분이면 끝난다.

    python3 probe.py --dev cuda --price 0.27 --steps 200000
"""
import argparse
import shutil
import time

import torch

import data
import score as S
from model import SIZES, Singer


def clip(sec):
    """길이만 맞춘 가짜 재료."""
    n = max(1, int(sec / .4))
    ns = [[.4 + i * .4, .4, 55 + i % 7, i] for i in range(n)]
    sc = {"lines": [{"text": "가" * n, "notes": ns}]}
    tok = S.tokens(sc)
    fr = S.place(tok, [.07] * len(tok), 44100 / 512)
    T = sum(fr)
    return data.item(tok, fr, S.notes(sc), torch.randn(T, 128).numpy(), torch.randn(T, 3).numpy())


def main(a):
    dev = a.dev
    if dev.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit("GPU를 찾지 못했습니다")
        print("GPU", torch.cuda.get_device_name(), f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f}GB")
    print(f"남은 저장 공간 {shutil.disk_usage('.').free / 2**30:.0f}GB")
    net = Singer(a.size, 100).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-4)
    b = {k: v.to(dev) for k, v in data.collate([clip(a.sec)] * a.batch).items()}
    t = 0
    for i in range(a.warm + a.count):
        if i == a.warm:
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            t = time.time()
        with torch.autocast(dev.split(":")[0], torch.bfloat16, enabled=dev != "cpu"):
            loss = sum(net.losses(b).values())
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
    if dev.startswith("cuda"):
        torch.cuda.synchronize()
        print(f"쓴 GPU 메모리 {torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
    s = (time.time() - t) / a.count
    h = s * a.steps / 3600
    print(f"한 걸음 {s:.2f}초, {a.steps}걸음이면 약 {h:.1f}시간" + (f", 약 ${h * a.price:.2f}" if a.price else ""))
    print("소절 길이가 모두 같다고 본 값이라 실제와 다를 수 있습니다. 재료 만드는 시간은 빠져 있습니다")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dev", default="cuda"); p.add_argument("--size", default="base", choices=list(SIZES))
    p.add_argument("--batch", type=int, default=16); p.add_argument("--sec", type=float, default=8)
    p.add_argument("--steps", type=int, default=200000); p.add_argument("--price", type=float, default=0)
    p.add_argument("--warm", type=int, default=3); p.add_argument("--count", type=int, default=20)
    main(p.parse_args())
