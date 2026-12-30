"""같은 가사를 서로 다른 씨앗으로 한꺼번에 부르고, 소리 토큰(.npy)까지 저장한다.

    python3 generate_batch.py --ckpt /root/ckpt --jobs jobs.json --out /root/o [--lora lora_best.pt]

jobs: [{"name", "tags", "lyrics", "seed", "count"}]
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from sequence import AUDIO_EOS, text_ids


@torch.no_grad()
def sing(m, tag, lyrics, count, cfg=1.5, temperature=1.0, topk=50, max_frames=3000):
    """길이가 제각각인 [T, 8] 토큰 목록과 끝까지 불렀는지 여부."""
    device, prompt = m.text_embeddings.weight.device, len(tag) + 1 + len(lyrics)
    rows = 2 * count
    x = torch.zeros(rows, prompt, 9, dtype=torch.long, device=device)
    x[:, :len(tag), -1] = torch.tensor(tag, device=device)
    x[:, len(tag) + 1:, -1] = torch.tensor(lyrics, device=device)
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[..., -1] = True
    m.setup_caches(rows)
    kw = dict(temperature=temperature, topk=topk, cfg_scale=cfg)
    pos = torch.arange(prompt, device=device).expand(rows, -1)
    muq = torch.zeros(rows, m.config.muq_dim, device=device, dtype=m.text_embeddings.weight.dtype)
    now = m.generate_frame(x, mask, pos, continuous_segments=muq, starts=[len(tag)] * rows, **kw)
    frames, end = [], torch.full((count,), -1, device=device)
    step_mask = torch.ones(rows, 1, 9, dtype=torch.bool, device=device)
    step_mask[..., -1] = False
    for i in range(max_frames):
        done = (now[:count] >= AUDIO_EOS).any(1)
        end = torch.where((end < 0) & done, i, end)
        if i % 25 == 0 and (end >= 0).all():
            break
        now = now.clamp(max=AUDIO_EOS - 1).long()  # 먼저 끝난 줄도 자리만 채워 계속 돌린다
        frames.append(now[:count])
        step = torch.cat([now, now.new_zeros(rows, 1)], 1)[:, None]
        now = m.generate_frame(step, step_mask, pos[:, -1:] + i + 1, **kw)
    out = torch.stack(frames, 1).cpu()
    return [(out[k, :e] if e >= 0 else out[k], e >= 0) for k, e in enumerate(end.tolist())]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--ckpt", required=True)
    a.add_argument("--jobs", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--lora")
    a.add_argument("--batch", type=int, default=8)
    q = a.parse_args()
    import soundfile as sf
    from heartlib import HeartMuLaGenPipeline

    d = torch.device("cuda")
    pipe = HeartMuLaGenPipeline.from_pretrained(
        q.ckpt, device={"mula": d, "codec": d}, dtype={"mula": torch.bfloat16, "codec": torch.float32}, version="3B")
    if q.lora:
        from train_lora import merge
        for name in ("backbone", "decoder"):  # 합칠 때만 torch.compile 껍질을 벗긴다
            part = getattr(pipe.mula, name)
            setattr(pipe.mula, name, getattr(part, "_orig_mod", part))
        merge(pipe.mula, q.lora)
        pipe._apply_compile(pipe.mula)
    for j in json.load(open(q.jobs, encoding="utf-8")):
        assert j["count"] % q.batch == 0, "count는 batch의 배수여야 합니다"
        tag, lyrics = text_ids(pipe.text_tokenizer, j["tags"], j["lyrics"])
        for first in range(0, j["count"], q.batch):
            n, start = q.batch, time.time()
            if os.path.exists(f"{q.out}/{j['name']}_{first + n - 1}.json"):
                continue
            torch.manual_seed(j["seed"] + first)
            with torch.autocast("cuda", torch.bfloat16):
                songs = sing(pipe.mula, tag, lyrics, n, j.get("cfg", 1.5))
            for k, (frames, ended) in enumerate(songs, first):
                name = f"{q.out}/{j['name']}_{k}"
                wav = pipe.codec.detokenize(frames.T.to(d)).float().cpu().numpy()
                sf.write(name + ".flac", wav.T, 48000)
                np.save(name + ".npy", frames.numpy().astype(np.int16))
                json.dump({**j, "take": k, "ended": ended}, open(name + ".json", "w", encoding="utf-8"), ensure_ascii=False)
            print(j["name"], first, n, round(time.time() - start), "초", flush=True)


if __name__ == "__main__":
    main()
