"""사용 금지 (2026-12-30, 대표 청취 불합격: "기계음에 떠듬 떠듬 로보트냐"). 말하는 AI 목소리를 악보에 맞춰 늘이거나 이어 붙여
부르게 하는 방식은 앞으로 쓰지 않는다. 기록으로만 남긴다. 개선이나 추가 시험도 하지 않는다.

K-SING에 넣을 말소리를 만든다(CPU, 한 번에 5초쯤). 목소리는 설명글로 새로 지은 것이고 실제 사람을 따라 하지 않는다.

    python3 make_takes.py voice 목소리.wav                              # 기준 목소리 만들기
    python3 make_takes.py takes 목소리.wav seg.json 결과폴더 [횟수] [줄번호...]

모델: openbmb/VoxCPM2 (Apache-2.0). 환경 변수 VOXCPM_DIR에 모델 폴더를 준다. torch 2.9에서 시험했다.
"""
import json
import os
import sys

import soundfile as sf
import torch
from voxcpm import VoxCPM

VOICE = "(Korean male ballad singer, thick low voice, singing slowly and softly a cappella)"   # 시드 3을 골랐다
SOFT = "(singing slowly and softly a cappella, smooth clear tone)"
STRONG = "(singing slowly with a full strong chest voice, smooth clear tone)"


def main(mode, ref, seg=None, dst=None, count="7", *only):
    m = VoxCPM.from_pretrained(os.environ["VOXCPM_DIR"], load_denoiser=False, optimize=False)

    def say(text, seed, path, **kw):
        torch.manual_seed(seed)
        sf.write(path, m.generate(text=text, cfg_value=2.0, inference_timesteps=10, **kw), m.tts_model.sample_rate)

    if mode == "voice":
        return say(VOICE + "손을 흔들던 그날 당신, 꼭 그 모습 같아서.", 3, ref, max_len=70)
    os.makedirs(dst, exist_ok=True)
    lines = json.load(open(seg))
    for k in [int(x) for x in only] or range(len(lines)):
        style = lines[k].get("say", SOFT if k < 4 else STRONG)
        for s in range(1, int(count) + 1):
            say(style + lines[k]["line"], 100 * k + s, f"{dst}/L{k}_{s}.wav", reference_wav_path=ref, max_len=50)


if __name__ == "__main__":
    main(*sys.argv[1:])
