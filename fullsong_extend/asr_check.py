"""연장본 가사 받아쓰기 (GPU, transformers Whisper large-v3). 꼬임 구간 찾기용.
usage: python asr_check.py out.json a.wav b.wav ...   (각 파일 85초 이후만, 30초 청크, 문장 단위 시각 포함)"""
import sys, json, torch, numpy as np, soundfile as sf
from transformers import pipeline
import torchaudio.functional as AF
p = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3", torch_dtype=torch.float16, device="cuda:0")
res = {}
for f in sys.argv[2:]:
    y, sr = sf.read(f, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    y = AF.resample(torch.from_numpy(y), sr, 16000).numpy(); off = 80.0; y = y[int(off*16000):]
    o = p({"raw": y, "sampling_rate": 16000}, chunk_length_s=30, batch_size=4, return_timestamps=True,
          generate_kwargs={"language": "korean", "task": "transcribe"})
    res[f] = [{"s": round((c["timestamp"][0] or 0)+off, 1), "e": round((c["timestamp"][1] or 0)+off, 1), "t": c["text"].strip()} for c in o["chunks"]]
    print(f, len(res[f]), flush=True)
json.dump(res, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
