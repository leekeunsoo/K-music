"""K04 cover 시험: K04 선율·구조 유지 + K01(30~77초) 창법 참조.

ACE-Step 1.5 저장소 루트에서 실행 (코드 확인 기준 커밋 2e59c9d, 2026-12-14):
    python3 run_k04_cover_test.py \
        --src /workspace/riks/in/riks-trot-K04-518244.wav \
        --lyrics /workspace/riks/in/lyrics_k04.txt \
        --ref-mix /workspace/riks/in/ref_K01_30-77_mix.wav \
        --ref-vocal /workspace/riks/in/ref_K01_30-77_vocal.wav \
        --out /workspace/outputs/k04-cover-test

- 결과는 반드시 /workspace 아래에 저장 (Stop 시 컨테이너 디스크 삭제).
- 원본 파일은 읽기만 함. 4개 후보(a~d) WAV + MP3 생성.
- 이 스크립트는 작성 환경에 GPU가 없어 실행해 보지 않았음. 문법 검사만 통과.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

CAPTION = (
    "Korean trot ballad, single male solo vocalist only, one voice throughout, no backing vocals, "
    "no choir, no harmony vocals, no echo vocal doubling. Warm natural chest voice with open vowels, "
    "audible natural breaths between phrases, gentle natural vibrato on sustained notes, not overly "
    "wide, expressive trot ornaments, clear Korean diction with smooth legato syllable connection. "
    "Not nasal, not muffled. Dry close-miked lead vocal with short subtle plate reverb, no long echo. "
    "Vocal sits clearly above the band. No sustained synth drone, no high pitched ringing tone. "
    "Acoustic guitar, piano, soft strings, warm bass, light drums, trot rhythm. Keep original melody "
    "and structure."
)

# (이름, audio_cover_strength, 참조 파일 종류)
VARIANTS = [
    ("a", 0.5, "mix"),
    ("b", 0.6, "mix"),
    ("c", 0.7, "mix"),
    ("d", 0.6, "vocal"),
]
SEED = 518244


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--lyrics", required=True)
    ap.add_argument("--ref-mix", required=True)
    ap.add_argument("--ref-vocal", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="예: a,c  (비우면 전부)")
    args = ap.parse_args()

    if not args.out.startswith("/workspace"):
        sys.exit("결과 경로는 /workspace 아래여야 합니다")
    os.makedirs(args.out, exist_ok=True)
    lyrics = open(args.lyrics, encoding="utf-8").read().strip()
    if not lyrics:
        sys.exit("가사 파일이 비어 있습니다")

    sys.path.insert(0, os.getcwd())
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationParams, GenerationConfig, generate_music

    dit = AceStepHandler()
    msg, ok = dit.initialize_service(project_root=os.getcwd(), config_path="acestep-v15-xl-sft",
                                     device="auto", offload_to_cpu=False)
    if not ok:
        sys.exit(f"모델 로딩 실패: {msg}")

    only = set(x.strip() for x in args.only.split(",") if x.strip())
    log = []
    for name, strength, ref_kind in VARIANTS:
        if only and name not in only:
            continue
        ref = args.ref_mix if ref_kind == "mix" else args.ref_vocal
        sub = os.path.join(args.out, f"K04-cover-{name}")
        os.makedirs(sub, exist_ok=True)
        # reference_audio 구간 선택이 random.randint를 쓰므로 재현성 위해 고정
        random.seed(SEED)
        params = GenerationParams(
            task_type="cover",
            src_audio=args.src,
            reference_audio=ref,
            caption=CAPTION,
            lyrics=lyrics,
            vocal_language="ko",
            duration=220.0,
            thinking=False,
            audio_cover_strength=strength,
            cover_noise_strength=0.0,
            inference_steps=32,
            guidance_scale=4.5,
            shift=1.0,
            infer_method="ode",
            seed=SEED,
            normalization_db=-1.0,
        )
        cfg = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[SEED], audio_format="wav")
        t0 = time.time()
        res = generate_music(dit, None, params=params, config=cfg, save_dir=sub)
        files = [a.get("path") for a in (res.audios or [])]
        # MP3는 같은 WAV에서 변환 (GPU 생성 1회)
        for w in files:
            if w and w.endswith(".wav"):
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", w, "-b:a", "320k", w[:-4] + ".mp3"], check=False)
        row = dict(variant=name, audio_cover_strength=strength, reference=ref_kind,
                   ok=bool(res.success), sec=round(time.time() - t0, 1), files=files,
                   status=str(getattr(res, "status_message", "")))
        print(json.dumps(row, ensure_ascii=False), flush=True)
        log.append(row)
    with open(os.path.join(args.out, "run_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
