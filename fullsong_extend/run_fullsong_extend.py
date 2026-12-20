"""[GPU] 합격 짧은 곡 → 완곡 연장 (repaint 바깥 그리기). 이 환경에서는 실행하지 않았음(문법 검사만).
ACE-Step 1.5 저장소 루트에서 실행:
  python3 /workspace/riks/kmusic_gen/run_fullsong_extend.py jobs/K04_fullsong_extend_from_K01.json \
      --inputs /workspace/riks/in --out /workspace/outputs/k01-extend --seeds 518244,518245,518246
1) preflight.py 점검 → FAIL이면 GPU 작업 전에 중단
2) 시드별 생성(WAV) → ffmpeg로 MP3 320k
3) seam_check.py로 PCM 동일성·음량·박자 검사 → report.json (가사 검사는 Whisper 결과로 seam_check.py --whisper 따로)
"""
import argparse, json, os, random, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from preflight import check
from seam_check import pcm_identity, level_seam, beat_seam, timbre_seam


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("job"); ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--seeds", default="518244")
    ap.add_argument("--tokenizer", help="checkpoints/Qwen3-Embedding-0.6B (정확한 토큰 수)")
    a = ap.parse_args()
    if not a.out.startswith("/workspace"):
        sys.exit("결과는 /workspace 아래에 (Stop 시 컨테이너 디스크 삭제)")
    job = json.load(open(a.job, encoding="utf-8"))
    for k in ("src_audio", "reference_audio"):
        if job.get(k) and not os.path.isabs(job[k]):
            job[k] = os.path.join(a.inputs, job[k])
    pf = check(job, a.tokenizer)
    print(json.dumps(pf, ensure_ascii=False))
    if pf["overall"] == "FAIL":
        sys.exit("preflight FAIL: GPU 작업 전 중단")
    os.makedirs(a.out, exist_ok=True)
    sys.path.insert(0, os.getcwd())
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationParams, GenerationConfig, generate_music
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(project_root=os.getcwd(), config_path=job.get("model", "acestep-v15-xl-sft"),
                                     device="auto", offload_to_cpu=False)
    if not ok:
        sys.exit(f"모델 로딩 실패: {msg}")
    fields = set(GenerationParams.__dataclass_fields__)
    report = dict(preflight=pf, runs=[])
    for seed in [int(s) for s in a.seeds.split(",")]:
        random.seed(seed)  # reference_audio 구간 선택 고정
        p = GenerationParams(**{k: v for k, v in job.items() if k in fields and k != "seed"}, seed=seed)
        sub = os.path.join(a.out, f"seed{seed}"); os.makedirs(sub, exist_ok=True)
        t0 = time.time()
        res = generate_music(dit, None, params=p,
                             config=GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format=job.get("audio_format", "wav32")),
                             save_dir=sub)
        row = dict(seed=seed, ok=bool(res.success), sec=round(time.time() - t0, 1), status=str(res.status_message))
        wavs = [x.get("path") for x in (res.audios or []) if str(x.get("path", "")).endswith(".wav")]
        row["files"] = wavs
        for w in wavs:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", w, "-b:a", "320k", w[:-4] + ".mp3"], check=False)
            if job.get("task_type") == "repaint":
                j = float(job["repainting_start"])
                row["seam"] = dict(pcm_identity=pcm_identity(job["src_audio"], w, j),
                                   level=level_seam(w, j), beat=beat_seam(w, j, float(job.get("bpm") or 76)),
                                   timbre_mix_experimental=timbre_seam(w, j))
        print(json.dumps(row, ensure_ascii=False), flush=True); report["runs"].append(row)
    json.dump(report, open(os.path.join(a.out, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
