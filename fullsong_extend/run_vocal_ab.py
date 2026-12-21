"""[GPU] 보컬 비교 시험 실행기. 이 환경에서는 실행하지 않음(문법 검사만).
ACE-Step 1.5 저장소 루트에서:
  python3 /workspace/riks/kmusic_gen/run_vocal_ab.py vocal_ab/A0_control.json vocal_ab/A1_chest.json ... \
      --inputs /workspace/riks/in --out /workspace/outputs/vocal-ab [--lm-backend pt]
- preflight FAIL인 요청은 건너뜀
- thinking=true 요청이 있으면 LM(기본 acestep-5Hz-lm-4B)을 한 번만 올림
- 요청 × seed마다 WAV + MP3(320k), run_log.json
"""
import argparse, json, os, random, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from preflight import check


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("jobs", nargs="+"); ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--lm-backend", default="pt")
    a = ap.parse_args()
    if not a.out.startswith("/workspace"):
        sys.exit("결과는 /workspace 아래에")
    jobs = []
    for p in a.jobs:
        j = json.load(open(p, encoding="utf-8")); j["_name"] = os.path.splitext(os.path.basename(p))[0]
        for k in ("src_audio", "reference_audio"):
            if j.get(k) and not os.path.isabs(j[k]): j[k] = os.path.join(a.inputs, j[k])
        pf = check(j)
        print(j["_name"], pf["overall"], flush=True)
        if pf["overall"] != "FAIL": jobs.append(j)
    sys.path.insert(0, os.getcwd())
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationParams, GenerationConfig, generate_music
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(project_root=os.getcwd(), config_path=jobs[0].get("model", "acestep-v15-xl-sft"),
                                     device="auto", offload_to_cpu=False)
    if not ok: sys.exit(f"DiT 로딩 실패: {msg}")
    llm = None
    if any(j.get("thinking") for j in jobs):
        from acestep.llm_inference import LLMHandler
        llm = LLMHandler()
        lm_name = next(j.get("lm_model", "acestep-5Hz-lm-4B") for j in jobs if j.get("thinking"))
        msg, ok = llm.initialize(checkpoint_dir=os.path.join(os.getcwd(), "checkpoints"), lm_model_path=lm_name,
                                 backend=a.lm_backend, device="auto", offload_to_cpu=False)
        if not ok: sys.exit(f"LM 로딩 실패: {msg}")
    fields = set(GenerationParams.__dataclass_fields__)
    log = []
    # seed를 바깥 반복으로: 시간 상한에 걸려 중간에 멈춰도 같은 seed의 4개 후보는 먼저 모두 나옴
    all_seeds = sorted({s for j in jobs for s in j.get("seeds", [518244])}, key=lambda s: [s2 for j in jobs for s2 in j.get("seeds", [518244])].index(s))
    for seed in all_seeds:
        for j in [j for j in jobs if seed in j.get("seeds", [518244])]:
            random.seed(seed)
            p = GenerationParams(**{k: v for k, v in j.items() if k in fields and k != "seed"}, seed=seed)
            sub = os.path.join(a.out, j["_name"], f"seed{seed}"); os.makedirs(sub, exist_ok=True)
            t0 = time.time()
            res = generate_music(dit, llm, params=p, save_dir=sub,
                                 config=GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav"))
            files = [x.get("path") for x in (res.audios or [])]
            for w in files:
                if w and w.endswith(".wav"):
                    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", w, "-b:a", "320k", w[:-4] + ".mp3"], check=False)
            row = dict(job=j["_name"], seed=seed, ok=bool(res.success), sec=round(time.time() - t0, 1), files=files,
                       status=str(res.status_message))
            print(json.dumps(row, ensure_ascii=False), flush=True); log.append(row)
            json.dump(log, open(os.path.join(a.out, "run_log.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(log, open(os.path.join(a.out, "run_log.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
