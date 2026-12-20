"""생성 요청 사전 점검기 (CPU, GPU 켜기 전에 실행).
입력: 생성 요청 JSON (GenerationParams 필드명 그대로). 출력: 항목별 PASS / FAIL / REVIEW(사람 확인 필요).
FAIL은 ACE-Step 코드로 확인된 문제에만 씀. 추정에 기반한 항목은 REVIEW.
usage: python3 preflight.py job.json [--tokenizer <Qwen3-Embedding-0.6B 폴더>]
  --tokenizer를 주면 transformers로 실제 토큰 수를 셈 (GPU 서버에는 체크포인트가 있음). 없으면 추정.
"""
import argparse, json, os, re, sys

DIRECT = {"cover", "cover-nofsq", "repaint", "extract", "complete", "lego"}
INSTR = {"text2music": "Fill the audio semantic mask based on the given conditions:",
         "repaint": "Repaint the mask area based on the given conditions:",
         "cover": "Generate audio semantic tokens based on the given conditions:",
         "cover-nofsq": "Generate audio semantic tokens based on the given conditions:"}


def build_prompt(job):
    meta = (f"- bpm: {job.get('bpm') or 'N/A'}\n- timesignature: {job.get('timesignature') or 'N/A'}\n"
            f"- keyscale: {job.get('keyscale') or 'N/A'}\n- duration: {int(job.get('duration') or 30)} seconds\n")
    return f"# Instruction\n{INSTR.get(job.get('task_type','text2music'), INSTR['text2music'])}\n\n# Caption\n{job.get('caption','')}\n\n# Metas\n{meta}<|endoftext|>\n"


def count_tokens(text, tok_dir=None):
    if tok_dir:
        try:
            from transformers import AutoTokenizer
            return len(AutoTokenizer.from_pretrained(tok_dir)(text).input_ids), "exact"
        except Exception as e:
            print(f"tokenizer load failed, estimating: {e}", file=sys.stderr)
    words = re.findall(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]", text)
    est = 0.0
    for w in words:
        if w.isascii():
            est += 1.3 if w.isalpha() else 1.0
        else:
            est += 1.0  # 한글 1자 ≈ 1토큰으로 보수적 추정
    return int(est + 0.5), "estimate"


def check(job, tok_dir=None):
    res = []
    add = lambda k, s, m: res.append(dict(item=k, status=s, detail=m))
    task = job.get("task_type", "text2music")
    prompt = build_prompt(job)
    n, how = count_tokens(prompt, tok_dir)
    if n > 256:
        add("caption_tokens", "FAIL" if how == "exact" else "REVIEW",
            f"{how} {n} > 256: 뒤쪽(메타: bpm·조성·길이)이 잘림. 캡션을 줄일 것")
    elif n > 230:
        add("caption_tokens", "REVIEW", f"{how} {n}/256: 여유 적음")
    else:
        add("caption_tokens", "PASS", f"{how} {n}/256")
    lyr = job.get("lyrics", "")
    if lyr and os.path.isfile(lyr):
        lyr = open(lyr, encoding="utf-8").read()
    if re.search(r"\([^)]*\)", lyr or ""):
        add("lyrics_parentheses", "REVIEW", "괄호 줄이 있음: 배경 코러스로 불릴 가능성 (lyrics_prep.py 권장)")
    elif lyr:
        add("lyrics_parentheses", "PASS", "괄호 없음")
    heavy = [t for t in re.findall(r"\[[^\]]+\]", lyr or "") if t.count("-") >= 2]
    if heavy:
        add("section_tag_stacking", "REVIEW", f"수식어 2개 이상 태그 {heavy[:3]}: 가사로 불릴 위험(공식 문서)")
    if not lyr and not job.get("instrumental"):
        add("lyrics_present", "FAIL", "가사 없음 (instrumental 아님)")
    if task in DIRECT and job.get("thinking"):
        add("thinking_ignored", "REVIEW", f"{task}는 LM을 건너뜀: thinking=true가 적용되지 않음")
    if task in DIRECT and task not in ("complete",) and not job.get("src_audio"):
        add("src_audio", "FAIL", f"{task}에는 src_audio 필요")
    if task == "repaint":
        s, e = job.get("repainting_start", 0.0), job.get("repainting_end", -1)
        if e is not None and e != -1 and e <= s:
            add("repaint_range", "FAIL", f"repainting_end({e}) <= start({s})")
        if job.get("chunk_mask_mode", "auto") != "explicit":
            add("chunk_mask_mode", "FAIL", "repaint인데 auto: 모델에 다시 그릴 구간이 전달되지 않음 (explicit로)")
        else:
            add("chunk_mask_mode", "PASS", "explicit")
        if job.get("enable_normalization", True):
            add("enable_normalization", "FAIL" if job.get("require_pcm_identity") else "REVIEW",
                "정규화가 켜져 있음: 파형 교체 뒤 전체 음량이 바뀌어 보존 구간 PCM 동일성이 깨짐 (inference.py 999행)")
        else:
            add("enable_normalization", "PASS", "꺼짐")
        src = job.get("src_audio", "")
        if str(src).lower().endswith(".mp3"):
            add("src_format", "REVIEW", "src가 MP3: 디코더마다 앞쪽 지연이 달라 PCM 비교가 어긋날 수 있음. 48kHz WAV로 변환해 넣을 것")
        if e and job.get("duration") and abs(e - job["duration"]) > 0.5 and e > 0:
            add("duration_vs_end", "REVIEW", f"duration {job['duration']} vs repainting_end {e}")
    if task == "cover":
        cns = job.get("cover_noise_strength", 0.0)
        if cns > 0:
            add("cover_noise_strength", "REVIEW", f"{cns}: 원곡 소리 세부(결함 포함)가 남음. 보컬 개선 목적이면 0")
        acs = job.get("audio_cover_strength", 1.0)
        add("audio_cover_strength", "PASS" if 0.4 <= acs <= 0.8 else "REVIEW",
            f"{acs}: 전체 단계 중 원곡 힌트 사용 비율 (int(steps*값)까지)")
    if task == "cover-nofsq":
        add("cover_nofsq", "REVIEW", "FSQ 압축 없이 원곡 잠재값을 그대로 힌트로 씀: 원곡 창법 결함도 따라올 가능성")
    if job.get("reference_audio") and not os.path.basename(str(job["reference_audio"])).startswith("ref_"):
        add("reference_audio", "REVIEW", "참조는 30초 안을 3등분해 무작위 10초씩 씀: 좋은 가창 구간만 잘라 넣었는지 확인")
    if task == "text2music" and job.get("_derived_from_short_accepted"):
        add("text2music_extend", "FAIL", "짧은 합격곡을 같은 seed·긴 duration으로 재생성하면 다른 곡이 됨. repaint 연장 사용")
    overall = "FAIL" if any(r["status"] == "FAIL" for r in res) else ("REVIEW" if any(r["status"] == "REVIEW" for r in res) else "PASS")
    return dict(overall=overall, checks=res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("job"); ap.add_argument("--tokenizer")
    a = ap.parse_args()
    job = json.load(open(a.job, encoding="utf-8"))
    print(json.dumps(check(job, a.tokenizer), ensure_ascii=False, indent=1))
