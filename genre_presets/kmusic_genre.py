"""K-MUSIC 장르별 생성 설정 적용기 (ACE-Step 1.5용).

presets/*.json 장르 설정을 읽어 ACE-Step 1.5 `GenerationParams` 인자로 바꾼다.
CPU에서 할 수 있는 일(설정 검증, 캡션 조립, 가사 정리, 토큰 길이 확인, 측정값 비교)은
모두 GPU 없이 실행된다. 실제 생성(`run`)만 GPU와 ACE-Step 저장소가 필요하다.

확인 기준: ACE-Step 1.5 main 커밋 2e59c9d (2026-12-14) 소스.
  - GenerationParams 필드명·기본값: acestep/inference.py
  - 유효 언어·조성·박자·BPM·길이 범위: acestep/constants.py
  - DiT 텍스트 입력 = SFT_GEN_PROMPT(지시문 + 캡션 + 메타), 256토큰에서 잘림:
    acestep/core/generation/handler/conditioning_text.py (max_length=256)

사용 예 (CPU):
  python3 kmusic_genre.py list
  python3 kmusic_genre.py build trot_ballad_male --lyrics 가사.txt --out-json plan.json
  python3 kmusic_genre.py build pop_ballad --gender female --lyrics 가사.txt --task cover \
      --src 원곡.wav --duration 220
  python3 kmusic_genre.py qc trot_ballad_male metrics.json

사용 예 (GPU, ACE-Step 저장소 루트에서):
  python3 /path/kmusic_genre.py run trot_ballad_male --lyrics 가사.txt --out /workspace/outputs/genre-test
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
PRESET_DIR = os.path.join(HERE, "presets")

# --- ACE-Step 1.5 제약 (커밋 2e59c9d acestep/constants.py에서 옮겨 적음) ---
VALID_LANGUAGES = {
    "ar", "az", "bg", "bn", "ca", "cs", "da", "de", "el", "en", "es", "fa", "fi", "fr", "he",
    "hi", "hr", "ht", "hu", "id", "is", "it", "ja", "ko", "la", "lt", "ms", "ne", "nl", "no",
    "pa", "pl", "pt", "ro", "ru", "sa", "sk", "sr", "sv", "sw", "ta", "te", "th", "tl", "tr",
    "uk", "ur", "vi", "yue", "zh", "unknown",
}
VALID_KEYSCALES = {
    f"{n}{a} {m}"
    for n in "ABCDEFG"
    for a in ("", "#", "b", "♯", "♭")
    for m in ("major", "minor")
}
VALID_TIME_SIGNATURES = {"2", "3", "4", "6"}
BPM_RANGE = (30, 300)
DURATION_RANGE = (10, 600)
LYRICS_MAX_CHARS = 4096  # GenerationParams docstring: lyrics < 4096 characters
TASK_INSTRUCTIONS = {
    "text2music": "Fill the audio semantic mask based on the given conditions:",
    "cover": "Generate audio semantic tokens based on the given conditions:",
}
DEFAULT_DIT_INSTRUCTION = "Fill the audio semantic mask based on the given conditions:"
SFT_GEN_PROMPT = "# Instruction\n{}\n\n# Caption\n{}\n\n# Metas\n{}<|endoftext|>\n"

CAPTION_ORDER = ("style", "vocal", "delivery", "instruments", "mix")
TAG_RE = re.compile(r"^\s*\[([^\]]+)\]\s*$")
HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")


class PresetError(ValueError):
    pass


# --------------------------------------------------------------------------- 설정 읽기

def list_presets() -> List[str]:
    return sorted(f[:-5] for f in os.listdir(PRESET_DIR) if f.endswith(".json") and not f.startswith("_"))


def _deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_preset(preset_id: str) -> Dict[str, Any]:
    if preset_id not in list_presets():
        raise PresetError(f"알 수 없는 장르: {preset_id} (가능: {', '.join(list_presets())})")
    with open(os.path.join(PRESET_DIR, "_common.json"), encoding="utf-8") as f:
        common = json.load(f)
    with open(os.path.join(PRESET_DIR, preset_id + ".json"), encoding="utf-8") as f:
        genre = json.load(f)
    common.pop("_note", None)
    return _deep_merge(common, genre)


# --------------------------------------------------------------------------- 캡션

def build_caption(preset: Dict[str, Any], gender: str) -> str:
    parts = preset["caption_parts"]
    vocal = parts["vocal"].get(gender)
    if vocal is None:
        raise PresetError(f"{preset['id']}: '{gender}' 보컬 설명이 없음")
    chunks = []
    for key in CAPTION_ORDER:
        if key == "vocal":
            chunks.append(vocal)
        elif key == "mix":
            chunks.append(parts.get("mix") or preset["caption_mix_default"])
        elif parts.get(key):
            chunks.append(parts[key])
    chunks.append(preset["caption_guard"])
    return " ".join(c.strip() for c in chunks if c and c.strip())


def meta_string(bpm: Optional[int], keyscale: str, timesig: str, duration: float) -> str:
    """acestep metadata_utils._dict_to_meta_string 과 같은 형식."""
    return (
        f"- bpm: {bpm if bpm else 'N/A'}\n"
        f"- timesignature: {timesig or 'N/A'}\n"
        f"- keyscale: {keyscale or 'N/A'}\n"
        f"- duration: {int(duration)} seconds\n"
    )


def dit_text_prompts(task: str, caption: str, metas: str) -> List[str]:
    """DiT 텍스트 인코더에 실제로 들어가는 문자열(들). cover는 비-cover 단계용 프롬프트도 따로 만든다."""
    prompts = [SFT_GEN_PROMPT.format(TASK_INSTRUCTIONS[task], caption, metas)]
    if task == "cover":
        prompts.append(SFT_GEN_PROMPT.format(DEFAULT_DIT_INSTRUCTION, caption, metas))
    return prompts


_TOKENIZER = None


def _get_tokenizer(tok_dir: Optional[str]):
    """Qwen3-Embedding-0.6B 토크나이저(vocab.json + merges.txt). 없으면 None."""
    global _TOKENIZER
    if _TOKENIZER is not None or not tok_dir:
        return _TOKENIZER
    try:
        from transformers import Qwen2Tokenizer  # type: ignore
    except ImportError:
        return None
    vocab, merges = os.path.join(tok_dir, "vocab.json"), os.path.join(tok_dir, "merges.txt")
    if not (os.path.exists(vocab) and os.path.exists(merges)):
        return None
    _TOKENIZER = Qwen2Tokenizer(vocab, merges)
    return _TOKENIZER


def count_tokens(text: str, tok_dir: Optional[str]) -> Tuple[int, bool]:
    """(토큰 수, 정확 여부). 토크나이저가 없으면 보수적 추정(영문 약 3.8자/토큰, 실제 측정 약 4.2자/토큰)."""
    tok = _get_tokenizer(tok_dir)
    if tok is not None:
        return len(tok(text).input_ids), True
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    other = len(text) - ascii_chars
    return int(ascii_chars / 3.8 + other * 1.0) + 1, False


# --------------------------------------------------------------------------- 가사

def _section_key(tag: str) -> str:
    base = tag.split(" - ")[0].strip().lower()
    base = re.sub(r"\s*\d+$", "", base)
    return base


def process_lyrics(text: str, preset: Dict[str, Any]) -> Tuple[str, List[str]]:
    """구조 태그에 장르별 수식어를 붙이고, 괄호(배경 코러스로 해석됨)를 정리한다.

    - "[Verse 1]" -> "[Verse 1 - low energy]" (이미 " - " 수식어가 있으면 그대로 둠)
    - "(여기 있소)" -> 괄호만 지우고 같은 줄에 남김 (rules.parentheses == "merge")
      ACE-Step 튜토리얼: 괄호 안 내용은 배경 보컬/화음으로 처리됨.
    반환: (정리된 가사, 경고 목록)
    """
    rules = preset["lyrics_rules"]
    tags = preset.get("section_tags", {})
    warnings: List[str] = []
    out_lines: List[str] = []
    lo, hi = rules["line_syllables_warn_min"], rules["line_syllables_warn_max"]
    for n, raw in enumerate(text.strip().splitlines(), 1):
        line = raw.rstrip()
        m = TAG_RE.match(line)
        if m:
            tag = m.group(1).strip()
            mod = tags.get(_section_key(tag))
            if " - " not in tag and mod:
                tag = f"{tag} - {mod}"
            elif _section_key(tag) not in tags and _section_key(tag) not in ("instrumental",):
                warnings.append(f"{n}행: 장르 설정에 없는 구조 태그 [{tag}] (그대로 사용)")
            out_lines.append(f"[{tag}]")
            continue
        if "(" in line or ")" in line:
            if rules["parentheses"] == "merge":
                new = re.sub(r"\s*\(\s*", " ", line).replace(")", "")
                new = re.sub(r"\s{2,}", " ", new).strip()
                warnings.append(f"{n}행: 괄호 제거 '{line.strip()}' -> '{new}' (겹창 방지)")
                line = new
            else:
                warnings.append(f"{n}행: 괄호가 있음. 배경 코러스로 불릴 수 있음")
        syl = len(HANGUL_RE.findall(line))
        if line.strip() and syl and not (lo <= syl <= hi):
            warnings.append(f"{n}행: 한글 {syl}음절 (권장 {lo}~{hi}) '{line.strip()}'")
        out_lines.append(line)
    out = "\n".join(out_lines)
    if len(out) >= LYRICS_MAX_CHARS:
        raise PresetError(f"가사 {len(out)}자: ACE-Step 한도 {LYRICS_MAX_CHARS}자 미만이어야 함")
    if not any(TAG_RE.match(l) for l in out_lines):
        warnings.append("구조 태그([Verse], [Chorus] 등)가 없음. 벌스 절제/후렴 강조가 적용되지 않음")
    return out, warnings


# --------------------------------------------------------------------------- 검증·조립

def validate_meta(bpm, keyscale: str, timesig: str, duration: float, lang: str) -> None:
    errs = []
    if bpm is not None and not (BPM_RANGE[0] <= int(bpm) <= BPM_RANGE[1]):
        errs.append(f"bpm {bpm} 범위 밖 {BPM_RANGE}")
    if keyscale and keyscale not in VALID_KEYSCALES:
        errs.append(f"keyscale '{keyscale}' 형식 오류 (예: 'A minor', 'Eb major')")
    if timesig and str(timesig) not in VALID_TIME_SIGNATURES:
        errs.append(f"timesignature '{timesig}'는 2/3/4/6 중 하나여야 함")
    if not (DURATION_RANGE[0] <= duration <= DURATION_RANGE[1]):
        errs.append(f"duration {duration} 범위 밖 {DURATION_RANGE}")
    if lang not in VALID_LANGUAGES:
        errs.append(f"vocal_language '{lang}' 미지원")
    if errs:
        raise PresetError("; ".join(errs))


def build_plan(
    preset_id: str,
    lyrics_text: str,
    gender: Optional[str] = None,
    task: str = "text2music",
    src_audio: Optional[str] = None,
    reference_audio: Optional[str] = None,
    duration: Optional[float] = None,
    bpm: Optional[int] = None,
    keyscale: Optional[str] = None,
    seeds: Optional[List[int]] = None,
    cover_strength: Optional[float] = None,
    tokenizer_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """장르 설정 + 입력값 -> 실행 계획(JSON 직렬화 가능). GPU 불필요."""
    p = load_preset(preset_id)
    gender = gender or p["default_gender"]
    if gender not in p["allowed_genders"]:
        raise PresetError(f"{preset_id}는 {p['allowed_genders']}만 허용 (요청: {gender})")
    if task not in TASK_INSTRUCTIONS:
        raise PresetError("task는 text2music 또는 cover")
    if task == "cover" and not src_audio:
        raise PresetError("cover에는 --src 원곡 경로가 필요")

    duration = float(duration if duration is not None else p["duration"])
    meta_notes: List[str] = []
    if task == "cover":
        # cover는 원곡의 템포·조성을 따라야 하므로 장르 기본 메타를 넣지 않는다.
        # (K04 cover 시험 설정도 bpm/keyscale 미지정.) 명시한 값만 사용.
        timesig = ""
        if bpm is None or keyscale is None:
            meta_notes.append("cover: 장르 기본 bpm/keyscale/박자는 넣지 않음 (원곡과 충돌 방지). 필요하면 --bpm/--keyscale로 지정")
        keyscale = keyscale or ""
    else:
        bpm = bpm if bpm is not None else p.get("bpm")
        keyscale = keyscale if keyscale is not None else p.get("keyscale", "")
        timesig = str(p.get("timesignature", ""))
    lang = p["vocal_language"]
    validate_meta(bpm, keyscale, timesig, duration, lang)

    caption = build_caption(p, gender)
    lyrics, warnings = process_lyrics(lyrics_text, p)
    warnings = meta_notes + warnings
    metas = meta_string(bpm, keyscale, timesig, duration)
    budget = int(p["token_budget"])
    token_report = []
    for prompt in dit_text_prompts(task, caption, metas):
        n, exact = count_tokens(prompt, tokenizer_dir)
        token_report.append({"tokens": n, "exact": exact, "budget": budget})
        if n > budget:
            raise PresetError(f"DiT 텍스트 입력 {n}토큰 > {budget}: 캡션 뒤쪽이 잘림. 캡션을 줄일 것")
    if not token_report[0]["exact"]:
        warnings.append("토크나이저 없이 토큰 수를 추정함 (--tokenizer-dir 지정 시 정확)")

    g = p["generation"]
    base = dict(
        task_type=task,
        caption=caption,
        lyrics=lyrics,
        vocal_language=lang,
        bpm=bpm,
        keyscale=keyscale,
        timesignature=timesig,
        duration=duration,
        inference_steps=int(p["cover"].get("inference_steps", g["inference_steps"]) if task == "cover" else g["inference_steps"]),
        guidance_scale=g["guidance_scale"],
        shift=g["shift"],
        infer_method=g["infer_method"],
        # cover는 ACE-Step이 LM을 건너뜀(DIRECT_CONDITIONING_TASKS) -> 명시적으로 끔
        thinking=bool(g["thinking"]) and task != "cover",
        use_cot_caption=g["use_cot_caption"],
        use_cot_metas=g["use_cot_metas"],
        use_cot_language=g["use_cot_language"],
        normalization_db=g["normalization_db"],
    )
    if reference_audio:
        base["reference_audio"] = reference_audio
    if task == "cover":
        base["src_audio"] = src_audio
        base["audio_cover_strength"] = float(cover_strength if cover_strength is not None else p["cover"]["audio_cover_strength"])
        base["cover_noise_strength"] = float(p["cover"]["cover_noise_strength"])
        if not 0.0 <= base["audio_cover_strength"] <= 1.0:
            raise PresetError("audio_cover_strength는 0~1")

    runs = []
    for s in (seeds or p["seeds"]):
        runs.append(dict(base, seed=int(s)))
    return {
        "preset": preset_id,
        "name_ko": p["name_ko"],
        "gender": gender,
        "model": p["model"],
        "status": p.get("status", ""),
        "version": p.get("version", ""),
        "lm_model": g.get("lm_model") if (g["thinking"] and task != "cover") else None,
        "lm_backend": g.get("lm_backend", "vllm"),
        "token_check": token_report,
        "warnings": warnings,
        "evidence": p.get("evidence", {}),
        "runs": runs,
    }


# --------------------------------------------------------------------------- 측정값 비교

def compare_qc(preset_id: str, metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
    """vocal_realism_metrics.py 출력(JSON)과 장르 목표 범위 비교. 참고용이며 합격 판정 아님."""
    targets = load_preset(preset_id)["qc_targets"]
    rows = []
    for k, rng in targets.items():
        if k == "basis":
            continue
        v = metrics.get(k)
        if v is None:
            rows.append({"metric": k, "value": None, "target": rng, "status": "없음"})
            continue
        lo, hi = rng
        st = "범위 안" if lo <= v <= hi else ("낮음" if v < lo else "높음")
        rows.append({"metric": k, "value": v, "target": rng, "status": st})
    return rows


# --------------------------------------------------------------------------- GPU 실행

def run_plans(plans: List[Dict[str, Any]], out_dir: str, only_seeds: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    """여러 계획을 모델 1회 로딩으로 생성. ACE-Step 1.5 저장소 루트에서 실행.
    이 함수는 작성 환경에서 실행해 보지 않았음 (GPU 없음).
    - 한 곡이 실패해도 다음 곡으로 넘어감 (GPU 시간 낭비 방지)
    - 이미 결과 WAV가 있는 곡은 건너뜀 (중단 후 재실행 시 이어서)
    """
    import random
    import subprocess
    import time
    import traceback

    if not os.path.abspath(out_dir).startswith("/workspace"):
        raise PresetError("결과 경로는 /workspace 아래여야 함 (Runpod Stop 시 다른 경로는 삭제됨)")
    models = {p["model"] for p in plans}
    lms = {p.get("lm_model") for p in plans if p.get("lm_model")}
    if len(models) != 1 or len(lms) > 1:
        raise PresetError(f"한 번에 한 모델 조합만 가능: DiT {models}, LM {lms}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "plan.json"), "w", encoding="utf-8") as f:
        json.dump(plans, f, ensure_ascii=False, indent=1)

    sys.path.insert(0, os.getcwd())
    from acestep.handler import AceStepHandler  # type: ignore
    from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore

    t_load = time.time()
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(project_root=os.getcwd(), config_path=models.pop(),
                                     device="auto", offload_to_cpu=False)
    if not ok:
        raise RuntimeError(f"모델 로딩 실패: {msg}")
    llm = None
    if lms:
        # K01 합격 설정: XL SFT + LM 4B. LM이 오디오 코드를 만들고, 캡션·메타는 다시 쓰지 않음(use_cot_* False)
        from acestep.llm_inference import LLMHandler  # type: ignore
        from acestep.model_downloader import get_checkpoints_dir  # type: ignore
        lm_name = lms.pop()
        backend0 = next((p.get("lm_backend") for p in plans if p.get("lm_model")), None) or "vllm"
        llm = LLMHandler()
        ok = False
        for backend in dict.fromkeys([backend0, "pt"]):
            msg, ok = llm.initialize(checkpoint_dir=str(get_checkpoints_dir()), lm_model_path=lm_name,
                                     backend=backend, device="auto", offload_to_cpu=False, dtype=None)
            if ok:
                print(json.dumps({"lm": lm_name, "backend": backend}, ensure_ascii=False), flush=True)
                break
        if not ok:
            raise RuntimeError(f"LM 로딩 실패: {msg}")
    print(json.dumps({"model_load_sec": round(time.time() - t_load, 1)}), flush=True)

    log_path = os.path.join(out_dir, "run_log.json")
    log: List[Dict[str, Any]] = []

    def save_log():
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, indent=1)

    for plan in plans:
        for r in plan["runs"]:
            if only_seeds and r["seed"] not in only_seeds:
                continue
            name = f"{plan['preset']}-{plan['gender']}-{r['seed']}"
            sub = os.path.join(out_dir, name)
            if os.path.isdir(sub) and any(f.endswith(".wav") for f in os.listdir(sub)):
                log.append(dict(run=name, ok=True, skipped="이미 있음"))
                save_log()
                continue
            os.makedirs(sub, exist_ok=True)
            random.seed(r["seed"])  # reference_audio 구간 선택이 random 사용
            t0 = time.time()
            try:
                params = GenerationParams(**r)
                cfg = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[r["seed"]], audio_format="wav")
                res = generate_music(dit, llm, params=params, config=cfg, save_dir=sub)
                files = [a.get("path") for a in (res.audios or [])]
                for w in files:
                    if w and w.endswith(".wav"):
                        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", w, "-b:a", "320k", w[:-4] + ".mp3"],
                                       check=False)
                row = dict(run=name, preset=plan["preset"], version=plan.get("version"), seed=r["seed"],
                           ok=bool(res.success), sec=round(time.time() - t0, 1), files=files,
                           status=str(getattr(res, "status_message", "")))
            except Exception as e:  # 한 곡 실패가 전체를 멈추지 않게
                row = dict(run=name, ok=False, sec=round(time.time() - t0, 1), error=repr(e),
                           trace=traceback.format_exc()[-2000:])
            print(json.dumps(row, ensure_ascii=False), flush=True)
            log.append(row)
            save_log()
    return log


def run_plan(plan: Dict[str, Any], out_dir: str, only_seeds: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    return run_plans([plan], out_dir, only_seeds)


def build_batch(batch: Dict[str, Any], base_dir: str, tokenizer_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """일괄 실행 파일(JSON) -> 계획 목록. 가사 경로는 batch 파일 기준 상대경로 허용."""
    def path(x):
        return x if os.path.isabs(x) else os.path.join(base_dir, x)
    plans = []
    default_lyrics = batch.get("lyrics")
    for item in batch["items"]:
        lyr = item.get("lyrics", default_lyrics)
        if not lyr:
            raise PresetError(f"{item['preset']}: 가사 파일 없음")
        with open(path(lyr), encoding="utf-8") as f:
            text = f.read()
        plans.append(build_plan(item["preset"], text, gender=item.get("gender"), seeds=item.get("seeds"),
                                duration=item.get("duration", batch.get("duration")), tokenizer_dir=tokenizer_dir))
    return plans


# --------------------------------------------------------------------------- CLI

def _cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description="K-MUSIC 장르별 ACE-Step 1.5 설정 적용기")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="장르 목록")
    for name in ("build", "run"):
        sp = sub.add_parser(name, help="실행 계획 만들기(CPU)" if name == "build" else "GPU 생성 실행")
        sp.add_argument("preset")
        sp.add_argument("--lyrics", required=True)
        sp.add_argument("--gender", choices=["male", "female"])
        sp.add_argument("--task", default="text2music", choices=["text2music", "cover"])
        sp.add_argument("--src")
        sp.add_argument("--ref")
        sp.add_argument("--duration", type=float)
        sp.add_argument("--bpm", type=int)
        sp.add_argument("--keyscale")
        sp.add_argument("--seeds", help="쉼표 구분, 예: 518244,7")
        sp.add_argument("--cover-strength", type=float)
        sp.add_argument("--tokenizer-dir", default=os.environ.get("KMUSIC_TOKENIZER_DIR"))
        if name == "build":
            sp.add_argument("--out-json")
        else:
            sp.add_argument("--out", required=True)
    bp = sub.add_parser("batch", help="일괄 실행 파일로 여러 장르 계획(CPU) 또는 생성(GPU, --run)")
    bp.add_argument("batch_json")
    bp.add_argument("--run", action="store_true", help="GPU 생성 실행 (없으면 계획만 출력)")
    bp.add_argument("--out")
    bp.add_argument("--tokenizer-dir", default=os.environ.get("KMUSIC_TOKENIZER_DIR"))
    q = sub.add_parser("qc", help="vocal_realism_metrics.py 결과와 장르 목표 비교")
    q.add_argument("preset")
    q.add_argument("metrics_json")
    a = ap.parse_args(argv)

    if a.cmd == "list":
        for pid in list_presets():
            p = load_preset(pid)
            print(f"{pid:20s} {p['name_ko']} [{p.get('version','')}]  bpm={p['bpm']} key={p['keyscale']} 성별={'/'.join(p['allowed_genders'])}")
        return 0
    if a.cmd == "qc":
        with open(a.metrics_json, encoding="utf-8") as f:
            m = json.load(f)
        print(json.dumps(compare_qc(a.preset, m), ensure_ascii=False, indent=1))
        return 0

    if a.cmd == "batch":
        with open(a.batch_json, encoding="utf-8") as f:
            batch = json.load(f)
        plans = build_batch(batch, os.path.dirname(os.path.abspath(a.batch_json)), a.tokenizer_dir)
        n = sum(len(p["runs"]) for p in plans)
        if not a.run:
            for p in plans:
                print(f"{p['preset']:20s} {p['gender']:6s} seeds={[r['seed'] for r in p['runs']]} "
                      f"tokens={[t['tokens'] for t in p['token_check']]} 경고={len(p['warnings'])}")
            print(f"총 {n}곡. GPU 실행은 --run --out /workspace/...")
            return 0
        out = a.out or batch.get("out")
        if not out:
            raise PresetError("--out 필요")
        log = run_plans(plans, out)
        bad = [r["run"] for r in log if not r.get("ok")]
        print(f"완료 {len(log) - len(bad)}/{len(log)}" + (f", 실패: {bad}" if bad else ""))
        return 1 if bad else 0

    with open(a.lyrics, encoding="utf-8") as f:
        lyrics = f.read()
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else None
    plan = build_plan(a.preset, lyrics, gender=a.gender, task=a.task, src_audio=a.src,
                      reference_audio=a.ref, duration=a.duration, bpm=a.bpm, keyscale=a.keyscale,
                      seeds=seeds, cover_strength=a.cover_strength, tokenizer_dir=a.tokenizer_dir)
    if a.cmd == "build":
        text = json.dumps(plan, ensure_ascii=False, indent=1)
        if a.out_json:
            with open(a.out_json, "w", encoding="utf-8") as f:
                f.write(text)
        print(text)
        return 0
    run_plan(plan, a.out)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(_cli())
    except PresetError as e:
        print(f"설정 오류: {e}", file=sys.stderr)
        sys.exit(2)
