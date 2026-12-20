"""검사 실행 진입점 (엔진 통합용 파이썬 API)."""
from __future__ import annotations

import datetime as _dt
import time
import tomllib
from pathlib import Path
from typing import Any

from . import __version__
from .audio import Audio, load, separate, sha256
from .checks import doubling, loudness, lyrics, masking, melody, reverb, tonal_noise
from .verdict import LABEL_KO, CheckResult, Rule, overall

DEFAULT_THRESHOLDS = Path(__file__).with_name("thresholds.toml")
ALL_CHECKS = ["clipping_loudness", "tonal_noise", "vocal_masking", "reverb",
              "vocal_doubling", "melody_similarity", "korean_lyrics"]


def load_config(path: str | Path | None = None) -> tuple[dict, dict[str, Rule]]:
    with open(path or DEFAULT_THRESHOLDS, "rb") as f:
        cfg = tomllib.load(f)
    rules = {k: Rule(key=k, value=float(v["value"]), validated=bool(v["validated"]),
                     direction=v["direction"], source=v.get("source", ""), unit=v.get("unit", ""))
             for k, v in cfg.get("rules", {}).items()}
    return cfg, rules


def check(target: str | Path, *, vocals: str | Path | None = None, inst: str | Path | None = None,
          reference: str | Path | None = None, ref_vocals: str | Path | None = None,
          lyrics_path: str | Path | None = None, asr_model: str | None = None,
          asr_json: str | Path | None = None,
          separate_stems: bool = False, work_dir: str | Path | None = None,
          thresholds: str | Path | None = None, only: list[str] | None = None,
          log=print) -> dict[str, Any]:
    """음원 하나를 검사해 결과 사전을 돌려준다. 원본 파일은 읽기만 한다."""
    t_start = time.time()
    cfg, rules = load_config(thresholds)
    work = Path(work_dir or Path(target).with_suffix("").as_posix() + "_qc_work")
    only = only or ALL_CHECKS

    if separate_stems and (vocals is None or inst is None):
        log("보컬·반주 분리 중 (CPU)...")
        vocals, inst = separate(target, work / "stems")
    if separate_stems and reference is not None and ref_vocals is None:
        log("기준 음원 분리 중 (CPU)...")
        ref_vocals, _ = separate(reference, work / "stems_ref")

    A = load(target)
    V = load(vocals) if vocals else None
    I = load(inst) if inst else None
    R = load(reference) if reference else None
    RV = load(ref_vocals) if ref_vocals else None

    results: list[CheckResult] = []
    timings: dict[str, float] = {}

    def do(name, fn):
        if name not in only:
            return
        log(f"검사: {name}")
        t0 = time.time()
        try:
            res = fn()
        except Exception as e:  # 한 검사가 실패해도 나머지는 계속
            res = CheckResult(name, name).skip(f"검사 중 오류: {type(e).__name__}: {e}")
        timings[name] = round(time.time() - t0, 1)
        results.append(res)

    do("clipping_loudness", lambda: loudness.run(A, cfg, rules))
    do("tonal_noise", lambda: tonal_noise.run(A, cfg, rules, V, I))
    do("vocal_masking", lambda: masking.run(A, cfg, rules, V, I))
    do("reverb", lambda: reverb.run(A, cfg, rules, V))
    do("vocal_doubling", lambda: doubling.run(A, cfg, rules, V))
    do("melody_similarity", lambda: melody.run(A, cfg, rules, V, R, RV))
    from .asr import make_backend
    backend = make_backend(asr_model, str(asr_json) if asr_json else None)
    do("korean_lyrics", lambda: lyrics.run(A, cfg, rules, V, str(lyrics_path) if lyrics_path else None, backend))

    ov = overall(results)
    return {
        "tool": "kmusic_qc",
        "version": __version__,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "target": {"path": str(target), "sha256": sha256(target), "duration_s": round(A.duration, 2),
                   "sample_rate": A.sr, "channels": A.y.shape[0]},
        "inputs": {"vocals": str(vocals) if vocals else None, "inst": str(inst) if inst else None,
                   "reference": str(reference) if reference else None,
                   "ref_vocals": str(ref_vocals) if ref_vocals else None,
                   "lyrics": str(lyrics_path) if lyrics_path else None, "asr_model": asr_model,
                   "asr_json": str(asr_json) if asr_json else None},
        "overall": ov,
        "overall_ko": LABEL_KO[ov],
        "checks": [r.to_dict() for r in results],
        "timings_s": timings,
        "elapsed_s": round(time.time() - t_start, 1),
        "policy": "검증되지 않은 기준(validated=false)은 불합격 판정에 쓰지 않고 '사람 확인 필요'로만 표시함.",
    }
