"""명령줄 실행.

예)
  python -m kmusic_qc check K04.wav --separate --reference K01.mp3 --out reports/
  python -m kmusic_qc check K04.wav --vocals v.wav --inst i.wav --lyrics lyrics.txt
  python -m kmusic_qc compare reports/K01_qc.json reports/K04_qc.json
  python -m kmusic_qc fix K04.wav --separate --tone-base 880.4 --check --out fix_out/
  python -m kmusic_qc calibrate --good reports/K01_qc.json --bad reports/K04_qc.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import ALL_CHECKS, check
from .report import ICON, save

EXIT = {"PASS": 0, "REVIEW": 1, "FAIL": 2}


def _cmd_check(a) -> int:
    res = check(a.target, vocals=a.vocals, inst=a.inst, reference=a.reference, ref_vocals=a.ref_vocals,
                lyrics_path=a.lyrics, asr_model=a.asr_model, asr_json=a.asr_json, separate_stems=a.separate,
                work_dir=a.work_dir, thresholds=a.thresholds,
                only=a.only.split(",") if a.only else None,
                log=(lambda *_: None) if a.quiet else (lambda m: print(m, file=sys.stderr)))
    j, m = save(res, a.out, a.name)
    print(f"{ICON[res['overall']]} 전체 판정: {res['overall_ko']}")
    for c in res["checks"]:
        print(f"  {ICON[c['status']]} {c['title']}: {c['status_ko']} — {c['summary']}")
    print(f"보고서: {m}\nJSON: {j}")
    return EXIT[res["overall"]]


def _metric(res, check, key):
    for c in res["checks"]:
        if c["name"] == check:
            return c["metrics"].get(key)
    return None


COMPARE_KEYS = [
    ("clipping_loudness", "integrated_lufs", "통합 음량 LUFS"),
    ("clipping_loudness", "true_peak_dbtp", "트루피크 dBTP"),
    ("clipping_loudness", "loudness_range_lu", "음량 범위 LU"),
    ("tonal_noise", "frame_fraction_pct", "고정 고역 성분 시간 %"),
    ("tonal_noise", "top_tone_occupancy_pct", "최다 고정 주파수 점유 %"),
    ("vocal_masking", "median_vocal_minus_inst_db", "1~4kHz 보컬-반주 dB"),
    ("vocal_masking", "masked_frame_pct", "묻힘 프레임 %"),
    ("reverb", "tail_residual_db", "프레이즈 끝 잔류 dB"),
    ("reverb", "t60_est_s", "추정 T60 초"),
    ("reverb", "vocal_side_mid_db", "보컬 side/mid dB"),
    ("vocal_doubling", "suspect_pct", "중복 보컬 의심 창 %"),
    ("vocal_doubling", "median_inharmonic_db", "배음 밖 에너지 dB"),
    ("melody_similarity", "melody_score_median", "선율 점수"),
    ("melody_similarity", "key_offset_semitones", "조옮김 반음"),
    ("korean_lyrics", "syllables_per_s_median", "음절/초 중앙값"),
    ("korean_lyrics", "syllables_per_s_p90", "음절/초 상위10%"),
]


def _cmd_compare(a) -> int:
    rs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in a.reports]
    names = [Path(r["target"]["path"]).stem for r in rs]
    print("| 항목 | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    print("| 전체 판정 | " + " | ".join(r["overall_ko"] for r in rs) + " |")
    for chk, key, label in COMPARE_KEYS:
        vals = [_metric(r, chk, key) for r in rs]
        if all(v is None for v in vals):
            continue
        print(f"| {label} | " + " | ".join("-" if v is None else str(v) for v in vals) + " |")
    return 0


def _cmd_fix(a) -> int:
    """보정 A/B/C 만들기 → (선택) 각 파일을 다시 검사해 비교표."""
    from .fix import FixParams, fix
    p = FixParams(tone_base_hz=a.tone_base, target_lufs=a.target_lufs,
                  inst_cut_db=a.inst_cut_db, vocal_boost_db=a.vocal_boost_db)
    log = (lambda *_: None) if a.quiet else (lambda m: print(m, file=sys.stderr))
    rep = fix(a.target, a.out, vocals=a.vocals, inst=a.inst, separate_stems=a.separate, params=p,
              prefix=a.name, log=log)
    print(f"배음 기본음 {rep.tone_base_hz}Hz ({rep.tone_base_source}), 보정 작동 프레임 {rep.frames_touched_pct:.0f}%, "
          f"작동 시 평균 {rep.mean_cut_db_when_active:.1f}dB 감쇠")
    for k, f in rep.files.items():
        print(f"  {k}: {f.get('wav')}  {f.get('mp3', '')}  ({rep.loudness[k]})")
    if a.check:
        reports = []
        for k, f in rep.files.items():
            stems = {}
            if a.separate or (a.vocals and a.inst):
                stems = {"separate_stems": True, "work_dir": Path(a.out) / f"qc_{k}"}
            res = check(f["wav"], reference=a.reference, only=a.only.split(",") if a.only else None,
                        log=log, **stems)
            j, _ = save(res, Path(a.out) / "qc")
            reports.append(str(j))
            print(f"  검사 {k}: {ICON[res['overall']]} {res['overall_ko']}")
        print()
        _cmd_compare(argparse.Namespace(reports=reports))
    return 0


def _cmd_calibrate(a) -> int:
    """청취 판정으로 나눈 보고서들(합격/불합격)의 실측값을 규칙별로 모아 기준값 후보를 보여 준다.

    자동으로 파일을 고치지 않는다. 결과를 보고 사람이 thresholds.toml 을 고친다.
    """
    load = lambda ps: [json.loads(Path(p).read_text(encoding="utf-8")) for p in ps]
    good, bad = load(a.good), load(a.bad or [])
    def vals(rs):
        out: dict[str, list[float]] = {}
        for r in rs:
            for c in r["checks"]:
                for h in c["rules"]:
                    if h["measured"] is not None:
                        out.setdefault(h["key"], []).append(h["measured"])
        return out
    g, b = vals(good), vals(bad)
    ref = {h["key"]: h for r in good + bad for c in r["checks"] for h in c["rules"]}
    print("| 규칙 | 방향 | 현재값 | 합격 실측 | 불합격 실측 | 후보(중간값) | 분리됨 |")
    print("|---|---|---|---|---|---|---|")
    for k in sorted(set(g) | set(b)):
        h = ref[k]
        gv, bv = g.get(k, []), b.get(k, [])
        cand, sep = "-", "-"
        if gv and bv:
            if h["direction"] == "max":
                lo, hi = max(gv), min(bv)
            else:
                lo, hi = min(gv), max(bv)
            cand = round((lo + hi) / 2, 2)
            sep = "예" if (h["direction"] == "max" and lo < hi) or (h["direction"] == "min" and lo > hi) else "아니오"
        print(f"| {k} | {h['direction']} | {h['threshold']} | {gv} | {bv} | {cand} | {sep} |")
    print(f"\n합격 {len(good)}곡, 불합격 {len(bad)}곡. 곡 수가 적으면 후보값도 잠정으로만 쓸 것.")
    print("불합격 곡은 청취 전체 판정이 불합격이라는 뜻일 뿐, 모든 항목이 나쁘다는 뜻은 아님 "
          "(예: 음량은 두 곡이 같은 수준). 항목별 청취 판정과 맞는 규칙만 골라 쓸 것.")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kmusic_qc", description="K-MUSIC 자동 음질 검사기 (CPU)")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="음원 하나 검사")
    c.add_argument("target")
    c.add_argument("--vocals", help="분리 보컬 파일")
    c.add_argument("--inst", help="분리 반주 파일")
    c.add_argument("--separate", action="store_true", help="분리 음원이 없으면 audio-separator(CPU)로 분리")
    c.add_argument("--reference", help="선율 비교용 기준 음원 (예: K01)")
    c.add_argument("--ref-vocals", help="기준 음원의 분리 보컬")
    c.add_argument("--lyrics", help="가사 텍스트 파일 (UTF-8)")
    c.add_argument("--asr-json", help="기존 Whisper large-v3 가사 검사기가 만든 받아쓰기 JSON (asr.py 형식)")
    c.add_argument("--asr-model", help="transformers:openai/whisper-large-v3 | faster-whisper:large-v3 (로컬 모델)")
    c.add_argument("--thresholds", help="기준값 TOML (기본: 내장 thresholds.toml)")
    c.add_argument("--only", help=f"쉼표로 고른 검사만: {','.join(ALL_CHECKS)}")
    c.add_argument("--out", default="qc_reports")
    c.add_argument("--name", help="보고서 파일 이름 앞부분")
    c.add_argument("--work-dir", help="분리 음원 등 작업 폴더")
    c.add_argument("--quiet", action="store_true")
    c.set_defaults(fn=_cmd_check)
    m = sub.add_parser("compare", help="여러 JSON 보고서의 주요 수치를 표로 비교")
    m.add_argument("reports", nargs="+")
    m.set_defaults(fn=_cmd_compare)
    f = sub.add_parser("fix", help="보정 A(음량만)/B(고정 고역 노치)/C(B+믹싱 개선) 만들고 선택적으로 재검사")
    f.add_argument("target")
    f.add_argument("--vocals")
    f.add_argument("--inst")
    f.add_argument("--separate", action="store_true", help="분리 음원이 없으면 자동 분리 (C 에 필요)")
    f.add_argument("--tone-base", type=float, help="고정 배음 기본음 Hz (예: 880.4). 없으면 자동 추정")
    f.add_argument("--target-lufs", type=float, default=-14.0)
    f.add_argument("--inst-cut-db", type=float, default=2.5)
    f.add_argument("--vocal-boost-db", type=float, default=1.5)
    f.add_argument("--check", action="store_true", help="만든 A/B/C 를 다시 검사하고 비교표 출력")
    f.add_argument("--reference", help="재검사 때 선율 비교 기준 음원")
    f.add_argument("--only", help="재검사 항목 제한")
    f.add_argument("--out", default="fix_out")
    f.add_argument("--name", help="출력 파일 이름 앞부분")
    f.add_argument("--quiet", action="store_true")
    f.set_defaults(fn=_cmd_fix)
    k = sub.add_parser("calibrate", help="청취 합격/불합격 보고서로 기준값 후보 계산 (파일은 안 고침)")
    k.add_argument("--good", nargs="+", required=True, help="청취 합격 곡의 JSON 보고서")
    k.add_argument("--bad", nargs="*", help="청취 불합격 곡의 JSON 보고서")
    k.set_defaults(fn=_cmd_calibrate)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
