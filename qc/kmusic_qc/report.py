"""결과를 JSON 과 사람이 읽는 Markdown 으로 저장."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .verdict import LABEL_KO

ICON = {"PASS": "✅", "FAIL": "❌", "REVIEW": "🟡", "SKIP": "⚪"}


def _fmt_t(x):
    if x is None:
        return "-"
    m, s = divmod(float(x), 60)
    return f"{int(m)}:{s:04.1f}"


def to_markdown(res: dict[str, Any]) -> str:
    L = []
    t = res["target"]
    L.append(f"# 자동 음질 검사: {Path(t['path']).name}")
    L.append("")
    L.append(f"**전체 판정: {ICON[res['overall']]} {res['overall_ko']}**  ")
    L.append(f"길이 {t['duration_s']}초 · {t['sample_rate']}Hz · {t['channels']}ch · "
             f"검사 시간 {res['elapsed_s']}초 · kmusic_qc {res['version']}")
    L.append("")
    L.append("> " + res["policy"])
    L.append("")
    L.append("| 항목 | 판정 | 요약 |")
    L.append("|---|---|---|")
    for c in res["checks"]:
        L.append(f"| {c['title']} | {ICON[c['status']]} {c['status_ko']} | {c['summary']} |")
    L.append("")
    for c in res["checks"]:
        L.append(f"## {c['title']} — {ICON[c['status']]} {c['status_ko']}")
        L.append("")
        if c["summary"]:
            L.append(c["summary"])
            L.append("")
        if c["rules"]:
            L.append("| 기준 | 실측 | 기준값 | 확정 기준 | 결과 |")
            L.append("|---|---|---|---|---|")
            for r in c["rules"]:
                op = "≤" if r["direction"] == "max" else "≥"
                L.append(f"| {r['key']} | {r['measured']} {r['unit']} | {op} {r['threshold']} | "
                         f"{'예' if r['validated'] else '아니오(잠정)'} | {LABEL_KO[r['outcome']]} |")
            L.append("")
        if c["segments"]:
            L.append("의심 구간:")
            for s in c["segments"][:15]:
                if s.get("start") is None:
                    L.append(f"- {s['reason']}")
                else:
                    L.append(f"- {_fmt_t(s['start'])}~{_fmt_t(s['end'])}: {s['reason']}")
            if len(c["segments"]) > 15:
                L.append(f"- …외 {len(c['segments']) - 15}개 (JSON 참고)")
            L.append("")
        for n in c["notes"]:
            L.append(f"- 참고: {n}")
        L.append("")
    return "\n".join(L)


def _clean(o):
    import numpy as np
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float):
        return None if o != o else o
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def save(res: dict[str, Any], out_dir: str | Path, name: str | None = None) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = name or Path(res["target"]["path"]).stem
    j = out / f"{name}_qc.json"
    m = out / f"{name}_qc.md"
    j.write_text(json.dumps(_clean(res), ensure_ascii=False, indent=2), encoding="utf-8")
    m.write_text(to_markdown(res), encoding="utf-8")
    return j, m
