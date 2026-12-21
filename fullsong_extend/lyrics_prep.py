"""가사 정리기 (CPU, 표준 라이브러리만).
- 섹션 태그에 가창 지시 1개 추가 (presets.json section_tags)
- 괄호 () 줄은 괄호만 빼고 본문에 이어 붙임 (배경 코러스 오해 방지, 글자 수 유지)
- 줄별 한글 음절 수 점검 (ACE-Step 문서 권고 6~10음절, 같은 자리 줄끼리 ±2)
usage: python3 lyrics_prep.py <가사.txt> [--presets presets.json] [--no-tags] > 정리된가사.txt
점검 결과는 stderr에 JSON으로 출력.
"""
import argparse, json, re, sys, os

TAG = re.compile(r"^\[([^\]\-]+?)(\s*-\s*[^\]]+)?\]\s*$")


def syllables(line):
    return sum(1 for ch in line if "\uac00" <= ch <= "\ud7a3")


def prep(text, section_tags=None, add_tags=True):
    out, report, section, pos = [], [], None, 0
    by_pos = {}
    for raw in text.splitlines():
        line = raw.rstrip()
        m = TAG.match(line.strip())
        if m:
            section = m.group(1).strip(); pos = 0
            if add_tags and section_tags and not m.group(2) and section in section_tags:
                line = section_tags[section]
            out.append(line); continue
        if not line.strip():
            out.append(""); continue
        fixed = re.sub(r"\s*\(([^)]*)\)", r" \1", line).strip()
        n = syllables(fixed); pos += 1
        base = re.sub(r"\s*\d+$", "", section or "")
        by_pos.setdefault((base, pos), []).append(n)
        issues = []
        if fixed != line.strip(): issues.append("괄호 제거(본문에 이어 붙임)")
        if n and not (6 <= n <= 10): issues.append(f"{n}음절: 권고 6~10 밖")
        report.append(dict(section=section, line_no=pos, text=fixed, syllables=n, issues=issues))
        out.append(fixed)
    for (base, p), counts in by_pos.items():
        if len(counts) > 1 and max(counts) - min(counts) > 2:
            for r in report:
                if re.sub(r"\s*\d+$", "", r["section"] or "") == base and r["line_no"] == p:
                    r["issues"].append(f"같은 자리 줄 음절 차이 {max(counts)-min(counts)} (권고 ±2)")
    return "\n".join(out).strip() + "\n", report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("lyrics")
    ap.add_argument("--presets", default=os.path.join(os.path.dirname(__file__), "presets.json"))
    ap.add_argument("--no-tags", action="store_true")
    a = ap.parse_args()
    tags = json.load(open(a.presets, encoding="utf-8")).get("section_tags", {})
    tags = {k: v for k, v in tags.items() if not k.startswith("_")}
    text, rep = prep(open(a.lyrics, encoding="utf-8").read(), tags, not a.no_tags)
    sys.stdout.write(text)
    flagged = [r for r in rep if r["issues"]]
    json.dump(dict(lines=len(rep), flagged=len(flagged), details=flagged), sys.stderr, ensure_ascii=False, indent=1)
