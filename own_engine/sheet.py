"""노래 MIDI를 가수가 보고 부를 오선 악보 PDF로 만든다 (음표, 가사, 코드, 숨표, 구간 이름).

    python3 sheet.py 노래.mid 악보.pdf --title 제목 --chords 코드.csv [--parts "5:1절,17:후렴"] [--bpm 92]
코드.csv는 '마디'와 '코드' 칸이 있는 표. 음표는 16분음표 자리에 맞춰 적는다.
"""
import argparse
import csv
from xml.sax.saxutils import escape

import midi_score as M

NAME = {16: ("whole", 0), 12: ("half", 1), 8: ("half", 0), 6: ("quarter", 1), 4: ("quarter", 0), 3: ("eighth", 1), 2: ("eighth", 0), 1: ("16th", 0)}
STEP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def cut(a, n, rest=False):
    """마디 안 16분 자리 a에서 길이 n을 읽기 쉬운 음표들로 나눈다."""
    out = []
    while n:
        k = 4 - a % 4
        if a % 4:
            d = min(n, k)
        else:
            d = next(x for x in (16, 12, 8, 6, 4, 3, 2, 1) if x <= n and not (x >= 8 and a % 8 and x != 12) and not (x == 12 and a > 4) and not (rest and x in (6, 12)) and not (x == 16 and a))
        if rest and d == 3:
            d = 2 if a % 2 == 0 else 1
        out.append((a, d)); a += d; n -= d
    return out


def bars(notes, words, total):
    """(마디마다의 조각 목록) 조각: 자리, 길이, 음높이(쉼은 None), 가사, 이음 시작, 이음 끝, 숨표."""
    B, pos = [[] for _ in range(total)], 0
    q = []
    for i, (a, z, p, *_ ) in enumerate(notes):
        a, z = round(a / 120), round(z / 120 + .15)
        if i + 1 < len(notes):
            z = min(z, round(notes[i + 1][0] / 120))
        q.append((a, max(z, a + 1), p, words[i]))
    def put(a, z, p, w, br):
        parts = []
        while a < z:
            e = min(z, (a // 16 + 1) * 16)
            parts += [(a // 16, x, d) for x, d in cut(a % 16, e - a, p is None)]
            a = e
        for k, (b, x, d) in enumerate(parts):
            B[b].append(dict(a=x, d=d, p=p, w=w if k == 0 else None, t0=p is not None and k < len(parts) - 1, t1=p is not None and k > 0, br=br and k == len(parts) - 1))
    for i, (a, z, p, w) in enumerate(q):
        if a > pos:
            put(pos, a, None, None, False)
        put(a, z, p, w["text"], w["end"]); pos = z
    put(pos, total * 16, None, None, False)
    return B


def xml(B, title, chords, parts, bpm, every=4):
    o = ['<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part-list><score-part id="P1"><part-name></part-name></score-part></part-list><part id="P1">']
    for m, items in enumerate(B, 1):
        o.append(f'<measure number="{m}">')
        if m > 1 and (m - 1) % every == 0:
            o.append(f'<print new-{"page" if (m - 1) % (every * 6) == 0 else "system"}="yes"/>')
        if m == 1:
            o.append('<attributes><divisions>4</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line><clef-octave-change>-1</clef-octave-change></clef></attributes>')
            o.append(f'<direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>{bpm}</per-minute></metronome></direction-type></direction>')
        if m in chords:
            c = chords[m]
            t = ("m" if c.endswith("m") else "") + (f"  [{escape(parts[m])}]" if m in parts else "")
            o.append(f'<harmony><root><root-step>{c[0]}</root-step></root><kind text="{t}">{"minor" if c.endswith("m") else "major"}</kind></harmony>')
        if all(i["p"] is None for i in items):
            o.append('<note><rest measure="yes"/><duration>16</duration></note></measure>'); continue
        # 한 박 안의 짧은 음표를 꼬리로 묶는다
        for beat in range(4):
            g = [i for i in items if i["p"] is not None and i["d"] < 4 and i["a"] // 4 == beat]
            if len(g) > 1 and all(x["a"] + x["d"] == y["a"] for x, y in zip(g, g[1:])):
                for k, i in enumerate(g):
                    i["beam"] = ["begin" if k == 0 else "end" if k == len(g) - 1 else "continue"]
                    if i["d"] == 1:
                        l, r = k > 0 and g[k - 1]["d"] == 1, k < len(g) - 1 and g[k + 1]["d"] == 1
                        i["beam"].append("continue" if l and r else "end" if l else "begin" if r else "forward hook" if k == 0 else "backward hook")
        for i in items:
            ty, dot = NAME[i["d"]]
            o.append("<note>")
            if i["p"] is None:
                o.append("<rest/>")
            else:
                s = STEP[i["p"] % 12]
                o.append(f'<pitch><step>{s[0]}</step>{"<alter>1</alter>" if len(s) > 1 else ""}<octave>{i["p"] // 12 - 1}</octave></pitch>')
            o.append(f'<duration>{i["d"]}</duration>' + '<tie type="stop"/>' * i["t1"] + '<tie type="start"/>' * i["t0"] + f"<voice>1</voice><type>{ty}</type>" + "<dot/>" * dot)
            for k, b in enumerate(i.get("beam", []), 1):
                o.append(f'<beam number="{k}">{b}</beam>')
            n = '<tied type="stop"/>' * i["t1"] + '<tied type="start"/>' * i["t0"] + "<articulations><breath-mark>comma</breath-mark></articulations>" * bool(i["br"])
            if n:
                o.append(f"<notations>{n}</notations>")
            if i["w"]:
                o.append(f'<lyric number="1"><syllabic>single</syllabic><text>{escape(i["w"])}</text></lyric>')
            o.append("</note>")
        o.append("</measure>")
    return "".join(o) + "</part></score-partwise>"


def render(x, out, title, note):
    import os
    import subprocess
    import tempfile
    import verovio
    v = verovio.toolkit()
    v.setOptions(dict(pageWidth=1500, pageHeight=2080, scale=100, adjustPageHeight=False, breaks="encoded", header="none", footer="none", lyricSize=4.6, spacingSystem=14,
                      pageMarginTop=20, pageMarginBottom=20, pageMarginLeft=50, pageMarginRight=30, svgViewBox=True, justifyVertically=True, lyricTopMinMargin=3.5))
    if not v.loadData(x):
        raise ValueError("악보를 읽지 못함")
    n, h = v.getPageCount(), []
    for p in range(1, n + 1):
        t = f"<h1>{escape(title)}</h1><p>{escape(note)}</p>" if p == 1 else f"<h2>{escape(title)}</h2>"
        h.append(f'<section><header>{t}</header><div>{v.renderToSVG(p)}</div><footer>{p} / {n}</footer></section>')
    css = """@page{size:A4;margin:0} body{margin:0;font-family:'NanumGothic','Noto Sans CJK KR',sans-serif}
    section{width:210mm;height:296.5mm;page-break-after:always;position:relative;overflow:hidden} header{height:24mm;padding-top:9mm;box-sizing:border-box;text-align:center}
    h1{font-size:19pt;margin:0} h2{font-size:11pt;font-weight:400;margin:4mm 0 0} header p{font-size:9pt;margin:1.5mm 0 0} div>svg{width:198mm;height:262mm;margin:0 6mm;display:block}
    svg text{font-family:'NanumGothic','Noto Sans CJK KR',sans-serif!important} footer{position:absolute;bottom:5mm;width:100%;text-align:center;font-size:9pt}"""
    d = tempfile.mkdtemp()
    open(d + "/a.html", "w", encoding="utf-8").write(f"<!DOCTYPE html><meta charset=utf-8><style>{css}</style>" + "".join(h))
    subprocess.run([os.getenv("CHROME", "/opt/pw-browsers/chromium"), "--headless", "--no-sandbox", "--no-pdf-header-footer", f"--print-to-pdf={os.path.abspath(out)}", d + "/a.html"], check=True, capture_output=True, timeout=120)
    return n


def make(mid, out, title, chords={}, parts={}, bpm=92, total=None, note="", lyrics=None):
    m = M.read(mid)
    ns = M.pick(m)["notes"]
    lines = M.convert(mid, lyrics)[0]["lines"]
    words = []
    for l in lines:                                                       # 한 음에 한 글자, 띄어쓰기 앞은 그대로 둔다
        ch = [c for c in l["text"] if "가" <= c <= "힣"]
        last = -1
        for k, n in enumerate(l["notes"]):
            words.append(dict(text="" if n[3] == last else ch[n[3]], end=k == len(l["notes"]) - 1)); last = n[3]
    assert len(words) == len(ns), (len(words), len(ns))
    total = total or -(-ns[-1][1] // 1920)
    return render(xml(bars(ns, words, total), title, chords, parts, bpm), out, title, note)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("midi"); p.add_argument("out"); p.add_argument("--title", default=""); p.add_argument("--chords"); p.add_argument("--parts", default="")
    p.add_argument("--bpm", type=float, default=92); p.add_argument("--bars", type=int); p.add_argument("--note", default=""); p.add_argument("--lyrics")
    a = p.parse_args()
    C = {int(r["마디"]): r["코드"] for r in csv.DictReader(open(a.chords, encoding="utf-8-sig"))} if a.chords else {}
    P = {int(x.split(":")[0]): x.split(":")[1] for x in a.parts.split(",") if x}
    print(make(a.midi, a.out, a.title, C, P, f"{a.bpm:g}", a.bars, a.note, a.lyrics), "쪽")
