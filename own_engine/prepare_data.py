"""밖에서 받은 가창 자료를 우리 형식(소절마다 소리와 악보)으로 바꾼다. 권리 장부에서 막힌 자료는 읽지 않는다.

    python3 prepare_data.py aihub-473 원본폴더 결과폴더 --place kr
    python3 prepare_data.py aihub-465 원본폴더 결과폴더 --place kr

aihub-473: JSON의 notes(start_time, end_time, midi_num, lyric, is_breath ...)를 쓴다.
aihub-465: 같은 이름의 MIDI와 JSON의 LabelText를 쓴다. 글자 수와 음표 수가 맞는 소절만 쓴다.
공개된 항목 표만 보고 만들었다. 실제 파일을 받으면 몇 곡으로 먼저 확인해야 한다.
"""
import argparse
import collections
import glob
import json
import os
import re
import struct

import soundfile as sf

import rights
import score as S

MAXSEC, REST, LEAD = 12., .35, .4
HAN = re.compile("[가-힣]")


def find(o, key):
    """JSON 어디에 있든 key의 값을 찾는다."""
    if isinstance(o, dict):
        if key in o:
            return o[key]
        o = list(o.values())
    if isinstance(o, list):
        for v in o:
            r = find(v, key)
            if r is not None:
                return r


def yes(v):
    return str(v).strip().lower() in ("true", "1", "y", "yes")


def from_473(js):
    """[시작, 끝, 음높이, 글자, 창법]. 글자가 빈 음표는 앞 글자를 끄는 음이다."""
    out = []
    for n in find(js, "notes") or []:
        a, b, c = float(n["start_time"]), float(n["end_time"]), str(n.get("lyric") or "").strip()
        if yes(n.get("is_breath")) and not HAN.search(c):
            continue
        te = "떨림" if yes(n.get("is_vibrt")) else "밀어올림" if yes(n.get("is_bending")) else ""
        ch = HAN.findall(c)
        for i, x in enumerate(ch or [""]):                       # 한 음표에 글자가 여럿이면 똑같이 나눈다
            k = len(ch) or 1
            out.append([a + (b - a) * i / k, a + (b - a) * (i + 1) / k, int(n["midi_num"]), x, te])
    return sorted(out)


def midi(path):
    """MIDI에서 (음표 [시작, 끝, 음높이], 가사 [시각, 글])."""
    d = open(path, "rb").read()
    if d[:4] != b"MThd":
        raise ValueError("MIDI 파일이 아님")
    _, _, div = struct.unpack(">HHH", d[8:14])
    if div & 0x8000:
        raise ValueError("이 MIDI 시간 방식은 읽지 못함")
    ev, i = [], 14
    while i + 8 <= len(d):
        kind, n = d[i:i + 4], struct.unpack(">I", d[i + 4:i + 8])[0]
        j, end, t, st = i + 8, i + 8 + n, 0, 0
        i = end
        if kind != b"MTrk":
            continue

        def var(j):
            v = 0
            while True:
                v = v << 7 | d[j] & 127
                j += 1
                if not d[j - 1] & 128:
                    return v, j
        while j < end:
            q, j = var(j)
            t += q
            if d[j] & 128:
                st = d[j]; j += 1
            if st == 255:
                m = d[j]; n, j = var(j + 1)
                ev.append((t, 0, m, d[j:j + n])); j += n
            elif st in (240, 247):
                n, j = var(j); j += n
            else:
                k = 1 if st >> 4 in (12, 13) else 2
                if st >> 4 in (8, 9):
                    ev.append((t, 1, d[j], d[j + 1] if st >> 4 == 9 else 0))
                j += k
    ev.sort(key=lambda e: (e[0], e[1], e[3] if e[1] else 0))      # 같은 때면 끝나는 음표 먼저
    sec, last, us, on, ns, ly = 0., 0, 500000, {}, [], []
    for t, k, a, b in ev:
        sec += (t - last) * us / 1e6 / div; last = t
        if k == 0 and a == 0x51:
            us = int.from_bytes(b, "big")
        elif k == 0 and a in (1, 5):
            for c in ("utf-8", "cp949"):
                try:
                    ly.append((sec, b.decode(c))); break
                except UnicodeDecodeError:
                    pass
        elif k == 1:
            if a in on:
                ns.append([on.pop(a), sec, a])
            if b:
                on[a] = sec
    return sorted(ns), ly


def from_465(ns, lyr, text):
    """MIDI 가사가 있으면 그것을, 없으면 전사 글을 음표에 차례로 붙인다. 수가 다르면 억지로 맞추지 않는다."""
    ch = {round(t, 3): "".join(HAN.findall(x)) for t, x in lyr if HAN.search(x)}
    if ch:
        return [[a, b, m, ch.get(round(a, 3), ""), ""] for a, b, m in ns]
    s = HAN.findall(text or "")
    if len(s) != len(ns):
        raise ValueError(f"글자 {len(s)}개와 음표 {len(ns)}개가 다름")
    return [[a, b, m, c, ""] for (a, b, m), c in zip(ns, s)]


def phrases(ns):
    """쉼에서 소절로 나눈다. 너무 길면 가장 긴 쉼에서 더 나눈다."""
    for a, b in zip(ns, ns[1:]):
        a[1] = min(a[1], b[0])                                   # 겹치는 음표는 다음 음표 앞에서 끝낸다
    ns = [n for n in ns if n[1] - n[0] >= .06]
    out, cur = [], []
    for n in ns:
        if cur and n[3] and n[0] - cur[-1][1] >= REST:
            out.append(cur); cur = []
        cur.append(n)
    out.append(cur)
    done = []
    while out:
        p = out.pop(0)
        if p and p[-1][1] - p[0][0] > MAXSEC:
            at = [i for i in range(1, len(p)) if p[i][3]]
            if at:
                i = max(at, key=lambda i: (p[i][0] - p[i - 1][1], -abs(i - len(p) / 2)))
                out[:0] = [p[:i], p[i:]]
                continue
        if p and p[0][3] and p[-1][1] - p[0][0] <= MAXSEC:
            done.append(p)
    return done


def to_score(p, t0):
    k, notes, text = -1, [], ""
    for a, b, m, c, te in p:
        if c:
            k += 1; text += c
        notes.append([round(a - t0, 4), round(b - a, 4), m, k, te])
    return {"lines": [{"text": text, "notes": notes}]}


def singer(kind, name, js):
    v = find(js, "SpeakerName") if kind == "aihub-465" else None
    m = re.search(r"[sS]\d{2,}", name)
    return str(v or (m.group(0).upper() if m else "")) or None


def convert(kind, src, out, place, book=None, log=print):
    rights.train_ok([kind], place, book)
    os.makedirs(out, exist_ok=True)
    wavs = {os.path.splitext(os.path.basename(f))[0]: f for f in glob.glob(os.path.join(src, "**", "*.wav"), recursive=True)}
    mids = {os.path.splitext(os.path.basename(f))[0]: f for f in glob.glob(os.path.join(src, "**", "*.mid*"), recursive=True)}
    rows, skip = [], collections.Counter()
    for f in sorted(glob.glob(os.path.join(src, "**", "*.json"), recursive=True)):
        n = os.path.splitext(os.path.basename(f))[0]
        try:
            js = json.load(open(f, encoding="utf-8-sig"))
            if n not in wavs:
                raise ValueError("소리 파일이 없음")
            who = singer(kind, n, js)
            if not who:
                raise ValueError("누가 불렀는지 알 수 없음")
            if kind == "aihub-473":
                ns = from_473(js)
            elif n in mids:
                ns = from_465(*midi(mids[n]), find(js, "LabelText"))
            else:
                raise ValueError("MIDI가 없음")
            x, sr = sf.read(wavs[n], dtype="float32", always_2d=True)
            x = x.mean(1)
            end = 0.
            for i, p in enumerate(phrases(ns)):
                a, b = max(end, p[0][0] - LEAD, 0), min(len(x) / sr, p[-1][1] + .3)
                end = p[-1][1]
                sc = to_score(p, a)
                if S.check(sc) or b < p[-1][1]:
                    skip["악보가 규칙에 맞지 않는 소절"] += 1
                    continue
                m = f"{n}_{i:03d}"
                sf.write(os.path.join(out, m + ".flac"), x[int(a * sr):int(b * sr)], sr, subtype="PCM_24")
                json.dump(sc, open(os.path.join(out, m + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
                rows.append(dict(wav=m + ".flac", score=m + ".json", singer=who, rights=kind))
        except (ValueError, KeyError, TypeError, IndexError, json.JSONDecodeError) as e:
            skip[re.sub(r"\d+", "N", str(e))] += 1
    json.dump(rows, open(os.path.join(out, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    log(f"소절 {len(rows)}개, 가수 {len({r['singer'] for r in rows})}명")
    for k, v in skip.most_common():
        log(f"뺀 것 {v}개: {k}")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["aihub-465", "aihub-473"]); p.add_argument("src"); p.add_argument("out")
    p.add_argument("--place", required=True, choices=list(rights.PLACES))
    a = p.parse_args()
    convert(a.kind, a.src, a.out, a.place)
