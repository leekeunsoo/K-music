"""노래 앞부분(전주 끝, 1절, 후렴)만 떼어 짧은 비교 시험용 악보와 가사를 만든다."""
import re

import k_score as K


def cut(abc, first, last):
    """마디 first(0부터)부터 last 앞까지 남긴 악보. 조와 빠르기, 반주 줄은 그대로다."""
    head, body = abc.split("K:", 1)
    lines = body.split("\n")
    out, at, voice = [], {"Vocal": 0, "Ins": 0}, None
    for l in lines[1:]:
        if l.startswith("%") or not l.strip():
            out.append(l)
            continue
        if l.startswith("V:"):
            voice = l[2:].split()[0]
            continue
        keep = []
        for b in l.strip().rstrip("|").split("|"):
            m = re.fullmatch(r"\s*Z(\d*)\s*", b)
            for _ in range(int(m.group(1) or 1) if m else 1):
                if first <= at[voice] < last:
                    keep.append("Z" if m else b)
                at[voice] += 1
        if keep:
            out += [f"V: {voice}", "|".join(keep) + "|"]
    text, final = [], []
    for l in out:                                                  # 마디가 하나도 남지 않은 부분 이름은 뺀다
        if l.startswith("%"):
            text = [l]
        elif l.strip():
            final += text + [l]
            text = []
    final[-1] = re.sub(r"-\|$", "|", final[-1])
    return head + "K:" + lines[0] + "\n" + "\n".join(final) + "\n"


def lyrics(text, parts):
    """[부분] 묶음 가운데 앞에서 parts개만 남긴다."""
    return "\n\n".join(b.strip() for b in re.split(r"\n(?=\[)", text.strip())[:parts])


def check(abc, text):
    n = len(K.parse(abc)["notes"])
    k = sum(len(re.findall("[가-힣]", l)) for l in K.lyric_lines(text))
    return n, k
