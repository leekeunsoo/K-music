"""K-LYRIC: 한국어 노래 가사를 실제로 소리 나는 음소로 바꾸고, 쉬어도 되는 자리를 찾는다.

    python3 k_lyric.py "잘 있나요 잘 있나요"

표준 라이브러리만 쓴다. 원문 글자(char)와 소리(onset, nucleus, coda)를 따로 담으며, 원문의 한 글자는 항상 한 음절로 남는다.
적용하는 규칙: 받침 대표음, 겹받침, 연음, 구개음화, ㅎ 탈락과 거센소리, 된소리, 비음화, 유음화, '의' 발음.
글자만으로 알 수 없는 사잇소리 된소리(봄바람[봄빠람] 등)는 EXC 사전에 있는 말만 바꾼다.
"""
import json
import re
import sys

CHO = list("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
JUNG = list("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
JONG = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")
SPLIT = {"ㄳ": "ㄱㅅ", "ㄵ": "ㄴㅈ", "ㄶ": "ㄴㅎ", "ㄺ": "ㄹㄱ", "ㄻ": "ㄹㅁ", "ㄼ": "ㄹㅂ", "ㄽ": "ㄹㅅ",
         "ㄾ": "ㄹㅌ", "ㄿ": "ㄹㅍ", "ㅀ": "ㄹㅎ", "ㅄ": "ㅂㅅ"}
TENSE = dict(zip("ㄱㄷㅂㅅㅈ", "ㄲㄸㅃㅆㅉ"))
ASP = dict(zip("ㄱㄷㅂㅈ", "ㅋㅌㅍㅊ"))
NASAL = {"ㄱ": "ㅇ", "ㄷ": "ㄴ", "ㅂ": "ㅁ"}
REP = {**dict.fromkeys("ㄲㅋ", "ㄱ"), **dict.fromkeys("ㅅㅆㅈㅊㅌㅎ", "ㄷ"), "ㅍ": "ㅂ"}
CLUSTER_REP = {"ㄳ": "ㄱ", "ㄵ": "ㄴ", "ㄶ": "ㄴ", "ㄺ": "ㄱ", "ㄻ": "ㅁ", "ㄼ": "ㄹ", "ㄽ": "ㄹ", "ㄾ": "ㄹ",
               "ㄿ": "ㅂ", "ㅀ": "ㄹ", "ㅄ": "ㅂ"}
DEPAL = {"ㅑ": "ㅏ", "ㅕ": "ㅓ", "ㅛ": "ㅗ", "ㅠ": "ㅜ", "ㅖ": "ㅔ"}

# 사잇소리로 된소리가 나는 합성어: (낱말, 된소리가 되는 글자 위치)
EXC = [("창가", 1), ("봄바람", 1), ("불빛", 1), ("땀방울", 1), ("거울속", 2), ("발자국", 1), ("손길", 1), ("산길", 1),
       ("물가", 1), ("강가", 1), ("길가", 1), ("글자", 1), ("손가락", 1), ("술잔", 1), ("봄비", 1), ("달빛", 1),
       ("별빛", 1), ("눈빛", 1), ("꿈결", 1), ("물결", 1), ("바람결", 2), ("등불", 1), ("강바람", 1), ("산바람", 1),
       ("마음속", 2), ("꿈속", 1), ("가슴속", 2), ("찻잔", 1), ("빈속", 1)]
# ㄴ 소리가 덧나는 말: 보이는 대로 적은 발음
ADD_N = {"꽃잎": "꼰닙", "나뭇잎": "나문닙", "깻잎": "깬닙", "솔잎": "솔립", "한여름": "한녀름", "맛있": "마싣", "멋있": "머싣"}

ADJ_EUN = set("좋붙늦남젊낡깊많작높짧같넓밝맑검붉굳깎닮앉")
VERB_NEUN = set("지가닿웃앉리담뜨걷오하우부르웃잠않있없는")
DET = {"그", "저", "이", "내", "네", "참", "잘", "또", "더", "안", "못", "다", "꼭", "한", "두", "세", "몇", "첫", "나의",
       "우리", "새", "온", "그대", "당신", "크게", "누구"}
NOUN_N = {"당신", "사진", "번", "만", "손", "문", "눈", "산", "반"}
AUX = tuple("가오와왔갔보봐봅주줘줬두둔놓내냈버싶있")
JOSA = sorted(["에게", "에서", "으로", "까지", "부터", "처럼", "마다", "이나", "라도", "이", "가", "을", "를", "은", "는", "에",
               "의", "로", "와", "과", "도", "만", "엔", "랑"], key=len, reverse=True)


def split(c):
    n = ord(c) - 0xAC00
    return [CHO[n // 588], JUNG[n % 588 // 28], JONG[n % 28]]


def join(o, v, k):
    return chr(0xAC00 + CHO.index(o) * 588 + JUNG.index(v) * 28 + JONG.index(k))


def words(line):
    w = [re.sub(r"[^가-힣]", "", x) for x in line.split()]
    return [x for x in w if x]


def rep(k):
    return CLUSTER_REP.get(k) or REP.get(k, k)


def gap(a, b):
    """두 어절 사이에서 쉬는 것이 얼마나 어색한가. 0 쉬어도 됨, 1 되도록 잇기, 2 거의 잇기, 3 끊으면 안 됨."""
    if a == b:
        return 0
    last = split(a[-1])
    if a in ("괜찮아", "엄마", "여보"):
        return 0
    if a in DET:
        return 3
    if a[-1] == "고" and b[0] == "싶":
        return 3
    if last[1] in "ㅏㅓㅕㅐㅘㅝ" and not last[2] and b[0] in AUX and len(a) > 1 and a[-1] not in "가다":
        return 3
    if re.search(r"(면|고|[아어여해써]도|네|네요|요|죠|다|니까|아서|어서|지만|려고|었지|았지|까)$", a):
        return 0
    if last[2] == "ㄴ" and a not in NOUN_N:
        if a[-1] == "는":
            return 3 if len(a) > 1 and a[-2] in VERB_NEUN else 1
        if a[-1] == "은":
            return 3 if len(a) > 1 and a[-2] in ADJ_EUN else 1
        if a[-1] not in "엔란":
            return 3
    if a[-1] == "던" or last[2] == "ㄹ" and a[-1] not in "을를늘말줄날길울":
        return 3
    if re.search(r"(이|가|은|는|엔|까지|마다)$", a):
        return 1
    return 2


def pronounce(line, link=True):
    """한 줄을 음절 목록으로. link=False면 띄어 쓴 어절 사이의 소리 변화를 적용하지 않는다."""
    ws = words(line)
    S = []
    for wi, w in enumerate(ws):
        for i, c in enumerate(w):
            S.append(dict(char=c, word=wi, first=i == 0, last=i == len(w) - 1, p=split(c), rules=[]))
    text = "".join(ws)
    for w, i in EXC:
        for m in re.finditer(w, text):
            s = S[m.start() + i]
            if s["p"][0] in TENSE:
                s["p"][0] = TENSE[s["p"][0]]
                s["rules"].append("사잇소리 된소리")
    for w, r in ADD_N.items():
        for m in re.finditer(w, text):
            for i, c in enumerate(r):
                S[m.start() + i]["p"] = split(c)
                S[m.start() + i]["rules"].append("예외 발음")
    # 관형형 -ㄹ 뒤 된소리(갈게요, 할 수)
    for a, b in zip(S, S[1:]):
        if a["p"][2] == "ㄹ" and (b["char"] == "게" and not b["first"] or b["char"] in "수것거" and b["first"] and b["last"]):
            b["p"][0] = TENSE.get(b["p"][0], b["p"][0])
            b["rules"].append("된소리")
    # '의'
    for s in S:
        if s["p"][1] == "ㅢ":
            if s["p"][0] != "ㅇ":
                s["p"][1] = "ㅣ"
            elif s["last"] and not s["first"]:
                s["p"][1] = "ㅔ"
            elif not s["first"]:
                s["p"][1] = "ㅣ"
            else:
                continue
            s["rules"].append("의 발음")
    for i, s in enumerate(S):
        n = S[i + 1] if i + 1 < len(S) else None
        k = s["p"][2]
        if n is not None and not s["last"] or n is not None and link:
            same = not s["last"]
            if not same:
                k = rep(k)       # 다른 낱말로 넘어갈 때는 대표음으로 바꾼 뒤에 잇는다
            o, v = n["p"][0], n["p"][1]
            if o == "ㅇ" and k and k != "ㅇ":
                a, b = SPLIT.get(k, ("", k)) if k in SPLIT else ("", k)
                if b == "ㅎ":
                    b = a
                    a = ""
                    s["rules"].append("ㅎ 탈락")
                if b in "ㄷㅌ" and b and v == "ㅣ" and same:
                    b = "ㅈ" if b == "ㄷ" else "ㅊ"
                    s["rules"].append("구개음화")
                if a and b == "ㅅ":
                    b = "ㅆ"
                if b:
                    n["p"][0] = b
                    n["rules"].append("연음")
                s["p"][2] = a
                continue
            a, b = SPLIT[k] if k in SPLIT else ("", k)
            if b == "ㅎ" and o in ASP:
                n["p"][0] = ASP[o]
                s["p"][2] = a
                n["rules"].append("거센소리")
                continue
            if b == "ㅎ" and o == "ㅅ":
                n["p"][0] = "ㅆ"
                s["p"][2] = a
                n["rules"].append("된소리")
                continue
            if b == "ㅎ" and o == "ㄴ":
                s["p"][2] = k = a or "ㄴ"
            elif o == "ㅎ" and rep(k) in ("ㄱ", "ㄷ", "ㅂ") or o == "ㅎ" and b == "ㅈ":
                b = b if b in ASP else rep(k)
                n["p"][0] = "ㅊ" if b == "ㄷ" and v == "ㅣ" and same else ASP[b]
                s["p"][2] = a
                n["rules"].append("거센소리")
                continue
            if b == "ㅂ" and a == "ㄹ" and o == "ㅎ" and same:
                n["p"][0], s["p"][2] = "ㅍ", "ㄹ"
                n["rules"].append("거센소리")
                continue
            r = rep(k)
            if k == "ㄺ" and o == "ㄱ" and same:
                r = "ㄹ"            # 읽고[일꼬], 맑게[말께]
            if (r in ("ㄱ", "ㄷ", "ㅂ") or a and b in "ㅈㅅㅌㅂ") and o in TENSE:
                n["p"][0] = TENSE[o]
                n["rules"].append("된소리")
            if r in NASAL and o in "ㄴㅁ":
                r = NASAL[r]
                s["rules"].append("비음화")
            elif o == "ㄹ" and r in "ㅁㅇㄱㄷㅂ" and r and same:
                n["p"][0] = "ㄴ"
                r = NASAL.get(r, r)
                n["rules"].append("비음화")
            elif same and (r == "ㄴ" and o == "ㄹ" or r == "ㄹ" and o == "ㄴ"):
                r = "ㄹ"
                n["p"][0] = "ㄹ"
                n["rules"].append("유음화")
            s["p"][2] = r
            # 빨랫줄처럼 사이시옷 뒤가 된소리면 받침을 끌지 않는 발음을 쓴다(표준 발음 [빨래쭐])
            if s["char"] == "랫" and n["p"][0] in "ㅉㄲㅃㅆㄸ":
                s["p"][2] = ""
        else:
            s["p"][2] = rep(k)
    out = []
    for s in S:
        o, v, k = s["p"]
        if o in "ㅈㅉㅊ" and v in DEPAL:
            v = DEPAL[v]
        out.append(dict(char=s["char"], sound=join(o, v, k), onset="" if o == "ㅇ" else o, nucleus=v, coda=k, word=s["word"],
                        word_first=s["first"], word_last=s["last"], rules=sorted(set(s["rules"]))))
    # 조사 표시: 어절 끝의 조사
    for wi, w in enumerate(ws):
        j = next((x for x in JOSA if w.endswith(x) and len(w) > len(x)), "")
        for q in [x for x in out if x["word"] == wi][len(w) - len(j):] if j else []:
            q["particle"] = True
    return dict(text=line, words=ws, syllables=out, gaps=[gap(a, b) for a, b in zip(ws, ws[1:])],
                sound=" ".join("".join(x["sound"] for x in out if x["word"] == i) for i in range(len(ws))))


def compare(line, heard):
    """받아쓴 글과 가사를 견줘 빠진 글자, 되풀이된 글자, 다르게 들린 글자를 찾는다(둘 다 소리로 바꿔 비교)."""
    import difflib
    a = [x["sound"] for x in pronounce(line)["syllables"]]
    b = [x["sound"] for x in pronounce(heard)["syllables"]]
    r = dict(missing=[], extra=[], wrong=[])
    for op, i, j, k, l in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "delete":
            r["missing"].append("".join(a[i:j]))
        elif op == "insert":
            r["extra"].append("".join(b[k:l]))
        elif op == "replace":
            r["wrong"].append(("".join(a[i:j]), "".join(b[k:l])))
    return r


if __name__ == "__main__":
    for t in sys.argv[1:]:
        print(json.dumps(pronounce(t), ensure_ascii=False, indent=1))
