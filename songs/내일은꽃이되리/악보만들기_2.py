"""「내일은 꽃이 되리」 새 가락(2차). 1차(지피티 가락)가 "책 읽는 수준"이라는 평을 받아 새로 썼다. 가사는 그대로다.

합격한 「그대에게 닿는 날」의 성질만 따른다(가락은 베끼지 않는다): 옆 음으로 이어지는 움직임, 짧고 긴 길이의 대비,
첫 박을 피한 들어감과 넉넉한 숨, 절보다 한 옥타브 가까이 높은 후렴. 저장소 맨 위에서 실행한다.
"""
import copy, json, re, sys
sys.path.insert(0, "kvocal")
import excerpt as X
import k_score as K
D, BPM = "songs/내일은꽃이되리/", 92
PICK = '"G"d8z16G4c4'
HOOK = ['"C"e16z8c4d4', '"F"f12e4d4c6A6']
C2 = ['"G"z8B4c4d4d4e4d4', '"Am"c4d4c16z8']
C3 = ['"F"z8A4c6c2d4e4d4', '"Em"d4e16z12']
C4 = ['"Dm"z4d4f6e4f8d6', '"G"e4d12z8G4c4']
C6 = ['"G"z8B4c4d4d4e4d4', '"Am"c4d4c16z8']
C78 = ['"F"z8A4c8c4d4e4', '"Em"f4e20z8', '"Dm"z8d4e4f10e6', '"G"d4e8d8B12']
S = [
 ("intro", ['"C"z32', '"F"z32', '"Am"z32', '"G"z32'], ["e16z4c4d4e4", "f12e4d4c4A8", "c12B4A4c4e8", "d24z8"]),
 ("verse", ['"C"z8E4F2G6E4D4E4', '"Am"C4E12z16', '"F"z8A4A2G4F6E4D4', '"G"E4D16z12',
            '"C"z8E2G6A4G4E4D4', '"Am"E4C14z14', '"Dm"z8D2F4A6G4F4E4', '"G"E2D18z12'], None),
 ("pre-chorus", ['"Am"z8A4B2c4c6B4A4', '"Em"B4G4B12z12', '"F"z8A2c6d4c4A4c4', '"G"d4d28-', PICK], None),
 ("chorus", HOOK + C2 + C3 + C4 + HOOK + C6 + C78, None),
 ("interlude", ['"C"c24z8', '"G"z32'], ["Z", "d8e4d4B8G8"]),
 ("verse", ['"C"z8E4F4G4E4D4E4', '"Am"C4E12z16', '"F"z8A4A2G6F4E4D4', '"G"E4D16z12',
            '"C"z8E2G6A4G4E4D4', '"Am"E4C14z14', '"Dm"z8D4F4A4G4F4E4', '"G"E2D18z12'], None),
 ("pre-chorus", ['"Am"z8A2B2c8c4B4A4', '"Em"B6B14z12', '"F"z8A4c4c2d6c4A4', '"G"c4d4d24-', PICK], None),
 ("chorus", HOOK + C2 + C3 + ['"Dm"z8d4f12e8', '"G"e8d8B16'], None),
 ("interlude", ['"C"c24z8', '"F"z32', '"Am"z32', '"G"z32'], ["z24c4d4", "f12e4d4c4A8", "c12d4e4c4A8", "d16B8G8"]),
 ("bridge", ['"Am"z8A2c6B4A4c4d4', '"Em"B4B16z12', '"F"z8A2c4d6c4A4c4', '"C"c4d4c16z8',
             '"Am"z8A2c4e6d4c4d4', '"Em"e6e14z12', '"F"z8c2d4e4f6e4d4', '"G"e4e4d24-', PICK], None),
 ("chorus", HOOK + ['"G"z8B4c2d6d4e4d4', '"Am"c2d4d4c14z8'] + C3 + C4 + HOOK + C6 + C78, None),
 ("interlude", ['"C"c24z8'], None),
 ("outro", ['"F"z8A4c8c4d8', '"G"d4e8d16z4', '"F"z8A2c6d4c4e8', '"G"d12B20', '"C"c32-', '"C"c16z16', '"C"z32'],
  ["Z", "Z", "Z", "Z", "z8e4d4c4d4e8", "c32", "Z"]),
]
abc = f'X:1\nT:\nM:4/4\nL:1/32\nQ:1/4={BPM}\nV: Vocal clef=treble name="Vocal Melody" snm="Vocal"\nV: Ins clef=treble name="Ins Melody" snm="Inst."\nK:C\n'
n = 0; at = []
for name, bars, ins in S:
    ins = ins or ["Z"] * len(bars); assert len(ins) == len(bars)
    at.append((name, n)); n += len(bars)
    abc += f"% {name}\n"
    for i in range(0, len(bars), 4):
        abc += "V: Vocal\n" + "|".join(bars[i:i + 4]) + "|\nV: Ins\n" + "|".join(ins[i:i + 4]) + "|\n"
lyr = open(D + "가사.txt").read().strip()
for a in ("[Verse 2", "[Bridge"):
    lyr = lyr.replace(a, "[Instrumental - Electric Guitar Melody, Full Band]\n\n" + a)
P = K.parse(abc); assert P["bars"] == n
def lens(b):
    return sum(int(m.group(5) or 1) for m in K.TOK.finditer(b) if m.group(1) is None)
assert all(lens(b) == 32 for _, bs, ins in S for b in bs + [x for x in ins or [] if x != "Z"])
syl = "".join(re.findall("[가-힣]", "\n".join(K.lyric_lines(lyr))))
assert len(P["notes"]) == len(syl) == 320, (len(P["notes"]), len(syl))
T = 60 / BPM / 8; i = 0
for l in K.lyric_lines(lyr):
    c = re.findall("[가-힣]", l); x = P["notes"][i:i + len(c)]; i += len(c)
    nx = P["notes"][i][0] if i < 320 else n * 32
    print(f"{x[0][0]*T:6.1f}초", l, "|", " ".join(f"{a}{q[1]}" for a, q in zip(c, x)), "| 숨 %.2f" % ((nx - x[-1][0] - x[-1][1]) * T),
          [a for a, q in zip(c, x) if q[1] <= 2 and (ord(a) - 0xAC00) % 28], [c[k] for k in range(len(x) - 1) if x[k][0] + x[k][1] != x[k + 1][0]])
cb = at[4][1] + 2                                   # 1절 후렴과 이어지는 간주까지
short = X.cut(abc, 0, cb)
base = json.load(open("flash_engine/jobs/내일은꽃이되리_2026-12-31.json"))
b = json.load(open("flash_engine/jobs/합격_그대에게닿는날_66초.json"))[0]["job"]
def job(**k):
    j = copy.deepcopy(b); j.update(k); return j     # 목소리와 편곡 설명은 합격곡 문구 그대로
slyr = X.lyrics(lyr, 4)
assert len(K.parse(short)["notes"]) == len(re.findall("[가-힣]", "\n".join(K.lyric_lines(slyr))))
sd, fd = round(cb * 32 * T), round(n * 32 * T)
end = K.parse(short)["notes"][-1]; cut = round((end[0] + end[1]) * T + .8, 1); assert cut < sd - .5
json.dump(dict(cut=cut, short=[dict(name=f"C{k+1}_후렴까지", job=job(lyrics=slyr, duration=sd, seed=9500 + k, score=short)) for k in range(6)],
    long=[job(lyrics=lyr, duration=fd, seed=9600 + k, score=abc) for k in range(6)], own=[]), open("flash_engine/jobs/내일은꽃이되리_새가락_2026-12-31.json", "w"), ensure_ascii=False, indent=1)
print("마디", n, "완곡", fd, "짧은", sd, "이을 곳", cut)
