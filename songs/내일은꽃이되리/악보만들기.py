"""「내일은 꽃이 되리」: Vocal92-2.mid의 가락을 Flash 악보(ABC)로 옮기고 부르기 설정을 만든다. 저장소 맨 위에서 실행한다(mido 필요).

가락(음높이, 시작 자리, 순서)과 코드, 가사는 바꾸지 않는다. MIDI의 5.8 같은 길이만 32분음표로 반올림한다.
전주와 빈 마디의 기타 가락, 끝맺음 세 마디(84~86)만 새로 붙였다. Flash 악보는 남자 노래를 한 옥타브 위에 적는다.
"""
import copy, json, re, sys
import mido
sys.path.insert(0, "kvocal")
import excerpt as X
import k_score as K

D, BPM, BARS, CUT_BAR = "songs/내일은꽃이되리/", 92, 86, 32
CH = ("C G Am F F G Em Dm F G Em Am F Dm G G C F G Am F G Em Am F Dm G C C F G G "
      "C G Am F F G Em Dm F G Em Am F Dm G G C F G Am F G Em Am F Dm G C C F G G "
      "Am Dm G Em F Dm G G C F G Am F Dm G G F C C C C C").split()
SEC = {0: "intro", 4: "verse", 11: "pre-chorus", 16: "chorus", 32: "verse", 42: "pre-chorus", 48: "chorus", 56: "bridge", 64: "chorus", 80: "outro"}
FILL = {0: "G4G4c8c4e12", 1: "d12B4G16", 2: "c8B4A4e16", 3: "c16A4z12", 15: "z8G4B4d4e4f8", 31: "d8e4d4B8z8", 47: "z8G4B4d4e4f8", 83: "e8d4c4G16", 84: "c32"}

T = 0
notes, text = [], ""
on, ly = {}, ""
for e in mido.MidiFile(D + "Vocal92-2.mid", charset="utf-8").tracks[0]:
    T += e.time
    if e.type == "lyrics":
        ly = e.text
    elif e.type == "note_on" and e.velocity:
        on[e.note] = T
        text += ly
    elif e.type in ("note_on", "note_off") and e.note in on:
        s = on.pop(e.note)
        assert s % 60 == 0
        notes.append([s // 60, round((T - s) / 60), e.note + 12])
assert all(a[0] + a[1] <= b[0] for a, b in zip(notes, notes[1:]))

lyr = open(D + "가사.txt").read().strip()
assert "".join(re.findall("[가-힣]", "\n".join(K.lyric_lines(lyr)))) == text, "가사가 악보와 다르다"
s = f'X:1\nT:\nM:4/4\nL:1/32\nQ:1/4={BPM}\nV: Vocal clef=treble name="Vocal Melody" snm="Vocal"\nV: Ins clef=treble name="Ins Melody" snm="Inst."\nK:C\n'
edge = sorted(SEC) + [BARS]
for a, b in zip(edge, edge[1:]):
    s += f"% {SEC[a]}\n"
    for i in range(a, b, 4):
        r = range(i, min(i + 4, b))
        s += "V: Vocal\n" + "|".join(f'"{CH[k]}"z32' for k in r) + "|\nV: Ins\n" + "|".join(FILL.get(k, "Z") for k in r) + "|\n"
full = K.write(s, notes)
P = K.parse(full)
assert P["notes"] == notes and P["bars"] == BARS == len(CH) and [c for _, c in P["chords"]] == CH
short = X.cut(full, 0, CUT_BAR)
assert full.startswith(short.rstrip("\n").rstrip("|")[:-60]), "앞부분이 같아야 이어 부를 수 있다"
slyr = X.lyrics(lyr, 4)
assert len(K.parse(short)["notes"]) == len(re.findall("[가-힣]", "\n".join(K.lyric_lines(slyr))))
S = 60 / BPM * 4
n1 = K.parse(short)["notes"]
cut = round((sum(n1[-1][:2]) / 32 + CUT_BAR) / 2 * S, 1)
assert sum(n1[-1][:2]) / 32 * S + .5 < cut < CUT_BAR * S - .5

base = json.load(open("flash_engine/jobs/합격_그대에게닿는날_66초.json"))[0]["job"]
old = "Following the first chorus is a melodic lead guitar break featuring tasteful bends and vibrato."
assert old in base["plan_caption"]
plan = base["plan_caption"].replace(old, "Melodic lead guitar fills with tasteful bends and vibrato answer the vocal between sections.")
def job(**k):
    j = copy.deepcopy(base)
    j.update(plan_caption=plan, **k)
    return j
sd, fd = round(CUT_BAR * S), round(BARS * S)
out = dict(cut=cut,
    short=[dict(name=f"A{i+1}_후렴까지", job=job(lyrics=slyr, duration=sd, seed=9200 + i, score=short)) for i in range(4)],
    long=[job(lyrics=lyr, duration=fd, seed=9300 + i, score=full) for i in range(4)], own=[])
for i in range(2):                                  # 비교: 가락을 엔진이 짓는다
    j = job(lyrics=slyr, duration=sd, seed=9400 + i, abc=True, bpm=BPM)
    del j["score"], j["score_semitones"]
    out["own"].append(dict(name=f"B{i+1}_엔진가락", job=j))
for k in (2, 3):                                    # 3, 4번은 두 반음 높게(라장조). 합격곡의 후렴 중간음 59.5에 맞춘다
    out["short"][k]["job"]["score_semitones"] = out["long"][k]["score_semitones"] = 2
    out["short"][k]["name"] = f"A{k+1}_후렴까지_두반음위"
json.dump(out, open("flash_engine/jobs/내일은꽃이되리_2026-12-31.json", "w"), ensure_ascii=False, indent=1)
def med(q):
    a = sorted(sum([[n[2] - 12] * n[1] for n in q], [])); return a[len(a) // 2]
f = lambda a, b: [n for n in notes if a * 32 <= n[0] < b * 32]
for k, a, b in (("1절", 4, 11), ("후렴1", 16, 32), ("2절", 32, 42), ("후렴2", 48, 56), ("브리지", 56, 64), ("마지막", 64, 80)):
    print(k, "중간음", med(f(a, b)), "최고", max(n[2] - 12 for n in f(a, b)))
print("짧은", sd, "완곡", fd, "이을 곳", cut)
print(full)
