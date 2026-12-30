"""노래 한 곡을 다른 엔진이 받는 악보로 내보낸다: K-BAND(반주), K-SINGER(가창), MIDI, 사람이 읽는 ABC 악보."""
import json
import re

from . import harmony as H, parts as PT

NAME = "C C# D D# E F F# G G# A A# B".split()
ENERGY = {"trot": {"전주": .87, "절": [.38, .55], "올림": [.62, .84], "후렴": 1.0, "간주": .84, "다리": [.45, .8], "맺음": [.9, .84]},
          "ballad": {"전주": [.4, .5], "절": [.42, .62], "올림": [.68, .9], "후렴": 1.0, "간주": [.8, .9], "다리": [.6, .92], "맺음": [.66, .5]}}
TRACK = {"trot": {"theme": ["accordion", "flute"], "fill": ["accordion"], "strings": ["violins", "violins2"], "horns": []},
         "ballad": {"theme": ["piano_lead"], "fill": ["flute"], "strings": ["violins", "violins2"], "cello": ["cello"], "horns": ["horns"]}}


def note(p):
    return f"{NAME[p % 12]}{p // 12 - 1}"


def bars(notes, n, up, bend=False):
    """[(틱, 길이, 음)]을 마디로 끊은 글자 악보로. 마디를 넘는 음은 마디 끝에서 자른다. bend면 내려가기 앞의 긴 음을 꺾는다(~)."""
    out, k, notes = [], 0, sorted(notes)
    num = lambda t: f"{t / 4:g}"
    for b in range(n):
        t, end, row = b * 16, b * 16 + 16, []
        while k < len(notes) and notes[k][0] < end:
            a, d, p = notes[k]
            k += 1
            if a < t:
                continue
            lim = notes[k][0] if k < len(notes) else end
            d = min(d, end - a, max(1, lim - a))
            if a > t:
                row.append(f"r/{num(a - t)}")
            falls = bend and d >= 4 and k < len(notes) and 0 < p - notes[k][2] <= 4
            row.append(f"{note(p + up)}/{num(d)}{'~' if falls else ''}")
            t = a + d
        if t < end:
            row.append(f"r/{num(end - t)}")
        out.append(" ".join(row))
    return " | ".join(out)


def chord_row(s, tune, up):
    flat = H.flat_key((tune.key + up) % 12, tune.mode)
    rows = []
    for b in s.chords:                                       # 한 마디를 고르게 나눠 적으므로, 길이가 다르면 같은 화음을 되풀이해 적는다
        unit = min(w for _, w, _ in b)
        rows.append(" ".join(c.name(flat, up) for _, w, c in b for _ in range(w // unit)))
    return " | ".join(rows)


def band(tune):
    """K-BAND 악보. 되풀이되는 부분은 이름 뒤에 번호가 붙고, 엔진은 번호를 뗀 이름(kind)으로 편성을 고른다."""
    parts, secs, lines = PT.build(tune), [], []
    many = {}
    for s in tune.secs:
        e = ENERGY[tune.style][s.kind]
        many[s.kind] = many.get(s.kind, 0) + 1
        if s.kind == "절" and many["절"] > 1:                 # 뒤로 갈수록 조금씩 두텁게
            e = [round(x + .1, 2) for x in e]
        secs.append(dict(name=s.name, kind=s.kind, energy=e, chords=chord_row(s, tune, s.up),
                         key=NAME[(tune.key + s.up) % 12]))
        for role, notes in parts[s.name].items():
            tr = list(TRACK[tune.style].get(role, []))
            if role == "strings":
                if s.kind == "절" and many["절"] == 1 or s.kind == "전주" and tune.style == "trot":
                    notes = [x for x in notes if x[0] >= s.bars * 8]
                if s.kind == "후렴":
                    tr.append("glock")
            if role == "horns" and s.kind != "후렴" or role == "cello" and s.kind == "전주" or not notes:
                continue
            if role == "theme" and s.kind == "간주" and tune.style == "ballad":
                tr = ["violins", "violins2"]
            if role == "strings" and "violins" in tr and s.kind == "간주" and tune.style == "ballad":
                continue
            if role == "fill" and s.kind in ("후렴", "올림"):
                tr = ["accordion", "flute"] if tune.style == "trot" else ["piano_lead", "flute"]
            if tr:
                vel = {"theme": 100, "fill": 88, "strings": 100 if s.kind == "후렴" else 80, "cello": 86, "horns": 94}[role]
                lines.append(dict(tracks=tr, section=s.name, vel=vel, notes=bars(notes, s.bars, s.up, "accordion" in tr)))
    last = tune.secs[-1].up
    flat = H.flat_key((tune.key + last) % 12, tune.mode)
    secs.append(dict(name="끝", kind="끝", energy=.9, chords=H.Chord("1" if tune.mode == "major" else "1m", tune.key + last).name(flat),
                     key=NAME[(tune.key + last) % 12]))
    return dict(title=tune.title, style=tune.style, bpm=tune.bpm, key=NAME[tune.key], mode=tune.mode, seed=tune.seed,
                sections=secs, lines=lines,
                vocal=[[t / 4, d / 4, p, ch, tech] for t, d, p, ch, _, _, tech in tune.notes()])   # 박 단위. 반주가 비켜 줄 자리


def singer(tune):
    """K-SINGER 악보(초 단위). 가사 글자마다 음 하나."""
    k, out = 15 / tune.bpm, []
    for i, (s, ln) in enumerate(tune.lines):
        out.append(dict(text=ln.text, notes=[[round(t * k, 4), round(d * k, 4), p, j, tech]
                                             for t, d, p, _, a, j, tech in tune.notes() if a == i]))
    return dict(lines=out)


def midi(tune, path):
    import mido
    f = mido.MidiFile(ticks_per_beat=480, charset="utf-8")
    tr = mido.MidiTrack()
    f.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tune.bpm)))
    ev = []
    for t, d, p, ch, *_ in tune.notes():
        ev += [(t * 120, 1, mido.MetaMessage("lyrics", text=ch)), (t * 120, 2, mido.Message("note_on", note=p, velocity=90)),
               ((t + d) * 120, 0, mido.Message("note_off", note=p))]
    now = 0
    for t, _, m in sorted(ev, key=lambda x: x[:2]):
        tr.append(m.copy(time=t - now))
        now = t
    f.save(path)


def spell(p, sig, key, mode, flat):
    """음을 조표에 맞는 글자로 적는다. (이름, 옥타브)"""
    nat = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))
    val = {"^": 1, "_": -1}
    N = next((c + {"^": "#", "_": "b"}.get(sig.get(c), "") for c in nat if (nat[c] + val.get(sig.get(c), 0) - p) % 12 == 0), None)
    if N is None and mode == "minor" and (p - key) % 12 == 11:   # 이끎음은 7도 글자를 올려 적는다
        c = next(c for c in nat if (nat[c] + val.get(sig.get(c), 0) + 1 - p) % 12 == 0)
        N = c + {"_": "", None: "#"}.get(sig.get(c), None) if sig.get(c) != "^" else None
    N = N or (H.FLAT if flat else H.SHARP)[p % 12]
    return N, (p - {"#": 1, "b": -1}.get(N[1:], 0)) // 12 - 1


def abc(tune):
    """가사가 붙은 악보. 남자 노래는 높은음자리표에 한 옥타브 올려 적는다(실제 소리는 한 옥타브 아래)."""
    K = lambda up: H.FLAT[(tune.key + up) % 12] if H.flat_key((tune.key + up) % 12, tune.mode) else H.SHARP[(tune.key + up) % 12]
    m = "m" if tune.mode == "minor" else ""
    head = f"X:1\nT:{tune.title}\nM:4/4\nL:1/16\nQ:1/4={tune.bpm}\nK:{K(0)}{m} clef=treble{'-8' if tune.voice == '남' else ''}\n"
    o = 12 if tune.voice == "남" else 0
    ns, body, up, k = tune.notes(), "", 0, 0
    carry, acc = None, {}

    def sig(up):
        """조표: {글자: 올림표나 내림표}"""
        key = (tune.key + up + (3 if tune.mode == "minor" else 0)) % 12
        if H.flat_key(key, "major"):
            return dict.fromkeys("BEADGCF"[:-key * 7 % 12], "_")
        return dict.fromkeys("FCGDAEB"[:key * 7 % 12], "^")
    for s in tune.secs:
        if s.up != up:
            up = s.up
            body += f"K:{K(up)}{m}\n"
        flat = H.flat_key((tune.key + up) % 12, tune.mode)
        row = [r.split() for r in chord_row(s, tune, up).split(" | ")]
        body += f'P:{s.name}\n'
        for b0 in range(0, s.bars, 4):
            mus, words = "", ""
            for b in range(b0, min(b0 + 4, s.bars)):
                a, z = (s.bar + b) * 16, (s.bar + b + 1) * 16
                cut = {a + j * (16 // len(row[b])): c for j, c in enumerate(row[b]) if not j or c != row[b][j - 1]}
                items, t = [], a
                if carry:
                    p, end = carry
                    items.append((a, min(end, z) - a, p, None))
                    t = min(end, z)
                    carry = (p, end) if end > z else None
                while k < len(ns) and ns[k][0] < z:
                    q, d, p, ch = ns[k][:4]
                    k += 1
                    if q > t:
                        items.append((t, q - t, None, None))
                    items.append((q, min(d, z - q), p, ch))
                    if q + d > z:
                        carry = (p, q + d)
                    t = min(z, q + d)
                if t < z:
                    items.append((t, z - t, None, None))
                for q, d, p, ch in items:
                    while d:                                 # 화음이 바뀌는 자리와 음표로 적을 수 있는 길이에서 나눈다
                        nxt = min([c for c in cut if c > q] + [q + d])
                        e = max(x for x in (1, 2, 3, 4, 6, 8, 12, 16) if x <= min(d, nxt - q))
                        if q in cut:
                            mus += f'"{cut.pop(q)}"'
                        if p is None:
                            mus += f"z{e}"
                        else:
                            N, oct_ = spell(p + o, sig(up), (tune.key + up) % 12, tune.mode, flat)
                            sign = {"#": "^", "b": "_"}.get(N[1:], "=")
                            if acc.get((N[0], oct_), sig(up).get(N[0], "=")) != sign:   # 조표나 앞선 임시표와 다를 때만 적는다
                                mus += sign
                                acc[N[0], oct_] = sign
                            mus += (N[0] + "," * (4 - oct_) if oct_ <= 4 else N[0].lower() + "'" * (oct_ - 5)) + str(e)
                            if ch:
                                words += ch + " "
                                ch = None
                            else:
                                words += "_ "
                            if d > e or (carry and q + d == z and d == e and carry[0] == p):
                                mus += "-"
                        q, d = q + e, d - e
                mus += " | "
                acc.clear()
                words += "| "
            body += mus.strip() + ("\n" + "w: " + words.strip() if re.search("[가-힣]", words) else "") + "\n"
    return head + body


def save(tune, folder):
    folder.mkdir(parents=True, exist_ok=True)
    j = lambda n, d: (folder / n).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    j("반주악보.json", band(tune))
    j("가창악보.json", singer(tune))
    (folder / "악보.abc").write_text(abc(tune), encoding="utf-8")
    midi(tune, folder / "가락.mid")
    j("작곡기록.json", dict(제목=tune.title, 갈래=tune.style, 조=NAME[tune.key] + (" 단조" if tune.mode == "minor" else " 장조"), 빠르기=tune.bpm,
                       목소리=tune.voice, 씨앗=tune.seed, 마디=tune.bars, 길이초=round(tune.seconds, 1), 점수=float(tune.score), **tune.detail))
