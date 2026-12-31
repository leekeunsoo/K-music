"""코드 진행과 구간 세기를 받아 악기별 연주(음표·표정)를 만든다."""
import random
from collections import defaultdict
from .theory import SCALE, near, voice

# 악기마다 소리가 차오르는 데 걸리는 시간(ms, 단음 측정값 기준). 그만큼 먼저 연주해 박자를 맞춘다
EARLY = {"violins": 60, "violins2": 55, "violas": 60, "celli": 25, "basses": 30, "cello": 25, "horns": 22,
         "trombones": 10, "accordion": 8, "brass": 8, "flute": 15}

KICK, SNARE, STICK, CLAP, HH, PEDAL, OPEN, CRASH, CRASH2, RIDE, TAMB, SHAKER = (
    36, 38, 37, 39, 42, 44, 46, 49, 57, 51, 54, 70)
TOMS = (50, 48, 47, 45, 43, 41)
DRUM_TRACK = {KICK: "kick", SNARE: "snare", STICK: "snare", CLAP: "clap", HH: "hat", PEDAL: "hat",
              OPEN: "hat", RIDE: "hat", CRASH: "cymbal", CRASH2: "cymbal", TAMB: "perc", SHAKER: "perc",
              **{t: "toms" for t in TOMS}}


class Part:
    def __init__(self):
        self.notes, self.cc, self.bend = [], [], []   # (박, 길이, 음, 세기) (박, 번호, 값) (박, 반음)
        self.strokes = []                             # 통기타: (박, 코드, 세기, 내려치기, 죽이기)


class Arranger:
    def __init__(self, song):
        self.s, self.r = song, random.Random(song.seed)
        self.p = defaultdict(Part)
        self.fills = 0
        self.fx = []                                  # (종류, 박, 길이)
        self.ms = song.bpm / 60000                    # 1ms가 몇 박인지

    def note(self, track, t, dur, pitch, vel, loose=5):
        """사람처럼 시간과 세기를 조금 흔든다. loose는 밀리초 표준편차."""
        lead = EARLY.get(track, 0) * self.ms
        dur += lead
        t = max(0, t + self.r.gauss(0, loose) * self.ms - lead)
        v = int(max(1, min(127, vel * self.r.gauss(1, .045))))
        self.p[track].notes.append((t, max(.05, dur), int(pitch), v))

    def drum(self, t, key, vel, loose=3):
        self.note(DRUM_TRACK[key], t, .4, key, vel, loose)

    def swell(self, track, t, dur, a, b):
        n = max(2, int(dur * 6))
        for i in range(n + 1):
            self.p[track].cc.append((t + dur * i / n * .98, 11, int(a + (b - a) * i / n)))

    def run(self):
        for b in self.s.bars:
            getattr(self, "drums_" + self.s.style)(b)
            getattr(self, "bass_" + self.s.style)(b)
        getattr(self, "harmony_" + self.s.style)()
        self.written_lines()
        for b in self.s.bars:
            if b.energy >= .95 and b.pos == 0 and b.n > 1:
                self.fx.append(("impact", b.t, 2))
            if b.next_sec and b.energy < .95 and self.s.bars[b.i + 1].energy >= .95 and self.s.bars[b.i + 1].n > 1:
                self.fx.append(("riser", b.t, 4))
        return self

    # ---------- 드럼 ----------
    def fill(self, t, beats, v=100):
        """마지막 beats박을 스네어에서 탐으로 내려오며 점점 세게 채운다."""
        n, self.fills = int(beats * 4), self.fills + 1
        kind = self.fills % 3
        if kind == 1 and beats >= 1:                  # 셋잇단으로 굴리기
            m = int(beats * 6)
            for i in range(m):
                self.drum(t + i / 6, SNARE if i % 6 < 2 else TOMS[min(5, 1 + i * 5 // m)], v * (.62 + .38 * i / m) * (1 if i % 3 == 0 else .8))
        elif kind == 2 and beats >= 1:                # 킥과 주고받기
            for i in range(n):
                k = (SNARE, SNARE, KICK, TOMS[1 + (i // 4) % 4])[i % 4]
                self.drum(t + i * .25, k, v * (.75 + .25 * i / n))
        else:
          for i in range(n):
              k = SNARE if i < n / 3 else TOMS[min(5, int((i - n / 3) / (n * 2 / 3) * 6))]
              self.drum(t + i * .25, k, v * (.72 + .28 * i / n) * (1 if i % 2 == 0 else .82))
        self.drum(t, KICK, v)
        self.drum(t + beats - .5, KICK, v)

    def drums_trot(self, b):
        t, e, big = b.t, b.energy, b.energy >= .85
        if b.n == 1:                                  # 끝맺음: 짠, 짠짠
            for x in (0, 1.5, 2):
                self.drum(t + x, KICK, 122); self.drum(t + x, SNARE, 116); self.drum(t + x, CRASH, 112)
            return
        if b.pos == 0 or (big and b.pos % 4 == 0):
            self.drum(t, CRASH if b.pos % 8 == 0 else CRASH2, 80 + 38 * e)
        filling = 2 if b.last else 1 if b.pos % 4 == 3 else 0
        end = 4 - filling
        kicks = (0, 1, 2, 3) if big else (0, 2)
        for x in kicks:
            if x < end:
                self.drum(t + x, KICK, 92 + 26 * e)
        if b.pos % 2 and end > 3.5 or (e > .6 and end > 2.5):
            self.drum(t + 2.5, KICK, 76 + 20 * e)
        for x in (1, 3):
            if x < end:
                self.drum(t + x, SNARE, 88 + 30 * e)
                if big:
                    self.drum(t + x, CLAP, 92, 8)
        for x in (1.75, 2.25):                        # 고스트 노트
            if x < end:
                self.drum(t + x, SNARE, 26 + 14 * e)
        for i in range(int(end * 2)):
            off = i % 2
            self.drum(t + i / 2, OPEN if off and big else HH, (74 if off else 92) * (.75 + .25 * e) if not (off and big) else 84)
        if e > .6:
            for i in range(16):
                self.drum(t + i / 4, TAMB, (58, 34, 84, 38)[i % 4] * (.7 + .3 * e), 4)
        else:
            for i in range(8):
                self.drum(t + i / 2, SHAKER, 78 if i % 2 else 56, 5)
        if filling:
            self.fill(t + end, filling, 92 + 26 * e)

    def drums_ballad(self, b):
        t, e = b.t, b.energy
        if b.n == 1:
            self.drum(t, KICK, 112); self.drum(t, CRASH, 104)
            return
        if b.kind == "전주":
            if b.pos >= 2:
                for i in range(8):
                    self.drum(t + i / 2, SHAKER, 50 if i % 2 else 36, 6)
            if b.last:
                self.fill(t + 3, 1, 66)
            return
        big = e >= .95
        half = b.pos >= b.n // 2
        if b.pos == 0:
            self.drum(t, CRASH, 118 if big else 74)
        elif big and b.pos == 4:
            self.drum(t, CRASH2, 112)
        end = 4 - (2 if b.last else 1 if big and b.pos == 3 else 0)
        for x, v in ((0, 1), (1.5, .72), (2, .95), (2.75, .6) if big else (3.5, .6)):
            if x < end and (half or big or x in (0, 2)):
                self.drum(t + x, KICK, (84 + 34 * e) * v)
        for x in (1, 3):
            if x < end:
                self.drum(t + x, SNARE if big or half else STICK, 122 if big else 88 if half else 84)
        if big:
            for x in (.75, 2.25):
                self.drum(t + x, SNARE, 34)
        step = .25 if big else .5
        for i in range(int(end / step)):
            x = i * step
            v = (92, 44, 70, 48)[i % 4] if big else (74, 50)[i % 2]
            if big and x == 3.5:
                self.drum(t + x, OPEN, 76)
            else:
                self.drum(t + x, HH, v * (.7 + .3 * e), 4)
        if big:
            for i in range(16):
                self.drum(t + i / 4, TAMB, (40, 24, 66, 28)[i % 4], 5)
            for i in range(4):
                self.drum(t + i, RIDE, 62)
        if end < 4:
            self.fill(t + end, 4 - end, 122 if big else 104)

    def until_break(self, b):
        """후렴 바로 앞 마지막 박은 드럼과 달리는 현만 남기고 비운다."""
        stop = 3 if b.next_kind == "후렴" and self.s.style == "trot" else 4
        return [(s, min(d, stop - s), c) for s, d, c in b.chords if s < stop]

    def gliss(self, t, beats, lo=60, hi=97):
        """하프가 조의 음계를 타고 낮은 데서 높은 데까지 훑는다."""
        bar = self.s.bars[int(t // 4)]
        key = self.s.bars[bar.i + 1].key if bar.next_sec else bar.key    # 조가 바뀌는 곳에서는 새 조로 훑는다
        run = [p for p in range(lo, hi) if (p - key) % 12 in SCALE[self.s.mode]]
        for i, p in enumerate(run):
            self.note("harp", t + beats * i / len(run), .8, p, 62 + 50 * i / len(run), 2)

    # ---------- 베이스 ----------
    def bass_trot(self, b):
        t, e = b.t, b.energy
        if b.n == 1:
            for x, d in ((0, .6), (1.5, .35), (2, 2)):
                self.note("bass", t + x, d, near(b.chords[0][2].bass, 34), 120)
            return
        big = e >= .85
        for s, d, c in self.until_break(b):
            root = near(c.bass, 34)
            fifth = near(c.fifth, root - 5) if root > 33 else near(c.fifth, root + 7)
            beats = int(d)
            for k in range(beats):
                x = t + s + k
                p = root if k % 2 == 0 else fifth
                if s + k == 3 and b.next is not None:            # 다음 화음으로 걸어가기
                    goal = near(b.next.bass, 34)
                    if goal != root:
                        up = 1 if goal < root else -1
                        self.note("bass", x, .42, goal + 2 * up, 96 + 16 * e)
                        self.note("bass", x + .5, .42, goal + up, 92 + 16 * e)
                        continue
                if big:                                          # 옥타브로 밀어 주기
                    self.note("bass", x, .4, p, 100 + 18 * e)
                    self.note("bass", x + .5, .32, p + 12, 88 + 14 * e)
                else:
                    self.note("bass", x, .78, p, 96 + 16 * e)

    def bass_ballad(self, b):
        t, e = b.t, b.energy
        if b.kind == "전주" and b.pos < 2:
            return
        for s, d, c in b.chords:
            root = near(c.bass, 34)
            if b.n == 1 or e < .5:
                self.note("bass", t + s, d * .97, root, 96)
                continue
            self.note("bass", t + s, 1.4 if d > 2 else 1.4, root, 92 + 20 * e)
            self.note("bass", t + s + 1.5, .45, root if d <= 2 else near(c.fifth, root + 7), 80 + 14 * e)
            if d > 2:
                self.note("bass", t + 2, 1.4, root, 90 + 18 * e)
                if b.next:
                    goal = near(b.next.bass, 34)
                    step = goal - 1 if goal > root else goal + 2
                    self.note("bass", t + 3.5, .45, step if goal != root else root + 12, 88 + 12 * e)

    # ---------- 화음 악기 ----------
    def strum(self, track, t, dur, notes, vel, down=True, ms=9):
        for i, p in enumerate(notes if down else reversed(notes)):
            self.note(track, t + i * ms * self.ms, dur, p, vel * (1 - .03 * i), 2)

    def pads(self, b, state, level):
        """중·저음 현이 화음을 받친다."""
        for s, d, c in b.chords:
            v = voice(c, 62, 3, state.get("pad"))
            state["pad"] = v
            self.note("violas", b.t + s, d * 1.01, v[2], 74 + 30 * level, 8)
            if level > .8:                                       # 후렴은 한 옥타브 위까지 벌린다
                self.note("violas", b.t + s, d * 1.01, v[1] + 12, 86, 8)
            self.note("celli", b.t + s, d * 1.01, near(c.bass, 40), 74 + 32 * level, 8)
            if level > .8:
                self.note("basses", b.t + s, d * 1.01, near(c.bass, 33), 84, 8)

    def harmony_trot(self):
        st = {}
        for b in self.s.bars:
            t, e, big = b.t, b.energy, b.energy >= .85
            if b.n == 1:
                c = b.chords[0][2]
                for x, d in ((0, .5), (1.5, .3), (2, 1.9)):
                    for tr, ctr, n, v in (("piano", 64, 4, 116), ("brass", 64, 3, 122), ("trombones", 50, 2, 118),
                                          ("chop", 62, 4, 112), ("accordion", 70, 3, 104), ("violas", 60, 3, 100)):
                        for p in voice(c, ctr, n):
                            self.note(tr, t + x, d, p, v)
                    self.note("violins", t + x, d, 81, 112); self.note("violins2", t + x, d, 76, 108)
                continue
            if b.next_kind == "후렴":
                self.gliss(t + 3, 1)
            for s, d, c in self.until_break(b):
                chop = st["chop"] = voice(c, 64, 4, st.get("chop"))
                pno = st["pno"] = voice(c, 67, 3, st.get("pno"))
                for k in range(int(d)):
                    x = t + s + k
                    # 쿵-짝: 기타와 피아노는 뒷박에서 짧게 끊는다
                    self.strum("chop", x + .5, .16, chop, 84 + 26 * e, k % 2 == 0, 6)
                    for p in () if big else pno:
                        self.note("piano", x + .5, .22, p, 76 + 28 * e)
                    if big:
                        for j in (0, .5):                         # 높은 옥타브로 반짝이게 친다
                            p = near(c.tones[(k + int(j * 2)) % 3], 86)
                            self.note("piano", x + j, .4, p, 96 - 16 * j)
                            self.note("piano", x + j, .4, p + 12, 104 - 16 * j)
                    elif e < .65:                                 # 절: 뮤트 기타가 화음을 쪼갠다
                        for j in range(2):
                            self.note("mute", x + j / 2, .3, near(c.tones[(2 * k + j) % 3], 57), 92)
                    if e > .6:
                        for j, v in enumerate((100, 58, 88, 64)):
                            for side in ("strumL", "strumR"):
                                if j != 1 or self.r.random() < .8:
                                    self.p[side].strokes.append((x + j / 4, c, v * (.7 + .4 * e), j % 2 == 0, j in (1, 3) and k % 2 == 0))
            self.pads(b, st, e)
            self.swell("violas", t, 4, 84 + 20 * e, 96 + 28 * e)
            self.swell("celli", t, 4, 84 + 20 * e, 96 + 28 * e)
            if e >= .85:
                self.brass_hits(b, st)
        for b in self.s.bars:
            if b.kind == "올림" and b.pos < 3:                     # 후렴 앞에서 점점 커지는 금관
                for s, d, c in b.chords:
                    for p in voice(c, 60, 3, st.get("br")):
                        self.note("brass", b.t, 3.8, p, 84 + 8 * b.pos)
                self.swell("brass", b.t, 4, 50, 100 + 9 * b.pos)

    def brass_hits(self, b, st):
        self.p["brass"].cc.append((b.t - .05, 11, 124))
        self.p["trombones"].cc.append((b.t - .05, 11, 124))
        hits = ((0, .35), (1.5, .3)) if b.pos % 2 == 0 else ((0, .35), (2.5, .2), (3, .2), (3.5, .42))
        for x, d in hits:
            c = b.at(x)
            v = st["br"] = voice(c, 72, 3, st.get("br"))
            for p in v:
                self.note("brass", b.t + x, d, p, 120, 4)
            for p in (near(c.bass, 40), near(c.fifth, 48)):
                self.note("trombones", b.t + x, d, p, 116, 4)

    def harmony_ballad(self):
        st = {}
        for b in self.s.bars:
            t, e, big = b.t, b.energy, b.energy >= .95
            if b.n == 1:
                c = b.chords[0][2]
                self.strum("piano", t, 3.9, voice(c, 60, 5), 100, True, 22)
                for tr in ("strumL", "strumR"):
                    self.p[tr].strokes.append((t, c, 96, True, False))
                self.note("piano", t, 3.9, 31, 104); self.note("piano", t, 3.9, 43, 100)
                self.pads(b, st, .9)
                for tr in ("violas", "celli", "basses", "violins", "violins2"):
                    self.swell(tr, t, 3.6, 118, 60)
                continue
            for s, d, c in b.chords:
                arp = st["arp"] = voice(c, 62, 4, st.get("arp"))
                hand = st["hand"] = voice(c, 77 if big else 69, 3, st.get("hand") if (b.pos or s) else None)
                low = near(c.bass, 45)
                # 통기타: 16분음표로 낮은 줄에서 높은 줄로 굴린다
                order = [low, arp[0], arp[1], arp[2], arp[3], arp[2], arp[1], arp[2]]
                if not big:
                    for i in range(int(d * 4)):
                        self.note("nylon", t + s + i / 4, .9, order[i % 8], (96, 62, 70, 66)[i % 4] * (.75 + .3 * e), 6)
                    if e > .62:                                  # 달아오르면 통기타가 여리게 받쳐 긁는다
                        for i in range(int(d * 2)):
                            v = (74, 0, 88, 56)[(int(s * 2) + i) % 4] * (.5 + .55 * e)
                            for side in ("strumL", "strumR"):
                                if v:
                                    self.p[side].strokes.append((t + s + i / 2, c, v, i % 2 == 0, False))
                else:
                    for i in range(int(d * 4)):                  # 쿵 짝짝 짝짝: 센 박을 살리고 사이를 채운다
                        j = int(s * 4) + i
                        v = (112, 0, 62, 58, 104, 0, 70, 78, 0, 66, 88, 60, 106, 0, 76, 70)[j]
                        if i == 0:
                            v = max(v, 104)
                        for side in ("strumL", "strumR"):
                            if v and (v > 65 or self.r.random() < .75):
                                self.p[side].strokes.append((t + s + i / 4, c, v, j % 2 == 0, j in (3, 11)))
                if big:                                           # 하프가 세 옥타브를 오른다
                    tones = [p for p in range(60, 100) if p % 12 in c.tones]
                    for i in range(int(d * 4)):
                        self.note("harp", t + s + i / 4, .7, tones[min(i, len(tones) - 1)], 92 if i % 4 == 0 else 74)
                # 피아노: 왼손 저음, 오른손 화음. 후렴은 옥타브와 8분음표로 두텁게
                self.p["piano"].cc += [(t + s + .03, 64, 127), (t + s + d - .04, 64, 0)]
                self.note("piano", t + s, d * .95, low - 12 if big else low, 74 + 30 * e)
                if big:
                    self.note("piano", t + s, d * .95, low, 98)
                    for i in range(int(d * 2)):
                        for p in hand + [hand[0] + 12]:
                            self.note("piano", t + s + i / 2, .5, p, (104, 80)[i % 2])
                elif b.kind != "전주":
                    for k in range(int(d)):
                        for p in hand:
                            self.note("piano", t + s + k, .95, p, (56 + 30 * e) * (1 if k % 2 == 0 else .88), 7)
                else:
                    self.strum("piano", t + s, d * .95, hand, 60, True, 18)
            if b.next_kind == "후렴" and not big:
                self.gliss(t + 3, 1)
            if not (b.kind == "전주" and b.pos == 0):
                self.pads(b, st, e)
            for tr in ("violas", "celli", "basses"):
                self.swell(tr, t, 4, 70 + 45 * e, 80 + 47 * e)
            if big:
                self.p["horns"].cc.append((t, 11, 120))
                for s, d, c in b.chords:
                    for p in (near(c.bass, 43), near(c.fifth, 50)):
                        self.note("trombones", t + s, d * .98, p, 84, 8)
                self.swell("trombones", t, 4, 72, 100)

    # ---------- 손으로 쓴 가락 ----------
    def written_lines(self):
        for tracks, vel, notes in self.s.lines:
            for tr in tracks:
                part, solo = self.p[tr], tr in ("accordion", "trumpet")
                down = 12 if tr in ("violins2", "trumpet") else 0
                for t, d, p, orn in notes:
                    if p is None:
                        continue
                    p -= down
                    if tr == "flute" and self.s.style == "trot":  # 피콜로는 한 옥타브 위
                        p += 12
                    if tr == "glock":                             # 긴 음의 머리만 높은 데서 찍는다
                        if d >= 1:
                            self.note(tr, t, 1, p + 12 if p < 84 else p, 96)
                        continue
                    accent = 1.06 if t % 1 == 0 else .95
                    if orn and tr == "accordion":                 # 꺾는 꾸밈음: 본음, 윗음, 본음
                        key = self.s.bars[int(t // 4)].key
                        up = next(p + k for k in (1, 2, 3) if (p + k - key) % 12 in SCALE[self.s.mode])
                        self.note(tr, t, .14, p, vel, 2)
                        self.note(tr, t + .125, .14, up, vel * .95, 2)
                        self.note(tr, t + .25, d - .28, p, vel * 1.04, 2)
                    else:
                        gate = .9 if solo and d <= .5 else 1.02
                        self.note(tr, t, d * gate, p, vel * accent, 4 if solo else 7)
                    if tr == "trumpet" and d >= 1:                # 아래에서 밀어 올려 붙인다
                        part.bend += [(t - .02, -1), (t + .06, -.5), (t + .13, 0)]
                    if d >= 1:                                    # 긴 음은 부풀린다
                        self.swell(tr, t, d, 92, 122)
                    else:
                        part.cc.append((t - .01, 11, 112))
