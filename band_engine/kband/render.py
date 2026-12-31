"""연주를 MIDI로 쓰고, 권리가 확인된 악기로 트랙마다 따로 소리를 낸다."""
import subprocess
from concurrent.futures import ThreadPoolExecutor
import mido
import numpy as np
import soundfile as sf
from .rights import cleared

SR, TPB, TAIL = 48000, 480, 4.0
PATCH = {  # 트랙: (뱅크, 프로그램)
    "trot": dict(glock=(0, 9), flute=(0, 72), harp=(0, 46), bass=(0, 33), piano=(0, 1), chop=(0, 27), mute=(0, 28), strumL=(0, 25), strumR=(0, 25),
                 accordion=(8, 21), trumpet=(0, 56), brass=(0, 61), trombones=(0, 57),
                 violins=(20, 48), violins2=(25, 48), violas=(30, 48), celli=(40, 48), basses=(50, 49), kit=16),
    "ballad": dict(glock=(0, 9), flute=(0, 73), harp=(0, 46), bass=(0, 33), piano=(0, 0), piano_lead=(0, 0), nylon=(0, 24), strumL=(0, 25), strumR=(0, 25),
                   brass=(0, 61), horns=(0, 60), trombones=(0, 57), cello=(0, 42),
                   violins=(20, 48), violins2=(25, 48), violas=(30, 48), celli=(40, 48), basses=(50, 49), kit=8),
}
DRUMS = {"kick", "snare", "clap", "hat", "cymbal", "perc", "toms"}


def to_midi(song, name, part, path, seconds):
    mf = mido.MidiFile(ticks_per_beat=TPB)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(song.bpm)))
    patch, ev = PATCH[song.style], []
    ch = 9 if name in DRUMS else 0
    M = mido.Message
    if ch == 9:
        ev.append((0, 0, M("program_change", channel=9, program=patch["kit"])))
    else:
        bank, prog = patch[name]
        ev += [(0, 0, M("control_change", control=0, value=bank)), (0, 0, M("program_change", program=prog)),
               (0, 0, M("control_change", control=11, value=110))]
    tick = lambda b: max(0, round(b * TPB))
    last = {}
    for t, d, p, v in sorted(part.notes):
        a, z = tick(t), max(tick(t) + 1, tick(t + d))
        if p in last and last[p][0] > a:                # 같은 음이 겹치면 앞 음을 먼저 끊는다
            last[p][0] = max(last[p][1] + 1, a - 1)
        item = [z, a, p, v]
        last[p] = item
        ev.append(item)
    out = []
    for e in ev:
        if isinstance(e, list):
            z, a, p, v = e
            out += [(a, 3, M("note_on", channel=ch, note=p, velocity=v)), (z, 1, M("note_off", channel=ch, note=p))]
        else:
            out.append(e)
    out += [(tick(t), 2, M("control_change", channel=ch, control=c, value=max(0, min(127, int(v))))) for t, c, v in part.cc]
    out += [(tick(t), 2, M("pitchwheel", channel=ch, pitch=int(max(-8192, min(8191, s / 2 * 8192))))) for t, s in part.bend]
    out.sort(key=lambda x: x[:2])
    now = 0
    for t, _, m in out:
        tr.append(m.copy(time=t - now))
        now = t
    end = round(seconds * song.bpm / 60 * TPB)
    tr.append(mido.MetaMessage("end_of_track", time=max(0, end - now)))
    mf.save(path)


def render(song, parts, work):
    """{트랙: (샘플, 2) 배열}"""
    font = cleared("MuseScore_General_HQ")
    seconds, n = song.seconds + TAIL, int((song.seconds + TAIL) * SR)
    work.mkdir(parents=True, exist_ok=True)

    def one(name):
        mid, wav = work / f"{name}.mid", work / f"{name}.wav"
        to_midi(song, name, parts[name], mid, seconds)
        subprocess.run(["fluidsynth", "-ni", "-q", "-R", "0", "-C", "0", "-g", "0.35", "-r", str(SR), "-O", "float",
                        "-T", "wav", "-o", "synth.dynamic-sample-loading=1", "-o", "synth.polyphony=512",
                        "-F", str(wav), str(font), str(mid)], check=True, capture_output=True)
        x, sr = sf.read(wav, always_2d=True)
        assert sr == SR
        y = np.zeros((n, 2))
        y[:min(n, len(x))] = x[:n]
        if not np.abs(y).max() > 1e-4:
            raise RuntimeError(f"{name} 트랙에서 소리가 나지 않음")
        return name, y

    with ThreadPoolExecutor(4) as ex:
        return dict(ex.map(one, [k for k in parts if parts[k].notes]))
