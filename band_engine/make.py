"""python make.py songs/trot.json out/  →  MP3, WAV, 악기별 MIDI, 검사표"""
import json
import sys
import time
from pathlib import Path
import subprocess
import soundfile as sf
from kband import check
from kband.arrange import Arranger
from kband.mix import mix
from kband.render import SR, render
from kband.song import Song

t0 = time.time()
song, out = Song(sys.argv[1]), Path(sys.argv[2])
name = Path(sys.argv[1]).stem
arr = Arranger(song).run()
stems = render(song, arr.p, out / name)
y, done = mix(song, stems, arr.fx)
wav = out / f"{name}.wav"
sf.write(wav, y, SR, subtype="PCM_24")
mp3 = out / f"{name}.mp3"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-b:a", "256k",
                "-metadata", f"title={song.title}", mp3], check=True)
rep = check.report(song, arr.p, y, mp3)
rep["만든 시간(초)"] = round(time.time() - t0, 1)
(out / f"{name}_check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(rep, ensure_ascii=False, indent=1))
