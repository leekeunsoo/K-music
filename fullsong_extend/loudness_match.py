"""[CPU] 비교 청취용 동일 음량 사본 만들기. 원본은 그대로 두고 <이름>_청취용.mp3 / .wav 를 새로 만든다.
ffmpeg loudnorm 2패스, 목표 -16 LUFS / 트루피크 -1.5 dBFS (모든 후보 같은 값).
usage: python3 loudness_match.py --out <폴더> <음원들...>
"""
import argparse, json, os, re, subprocess

def measure(path):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", path, "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
                        "-f", "null", "-"], capture_output=True, text=True)
    return json.loads(re.findall(r"\{[^{}]*\}", r.stderr)[-1])

def match(path, outdir, I=-16.0, TP=-1.5):
    m = measure(path)
    base = os.path.join(outdir, os.path.splitext(os.path.basename(path))[0] + "_청취용")
    af = (f"loudnorm=I={I}:TP={TP}:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
          f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-af", af, "-ar", "48000", base + ".wav"], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", base + ".wav", "-b:a", "320k", base + ".mp3"], check=True)
    after = measure(base + ".wav")
    return dict(file=os.path.basename(path), before_lufs=float(m["input_i"]), after_lufs=float(after["input_i"]),
                after_true_peak=float(after["input_tp"]), out=os.path.basename(base) + ".wav/.mp3")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows = [match(f, a.out) for f in a.files]
    json.dump(rows, open(os.path.join(a.out, "loudness_match.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(rows, ensure_ascii=False, indent=1))
