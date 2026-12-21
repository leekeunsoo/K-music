"""[CPU] 보컬 비교 시험 결과표. 생성된 음원들을 분리(UVR MDX-NET HQ3)한 뒤 가성·리얼리티 지표를 기준(K01 30~77초)과 나란히 표로 만든다.
usage: python3 ab_report.py --ref-vocal K01보컬.wav --ref-start 30 --ref-end 77 <음원1> <음원2> ... > ab_report.md
이미 분리된 보컬이면 --pre-separated. 판정은 하지 않고, 기준과의 거리만 보여줌(기준값 미검증). 최종은 청취.
"""
import argparse, glob, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from register_check import analyze as reg
from vocal_realism import analyze as real

COLS = [("f0_median_hz", "음높이 중앙(Hz)"), ("high_note_ratio_E4", "E4 이상 비율"), ("h1h2_db_low_notes", "H1-H2 낮은음(dB)"),
        ("h1h2_db_high_notes", "H1-H2 높은음(dB)"), ("drone_frac_of_voiced", "고정음 비율"), ("vib_extent_cents_med", "비브라토 폭"),
        ("vib_amp_cv_med", "비브라토 폭 변동"), ("brightness_per_db", "커질 때 밝아짐"), ("breath_rel_db_med", "숨소리(dB)"),
        ("voiced_run_ms_med", "연속 유성(ms)")]


def separate(path, tmp):
    subprocess.run(["audio-separator", path, "-m", "UVR-MDX-NET-Inst_HQ_3.onnx", "--output_format", "WAV",
                    "--single_stem", "Vocals", "--output_dir", tmp], check=True, capture_output=True)
    base = os.path.splitext(os.path.basename(path))[0]
    return glob.glob(os.path.join(tmp, glob.escape(base) + "*Vocals*.wav"))[0]


def row(vpath, label, s=0.0, e=None):
    d = dict(reg(vpath, s, e, label)); d.update(real(vpath, s, e, label)); return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--ref-vocal", required=True)
    ap.add_argument("--ref-start", type=float, default=0); ap.add_argument("--ref-end", type=float, default=0)
    ap.add_argument("--pre-separated", action="store_true")
    a = ap.parse_args()
    rows = [row(a.ref_vocal, "기준 K01", a.ref_start, a.ref_end or None)]
    tmp = tempfile.mkdtemp()
    for f in a.files:
        v = f if a.pre_separated else separate(f, tmp)
        rows.append(row(v, os.path.basename(f)))
    print("| 지표 | " + " | ".join(r["label"] for r in rows) + " |")
    print("|---|" + "---|" * len(rows))
    for k, name in COLS:
        print(f"| {name} | " + " | ".join(str(r.get(k)) for r in rows) + " |")
