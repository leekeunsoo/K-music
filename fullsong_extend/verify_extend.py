"""완곡 연장 결과 검증 (CPU). 연장본 앞부분이 합격 원곡과 같은지, 이음 지점이 튀는지 본다.
usage: python3 verify_extend.py <합격원곡> <연장본> --junction 69.93
판정: 앞부분 상관 >= 0.98 이면 PASS, 0.9~0.98 REVIEW, 그 미만 FAIL (상관 기준은 경험값 아님: 'conservative'면 원곡이 거의 그대로여야 한다는 코드상 기대에서 정함. 실제 결과로 보정 필요)
"""
import argparse, json
import numpy as np, librosa

def verify(src, out, junction, sr=22050):
    a, _ = librosa.load(src, sr=sr); b, _ = librosa.load(out, sr=sr)
    j = int(junction * sr); g = int(1.0 * sr)  # 이음 직전 1초는 교차 구간이라 제외
    n = min(j - g, len(a), len(b))
    x, y = a[:n], b[:n]
    # MP3 디코더 지연 등으로 생긴 어긋남(±100ms)을 먼저 맞춤
    from scipy.signal import correlate
    W = min(n, sr * 20); L = int(0.1 * sr)
    xc = correlate(y[L:W - L], x[:W], mode="valid")  # 길이 2L+1, index L이 lag 0
    lag = int(np.argmax(xc)) - L
    if lag >= 0:
        x = a[0:n - lag]; y = b[lag:n]
    else:
        x = a[-lag:n]; y = b[0:n + lag]
    m = min(len(x), len(y)); x, y = x[:m], y[:m]
    corr = float(np.corrcoef(x, y)[0, 1])
    r = 20 * np.log10(librosa.feature.rms(y=b, frame_length=2048, hop_length=512)[0] + 1e-9)
    t = np.arange(len(r)) * 512 / sr
    pre = np.median(r[(t > junction - 3) & (t < junction - 0.5)]); post = np.median(r[(t > junction + 0.5) & (t < junction + 3)])
    d = np.abs(np.diff(r[(t > junction - 0.5) & (t < junction + 0.5)]))
    st = "PASS" if corr >= 0.98 else ("REVIEW" if corr >= 0.9 else "FAIL")
    return dict(prefix_seconds=round(m / sr, 2), prefix_corr=round(corr, 4), prefix_status=st, align_lag_ms=round(lag / sr * 1000, 1),
                junction_level_change_db=round(float(post - pre), 1), junction_max_step_db=round(float(d.max()) if len(d) else 0.0, 1),
                junction_status="REVIEW" if abs(post - pre) > 3 or (len(d) and d.max() > 6) else "PASS",
                out_duration=round(len(b) / sr, 2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--junction", type=float, required=True)
    a = ap.parse_args(); print(json.dumps(verify(a.src, a.out, a.junction), ensure_ascii=False, indent=1))
