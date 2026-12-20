"""합성 신호로 각 검사가 의도대로 반응하는지 확인하는 자동 테스트 (실제 음원 불필요)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import pytest

from kmusic_qc import check, load_config
from kmusic_qc.audio import Audio
from kmusic_qc.checks import loudness, lyrics, masking, melody, tonal_noise
from kmusic_qc.verdict import FAIL, PASS, REVIEW, CheckResult, Rule, overall

SR = 44100
RNG = np.random.default_rng(0)
CFG, RULES = load_config()


def A(y, sr=SR, name="x.wav"):
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        y = np.stack([y, y])
    return Audio(path=Path(name), y=y, sr=sr)


def tone(f, dur, sr=SR, amp=0.1):
    t = np.arange(int(dur * sr)) / sr
    return amp * np.sin(2 * np.pi * f * t)


def sung(midis, note_s=0.4, sr=SR, amp=0.2, vib=0.0):
    """배음이 있는 '노래' 비슷한 신호. midis 의 nan 은 쉼."""
    out = []
    for m in midis:
        n = int(note_s * sr)
        if not np.isfinite(m):
            out.append(np.zeros(n))
            continue
        t = np.arange(n) / sr
        f = 440 * 2 ** ((m - 69) / 12) * (1 + vib * np.sin(2 * np.pi * 5.5 * t))
        ph = 2 * np.pi * np.cumsum(f) / sr
        x = sum((0.6 ** k) * np.sin((k + 1) * ph) for k in range(8))
        env = np.minimum(1, np.minimum(t / 0.03, (note_s - t) / 0.05))
        out.append(amp * x * env)
    return np.concatenate(out)


# ---------- 판정 규칙 ----------

def test_unvalidated_rule_never_fails():
    r = CheckResult("x", "x")
    r.apply(Rule("k", 1.0, validated=False, direction="max"), 5.0)
    assert r.status == REVIEW


def test_validated_rule_fails():
    r = CheckResult("x", "x")
    r.apply(Rule("k", 1.0, validated=True, direction="max"), 5.0)
    assert r.status == FAIL


def test_overall_order():
    a, b, c = CheckResult("a", "a"), CheckResult("b", "b"), CheckResult("c", "c")
    b.status, c.status = REVIEW, PASS
    assert overall([a, c]) == PASS
    assert overall([a, b]) == REVIEW
    c.status = FAIL
    assert overall([a, b, c]) == FAIL


def test_only_documented_rules_are_validated():
    validated = {k for k, r in RULES.items() if r.validated}
    assert validated == {"clip_runs_max", "true_peak_hard_max"}


# ---------- 클리핑·음량 ----------

def test_clipping_detected_as_fail():
    y = np.clip(tone(440, 5, amp=1.5), -1, 1)
    r = loudness.run(A(y), CFG, RULES)
    assert r.metrics["clipped_runs"] > 0
    assert r.status == FAIL


def test_clean_signal_no_clipping():
    y = tone(440, 5, amp=0.3) + 0.01 * RNG.standard_normal(5 * SR)
    r = loudness.run(A(y), CFG, RULES)
    assert r.metrics["clipped_runs"] == 0
    assert r.metrics["true_peak_dbtp"] < -5


# ---------- 고정 고역 잡음 ----------

def test_stationary_tone_found():
    n = 20 * SR
    music = 0.05 * RNG.standard_normal(n)
    y = music + tone(4400, 20, amp=0.02)
    r = tonal_noise.run(A(y), CFG, RULES)
    freqs = [t["freq_hz"] for t in r.metrics["tones"]]
    assert any(abs(f - 4400) < 15 for f in freqs)
    assert r.metrics["frame_fraction_pct"] > 80


def test_vibrato_voice_not_flagged_as_stationary():
    y = sung([69, 72, 74, 76, 74, 72] * 8, note_s=0.5, vib=0.01) + 0.01 * RNG.standard_normal(24 * SR)
    r = tonal_noise.run(A(y), CFG, RULES)
    assert r.metrics["frame_fraction_pct"] < 10


def test_harmonic_base():
    b = tonal_noise.harmonic_base([2640.0, 3520.0, 4400.0, 5280.0])
    assert b is not None and abs(b["base_hz"] - 880) < 5


# ---------- 보컬·반주 충돌 ----------

def test_masking_skip_without_stems():
    r = masking.run(A(tone(440, 2)), CFG, RULES, None, None)
    assert r.status == "SKIP"


def test_masking_loud_vs_buried_vocal():
    voc = sung([64, 67, 69, 71] * 10, note_s=0.5)
    inst = 0.02 * RNG.standard_normal(len(voc))
    clear = masking.run(A(voc + inst), CFG, RULES, A(voc), A(inst))
    buried = masking.run(A(voc + inst * 20), CFG, RULES, A(voc), A(inst * 20))
    assert clear.metrics["median_vocal_minus_inst_db"] > buried.metrics["median_vocal_minus_inst_db"] + 15


# ---------- 선율 유사도 ----------

MEL = [64, 66, 68, 69, 71, 69, 68, 66, np.nan, 64, 61, 64, 66, 68, 66, np.nan,
       69, 71, 73, 71, 69, 68, 66, 64, np.nan, 66, 68, 69, 68, 66, 64, np.nan] * 2


def _mel_score(target_midis, ref_midis, note_s_t=0.4):
    ref = A(sung(ref_midis), name="ref.wav")
    tgt = A(sung(target_midis, note_s=note_s_t), name=f"tgt{hash(tuple(target_midis))}{note_s_t}.wav")
    r = melody.run(tgt, CFG, RULES, tgt, ref, ref)
    return r


def test_melody_same_transposed_slower_scores_high():
    r = _mel_score([m + 2 for m in MEL], MEL, note_s_t=0.43)
    assert r.metrics["key_offset_semitones"] == 2
    assert r.metrics["melody_score_median"] >= 0.6


def test_melody_different_scores_low():
    rng = np.random.default_rng(1)
    other = [float(x) if np.isfinite(x) else x for x in rng.permutation(np.array(MEL, dtype=float))]
    r = _mel_score(other, MEL)
    assert r.metrics["melody_score_median"] < 0.6


# ---------- 가사 ----------

def test_parse_lyrics_counts_hangul_and_parentheses():
    lyr = lyrics.parse_lyrics("[Verse]\n나 여기 있소 (여기 있소)\n\n들리시오\n")
    assert [l["syllables"] for l in lyr] == [5, 4]
    assert lyr[0]["paren_syllables"] == 4


def test_asr_alignment_missing_and_repeat():
    lyr = lyrics.parse_lyrics("하늘 아래 나 여기 있소\n바람 속에 들리시오\n마지막 줄입니다")
    asr = [{"start": 0, "end": 3, "text": "하늘 아래 나 여기 있소"},
           {"start": 3, "end": 6, "text": "하늘 아래 나 여기 있소"},
           {"start": 6, "end": 9, "text": "바람 속에 들리시오"}]
    al = lyrics.align_asr_to_lyrics(asr, lyr, CFG["korean_lyrics"])
    assert al["missing_lines"] == ["마지막 줄입니다"]
    assert al["extra_repeats"][0]["heard"] == 2


def test_syllable_counter_on_synthetic_notes():
    y = sung([60, 62, 64, 65, 67, 65, 64, 62] * 4, note_s=0.3)
    on = lyrics.syllable_onsets(y.astype(np.float32), SR, CFG["korean_lyrics"])
    assert 24 <= len(on) <= 40  # 실제 32음


# ---------- 끝에서 끝까지 ----------

def test_end_to_end_cli(tmp_path):
    from kmusic_qc.cli import main
    voc = sung(MEL, note_s=0.4)
    inst = 0.02 * RNG.standard_normal(len(voc))
    for name, y in [("mix", voc + inst), ("voc", voc), ("inst", inst)]:
        sf.write(tmp_path / f"{name}.wav", np.stack([y, y]).T, SR)
    code = main(["check", str(tmp_path / "mix.wav"), "--vocals", str(tmp_path / "voc.wav"),
                 "--inst", str(tmp_path / "inst.wav"), "--reference", str(tmp_path / "mix.wav"),
                 "--ref-vocals", str(tmp_path / "voc.wav"), "--out", str(tmp_path / "rep"), "--quiet"])
    assert code in (0, 1, 2)
    assert (tmp_path / "rep" / "mix_qc.json").exists()
    assert (tmp_path / "rep" / "mix_qc.md").exists()


# ---------- 음성 인식 연동 인터페이스 (모델 실행 없음) ----------

def test_cer_ignores_spacing_and_punctuation():
    from kmusic_qc.asr import cer
    assert cer("나 여기 있소 (여기 있소)", "나여기있소, 여기있소!") == 0.0
    assert abs(cer("가나다라", "가나다") - 0.25) < 1e-9


def test_json_transcript_backend_drives_lyrics_check(tmp_path):
    import json
    from kmusic_qc.asr import JsonTranscriptBackend
    (tmp_path / "t.json").write_text(json.dumps({
        "model": "openai/whisper-large-v3", "language": "ko",
        "segments": [{"start": 1.0, "end": 4.0, "text": "바람도 나를 비켜 가고"},
                     {"start": 4.0, "end": 7.0, "text": "바람도 나를 비켜 가고"},
                     {"start": 7.0, "end": 10.0, "text": "햇살도 나를 몰라보네"}]}, ensure_ascii=False),
        encoding="utf-8")
    (tmp_path / "l.txt").write_text("[Verse]\n바람도 나를 비켜 가고\n햇살도 나를 몰라보네\n나 혼자만 비어 있네\n",
                                    encoding="utf-8")
    voc = sung(MEL, note_s=0.4)
    r = lyrics.run(A(voc), CFG, RULES, A(voc), str(tmp_path / "l.txt"), JsonTranscriptBackend(tmp_path / "t.json"))
    al = r.metrics["asr_alignment"]
    assert al["missing_lines"] == ["나 혼자만 비어 있네"]
    assert al["extra_repeats"][0]["heard"] == 2
    assert "whisper-large-v3" in r.metrics["asr_backend"]
    assert r.status == REVIEW


def test_text_only_transcript(tmp_path):
    import json
    from kmusic_qc.asr import JsonTranscriptBackend
    (tmp_path / "t.json").write_text(json.dumps({"text": "나 여기 있소"}, ensure_ascii=False), encoding="utf-8")
    segs = JsonTranscriptBackend(tmp_path / "t.json").transcribe()
    assert segs[0].text == "나 여기 있소" and segs[0].start is None


# ---------- 보정기 ----------

def test_fix_notches_stationary_tone_but_keeps_low_band():
    from kmusic_qc.fix import FixParams, process
    sr = 48000
    n = 6 * sr
    low = sung([45, 47, 49, 50] * 4, note_s=1.5, sr=sr, amp=0.3)[:n]  # 저역 '악기'
    hiss = 0.003 * RNG.standard_normal(n)
    t = np.arange(n) / sr
    ring = 0.02 * np.sin(2 * np.pi * 880.0 * 5 * t)  # 4400Hz 고정음
    x = np.stack([low + hiss + ring] * 2)
    b, c, st = process(x, sr, FixParams(), 880.0)
    assert c is None and st["frames_touched_pct"] > 50

    def band(y, lo, hi):
        Y = np.abs(np.fft.rfft(y[0])) ** 2
        f = np.fft.rfftfreq(len(y[0]), 1 / sr)
        return 10 * np.log10(Y[(f > lo) & (f < hi)].sum())
    assert band(x, 4390, 4410) - band(b, 4390, 4410) > 6   # 고정음은 6dB 넘게 줄어듦
    assert abs(band(x, 50, 1000) - band(b, 50, 1000)) < 0.1  # 저역은 그대로
