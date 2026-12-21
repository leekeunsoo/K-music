# kmusic_gen v0.3 — 보컬 생성 단계 개선 (2026-12-20 청취 평가 반영)

- `register_check.py`: 가성·흉성 경향(H1-H2, E4 이상 비율) 측정
- `vocal_ab/`: 비교 시험 설정 4종(A0 대조, A1 흉성 캡션, A2 +K01 참조, A3 +2반음 낮춤) + 77초용 가사
- `run_vocal_ab.py` [GPU, 미실행], `ab_report.py` [CPU, K04·R1·K02로 실행 확인]
- `jobs/K04_fullsong_extend_from_K01.json` 캡션을 A1으로 교체
- 원인·설정·시험·비용: **`보컬생성_비교시험계획.md`**

---

# K-MUSIC 생성 안정화 (kmusic_gen v0.2) — repaint 연장 개발

## v0.2 변경 요약 (2026-12-20, K01 생성 설정 반영)

**K01 설정 반영**: 77초 / 76 BPM / A minor / 4/4 / seed 518244 / XL SFT + LM 4B / steps 50 / CFG 4.5 / shift 1 / ODE → `jobs/K04_fullsong_extend_from_K01.json`, `presets.json`.

**조성 A장조 vs A단조** [실측 재확인]: 으뜸음 A는 같음. 이전 "A장조"는 반주 포함 전체 화성 통계(크롬마 프로파일 상관 A장조 0.91, A단조 0.67)로 낸 추정이었음. 보컬 음 분포만 보면 C 10% > C# 7%, F# 0.4%, G 3%로 **A-B-C-D-E 중심의 단조(트로트 단음계) 성격**이고, 반주는 C#이 조금 더 많아 장·단이 섞여 있음. 생성 입력값은 A minor이므로 그대로 사용. 이전 보고서의 "A장조"는 측정 방법의 한계로 정정함.

**K01 가창 범위·마지막 소절** [실측, 분리 보컬 기준]:
- 가창 시작 2.30초, 77초 끝까지 계속 부름. 73초부터 곡 전체가 서서히 작아짐(페이드, −15 → −22dB).
- 박 추적 76.00 BPM, 1박 0.7895초, 마디 3.158초, 첫 마디선 1.72초. 마지막 마디선들: 64.46 / 67.62 / **70.75** / 73.89초.
- 70.75초 직전: 69.9~70.15초 숨 쉬는 틈 → 70.35~70.55초 못갖춘마디 음절 → 70.55~70.75초 무성 → 70.75초 강박에서 다음 구절 시작.
- 이음점 **70.751초**: 페이드 전 마지막 마디선 중 직전 0.2초가 75% 무성. 파형 교체 경계(70.70~70.75초, 0.05초)가 무성 구간에 들어감.
- K01이 부른 가사 범위(어느 줄까지)는 이 환경에 음성인식 모델이 없어 **미확인** → Whisper 결과를 `seam_check.py --whisper`에 넣으면 확인됨.

**새 검증기 `seam_check.py`** (CPU):
| 검사 | 방법 | 근거 | 모의 시험 결과 |
|---|---|---|---|
| PCM 동일성 | 이음점−0.05초까지 원본 WAV와 샘플 단위 비교(±1 LSB) | `repaint_waveform_splice.py`: 보존 구간을 원본 파형으로 교체 [코드 확인] | 정상 이음 4종 100% 일치 PASS, −0.5dB 정규화 모사 FAIL + 원인 안내 |
| 음량 튐 | 이음 전후 3초 중앙값·순간 변화 | – | 같은 곡 이음 PASS, 다른 곡·박 어긋남 REVIEW |
| 박자 | 이음 전후 리듬 패턴을 마디 단위로 접어 위상 비교 | – | 같은 곡 PASS(오차 99ms), 0.2초 어긋남 REVIEW(321ms), 다른 곡 REVIEW. **이음 없는 원본에서도 ~100ms 오차가 나와 실험 기능** |
| 음색 | MFCC 창 차이를 보존 구간 평소 변동과 비교 | – | **다른 곡을 이어도 구분 못 함 → 신뢰 불가, 참고용**. 청취로 판단 |
| 가사 중복·누락 | Whisper 전사와 가사를 줄 단위 대조 (같은 줄 기대 횟수 반영) | – | 모의 전사(누락 1줄·이음 직후 중복 1줄 심음): 둘 다 정확히 검출, 오검출 0 |

**설정 변경** [코드 확인]: `enable_normalization=false`(정규화가 파형 교체 뒤 전체 음량을 바꿔 PCM 동일성 깨짐, `inference.py` 999행), `audio_format=wav32`, src는 MP3 대신 48kHz WAV. `preflight.py`가 이 셋을 점검.

**GPU 실행 계획·비용**: `GPU_실행계획.md` (약 15~25분, $0.15~0.25 추정, 승인 전 미실행).

---

## (v0.1) 생성 품질 안정화 + 보컬 리얼리티

작성 2026-12-20 · 담당: 요청 1번(보컬 리얼리티)·3번(완곡 생성 안정화) · GPU·결제·배포 없음 · 기존 합격 자산은 읽기만 함
표기: **[코드 확인]** ACE-Step 1.5 소스(커밋 `2e59c9d`, 2026-12-14)에서 직접 확인 · **[실측]** 이 환경에서 실행한 결과 · **[추정]** 해석 · **[미검증]** GPU 실행·청취가 필요해 아직 확인 못 함

## 1. 결론

1. **77초 합격곡이 220초에서 달라지는 것은 설정 문제가 아니라 구조적으로 당연한 결과다.** 길이(duration)가 텍스트 조건 문장에 들어가고, 초기 노이즈 모양이 바뀌며, LM이 220초용 오디오 코드를 새로 만든다. seed가 같아도 다른 곡이 된다. [코드 확인]
2. **합격곡을 지키며 완곡을 만드는 최적안은 "repaint 바깥 그리기(연장)"다.** 합격곡 앞부분을 원본 파형 그대로 두고, 이음 지점부터 220초까지만 새로 그린다. 이음 앞부분은 코드상 원본 파형으로 교체되므로 보존이 보장된다. [코드 확인] 연장 구간 품질은 [미검증].
3. 확인된 함정 3가지 [코드 확인]:
   - repaint 기본값 `chunk_mask_mode="auto"`는 다시 그릴 구간을 모델에 알리지 않음. `explicit` 필수.
   - 캡션+메타 전체가 **256토큰에서 잘림**. 메타(bpm·조성·길이)가 맨 뒤라 캡션이 길면 메타부터 사라짐.
   - cover·repaint에서는 `thinking=true`가 무시됨(LM 미사용).
4. **보컬 리얼리티** [실측]: K04는 비브라토가 기계처럼 규칙적(폭 변동 0.165 vs K01 0.575)이고, 후렴에서 커지기만 하고 밝아지지 않으며(크기 1dB당 밝기 −0.25dB vs K01 +0.89dB), 숨소리가 약 11dB 작다. K04-C 후처리 후에도 이 세 지표는 거의 같음 → 생성 단계 과제임을 수치로 확인.
5. 생성 단계 대책: 캡션 블록 + 섹션 태그(`presets.json`), 가사 정리기(`lyrics_prep.py`), GPU 켜기 전 자동 점검(`preflight.py`), 연장 결과 자동 검증(`verify_extend.py`).

## 2. 77초 → 220초에서 음색·선율이 바뀌는 원인 [코드 확인]

| 원인 | 위치 | 영향 |
|---|---|---|
| 길이가 텍스트 조건에 들어감: `- duration: 220 seconds` | `metadata_utils.py`, `SFT_GEN_PROMPT` | 캡션 인코딩 자체가 달라짐 |
| 초기 노이즈 모양이 (1, 길이×25, 64)라 길이가 바뀌면 같은 seed라도 다른 노이즈 | `prepare_noise` (모델 1795행) | 첫 77초도 같은 노이즈라는 보장이 없음 (GPU 난수 배치 방식에 따라 다름) [미검증] |
| thinking=true면 5Hz LM이 길이에 맞춰 오디오 코드(선율·구성 계획)를 새로 생성 | `inference.py` LM 단계 | 선율 계획이 처음부터 다시 짜임. 이전 분석의 K01↔K04 선율 일치도 0.20과 부합 [추정] |
| DiT는 곡 전체를 한꺼번에 어텐션 | 디코더 | 뒷부분 길이가 앞부분 음색에도 영향 |
| 가사 길이·구성이 다름 (77초용 vs 완곡) | 가사 인코더 | 같은 줄을 다른 시점·다른 선율로 부름 |

→ "같은 seed + duration만 늘리기"로는 합격 음색 유지가 불가능. 합격곡 자체를 입력(src_audio)으로 써야 함.

## 3. 합격곡을 지키는 완곡 생성 설정

`presets.json` → `fullsong_from_accepted_short`, 예시 요청 `jobs/K04_fullsong_extend_from_K01.json`.

| 설정 | 값 | 근거 |
|---|---|---|
| task_type | repaint | 원곡 길이(77초)를 넘는 repainting_end는 오른쪽을 무음으로 늘린 뒤 그 구간을 생성함 (`padding_utils.py`) [코드 확인] |
| repainting_start | `find_junction.py` 결과. K01 = 69.93초(v0.1 구절 틈 모드) → **v0.2 마디 모드 70.751초** | 엔딩 앞에서 보컬이 −12.7dB까지 내려가는 구절 사이 틈. 엔딩부터 이으면 끝난 곡에 이어 붙는 꼴 [추정] |
| repainting_end / duration | 220 / 220 | |
| chunk_mask_mode | **explicit** | auto는 마스크를 전부 2.0으로 채움 (`conditioning_masks.py` 74~76행). Gradio UI도 repaint일 때 explicit로 바꿈 |
| repaint_mode | conservative | 매 단계 원곡 주입, 잠재 경계 1초, 파형 경계 0.05초. 비(非)aggressive면 디코딩 후 보존 구간을 **원본 파형으로 교체** (`repaint_waveform_splice.py`) |
| reference_audio | 합격곡 좋은 가창 구간만 (K01 30~77초) | 참조는 3등분 무작위 10초씩, 벡터 1개로 평균 |
| seeds | 518244, 518245, 518246 | 연장 구간 후보 3개 중 청취 선택 |

위험 [추정]: 연장 구간은 LM 계획 없이 DiT가 만든다. 합격 레시피(4B LM thinking)보다 2·3절 구성력이 약할 수 있음. 실행 후 `verify_extend.py` + 청취로 확인.

## 4. 보컬 리얼리티 측정 [실측]

분리 보컬(UVR MDX-NET HQ3) 기준. `vocal_realism.py`. 가끔은 C = Google Drive의 "가끔은 내가 그립다 C 합격 완곡"(여성, 220초).

| 지표 | K01 30~77 (기준) | K04 원본 | K04-C (합격 보정본) | 가끔은 C 합격완곡 | 읽는 법 |
|---|---|---|---|---|---|
| 고정음 비율 | 0 | 0.087 | 0.073 | 0.035 | 0이 정상 |
| 비브라토 폭 (cent) | 38 | 70 | 66 | 33 | 합격곡 둘 다 33~38 |
| 비브라토 주기 변동 | 0.205 | 0.117 | 0.098 | 0.115 | 낮을수록 기계적 |
| **비브라토 폭 변동** | **0.575** | **0.165** | **0.165** | 0.258 | 낮을수록 기계적. K04는 기준의 1/3 |
| 지속음 비율 | 0.18 | 0.21 | 0.22 | 0.32 | 낮으면 낭독톤 의심 |
| 유성음 연속 길이 (ms) | 340 | 230 | 280 | 310 | 짧으면 끊어 부름 |
| 크기 변화 폭 (dB) | 5.5 | 13.1 | 11.3 | 4.8 | 벌스·후렴 대비 |
| **크게 부를 때 밝아지는 정도 (dB/dB)** | **+0.89** | **−0.25** | **−0.08** | +0.36 | 0 이하 = 볼륨만 커지고 음색은 그대로 (벨팅 없음) |
| 코 울림 (dB) | +0.5 | +6.1 | +5.9 | −9.1 | 높으면 먹먹 |
| **숨소리 크기 (dB)** | **−3.0** | **−14.3** | **−13.1** | −9.6 | 낮으면 숨소리 부족 |

해석 [추정]:
- **기계적 비브라토**: 폭이 넓고(70 cent) 흔들림이 일정함. 실제 가수는 음마다 비브라토 크기가 크게 다름(K01 0.575).
- **후렴 폭발이 가짜**: K04는 후렴에서 13dB나 커지지만 음색이 밝아지지 않음. 실제 벨팅은 커질수록 고역 배음이 늘어남(K01 +0.89, 가끔은 C +0.36). 요청하신 "벌스 절제, 후렴 폭발"의 핵심은 크기 대비가 아니라 **후렴 음색 변화**.
- K04-C 보정 후에도 비브라토·밝기 결합·숨소리가 거의 같음 → 후처리 범위 밖, 생성 단계 과제.
- 한계: 비브라토 지표는 곡당 5~9개 음에서 계산해 표본이 적음. 임계값은 4곡 값뿐이라 판정 기준으로 확정하지 말 것.

## 5. 생성 단계 대책 (`presets.json`)

캡션 블록 (영어, 메타 포함 256토큰 이내, preflight 추정 196토큰):
- solo / voice(open vowels, breathy texture, audible breaths) / anti_reading_tone(sung legato, sustained held notes, not spoken) / anti_mechanical_vibrato(subtle natural vibrato only on long notes, straight note onsets, no constant wobble) / dynamics(restrained soft verses, chorus opens into powerful belting with brighter tone) / mix

섹션 태그 (공식 문서 권고: 수식어 1개): `[Verse 1 - restrained]`, `[Chorus - powerful belting]`, `[Bridge - melancholic]`, `[Outro - whispered]` 등. `lyrics_prep.py`가 자동 적용하고 괄호 줄을 본문으로 이어 붙임(글자 수 유지).

각 문구의 효과는 [미검증]. 문구 하나씩 바꿔 A/B 생성 → `vocal_realism.py --ref`로 위 지표 비교하는 방식으로 검증 권장.

## 6. 파일과 실행 방법

| 파일 | 실행 | CPU 시험 |
|---|---|---|
| `vocal_realism.py` | `python3 vocal_realism.py 보컬.wav [--start --end] [--ref 기준보컬 --ref-start --ref-end]` | 4곡 실행, `results/vr_*.json` |
| `find_junction.py` | `python3 find_junction.py 원곡.mp3 --vocal 분리보컬.wav --bpm 76` (마디 모드) | K01 → 70.751초, `results/junction_K01_bar.json` |
| `lyrics_prep.py` | `python3 lyrics_prep.py 가사.txt > 정리.txt` (점검 결과 stderr) | K04 가사 33줄, 괄호 4줄 수정, 음절 권고 위반 0, `results/lyrics_prep_report.json` |
| `preflight.py` | `python3 preflight.py job.json [--tokenizer Qwen3-Embedding 폴더]` | 3개 요청 점검: 연장안 PASS, 나쁜 예 FAIL(chunk_mask auto) 정상 검출, `results/preflight_*.json` |
| `seam_check.py` | `python3 seam_check.py --src K01_src_48k.wav --out 연장본.wav --junction 70.751 --bpm 76 [--whisper w.json --lyrics 가사.txt]` | 모의 5종 + 가사 모의, `results/seam_check_mock_test.json`, `results/seam_lyrics_mock_test.json` |
| `verify_extend.py` (v0.1, MP3용 상관 비교) | `python3 verify_extend.py 원곡 연장본.wav --junction 70.751` | 모의 시험: 정상 연장 상관 1.0 PASS / 30ms 밀림 0.96 REVIEW(정렬 30ms 검출) / 다른 곡 0.10 FAIL, `results/verify_extend_mock_test.json` |
| `run_fullsong_extend.py` | [GPU] 사용법은 파일 머리말 | **실행 안 함**, 문법 검사만 |
| `presets.json`, `jobs/*.json` | 설정 | JSON 문법 검사 |

요구 패키지: `requirements.txt` (numpy, scipy, librosa, praat-parselmouth). 모두 CPU.

## 7. 미검증·확인 필요

- 연장 구간(70~220초)의 실제 음질·선율 [GPU 필요]
- 캡션 블록·섹션 태그의 실제 효과 [GPU 필요]
- preflight 토큰 수는 추정(영어 단어당 1.3, 한글 1자당 1). GPU 서버에서 `--tokenizer checkpoints/Qwen3-Embedding-0.6B`로 정확히 셀 수 있음
- K01 생성 당시 bpm·조성·박자, K01에서 부른 가사 범위 → `jobs/K04_fullsong_extend_from_K01.json`의 `_fill_before_run` 참고
- 측정 지표의 합격·불합격 기준값 (현재는 참고값만)
