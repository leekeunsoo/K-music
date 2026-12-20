# K-MUSIC 장르별 생성 설정 (ACE-Step 1.5)

작성 2026-12-20 · 담당: 요청서 4번 · **GPU 실행 없음, 결제 없음, 기존 합격 자산 변경 없음, 정식 엔진 병합 아님(공동 검증 전 시험용)**

표기: **[확인]** = 소스 코드나 이 환경 실행으로 확인한 사실 · **[추정]** = 근거는 있으나 생성·청취로 확인 안 됨 · **[미검증]** = 실행해 보지 않음

## 1. 들어 있는 것

| 파일 | 내용 |
|---|---|
| `presets/_common.json` | 모든 장르 공통값 (모델, steps, guidance, 가사 규칙, 시드, 토큰 한도) |
| `presets/trot_ballad_male.json` | 남성 감성 트롯 발라드 (남성 고정) |
| `presets/trot_ballad_female.json` | 여성 감성 트롯 발라드 (여성 고정) |
| `presets/folk_7080.json` | 7080 통기타 포크 (남/여 선택) |
| `presets/pop_ballad.json` | 감성 팝 발라드 (남/여 선택) |
| `presets/blues_trot.json` | 블루스 트롯 (남/여 선택) |
| `kmusic_genre.py` | 설정 적용기: 목록, 실행 계획 만들기(CPU), 측정값 비교(CPU), GPU 생성 |
| `tests/test_kmusic_genre.py` | CPU 시험 12개 |
| `examples/sample_lyrics.txt` | 시험용 짧은 가사 (새로 쓴 것, 기존 곡 아님) |
| `examples/plan_trot_ballad_male.json` | 실제 `build` 출력 예 |

## 2. 장르별 핵심값

| 장르 | BPM | 조성 | 보컬 | 벌스 / 후렴 / 마지막 후렴 태그 | 비브라토 목표(cent) |
|---|---|---|---|---|---|
| 남성 트롯 발라드 | 76 | A major | 따뜻한 바리톤 흉성, 약한 허스키 | low energy / powerful / explosive | 25~60 |
| 여성 트롯 발라드 | 72 | D minor | 맑은 중음역, 흉성·두성 혼합 | low energy / powerful / powerful | 25~65 |
| 7080 통기타 포크 | 84 | G major | 꾸밈없는 담백한 음색 | low energy / warm / warm | 10~40 |
| 감성 팝 발라드 | 68 | Eb major | 숨 섞인 벌스, 고음 벨팅 | low energy / powerful / powerful belting | 20~60 |
| 블루스 트롯 | 72 | A minor | 허스키·약간 거친 저음 | low energy / soulful / powerful | 30~70 |

- 남성 트롯의 76 BPM·A major는 **K01 측정값**(약 152 BPM 또는 반박 76, A장조 상관 0.91)에서 가져옴. 원곡 설정값은 모름. **[추정]**
- 나머지 장르의 BPM·조성·비브라토 목표는 **장르 일반 관행**에서 잡은 값. 기준 음원 측정 없음. **[추정]**
- 모든 장르 공통: `acestep-v15-xl-sft`, steps 32, guidance 4.5, shift 1, ODE, LM 끔, 피크 -1 dBFS, 시드 518244 / 20261220 두 개, 기본 길이 77초. K04 cover 시험과 같은 값. **[확인: 값 자체] / [추정: 장르별로 최적인지]**

## 3. 사용법

```bash
# 목록 (CPU)
python3 genre_presets/kmusic_genre.py list

# 실행 계획 만들기 (CPU, GPU 불필요). 출력 JSON의 runs[] = GenerationParams 인자 그대로
python3 genre_presets/kmusic_genre.py build pop_ballad --gender female \
    --lyrics 가사.txt --out-json plan.json

# 기존 곡을 장르 설정으로 cover (원곡 템포·조성 유지 위해 장르 BPM/조성은 넣지 않음)
python3 genre_presets/kmusic_genre.py build trot_ballad_male --task cover \
    --src riks-trot-K04-518244.wav --duration 220 --lyrics lyrics_k04_원문.txt

# 보컬 측정값(vocal_realism_metrics.py JSON)과 장르 목표 비교 (CPU, 참고용)
python3 genre_presets/kmusic_genre.py qc trot_ballad_male metrics.json

# GPU 생성 (ACE-Step 1.5 저장소 루트에서, 승인 후에만) [미검증]
python3 /path/genre_presets/kmusic_genre.py run folk_7080 --lyrics 가사.txt \
    --out /workspace/outputs/genre-folk --seeds 518244
```

정확한 토큰 수 확인: `KMUSIC_TOKENIZER_DIR`에 Qwen3-Embedding-0.6B의 `vocab.json`, `merges.txt`를 두고 `pip install transformers`. 없으면 보수적으로 추정함.

### 가사 자동 처리
- `[Verse 1]` → `[Verse 1 - low energy]`, `[Chorus]` → `[Chorus - powerful]` 처럼 장르별 수식어를 붙임. 이미 `[Chorus - whispered]`처럼 수식어가 있으면 그대로 둠.
- `나 여기 있소 (여기 있소)` → `나 여기 있소 여기 있소`. 괄호는 ACE-Step이 배경 보컬로 처리하므로 겹창 방지를 위해 괄호만 지움 (K04 cover 시험과 같은 규칙).
- 한 줄 한글 3~14음절을 벗어나면 경고 (튜토리얼 권장 6~10음절보다 넓게 잡음, 트롯 가사 특성 고려).

## 4. 확인된 사실 [확인]

ACE-Step 1.5 main 커밋 `2e59c9d` (2026-12-14) 소스를 직접 읽고 확인:

1. **캡션의 실제 한도는 글자 수가 아니라 256토큰.** DiT 텍스트 입력은 `# Instruction / # Caption / # Metas` 형식으로 합쳐진 뒤 `max_length=256`에서 잘림 (`acestep/core/generation/handler/conditioning_text.py`). 넘으면 캡션 뒷부분(우리 설정에서는 겹창 금지 문구)이 조용히 사라짐. 그래서 적용기가 토큰 수를 세고 넘으면 오류를 냄.
2. Qwen3-Embedding-0.6B 토크나이저로 실제 측정: 5개 장르·성별·작업 조합 모두 **184~206토큰** (지시문·메타 포함 전체 입력 기준, 캡션만은 134~153토큰). 기존 K04 cover 캡션은 캡션만 141토큰. 모두 256 이하.
3. `GenerationParams` 문서 주석에는 "caption < 512 characters"라고 되어 있으나 실제로 잘리는 기준은 위의 256토큰. 우리 캡션은 608~724자로 주석 권장보다 길지만 토큰 한도 안. K04 cover 캡션도 676자였음.
4. 유효값: 언어 `ko`, 조성 `A~G` + `#/b` + `major/minor`, 박자 2/3/4/6, BPM 30~300, 길이 10~600초 (`acestep/constants.py`). 적용기가 모두 검사함.
5. 공식 튜토리얼(`docs/en/Tutorial.md`): BPM·조성은 캡션이 아니라 메타 파라미터로 넣을 것, 캡션과 가사 태그가 서로 맞아야 함, 괄호 안 가사는 배경 보컬로 처리됨, `[Chorus - powerful]`처럼 `-`로 태그 조합 가능. 이 권장을 설정에 반영함.
6. `thinking=False`이고 LM 핸들러를 넘기지 않으면 캡션·메타가 LM에 의해 다시 쓰이지 않음 (`acestep/inference.py` 653~655행). 그래서 장르 캡션이 그대로 DiT에 들어감.
7. CPU 시험 12개 통과 (토크나이저 있을 때와 없을 때 둘 다). 내용: 5개 장르 전부·성별 조합 생성 계획 생성, 트롯 성별 고정, 캡션에 BPM·조성 미포함, 괄호 제거, 태그 수식어, cover 시 장르 메타 제외, 잘못된 값 거부, ACE-Step 필드명 일치, 측정값 비교, `/workspace` 밖 출력 거부.
8. 측정값 비교 시험: K01 30~77초 실측값은 남성 트롯 목표 6개 항목 모두 "범위 안", K04 1절(20~60초)은 비브라토 "낮음", 코 울림 "높음", 명료도 "낮음"으로 나옴. 기존 연구 보고서의 청취·측정 판단과 같은 방향.

## 5. 추정 [추정]

- 캡션 문구(성대 질감, 호흡, 꺾기, 벌스 절제·후렴 폭발)가 실제로 해당 창법을 끌어낼지는 생성해 봐야 앎.
- "no choir, no backing vocals" 같은 부정 문구는 텍스트 인코더가 단어 자체에 반응해 오히려 코러스를 부를 수도 있음. K04 계열 캡션에서 이미 써 왔기 때문에 유지했지만, 생성 시험에서 겹창이 나오면 부정 문구를 빼고 "single solo vocalist, one voice throughout"만 남긴 판으로 비교할 것을 권장.
- 블루스 트롯은 "느린 셔플 리듬 + 블루스 기타·색소폰" 트롯으로 해석함. 만약 사교댄스의 "블루스" 리듬(느린 4/4, 셔플 아님)을 뜻했다면 `shuffle` 표현을 빼야 함. **사용자 확인 필요.**
- 여성 트롯, 포크, 팝 발라드, 블루스 트롯의 `qc_targets` 범위는 기준 음원이 없어 임시값. 장르별 기준곡 1곡씩 `vocal_realism_metrics.py`로 재면 교체 가능.
- cover 모드에서 장르를 바꾸면(예: K04를 포크로) 원곡 편곡이 강하게 남아 장르 전환이 약할 수 있음. `--cover-strength`를 0.4~0.5로 내려야 할 수도 있음.

## 6. 미검증 [미검증]

- `kmusic_genre.py run` (GPU 생성 부분). 이 환경에 GPU가 없어 실행하지 않음. 코드 구조는 기존 `run_k04_cover_test.py`와 같은 호출 방식(AceStepHandler, generate_music, LM 없음).
- 실제 생성 음원의 장르 정확도, 보컬 리얼리티, 77초 → 220초 품질 유지 (220초 안정화는 별도 스레드 담당).

## 7. 다음 단계 제안 (승인 필요)

장르당 77초 1곡 × 시드 1개 = 5곡 생성 시험. 예상 비용 [추정]: XL 모델 로딩 수 분 + 77초 곡 5개, A40 $0.59/시간 기준 약 15분 ≈ **$0.15**. 결과 MP3를 받으면 `vocal_realism_metrics.py` + `kmusic_genre.py qc`로 CPU 검수.
