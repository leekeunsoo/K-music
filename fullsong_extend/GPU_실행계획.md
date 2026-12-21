# K01 → 220초 repaint 연장: GPU 실행 계획·예상 비용 (승인 요청용)

작성 2026-12-20 · **아직 실행하지 않음.** 사용자 승인 후 ChatGPT 쪽 Runpod에서 실행하는 것을 전제로 함. 기존 합격 원본·엔진·Netlify는 건드리지 않음.

## 무엇을 하나
K01(77초 합격곡)을 70.751초(76 BPM 23번째 마디선, 보컬 무성 구간)까지 **원본 파형 그대로** 두고, 그 뒤 220초까지만 새로 생성. seed 3개로 후보 3개.

## 입력 (모두 새 파일, 원본은 읽기만)
| 파일 | 내용 |
|---|---|
| `K01_src_48k.wav` | K01 MP3를 ffmpeg로 48kHz 16bit WAV 변환 (프로젝트 폴더에 있음). 원본 MP3는 그대로 |
| `ref_K01_30-77_mix.wav` | 참조 음원 (기존 cover시험 폴더) |
| `jobs/K04_fullsong_extend_from_K01.json` | 요청 설정 (아래) |

## 설정 (근거는 README 3장)
`acestep-v15-xl-sft`, task `repaint`, repainting 70.751→220, duration 220, `chunk_mask_mode=explicit`, `repaint_mode=conservative`, steps 50, guidance 4.5, shift 1, ODE, 76 BPM, A minor, 4/4, `enable_normalization=false`, `audio_format=wav32`, seed 518244/518245/518246, thinking 끔(repaint는 LM 미사용 → **LM 4B 로딩 불필요**).

## 실행 순서
1. Pod 시작 직후 종료 장치: `nohup python3 /workspace/riks/shutdown_gate.py --hard-min 40 --idle-min 10 --expect k01-extend >> /workspace/riks/gate.log 2>&1 &`
2. 입력 3개 + `fullsong_extend/` 폴더를 `/workspace/riks/`에 업로드
3. CPU 사전 점검 (GPU 쓰기 전): `python3 fullsong_extend/preflight.py jobs/K04_fullsong_extend_from_K01.json --tokenizer checkpoints/Qwen3-Embedding-0.6B` → overall이 FAIL이면 중단
4. 생성: ACE-Step 루트에서 `python3 /workspace/riks/fullsong_extend/run_fullsong_extend.py jobs/K04_fullsong_extend_from_K01.json --inputs /workspace/riks/in --out /workspace/outputs/k01-extend --seeds 518244,518245,518246`
5. 결과 확인: `report.json`의 `pcm_identity`가 3개 모두 PASS여야 함 (아니면 설정 오류 → 재생성하지 말고 보고)
6. WAV·MP3·report.json 회수 → **Stop (Terminate 아님)**
7. Pod 밖(CPU)에서: Whisper large-v3로 전사 → `seam_check.py --whisper ... --lyrics ...`로 가사 중복·누락 확인, 청취 검수

## 예상 시간·비용 [추정]
| 단계 | 시간 |
|---|---|
| Pod 시작·업로드 | 3~5분 |
| XL SFT 로딩 (LM 없음) | 약 1분 (인계서: XL+4B LM 초기화 61초) |
| 220초 × 50단계 × 3개 | 개당 2~5분 → 6~15분 (인계서 48초·32단계 생성 24.7초에서 길이·단계 비례로 추정, 실측 없음) |
| 저장·검사·회수 | 3~5분 |
| **합계** | **약 15~25분** |

A40 $0.59/시간(인계서) 기준 **약 $0.15~0.25**. 종료 장치 최대 40분 + 외부 감시 15분 → 최악 **약 $0.55**.

## 합격 기준 (실행 후)
- 자동: PCM 동일성 PASS(필수), 음량·박자 PASS 또는 REVIEW 사유 확인, 가사 누락 0
- 사람: 이음 지점(70.7초) 전후 음색·감정 변화, 2절·브리지·마지막 후렴의 가창 품질
- 3개 모두 불합격이면 이음점을 67.617초(한 마디 앞)로 옮겨 1회만 재시도 제안 (별도 승인)
