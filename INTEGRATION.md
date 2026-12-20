# K-MUSIC 엔진 통합 안내 (CPU 품질 검사·보정 묶음)

작성 2026-12-20. GPU 실행 없음. 기존 합격 자산·원본 음원은 읽기만 함.

| 폴더 | 내용 | 실행 검증 |
|---|---|---|
| `qc/` | `kmusic_qc` v0.2.0: 자동 음질 검사기(7개 항목) + 음향 보정기(fix) + 가사 음성 인식 연동 인터페이스 | CPU에서 실행·테스트 21개 통과. K01·K02·K04·K04 A/B/C 실측 (`qc/TEST_RESULTS.md`) |
| `engine/cover_test/` | ACE-Step 1.5 XL SFT cover 시험 스크립트·설정·가사·실행 안내 (후보 a~d) | **GPU 미실행.** 문법 검사만. 참조 WAV 2개는 ZIP에만 포함 (저장소 용량 때문) |
| `engine/vocal_realism/` | 보컬 리얼리티 지표 (K01 30~77초 기준 비교, praat-parselmouth 필요) | 보컬 리얼리티 스레드에서 CPU 실행 |
| `engine/k04_fix_original/` | K04 B·C를 만든 원본 스크립트와 측정 결과 (출처 보존용) | `qc` 의 fix 명령이 같은 결과를 냄 (B -132.7dB, C -124.1dB 차이) |

## 권장 파이프라인
1. 생성(GPU, 별도 승인) → WAV
2. `python -m kmusic_qc check 곡.wav --separate --reference 기준.mp3 --lyrics 가사.txt --asr-json 받아쓰기.json`
3. 고정 고역·보컬 묻힘이 '사람 확인 필요'면 `python -m kmusic_qc fix 곡.wav --separate --tone-base <Hz> --check`
4. 청취 판정 → `calibrate`로 기준 후보 갱신 → 맞는 항목만 `validated = true`

판정은 합격 / 불합격 / 사람 확인 필요. 검증되지 않은 기준은 불합격에 쓰지 않음.
