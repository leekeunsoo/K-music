# K04 음향 보정 스크립트 (CPU)

〈나 여기 있소〉 K04에 실제로 실행한 처리 기록. 음원 파일은 저장소에 넣지 않음(공동 구글 드라이브·프로젝트 파일에 보관).

| 파일 | 내용 |
|---|---|
| `k04_abc_process.py` | B: 880.4Hz 3~15배음 동적 노치 / C: B + 반주 1~4kHz -2.5dB, 보컬 3.2kHz +1.5dB (분리본으로 재믹스하지 않고 차이만 더함) |
| `k04_abc_loudness.py` | A·B·C를 -14 LUFS로 게인만 맞춤 |
| `k04c_derev_process.py` | C-R1·R2: 분리 보컬의 감쇠 꼬리만 줄임 + 보컬 side 성분 감쇠 |
| `K04_ABC_측정결과.md`, `K04-C_잔향겹창_결과.md` | 실측 결과 |

입력 경로는 실행 당시의 `/tmp/k04/...`로 적혀 있음. 정식 모듈은 ChatGPT 쪽 `kmusic_qc fix`가 같은 처리를 재현함(차이 -124dB 이하 확인됨).
의존성: numpy, scipy, librosa, soundfile, pyloudnorm. 분리: audio-separator 0.49.1, UVR-MDX-NET-Inst_HQ_3.
