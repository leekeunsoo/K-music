# 장르 후보 GPU 생성 시험 계획 (승인 전, 실행 안 함)

작성 2026-12-20 · 대상: 장르 후보 cand-0.2 · **이 문서는 계획만 담음. 사용자 승인 전에는 GPU를 켜지 않음.**

## 1. 무엇을 하나

1단계(권장): **블루스 트롯만** 먼저 시험. 사용자가 이번에 방향을 정해 준 장르이고, 나머지 장르보다 확인할 것이 많음(셔플 느낌, 색소폰, 합창·고역음 억제).

| 단계 | 장르 | 성별 | 시드 | 곡 수 | 길이 |
|---|---|---|---|---|---|
| 1 | 블루스 트롯 | 남성 | 518244, 20261220 | 2 | 77초 |
| 2 (1단계 결과 보고 결정) | 나머지 4장르 (+블루스 여성) | 기본 성별 | 518244 | 4~5 | 77초 |

- 가사: `examples/sample_lyrics.txt` (새로 쓴 시험용 가사). 기존 곡 가사를 쓰려면 지정해 주세요.
- 설정: XL SFT + LM 4B, steps 50, CFG 4.5, shift 1, ODE (K01 합격 설정과 같음), 77초.
- 결과는 `/workspace/outputs/genre-cand02/` 아래 새 폴더에만 저장. 기존 합격 음원·엔진 파일은 읽지도 쓰지도 않음.
- Netlify 배포 없음.

## 2. 실행 명령 (ACE-Step 1.5 저장소 루트에서)

```bash
# 0) 종료 장치 먼저 (기존 절차와 동일)
nohup python3 /workspace/riks/shutdown_gate.py --hard-min 40 --idle-min 10 --expect genre-cand02 \
  >> /workspace/riks/gate.log 2>&1 &

# 1) 계획 확인 (GPU 안 씀)
python3 /workspace/riks/genre_presets/kmusic_genre.py build blues_trot \
  --lyrics /workspace/riks/genre_presets/examples/sample_lyrics.txt

# 2) 생성
python3 /workspace/riks/genre_presets/kmusic_genre.py run blues_trot \
  --lyrics /workspace/riks/genre_presets/examples/sample_lyrics.txt \
  --out /workspace/outputs/genre-cand02/blues_trot
```

끝나면 MP3와 `run_log.json`, `plan.json`을 받은 뒤 **Stop (Terminate 아님)**.

## 3. 예상 비용 [추정]

기준: 기존 문서의 A40 $0.59/시간. 생성 시간은 이 환경에서 측정할 수 없어 추정.

| 항목 | 시간 |
|---|---|
| Pod 시작 + XL SFT·LM 4B 로딩 | 약 5~8분 |
| 77초 곡 1개 (LM 코드 생성 + 50단계) | 약 1.5~3분 |
| 1단계 (2곡) | 약 10~15분 → **약 $0.10~0.15** |
| 1+2단계 (7곡) | 약 20~30분 → **약 $0.20~0.30** |

종료 장치 하드 한도 40분 → 최악의 경우에도 약 $0.40.

## 4. 받은 뒤 CPU 검수

1. 보컬 분리(기존과 같은 UVR MDX-NET, CPU) → `vocal_realism_metrics.py` → `kmusic_genre.py qc blues_trot metrics.json`
2. 삐 소리 후보: 기존 고정음(1.5초 동안 12 cent 미만) 검사로 확인
3. 청취 검수표: ① 셔플 느낌 ② 색소폰·블루스 기타·깊은 베이스 ③ 독창만 나오는지(합창·겹창 없음) ④ 고역 쇳소리·삐 소리 ⑤ 호흡·꺾기 자연스러움 ⑥ 가사 정확도

## 5. 위험

- LM 4B는 vllm 백엔드로 먼저 시도하고 실패하면 pt로 재시도함. pt는 더 느려 시간이 늘 수 있음 [추정].
- K01 때 LM 세부값(온도 등)과 `use_cot_*` 설정은 전달받지 못해 ACE-Step 기본값을 씀. 다르면 결과가 K01과 다르게 나올 수 있음 [미확인].
