# 장르 후보 GPU 생성 시험 계획 (승인됨, Runpod 실행 대기)

작성 2026-12-20 · 대상: 장르 후보 cand-0.2 · 이 작성 환경에서는 GPU를 실행하지 않음. 일괄 실행 흐름은 가짜 엔진으로만 CPU 시험함 (모델 1회 로딩, 실패 후 계속, 재실행 시 이어서).

## 1. 무엇을 하나

**사용자 승인 2026-12-20: "5개 장르 전부"** (7곡). 실행은 Runpod에서 (이 작성 환경에는 GPU 없음).

| 장르 | 성별 | 시드 | 곡 수 |
|---|---|---|---|
| 블루스 트롯 (느린 셔플) | 남성 | 518244, 20261220 | 2 |
| 블루스 트롯 | 여성 | 518244 | 1 |
| 남성 감성 트롯 발라드 | 남성 | 518244 | 1 |
| 여성 감성 트롯 발라드 | 여성 | 518244 | 1 |
| 7080 통기타 포크 | 남성 | 518244 | 1 |
| 감성 팝 발라드 | 여성 | 518244 | 1 |

- 일괄 실행 파일: `examples/batch_cand02.json`. **모델(XL SFT + LM 4B)은 한 번만 로딩**하고 7곡을 차례로 생성.
- 한 곡이 실패해도 다음 곡으로 넘어가고, 같은 명령을 다시 실행하면 이미 만든 곡은 건너뜀.
- 가사: `examples/sample_lyrics.txt` (새로 쓴 시험용 가사).
- 설정: XL SFT + LM 4B, steps 50, CFG 4.5, shift 1, ODE (K01 합격 설정과 같음), 77초.
- 결과는 `/workspace/outputs/genre-cand02/` 아래 새 폴더에만 저장. 기존 합격 음원·엔진 파일은 읽지도 쓰지도 않음. Netlify 배포 없음.

## 2. 실행 명령

```bash
# 0) 종료 장치 먼저 (기존 절차와 동일)
nohup python3 /workspace/riks/shutdown_gate.py --hard-min 45 --idle-min 10 --expect genre-cand02 \
  >> /workspace/riks/gate.log 2>&1 &

# 1) genre_presets_cand02.zip 을 /workspace/riks/ 에 올려 풀기
cd /workspace/riks && unzip -o genre_presets_cand02.zip

# 2) 계획 확인 (GPU 안 씀, 7곡 목록이 나와야 함)
python3 /workspace/riks/genre_presets/kmusic_genre.py batch /workspace/riks/genre_presets/examples/batch_cand02.json

# 3) 생성 (ACE-Step 1.5 저장소 루트에서)
cd <ACE-Step-1.5 저장소>
python3 /workspace/riks/genre_presets/kmusic_genre.py batch \
  /workspace/riks/genre_presets/examples/batch_cand02.json --run
```

끝나면 `/workspace/outputs/genre-cand02/` 아래 MP3 7개와 `run_log.json`, `plan.json`을 받은 뒤 **Stop (Terminate 아님)**. MP3와 `run_log.json`을 구글 드라이브 공동 폴더나 이 프로젝트에 올려 주시면 CPU로 검수.

## 3. 예상 비용 [추정]

기준: 기존 문서의 A40 $0.59/시간. 생성 시간은 이 환경에서 측정할 수 없어 추정.

| 항목 | 시간 |
|---|---|
| Pod 시작 + XL SFT·LM 4B 로딩 | 약 5~8분 |
| 77초 곡 1개 (LM 코드 생성 + 50단계) | 약 1.5~3분 |
| 7곡 전체 | 약 20~30분 → **약 $0.20~0.30** |

종료 장치 하드 한도 45분 → 최악의 경우에도 약 $0.45.

## 4. 받은 뒤 CPU 검수

1. 보컬 분리(기존과 같은 UVR MDX-NET, CPU) → `vocal_realism_metrics.py` → `kmusic_genre.py qc blues_trot metrics.json`
2. 삐 소리 후보: 기존 고정음(1.5초 동안 12 cent 미만) 검사로 확인
3. 청취 검수표: ① 셔플 느낌 ② 색소폰·블루스 기타·깊은 베이스 ③ 독창만 나오는지(합창·겹창 없음) ④ 고역 쇳소리·삐 소리 ⑤ 호흡·꺾기 자연스러움 ⑥ 가사 정확도

## 5. 위험

- LM 4B는 vllm 백엔드로 먼저 시도하고 실패하면 pt로 재시도함. pt는 더 느려 시간이 늘 수 있음 [추정].
- K01 때 LM 세부값(온도 등)과 `use_cot_*` 설정은 전달받지 못해 ACE-Step 기본값을 씀. 다르면 결과가 K01과 다르게 나올 수 있음 [미확인].
