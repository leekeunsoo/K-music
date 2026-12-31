# K-BAND: 독립 반주·편곡 엔진

직접 쓴 악보(코드 진행과 가락)를 받아 트로트·발라드 반주를 완곡 길이로 만듭니다. CPU만 쓰고, 음악 생성 모델이나 학습 데이터는 쓰지 않습니다.

```bash
apt-get install fluidsynth ffmpeg musescore-general-soundfont-lossless
pip install -r requirements.txt
bash get_instruments.sh ~/inst                              # 녹음 악기 받기 (약 9GB, 저장소에는 넣지 않음)
python make.py songs/ballad_full.json ~/inst out/           # 3분 46초 곡에 약 1분 35초 (CPU 4개)
python make.py songs/ballad_full.json ~/inst out/ --voice 노래.wav   # 노래를 얹고, 노래하는 동안 반주를 비켜 준다
python -m pytest tests                                      # 악기 없이도 돌아감
```

| 파일 | 하는 일 |
|---|---|
| `songs/*.json` | 악보. `_full`이 완곡 |
| `kband/arrange.py` | 구간 세기에 따라 드럼·베이스·기타·피아노·현·금관 연주를 만든다 |
| `kband/players.py` | 여섯 줄을 짚어 긁는 통기타, 여러 자리가 겹쳐 내는 현과 금관, 전기기타 |
| `kband/sampler.py` | 피아노, 베이스, 드럼, 독주 악기 (「하늘에 닿는 길」 작업에서 가져옴) |
| `kband/realise.py` | 트랙마다 악기를 골라 연주. 연주가 그대로면 다시 만들지 않는다 |
| `kband/mix.py` | 음색, 울림, 악기별 수정, 노래 자리, 마스터링 |
| `kband/check.py` | 크기, 최고점, 구간 차이, 화음 충돌 검사 |
| `instruments.json`, `sampled_instruments.json` | 악기 권리 대장. 허용으로 적힌 것만, 적힌 커밋이나 내용 그대로일 때만 쓴다 |

## 악보 쓰는 법

- 코드: `|`로 마디를 나눕니다. `D/F#`는 낮은음이 F#인 D입니다.
- 가락: `A5/1`은 한 박, `r/.5`는 반 박 쉼, 끝의 `~`는 꺾는 꾸밈음(아코디언)입니다. 한 마디가 4박이 아니면 오류가 납니다.
- `form`: 구간을 되풀이하는 차례. `transpose`로 조를 올리고 `energy`로 세기를 바꿉니다.
- 구간의 `kind`는 편성을 고르는 이름(전주, 절, 올림, 후렴, 간주, 맺음)이고, `key`는 그 구간의 조입니다. 이름이 `후렴2`여도 `kind`가 `후렴`이면 후렴으로 연주합니다.
- `edits`: 한 악기만 고치기. 예) `{"track": "strumL", "sections": ["후렴"], "gain": -3}`, `{"track": "harp", "mute": true}`

## 악기 권리

녹음 악기는 CC0이고, 피아노(Salamander)만 CC BY 3.0이라 **발표할 때 "Salamander Grand Piano V3: Alexander Holm, CC BY 3.0"을 적어야 합니다.**
색소폰·박수·탬버린·셰이커는 VCSL, 아코디언은 FreePats Button Accordion HN 녹음이며 둘 다 CC0입니다. 드럼 아래에 옅게 깔린 울림과 스네어 쇠줄 소리는 녹음이 아니라 코드로 계산합니다. 출처를 다 확인하지 못했던 MuseScore General은 이제 곡에 쓰이지 않습니다.

## 한계

- 4박자 곡만 됩니다. 코드와 주요 가락은 사람이 악보에 써야 합니다.
- 노래를 얹는 자리는 시험 신호로만 확인했고, 실제 노래로는 아직 해 보지 않았습니다.
- 검사표는 고장을 찾는 용도입니다. 음악의 좋고 나쁨은 귀로 정합니다.
