# K-COMPOSE: 자체 작곡·멜로디 엔진 (1단계)

한국어 가사를 넣으면 짜임, 화음, 리듬, 가락을 지어 악보로 내보냅니다. CPU만 쓰고, 외부 음악 생성 서비스나 학습 자료, 남의 곡은 쓰지 않습니다. 작곡 규칙과 계산은 모두 이 폴더의 코드에 있습니다.

```bash
pip install -r requirements.txt
python3 compose.py songs/첫차가올때까지.txt out/ --style trot --mode minor --seeds 1-8 --keep 3   # 악보만, 10초쯤
python3 compose.py songs/돌담에기대어.txt out/ --style ballad --voice 여 --seeds 1 --band ../band_engine --instruments 악기폴더   # MP3까지
python3 sheet.py out/돌담에기대어_1        # 가사가 붙은 악보 PDF (abcm2ps, librsvg2-bin, fonts-nanum)
python3 -m pytest tests
```

`--band`에는 자체 반주 엔진 K-BAND(PR 8, 커밋 caf481d 이후) 폴더를, `--instruments`에는 그 엔진의 `get_instruments.sh`로 받은 악기 폴더를 줍니다.

| 파일 | 하는 일 |
|---|---|
| `kcompose/form.py` | `[Verse 1]`, `[후렴]` 같은 표시로 짜임을 정하고 줄마다 두 마디를 준다 |
| `kcompose/k_lyric.py` | 가사의 발음, 낱말 경계, 쉬어도 되는 자리 (K-SINGER의 것과 같은 파일) |
| `kcompose/rhythm.py` | 부분마다 리듬 틀을 짓고, 낱말 첫 글자는 센박, 줄 끝은 길게 놓이게 맞춘다 |
| `kcompose/harmony.py` | 부분의 역할에 맞는 화음 진행 |
| `kcompose/melody.py` | 화음, 음 사이 거리, 앞줄 되받기, 절정, 마침을 따져 가락을 찾는다 |
| `kcompose/critic.py` | 뻔히 나쁜 가락을 거르는 채점 |
| `kcompose/parts.py` | 전주와 간주, 노래 사이 가락, 현의 대선율, 마지막 후렴 전조 |
| `kcompose/export.py` | 아래 악보 파일들 |
| `listen.py` | 가락을 색소폰(남, 기존 음색)이나 바이올린(여, 실제 녹음)으로 연주하고 반주와 섞는다 |

## 나오는 파일

- `반주악보.json`: K-BAND 악보. 되풀이되는 부분은 `절1`, `절2`처럼 번호가 붙고 `kind`에 번호 없는 이름, `key`에 그 부분의 조(전조 반영)가 있습니다. `vocal`은 노래가 차지하는 자리 `[박, 길이, 음, 글자, 창법]`입니다.
- `가창악보.json`: K-SINGER 악보(초, MIDI 번호, 글자 번호, 창법)
- `악보.abc`, `가락.mid`, `작곡기록.json`(조, 빠르기, 화음, 씨앗). 같은 가사와 설정, 씨앗이면 같은 곡이 나옵니다.

## 한계

- 사람 목소리는 내지 않습니다.
- 채점은 악보만 보고 합니다. 좋은 노래인지는 귀로 정합니다.
- 세상에 나온 곡과 비슷한지는 검사하지 못합니다. 발매 전에 따로 확인해야 합니다.
- 4/4 박자, 한 글자에 한 음만 짓습니다. 꺾기는 음표가 아니라 창법 표시로 남깁니다.
- 숫자와 영어 가사는 소리 나는 대로 한글로 적어야 합니다.
