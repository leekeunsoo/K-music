# K-MUSIC 자동 음질 검사기 + 음향 보정기 (`kmusic_qc` v0.2.0)

생성된 음원 한 곡을 CPU로 검사해 **합격 / 불합격 / 사람 확인 필요**로 판정하고,
항목별 실측값·의심 구간을 JSON과 Markdown 보고서로 남깁니다. GPU·유료 서비스를 쓰지 않으며 원본 음원은 읽기만 합니다.

## 검사 항목

| 항목 | 무엇을 재나 | 필요한 입력 |
|---|---|---|
| 클리핑 및 음량 | 연속 풀스케일 표본, 트루피크(4배 오버샘플링), 통합 LUFS, 음량 범위 | 음원 |
| 고정 고역 잡음 | 2~8kHz에서 같은 주파수에 1초 이상 머무는 좁은 봉우리(주변보다 18dB↑). 공통 기본음(예: 880Hz 계열) 추정, 보컬·반주 어느 쪽에 있는지 | 음원 (분리 음원 있으면 위치까지) |
| 보컬·반주 충돌 | 노래 구간 1~4kHz 보컬-반주 차이 중앙값, 보컬 우위 3dB 미만 프레임 비율, 묻히는 2초 구간 | 분리 보컬·반주 |
| 과도한 잔향 | 프레이즈 끝 0.1~0.4초 잔류, T20 방식 추정 T60, 분리 보컬 좌우 퍼짐 | 분리 보컬 |
| 중복 보컬 의심 구간 | 1초 창마다 배음 밖 에너지, 좌우 퍼짐, 음높이 추적 실패율. 2개 이상 걸리면 의심 | 분리 보컬 |
| 기준 음원 대비 선율 유사도 | 기준 보컬 8초 조각을 검사 음원에서 찾아(부분 DTW) 1반음 이내 일치율. 조옮김·빠르기 변화 허용, 역순 대조로 '우연 수준'을 빼서 0~1 점수 | 기준 음원(+분리 보컬) |
| 한국어 가사 누락·반복·음절 밀집 | 프레이즈별 음절 핵 수로 초당 음절, 연속 프레이즈 반복, 가사 음절 수 대비 비율. 음성 인식 모델이 있으면 가사 줄 단위 누락·반복 | 분리 보컬, 선택: 가사 파일·음성 인식 모델 |

## 판정 규칙

- 기준값은 `kmusic_qc/thresholds.toml` 한 곳에 있고, 항목마다 `validated`(확정 기준 여부)와 근거가 적혀 있습니다.
- **확정 기준(validated=true)을 넘을 때만 불합격**입니다. 지금 확정 기준은 디지털 클리핑과 트루피크 0dBTP 초과, 두 개뿐입니다.
- 나머지는 모두 **잠정 기준**입니다. K01(기준 음원)·K04(청취 불합격) 실측 사이에서 정했고, 넘으면 **사람 확인 필요**로만 표시합니다.
- 입력이 없어 못 한 검사는 "검사 불가"로 표시하고, 전체 판정은 최소 "사람 확인 필요"가 됩니다.
- 전체 판정: 불합격이 하나라도 있으면 불합격 → 아니면 사람 확인 필요/검사 불가가 있으면 사람 확인 필요 → 모두 합격이면 합격.
- 청취 판정이 쌓이면 `calibrate`로 기준 후보를 계산하고, 사람이 확인한 뒤 `thresholds.toml`을 고칩니다. 충분히 맞는다고 확인된 항목만 `validated = true`로 바꿉니다.

## 설치

```bash
cd qc
pip install -r requirements.txt            # 필수
pip install -r requirements-optional.txt   # 자동 분리(--separate), 음성 인식, 테스트
```
`ffmpeg`가 있으면 MP3 읽기가 안정적입니다.

## 실행

```bash
cd qc
# 1) 분리 음원이 이미 있을 때
python -m kmusic_qc check K04.wav --vocals K04_vocals.wav --inst K04_inst.wav \
    --reference K01.mp3 --ref-vocals K01_vocals.wav --out reports/

# 2) 분리까지 자동으로 (audio-separator, CPU, 220초 곡 약 2분)
python -m kmusic_qc check K04.wav --separate --reference K01.mp3 --out reports/

# 3) 가사 파일·음성 인식까지
python -m kmusic_qc check K04.wav --separate --lyrics lyrics.txt --asr-model small --out reports/

# 여러 곡 비교표, 기준값 후보 계산
python -m kmusic_qc compare reports/K01_qc.json reports/K04_qc.json
python -m kmusic_qc calibrate --good reports/K01_qc.json --bad reports/K04_qc.json
```

종료 코드: 0 합격, 1 사람 확인 필요, 2 불합격. `--only tonal_noise,vocal_masking`로 일부만 검사할 수 있습니다.

가사 파일 형식: UTF-8 텍스트, 한 줄에 한 소절. `[Verse]` 같은 태그 줄은 무시하고, 괄호 `( )` 안은 코러스로 보고 음절 수 비교에서 뺍니다.

## 보정기 (fix): 검사 → 보정 → 재검사

```bash
# A(음량만) / B(고정 고역 배음 동적 노치) / C(B + 반주 1~4kHz -2.5dB, 보컬 3.2kHz +1.5dB) WAV 24bit + MP3 320k
python -m kmusic_qc fix K04.wav --separate --tone-base 880.4 --check --reference K01.mp3 --out fix_out/
```
- `--tone-base`를 빼면 검사기의 고정 고역 검출로 기본음을 자동 추정합니다 (K04는 441.5Hz가 잡혀 880.4Hz 지정 결과와 다름. 검증된 값은 880.4).
- 세 파일 모두 같은 통합 음량(-14 LUFS)으로 게인만 맞춥니다. 리미터·압축 없음.
- C는 분리 음원으로 곡을 다시 섞지 않고 "바꿀 양"만 원본에 더합니다 (분리 손상 최소화).
- 잔향·겹창은 줄이지 않습니다. 보컬 발성·호흡은 후처리 범위 밖입니다.
- `--check`를 주면 A·B·C를 다시 검사해 비교표를 출력합니다.

## 가사 검사기 연동 (기존 Whisper large-v3)

`kmusic_qc/asr.py`가 인터페이스입니다. 이 검사기는 모델을 직접 받거나 실행하지 않습니다.

```bash
# 기존 large-v3 검사기(GPU)가 만든 받아쓰기 JSON 을 넘김 (권장)
python -m kmusic_qc check K04.wav --separate --lyrics lyrics.txt --asr-json K04_whisper.json
# 같은 기계에 모델이 캐시돼 있을 때 직접 실행 (로컬 캐시만, 새 다운로드 안 함)
python -m kmusic_qc check K04.wav --separate --lyrics lyrics.txt --asr-model transformers:openai/whisper-large-v3
```
받아쓰기 JSON 형식은 `asr.py` 맨 위 설명 참고 (`segments[].start/end/text`, `words`는 선택, `{"text": ...}`만 있어도 됨).
결과: 가사 줄 누락, 가사보다 더 많이 불린 줄(반복), 한글 문자오류율(CER, 기존 게이트와 같은 지표), 받아쓰기 기준 초당 음절.
새 백엔드는 `transcribe(audio, sr) -> list[Segment]`만 구현하면 됩니다.

## 엔진에서 쓰기 (파이썬 API)

```python
import sys; sys.path.insert(0, "qc")
from kmusic_qc import check
from kmusic_qc.report import save

res = check("out/song.wav", separate_stems=True, reference="ref/K01.mp3")
save(res, "out/qc")                 # song_qc.json, song_qc.md
if res["overall"] == "FAIL":        # PASS / REVIEW / FAIL
    ...                             # 재생성 또는 보류

from kmusic_qc.fix import FixParams, fix
rep = fix("out/song.wav", "out/fixed", separate_stems=True, params=FixParams(tone_base_hz=880.4))
rep.files["C"]["wav"]               # 보정본 경로
```

결과 사전의 `checks[*].segments`에 의심 구간(초)이 들어 있어, 보정 단계(노치 필터·반주 감쇠 등)가 같은 구간을 바로 쓸 수 있습니다.

## 테스트

```bash
cd qc && python -m pytest -q
```
합성 신호로 각 검사·보정기·가사 연동을 확인하는 21개 테스트. 실제 음원 시험 결과는 [TEST_RESULTS.md](TEST_RESULTS.md).

## 한계 (추정과 실측 구분)

- 모든 수치는 **측정값**이고 청취 판정이 아닙니다. 보컬·반주 충돌, 잔향, 중복 보컬은 분리 음원으로 재므로 분리 누출만큼 오차가 있습니다.
- 잠정 기준은 곡 2개(K01·K04)로 정해서 통계적 근거가 없습니다. K02는 기준을 정하는 데 쓰지 않은 확인용입니다.
- 음절 수는 모음 에너지 봉우리로 낸 추정치입니다. 가사 내용(누락·반복)은 음성 인식 받아쓰기가 있어야 제대로 판단할 수 있습니다.
- 분리 기반 항목은 같은 곡도 분리할 때마다 1~2dB, 5%p 정도 흔들립니다 (TEST_RESULTS.md).
- 고정 고역 성분은 지속음 악기와 모양이 같아 측정만으로 잡음이라고 단정하지 않습니다.
