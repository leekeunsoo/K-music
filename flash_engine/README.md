# 새 엔진 (ACE Music v1 Flash)

곡 목록(JSON)을 넣으면 우리 GPU 서버에서 FLAC과 설정, 악보를 만드는 스크립트입니다.
2026-12-27에 `jobs/합격_바람이쉬어가는길.json`으로 만든 곡이 사용자 청취 합격을 받았습니다.

## 사용

    bash setup_and_run.sh jobs/합격_바람이쉬어가는길.json /workspace/outputs/새폴더

- NVIDIA GPU 24GB 이상, CUDA 13을 지원하는 드라이버, 컨테이너 디스크 60GB 이상이 필요합니다.
- RunPod A40에서 설치 약 4분, 준비 약 3분 30초, 3분 30초짜리 곡 하나에 약 2분이 걸렸습니다.
- 같은 이름의 FLAC이 출력 폴더에 있으면 건너뜁니다. 합격본을 덮어쓰지 않습니다.
- 끝나면 서버를 직접 꺼야 요금이 멈춥니다.

## 요청 항목

`name`을 뺀 나머지는 엔진의 `POST /api/sessions`에 그대로 전달됩니다.

| 항목 | 뜻 |
|---|---|
| `caption` | 곡 설명(영어). 장르, 목소리, 악기, 믹스 |
| `plan_caption` | 엔진이 스스로 다시 쓰는 편곡 설명을 직접 지정 |
| `lyrics` | `[Verse 1 - ...]` 같은 구간 표시가 든 가사 |
| `duration`, `bpm`, `seed`, `language` | 길이(초), 빠르기, 시드, 언어 |
| `abc` | 악보를 먼저 만들고 부르게 함 |
| `score`, `score_semitones` | 저장된 악보의 멜로디를 다시 쓰고 조를 옮김 |

`plan_caption`을 비워 두면 엔진이 설명을 새로 씁니다. 합격곡에서는 이 과정에서 `baritone`이 빠지고
`distorted power-chord guitars` 같은 요청하지 않은 말이 들어갔습니다. 분위기를 지켜야 하면 직접 지정하세요.

## 라이선스 주의

모델 이용 조건은 [ACE Music v1 Flash 저장소](https://github.com/ACE-Music/ACE-Music-V1-Flash)에 있습니다.
2026-12-27에 확인한 내용이며, 서비스로 내놓기 전에 다시 확인해야 합니다.

- 만든 곡을 다른 음악 모델의 학습에 쓸 수 없습니다.
- 다른 사람에게 음악 생성 서비스로 제공하려면 별도 서면 허가가 필요합니다.
- 실제 가수를 흉내 내는 데 쓸 수 없습니다.
