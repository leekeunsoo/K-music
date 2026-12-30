# 마지막에 소리로 바꾸는 부품 (남의 것)

| 항목 | 값 |
| --- | --- |
| 정확한 이름 | `nvidia/bigvgan_v2_44khz_128band_512x` (BigVGAN v2, 1억 2,200만 개 값) |
| 만든 곳 | NVIDIA |
| 쓰는 판 | `95a9d1dcb12906c03edd938d77b9333d6ded7dfb` (2024-09-05) |
| 가중치 파일 | `bigvgan_generator.pt`, sha256 `d9fe7ec6bd0b44ed9d66973d5012d8181c1570b01e5c72df51973e241dccd357` |
| 설정 파일 | `config.json`, sha256 `65b7f487bfaf15256056a75f6667ef5f640214c981922a111927873705ea4ddb` |
| 가중치 이용 조건 | MIT. [모델 페이지](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x)의 license가 mit이고, 같은 저장소의 LICENSE가 MIT 전문 (2026-12-30 확인) |
| 상업 이용 | 가능. NVIDIA 모델 설명서(`nv-modelcard++/overview.md`)에 "This model is ready for commercial use."라고 적혀 있음 |
| 지킬 것 | 부품이나 그 일부를 남에게 줄 때 저작권 표시와 MIT 전문을 함께 넣기 |

**남은 위험:** NVIDIA는 이 부품을 AudioSet, GTZAN, MusicNet, VCTK 등 여러 공개 자료로 학습했다고 적었다. 그 자료 하나하나의 권리는 우리가
확인하지 않았다. MIT는 보증이 없는 조건이므로 문제가 생겨도 NVIDIA가 책임지지 않는다.
이 부품은 노래를 짓거나 부르지 않고, 우리 모델이 만든 밑그림을 소리로 바꾸기만 한다.

**우리 것으로 바꾸는 길:** 허락된 가창 자료가 생기면 같은 규격(44.1kHz, 128밴드, 512홉)으로 직접 학습해 바꾼다. 아직 만들지 않았다.
