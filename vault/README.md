# K-MUSIC 보관함: GPU 저장 → 자동 종료 → 휴대폰 원클릭 (Claude 교차 검토안)

작성 2026-12-14 · 대상: ChatGPT 교차 검증용 · 결제 0원 기준

## 0. 먼저 밝혀 둘 사실 (검증 범위)

- `gpu/vault_upload.py`, `gpu/shutdown_gate.py`, Netlify 사이트 코드는 **GitHub 저장소(leekeunsoo/k-music)에 없습니다.** 저장소에는 README와 브라우저 작곡 앱(index.html)만 있습니다. 그래서 기존 두 파일을 줄 단위로 대조하지는 못했고, 아래 9절의 **대조 체크리스트**로 대신합니다. 원본을 올려 주면 직접 대조하겠습니다.
- 참고한 것은 프로젝트에 올라온 `KMUSIC_Handover_2026-12-12.md`(인계서)와 Netlify·Runpod 공식 문서입니다.
- 이 폴더의 코드는 **로컬 모의 환경에서만** 실행 검증했습니다(Netlify Blobs를 메모리 모의 객체로 대체). 실제 Netlify·Runpod·휴대폰에서는 아직 검증하지 않았습니다. 그래서 "성공"이 아니라 "로컬 시험 통과"로만 표시합니다. 실제 검증 순서는 7절에 있습니다.

## 1. 현재 구조의 근본 문제 (공식 문서로 확인한 것 위주)

| # | 문제 | 근거 | 영향 |
|---|---|---|---|
| 1 | **일반 Netlify Function은 63MB를 한 번에 주고받을 수 없음.** 버퍼 응답·요청 6MB(바이너리는 Base64로 실효 약 4.5MB), 스트리밍 응답 20MB 한도 | Netlify Functions 설정 문서 | 63MB WAV 전송이 성공했다면 함수가 아닌 다른 경로(엣지 함수 또는 Blobs API 직접 호출)를 썼다는 뜻. **어떤 경로였는지 확인 필요** |
| 2 | **GPU에서 Blobs API를 직접 쓰려면 Netlify 개인 액세스 토큰(PAT)이 필요**하고, 이 토큰은 계정 전체 권한 | Netlify Blobs 문서 (`getStore(name,{siteID, token})`) | 만약 63MB 시험이 PAT로 됐다면, Pod에 계정 전체 키를 두는 구조 → "인증키 외부 노출 금지"에 사실상 위배. **쓰기 전용 업로드 키로 교체 권장** |
| 3 | `getDeployStore`(배포 단위 저장소)를 쓰면 배포 삭제 시 데이터도 삭제 | Netlify Blobs 문서 | 미해결 4번(재배포 후 유지)의 핵심 확인 포인트. **반드시 `getStore`(사이트 전체) 사용** |
| 4 | **무료 플랜 300크레딧/월, 소진 시 모든 사이트 정지("Site not available")**. 운영 배포 1회 15크레딧, 대역폭 1GB당 20크레딧 | Netlify 크레딧 요금 문서 | 운영 배포 20번이면 한 달 크레딧 소진. WAV(63MB) 1회 다운로드 ≈ 1.26크레딧. **재생은 MP3, WAV는 필요할 때만** |
| 5 | Runpod **Stop 시 컨테이너 디스크는 지워지고 `/workspace`만 남음**. Stop 중에도 볼륨 저장료는 계속 부과 | Runpod Pod lifecycle 문서 | "실패 시 /workspace에 보존" 설계는 맞음. 단 생성 결과가 `/tmp`, `/root` 등에 있으면 사라짐 |
| 6 | **Pod 안의 종료 장치는 자기가 꺼졌는지 확인할 수 없음**(꺼지면 프로세스도 사라짐). 장치가 멈추거나 오류로 죽으면 GPU 요금이 계속 나감 | 구조적 한계 | **Pod 밖 감시 장치가 필수**. 새 서비스 없이 기존 Netlify의 예약 함수로 해결 가능 |
| 7 | 인증이 두 곳으로 나뉨: 기존 주력 사이트는 ChatGPT Sites(`*.chatgpt.site`, ChatGPT 로그인 기반 소유자 전용, 인계서상 Google 로그인 오류 이력) + 새 Netlify | 인계서 16·18절 | 휴대폰 인증 실패의 주원인으로 추정(확인 필요). 휴대폰용 경로를 **하나로 통일**하는 것이 단순화의 핵심 |
| 8 | 휴대폰 쪽 흔한 실패: 카카오톡·Gmail 안의 미리보기 브라우저는 쿠키 저장소가 따로임. Chrome과 삼성 인터넷도 서로 다름. 다운로드 관리자는 페이지 쿠키 없이 파일을 다시 요청하기도 함 | 브라우저 동작 | "등록했는데 또 인증하라고 함"의 전형. **링크 자체에 서명**을 넣으면 쿠키와 무관하게 받아짐 |
| 9 | 기존 합격 원본은 Runpod 볼륨(CA-MTL-1)에 있고, 인계서상 이 데이터센터는 S3 API 목록에 없어 GPU를 끈 상태로는 꺼낼 수 없음 | 인계서 | 미해결 3번은 **1회 Pod 가동(소유자 승인 필요)** 없이는 해결 불가 |

## 2. 제안 구조 (새 서비스 0개, 결제 0원)

```
[Runpod Pod]                                   [기존 Netlify 사이트]                    [휴대폰]
 run_song.sh                                    
  ├ shutdown_gate.py (1차 종료) ──stop──▶ Runpod API
  ├ 생성 → /workspace/outputs/<곡>/
  └ vault_push.py ──3MB 조각+SHA──▶ /api/vault/upload (쓰기 전용 키)
                                     └ Blobs: parts/… , manifest/<곡>(확정 후 수정 불가)
                                    /api/pair (최초 1회 암호) ──400일 쿠키──▶ Chrome
                                    /api/vault/list ──12시간 서명 링크──▶  ▶ 재생 / 받기
                                    /v/<곡>/<파일> (엣지, Range 지원, 크기 한도 없음)
                                    runpod-watchdog (15분마다, 2차 종료) ──stop──▶ Runpod API
```

핵심 결정 네 가지

1. **조각 저장(3MB)**: 함수 한도(6MB)를 확실히 피하고, 조각마다 SHA-256을 확인하며, 실패한 조각만 재전송합니다. 같은 조각 구조 덕분에 휴대폰 재생에 필요한 Range(구간 요청)도 정확히 처리합니다.
2. **키 3개를 역할별로 분리**
   - `VAULT_UPLOAD_KEY`: GPU에만. **쓰기만** 가능, 읽기·목록·삭제·확정된 곡 덮어쓰기 불가. 유출돼도 기존 음원은 안전.
   - `VAULT_SIGNING_KEY`: Netlify에만. 쿠키·링크 서명용.
   - `OWNER_PASS_HASH`: Netlify에만. 암호 원문이 아닌 scrypt 해시.
   - Netlify 계정 토큰(PAT)은 **어디에도 두지 않음**.
3. **최초 1회 인증**: 휴대폰 Chrome에서 소유자 암호 1회 → 서명된 HttpOnly 쿠키 400일(Chrome 상한). 이후 홈 화면 아이콘 한 번으로 열림. 분실 시 "기기 폐기" API로 즉시 무효화. 암호 오답은 시간당 10회 제한.
4. **이중 종료**: Pod 내부 gate(영수증 확인·유휴·최대시간) + Pod 외부 Netlify 예약 함수(최대 가동시간 초과 시 Stop). **두 장치 모두 Stop만 호출하고 Terminate 코드는 없음.**

## 3. 파일 목록

| 파일 | 역할 |
|---|---|
| `netlify/lib/common.mjs` | 서명·검증 공통 (Web Crypto) |
| `netlify/functions/vault-upload.mjs` | GPU 업로드: 조각 저장 → 서버 SHA 재계산 → 확정(onlyIfNew) |
| `netlify/functions/vault-auth.mjs` | 최초 1회 기기 등록, 기기 확인, 기기 폐기 |
| `netlify/functions/vault-list.mjs` | 곡 목록 + 서명 링크, 서버측 무결성 재검사 |
| `netlify/edge-functions/vault-file.js` | 서명 링크로 큰 파일 스트리밍, Range 지원 |
| `netlify/functions/runpod-watchdog.mjs` | 15분 주기 외부 감시 (처음엔 기록만 하는 DRY_RUN) |
| `public/vault.html`, `manifest.webmanifest` | 휴대폰 화면: 등록·재생·받기·앱 내 저장(대안)·무결성 |
| `gpu/vault_push.py` | Pod → 보관함 업로드 + 3단계 검증 + 영수증 |
| `gpu/shutdown_gate.py` | Pod 내부 자동 정지 |
| `gpu/run_song.sh` | 생성→저장→정지 한 번에 (생성 명령만 교체) |
| `tools/make_secrets.py` | 키·암호 해시 생성 (소유자 PC에서 1회) |

## 4. 성공 판정 기준 (vault_push.py)

세 가지를 **모두** 통과해야 영수증을 쓰고, 영수증이 있어야 gate가 "저장 완료 후 정지"를 합니다.

1. 조각마다 서버가 SHA-256을 계산해 GPU 값과 일치
2. 서버가 저장된 조각 전체를 다시 읽어 파일 전체 SHA-256과 크기 일치
3. **휴대폰과 같은 `/v/` 경로로 실제 다운로드**해 SHA-256 일치

하나라도 실패하면 영수증 없음 → gate는 업로드 성공으로 보지 않고, 최대시간에 정지만 합니다. 로컬 파일은 어떤 경우에도 삭제하지 않습니다.

## 5. 적용 명령

### 5-1. 소유자 PC (1회)
```bash
python3 tools/make_secrets.py      # 암호 입력 → 키 3개 화면 출력 (파일 저장 안 함)
```
출력값은 채팅·문서·저장소에 붙여 넣지 마세요.

### 5-2. Netlify (기존 사이트에 병합)
1. 이 폴더의 `netlify/`, `public/vault.html`, `public/manifest.webmanifest`, `package.json`의 `@netlify/blobs` 의존성을 기존 사이트 저장소에 합칩니다. 기존 `netlify.toml`이 있으면 `functions`/`edge_functions` 경로만 맞춥니다.
2. Netlify 화면 → Project configuration → Environment variables에 다음을 추가하고 "Contains secret values"를 체크합니다.
   - `VAULT_UPLOAD_KEY`, `VAULT_SIGNING_KEY`, `OWNER_PASS_HASH`
   - `RUNPOD_API_KEY` (외부 감시용. Runpod에서 가능하면 최소 권한 키 발급)
   - `WATCHDOG_MAX_MINUTES=120`, `WATCHDOG_POD_IDS=<K-MUSIC Pod ID>`, `WATCHDOG_DRY_RUN=1`
3. 배포는 **한 번에 모아서** 합니다(운영 배포 1회 = 15크레딧).

### 5-3. Runpod
1. 콘솔 → Secrets에 `vault_upload_key` 생성 (값 = `VAULT_UPLOAD_KEY`).
2. Pod(또는 템플릿) 환경변수:
   - `VAULT_UPLOAD_KEY = {{ RUNPOD_SECRET_vault_upload_key }}`
   - `VAULT_URL = https://<사이트>.netlify.app`
3. `gpu/` 세 파일을 `/workspace/riks/`에 복사. `RUNPOD_POD_ID`, `RUNPOD_API_KEY`(Pod 범위)는 Runpod이 자동으로 넣어 줍니다.
4. 사용: `bash /workspace/riks/run_song.sh <곡ID> "<제목>"`

## 6. 로컬 시험 결과 (2026-12-14, 모의 Blobs)

| 항목 | 결과 |
|---|---|
| 다운로드 검증은 생략 옵션 없음(생략 시 성공 영수증 불가) |  적용 |
| 10MB WAV + 1.2MB MP3 업로드, 조각/서버 재계산/다운로드 3단계 SHA 일치, 영수증 기록 | 통과 |
| 확정된 곡에 재업로드 시도 | 409 차단 (덮어쓰기 불가) |
| 잘못된 업로드 키 | 401 |
| 암호 오답 / 정답 등록 / 쿠키 Secure·HttpOnly·400일 | 401 / 등록 / 확인 |
| 조각 경계를 넘는 Range 6종(앞·중간·경계·끝·접미사·열린 구간) 바이트 일치, 206·Content-Range | 통과 |
| 서명 변조·다른 파일에 재사용·만료 링크 | 모두 403 |
| 서버측 무결성 재검사 | 일치 |
| 위조 쿠키 / 폐기된 기기 | 미등록 / 401 |
| 오답 10회 후 정답 | 429 (1시간 잠금) |
| gate: 영수증 확인 후 정지 / 영수증 없이 최대시간 정지 (DRY-RUN) | 통과, 미업로드 곡 목록 기록 |
| 감시: 130분 가동 Pod만 정지 대상, 10분·EXITED는 제외, DRY_RUN=1은 호출 없음, 0이면 `/pods/{id}/stop` 1회 | 통과 |

**실제 환경 미검증 항목**: Netlify 엣지 함수의 63MB 스트리밍(엣지 CPU 50ms 한도 안에서 되는지), 실제 Blobs 속도, Runpod Pod 범위 키로 Stop이 되는지, 휴대폰 실기기 저장·재생.

## 7. 실제 검증 순서 (GPU 비용이 드는 단계는 마지막, 각각 통과 기준 명시)

| 단계 | 방법 | 통과 기준 | GPU 비용 |
|---|---|---|---|
| V1 배포 | 5-2 후 `https://<사이트>/api/me` | `{"paired":false}` | 0 |
| V2 1회 인증 | 휴대폰 **Chrome 주소창에 직접** `/vault.html` → 암호 → 홈 화면에 추가 → 브라우저 완전 종료 후 아이콘으로 재실행 | 암호 재요구 없음 | 0 |
| V3 실서버 업로드 | **소유자 PC에서** 기존 63MB WAV와 MP3로 `VAULT_URL=… VAULT_UPLOAD_KEY=… python3 gpu/vault_push.py --song test-pc-01 a.wav a.mp3` | `[성공] 영수증` | 0 |
| V4 휴대폰 | 재생(MP3)·중간 탐색·WAV 받기·파일 크기 확인·"무결성" | 재생·탐색 정상, 크기 일치, "무결성 일치" | 0 |
| V5 재배포 유지 | 사소한 수정으로 1회 재배포 후 V4 반복 | 같은 곡 그대로 재생·일치 | 0 (15크레딧) |
| V6 외부 감시 | 15분 후 휴대폰 상단 "GPU 감시 마지막 실행" 표시 / Netlify 함수 로그 | 실행 시각 갱신, Pod 상태 표시 | 0 |
| V7 Stop 장치 | (소유자 승인 후) Pod 시작 직후 `python3 /workspace/riks/shutdown_gate.py --hard-min 0` | Runpod 콘솔 EXITED, 다음 감시 기록도 EXITED | 수 분 |
| V8 전체 흐름 | `run_song.sh`로 짧은 곡 1회 | 영수증 → 자동 정지 → GPU 끈 상태로 휴대폰 재생·다운로드 | 1곡분 |
| V9 감시 실전 | V7 통과 후 `WATCHDOG_DRY_RUN=0` | 이후 최대시간 초과 Pod 자동 정지 기록 | 0 |

V3에서 엣지 다운로드가 실패하면(엣지 CPU 한도 등) 휴대폰 화면의 **"앱 내 저장"** 버튼이 같은 링크를 페이지 안에서 받아 저장하는 대안입니다. 그래도 안 되면 그 결과를 알려 주세요. 조각별 다운로드 방식으로 바꾸겠습니다.

## 8. 비용 추정 (Netlify 무료 300크레딧/월 기준, 공식 단가로 계산)

| 항목 | 크레딧 |
|---|---|
| 운영 배포 1회 | 15 |
| WAV 63MB 다운로드 1회 | 약 1.26 |
| MP3 약 9MB 재생 1회 | 약 0.18 |
| 감시 함수(15분×월 2,880회) | 함수 컴퓨트 1GB-시간당 10크레딧. 1회 1초 미만이면 월 약 8 이하 (실측 필요) |
| Blobs 저장 | 공식 문서에 단가 미기재 → **사용량 화면에서 확인 필요** |

GPU: 업로드 3단계 검증은 63MB 기준 수십 초~수 분(실측 필요). A40 $0.59/h(인계서 이력) 기준 5분 ≈ $0.05. 외부 감시 주기가 15분이라 최악의 초과 가동은 최대시간 + 15분.

## 9. 기존 vault_upload.py / shutdown_gate.py 대조 체크리스트 (ChatGPT 확인용)

1. Netlify에 무엇으로 인증하나? 계정 PAT이면 교체 대상.
2. `getStore`인가 `getDeployStore`인가? (후자면 재배포·배포 삭제 시 데이터 위험)
3. 63MB를 한 번에 보내나 조각으로 보내나? 함수 경유라면 6MB 한도와 어떻게 맞췄나?
4. 성공 판정이 HTTP 200만인가, 서버측 SHA-256 재계산까지인가, 실제 다운로드 경로 검증까지인가?
5. 이미 저장된 곡을 덮어쓸 수 있나? (합격 음원 보호: 확정 후 불가여야 함)
6. 실패 시 로컬 파일을 지우거나 옮기는 코드가 있나? (없어야 함)
7. 결과물 경로가 `/workspace` 아래인가?
8. 종료 API: `rest.runpod.io/v1/pods/{id}/stop` / `api.runpod.io/v2/pods/{id}/action` / `runpodctl` 중 무엇이고, 실패 시 재시도와 기록이 있나? `terminate` 호출 경로가 하나라도 있나?
9. 종료 장치가 업로드 실패·생성 멈춤·장치 자체 오류일 때도 최대시간에 반드시 정지하나?
10. Pod 밖에서 정지를 확인·강제하는 장치가 있나?

## 10. 소유자 결정이 필요한 것

- **휴대폰 경로 통일**: 휴대폰 재생·다운로드는 Netlify 보관함 하나로 통일하고, ChatGPT Sites는 작곡·생성 화면으로만 쓰는 것을 권장합니다. 두 곳에 같은 음원을 이중 보관하면 인증과 비용이 둘로 갈라집니다.
- **기존 합격 원본 이전**: Runpod 볼륨의 합격 원본(`/workspace/.riks-private/accepted/…`)을 보관함에 넣으려면 Pod를 한 번 켜야 합니다(수 분). 승인 전에는 하지 않습니다.

## 출처
- Netlify Functions 한도: https://docs.netlify.com/build/functions/configuration/
- Netlify Edge Functions 한도: https://docs.netlify.com/build/edge-functions/limits/
- Netlify Blobs: https://docs.netlify.com/build/data-and-storage/netlify-blobs/
- Netlify 크레딧: https://docs.netlify.com/manage/billing/billing-for-credit-based-plans/how-credits-work/ , https://docs.netlify.com/manage/billing/billing-for-credit-based-plans/credit-based-pricing-plans/
- Runpod Pod 수명주기: https://docs.runpod.io/pods/pod-lifecycle
- Runpod Stop API: https://docs.runpod.io/api-reference/pods/POST/pods/podId/stop , https://docs.runpod.io/api-reference-v2/pods/trigger-a-pod-state-transition
- Runpod 환경변수·Secrets: https://docs.runpod.io/pods/templates/environment-variables , https://docs.runpod.io/pods/templates/secrets
