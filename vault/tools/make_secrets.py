#!/usr/bin/env python3
"""K-MUSIC 보관함 비밀값 생성기 (소유자 PC에서 1회 실행, 표준 라이브러리만 사용).

출력값은 화면에만 표시되며 파일로 저장하지 않습니다. 채팅·문서·저장소에 붙여 넣지 마세요.
  VAULT_UPLOAD_KEY   → Netlify 환경변수 + Runpod Secret (GPU 업로드 전용, 쓰기만 가능)
  VAULT_SIGNING_KEY  → Netlify 환경변수만 (링크·쿠키 서명용, GPU에 두지 않음)
  OWNER_PASS_HASH    → Netlify 환경변수만 (휴대폰 최초 등록 암호의 해시)
"""
import base64, getpass, hashlib, os, secrets

N, R, P = 16384, 8, 1

def main():
    p1 = getpass.getpass("휴대폰 등록용 소유자 암호(12자 이상): ")
    p2 = getpass.getpass("한 번 더: ")
    if p1 != p2 or len(p1) < 12:
        raise SystemExit("암호가 다르거나 12자 미만입니다.")
    salt = os.urandom(16)
    h = hashlib.scrypt(p1.encode("utf-8"), salt=salt, n=N, r=R, p=P, dklen=32, maxmem=64 * 1024 * 1024)
    b = lambda x: base64.b64encode(x).decode()
    print("\n=== Netlify 환경변수 (Site configuration → Environment variables, 'Contains secret values' 체크) ===")
    print("VAULT_UPLOAD_KEY=" + secrets.token_urlsafe(32))
    print("VAULT_SIGNING_KEY=" + secrets.token_urlsafe(48))
    print(f"OWNER_PASS_HASH=scrypt${N}${R}${P}${b(salt)}${b(h)}")
    print("\n위 VAULT_UPLOAD_KEY 하나만 Runpod Secret에도 같은 값으로 등록하세요.")

if __name__ == "__main__":
    main()
