#!/bin/bash
# 권리 대장(sampled_instruments.json)에 적힌 커밋 그대로 악기를 받는다.  bash get_instruments.sh 폴더  (약 9GB)
set -e
export GIT_LFS_SKIP_SMUDGE=1
get() {
  [ -d "$DIR/$1/r/.git" ] && return
  git init -q "$DIR/$1/r"
  git -C "$DIR/$1/r" fetch -q --depth 1 "https://github.com/$2" "$3"
  git -C "$DIR/$1/r" checkout -q FETCH_HEAD
}
DIR=$(realpath -m "$1")
get ebass freepats/electric-bass-YR 8dcb7ea9116f417273ef8c030d15e7b3aa654301
get nylon freepats/spanish-classical-guitar 6f4eb1b092acc88f5448cea1a0001bd07b971af8
get sal sfzinstruments/SalamanderGrandPiano 3382bf9496bba2486f5ab0de55a264d1dfc38404
get drums sfzinstruments/virtuosity_drums 9f04cf9a734527edfbb0a4eee1f674e45bbf71bc
get vsco sgossner/VSCO-2-CE 6dd651d55dde97fd4028699be9d4481f26917891
get metar facebookincubator/Meta-open-sound a35af6ccc89efbb119778d41d12db03ecafb3889
get emily sfzinstruments/karoryfer.emilyguitar b4920dc662fd9cad6dcaccdeecffdd91c8725d8c
get hn freepats/button-accordion-HN d70d16456fd99305d1c24c612b205ab38846eb0f
if [ ! -d "$DIR/vcsl/r/.git" ]; then                       # 큰 저장소라 쓰는 악기만 받는다
  git init -q "$DIR/vcsl/r"
  git -C "$DIR/vcsl/r" remote add origin https://github.com/sgossner/VCSL
  git -C "$DIR/vcsl/r" sparse-checkout set --no-cone "/LICENSE*" "/README*" "/Aerophones/Reed Aerophones/Tenor Saxophone/" "/Idiophones/Struck Idiophones/Claps/" "/Idiophones/Struck Idiophones/Tambourine*/" "/Idiophones/Struck Idiophones/Shaker*/"
  git -C "$DIR/vcsl/r" fetch -q --depth 1 --filter=blob:none origin 7f9e4b50cf48d03092cbcb8091c77bc67cd81409
  git -C "$DIR/vcsl/r" checkout -q FETCH_HEAD
fi
