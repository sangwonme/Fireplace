#!/bin/bash
# 불 시뮬레이션 (GPU, 약 4분). 최종 영상에 쓴 설정 그대로
cd "$(dirname "$0")/../work" || exit 1
"${PYTHON:-python}" ../scripts/firesim.py sim --frames 900 --warm 240 --xf 60 --nx 256 --ny 112 --nz 288 --dx .0042 --fps 60 --sub 2 --diff .55 --vort .3 --buoy 10.5 --burn 1.85 --gate .44 --floor .13 | tee sim.log
