#!/bin/bash
# 불꽃(2분할) + 눈 레이어 렌더. 중단되면 다시 실행 시 이어서 렌더
B="${BLENDER:-/c/Program Files/Blender Foundation/Blender 5.2/blender.exe}"; cd "$(dirname "$0")/../work" || exit 1
"$B" -b scene.blend -P ../scripts/render_fire.py -- "$PWD/fire" 0 2 900 24 > fire0.log 2>&1 &
"$B" -b scene.blend -P ../scripts/render_fire.py -- "$PWD/fire" 1 2 900 24 > fire1.log 2>&1 &
"$B" -b scene.blend -P ../scripts/render_snow.py -- "$PWD/snow" 0 1 900 > snow.log 2>&1 &
wait; echo "fire $(ls fire/*.exr | wc -l) snow $(ls snow/*.exr | wc -l)"
