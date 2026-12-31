#!/bin/bash
# 레이어 완료 대기 → 정적 패스 최종 렌더 → 합성/인코딩
B="${BLENDER:-/c/Program Files/Blender Foundation/Blender 5.2/blender.exe}"; cd "$(dirname "$0")/../work" || exit 1
cnt() { echo $(( $(ls fire/*.exr 2>/dev/null | wc -l) + $(ls snow/*.exr 2>/dev/null | wc -l) )); }
last=-1; while [ "$(cnt)" -lt 1800 ]; do n=$(cnt); [ "$n" = "$last" ] && { echo "레이어 렌더 멈춤: $n/1800"; exit 1; }; last=$n; sleep 45; done; sleep 8
"$B" -b scene.blend -P ../scripts/render_static.py -- "$PWD/static" 100 256 all > static.log 2>&1
grep -E "PASS|Error" static.log
python ../scripts/comp.py static fire snow ../output > comp.log 2>&1; tail -2 comp.log; ls -la ../output
