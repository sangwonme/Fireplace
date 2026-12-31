#!/bin/bash
B="${BLENDER:-/c/Program Files/Blender Foundation/Blender 5.2/blender.exe}"; cd "$(dirname "$0")/../work" || exit 1
"$B" -b scene.blend -P ../scripts/render_static.py -- "$PWD/static" 100 256 all > static.log 2>&1; grep -E "PASS|Error|Traceback" static.log | tail -14
