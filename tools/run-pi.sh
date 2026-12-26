#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
g++ -std=c++17 -O3 -DNDEBUG -mcpu=cortex-a53 -I/usr/include/opencv4 \
    -Iinclude src/main.cpp src/laspi.cpp -lopencv_ximgproc -lopencv_calib3d -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -o laspi
(
    while :; do
        printf '%s %s %s %s\n' "$(date -u +%FT%TZ)" "$(vcgencmd measure_temp)" \
            "$(vcgencmd get_throttled)" "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq)"
        sleep 5
    done
) >thermal.log &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
./laspi training pi-results 194 4
touch completed
