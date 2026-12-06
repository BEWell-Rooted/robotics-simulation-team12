#!/usr/bin/env bash
# Lightwheel API 가 504 를 멈출 때까지 10분마다 가볍게 확인하고, 살아나면 fetch_assets.sh 를 한 번 실행한다.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$LW"
while true; do
    code=$(curl -s -o /dev/null -m 40 -w '%{http_code}' https://api.lightwheel.net/ || true)
    echo "$(date '+%F %T') api http_code=$code"
    if [ "$code" != "504" ] && [ "$code" != "000" ] && [ "$code" != "502" ] && [ "$code" != "503" ]; then
        if ./vla_lab/fetch_assets.sh; then
            echo "$(date '+%F %T') FETCH_DONE"
            ./vla_lab/check_install.sh | tail -8
            break
        fi
        echo "$(date '+%F %T') fetch failed, keep waiting"
    fi
    sleep 600
done
