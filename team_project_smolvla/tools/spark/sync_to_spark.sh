#!/usr/bin/env bash
# 이 PC(Precision)의 레포 네 개·Lightwheel 자산·SmolVLA 가중치·도구를 Spark 한 대로 복사한다 (있는 파일은 같으면 건너뜀, 지우지 않음).
#   bash sync_to_spark.sh spark1
# Spark 쪽 위치: ~/tp_smolvla/{lightwheel_rby1_transfer,rby1-sim-isaac,IsaacLab_RS,lerobot,tools}, ~/.cache/lightwheel_sdk, ~/.cache/huggingface/hub
set -uo pipefail
H="$1"; TP="$HOME/robotics-simulation-team12/team_project_smolvla"; HUB="$HOME/.cache/huggingface/hub"
echo "=== $(date '+%F %T') $H start"
ssh -o BatchMode=yes "$H" 'mkdir -p ~/tp_smolvla/tools ~/tp_smolvla/run_logs ~/.cache/lightwheel_sdk ~/.cache/huggingface/hub' || exit 1
rsync -a --exclude '__pycache__' "$HOME/lightwheel_rby1_transfer" "$HOME/rby1-sim-isaac" "$HOME/IsaacLab_RS" "$H:tp_smolvla/" || echo "SYNC_FAIL repos"
if ssh -o BatchMode=yes "$H" 'test -d ~/tp_smolvla/lerobot/.git'; then echo "lerobot already on $H: $(ssh -o BatchMode=yes "$H" 'git -C ~/tp_smolvla/lerobot rev-parse --short HEAD')"
else rsync -a --exclude '__pycache__' "$HOME/lerobot" "$H:tp_smolvla/" || echo "SYNC_FAIL lerobot"; fi
rsync -a "$HOME/.cache/lightwheel_sdk/floorplan" "$HOME/.cache/lightwheel_sdk/object" "$H:.cache/lightwheel_sdk/" || echo "SYNC_FAIL assets"
rsync -a --ignore-existing "$HUB/models--lerobot--smolvla_base" "$HUB/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct" "$H:.cache/huggingface/hub/" || echo "SYNC_FAIL weights"
rsync -a "$TP/tools/spark/" "$TP/tools/bench_train_step.py" "$TP/tools/chain.sh" "$H:tp_smolvla/tools/" || echo "SYNC_FAIL tools"
ssh -o BatchMode=yes "$H" 'cd ~/tp_smolvla && for d in lightwheel_rby1_transfer rby1-sim-isaac IsaacLab_RS lerobot; do echo "$d $(git -C $d rev-parse --short HEAD) $(git -C $d rev-parse --abbrev-ref HEAD)"; done; find ~/.cache/lightwheel_sdk -type f | wc -l; du -sh ~/.cache/huggingface/hub/models--lerobot--smolvla_base ~/.cache/huggingface/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct'
echo "SYNC_DONE $H $(date '+%F %T')"
