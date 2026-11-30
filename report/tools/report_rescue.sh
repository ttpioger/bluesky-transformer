#!/bin/bash
# claude (2026-11-30): find SA scenarios where the policy alone fails and the final shield saves the flight, and record
# them with lidar rays in the policy-only panel. Seeds 1..30 had no such case (scan_shield_sa.txt): the policy-only
# failures there (10, 17, 29) also fail with the shield, and 10 and 17 start in conflict.
# Each array task scans 50 seeds (task 1: 31..80, 2: 81..130, 3: 131..180, 4: 181..230), then records up to two
# "saved" seeds (policy-only panel fails, policy + final shield has more clean flights, no LoS in the first frame).
# Scan and recording run in the same job, on the same node (the node can change a flight).
# SMOKE=1: scan 3 seeds per task, record seed 18 with --every 10 (only to measure the time).
#SBATCH --job-name=report_rescue
#SBATCH --account=daic-ae-asm-giovan
#SBATCH --partition=all
#SBATCH --gres=none
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=/tudelft.net/staff-umbrella/rlml/tpioger/videos/report_20261130/slurm_%x_%A_%a.out
set -uo pipefail
T=/tudelft.net/staff-umbrella/rlml/tpioger/claude_tools
MD=/tudelft.net/staff-umbrella/rlml/bluesky_mask/bluesky_rl_transformer/models
M=$MD/sa_route_ft_final.pt
O=/tudelft.net/staff-umbrella/rlml/tpioger/videos/report_20261130
PY=/home/tpioger/linuxhome/venvs/bluesky-transformer/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SDL_VIDEODRIVER=dummy
SM=${SMOKE:-0}; P=""; [ "$SM" = 1 ] && P="smoke_"
SAF=$(head -1 $T/t3_sa_final.tasks | cut -d' ' -f6-)
W=/tudelft.net/staff-umbrella/rlml/tpioger/hm/snap/sa2_f15/bluesky_rl_transformer
ID=$SLURM_ARRAY_TASK_ID
START=$((31 + (ID - 1) * 50)); N=50; [ "$SM" = 1 ] && N=3
NAME=${P}rescue_sa_t$ID
ARGS="--env sa --models $M --panels m0 cli_zero cli"
export PYTHONPATH=$W:$W/..
cd $W
echo "$(date) task $ID $NAME seeds $START..$((START + N - 1)) snapshot $W"; echo "flags: $SAF"
$PY $T/record_final.py $ARGS --scan $N --scan-start $START --out $O/x $SAF 2>&1 | grep -v -i warn | tee $O/scan_$NAME.txt
SEEDS=$(grep "^saved seeds" $O/scan_$NAME.txt | sed 's/.*\[//; s/\].*//; s/,//g' | awk '{print $1, $2}')
EV=""; [ "$SM" = 1 ] && SEEDS=18 && EV="--every 10"
echo "$(date) record seeds: ${SEEDS:-none}"
[ -n "${SEEDS// /}" ] && $PY $T/record_final.py $ARGS --rays m0 --ray-step 4 --seeds $SEEDS $EV --out $O/$NAME $SAF \
    2>&1 | grep -v -i warn | tail -20
echo "$(date) done"
