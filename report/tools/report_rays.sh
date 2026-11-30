#!/bin/bash
# claude (2026-11-30): report videos with lidar rays in the policy-only panel, good and bad scenarios.
# Panels: policy only (lidar rays drawn) | shield only (policy off) | policy + final shield. Same model and shields as
# report_viz.sh. Seeds come from scan_shield_sa.txt / scan_shield_ma.txt (seeds 1..30 SA, 1..12 MA):
#   task 1 SA: 18 = good (1/1 in all panels, 28 shield corrections); 10, 17 = bad (0/1 policy only and with shield)
#   task 2 MA: 1 = good (10/10 policy only and with shield); 12 = bad (policy only 8/10, with shield 9/10)
# SMOKE=1: SA seed 18 and MA seed 1 only, one frame every 10 decisions.
#SBATCH --job-name=report_rays
#SBATCH --account=daic-ae-asm-giovan
#SBATCH --partition=all
#SBATCH --gres=none
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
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
MAF=$(sed -n 4p /tudelft.net/staff-umbrella/rlml/tpioger/jepa/tasks/gr_711.txt | cut -d' ' -f3-)
case $SLURM_ARRAY_TASK_ID in
 1) W=/tudelft.net/staff-umbrella/rlml/tpioger/hm/snap/sa2_f15/bluesky_rl_transformer; ENV=sa; FL="$SAF"
    SEEDS="18 10 17"; [ "$SM" = 1 ] && SEEDS=18; NAME=rays_sa;;
 2) W=/tudelft.net/staff-umbrella/rlml/tpioger/jepa/snap/j20/bluesky_rl_transformer; ENV=ma; FL="$MAF"
    SEEDS="1 12"; [ "$SM" = 1 ] && SEEDS=1; NAME=rays_ma;;
esac
EV=""; [ "$SM" = 1 ] && EV="--every 10"
export PYTHONPATH=$W:$W/..
cd $W
echo "$(date) task $SLURM_ARRAY_TASK_ID $P$NAME env $ENV seeds $SEEDS snapshot $W"; echo "flags: $FL"
$PY $T/record_final.py --env $ENV --models $M --panels m0 cli_zero cli --rays m0 --ray-step 4 \
    --seeds $SEEDS $EV --out $O/$P$NAME $FL 2>&1 | grep -v -i warn | tail -30
echo "$(date) done"
