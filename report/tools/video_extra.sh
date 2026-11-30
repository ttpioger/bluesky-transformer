#!/bin/bash
#SBATCH --job-name=video_extra
#SBATCH --account=daic-ae-asm-giovan
#SBATCH --partition=all
#SBATCH --gres=none
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=1-3
#SBATCH --output=/tudelft.net/staff-umbrella/rlml/tpioger/videos/report_20261130/slurm_%x_%A_%a.out
# Extra report videos (2026-11-30): 1 SA route + time panels, 2 MA grid seeds 300-349, 3 MA 10 vs 20 aircraft.
# SMOKE=1: few seeds, every 10th decision, output prefix smoke_.
set -uo pipefail
T=/tudelft.net/staff-umbrella/rlml/tpioger/claude_tools
M=/tudelft.net/staff-umbrella/rlml/bluesky_mask/bluesky_rl_transformer/models/sa_route_ft_final.pt
O=/tudelft.net/staff-umbrella/rlml/tpioger/videos/report_20261130
PY=/home/tpioger/linuxhome/venvs/bluesky-transformer/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SDL_VIDEODRIVER=dummy
SM=${SMOKE:-0}; P=""; [ "$SM" = 1 ] && P="smoke_"
SAF=$(head -1 $T/t3_sa_final.tasks | cut -d' ' -f6-)
MAF=$(sed -n 4p /tudelft.net/staff-umbrella/rlml/tpioger/jepa/tasks/gr_711.txt | cut -d' ' -f3-)
case $SLURM_ARRAY_TASK_ID in
 1) W=/tudelft.net/staff-umbrella/rlml/tpioger/hm/snap/sa2_f15/bluesky_rl_transformer; FL="$SAF"
    A="--mode sa_route --seeds $(seq -s' ' 300 329) --pick 2"; [ "$SM" = 1 ] && A="--mode sa_route --seeds 300 301 --pick 1 --every 10"
    NAME=sa_route;;
 2) W=/tudelft.net/staff-umbrella/rlml/tpioger/jepa/snap/j20/bluesky_rl_transformer; FL="$MAF"
    A="--mode ma_grid --seeds $(seq -s' ' 300 349) --cols 10"; [ "$SM" = 1 ] && A="--mode ma_grid --seeds 300 301 302 303 --cols 2 --every 10"
    NAME=ma_grid_seeds300-349;;
 3) W=/tudelft.net/staff-umbrella/rlml/tpioger/jepa/snap/j20/bluesky_rl_transformer; FL="$MAF"
    A="--mode ma_traffic --seeds 300 301 --n-agents 10 20"; [ "$SM" = 1 ] && A="--mode ma_traffic --seeds 300 --n-agents 10 20 --every 10"
    NAME=ma_traffic;;
esac
export PYTHONPATH=$W:$W/..
cd $W
echo "$(date) task $SLURM_ARRAY_TASK_ID $NAME on $(hostname) snapshot $W"; echo "flags: $FL"
$PY $T/video_extra.py --model $M $A --out $O/$P$NAME $FL 2>&1 | grep -v -i warn
echo "exit ${PIPESTATUS[0]}"; echo "$(date) done"
