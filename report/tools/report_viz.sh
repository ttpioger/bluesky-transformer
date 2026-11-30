#!/bin/bash
# claude (2026-11-30): report videos with the FINAL shields. Task 1 = SA shield, 2 = MA shield, 3 = SA training stages.
# Panels 1/2: policy only | shield only (policy off) | policy + final shield. Panel 3: four policy stages, no shield.
# SMOKE=1: scan 2 seeds, record 1 seed with few frames.
#SBATCH --job-name=report_viz
#SBATCH --account=daic-ae-asm-giovan
#SBATCH --partition=all
#SBATCH --gres=none
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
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
 1) W=/tudelft.net/staff-umbrella/rlml/tpioger/hm/snap/sa2_f15/bluesky_rl_transformer; ENV=sa; N=30; FL="$SAF"
    ARGS="--models $M --panels m0 cli_zero cli";;
 2) W=/tudelft.net/staff-umbrella/rlml/tpioger/jepa/snap/j20/bluesky_rl_transformer; ENV=ma; N=12; FL="$MAF"
    ARGS="--models $M --panels m0 cli_zero cli";;
 3) W=/tudelft.net/staff-umbrella/rlml/tpioger/hm/snap/sa2_f15/bluesky_rl_transformer; ENV=sa; N=30; FL="--heading-mask 0"
    ARGS="--models $MD/sa_v2m_soft_c2.pt $MD/sa_v2m_soft_c2L_step24012800.pt $MD/sa_v2m_soft_c2L_lrd_avg5.pt $M --labels stage1_soft_c2 stage2_c2L_24M stage3_lrd_avg5 final_route_ft";;
esac
[ "$SM" = 1 ] && N=2
NAME=$P$(echo "shield_sa shield_ma train_sa" | cut -d' ' -f$SLURM_ARRAY_TASK_ID)
export PYTHONPATH=$W:$W/..
cd $W
echo "$(date) task $SLURM_ARRAY_TASK_ID $NAME env $ENV snapshot $W"; echo "flags: $FL"
$PY $T/record_final.py --env $ENV $ARGS --scan $N --out $O/x $FL 2>&1 | grep -v -i warn | tee $O/scan_$NAME.txt
SEEDS=$(grep "suggested seeds" $O/scan_$NAME.txt | sed 's/.*\[//; s/\].*//; s/,//g' | awk '{print $1, $2, $3}')
[ "$SM" = 1 ] && SEEDS=$(echo $SEEDS | awk '{print $1}') && EV="--every 10" || EV=""
echo "$(date) record seeds $SEEDS"
$PY $T/record_final.py --env $ENV $ARGS --seeds $SEEDS $EV --out $O/$NAME $FL 2>&1 | grep -v -i warn | tail -20
echo "$(date) done"
