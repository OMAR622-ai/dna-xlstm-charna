#!/bin/bash
# Keeps a copy of the pretraining checkpoint at steps 2000/4000/6000/8000/10000 (in /tmp, home disk is small),
# so validation loss can be measured at exactly those steps afterwards (validation inside the run moved to
# other steps after the restart on more GPUs, because Lightning 1.8 counts val_check_interval in micro-batches).
source ~/envs/charna/bin/activate
D=~/charna/dna-xlstm/outputs/pretrain/hg38/full_gbsttpp_lr2e-3_mlm/checkpoints
K=/tmp/${USER}_nt_ckpts/full_gbsttpp_lr2e-3_mlm_steps; mkdir -p $K; chmod 700 /tmp/${USER}_nt_ckpts
L=~/charna/dna-xlstm/outputs/gbst_tpp_lr2e-3/kept_ckpts.txt
last=0
while true; do
  t=$(stat -c %Y $D/last.ckpt 2>/dev/null || echo 0)
  if [ "$t" != "$last" ]; then
    sleep 60; last=$(stat -c %Y $D/last.ckpt)
    cp $D/last.ckpt $K/tmp.ckpt
    step=$(python -I -c "import torch,sys; print(torch.load(sys.argv[1],map_location='cpu')['global_step'])" $K/tmp.ckpt 2>/dev/null)
    if [ -n "$step" ] && [ $((step % 2000)) -eq 0 ] && [ ! -f $K/step-$step.ckpt ]; then
      mv $K/tmp.ckpt $K/step-$step.ckpt; echo "$(date '+%F %T') kept step $step" >> $L
    fi
    [ "$step" = "10000" ] && break
  fi
  [ -f ~/charna/dna-xlstm/outputs/gbst_tpp_lr2e-3/PRETRAIN_DONE ] && [ -f $K/step-10000.ckpt ] && break
  sleep 30
done
rm -f $K/tmp.ckpt
