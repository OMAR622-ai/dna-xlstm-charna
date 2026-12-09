#!/bin/bash
# 500-step learning-rate check for GBST + Transformer++ (RMSNorm, no QK-norm), same setup as the
# October check of GBST-BERT and Transformer++ (run_lr_check.sh): 500 steps, validation every 100
# steps on 2% of the validation set, 4 GPUs x 32 sequences. LR in {2e-3, 5e-3, 1e-2}.
# Waits until the GBST + Transformer++ NT queue has finished (GBST_TPP_DONE).
#   setsid nohup bash ~/charna/dna-xlstm/scripts_charna/server/run_lr_check_gbsttpp.sh > ~/charna/lr_check_gbsttpp_nohup.log 2>&1 < /dev/null &
source ~/envs/charna/bin/activate
OUT=~/charna/dna-xlstm/outputs/lr_check_gbsttpp
mkdir -p ${OUT}
log() { echo "$(date "+%F %T") $*" >> ${OUT}/queue.txt; }
log "waiting for the NT queue (GBST_TPP_DONE)"
until grep -q GBST_TPP_DONE ~/charna/dna-xlstm/outputs/gbst_tpp/queue.txt; do sleep 600; done
cd ~/charna/dna-xlstm/scripts_pretrain
for LR in 2e-3 5e-3 1e-2; do
  log "start LR ${LR}"
  CUDA_VISIBLE_DEVICES=0,1,3,4 MODEL=charna LR=${LR} RUN_NAME=small_gbsttpp_500_lr${LR} MAX_STEPS=500 VAL_EVERY=100 \
    LIMIT_VAL=0.02 CKPT_EVERY=100 bash run_pretrain_charna.sh model.config.norm_type=rmsnorm model.config.qk_norm=false \
    > ${OUT}/gbsttpp_lr${LR}.log 2>&1
  log "end LR ${LR} exit=$?"
done
log LR_CHECK_GBSTTPP_DONE
