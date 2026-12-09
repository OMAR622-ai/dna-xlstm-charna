#!/bin/bash
# Validation loss of GBST + Transformer++ (pretraining LR 2e-3) at exactly steps 2000/4000/6000/8000/10000,
# measured on the saved checkpoint copies. Same method as final_val_charna.sh (12.5% of the validation set,
# batches of 32), one GPU per checkpoint. Only scratch run directories are written; the model is not changed.
source ~/envs/charna/bin/activate
ROOT=~/charna/dna-xlstm
K=/tmp/${USER}_nt_ckpts/full_gbsttpp_lr2e-3_mlm_steps
OUT=${ROOT}/outputs/gbst_tpp_lr2e-3/val_at_steps; mkdir -p ${OUT}
run() {  # gpu step...
  local gpu=$1; shift
  for step in "$@"; do
    R=val_scratch_gbsttpp_lr2e-3_${step}
    ( cd ${ROOT}/scripts_pretrain && CUDA_VISIBLE_DEVICES=${gpu} MODEL=charna LR=2e-3 RUN_NAME=${R} MAX_STEPS=1 \
      VAL_EVERY=1000 NUM_DEVICES=1 MICRO_BATCH=32 NUM_WORKERS=4 CKPT_EVERY=100000 \
      bash run_pretrain_charna.sh model.config.norm_type=rmsnorm model.config.qk_norm=false \
      train.pretrained_model_path=${K}/step-${step}.ckpt train.validate_at_start=true ) > ${OUT}/step-${step}.log 2>&1
    echo "$(date '+%F %T') step ${step} gpu${gpu} exit=$?" >> ${OUT}/status.txt
    cp ${ROOT}/outputs/pretrain/hg38/${R}/metrics.csv ${OUT}/step-${step}.csv && rm -rf ${ROOT}/outputs/pretrain/hg38/${R}
  done
}
run 0 2000 8000 & run 1 4000 10000 & run 4 6000 &
wait; echo VAL_DONE >> ${OUT}/status.txt
