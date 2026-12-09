#!/bin/bash
# Rerun of GBST + Transformer++ with pretraining LR 2e-3 (best in the 500-step check; same LR as GBST-BERT).
# Third model: GBST + Transformer++ = the Transformer++-2M backbone (RMSNorm, no QK-norm, RoPE,
# SwiGLU 1.25:1, d_model 256, 4 layers, 8 heads) with the GBST tokenizer in front.
#   vs Transformer++ : only the tokenizer differs (same backbone, same LR 1e-2, same data/schedule)
#   vs GBST-BERT     : only the normalization (RMSNorm, no QK-norm) and the pretraining LR differ
# It is the CharnaForMaskedLM model with model.config.norm_type=rmsnorm model.config.qk_norm=false.
# NOTE: fine-tuning does NOT read model_config.json (it builds the model from configs/model/charna.yaml),
# so the two settings are passed to the downstream runs as well, and every run is checked for it.
#
# Steps (finished parts are skipped on restart):
#   1. pretrain 10,000 steps on hg38, LR 2e-3, on the free GPUs (grows to more when they free up); stops early if the
#      validation loss is NaN or above 1.25 from step 2,000 on (Transformer++ had 1.05 there)
#   2. MLM evaluation of all three models (valid + test), same script as for the first two models
#   3. NT benchmark seeds 1-3: Table A5 settings + splice learning-rate check (1e-3, 5e-4)
#   4. splice acceptors/donors: learning rate with the best mean validation score over seeds 1-3
#      (same rule as for GBST-BERT and Transformer++)
#   5. NT benchmark seeds 4-10 with the chosen settings, then the summary table of all models
# Start on the server (keeps running after logout):
#   setsid nohup bash ~/charna/dna-xlstm/scripts_charna/server/run_gbst_tpp_lr2e-3.sh > ~/charna/gbst_tpp_lr2e-3_nohup.log 2>&1 < /dev/null &
source ~/envs/charna/bin/activate
ROOT=~/charna/dna-xlstm
OUT=${ROOT}/outputs/gbst_tpp_lr2e-3
mkdir -p ${OUT}
# GPUs are shared with other users: only GPUs with no process of anyone on them are used.
# free_gpus: indices of GPUs with no compute process at all.
free_gpus() {
  busy=$(nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader | sort -u)
  nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | while IFS=', ' read -r i b; do
    echo "${busy}" | grep -qi "${b}" || echo ${i}; done | tr '\n' ' ' | sed 's/ $//'
}
# Pretraining uses 1, 2 or 4 GPUs (1024 sequences per step must split evenly). It starts on whatever
# is free and, when more GPUs become free, restarts right after its next checkpoint (every 100 steps)
# on more GPUs. The global batch (2^20 tokens/step), LR schedule and validation steps stay the same;
# only gradient accumulation changes (resume tested 2026-12-07).
usable() { n=$1; [ ${n} -ge 4 ] && echo 4 && return; [ ${n} -ge 2 ] && echo 2 && return; echo ${n}; }
KEY=gbsttpp_lr2e-3
RUN=full_${KEY}_mlm
PRE=${ROOT}/outputs/pretrain/hg38/${RUN}
ARCH="model.config.norm_type=rmsnorm model.config.qk_norm=false"
NT_OUT_ROOT=./outputs/downstream/nt_cv10_ep20
CKPT_STORE=/tmp/${USER}_nt_ckpts
mkdir -p ${CKPT_STORE} && chmod 700 ${CKPT_STORE}
log() { echo "$(date "+%F %T") $*" >> ${OUT}/queue.txt; }

# ---------------------------------------------------------------- 1. pretraining
start_pretrain() {  # $1 = checkpoint to resume from (empty = fresh start)
  local resume=""; [ -n "$1" ] && resume="train.ckpt=$1"
  log "start pretrain ${RUN} (LR 2e-3, RMSNorm, no QK-norm) on GPUs ${GPUS}${1:+ (resume from $1)}"
  setsid bash -c "cd ${ROOT}/scripts_pretrain && CUDA_VISIBLE_DEVICES=$(echo ${GPUS} | tr ' ' ,) MODEL=charna LR=2e-3 \
    RUN_NAME=${RUN} VAL_EVERY=2000 CKPT_EVERY=100 NUM_DEVICES=$(echo ${GPUS} | wc -w) MICRO_BATCH=32 NUM_WORKERS=4 \
    bash run_pretrain_charna.sh ${ARCH} ${resume}" >> ${OUT}/pretrain.log 2>&1 &
  PID=$!
}
if [ -f ${OUT}/PRETRAIN_DONE ]; then
  log "pretraining already done"
else
  while true; do
    F=$(free_gpus); n=$(usable $(echo ${F} | wc -w))
    [ ${n} -ge 1 ] && break
    log "waiting for a free GPU"; sleep 900
  done
  GPUS=$(echo ${F} | cut -d' ' -f1-${n})
  CKPT=${PRE}/checkpoints/last.ckpt
  if [ -f ${CKPT} ]; then cp ${CKPT} ${PRE}/resume.ckpt; start_pretrain ${PRE}/resume.ckpt; else start_pretrain; fi
  while kill -0 ${PID} 2>/dev/null; do
    sleep 300
    # more GPUs free? (only grow: 1 -> 2 -> 4)
    mine=$(echo ${GPUS} | wc -w); F=$(free_gpus)
    target=$(usable $(( mine + $(echo ${F} | wc -w) )))
    if [ ${mine} -lt 4 ] && [ ${target} -gt ${mine} ] && [ -f ${CKPT} ]; then
      t0=$(stat -c %Y ${CKPT})
      while kill -0 ${PID} 2>/dev/null && [ $(stat -c %Y ${CKPT}) -eq ${t0} ]; do sleep 20; done
      kill -0 ${PID} 2>/dev/null || break
      sleep 60   # let the checkpoint finish writing
      F=$(free_gpus); target=$(usable $(( mine + $(echo ${F} | wc -w) )))
      if [ ${target} -gt ${mine} ]; then
        kill -- -${PID}; sleep 30; kill -9 -- -${PID} 2>/dev/null; sleep 10
        cp ${CKPT} ${PRE}/resume.ckpt
        GPUS="${GPUS} $(echo ${F} | cut -d' ' -f1-$(( target - mine )))"
        step=$(python -I -c "import torch,sys; print(torch.load(sys.argv[1],map_location='cpu')['global_step'])" ${PRE}/resume.ckpt)
        log "more GPUs free: restarting at step ${step} on ${target} GPUs"
        start_pretrain ${PRE}/resume.ckpt
        continue
      fi
    fi
    bad=$(python -I - ${PRE}/metrics.csv <<'EOF'
import csv, math, sys
try:
    rows = [r for r in csv.DictReader(open(sys.argv[1])) if r.get("val/loss")]
except OSError:
    rows = []
for r in rows:
    v = float(r["val/loss"])
    if math.isnan(v) or math.isinf(v) or (int(r["global_step"]) >= 2000 and v > 1.25):
        print(f"step {r['global_step']} val/loss {v}")
        break
EOF
)
    if [ -n "${bad}" ]; then
      log "STOPPED pretraining: training unstable (${bad}); no downstream runs started"
      kill -- -${PID}; sleep 30; kill -9 -- -${PID} 2>/dev/null
      exit 1
    fi
  done
  wait ${PID}; STATUS=$?
  log "end pretrain exit=${STATUS}"
  [ ${STATUS} -eq 0 ] && [ -f ${PRE}/checkpoints/last.ckpt ] || { log "STOPPED: pretraining failed"; exit 1; }
  grep -q '"norm_type": "rmsnorm"' ${PRE}/model_config.json || { log "STOPPED: wrong model config"; exit 1; }
  touch ${OUT}/PRETRAIN_DONE
fi

# ---------------------------------------------------------------- 2. MLM evaluation (3 models)
cd ${ROOT}
for SPLIT in valid test; do
  [ -f ${OUT}/eval_${SPLIT}.csv ] && continue
  until [ -n "$(free_gpus)" ]; do sleep 600; done
  CUDA_VISIBLE_DEVICES=$(free_gpus | cut -d' ' -f1) python scripts_charna/evaluate_mlm.py \
    outputs/pretrain/hg38/full_charna_mlm:GBST-BERT outputs/pretrain/hg38/full_llama_mlm:Transformer++ \
    outputs/pretrain/hg38/full_gbsttpp_mlm:GBST+Transformer++_LR1e-2 outputs/pretrain/hg38/${RUN}:GBST+Transformer++_LR2e-3 \
    --split ${SPLIT} --n_seqs 2048 --csv ${OUT}/eval_${SPLIT}.csv --markdown ${OUT}/eval_${SPLIT}.md \
    > ${OUT}/eval_${SPLIT}.log 2>&1
  log "end MLM evaluation ${SPLIT} exit=$?"
done

# ---------------------------------------------------------------- NT queue (one worker per free GPU)
QUEUE=${OUT}/jobs.txt
worker() {
  local gpu=$1
  while true; do
    job=$(flock ${QUEUE}.lock bash -c "head -1 ${QUEUE}; sed -i 1d ${QUEUE}")
    [ -z "${job}" ] && break
    read -r task lr bs seed <<< "${job}"
    free=$(df -Pm ~ | awk 'NR==2 {print $4}')
    if [ "${free}" -lt 300 ]; then log "gpu${gpu} STOPPED: only ${free} MB free in home"; break; fi
    start=$(date +%s)
    run=${ROOT}/${NT_OUT_ROOT#./}/${task}/${RUN}_ph/LR-${lr}_BATCH_SIZE-${bs}/seed-${seed}
    for attempt in 1 2 3; do
      ( cd ${ROOT}/scripts_downstream && CUDA_VISIBLE_DEVICES=${gpu} MODEL=charna PRETRAIN_DIR=${PRE} \
          PRETRAINED_PATH=${PRE}/checkpoints/last.ckpt TASKS=${task} LRS=${lr} BATCH_SIZES=${bs} SEEDS=${seed} \
          NUM_WORKERS=4 OUT_ROOT=${NT_OUT_ROOT} bash run_nucleotide_charna.sh ${ARCH} > /dev/null 2>&1 )
      grep -qs "test/" ${run}/metrics.csv && break
      [ ${attempt} -lt 3 ] && sleep 600
    done
    if grep -qs "test/" ${run}/metrics.csv; then status=ok; else status=FAILED; fi
    # the run must use the new backbone, and every pretrained backbone weight must have been loaded
    [ -f ${run}/stdout.log.gz ] && log_cmd="zcat ${run}/stdout.log.gz" || log_cmd="cat ${run}/stdout.log"
    if [ ${status} = ok ]; then
      grep -q '"norm_type": "rmsnorm"' ${run}/model_config.json || status=WRONG_MODEL
      ${log_cmd} | grep -o "not in the checkpoint: \[[^]]*\]" | grep -q backbone && status=MISSING_WEIGHTS
      ${log_cmd} | grep -q "in the checkpoint state dict but not in the model" && status=UNUSED_WEIGHTS
    fi
    [ -f ${run}/stdout.log ] && gzip -f ${run}/stdout.log  # home disk is small (~2 MB per log)
    if [ ${status} = ok ] && [ ! -L ${run}/checkpoints ]; then
      rm -f ${run}/checkpoints/last.ckpt
      dest=${CKPT_STORE}/${task}/${RUN}_ph/LR-${lr}_BATCH_SIZE-${bs}/seed-${seed}
      mkdir -p ${dest} && mv ${run}/checkpoints ${dest}/ && ln -s ${dest}/checkpoints ${run}/checkpoints
    fi
    log "gpu${gpu} ${task} lr=${lr} bs=${bs} seed=${seed} status=${status} attempts=${attempt} seconds=$(( $(date +%s) - start ))"
    if [ ${status} = WRONG_MODEL ] || [ ${status} = MISSING_WEIGHTS ] || [ ${status} = UNUSED_WEIGHTS ]; then
      log "gpu${gpu} STOPPED: ${status} in ${run}"; : > ${QUEUE}; break
    fi
  done
  log "gpu${gpu} worker done"
}
run_queue() {  # $1 = settings table (task lr bs), $2 = seeds
  : > ${QUEUE}
  for seed in $2; do
    echo "$1" | while read -r task lr bs; do
      [ -z "${task}" ] && continue
      grep -qs "test/" ${ROOT}/${NT_OUT_ROOT#./}/${task}/${RUN}_ph/LR-${lr}_BATCH_SIZE-${bs}/seed-${seed}/metrics.csv \
        || echo "${task} ${lr} ${bs} ${seed}" >> ${QUEUE}
    done
  done
  log "NT queue: $(wc -l < ${QUEUE}) jobs (seeds $2)"
  # one worker per free GPU (at most 4); GPUs that become free later get a worker too
  declare -A WPID
  while [ -s ${QUEUE} ]; do
    for g in $(free_gpus); do
      [ -n "${WPID[$g]}" ] && kill -0 ${WPID[$g]} 2>/dev/null && continue
      alive=0; for p in "${WPID[@]}"; do kill -0 ${p} 2>/dev/null && alive=$((alive+1)); done
      [ ${alive} -ge 4 ] && break
      log "start worker on gpu${g}"; worker ${g} & WPID[$g]=$!
    done
    sleep 600
  done
  wait
  grep -q "STOPPED" ${OUT}/queue.txt && { log "queue stopped, see above"; exit 1; }
}

# ---------------------------------------------------------------- 3. seeds 1-3 + splice LR check
TABLE_A5=$(cut -d' ' -f1-3 ${ROOT}/scripts_charna/server/nt_tables/final_settings.txt | grep -v '^splice_sites_\(acceptors\|donors\)')
TABLE_A5="${TABLE_A5}
splice_sites_acceptors 2e-3 128
splice_sites_donors 3e-3 128"
SPLICE_CHECK="splice_sites_acceptors 1e-3 128
splice_sites_acceptors 5e-4 128
splice_sites_donors 1e-3 128
splice_sites_donors 5e-4 128"
run_queue "${TABLE_A5}
${SPLICE_CHECK}" "1 2 3"

# ---------------------------------------------------------------- 4. choose splice learning rates
FINAL=${OUT}/final_settings_${KEY}.txt
python -I - ${ROOT}/${NT_OUT_ROOT#./} ${RUN}_ph "${TABLE_A5}" > ${FINAL} <<'EOF'
import csv, statistics, sys
from pathlib import Path
root, model, table = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
def best_val(p):
    rows = list(csv.DictReader(open(p)))
    m = [k.split("/", 1)[1] for k in rows[-1] if k.startswith("test/") and k != "test/loss" and rows[-1][k]][0]
    return max(float(r[f"val/{m}"]) for r in rows[:-1] if r.get(f"val/{m}"))
for line in table.strip().splitlines():
    task, lr, bs = line.split()
    if task in ("splice_sites_acceptors", "splice_sites_donors"):
        scores = {}
        for cfg in (root / task / model).glob(f"LR-*_BATCH_SIZE-{bs}"):
            vals = [best_val(cfg / f"seed-{s}" / "metrics.csv") for s in (1, 2, 3)]
            scores[cfg.name.split("_")[0][3:]] = statistics.mean(vals)
        lr = max(scores, key=scores.get)
        print(f"# {task} mean best val over seeds 1-3: {scores}", file=sys.stderr)
    print(task, lr, bs)
EOF
log "chosen settings: $(grep splice ${FINAL} | tr '\n' ';')"

# ---------------------------------------------------------------- 5. seeds 4-10 + summary
run_queue "$(cat ${FINAL})" "4 5 6 7 8 9 10"
python scripts_charna/summarize_nt.py ${NT_OUT_ROOT} --markdown ${OUT}/nt_summary_4models.md > ${OUT}/nt_summary_4models.txt 2>&1
log "GBST_TPP_LR2E3_DONE"
