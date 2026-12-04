#!/usr/bin/env bash
set -euo pipefail

# Runs cross-hardware evaluation from rtos across:
#   - Cloud reference: RTX 6000 Ada (already prepared in work_dir/cross_hw_bundle)
#   - Edge high-end:   Jetson AGX Orin (169.235.25.145:8002) -> D1 D2 D3 D4 D5 D6
#   - Edge low-power:  Jetson Orin Nano Super (169.235.25.145:8004) -> D1 D2 D5 D6

BUNDLE=/home/zli/Project/26Fall/TensorOptCert/work_dir/cross_hw_bundle
WORKER=/home/zli/Project/26Fall/TensorOptCert/rq1_1/cross_hw_worker.py
JETSON_HOST=169.235.25.145
SSH_OPTS="-o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"

run_agx() {
  local PORT=8002
  local RDIR=/experiment/zexin/tensoroptcert_xdev
  echo "[AGX Orin :8002] Creating remote dir and syncing bundle..."
  sshpass -p zexin ssh $SSH_OPTS -p $PORT zexin@$JETSON_HOST "mkdir -p $RDIR /experiment/zexin/hf_cache"
  sshpass -p zexin scp $SSH_OPTS -P $PORT \
    "$WORKER" \
    "$BUNDLE/D1_inputs.pt" "$BUNDLE/D1_resnet18_weights.pt" \
    "$BUNDLE/D2_inputs.pt" "$BUNDLE/D2_vgg16_cifar10_weights.pt" \
    "$BUNDLE/D3_inputs.pt" "$BUNDLE/D4_inputs.pt" \
    "$BUNDLE/D5_inputs.pt" "$BUNDLE/D6_inputs.pt" \
    "zexin@$JETSON_HOST:$RDIR/"
  echo "[AGX Orin :8002] Running D1 D2 D3 D4 D5 D6..."
  sshpass -p zexin ssh $SSH_OPTS -p $PORT zexin@$JETSON_HOST \
    "HF_HOME=/experiment/zexin/hf_cache OMP_NUM_THREADS=4 /experiment/zexin/conda-envs/schedule/bin/python -u $RDIR/cross_hw_worker.py --bundle-dir $RDIR --tag agx_orin --workloads D1 D2 D3 D4 D5 D6"
  echo "[AGX Orin :8002] Pulling outputs back to rtos..."
  sshpass -p zexin scp $SSH_OPTS -P $PORT "zexin@$JETSON_HOST:$RDIR/*_out_agx_orin.pt" "$BUNDLE/"
  echo "[AGX Orin :8002] DONE."
}

run_nano() {
  local PORT=8004
  local RDIR=/home/zexin/tensoroptcert_xdev
  echo "[Orin Nano Super :8004] Creating remote dir and syncing bundle..."
  sshpass -p zexin ssh $SSH_OPTS -p $PORT zexin@$JETSON_HOST "mkdir -p $RDIR"
  sshpass -p zexin scp $SSH_OPTS -P $PORT \
    "$WORKER" \
    "$BUNDLE/D1_inputs.pt" "$BUNDLE/D1_resnet18_weights.pt" \
    "$BUNDLE/D2_inputs.pt" "$BUNDLE/D2_vgg16_cifar10_weights.pt" \
    "$BUNDLE/D5_inputs.pt" "$BUNDLE/D6_inputs.pt" \
    "zexin@$JETSON_HOST:$RDIR/"
  echo "[Orin Nano Super :8004] Running D1 D2 D5 D6..."
  sshpass -p zexin ssh $SSH_OPTS -p $PORT zexin@$JETSON_HOST \
    "OMP_NUM_THREADS=4 /experiment/zexin/conda-envs/schedule/bin/python -u $RDIR/cross_hw_worker.py --bundle-dir $RDIR --tag orin_nano_super --workloads D1 D2 D5 D6"
  echo "[Orin Nano Super :8004] Pulling outputs back to rtos..."
  sshpass -p zexin scp $SSH_OPTS -P $PORT "zexin@$JETSON_HOST:$RDIR/*_out_orin_nano_super.pt" "$BUNDLE/"
  echo "[Orin Nano Super :8004] DONE."
}

run_agx &
PID_AGX=$!
run_nano &
PID_NANO=$!

wait $PID_AGX
wait $PID_NANO

echo "Analyzing cross-hardware outputs on rtos..."
cd /home/zli/Project/26Fall/TensorOptCert
/home/zli/anaconda3/envs/DLCLVerifier/bin/python -u rq1_1/cross_hw_analyze.py
