#!/bin/bash
set -e  

export PYTHONUNBUFFERED=1

mkdir -p logs  

log_and_run() {
    step_name=$1
    command=$2
    timestamp=$(date "+%Y-%m-%d_%H-%M-%S")
    logfile="logs/${timestamp}_${step_name}.log"

    echo "[$(date "+%Y-%m-%d %H:%M:%S")] Starting: ${step_name}"
    echo "Command: ${command}" > "$logfile"
    echo "Start time: $(date "+%Y-%m-%d %H:%M:%S")" >> "$logfile"
    echo "-----------------------------" >> "$logfile"

    stdbuf -oL bash -c "$command" >> "$logfile" 2>&1

    echo "[$(date "+%Y-%m-%d %H:%M:%S")] Finished: ${step_name}"
    echo ""
}

log_and_run "train_main"             "python train.py"
log_and_run "train_box"              "python train_spine_box.py"
log_and_run "eval_main"              "python eval.py"
log_and_run "train_main_trainval"    "python train.py --trainval"
log_and_run "train_box_trainval"     "python train_spine_box.py --trainval"
log_and_run "eval_trainval"          "python eval.py --trainval"
log_and_run "cobb_eval"              "python cobb_angle_eval.py"
# log_and_run "eval_test"              "python eval.py --trainval --dataset test"
# log_and_run "train_box_submit_test"  "python train_spine_box.py --trainval --submit_test"

echo "All steps completed successfully. Logs are saved in the logs/ directory."