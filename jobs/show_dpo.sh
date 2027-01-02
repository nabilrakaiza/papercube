#!/bin/bash
# Print everything worth reading from the DPO jobs. Run from the repo root on ASPIRE 2A:
#   bash jobs/show_dpo.sh
show() {  # title, file, command that prints the interesting part
    echo
    echo "=== $1  ($2)"
    if [ -f "$2" ]; then "${@:3}" "$2"; else echo "not there yet"; fi
}
echo "=== Jobs still queued or running"
qstat -u "$USER"
show "Smoke test" results/smoke_dpo.out tail -n 3
show "Sampling" results/sample_dpo.out tail -n 2
show "Pairs" results/make_pairs.out cat
for NAME in dpo dpo_control; do
    show "Training: $NAME" checkpoints/$NAME/train.out grep "eval step"
    show "End of that log" checkpoints/$NAME/train.out tail -n 3
    show "Test set: $NAME" results/eval_$NAME.out grep -v "^  [0-9]*/[0-9]*$"
done
