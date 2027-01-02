#!/bin/bash
# Submit all three DPO jobs. Run from the repo root on ASPIRE 2A:  bash jobs/submit_dpo.sh
# The smoke test and the sampling start right away. Training waits for both and only runs if
# both succeed, so a bug in the training code can't cost us the night's sampling.
set -e
SMOKE=$(qsub jobs/smoke_dpo.pbs)
SAMPLE=$(qsub jobs/sample_dpo.pbs)
TRAIN=$(qsub -W depend=afterok:$SMOKE:$SAMPLE jobs/train_dpo.pbs)
echo "smoke test  $SMOKE"
echo "sampling    $SAMPLE"
echo "training    $TRAIN  (waits for the other two)"
