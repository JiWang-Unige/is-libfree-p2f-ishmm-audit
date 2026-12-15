#!/bin/bash
# resume_eval_v1.sh <seed> -- deviation F-10: rerun steps 3-5 of single_v1.sh after the f05 pairs-subset fix.
# Verifies MANIFEST_v1.sha256 for every file except scripts/f05_eval.py, whose new hash is pinned in
# MANIFEST_v1_F10.sha256; re-verifies every model hash; does not retrain or re-decode.
set -u; SEED=$1; cd /home/ji/p2f/v1
P=/home/ji/envs/te_benchmark/bin/python; RD=runs/seed$SEED; OUT=results/seed$SEED; mkdir -p $OUT
log() { echo "$(date +%F_%T) $*" >> logs/single_seed$SEED.log; }
run() { ( ulimit -v 16000000; taskset -c "$@" ); }
grep -v " scripts/f05_eval.py$" MANIFEST_v1.sha256 | sha256sum --quiet -c - || { log "FAIL resume manifest"; exit 1; }
sha256sum --quiet -c MANIFEST_v1_F10.sha256 || { log "FAIL resume f05 pin"; exit 1; }
for m in U1 U1mix U0b U0a U0bhl U1anc2 U1anc4 U0bnte; do
  [ "$(sha256sum $RD/$m/model.pt | cut -c1-64)" = "$(cat $RD/$m/model.sha)" ] || { log "FAIL resume model $m"; exit 1; }
  [ "$(cat $RD/$m/manifest.hash)" = "$(sha256sum MANIFEST_v1.sha256 | cut -c1-16)" ] || { log "FAIL resume mhash $m"; exit 1; }
done
log "resume F-10 start"
# 3. S-elem evaluation (head-to-head, U2 OOF + final, diagnostics)
M="U0a=$RD/U0a/segs U0b=$RD/U0b/segs U1=$RD/U1/segs U1mix=$RD/U1mix/segs"
X="U0bhl=$RD/U0bhl/segs U1anc2=$RD/U1anc2/segs U1anc4=$RD/U1anc4/segs U0bnte=$RD/U0bnte/segs"
run 2-5 $P scripts/f05_eval.py --setting S-elem --events sets/selem_events.tsv --tracks tracks \
  --p2a_pred /home/ji/p2a/a1/dec_a_elem/pred.tsv --pairs /home/ji/p2a/a1/pairs.tsv --out $OUT/selem \
  --models $M --extra $X > logs/eval_seed$SEED.log 2>&1 || { log "FAIL f05"; exit 1; }

# 4. Q1 verdict on the panel (U2-final applied to panel segs of its base model, no selection)
run 2-5 $P scripts/f08_apply_u2.py $OUT/selem/u2_final.json $RD/U1/panel $RD/U1mix/panel \
  $RD/U2final/panel synp_h1 synp_h2 synp_h3 synp_e1 synp_neg1 synp_neg2 >> logs/single_seed$SEED.log
S2=(); if [ "$SEED" != 1 ]; then S2=(--seed2 results/seed1/q1_verdict.json); fi   # other-seed confirmation
run 2-5 $P scripts/f07_identify.py panel $OUT/selem $OUT/q1_verdict.json "${S2[@]}" \
  U0a=$RD/U0a/panel U0b=$RD/U0b/panel U1=$RD/U1/panel U2final=$RD/U2final/panel U0bnte=$RD/U0bnte/panel \
  > logs/q1_seed$SEED.log 2>&1 || { log "FAIL f07"; exit 1; }

# 5. diagnostics: flank consistency and Q3 (seed 1 only)
if [ "$SEED" = 1 ]; then
  run 2-5 $P scripts/f10_flank_diag.py sets/selem_events.tsv tracks $OUT/selem/pred_events.tsv $OUT/selem/flank > logs/flank.log 2>&1 || { log "FAIL f10"; exit 1; }
  run 2-5 $P scripts/f11_q3.py sets $RD/U1 $RD/q3 2-5 > logs/q3.log 2>&1 || { log "FAIL q3"; exit 1; }
fi
log "SINGLE ALLDONE seed $SEED"
