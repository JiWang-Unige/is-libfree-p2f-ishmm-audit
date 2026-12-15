#!/bin/bash
# P2-F formal single-seed run (PREREG v1.0 §5; supersedes single_chain.sh). Start only after the PREREG v1.0 freeze
# commit and after prep_v1.sh wrote "PREP_V1 ALLDONE". Fail-closed (set -euo pipefail), R2 P0-12:
#  - MANIFEST_v1.sha256 (scripts, inputs, sets, tracks, panel) must verify before training and again before evaluation;
#  - a trained model is reused only if args.json has steps_done == 1500 AND records the manifest hash;
#  - a decode output is reused only if its .sha sidecar names the recomputed model.pt hash AND the track hash;
#  - the P2-A evaluation inputs (pred.tsv, pairs.tsv) are part of MANIFEST_v1.sha256;
#  - f05/f07 abort on any missing model x genome output, missing P2-A method or pairs.tsv, or illegal coordinates.
# Usage: single_v1.sh <seed>   (seed 1 = formal single seed; seed 2/3 only under PREREG §5.6 / §6.1 confirmation)
# <= 8 cores (lanes 2-5 and 6,7,10,11), ulimit -v 16 GB per process.
set -euo pipefail
SEED=${1:?seed}
V=/home/ji/p2f/v1; cd $V
P=/home/ji/envs/te_benchmark/bin/python
export TMPDIR=$V/tmp
readonly STEPS=1500
RD=runs/seed$SEED; OUT=results/seed$SEED; mkdir -p $RD $OUT logs
log() { echo "$(date +%F_%T) $*" >> logs/single_seed$SEED.log; }
run() { ( ulimit -v 16000000; taskset -c "$@" ); }
grep -q "PREP_V1 ALLDONE" logs/prep.log || { log "FAIL prep not done"; exit 1; }
sha256sum --quiet -c MANIFEST_v1.sha256 || { log "FAIL manifest"; exit 1; }
MH=$(sha256sum MANIFEST_v1.sha256 | cut -c1-16)
run 2,3 $P scripts/test_p2f.py > logs/tests_seed$SEED.log 2>&1 || { log "FAIL tests"; exit 1; }
POOL=$(sed 's#^#tracks/#; s#$#.npz#' sets/pool_genomes.txt | paste -sd,)

# 1. pretrain 8 models on the pool
train() { local cores=$1 name=$2; shift 2; local R=$RD/$name
  if [ -f $R/args.json ] && grep -q "\"steps_done\": $STEPS" $R/args.json && [ -f $R/manifest.hash ] \
     && [ "$(cat $R/manifest.hash)" = "$MH" ]; then return 0; fi
  rm -f $R/model.pt $R/args.json; mkdir -p $R
  run $cores $P scripts/f01_ishmm.py train --tracks $POOL --out $R --steps $STEPS --threads 4 --seed $SEED "$@" > $R/train.out 2>&1
  grep -q "\"steps_done\": $STEPS" $R/args.json || { log "FAIL train $name"; return 1; }
  echo $MH > $R/manifest.hash; sha256sum $R/model.pt | cut -c1-64 > $R/model.sha
  log "trained $name"; }
( train 2-5 U1 --level U1 --copyfac && train 2-5 U0b --level U0b --copyfac && train 2-5 U0bhl --level U0b --copyfac --hostlearn \
  && train 2-5 U1anc2 --level U1 --copyfac --anc_host 1e-2 ) & p1=$!
( train 6,7,10,11 U1mix --level U1 && train 6,7,10,11 U0a --level U0a && train 6,7,10,11 U1anc4 --level U1 --copyfac --anc_host 1e-4 \
  && train 6,7,10,11 U0bnte --level U0b --copyfac --notrkenc ) & p2=$!
wait $p1 && wait $p2 || { log "FAIL training stage"; exit 1; }

# 2. decode S-elem genomes + panel genomes with every model
MODELS=(U1 U1mix U0b U0a U0bhl U1anc2 U1anc4 U0bnte)
dec_lane() { local cores=$1; shift
  for name in "${MODELS[@]}"; do local R=$RD/$name; mkdir -p $R/segs $R/panel
    local MS=$(sha256sum $R/model.pt | cut -c1-64)                          # R3 P0-12: recompute, compare
    [ "$MS" = "$(cat $R/model.sha)" ] || { echo "$(date +%F_%T) FAIL model hash $name" >> logs/single_seed$SEED.log; return 1; }
    for g in "$@"; do
      if [[ $g == synp* ]]; then T=panel/$g.npz; O=$R/panel/$g.segs.tsv; else T=tracks/$g.npz; O=$R/segs/$g.segs.tsv; fi
      local KEY="$MS $(sha256sum $T | cut -c1-64)"                          # sidecar binds model + track hash
      [ -f $O ] && [ -f $O.sha ] && [ "$(cat $O.sha)" = "$KEY" ] && continue
      rm -f $O $O.sha
      run $cores $P scripts/f01_ishmm.py decode --model $R/model.pt --tracks $T --out $O --threads 4 >> $R/decode.log 2>&1 || { echo "$(date +%F_%T) FAIL decode $name $g" >> logs/single_seed$SEED.log; return 1; }
      echo "$KEY" > $O.sha
    done; done; }
EV=($(cat sets/eval_genomes.txt) synp_h1 synp_h2 synp_h3 synp_e1 synp_neg1 synp_neg2); H=$(( ${#EV[@]} / 2 ))
dec_lane 2-5 "${EV[@]:0:$H}" & p1=$!; dec_lane 6,7,10,11 "${EV[@]:$H}" & p2=$!
wait $p1 && wait $p2 || { log "FAIL decode stage"; exit 1; }
log "decoded"
sha256sum --quiet -c MANIFEST_v1.sha256 || { log "FAIL manifest before eval"; exit 1; }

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
