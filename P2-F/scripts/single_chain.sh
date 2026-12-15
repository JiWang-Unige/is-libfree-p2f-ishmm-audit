#!/bin/bash
# P2-F formal single-seed run (PREREG v1 §5). Start only after the PREREG v1.0 freeze commit and after
# prep_chain.sh wrote "PREP ALLDONE". Fail-closed (set -euo pipefail): any failure stops the chain, no ALLDONE.
# <= 8 cores (lanes 2-5 and 6,7,10,11), ulimit -v 16 GB per process; resumable (args.json steps_done, atomic segs).
set -euo pipefail
cd /home/ji/p2f
P=/home/ji/envs/te_benchmark/bin/python
export TMPDIR=/home/ji/p2f/tmp
STEPS=1500
log() { echo "$(date +%F_%T) $*" >> logs/single.log; }
run() { ( ulimit -v 16000000; taskset -c "$@" ); }
grep -q "PREP ALLDONE" logs/prep.log || { log "FAIL prep not done"; exit 1; }
run 2,3 $P scripts/test_p2f.py > logs/tests_single.log 2>&1 || { log "FAIL tests"; exit 1; }
POOL=$(sed 's#^#tracks/#; s#$#.npz#' sets/pool_genomes.txt | paste -sd,)

# 1. pretrain 7 models on the pool (seed 1)
train() { local cores=$1 name=$2; shift 2; local R=runs/single/$name
  if [ -f $R/args.json ] && grep -q "\"steps_done\": $STEPS" $R/args.json; then return 0; fi
  mkdir -p $R
  run $cores $P scripts/f01_ishmm.py train --tracks $POOL --out $R --steps $STEPS --threads 4 --seed 1 "$@" > $R/train.out 2>&1
  grep -q "\"steps_done\": $STEPS" $R/args.json || { log "FAIL train $name"; return 1; }
  log "trained $name"; }
( train 2-5 U1 --level U1 --copyfac && train 2-5 U0b --level U0b --copyfac && train 2-5 U0bhl --level U0b --copyfac --hostlearn \
  && train 2-5 U1anc2 --level U1 --copyfac --anc_host 1e-2 ) & p1=$!
( train 6,7,10,11 U1mix --level U1 && train 6,7,10,11 U0a --level U0a && train 6,7,10,11 U1anc4 --level U1 --copyfac --anc_host 1e-4 ) & p2=$!
wait $p1 && wait $p2 || { log "FAIL training stage"; exit 1; }

# 2. decode S-elem genomes + panel genomes with every model
MODELS=(U1 U1mix U0b U0a U0bhl U1anc2 U1anc4)
dec_lane() { local cores=$1; shift
  for name in "${MODELS[@]}"; do local R=runs/single/$name; mkdir -p $R/segs $R/panel
    for g in "$@"; do
      if [[ $g == synp* ]]; then T=panel/$g.npz; O=$R/panel/$g.segs.tsv; else T=tracks/$g.npz; O=$R/segs/$g.segs.tsv; fi
      [ -f $O ] && continue
      run $cores $P scripts/f01_ishmm.py decode --model $R/model.pt --tracks $T --out $O --threads 4 >> $R/decode.log 2>&1 || { log "FAIL decode $name $g"; return 1; }
    done; done; }
EV=($(cat sets/eval_genomes.txt) synp_h1 synp_h2 synp_h3 synp_e1 synp_neg1); H=$(( ${#EV[@]} / 2 ))
dec_lane 2-5 "${EV[@]:0:$H}" & p1=$!; dec_lane 6,7,10,11 "${EV[@]:$H}" & p2=$!
wait $p1 && wait $p2 || { log "FAIL decode stage"; exit 1; }
log "decoded"

# 3. S-elem evaluation (head-to-head, U2 OOF + final, diagnostics)
M="U0a=runs/single/U0a/segs U0b=runs/single/U0b/segs U1=runs/single/U1/segs U1mix=runs/single/U1mix/segs"
X="U0bhl=runs/single/U0bhl/segs U1anc2=runs/single/U1anc2/segs U1anc4=runs/single/U1anc4/segs"
run 2-5 $P scripts/f05_eval.py --setting S-elem --events sets/selem_events.tsv --tracks tracks \
  --p2a_pred /home/ji/p2a/a1/dec_a_elem/pred.tsv --pairs /home/ji/p2a/a1/pairs.tsv --out results/single_selem \
  --models $M --extra $X > logs/eval_single.log 2>&1 || { log "FAIL f05"; exit 1; }

# 4. Q1 verdict on the fresh panel (U2-final applied to panel segs of its base model, no selection)
run 2-5 $P scripts/f08_apply_u2.py results/single_selem/u2_final.json runs/single/U1/panel runs/single/U1mix/panel \
  runs/single/U2final/panel synp_h1 synp_h2 synp_h3 synp_e1 synp_neg1 >> logs/single.log
run 2-5 $P scripts/f07_identify.py panel results/single_selem results/single_selem/q1_verdict.json \
  U0a=runs/single/U0a/panel U0b=runs/single/U0b/panel U1=runs/single/U1/panel U2final=runs/single/U2final/panel \
  > logs/q1.log 2>&1 || { log "FAIL f07"; exit 1; }

# 5. diagnostics: flank consistency (R1 §5.1) and Q3 (§5.5)
run 2-5 $P scripts/f10_flank_diag.py sets/selem_events.tsv tracks results/single_selem/pred_events.tsv results/single_selem/flank > logs/flank.log 2>&1 || { log "FAIL f10"; exit 1; }
run 2-5 $P scripts/f11_q3.py sets runs/single/U1 runs/single/q3 2-5 > logs/q3.log 2>&1 || { log "FAIL q3"; exit 1; }
log "SINGLE ALLDONE"
