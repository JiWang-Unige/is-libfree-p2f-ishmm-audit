#!/bin/bash
# P2-F mechanism smoke: levels x genomes, train on the target genome itself (unsupervised), decode, evaluate.
# Two lanes of 4 threads (cores 2-5 and 6,7,10,11); resumable via .done markers; ulimit -v 16 GB per process.
cd /home/ji/p2f
P=/home/ji/envs/te_benchmark/bin/python
lane() {  # $1 cores, then list of "level:genome"
  local cores=$1; shift
  for job in "$@"; do
    L=${job%%:*}; G=${job##*:}; R=runs/smoke2_${L}_${G}
    [ -f $R/.done ] && continue
    mkdir -p $R
    ( ulimit -v 16000000
      taskset -c $cores $P scripts/f01_ishmm.py train --level $L --tracks tracks/$G.npz --out $R --steps 300 --threads 4 > $R/train.out 2>&1 &&
      taskset -c $cores $P scripts/f01_ishmm.py decode --model $R/model.pt --tracks tracks/$G.npz --out $R/segs.tsv --threads 4 > $R/decode.out 2>&1 ) || { echo "FAIL $job" >> logs/smoke2.log; continue; }
    if [[ $G == syn* ]]; then T=synth/$G.truth.tsv; X=""; else T=splits_DP1_v1.tsv; X=$G; fi
    echo "$L $G $($P scripts/f03_eval_smoke.py $R/segs.tsv $T tracks/$G.npz $X)" >> logs/smoke2.log
    touch $R/.done
  done
}
lane 2-5 U0b:syn1 U1:syn1 U0b:GCF_901543625.1 U1:GCF_901543625.1 U0a:syn1 &
lane 6,7,10,11 U0b:GCF_013488105.1 U1:GCF_013488105.1 U0b:syn2 U1:syn2 U0a:GCF_013488105.1 &
wait
echo ALLDONE >> logs/smoke2.log
