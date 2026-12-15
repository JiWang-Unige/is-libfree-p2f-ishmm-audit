#!/bin/bash
# P2-F preparation after ChatGPT R1 (before the PREREG v1 freeze). Fail-closed: any failure stops the chain.
# Stages: unit tests -> tracks (pool + S-elem) -> smoke rerun under corrected coordinates (R1 P0-01)
#         -> fresh synthetic panel (built, decoded only after the freeze) -> track-leak diagnostic (R1 P0-02).
# <= 8 cores (lanes 2-5 and 6,7,10,11), ulimit -v 16 GB per process; resumable (atomic outputs, skip if present).
set -euo pipefail
cd /home/ji/p2f
P=/home/ji/envs/te_benchmark/bin/python; PA=/home/ji/envs/p2a/bin/python
export TMPDIR=/home/ji/p2f/tmp BLASTBIN=/home/ji/envs/p2a/bin
log() { echo "$(date +%F_%T) $*" >> logs/prep.log; }
fna() { local f=/home/ji/p2a/raw/data/chrom/$1__chr.fna; [ -f $f ] || f=/home/ji/p2a/raw/venue/X4ws/data/chrom/$1__chr.fna; [ -f $f ] || { echo "no fasta $1" >&2; return 1; }; echo $f; }
run() { ( ulimit -v 16000000; taskset -c "$@" ); }

# 0. unit tests
run 2,3 $P scripts/test_p2f.py > logs/tests.log 2>&1 || { log "FAIL tests"; exit 1; }
log "tests passed"

# 1. tracks for pool + S-elem genomes
trk_lane() { local cores=$1; shift
  for g in "$@"; do [ -f tracks/$g.npz ] && continue
    run $cores $P scripts/f00_tracks.py $(fna $g) tracks/$g.npz /home/ji/p2a/anchors/$g.loci.tsv >> logs/tracks.log 2>&1 || { echo "FAIL tracks $g" >> logs/prep.log; return 1; }
  done; }
ALL=($(cat sets/pool_genomes.txt sets/eval_genomes.txt | sort -u)); H=$(( ${#ALL[@]} / 2 ))
trk_lane 2-5 "${ALL[@]:0:$H}" & p1=$!; trk_lane 6,7,10,11 "${ALL[@]:$H}" & p2=$!
wait $p1 && wait $p2 || { log "FAIL tracks stage"; exit 1; }
for g in "${ALL[@]}"; do [ -f tracks/$g.npz ] || { log "FAIL missing tracks $g"; exit 1; }; done
log "tracks done (${#ALL[@]})"

# 2. smoke rerun with corrected coordinates and de-duplicated HSPs (synthetic genomes rebuilt from the same seeds)
HOST=GCF_037713025.1
[ -f tracks/$HOST.npz ] || run 2-5 $P scripts/f00_tracks.py $(fna $HOST) tracks/$HOST.npz /home/ji/p2a/anchors/$HOST.loci.tsv >> logs/tracks.log 2>&1
for s in 1 2; do
  [ -f tracks/syn$s.npz ] && continue
  $P scripts/f02_synth.py $(fna $HOST) tracks/$HOST.npz /home/ji/p2a/anchors/$HOST.loci.tsv synth/donors.tsv synth/syn$s $s easy >> logs/prep.log
  run 2-5 $PA /home/ji/p2a/a01_anchor.py synth/syn$s.fna synth/anc 4 > /dev/null
  run 2-5 $P scripts/f00_tracks.py synth/syn$s.fna tracks/syn$s.npz synth/anc/syn$s.fna.loci.tsv >> logs/tracks.log 2>&1
done
for g in GCF_013488105.1 GCF_901543625.1; do [ -f tracks/$g.npz ] || run 2-5 $P scripts/f00_tracks.py $(fna $g) tracks/$g.npz /home/ji/p2a/anchors/$g.loci.tsv >> logs/tracks.log 2>&1; done
smoke() { local cores=$1; shift
  for job in "$@"; do L=${job%%:*}; G=${job##*:}; R=runs/smoke4_${L}_${G}; [ -f $R/.done ] && continue; mkdir -p $R
    run $cores $P scripts/f01_ishmm.py train --level ${L%mix} $([ "${L%mix}" = "$L" ] && echo --copyfac) --tracks tracks/$G.npz --out $R --steps 300 --threads 4 > $R/train.out 2>&1
    run $cores $P scripts/f01_ishmm.py decode --model $R/model.pt --tracks tracks/$G.npz --out $R/segs.tsv --threads 4 > $R/decode.out 2>&1
    if [[ $G == syn* ]]; then T=synth/$G.truth.tsv; X=""; else T=splits_DP1_v1.tsv; X=$G; fi
    echo "$L $G $($P scripts/f03_eval_smoke.py $R/segs.tsv $T tracks/$G.npz $X)" >> logs/smoke4.log; touch $R/.done; done; }
smoke 2-5 U1:syn1 U1:GCF_013488105.1 U0b:GCF_901543625.1 & p1=$!
smoke 6,7,10,11 U0b:syn1 U1:GCF_901543625.1 U0b:GCF_013488105.1 & p2=$!
wait $p1 && wait $p2 || { log "FAIL smoke4"; exit 1; }
log "smoke4 done"

# 3. fresh synthetic panel (3 hard + 1 easy + 1 negative control), tracks only
mkdir -p panel
[ -f panel/donors.tsv ] || $P scripts/f09_panel.py sets /home/ji/p2a/anchors panel >> logs/prep.log
mapfile -t HOSTS < <(cut -f1 panel/hosts.txt)
spec=("synp_h1:${HOSTS[0]}:101:hard" "synp_h2:${HOSTS[1]}:102:hard" "synp_h3:${HOSTS[2]}:103:hard" "synp_e1:${HOSTS[3]}:104:easy" "synp_neg1:${HOSTS[0]}:105:none")
for sp in "${spec[@]}"; do IFS=: read id h seed mode <<< "$sp"
  [ -f panel/$id.npz ] && continue
  $P scripts/f02_synth.py $(fna $h) tracks/$h.npz /home/ji/p2a/anchors/$h.loci.tsv panel/donors.tsv panel/$id $seed $mode >> logs/prep.log
  run 2-5 $PA /home/ji/p2a/a01_anchor.py panel/$id.fna panel/anc 4 > /dev/null
  run 2-5 $P scripts/f00_tracks.py panel/$id.fna panel/$id.npz panel/anc/$id.fna.loci.tsv >> logs/tracks.log 2>&1
done
log "panel built"

# 4. track-leak diagnostic (R1 P0-02 test 2)
[ -f results/leak_diag.tsv ] || { mkdir -p results; run 2-5 $P scripts/f06_leak_diag.py $(fna GCF_013488105.1) results/leak_diag.tsv > logs/leak_diag.log 2>&1; }
log "PREP ALLDONE"
