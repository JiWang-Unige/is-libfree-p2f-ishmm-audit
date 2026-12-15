#!/bin/bash
# P2-F v1 preparation (after ChatGPT R2; supersedes prep_chain.sh). Everything is rebuilt from scratch in a fresh
# directory /home/ji/p2f/v1 -- no file from earlier runs is reused (R2 P0-12). Fail-closed (set -euo pipefail).
# Stages: unit tests -> sets + isolation assertions (f04) -> tracks_v1 for pool + S-elem -> synthetic panel
#         (3 hard, 1 easy, 2 negative controls; built now, decoded only after the freeze) -> leak diagnostic
#         -> MANIFEST_v1.sha256 over scripts, inputs, sets, tracks and panel (verified by single_v1.sh).
# <= 8 cores (lanes 2-5 and 6,7,10,11; never 0 or 8), ulimit -v 16 GB per process; resumable within v1 only.
set -euo pipefail
V=/home/ji/p2f/v1; cd $V
P=/home/ji/envs/te_benchmark/bin/python; PA=/home/ji/envs/p2a/bin/python
export TMPDIR=$V/tmp BLASTBIN=/home/ji/envs/p2a/bin
mkdir -p logs tmp sets tracks panel results
log() { echo "$(date +%F_%T) $*" >> logs/prep.log; }
fna() { local f=/home/ji/p2a/raw/data/chrom/$1__chr.fna; [ -f $f ] || f=/home/ji/p2a/raw/venue/X4ws/data/chrom/$1__chr.fna; [ -f $f ] || { echo "no fasta $1" >&2; return 1; }; echo $f; }
run() { ( ulimit -v 16000000; taskset -c "$@" ); }
IN=(/home/ji/p2f/splits_DP1_v1.tsv /home/ji/p2f/manifest_v2.tsv /home/ji/p2f/dp1_tfamily_supplement.tsv
    /home/ji/p2f/selem_events.txt /home/ji/p2a/in/panel12_truth_v2_o.tsv)
for f in "${IN[@]}"; do [ -f $f ] || { log "FAIL missing input $f"; exit 1; }; done

# 0. unit tests
run 2,3 $P scripts/test_p2f.py > logs/tests.log 2>&1 || { log "FAIL tests"; exit 1; }
log "tests passed"

# 1. sets with isolation assertions
$P scripts/f04_sets.py "${IN[0]}" "${IN[1]}" "${IN[2]}" "${IN[3]}" sets "${IN[4]}" > logs/sets.log 2>&1 || { log "FAIL f04"; exit 1; }
grep -q FAIL sets/isolation_assertions.txt && { log "FAIL isolation"; exit 1; }
log "sets built: $(tail -1 logs/sets.log)"

# 2. tracks_v1 for pool + S-elem genomes (fresh; f01 refuses any npz without version tracks_v1)
trk_lane() { local cores=$1; shift
  for g in "$@"; do [ -f tracks/$g.npz ] && continue
    run $cores $P scripts/f00_tracks.py $(fna $g) tracks/$g.npz /home/ji/p2a/anchors/$g.loci.tsv >> logs/tracks.log 2>&1 || { echo "$(date +%F_%T) FAIL tracks $g" >> logs/prep.log; return 1; }
  done; }
ALL=($(cat sets/pool_genomes.txt sets/eval_genomes.txt | sort -u)); H=$(( ${#ALL[@]} / 2 ))
trk_lane 2-5 "${ALL[@]:0:$H}" & p1=$!; trk_lane 6,7,10,11 "${ALL[@]:$H}" & p2=$!
wait $p1 && wait $p2 || { log "FAIL tracks stage"; exit 1; }
for g in "${ALL[@]}"; do [ -f tracks/$g.npz ] || { log "FAIL missing tracks $g"; exit 1; }; done
log "tracks done (${#ALL[@]})"

# 3. synthetic panel: 3 hard + 1 easy positives; neg1 = host repeats removed, neg2 = host repeats kept (R2 P0-09)
[ -f panel/donors.tsv ] || $P scripts/f09_panel.py sets /home/ji/p2a/anchors panel >> logs/prep.log
mapfile -t HOSTS < <(cut -f1 panel/hosts.txt)
spec=("synp_h1:${HOSTS[0]}:101:hard" "synp_h2:${HOSTS[1]}:102:hard" "synp_h3:${HOSTS[2]}:103:hard"
      "synp_e1:${HOSTS[3]}:104:easy" "synp_neg1:${HOSTS[0]}:105:none" "synp_neg2:${HOSTS[1]}:106:nonehard")
for sp in "${spec[@]}"; do IFS=: read id h seed mode <<< "$sp"
  [ -f panel/$id.npz ] && continue
  $P scripts/f02_synth.py $(fna $h) tracks/$h.npz /home/ji/p2a/anchors/$h.loci.tsv panel/donors.tsv panel/$id $seed $mode >> logs/prep.log
  run 2-5 $PA /home/ji/p2a/a01_anchor.py panel/$id.fna panel/anc 4 > /dev/null
  run 2-5 $P scripts/f00_tracks.py panel/$id.fna panel/$id.npz panel/anc/$id.fna.loci.tsv >> logs/tracks.log 2>&1
done
for id in synp_neg1 synp_neg2; do log "$id residual transposase anchor loci: $(( $(wc -l < panel/anc/$id.fna.loci.tsv) - 1 ))"; done
log "panel built"

# 4. track-leak diagnostic (all three partner slots)
[ -f results/leak_diag.tsv ] || run 2-5 $P scripts/f06_leak_diag.py $(fna GCF_013488105.1) results/leak_diag.tsv > logs/leak_diag.log 2>&1
log "leak diag done"

# 5. manifest (verified before every formal step)
{ sha256sum "${IN[@]}" /home/ji/p2a/a1/dec_a_elem/pred.tsv /home/ji/p2a/a1/pairs.tsv scripts/*.py scripts/*.sh sets/* panel/*.npz panel/*.truth.tsv panel/*.fna panel/donors.tsv panel/hosts.txt
  sha256sum tracks/*.npz; } > MANIFEST_v1.sha256.tmp && mv MANIFEST_v1.sha256.tmp MANIFEST_v1.sha256
log "manifest: $(wc -l < MANIFEST_v1.sha256) files"
log "PREP_V1 ALLDONE"
