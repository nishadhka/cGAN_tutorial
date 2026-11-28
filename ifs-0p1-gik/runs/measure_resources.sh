#!/bin/bash
# measure.sh <label> <cores> <product> <max_step>: wall time, peak RSS of the whole tree, disk
cd ~/cGAN_tutorial/ifs-0p1-gik
W=/srv/state/ifs0p1/work/sizing/$1; rm -rf $W; mkdir -p $W
export PY=/srv/state/ifs0p1/venv/bin/python TFPY=/srv/state/ifs0p1/venv-infer/bin/python \
       OUTDIR=$W/nc IFS0P1_LOCAL_ROOT=$W/icechunk TIMING=$W/timing.tsv HOME=/home/ubuntu
t0=$(date +%s)
PRODUCTS=$3 MAX_STEP=$4 taskset -c $2 bash run_local.sh 2026112700 > $W/run.log 2>&1 &
top=$!; peak=0
while kill -0 $top 2>/dev/null; do
  pids=$(ps -eo pid=,ppid= | awk -v r=$top '{p[$1]=$2} END{for(i in p){j=i; while(j>1){if(j==r){print i; break} j=p[j]}} print r}')
  rss=$(ps -o rss= -p $(echo $pids | tr ' ' ,) 2>/dev/null | awk '{s+=$1} END{print s+0}')
  [ $rss -gt $peak ] && peak=$rss; sleep 1
done
wait $top; rc=$?
printf "%s cores=%s rc=%s wall=%ss peakRSS=%.2fGB disk=%s verdict=%s\n" $1 $2 $rc $(( $(date +%s)-t0 )) \
  $(awk -v p=$peak "BEGIN{print p/1048576}") "$(du -sh $W | cut -f1)" "$(grep -o 'VERDICT *[A-Z]*' $W/run.log | tail -1)"
