#!/bin/bash
# per run and step: latest Last-Modified of the 8 files the readiness check needs, on S3 and GCS
unset $(env | grep -o '^AWS_[A-Z_]*')
S=https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com
G=https://storage.googleapis.com/ecmwf-open-data
lm() { curl -s -I "$1" | awk -F': ' 'tolower($1)=="last-modified"{print $2}' | tr -d '\r'; }
latest() {  # base d h st
  local m=0 s x t e
  for s in enfo/$2$3"0000"-$4h-enfo-ef-pl enfo/$2$3"0000"-$4h-enfo-ef-sfc oper/$2$3"0000"-$4h-oper-fc-pl oper/$2$3"0000"-$4h-oper-fc-sfc; do
    for x in index grib2; do
      t=$(lm "$1/$2/$3z/ifs/0p1/$s.$x"); [ -z "$t" ] && { echo -; return; }
      e=$(date -u -d "$t" +%s); [ $e -gt $m ] && m=$e
    done
  done; echo $m
}
printf "%-12s %4s  %-6s %-6s %6s\n" run step S3 GCS lag_min
for d in 20261119 20261120 20261121 20261122 20261123; do for h in 00 06 12 18; do
  for st in 54 $([ $h = 00 ] && echo 174); do
    a=$(latest $S $d $h $st); b=$(latest $G $d $h $st)
    fa=$([ "$a" = - ] && echo - || date -u -d @$a +%H:%M); fb=$([ "$b" = - ] && echo - || date -u -d @$b +%H:%M)
    lag=$([ "$a" != - ] && [ "$b" != - ] && echo $(( (b-a)/60 )) || echo -)
    printf "%-12s %4s  %-6s %-6s %6s\n" "$d ${h}z" $st $fa $fb $lag
  done; done; done
