#!/bin/bash

ALPHAS_all=()

step=0.1

for a in $(seq 0 $step 1); do
  for b in $(seq 0 $step 1); do
    c=$(printf "%.1f" "$(echo "1 - $a - $b" | bc)")
    # Keep only valid simplex points
    awk -v c="$c" 'BEGIN { exit !(c >= 0) }'
    if [ $? -eq 0 ]; then
      ALPHAS_all+=("$(printf "%.1f,%.1f,%.1f" $a $b $c)")
    fi
  done
done

echo "${ALPHAS_all[@]}"