#!/bin/bash
# Regenerate all figure data. Run from the data/ directory:  cd data && bash ../code/regen.sh
export OPENBLAS_NUM_THREADS=1 PYTHONPATH="$(cd "$(dirname "$0")" && pwd)"
C="$PYTHONPATH"; mkdir -p runs co new
python $C/scan3.py scan2_mag.pkl -3 1 21 0 3 26
python $C/scan3.py scan3_fine.pkl -3 1 41 0 0.8 41
python $C/scan_sh.py
sed "s#python \([a-z_0-9]*\.py\)#python $C/\1#" $C/regen_jobs.txt | tr '\n' '\0' | xargs -0 -P2 -I{} sh -c '{}'
