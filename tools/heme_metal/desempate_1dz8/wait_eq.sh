#!/bin/bash
cd ~/scratch_1dz8 || exit 9
while ! grep -q "^rc=" run_min.log; do sleep 30; done
grep -q "^rc=0" run_min.log || { echo "min failed"; echo "rc=4"; exit 4; }
bash run_eq.sh
