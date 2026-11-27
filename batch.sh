#!/bin/bash
CP="runc:shimc:src/cloudsim-3.0.3/jars/cloudsim-3.0.3.jar:src/cloudsim-3.0.3/jars/cloudsim-examples-3.0.3.jar"
WL=$PWD/src/cloudsim-3.0.3/examples/workload/planetlab
mkdir -p out
for d in 20110303 20110306 20110309 20110322 20110325 20110403 20110409 20110411 20110412 20110420; do
 for p in "thr 0.8" "mad 2.5" "iqr 1.5" "lr 1.2" "lrr 1.2"; do
  set -- $p; f=out/${d}_$1.txt
  grep -q "^Energy consumption: " $f 2>/dev/null && continue
  java -Xmx2g -cp $CP Run $WL $d $1 mmt $2 2>&1 | grep -v "^[0-9.]*: \|Picked" > $f
 done
done
echo ALLDONE > out/done
