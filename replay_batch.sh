#!/bin/bash
CP="runc:shimc:src/cloudsim-3.0.3/jars/cloudsim-3.0.3.jar:src/cloudsim-3.0.3/jars/cloudsim-examples-3.0.3.jar"
WL=$PWD/src/cloudsim-3.0.3/examples/workload/planetlab
mkdir -p rep
for d in 20110303 20110306 20110309; do for p in "thr 0.8" "mad 2.5" "lr 1.2"; do set -- $p
 java -Xmx2g -cp $CP Run $WL $d $1 mmt $2 2>&1 | grep -E "Migration of VM|been allocated to the host|^Energy consumption: |^Number of VM migrations|^SLA time per active|^SLA perf degradation|^Number of hosts" > rep/${d}_$1.txt
done; done; echo done > rep/done
