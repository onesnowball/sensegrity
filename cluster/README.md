# cluster/

Slurm batch scripts for the runs reported in the paper. **These are not needed
to reproduce anything.** They are included as a record of how the reported runs
were executed, and they are specific to the University of Michigan Great Lakes
cluster.

To reproduce the results on any single machine, use `reproduce.sh` in the
repository root instead. It needs no scheduler and no cluster account.

The scripts read `HOST`, `BASE`, and `ACCOUNT` from the environment and assume
Slurm with `module load`. Adapting them to another site means changing at
minimum the hostname, the module names in `setup_env.sh`, and the partition and
account arguments in `upload_and_submit.sh`.

| file | role |
|------|------|
| `setup_env.sh` | one-time environment build on the cluster login node |
| `upload_and_submit.sh` | sync the tree and submit the job arrays |
| `fetch_results.sh` | pull result artifacts back |
| `baselines.sbat` | baseline comparison, one array task per split |
| `ablation.sbat` | mechanism ablation, one array task per split |
| `aggregate.sbat` | cross-split aggregation |
| `bench.sbat` | inference latency benchmark |
