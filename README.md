# Sensegrity: Unsupervised Detection of Cyberattacks and Compromised Sensor Integrity in Manufacturing

Code and result artifacts for the paper.

The method detects corruption of a networked sensor by predicting its signal
from the remaining trusted sensors and flagging runs whose reconstruction
residuals are anomalously sustained. It requires no labeled attack examples, no
process model, and no assumptions about attack type or intensity at deployment.
Nothing in the detector is specialized to the process or the sensor suite: it
consumes raw normalized waveform windows, one architecture and hyperparameter
set serves every sensor, and both thresholds are percentiles of a clean
validation distribution.

## Layout

```
reproduce.sh  rerun the baseline comparison and the ablation on one machine
code/         all Python, flat by design (see code/README.md)
notebooks/    figure generation
results/      JSON result artifacts for every experiment
figures/      generated figures
cluster/      Slurm scripts for the original runs; not needed to reproduce
```

## Reproducing the reported numbers

Every results table and every results number quoted in the manuscript prose is
generated from the JSON artifacts in `results/`. Neither is typed by hand. To
regenerate them:

```bash
cd code
python make_paper_tables.py
```

This writes `tab_baseline_comparison.tex`, `tab_baseline_replay.tex`,
`tab_baseline_variants.tex`, `tab_ablation.tex`, `prose_numbers.tex`, and
`cost_numbers.tex` into `manuscript/overleaf/Project_A_JS` and
`manuscript/overleaf/Project_A_SI`, and `key_numbers.json` into `manuscript/`.
Those folders are created if absent; the manuscript sources themselves are not
part of this repository while the paper is under review.

To rerun the experiments themselves from the raw signal cache, on any single
machine:

```bash
./reproduce.sh
```

This runs the seven baselines across all five stratified splits, aggregates
them, and runs the target-excluded versus target-included ablation. The
accelerator is detected automatically: CUDA if present, then Apple MPS, then
CPU. Force one with `DEV=cpu ./reproduce.sh`. No cluster or scheduler is
required.

The individual runners can also be called directly:

```bash
cd code
python run_experiment.py --split-mode stratified --split-idx N        # N = 0..4
python run_baselines.py --split-mode stratified --split-idx N
python run_baselines.py --split-mode stratified --aggregate
python run_ablation_target_included.py --split-idx N --arms both
python run_ablation_target_included.py --aggregate
python bench_inference.py
```

`code/README.md` documents each module and runner.

## Requirements

Python 3.10 or later, with `torch`, `numpy`, `scikit-learn`, `PyWavelets`, and
`matplotlib`. No GPU is required; the code selects CUDA, Apple MPS, or CPU
automatically, and mixed precision is enabled only on CUDA.

The reported runs used a single NVIDIA V100, where one per-sensor reconstructor
takes roughly 26 minutes, so training all four detectors for one split costs
about 1.7 GPU-hours. Expect substantially longer on MPS or CPU. Inference is
cheap on any device: scoring one weld takes 48 ms for a single protected sensor
and 190 ms for all four on the V100.

## What is not in this repository

**The raw signal cache.** The dataset is 270 runs of four sensors at 200 kHz,
which does not fit here. See the data availability statement in the paper.

**Trained model checkpoints.** Every reconstructor and classifier checkpoint is
excluded. The JSON artifacts in `results/` are sufficient to regenerate every
table and figure in the paper; the checkpoints are only needed to rerun
inference without retraining.

**Cluster logs and derived spreadsheets.** Removed as build products.

`cluster/` records how the reported runs were executed on the University of
Michigan Great Lakes cluster. Those scripts are site-specific and are not part
of the reproduction path; see `cluster/README.md`.

## Citation

Shin, J., Cleeman, J., Malhotra, R., and Shao, C. Sensegrity: Unsupervised
Detection of Cyberattacks and Compromised Sensor Integrity in Manufacturing.
Under review.

## Acknowledgment

Supported by the National Science Foundation, United States, under Grant Nos.
2433484 and 2434383.
