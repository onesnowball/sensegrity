# code/

All Python lives here, **flat on purpose**: every module imports its siblings by bare name
(`from attacks import ...`), so they must sit in one directory. Run scripts from inside `code/`,
or add `code/` to `sys.path` (the notebooks do this automatically).

## Shared library (imported by the runners; not run directly)

| Module | Role |
|--------|------|
| `config.py` | `ExperimentConfig` dataclass — all hyperparameters, paths, split configs, and deterministic seed functions (`base_seed = 237`). |
| `data.py` | Load the signal cache (`load_cache`) and build train/val/test splits. |
| `dwt_features.py` | `db4` DWT feature extraction (classifier input and reconstruction targets). |
| `models.py` | `SignalReconstructor` (WaveNet-style dilated CNN + context encoder + FiLM), plus `SignalDataset` and the SWA / adversarial training loop. |
| `attacks.py` | Sensor attack implementations: `zero_out`, `scale_attenuation/gain`, `rotation`, `replay_same/cross`, `bias`. |
| `attack_screening.py` | Calibrate intensity attacks to the target classifier-accuracy drop; aggregate canonical intensities. |
| `detection.py` | Per-window MSE residuals, two-stage percentile threshold (`τ_w` p99 window, `τ_r` p95 run), run scoring, detection metrics. |
| `classifier.py` | DWT-based 9-class welding classifier — full (4-sensor) and fallback (3-sensor) variants. |
| `reconstruction.py` | Detection-gated recovery experiment (fall back to a degraded classifier when a run is flagged). |
| `partial_attacks.py` | Partial-attack study — one seeded contiguous corrupted block per run (50/100/200/400 ms). |
| `evaluate.py` | Evaluation helpers: residuals on attacked data. |
| `export_results.py` | Write per-split summaries, cross-split averages, and Excel exports. |
| `figures.py` | Figure-generation helper functions (used by the figure notebooks). |
| `utils.py` | Small utilities (seeding, etc.). |

## Experiment runners (entry points)

### Single-sensor  (1 target reconstructed from the other 3)
| Script | Role |
|--------|------|
| `run_experiment.py` | Main orchestrator — one split: train reconstructors, calibrate detector, run all attacks, recovery, partial attacks; writes to `results/single_sensor/`. |
| `run_experiments_gpu0.py`, `run_experiments_gpu1.py` | Split the stratified / tool-holdout / surface-holdout repeats across two GPUs. |

### Multi-sensor  (2 or 3 targets reconstructed simultaneously — `multi2` / `multi3`)
| Script | Role |
|--------|------|
| `run_multi_sensor_experiment.py` | Main orchestrator for the multi-target robustness study; writes to `results/multi_sensor/`. |
| `run_multi_sensor_gpu0.py`, `run_multi_sensor_gpu1.py` | Two-GPU shards of the multi-sensor sweep. |

## Typical flow
1. Set `ExperimentConfig.cache_path` to `../data/runs_cache_1030_2025.pkl`.
2. `attack_screening.py` → canonical intensities.
3. `run_experiment.py` (single-sensor) and/or `run_multi_sensor_experiment.py` (multi-sensor).
4. Figures via the notebooks in `../notebooks/`.
