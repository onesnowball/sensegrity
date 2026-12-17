"""
Detection latency benchmark for the proposed cross-sensor detector.

Measures the cost of scoring ONE weld run (194 windows of 2048 samples,
stride 1024) with a frozen per-sensor reconstructor, at several batch sizes.

Why both batch sizes are reported: the research evaluation harness in
`detection.compute_window_residuals_signal` scores one window at a time
(batch 1), which dominates the experiment wall-clock. Batching is numerically
identical here because every BatchNorm1d runs in eval() mode on frozen running
statistics — verified to < 1e-6 max absolute deviation. The deployable latency
is therefore the batched figure; the batch-1 figure is reported for context on
experiment cost.

Writes results/timing/inference_benchmark.json.

Usage:
    python bench_inference.py --split-idx 0 --repeats 5
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from config import ExperimentConfig
from data import load_cache, load_split_indices
from models import SignalReconstructor
from detection import compute_window_residuals_signal

PKG_ROOT = Path(__file__).resolve().parent.parent


def build_windows(run_raw, input_sensors, stats, W, S):
    length = len(run_raw[input_sensors[0]])
    normed = {s: (np.asarray(run_raw[s], dtype=np.float32) - stats[s][0]) / stats[s][1]
              for s in input_sensors}
    starts = list(range(0, length - W + 1, S))
    xs = []
    for i, st in enumerate(starts):
        curr = np.stack([normed[s][st:st + W] for s in input_sensors])
        prev = (np.zeros_like(curr) if i == 0 else
                np.stack([normed[s][starts[i-1]:starts[i-1] + W] for s in input_sensors]))
        pos = np.full((1, W), st / max(1, length - 1), dtype=np.float32)
        xs.append(np.concatenate([curr, prev, pos], axis=0))
    return torch.tensor(np.stack(xs), dtype=torch.float32), starts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split-idx', type=int, default=0)
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--batch-sizes', type=int, nargs='+', default=[1, 16, 64, 194])
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--cache', default=str(PKG_ROOT / 'data' / 'runs_cache_1030_2025.pkl'))
    ap.add_argument('--model-dir', default=str(PKG_ROOT / 'models' / 'single_sensor'))
    ap.add_argument('--results-dir', default=str(PKG_ROOT / 'results' / 'single_sensor'))
    ap.add_argument('--out', default=str(PKG_ROOT / 'results' / 'timing' / 'inference_benchmark.json'))
    args = ap.parse_args()

    cfg = ExperimentConfig()
    dev = args.device
    W, S = cfg.window_size, cfg.stride
    cache = load_cache(args.cache)
    blob = load_split_indices(str(Path(args.results_dir) / 'splits' /
                                  f'split_stratified_{args.split_idx}.pkl'))
    rid = blob['test_ids'][0]

    gpu_name = (torch.cuda.get_device_name(0) if dev.startswith('cuda') else dev)
    out = {'device': dev, 'gpu': gpu_name, 'split_idx': args.split_idx,
           'run_id': str(rid), 'windows_per_run': None,
           'window_size': W, 'stride': S, 'repeats': args.repeats, 'sensors': {}}

    for spec in cfg.model_specs:
        sensor, trusted = spec['target'], spec['inputs']
        ck = torch.load(Path(args.model_dir) /
                        f'model_stratified_{args.split_idx}_{sensor}.pth',
                        map_location='cpu', weights_only=False)
        model = SignalReconstructor(
            n_input_sensors=len(trusted), hidden=cfg.signal_hidden_channels,
            skip_channels=cfg.signal_skip_channels, context_dim=cfg.signal_context_dim,
            dilations=cfg.signal_dilations, kernel_size=cfg.signal_kernel_size,
            dropout=cfg.signal_dropout)
        model.load_state_dict(ck['model_state_dict'])
        model.eval().to(dev)
        stats = ck['stats']
        X, starts = build_windows(cache[rid]['raw'], trusted, stats, W, S)
        out['windows_per_run'] = len(X)

        entry = {'n_params': sum(p.numel() for p in model.parameters()), 'batches': {}}
        for bs in args.batch_sizes:
            # warmup
            with torch.no_grad():
                for i in range(0, min(len(X), 2 * bs), bs):
                    model(X[i:i + bs].to(dev))
            if dev.startswith('cuda'):
                torch.cuda.synchronize()
            times = []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                with torch.no_grad():
                    for i in range(0, len(X), bs):
                        model(X[i:i + bs].to(dev))
                if dev.startswith('cuda'):
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            entry['batches'][str(bs)] = {
                'ms_per_run_mean': float(np.mean(times) * 1000),
                'ms_per_run_std': float(np.std(times) * 1000),
                'ms_per_window': float(np.mean(times) * 1000 / len(X)),
            }
            print(f"  {sensor:6s} batch={bs:4d}: "
                  f"{np.mean(times)*1000:8.1f} ms/run  "
                  f"({np.mean(times)*1000/len(X):.3f} ms/window)")

        # equivalence of batched vs the batch-1 research path
        ref = compute_window_residuals_signal(model, cache[rid]['raw'], trusted,
                                              sensor, stats, W, S, dev)
        mu_t, sd_t = stats[sensor]
        y = np.stack([(np.asarray(cache[rid]['raw'][sensor][st:st + W],
                                  dtype=np.float32) - mu_t) / sd_t for st in starts])
        with torch.no_grad():
            pred = np.concatenate([model(X[i:i + 64].to(dev)).cpu().numpy()
                                   for i in range(0, len(X), 64)])
        mine = ((pred - y) ** 2).mean(axis=1)
        entry['batched_vs_batch1_max_abs_dev'] = float(np.max(np.abs(np.array(ref) - mine)))
        out['sensors'][sensor] = entry
        model.cpu()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=2)
    print(f"\nwrote {args.out}")
    b1 = np.mean([out['sensors'][s]['batches']['1']['ms_per_run_mean'] for s in out['sensors']])
    bb = np.mean([out['sensors'][s]['batches'][str(max(args.batch_sizes))]['ms_per_run_mean']
                  for s in out['sensors']])
    print(f"mean per-run latency: batch-1 {b1:.0f} ms | batched {bb:.1f} ms "
          f"({b1/max(bb,1e-9):.0f}x)")


if __name__ == '__main__':
    main()
