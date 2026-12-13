# DEG Rolling Update / Sliding Window Benchmark

Reproduces the **CleANN** rolling-update benchmark ([arXiv:2507.19802v1](https://arxiv.org/abs/2507.19802v1)) with `deglib` and reuses cached datasets & ground-truth files from `DEG_DATA_PATH` (`D:\Data\DEG\`) or `~/.cache/deg_datasets`.

## Run

Default (`huffpost-256-angular`, 50k window, `cosine`, `k=50`, 100 batches of 500 inserts + 500 deletes, 16 threads, `--search-eps 0.03 0.05 0.08`):

```powershell
cd examples/sliding_window
uv sync
uv run main.py --dataset huffpost-256-angular --no-show
```

RedCaps-500k (CleANN Paper Fig. 20 & 21):

```powershell
uv run main.py --dataset redcaps-512-angular --window-size 500000 --search-k 10 --search-eps 0.03 --threads 1 --no-show
```

Run `uv run main.py --help` for all CLI options. Results are written to `results/*.json` and `results/*.png`.

## Example Results (HuffPost-256, 50k, Windows, 16 Threads)

| Setting | `eps` | Build | Total | Recall@50 (Start → Mid → End) | Mean R@50 | Search `txn/ms` (S / M / E) | Upd/ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DEG-K32-e0.03** | 0.03 | 26.7 s | 105.1 s | `0.9232 → 0.9285 → 0.9387` | **0.9289** | `37.36 / 34.03 / 24.97` | 1.04 |
| **DEG-K32-e0.05** | 0.05 | 26.7 s | 115.4 s | `0.9536 → 0.9563 → 0.9623` | **0.9566** | `29.18 / 25.23 / 19.96` | 1.04 |
| **DEG-K32-e0.08** | 0.08 | 26.7 s | 138.5 s | `0.9816 → 0.9825 → 0.9842` | **0.9825** | `18.53 / 15.98 / 12.83` | 1.04 |

CleANN reference presets on the same machine (16 threads): **D3** (`L=64`: Mean R@50 `0.9457`, `4.21 txn/ms`, `436 s`) and **B9/B10** (`L=75`: Mean R@50 `0.9557`, `3.68–3.76 txn/ms`, `469–476 s`).
