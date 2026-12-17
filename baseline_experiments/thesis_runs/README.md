# Final Thesis Runs

This directory contains separate clean and noisy UMLS/DBpedia launchers. Each launcher
requires one independent encoder family:

- `--family standard`: GCN, GAT, TransGCN-attn, and RotatEGCN-attn;
- `--family cugraph`: CuGraphRGCN with 10 bases.

Both families use:

- 50 epochs;
- hidden sizes 256, 384, and 512;
- seeds 0, 42, and 123;
- DistMult for relation reconstruction;
- symmetric and MLP feature decoders;
- full Recons_R and Recons_X without masking;
- contrastive views with balanced 30% edge dropping and the existing maximum
  30% per-node partial-feature masking;
- best-loss and best-accuracy prediction exports;
- timing and CPU/GPU resource profiling.

Use `--initialization random` for the matched random-initialization control.
It creates one fixed 384-dimensional feature matrix with seed 42, shared by
all model seeds, and stores its embeddings/results under separate
`random_seed42` directories. Override the feature seed with
`--random-embedding-seed`.

The graph-specific fanouts are `[336, 168]` for clean UMLS, `[38, 19]` for
noisy UMLS, `[60, 30]` for KGGEN, `[272, 136]` for clean DBpedia, and
`[76, 38]` for noisy DBpedia. CuGraphRGCN uses 10 bases on UMLS, 50 on KGGEN,
20 on clean DBpedia (298 relations), and 50 on noisy DBpedia (2,683 relations).
Outputs are isolated under `final_thesis_output/<graph>/<family>`. Completed
runs are skipped on restart; failed runs remain eligible, and OOM runs are
retried alone without stopping the suite.

Before the suite, each launcher prepares the graph once (`--prepare`, on by
default): missing initial PLM embeddings are generated and the prepared-graph
cache (`outputs/graph_cache/`) is filled, so parallel workers only load them.
Worker output goes to each run's `run.log` (`--stream-output` to show it in
the terminal instead). CPU thread counts are left at their defaults
(`--threads-per-worker 0`) so results stay bit-identical. W&B runs online and
needs a valid `WANDB_API_KEY` or a prior `wandb login`.

Examples:

```bash
python -u baseline_experiments/thesis_runs/run_umls_clean.py --family standard
python -u baseline_experiments/thesis_runs/run_umls_clean.py --family cugraph
python -u baseline_experiments/thesis_runs/run_kggen.py --family standard
python -u baseline_experiments/thesis_runs/run_kggen.py --family cugraph
python -u baseline_experiments/thesis_runs/run_dbpedia_clean.py --family standard
python -u baseline_experiments/thesis_runs/run_dbpedia_clean.py --family cugraph
python -u baseline_experiments/thesis_runs/run_dbpedia_clean.py --family standard --initialization random
```
