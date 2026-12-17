"""Shared launcher for the final UMLS and DBpedia thesis matrices."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_RUNNER = REPO_ROOT / "baseline_experiments" / "run_gssl_dual_graph_baselines.py"
OUTPUT_ROOT = REPO_ROOT / "final_thesis_output"

ENCODER_FAMILIES = {
    "standard": ["GCN", "GAT", "TransGCN_attn", "RotatEGCN_attn"],
    "cugraph": ["CuGraphRGCN"],
}
TASKS = ["recons_r", "recons_x_symmetric", "recons_x_mlp", "contrastive"]

GRAPH_SETTINGS = {
    "biomed_clean": {
        "output_name": "umls_clean",
        "num_neighbors": [336, 168],
        "parallel_ceiling": {"standard": 8, "cugraph": 8},
        "rgcn_bases": 10,
        "wandb_project": "Thesis_UMLS_GSSL",
    },
    "biomed_noisy": {
        "output_name": "umls_noisy",
        "num_neighbors": [38, 19],
        "parallel_ceiling": {"standard": 12, "cugraph": 16},
        "rgcn_bases": 10,
        "wandb_project": "Thesis_UMLS_GSSL",
    },
    "kggen": {
        "output_name": "kggen",
        "num_neighbors": [60, 30],
        "parallel_ceiling": {"standard": 8, "cugraph": 12},
        "rgcn_bases": 50,
        "wandb_project": "Thesis_KGGEN_GSSL",
    },
    "dbpedia_final_clean": {
        "output_name": "dbpedia_clean",
        "num_neighbors": [272, 136],
        "parallel_ceiling": {"standard": 4, "cugraph": 8},
        "rgcn_bases": 20,
        "wandb_project": "Thesis_DBPedia_GSSL",
    },
    "dbpedia_final_noisy": {
        "output_name": "dbpedia_noisy",
        "num_neighbors": [76, 38],
        "parallel_ceiling": {"standard": 8, "cugraph": 12},
        "rgcn_bases": 50,
        "wandb_project": "Thesis_DBPedia_GSSL",
    },
}


def parse_args(graph: str):
    settings = GRAPH_SETTINGS[graph]
    parser = argparse.ArgumentParser(
        description=f"Run the final thesis matrix for {graph}."
    )
    parser.add_argument(
        "--family",
        choices=sorted(ENCODER_FAMILIES),
        required=True,
        help="Run standard encoders or the CuGraphRGCN family.",
    )
    parser.add_argument(
        "--max-parallel",
        type=int,
        default=None,
        help="Hard worker ceiling; memory measurements choose the actual count.",
    )
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument(
        "--initialization",
        choices=["minilm", "random"],
        default="minilm",
        help="Initial node/relation features. Random uses a fixed 384-D matrix.",
    )
    parser.add_argument(
        "--random-embedding-seed",
        type=int,
        default=42,
        help="Seed shared by all runs when --initialization random is selected.",
    )
    parser.add_argument(
        "--threads-per-worker",
        type=int,
        default=0,
        help=(
            "0 (default) keeps the library thread defaults. -1 caps each worker at "
            "CPU count / max-parallel: faster, but CPU BLAS results are not "
            "guaranteed bit-identical across thread counts."
        ),
    )
    parser.add_argument(
        "--prepare",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Before the suite, generate missing PLM embeddings and fill the graph "
            "cache once, instead of letting parallel workers race to do it."
        ),
    )
    parser.add_argument(
        "--memory-aware",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Dynamically schedule workers from measured GPU peaks.",
    )
    parser.add_argument("--max-oom-retries", type=int, default=2)
    parser.add_argument("--profile-sample-seconds", type=float, default=1.0)
    parser.add_argument("--status-only", action="store_true")
    parser.add_argument("--rerun-completed", action="store_true")
    parser.add_argument(
        "--stream-output",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Show worker output in the terminal instead of each run's run.log "
            "(no per-run log is written in that mode)."
        ),
    )
    args = parser.parse_args()
    if args.max_parallel is None:
        args.max_parallel = settings["parallel_ceiling"][args.family]
    if args.wandb_project is None:
        args.wandb_project = settings["wandb_project"]
        if args.initialization == "random":
            args.wandb_project += "_Random"
    return args


def build_command(graph: str, args) -> list[str]:
    settings = GRAPH_SETTINGS[graph]
    initialization_dir = (
        "minilm" if args.initialization == "minilm"
        else f"random_seed{args.random_embedding_seed}"
    )
    # Keep the existing MiniLM layout stable for already-running suites.
    output = OUTPUT_ROOT / settings["output_name"]
    if args.initialization == "random":
        output /= initialization_dir
    output /= args.family
    output.mkdir(parents=True, exist_ok=True)
    if args.initialization == "random":
        plm_model = f"random_{args.random_embedding_seed}_384"
        embedding_tag = f"random_seed{args.random_embedding_seed}_dim384"
    else:
        plm_model = "sentence-transformers/all-MiniLM-L6-v2"
        embedding_tag = "sentence-transformers_all-MiniLM-L6-v2"
    command = [
        sys.executable,
        "-u",
        str(BASE_RUNNER),
        "--graphs", graph,
        "--tasks", *TASKS,
        "--encoders", *ENCODER_FAMILIES[args.family],
        "--hidden-sizes", "256", "384", "512",
        "--seeds", "0", "42", "123",
        "--rgcn-bases", str(settings["rgcn_bases"]),
        "--relation-decoders", "DistMult",
        "--num-epochs", "50",
        "--batch-size", "1024",
        "--linear-probe-batch-size", "1024",
        "--num-neighbors", *(str(value) for value in settings["num_neighbors"]),
        "--dropout", "0.2",
        "--no-recons-x-feature-masking",
        "--contrastive-edge-drop-rate", "0.3",
        "--contrastive-feature-mask-rate", "0.3",
        "--export-best-predictions",
        "--profile-efficiency",
        "--profile-sample-seconds", str(args.profile_sample_seconds),
        "--plm-model", plm_model,
        "--embedding-tag", embedding_tag,
        "--threads-per-worker", str(args.threads_per_worker),
        "--max-parallel", str(args.max_parallel),
        "--max-oom-retries", str(args.max_oom_retries),
        "--summary-every", "5",
        "--wandb-project", args.wandb_project,
        "--wandb-mode", args.wandb_mode,
        "--out-root", str(output / "runs"),
        "--db", str(output / "runs.jsonl"),
        "--summary", str(output / "summary.csv"),
        "--plan", str(output / "plan.json"),
    ]
    if args.stream_output:
        command.append("--stream-output")
    if args.memory_aware:
        command.append("--memory-aware")
    if args.status_only:
        command.append("--status-only")
    if args.rerun_completed:
        command.append("--rerun-completed")
    return command


def run(graph: str) -> int:
    args = parse_args(graph)
    command = build_command(graph, args)
    settings = GRAPH_SETTINGS[graph]
    run_count = len(ENCODER_FAMILIES[args.family]) * len(TASKS) * 3 * 3
    print(
        f"Launching {graph}/{args.family}: {run_count} runs, "
        f"initialization={args.initialization}, "
        f"fanout={settings['num_neighbors']}, "
        f"max_parallel_ceiling={args.max_parallel}, memory_aware={args.memory_aware}",
        flush=True,
    )
    if args.prepare and not args.status_only:
        prepare = [
            sys.executable, "-u", str(BASE_RUNNER),
            "--graphs", graph,
            "--prepare-graph-cache",
            "--plm-model", (
                f"random_{args.random_embedding_seed}_384"
                if args.initialization == "random"
                else "sentence-transformers/all-MiniLM-L6-v2"
            ),
            "--embedding-tag", (
                f"random_seed{args.random_embedding_seed}_dim384"
                if args.initialization == "random"
                else "sentence-transformers_all-MiniLM-L6-v2"
            ),
        ]
        print(f"Preparing {graph} inputs once before the suite...", flush=True)
        code = subprocess.call(prepare, cwd=REPO_ROOT)
        if code != 0:
            print(f"Preparation of {graph} failed (exit {code}); suite not started.", flush=True)
            return code
    return subprocess.call(command, cwd=REPO_ROOT)
