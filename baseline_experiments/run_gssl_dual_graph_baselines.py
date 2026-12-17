"""Run the four-graph GSSL baseline matrix with resumable parallel execution.

The runner creates one subprocess per configuration.  Each subprocess writes its
own log and result workbook; the parent process appends status and metrics to a
JSONL database and a CSV summary after every completed run.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_MODEL = REPO_ROOT / "src" / "model"
DEFAULT_ROOT = REPO_ROOT / "baseline_experiments" / "gssl_dual_graph_baselines"
DEFAULT_DB = DEFAULT_ROOT / "runs.jsonl"
DEFAULT_SUMMARY = DEFAULT_ROOT / "summary.csv"
DEFAULT_PLAN = DEFAULT_ROOT / "plan.json"

SEEDS = [0, 42, 123, 789, 2024]
HIDDEN_SIZES = [256, 384, 512]
ENCODERS = [
    "RotatEGCN_attn",
    "RotatEGCN_conv",
    "TransGCN_attn",
    "TransGCN_conv",
    "RGCN",
    "CuGraphRGCN",
    "CuGraphGAT",
    "GAT",
    "GCN",
]
RGCN_BASES = [5, 10, 30]
RELATION_DECODERS = ("DistMult", "ComplEx")

BIOMEDICAL_CORE_CONCEPTS = [
    "Body Part, Organ, or Organ Component",
    "Disease or Syndrome",
    "Finding",
    "Intellectual Product",
    "Laboratory Procedure",
    "Organic Chemical",
    "Pharmacologic Substance",
    "Therapeutic or Preventive Procedure",
]

GRAPHS = {
    "biomed_clean": {
        "dataset": "biomed_cg",
        "kg_path": "data/UMLS/clean/biomed_cg.json",
        "gs_path": "data/UMLS/common_nodes.xlsx",
        "embedding_dir": "biomed_cg",
        "core_concepts": BIOMEDICAL_CORE_CONCEPTS,
        "splits_dir": "data/UMLS/splits",
    },
    "biomed_noisy": {
        "dataset": "biomed_tdg",
        "kg_path": "data/UMLS/noisy/org/biomed_tdg.json",
        "gs_path": "data/UMLS/common_nodes.xlsx",
        "embedding_dir": "biomed_tdg",
        "core_concepts": BIOMEDICAL_CORE_CONCEPTS,
        "splits_dir": "data/UMLS/splits",
    },
    "kggen": {
        "dataset": "KG_GEN_kg",
        "kg_path": "data/UMLS/final_biomed_data/KG_GEN_kg.json",
        "gs_path": "data/UMLS/common_nodes.xlsx",
        "embedding_dir": "KG_GEN_kg",
        "core_concepts": BIOMEDICAL_CORE_CONCEPTS,
        "splits_dir": "data/UMLS/splits",
    },
    "dbpedia_clean": {
        "dataset": "DBpedia_174_clean_kg",
        "kg_path": "data/dbpedia_174/DBpedia_174_clean_kg.json",
        "gs_path": "data/dbpedia_174/GS_dbpedia_174.xlsx",
        "embedding_dir": "DBpedia_174_clean_kg",
        "splits_dir": "data/UMLS/splits/dbpedia_174_splits",
    },
    "dbpedia_noisy": {
        "dataset": "dbpedia_174_kg_tdg",
        "kg_path": "data/dbpedia_174/dbpedia_174_kg_tdg.json",
        "gs_path": "data/dbpedia_174/GS_dbpedia_174.xlsx",
        "embedding_dir": "dbpedia_174_kg_tdg",
        "splits_dir": "data/UMLS/splits/dbpedia_174_splits",
    },
    "dbpedia_final_clean": {
        "dataset": "dbpedia_final_clean",
        "kg_path": "data/dbpedia_final_KG/final_version/dbpedia_clean.json",
        "gs_path": "data/dbpedia_174/GS_dbpedia_174.xlsx",
        "embedding_dir": "dbpedia_final_clean",
        "splits_dir": "data/UMLS/splits/dbpedia_174_splits",
    },
    "dbpedia_final_noisy": {
        "dataset": "dbpedia_final_noisy",
        "kg_path": "data/dbpedia_final_KG/final_version/dbpedia_noisy.json",
        "gs_path": "data/dbpedia_174/GS_dbpedia_174.xlsx",
        "embedding_dir": "dbpedia_final_noisy",
        "splits_dir": "data/UMLS/splits/dbpedia_174_splits",
    },
}

GRAPH_NUM_NEIGHBORS = {
    "biomed_clean": [168, 168],
    "biomed_noisy": [19, 19],
    "kggen": [30, 30],
    "dbpedia_clean": [136, 136],
    "dbpedia_noisy": [38, 38],
    "dbpedia_final_clean": [136, 136],
    "dbpedia_final_noisy": [38, 38],
}

TASKS = ("recons_r", "recons_x_symmetric", "recons_x_mlp", "contrastive")
JSONL_LOCK = threading.Lock()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", nargs="+", choices=sorted(GRAPHS), default=sorted(GRAPHS))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--encoders", nargs="+", choices=ENCODERS, default=list(ENCODERS))
    parser.add_argument("--hidden-sizes", nargs="+", type=int, default=HIDDEN_SIZES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--rgcn-bases", nargs="+", type=int, default=RGCN_BASES)
    parser.add_argument(
        "--relation-decoders",
        nargs="+",
        choices=RELATION_DECODERS,
        default=["DistMult"],
        help="Relation decoders used by recons_r; other tasks ignore this option.",
    )
    parser.add_argument("--num-epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--linear-probe-batch-size", type=int, default=256)
    parser.add_argument(
        "--num-neighbors", nargs=2, type=int, default=[-1, -1],
        metavar=("HOP1", "HOP2"),
        help="Maximum sampled neighbors per GNN hop; use -1 -1 for all neighbors.",
    )
    parser.add_argument(
        "--graph-aware-num-neighbors",
        action="store_true",
        help="Use the measured graph-specific fanout instead of --num-neighbors.",
    )
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument(
        "--recons-x-feature-masking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mask input features for Recons_X (use --no-recons-x-feature-masking for full reconstruction).",
    )
    parser.add_argument(
        "--contrastive-edge-drop-rate",
        type=float,
        default=0.0,
        help="Fraction of edges removed by balanced relation-aware corruption for Contrastive.",
    )
    parser.add_argument(
        "--contrastive-feature-mask-rate",
        type=float,
        default=0.3,
        help="Maximum per-node feature masking rate for the first contrastive view.",
    )
    parser.add_argument(
        "--export-best-predictions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Export typing predictions for the best-loss and best-accuracy states.",
    )
    parser.add_argument("--plm-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--embedding-tag", default="sentence-transformers_all-MiniLM-L6-v2")
    parser.add_argument("--wandb-project", default="GSSL_Dual_Graph_Baselines")
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument(
        "--memory-aware",
        action="store_true",
        help="Schedule workers using GPU memory estimates and nvidia-smi.",
    )
    parser.add_argument(
        "--gpu-memory-fraction",
        type=float,
        default=0.90,
        help="Maximum fraction of total GPU memory available to this runner.",
    )
    parser.add_argument(
        "--gpu-reserve-gb",
        type=float,
        default=4.0,
        help="GPU memory reserved for CUDA/PyTorch overhead.",
    )
    parser.add_argument(
        "--memory-poll-seconds",
        type=float,
        default=2.0,
        help="Polling interval used by the memory-aware scheduler.",
    )
    parser.add_argument("--out-root", type=Path, default=DEFAULT_ROOT / "runs")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument(
        "--stream-output",
        action="store_true",
        help="Show worker output directly in the terminal instead of run.log.",
    )
    parser.add_argument("--status-only", action="store_true")
    parser.add_argument("--rerun-completed", action="store_true")
    parser.add_argument(
        "--profile-efficiency",
        action="store_true",
        help="Record per-epoch timing and sampled CPU/GPU resource usage.",
    )
    parser.add_argument(
        "--profile-sample-seconds",
        type=float,
        default=1.0,
        help="Resource sampling interval used by --profile-efficiency.",
    )
    parser.add_argument(
        "--threads-per-worker",
        type=int,
        default=0,
        help=(
            "CPU threads per worker (OMP/MKL/torch); -1 = CPU count / max-parallel; "
            "0 = leave the defaults. CPU BLAS results are not guaranteed bit-identical "
            "across thread counts, so validate on reference runs before enabling."
        ),
    )
    parser.add_argument(
        "--summary-every",
        type=int,
        default=10,
        help="Rewrite the CSV summary after this many finished runs (and at the end).",
    )
    parser.add_argument(
        "--no-memory-calibration",
        action="store_true",
        help="Keep the static memory estimates instead of the measured per-configuration peaks.",
    )
    parser.add_argument(
        "--max-oom-retries",
        type=int,
        default=2,
        help="Retry an OOM run this many times during the same invocation.",
    )
    parser.add_argument(
        "--oom-backoff-factor",
        type=float,
        default=1.35,
        help="Multiply the failed run's memory reservation before retrying it.",
    )
    parser.add_argument(
        "--prepare-graph-cache",
        action="store_true",
        help=(
            "Only prepare the inputs of --graphs, one graph at a time: generate the "
            "initial PLM embeddings if missing and fill the prepared-graph cache, "
            "exactly as a worker would. Run it once before a parallel suite."
        ),
    )
    parser.add_argument("--prepare-graph-worker", choices=sorted(GRAPHS), help=argparse.SUPPRESS)
    parser.add_argument("--worker-config", type=Path)
    return parser.parse_args()


def absolute_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def append_jsonl(path: Path, record: dict):
    path = absolute_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with JSONL_LOCK:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)


def load_finished(path: Path) -> dict[str, dict]:
    path = absolute_path(path)
    finished = {}
    if not path.exists():
        return finished
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # An interrupted parallel write from an older runner must not
                # prevent the suite from resuming the valid records.
                continue
            if record.get("event") == "finish":
                finished[record["run_id"]] = record
    return finished


def safe_tag(value) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in str(value))


def graph_core_concepts(graph_cfg: dict) -> list[str]:
    if graph_cfg.get("core_concepts") is not None:
        return list(graph_cfg["core_concepts"])
    frame = pd.read_excel(absolute_path(graph_cfg["gs_path"]), sheet_name=0)
    column = "label" if "label" in frame.columns else frame.columns[-1]
    return sorted(frame[column].dropna().astype(str).unique().tolist())


def graph_splits_dir(graph_cfg: dict) -> Path:
    """Resolve both the current and legacy UMLS split layouts."""
    configured = absolute_path(graph_cfg["splits_dir"])
    candidates = [configured]
    if configured.name == "splits":
        candidates.append(configured / "umls_kg_splits")
    elif configured.name == "umls_kg_splits":
        candidates.append(configured.parent)
    if configured.name == "dbpedia_174_splits":
        candidates.append(
            REPO_ROOT / "data" / "UMLS_old" / "splits" / "dbpedia_174_splits"
        )

    required_seeds = (42, 123, 456, 789, 2024)
    for candidate in candidates:
        required = (
            candidate / f"{partition}_idx_{seed}.npy"
            for seed in required_seeds
            for partition in ("train", "val", "test")
        )
        if all(path.is_file() for path in required):
            return candidate
    # Preserve the configured path in the eventual error message when neither
    # layout is complete.
    return configured


def experiment_id(graph: str, task: str, encoder: str, decoder: str | None,
                  channels: int, seed: int, bases: int | None,
                  relation_decoder: str | None = None) -> str:
    parts = [graph, task, encoder]
    if decoder:
        parts.append(f"dec-{decoder}")
    if relation_decoder and relation_decoder != "DistMult":
        parts.append(f"rel-{relation_decoder}")
    if bases is not None:
        parts.append(f"bases-{bases}")
    parts.extend([f"ch{channels}-{channels}", f"seed{seed}"])
    return "__".join(safe_tag(part) for part in parts)


def build_experiments(args) -> list[dict]:
    experiments = []
    for graph in args.graphs:
        for task in args.tasks:
            for encoder in args.encoders:
                bases_values = args.rgcn_bases if encoder in ("RGCN", "CuGraphRGCN") else [None]
                for bases in bases_values:
                    decoders = [None]
                    if task == "recons_x_symmetric":
                        # cuGraph accelerates the RGCN encoder. There is no
                        # CuGraphRGCN decoder in this project, so the symmetric
                        # reconstruction decoder remains the regular RGCN.
                        decoders = ["RGCN" if encoder == "CuGraphRGCN" else encoder]
                    elif task == "recons_x_mlp":
                        decoders = ["MLP"]
                    for decoder in decoders:
                        relation_decoders = args.relation_decoders if task == "recons_r" else [None]
                        for relation_decoder in relation_decoders:
                            for channels in args.hidden_sizes:
                                for seed in args.seeds:
                                    num_neighbors = (
                                        GRAPH_NUM_NEIGHBORS[graph]
                                        if args.graph_aware_num_neighbors
                                        else list(args.num_neighbors)
                                    )
                                    run_id = experiment_id(
                                        graph, task, encoder, decoder, channels, seed, bases,
                                        relation_decoder=relation_decoder,
                                    )
                                    experiments.append({
                                        "run_id": run_id,
                                        "graph": graph,
                                        "task": task,
                                        "encoder": encoder,
                                        "decoder": decoder,
                                        "relation_decoder": relation_decoder,
                                        "num_bases": bases,
                                        "channels": [channels, channels],
                                        "seed": seed,
                                        "num_neighbors": list(num_neighbors),
                                    })
    return experiments


def write_plan(path: Path, experiments: list[dict], args):
    path = absolute_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "total_experiments": len(experiments),
        "common": {
            "num_epochs": args.num_epochs,
            "batch_size": args.batch_size,
            "dropout": args.dropout,
            "num_neighbors": (
                GRAPH_NUM_NEIGHBORS
                if args.graph_aware_num_neighbors
                else args.num_neighbors
            ),
            "graph_aware_num_neighbors": args.graph_aware_num_neighbors,
            "negative_corruption_mode": "entity_only",
            "relation_decoders": args.relation_decoders,
            "recons_x_feature_masking": args.recons_x_feature_masking,
            "contrastive_edge_drop_rate": args.contrastive_edge_drop_rate,
            "contrastive_feature_mask_rate": args.contrastive_feature_mask_rate,
            "export_best_predictions": args.export_best_predictions,
            "ontology": False,
            "save_checkpoints": False,
            "plm_model": args.plm_model,
            "profile_efficiency": args.profile_efficiency,
            "profile_sample_seconds": args.profile_sample_seconds,
        },
        "experiments": experiments,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def extract_metrics(run_dir: Path) -> dict:
    files = sorted(run_dir.rglob("results_seed_*.xlsx"), key=lambda item: item.stat().st_mtime)
    if not files:
        return {"metrics_found": False}
    frame = pd.read_excel(files[-1])
    if frame.empty:
        return {"metrics_found": False, "results_file": str(files[-1])}
    row = frame.iloc[-1].to_dict()
    metrics = {"metrics_found": True, "results_file": str(files[-1])}
    for key, value in row.items():
        if pd.isna(value):
            continue
        if hasattr(value, "item"):
            value = value.item()
        metrics[str(key)] = value
    return metrics


def extract_profile(run_dir: Path) -> dict:
    profile_path = run_dir / "efficiency_profile.json"
    if not profile_path.exists():
        return {"profile_found": False}
    try:
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "profile_found": False,
            "profile_error": repr(exc),
            "profile_file": str(profile_path),
        }
    return {
        "profile_found": True,
        "profile_file": str(profile_path),
        **profile,
    }


def write_summary(path: Path, records: list[dict]):
    path = absolute_path(path)
    rows = []
    for record in records:
        row = {
            key: value
            for key, value in record.items()
            if key not in {"metrics", "profile", "command"}
        }
        row.update({f"metric_{key}": value for key, value in record.get("metrics", {}).items()})
        row.update({f"profile_{key}": value for key, value in record.get("profile", {}).items()})
        rows.append(row)
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(path, index=False)


def worker_config(experiment: dict, args, run_dir: Path) -> dict:
    graph_cfg = GRAPHS[experiment["graph"]]
    kg_path = absolute_path(graph_cfg["kg_path"])
    gs_path = absolute_path(graph_cfg["gs_path"])
    embedding_root = absolute_path("outputs") / graph_cfg["embedding_dir"]
    tag = args.embedding_tag
    return {
        "run_id": experiment["run_id"],
        "graph": experiment["graph"],
        "task": experiment["task"],
        "encoder": experiment["encoder"],
        "decoder": experiment["decoder"],
        "relation_decoder": experiment.get("relation_decoder"),
        "num_bases": experiment["num_bases"],
        "channels": experiment["channels"],
        "seed": experiment["seed"],
        "kg_path": str(kg_path),
        "gs_path": str(gs_path),
        "entities_path": str(embedding_root / f"{tag}_entities.pickle"),
        "edges_path": str(embedding_root / f"{tag}_predicates.pickle"),
        "core_concepts": graph_core_concepts(graph_cfg),
        "splits_dir": str(graph_splits_dir(graph_cfg)),
        "run_dir": str(absolute_path(run_dir)),
        "num_epochs": args.num_epochs,
        "batch_size": args.batch_size,
        "linear_probe_batch_size": args.linear_probe_batch_size,
        "num_neighbors": experiment.get("num_neighbors", args.num_neighbors),
        "dropout": args.dropout,
        "recons_x_feature_masking": args.recons_x_feature_masking,
        "contrastive_edge_drop_rate": args.contrastive_edge_drop_rate,
        "contrastive_feature_mask_rate": args.contrastive_feature_mask_rate,
        "export_best_predictions": args.export_best_predictions,
        "plm_model": args.plm_model,
        "wandb_project": args.wandb_project,
        "wandb_mode": args.wandb_mode,
        "profile_efficiency": args.profile_efficiency,
        "profile_sample_seconds": args.profile_sample_seconds,
    }


def run_worker(path: Path) -> int:
    spec = json.loads(absolute_path(path).read_text(encoding="utf-8"))
    run_dir = Path(spec["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"
    os.environ["WANDB_MODE"] = spec["wandb_mode"]
    os.environ["WANDB_SILENT"] = "true"
    os.environ["PYTHONHASHSEED"] = str(spec["seed"])
    random.seed(spec["seed"])
    os.chdir(SRC_MODEL)
    # trans_gcn_layer imports the package as ``src.layers...``.  The worker
    # starts from baseline_experiments and then changes directory, so expose
    # both the repository root and src/model explicitly.
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(SRC_MODEL))

    import numpy as np
    import torch

    np.random.seed(spec["seed"])
    torch.manual_seed(spec["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(spec["seed"])

    import config as model_config

    cfg = model_config.config
    cfg.update({
        "seed": spec["seed"],
        "active_seed": spec["seed"],
        "dataset": spec["graph"],
        "KG_path": spec["kg_path"],
        "Entities_path": spec["entities_path"],
        "Edges_path": spec["edges_path"],
        "Gs_path_no_other": spec["gs_path"],
        "core_concepts": spec["core_concepts"],
        "plm_embedding_model": spec["plm_model"],
        "training_task": ["Recons_R" if spec["task"] == "recons_r" else
                          "Recons_X" if spec["task"].startswith("recons_x") else "Contrastive"],
        "recons_r_training_mode": "all_batch_edges",
        "recons_r_target_relation_field": "predicate",
        "recons_r_decoder": spec.get("relation_decoder") or "DistMult",
        "negative_corruption_mode": "entity_only",
        "negative_entity_sampling_scope": "batch",
        "num_neighbors": spec["num_neighbors"],
        "batch_size": spec["batch_size"],
        "test_batch_size": spec["batch_size"],
        "num_epochs": spec["num_epochs"],
        "dropout": spec["dropout"],
        "recons_x_feature_masking": bool(spec.get("recons_x_feature_masking", True)),
        "max_masking_percentage": float(spec.get("contrastive_feature_mask_rate", 0.3)),
        "total_drop_rate": float(spec.get("contrastive_edge_drop_rate", 0.0)),
        "lambda_onto": 0,
        "lambda_align": 0,
        "lambda_core_contrastive": 0,
        "lambda_core_align": 0,
        "lambda_domain_range": 0,
        "lambda_domain_range_embedding": 0,
        "lambda_onto_hierarchy": 0,
        "onto_KG_path": None,
        "onto_entities_path": None,
        "onto_edges_path": None,
        "domain_range_constraints_path": None,
        "run_linear_probe_on_best_loss": True,
        "linear_probe_gs_path": spec["gs_path"],
        "linear_probe_splits_dir": spec["splits_dir"],
        "linear_probe_batch_size": int(spec.get("linear_probe_batch_size", 256)),
        "linear_probe_num_neighbors": spec["num_neighbors"],
        "export_best_predictions": bool(spec.get("export_best_predictions", False)),
        "prediction_export_dir": str(run_dir),
        "num_steps": None,
        "shuffle": False,
        "save_checkpoints": False,
        "root_save_dir": str(run_dir / "checkpoints"),
        "wandb_project_name": spec["wandb_project"],
        "efficiency_profile_enabled": bool(spec.get("profile_efficiency", False)),
        # main.py keeps the legacy RGCN branch; for the cuGraph variant we
        # route that branch to CuGraphRGCNEncoder below.
        "encoders": [
            "RGCN" if spec["encoder"] == "CuGraphRGCN" else
            "GAT" if spec["encoder"] == "CuGraphGAT" else spec["encoder"]
        ],
        "decoders": ([spec["decoder"]]
                      if spec["task"] == "recons_x_symmetric" else
                     ["MLP"] if spec["task"] == "recons_x_mlp" else []),
        "message_sens": ["source_to_target"],
        "hyperparams_grid": {
            "num_bases": [spec["num_bases"]] if spec["num_bases"] is not None else [],
            "out_channels": [spec["channels"]],
        },
    })

    import train_optimize_parms
    import main as model_main

    if spec["encoder"] == "CuGraphRGCN":
        model_main.RGCNEncoder = model_main.CuGraphRGCNEncoder
    elif spec["encoder"] == "CuGraphGAT":
        model_main.GATEncoder = model_main.CuGraphGATEncoder
        model_main.GATDecoder = model_main.CuGraphGATDecoder

    # Some legacy constructor calls in main.py rely on their class defaults.
    # Wrap them for this study so every GNN encoder uses the requested dropout.
    for class_name in ("GCNEncoder", "RGCNEncoder", "GATEncoder"):
        original_encoder = getattr(model_main, class_name)

        class DropoutConfiguredEncoder(original_encoder):
            def __init__(self, *encoder_args, **encoder_kwargs):
                encoder_kwargs.setdefault("dropout", spec["dropout"])
                super().__init__(*encoder_args, **encoder_kwargs)

        DropoutConfiguredEncoder.__name__ = class_name
        setattr(model_main, class_name, DropoutConfiguredEncoder)

    # Newer W&B versions reject the legacy start_method argument used by main.py.
    original_settings = model_main.wandb.Settings
    def compatible_settings(*args, **kwargs):
        kwargs.pop("start_method", None)
        # With wandb.require("legacy-service"), an explicit Settings object
        # ignores WANDB_MODE (observed with wandb 0.18.7): offline/disabled runs
        # would still go online.  Pass the requested mode explicitly.
        kwargs.setdefault("mode", spec["wandb_mode"])
        return original_settings(*args, **kwargs)
    model_main.wandb.Settings = compatible_settings

    original_init = model_main.wandb.init
    def named_init(*args, **kwargs):
        kwargs["project"] = spec["wandb_project"]
        kwargs["name"] = spec["run_id"]
        extra = {
            "run_id": spec["run_id"],
            "graph": spec["graph"],
            "task": spec["task"],
            "encoder": spec["encoder"],
            "decoder": spec["decoder"],
            "relation_decoder": spec.get("relation_decoder"),
            "num_bases": spec["num_bases"],
            "channels": spec["channels"],
            "seed": spec["seed"],
            "dropout": spec["dropout"],
            "ontology": False,
        }
        current = kwargs.get("config") or {}
        kwargs["config"] = {**current, **extra}
        return original_init(*args, **kwargs)
    model_main.wandb.init = named_init

    if spec.get("profile_efficiency", False):
        def profiled_training_call(function):
            def wrapper(model, data, *function_args, **function_kwargs):
                cfg["_efficiency_num_parameters"] = sum(
                    parameter.numel() for parameter in model.parameters()
                )
                cfg["_efficiency_num_nodes"] = int(data.num_nodes)
                cfg["_efficiency_num_edges"] = int(data.edge_index.size(1))
                cfg["_efficiency_num_relations"] = int(
                    getattr(data, "num_edge_types", 0) or 0
                )
                return function(model, data, *function_args, **function_kwargs)

            wrapper.__name__ = function.__name__
            return wrapper

        for function_name in (
            "train_DisMult",
            "train_X_reconstruction",
            "train_Contrastive",
        ):
            setattr(
                model_main,
                function_name,
                profiled_training_call(getattr(model_main, function_name)),
            )

    # Keep best states in memory for evaluation, but do not write checkpoints.
    original_save_model = train_optimize_parms.save_model
    def save_model_if_enabled(*args, **kwargs):
        if cfg.get("save_checkpoints", True):
            return original_save_model(*args, **kwargs)
        return None
    train_optimize_parms.save_model = save_model_if_enabled

    config_path = run_dir / "run_config.json"
    config_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    profiler = None
    if spec.get("profile_efficiency", False):
        from efficiency_profiler import EfficiencyProfiler

        profiler = EfficiencyProfiler(run_dir, spec, cfg)
        profiler.start()

    status = "failed"
    error = None
    metrics = {"metrics_found": False}
    try:
        model_main.config.update(cfg)
        model_main.main()
        metrics = extract_metrics(run_dir)
        if metrics.get("metrics_found"):
            status = "completed"
        else:
            error = "Training returned without a results workbook."
    except Exception as exc:
        error = repr(exc)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"\nWORKER ERROR: {exc!r}\n")
    profile = None
    profile_error = None
    if profiler is not None:
        try:
            cfg["_efficiency_result_metrics"] = metrics
            profile = profiler.stop(status, error=error)
        except Exception as exc:
            profile_error = repr(exc)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"\nPROFILER ERROR: {exc!r}\n")

    worker_status = {
        "status": status,
        "metrics": metrics,
        "profile": profile,
    }
    if torch.cuda.is_available():
        # Peak memory of the PyTorch caching allocator; the scheduler uses it
        # to calibrate the reservation of the remaining seeds of this config.
        worker_status["peak_gpu_reserved_gb"] = torch.cuda.max_memory_reserved() / 1024 ** 3
    if error is not None:
        worker_status["error"] = error
    if profile_error is not None:
        worker_status["profile_error"] = profile_error
    (run_dir / "worker_status.json").write_text(
        json.dumps(worker_status, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return 0 if status == "completed" else 1


def run_one(experiment: dict, args, db_path: Path, out_root: Path) -> dict:
    run_dir = absolute_path(out_root) / experiment["run_id"]
    attempt = int(experiment.get("_attempt", 0)) + 1
    public_experiment = {
        key: value for key, value in experiment.items() if not key.startswith("_")
    }
    spec_path = run_dir / "worker_spec.json"
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    # A retry must not inherit an OOM/error or peak measurement written by the
    # previous worker attempt.
    (run_dir / "worker_status.json").unlink(missing_ok=True)
    spec_path.write_text(
        json.dumps(worker_config(experiment, args, run_dir), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log_path = run_dir / ("run.log" if attempt == 1 else f"run_attempt_{attempt}.log")
    # Keep worker diagnostics visible immediately in the per-run log.  Without
    # -u, output can remain buffered for several minutes during graph loading.
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker-config", str(spec_path)]
    start = {
        "event": "start",
        "status": "running",
        "time": datetime.now().isoformat(timespec="seconds"),
        "attempt": attempt,
        **public_experiment,
        "out_dir": str(run_dir),
        "command": command,
    }
    append_jsonl(db_path, start)
    env = worker_environment(args)
    if args.stream_output:
        process = subprocess.run(command, cwd=REPO_ROOT, env=env)
    else:
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=REPO_ROOT,
                env=env,
            )
    metrics = extract_metrics(run_dir)
    profile = extract_profile(run_dir) if args.profile_efficiency else {}
    peak_gpu_reserved_gb = read_peak_gpu_memory(run_dir)
    worker_status = read_worker_status(run_dir)
    finish = {
        "event": "finish",
        "status": "completed" if process.returncode == 0 and metrics.get("metrics_found") else "failed",
        "returncode": process.returncode,
        "time": datetime.now().isoformat(timespec="seconds"),
        "attempt": attempt,
        **public_experiment,
        "out_dir": str(run_dir),
        "metrics": metrics,
        "profile": profile,
    }
    if worker_status.get("error") is not None:
        finish["error"] = worker_status["error"]
    if peak_gpu_reserved_gb is not None:
        finish["peak_gpu_reserved_gb"] = peak_gpu_reserved_gb
    append_jsonl(db_path, finish)
    return finish


def worker_environment(args) -> dict:
    """Environment of a worker; optionally caps its CPU threads."""
    env = os.environ.copy()
    threads = args.threads_per_worker
    if threads == -1:
        threads = max(1, (os.cpu_count() or 1) // max(1, args.max_parallel))
    if threads and threads > 0:
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
            env[name] = str(threads)
    return env


def read_peak_gpu_memory(run_dir: Path) -> float | None:
    status_path = run_dir / "worker_status.json"
    try:
        value = json.loads(status_path.read_text(encoding="utf-8")).get("peak_gpu_reserved_gb")
    except (OSError, json.JSONDecodeError):
        return None
    return float(value) if value is not None else None


def read_worker_status(run_dir: Path) -> dict:
    status_path = run_dir / "worker_status.json"
    try:
        return json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def is_oom_record(record: dict) -> bool:
    error = str(record.get("error") or "").lower()
    return "outofmemory" in error or "out of memory" in error


def memory_group(experiment: dict) -> tuple:
    """Runs that differ only by seed share the same memory footprint."""
    return (
        experiment["graph"], experiment["task"], experiment["encoder"],
        experiment.get("decoder"), experiment.get("relation_decoder"),
        experiment.get("num_bases"), tuple(experiment["channels"]),
        tuple(experiment.get("num_neighbors") or ()),
    )


# CUDA context and non-PyTorch allocations are not in max_memory_reserved().
MEASURED_MEMORY_OVERHEAD_GB = 1.5
MEASURED_MEMORY_SAFETY = 1.15


def order_by_memory(pending: list[dict], estimates: dict) -> list[dict]:
    """Largest jobs first (longest-processing-time order).

    Heavy runs start early instead of forming a long tail at the end, and the
    memory-aware scheduler fills the remaining room with the next job that
    fits.  The order does not affect any run's result: every run is an
    independent process with its own seed.
    """
    return sorted(pending, key=lambda item: -estimates[item["run_id"]])


def gpu_memory_info() -> tuple[float, float] | None:
    """Return used and total GPU memory in GiB, or None if unavailable."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        first_line = next(line for line in result.stdout.splitlines() if line.strip())
        used_mib, total_mib = (float(value.strip()) for value in first_line.split(",", 1))
        return used_mib / 1024.0, total_mib / 1024.0
    except (FileNotFoundError, subprocess.SubprocessError, ValueError, StopIteration):
        return None


def estimated_memory_gb(experiment: dict, args) -> float:
    """Conservative first estimate used before runtime measurements exist.

    The estimate is intentionally based on graph/task/model size rather than a
    single global worker count. The live nvidia-smi value remains authoritative
    while jobs are running.
    """
    graph_factor = 1.40 if experiment["graph"].startswith("dbpedia") else 1.0
    hidden_factor = {256: 1.0, 384: 1.35, 512: 1.75}.get(
        int(experiment["channels"][0]), 1.75
    )
    task_factor = {
        "recons_r": 1.20,
        "recons_x_symmetric": 1.10,
        "recons_x_mlp": 1.00,
        "contrastive": 0.90,
    }[experiment["task"]]
    encoder_factor = {
        "RotatEGCN_attn": 1.50,
        "RotatEGCN_conv": 1.35,
        "TransGCN_attn": 1.50,
        "TransGCN_conv": 1.35,
        "CuGraphGAT": 0.85,
        "GAT": 0.85,
        "GCN": 0.75,
        "RGCN": 1.45,
        "CuGraphRGCN": 1.35,
    }[experiment["encoder"]]
    bases_factor = 1.0 + (0.08 if experiment.get("num_bases") == 10 else 0.0)
    # The base includes graph tensors, embeddings, CUDA context and allocator
    # overhead. It is deliberately conservative for all-neighbor sampling.
    return 8.5 * graph_factor * hidden_factor * task_factor * encoder_factor * bases_factor


def run_memory_aware(
    pending: list[dict], args, db_path: Path, summary_path: Path
) -> None:
    """Run jobs whenever their estimated peak fits the current GPU budget."""
    budget_fraction = min(max(args.gpu_memory_fraction, 0.10), 0.95)
    poll_seconds = max(args.memory_poll_seconds, 0.25)

    # Measured peaks per configuration (seeds share one footprint), including
    # those of runs finished before a resume.
    measured_peaks = {}

    def record_peak(record):
        peak = record.get("peak_gpu_reserved_gb")
        if peak is None or record.get("status") != "completed":
            return False
        group = memory_group(record)
        measured_peaks[group] = max(float(peak), measured_peaks.get(group, 0.0))
        return True

    def estimate_for(experiment):
        if not args.no_memory_calibration:
            peak = measured_peaks.get(memory_group(experiment))
            if peak is not None:
                return peak * MEASURED_MEMORY_SAFETY + MEASURED_MEMORY_OVERHEAD_GB
        return estimated_memory_gb(experiment, args)

    for finished_record in load_finished(db_path).values():
        record_peak(finished_record)
    estimates = {experiment["run_id"]: estimate_for(experiment) for experiment in pending}
    pending[:] = order_by_memory(pending, estimates)
    finished_since_summary = 0
    finished_count = 0
    active = {}
    initial_info = gpu_memory_info()
    baseline_used_gb = initial_info[0] if initial_info is not None else 0.0

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, args.max_parallel)
    ) as pool:
        while pending or active:
            info = gpu_memory_info()
            reserved_gb = sum(item["estimate"] for item in active.values())
            if info is None:
                total_gb = 80.0
                used_gb = baseline_used_gb + reserved_gb
                probe = "estimate-only"
            else:
                actual_used_gb, total_gb = info
                # During graph startup nvidia-smi can lag behind CUDA. Keep
                # reservations in the budget until the corresponding worker
                # finishes, while still respecting a higher live measurement.
                used_gb = max(actual_used_gb, baseline_used_gb + reserved_gb)
                probe = f"nvidia-smi={actual_used_gb:.1f}/{total_gb:.1f}GB reserved={reserved_gb:.1f}GB"
            budget_gb = total_gb * budget_fraction - args.gpu_reserve_gb

            launched = True
            while pending and len(active) < max(1, args.max_parallel) and launched:
                launched = False
                selected_index = None
                exclusive_active = any(
                    item["experiment"].get("_exclusive", False)
                    for item in active.values()
                )
                exclusive_pending = next(
                    (
                        index for index, experiment in enumerate(pending)
                        if experiment.get("_exclusive", False)
                    ),
                    None,
                )
                active_groups = {
                    memory_group(item["experiment"]) for item in active.values()
                }
                if exclusive_pending is not None:
                    # An OOM retry has priority, but starts only after all
                    # current workers have released their GPU allocations.
                    if not active:
                        selected_index = exclusive_pending
                elif not exclusive_active:
                    for index, experiment in enumerate(pending):
                        group = memory_group(experiment)
                        uncalibrated = (
                            not args.no_memory_calibration
                            and group not in measured_peaks
                        )
                        if uncalibrated and group in active_groups:
                            # Calibrate one seed before allowing parallel seeds
                            # of the same model/task/shape configuration.
                            continue
                        estimate = estimates[experiment["run_id"]]
                        if used_gb + estimate <= budget_gb:
                            selected_index = index
                            break

                if selected_index is None:
                    if not active and pending and info is None:
                        selected_index = 0
                    elif not active and pending and used_gb < total_gb - args.gpu_reserve_gb:
                        selected_index = 0
                        print(
                            "[SCHEDULER] estimate exceeds the configured budget; "
                            "starting one job alone.",
                            flush=True,
                        )

                if selected_index is not None:
                    experiment = pending.pop(selected_index)
                    estimate = estimates[experiment["run_id"]]
                    future = pool.submit(run_one, experiment, args, db_path, args.out_root)
                    active[future] = {"experiment": experiment, "estimate": estimate}
                    launched = not experiment.get("_exclusive", False)
                    print(
                        f"[SCHEDULER] launch {experiment['run_id']} "
                        f"estimate={estimate:.1f}GB active={len(active)} "
                        f"pending={len(pending)} {probe}",
                        flush=True,
                    )
                    # Give CUDA allocation a moment before probing for another
                    # slot, avoiding a burst of processes during graph startup.
                    time.sleep(min(0.5, poll_seconds))
                    info = gpu_memory_info()
                    if info is not None:
                        actual_used_gb, total_gb = info
                        reserved_gb = sum(item["estimate"] for item in active.values())
                        used_gb = max(actual_used_gb, baseline_used_gb + reserved_gb)
                        budget_gb = total_gb * budget_fraction - args.gpu_reserve_gb

            if not active:
                if pending:
                    time.sleep(poll_seconds)
                continue

            done, _ = concurrent.futures.wait(
                list(active),
                timeout=poll_seconds,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done:
                active_item = active.pop(future)
                experiment = active_item["experiment"]
                try:
                    record = future.result()
                except Exception as exc:  # Parent-side failure must not stop the suite.
                    public_experiment = {
                        key: value for key, value in experiment.items()
                        if not key.startswith("_")
                    }
                    record = {
                        "event": "finish",
                        "status": "failed",
                        "returncode": -1,
                        "time": datetime.now().isoformat(timespec="seconds"),
                        "attempt": int(experiment.get("_attempt", 0)) + 1,
                        **public_experiment,
                        "out_dir": str(absolute_path(args.out_root) / experiment["run_id"]),
                        "metrics": {},
                        "profile": {},
                        "error": f"Scheduler worker exception: {exc!r}",
                    }
                    append_jsonl(db_path, record)
                finished_count += 1
                print(
                    f"[SCHEDULER] {record['status']} {record['run_id']} "
                    f"finished={finished_count} active={len(active)} "
                    f"pending={len(pending)}",
                    flush=True,
                )

                if is_oom_record(record):
                    retries = int(experiment.get("_attempt", 0))
                    if retries < max(0, args.max_oom_retries):
                        retry = dict(experiment)
                        retry["_attempt"] = retries + 1
                        retry["_exclusive"] = True
                        run_id = retry["run_id"]
                        inflated = active_item["estimate"] * max(
                            1.05, args.oom_backoff_factor
                        )
                        peak = record.get("peak_gpu_reserved_gb")
                        if peak is not None:
                            inflated = max(
                                inflated,
                                float(peak) * MEASURED_MEMORY_SAFETY
                                + MEASURED_MEMORY_OVERHEAD_GB,
                            )
                        estimates[run_id] = inflated
                        pending.append(retry)
                        print(
                            f"[SCHEDULER] OOM retry {retries + 1}/"
                            f"{args.max_oom_retries} for {run_id}; "
                            f"reserve={inflated:.1f}GB, next attempt runs alone.",
                            flush=True,
                        )
                    else:
                        print(
                            f"[SCHEDULER] OOM retries exhausted for "
                            f"{record['run_id']}; continuing the suite.",
                            flush=True,
                        )

                calibrated = record_peak(record)
                if calibrated and pending:
                    for experiment in pending:
                        run_id = experiment["run_id"]
                        measured_estimate = estimate_for(experiment)
                        if experiment.get("_exclusive", False):
                            estimates[run_id] = max(
                                estimates.get(run_id, 0.0), measured_estimate
                            )
                        else:
                            estimates[run_id] = measured_estimate
                    pending[:] = order_by_memory(pending, estimates)
                finished_since_summary += 1
                if finished_since_summary >= max(1, args.summary_every):
                    write_summary(summary_path, list(load_finished(db_path).values()))
                    finished_since_summary = 0


def run_prepare_graph(graph: str, args) -> int:
    """Build ``graph`` exactly as ``run_worker`` -> ``main.main`` does.

    Same working directory, import paths, embedding paths and constructor
    arguments, so the embedding pickles and the prepared-graph cache written
    here are the ones every worker then loads.  Without this step, parallel
    workers would each generate the PLM embeddings and build the NetworkX graph
    at the same time, racing on the same pickle files.
    """
    graph_cfg = GRAPHS[graph]
    kg_path = absolute_path(graph_cfg["kg_path"])
    embedding_root = absolute_path("outputs") / graph_cfg["embedding_dir"]
    entities_path = embedding_root / f"{args.embedding_tag}_entities.pickle"
    edges_path = embedding_root / f"{args.embedding_tag}_predicates.pickle"

    os.chdir(SRC_MODEL)
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(SRC_MODEL))
    sys.path.insert(0, str(REPO_ROOT / "data"))

    # One preparation per graph at a time, even if several launchers start
    # together (e.g. the standard and cugraph families of the same graph).
    lock_dir = absolute_path("outputs") / "graph_cache"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{graph}.prepare.lock"
    while True:
        try:
            handle = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(handle, str(os.getpid()).encode("ascii"))
            os.close(handle)
            break
        except FileExistsError:
            print(
                f"[PREPARE] {graph}: waiting for another preparation ({lock_path}); "
                "delete this file if no preparation is running.",
                flush=True,
            )
            time.sleep(30)
    try:
        from GraphDataPreparation import GraphDataPreparation

        started = time.perf_counter()
        print(f"[PREPARE] {graph}: {kg_path}", flush=True)
        gdp = GraphDataPreparation(
            str(entities_path),
            str(kg_path),
            edges_embd_path=str(edges_path),
            is_directed=True,
            model_name_init=args.plm_model,
        )
        data = gdp.prepare_graph_with_type()
        print(
            f"[PREPARE] {graph}: ready in {time.perf_counter() - started:.1f}s "
            f"nodes={data.num_nodes} edges={data.edge_index.size(1)} "
            f"embeddings={gdp.entities_embd_path}",
            flush=True,
        )
    finally:
        lock_path.unlink(missing_ok=True)
    return 0


def prepare_graph_caches(args) -> int:
    """Prepare each graph in its own process (frees memory between graphs)."""
    for graph in args.graphs:
        command = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--prepare-graph-worker", graph,
            "--plm-model", args.plm_model,
            "--embedding-tag", args.embedding_tag,
        ]
        code = subprocess.run(command, cwd=REPO_ROOT).returncode
        if code != 0:
            print(f"[PREPARE] {graph}: failed with exit code {code}", flush=True)
            return code
    return 0


def main():
    args = parse_args()
    if args.worker_config:
        raise SystemExit(run_worker(args.worker_config))
    if args.prepare_graph_worker:
        raise SystemExit(run_prepare_graph(args.prepare_graph_worker, args))
    if args.prepare_graph_cache:
        raise SystemExit(prepare_graph_caches(args))

    db_path = absolute_path(args.db)
    summary_path = absolute_path(args.summary)
    experiments = build_experiments(args)
    write_plan(args.plan, experiments, args)
    finished = load_finished(db_path)
    pending = [
        experiment for experiment in experiments
        if args.rerun_completed or finished.get(experiment["run_id"], {}).get("status") != "completed"
    ]
    print(f"Total experiments: {len(experiments)}")
    print(f"Completed: {len(experiments) - len(pending)}")
    print(f"To run: {len(pending)}")
    print(f"Plan: {absolute_path(args.plan)}")
    print(f"DB: {db_path}")
    print(f"Summary: {summary_path}")
    if args.status_only:
        return

    if args.memory_aware:
        run_memory_aware(pending, args, db_path, summary_path)
    else:
        estimates = {experiment["run_id"]: estimated_memory_gb(experiment, args)
                     for experiment in pending}
        pending = order_by_memory(pending, estimates)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.max_parallel)) as pool:
            futures = {
                pool.submit(run_one, experiment, args, db_path, args.out_root): experiment
                for experiment in pending
            }
            for index, future in enumerate(concurrent.futures.as_completed(futures), start=1):
                record = future.result()
                print(
                    f"[{index}/{len(pending)}] {record['status']} {record['run_id']}",
                    flush=True,
                )
                if index % max(1, args.summary_every) == 0:
                    write_summary(summary_path, list(load_finished(db_path).values()))

    write_summary(summary_path, list(load_finished(db_path).values()))
    print("GSSL baseline suite finished.")


if __name__ == "__main__":
    main()
