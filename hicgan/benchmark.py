import argparse
import gc
import glob
import json
import logging
import os
import pickle
import sys
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import tensorflow as tf

from .lib import evaluation, featurePack, utils

log = logging.getLogger(__name__)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "scenarios_default.json")
ALL_SCENARIOS = ("human_cgan", "human_diffusion", "mouse_cgan", "mouse_diffusion")


def _resolve_path(path_str: Optional[str]) -> Optional[str]:
    if not path_str:
        return None
    if os.path.isabs(path_str):
        return path_str
    if os.path.exists(path_str):
        return os.path.abspath(path_str)
    repo_cand = os.path.join(_REPO_ROOT, path_str)
    if os.path.exists(repo_cand):
        return os.path.abspath(repo_cand)
    return os.path.abspath(path_str)


def _parse_kv_overrides(items: Optional[List[str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in (items or []):
        if "=" not in item:
            raise ValueError(f"Expected key=value override, got: {item!r}")
        k, v = item.split("=", 1)
        out[k.strip().lower()] = v.strip()
    return out


def _expand_scenario_tokens(tokens: List[str]) -> List[str]:
    if not tokens:
        return list(ALL_SCENARIOS)
    selected: List[str] = []
    for raw in tokens:
        for tok in str(raw).split(","):
            t = tok.strip().lower()
            if not t:
                continue
            if t == "all":
                candidates = list(ALL_SCENARIOS)
            elif t in ("human", "mouse"):
                candidates = [s for s in ALL_SCENARIOS if s.startswith(f"{t}_")]
            elif t in ("cgan", "diffusion"):
                candidates = [s for s in ALL_SCENARIOS if s.endswith(f"_{t}")]
            elif t in ALL_SCENARIOS:
                candidates = [t]
            else:
                raise ValueError(
                    f"Unknown scenario selector {tok!r}. Choose from {list(ALL_SCENARIOS)}, "
                    "'human', 'mouse', 'cgan', 'diffusion', or 'all'."
                )
            for c in candidates:
                if c not in selected:
                    selected.append(c)
    return selected


def _parse_stages(stages_str: str) -> List[str]:
    valid = ("train", "predict", "compare")
    tokens = [t.strip().lower() for t in str(stages_str or "all").split(",") if t.strip()]
    if not tokens or "all" in tokens:
        return list(valid)
    out = []
    for t in tokens:
        if t not in valid:
            raise ValueError(f"Unknown stage {t!r}. Valid stages: train, predict, compare, all.")
        if t not in out:
            out.append(t)
    return out


def _cleanup_file_handlers():
    root = logging.getLogger()
    kept = []
    for h in root.handlers:
        if isinstance(h, logging.FileHandler):
            try:
                h.flush()
                h.close()
            except Exception:
                pass
        else:
            kept.append(h)
    root.handlers[:] = kept


def _validate_species_resources(
    species_key: str,
    sp_cfg: dict,
    feature_set: str,
    include_indicators: bool,
    exclude_features: List[str],
    use_pair_features: bool,
) -> dict:
    data_dir = _resolve_path(sp_cfg.get("dataDir"))
    chromatin_dir = _resolve_path(sp_cfg.get("chromatinDir"))
    split_file = _resolve_path(sp_cfg.get("splitFile"))

    missing: List[str] = []
    warnings: List[str] = []
    splits_map: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    fp_info = None
    input_mode = "feature_pack"

    if not data_dir or not os.path.exists(data_dir) or not utils.isNpzMatrixSource(data_dir):
        missing.append(f"dataDir ({data_dir})")
    if not split_file or not os.path.exists(split_file):
        missing.append(f"splitFile ({split_file})")
    else:
        try:
            splits_map = utils.parseSplitFile(split_file)
        except Exception as exc:
            missing.append(f"splitFile parse error ({split_file}: {exc})")

    if not chromatin_dir or not os.path.exists(chromatin_dir):
        missing.append(f"chromatinDir ({chromatin_dir})")
    elif featurePack.is_feature_pack_source(chromatin_dir):
        input_mode = "feature_pack"
        try:
            fp_info = featurePack.describe_feature_pack(
                chromatin_dir,
                pFeatureSet=feature_set,
                pIncludeIndicators=include_indicators,
                pExcludeFeatures=exclude_features,
            )
        except Exception as exc:
            missing.append(f"featurePack error ({chromatin_dir}: {exc})")
    elif glob.glob(os.path.join(chromatin_dir, "*.bw")) or glob.glob(os.path.join(chromatin_dir, "*.bigwig")):
        input_mode = "bigwig"
    else:
        missing.append(f"chromatinDir invalid/empty ({chromatin_dir})")

    if not missing and data_dir and os.path.isdir(data_dir):
        all_split_chroms = splits_map.get("train", []) + splits_map.get("val", []) + splits_map.get("test", [])
        missing_chroms = [
            ch for ch in all_split_chroms
            if not os.path.exists(os.path.join(data_dir, f"chr{ch}.npz"))
        ]
        if missing_chroms:
            missing.append(f"missing target chrom .npz files in {data_dir}: {missing_chroms}")

    effective_pair = bool(use_pair_features) and (input_mode == "feature_pack")
    if fp_info is not None and effective_pair and not fp_info["has_pair_features"]:
        effective_pair = False
        warnings.append(
            f"[{species_key}] pair_features source not found in {chromatin_dir}; disabling 2D pair channel for this species."
        )

    return {
        "species": species_key,
        "label": sp_cfg.get("label", species_key),
        "ready": len(missing) == 0,
        "missing": missing,
        "warnings": warnings,
        "data_dir": data_dir,
        "chromatin_dir": chromatin_dir,
        "split_file": split_file,
        "splits": splits_map,
        "input_mode": input_mode,
        "feature_pack_info": fp_info,
        "effective_use_pair_features": effective_pair,
    }


def _resolve_scenario_dirs(scenario_id: str, output_root: str, override_dir: Optional[str]) -> Tuple[str, str, str]:
    if override_dir:
        base = os.path.abspath(override_dir)
        if os.path.isdir(os.path.join(base, "train_run")) or os.path.isdir(os.path.join(base, "predict_run")):
            return base, os.path.join(base, "train_run"), os.path.join(base, "predict_run")
        if os.path.isdir(os.path.join(base, "test_eval")):
            return base, base, os.path.join(base, "test_eval")
        return base, os.path.join(base, "train_run"), os.path.join(base, "predict_run")
    base = os.path.join(output_root, scenario_id)
    return base, os.path.join(base, "train_run"), os.path.join(base, "predict_run")


def _checkpoint_exists(train_dir: str, model_type: str) -> bool:
    if not os.path.isdir(train_dir):
        return False
    names = (
        ("generator_best.keras", "generator_final.keras")
        if model_type == "cgan"
        else ("denoiser_best.keras", "denoiser_final.keras")
    )
    return any(os.path.exists(os.path.join(train_dir, fn)) for fn in names)


def _predictions_exist(pred_dir: str) -> bool:
    return bool(
        glob.glob(os.path.join(pred_dir, "npz_matrices", "chr*.npz"))
        or glob.glob(os.path.join(pred_dir, "chr*.npz"))
    )


def _build_train_argv(scenario_cfg: dict, res: dict, train_dir: str) -> List[str]:
    argv = [
        "--modelType", scenario_cfg["modelType"],
        "--species", scenario_cfg["species"],
        "--dataDir", res["data_dir"],
        "--splitFile", res["split_file"],
        "--trainingChromatinFolders", res["chromatin_dir"],
        "--validationChromatinFolders", res["chromatin_dir"],
        "--outputFolder", train_dir,
        "--inputMode", res["input_mode"],
        "--windowMode", str(scenario_cfg.get("windowMode", "grid")),
        "--windowSize", str(int(scenario_cfg["windowSize"])),
        "--gridStride", str(int(scenario_cfg["gridStride"])),
        "--binSize", str(int(scenario_cfg["binSize"])),
        "--featureSet", str(scenario_cfg["featureSet"]),
        "--usePairFeatures" if res["effective_use_pair_features"] else "--noPairFeatures",
        "--includeIndicators" if scenario_cfg["includeIndicators"] else "--noIndicators",
        "--targetNorm", str(scenario_cfg.get("targetNorm", "p99_log10")),
        "--epochs", str(int(scenario_cfg["epochs"])),
        "--batchSize", str(int(scenario_cfg["batchSize"])),
        "--dropout", str(float(scenario_cfg["dropout"])),
        "--earlyStoppingPatience", str(int(scenario_cfg["earlyStoppingPatience"])),
        "--plotFrequency", str(int(scenario_cfg.get("plotFrequency", 10))),
        "--lossMode", str(scenario_cfg.get("lossMode", "current")),
        "--learningRate", str(float(scenario_cfg.get("learningRate", 2e-5))),
        "--beta1", str(float(scenario_cfg.get("beta1", 0.5))),
        "--seed", str(int(scenario_cfg["seed"])),
    ]
    if scenario_cfg.get("logpNorm", True) is False:
        argv.append("--noLogpNorm")
    else:
        argv.append("--logpNorm")
    if scenario_cfg.get("excludeFeatures"):
        argv.extend(["--excludeFeatures", ",".join(scenario_cfg["excludeFeatures"])])
    flank_pad = scenario_cfg.get("flankPadChromosomes", ["all"])
    if flank_pad:
        argv.append("--flankPadChromosomes")
        argv.extend([str(x) for x in flank_pad])
    if scenario_cfg.get("keepTFRecords", True):
        argv.append("--keepTFRecords")

    if scenario_cfg["modelType"] == "cgan":
        argv.extend([
            "--learningRateDiscriminator", str(float(scenario_cfg.get("learningRateDiscriminator", 1e-6))),
            "--lossWeightDiscriminator", str(float(scenario_cfg.get("lossWeightDiscriminator", 0.5))),
            "--lossWeightAdversarial", str(float(scenario_cfg.get("lossWeightAdversarial", 1.0))),
            "--lossWeightTV", str(float(scenario_cfg.get("lossWeightTV", 1e-10))),
        ])
    else:
        argv.extend([
            "--timesteps", str(int(scenario_cfg.get("timesteps", 1000))),
            "--sampleSteps", str(int(scenario_cfg.get("sampleSteps", 25))),
        ])
    return argv


def _build_predict_argv(scenario_cfg: dict, res: dict, train_dir: str, pred_dir: str) -> List[str]:
    argv = [
        "--modelType", scenario_cfg["modelType"],
        "--trainedModel", train_dir,
        "--dataDir", res["data_dir"],
        "--gtDir", res["data_dir"],
        "--predictionChromosomesFolders", res["chromatin_dir"],
        "--splitFile", res["split_file"],
        "--split", "test",
        "--outputFolder", pred_dir,
        "--inputMode", res["input_mode"],
        "--windowMode", str(scenario_cfg.get("windowMode", "grid")),
        "--windowSize", str(int(scenario_cfg["windowSize"])),
        "--gridStride", str(int(scenario_cfg["gridStride"])),
        "--binSize", str(int(scenario_cfg["binSize"])),
        "--featureSet", str(scenario_cfg["featureSet"]),
        "--usePairFeatures" if res["effective_use_pair_features"] else "--noPairFeatures",
        "--includeIndicators" if scenario_cfg["includeIndicators"] else "--noIndicators",
        "--blendMode", str(scenario_cfg.get("blendMode", "raised_cosine_peak")),
        "--batchSize", str(int(scenario_cfg["batchSize"])),
        "--seed", str(int(scenario_cfg["seed"])),
        "--mode", "all",
        "--runEval",
    ]
    if scenario_cfg.get("excludeFeatures"):
        argv.extend(["--excludeFeatures", ",".join(scenario_cfg["excludeFeatures"])])
    if scenario_cfg["modelType"] == "diffusion":
        argv.extend([
            "--timesteps", str(int(scenario_cfg.get("timesteps", 1000))),
            "--sampleSteps", str(int(scenario_cfg.get("sampleSteps", 25))),
        ])
    return argv


def parse_arguments(args=None):
    parser = argparse.ArgumentParser(
        description="Unified 4-Scenario (Human/Mouse x cGAN/Diffusion) Training, Prediction & Comparison Pipeline"
    )
    parser.add_argument("--config", type=str, default=_DEFAULT_CONFIG, help="Path to scenarios JSON config.")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["all"],
        help="Scenarios to run: 'all', 'human', 'mouse', 'cgan', 'diffusion', or explicit IDs (human_cgan, ...).",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default="all",
        help="Comma-separated stages to execute: 'train', 'predict', 'compare', or 'all' (default: all).",
    )
    parser.add_argument(
        "--outputRoot",
        type=str,
        default="output_models/benchmark_4way",
        help="Root directory for all scenario runs and comparison outputs.",
    )
    parser.add_argument("--skipMissingData", action="store_true", default=False, help="Warn and skip species whose data is not yet present.")
    parser.add_argument("--skipExisting", action="store_true", default=False, help="Skip train/predict if outputs already exist.")
    parser.add_argument("--dryRun", action="store_true", default=False, help="Validate paths and print selected features/commands without running.")

    # Flexible feature & hyperparameter overrides
    parser.add_argument("--featureSet", "-fset", type=str, default=None, help="Override featureSet preset or comma-separated feature names.")
    parser.add_argument("--excludeFeatures", type=str, default=None, help="Comma-separated feature column or sheet names to exclude.")
    parser.add_argument("--usePairFeatures", dest="usePairFeatures", action="store_true", default=None, help="Enable 2D pair features.")
    parser.add_argument("--noPairFeatures", dest="usePairFeatures", action="store_false", help="Disable 2D pair features.")
    parser.add_argument("--includeIndicators", dest="includeIndicators", action="store_true", default=None, help="Include binary indicator channels.")
    parser.add_argument("--noIndicators", dest="includeIndicators", action="store_false", help="Exclude binary indicator channels.")
    parser.add_argument("--binSize", type=int, default=None, help="Override binSize (bp).")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs.")
    parser.add_argument("--batchSize", type=int, default=None, help="Override batch size.")
    parser.add_argument("--windowSize", type=int, default=None, help="Override window size.")
    parser.add_argument("--gridStride", type=int, default=None, help="Override grid stride.")
    parser.add_argument("--dropout", type=float, default=None, help="Override U-Net dropout rate.")
    parser.add_argument("--lossMode", type=str, choices=["current", "paper", "balanced"], default=None, help="Override lossMode.")
    parser.add_argument("--timesteps", type=int, default=None, help="Override Diffusion timesteps.")
    parser.add_argument("--sampleSteps", type=int, default=None, help="Override Diffusion DDIM sample steps.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")

    # Per-species / per-scenario path overrides
    parser.add_argument("--speciesDataDir", nargs="*", default=None, help="Override dataDir as species=path (e.g. mouse=/path/to/rna_gt).")
    parser.add_argument("--speciesChromatinDir", nargs="*", default=None, help="Override chromatinDir as species=path.")
    parser.add_argument("--speciesSplitFile", nargs="*", default=None, help="Override splitFile as species=path.")
    parser.add_argument("--scenarioDir", nargs="*", default=None, help="Reuse existing scenario dir as scenario_id=path.")
    return parser


def main(args=None) -> dict:
    parsed = parse_arguments().parse_args(args)
    with open(parsed.config, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    defaults = dict(cfg.get("defaults", {}))
    species_cfgs = {k: dict(v) for k, v in cfg.get("species", {}).items()}
    model_cfgs = {k: dict(v) for k, v in cfg.get("models", {}).items()}

    # Apply species path overrides
    for k, path_v in _parse_kv_overrides(parsed.speciesDataDir).items():
        species_cfgs.setdefault(k, {})["dataDir"] = path_v
    for k, path_v in _parse_kv_overrides(parsed.speciesChromatinDir).items():
        species_cfgs.setdefault(k, {})["chromatinDir"] = path_v
    for k, path_v in _parse_kv_overrides(parsed.speciesSplitFile).items():
        species_cfgs.setdefault(k, {})["splitFile"] = path_v
    scenario_dir_overrides = _parse_kv_overrides(parsed.scenarioDir)

    selected_scenarios = _expand_scenario_tokens(parsed.scenarios)
    stages = _parse_stages(parsed.stages)
    output_root = os.path.abspath(parsed.outputRoot)

    # Apply global defaults & CLI overrides
    global_override_keys = {
        "featureSet": parsed.featureSet,
        "binSize": parsed.binSize,
        "epochs": parsed.epochs,
        "batchSize": parsed.batchSize,
        "windowSize": parsed.windowSize,
        "gridStride": parsed.gridStride,
        "dropout": parsed.dropout,
        "lossMode": parsed.lossMode,
        "timesteps": parsed.timesteps,
        "sampleSteps": parsed.sampleSteps,
        "seed": parsed.seed,
    }
    for k, v in global_override_keys.items():
        if v is not None:
            defaults[k] = v
    if parsed.usePairFeatures is not None:
        defaults["usePairFeatures"] = bool(parsed.usePairFeatures)
    if parsed.includeIndicators is not None:
        defaults["includeIndicators"] = bool(parsed.includeIndicators)
    if parsed.excludeFeatures is not None:
        defaults["excludeFeatures"] = featurePack.parse_exclude_features(parsed.excludeFeatures)
    else:
        defaults["excludeFeatures"] = featurePack.parse_exclude_features(defaults.get("excludeFeatures"))

    # Resolve per-scenario merged configs & validate species resources
    scenario_configs: Dict[str, dict] = {}
    species_resources: Dict[str, dict] = {}

    for sid in ALL_SCENARIOS:
        sp_key, model_key = sid.split("_", 1)
        sc = dict(defaults)
        sp_raw = species_cfgs.get(sp_key, {})
        md_raw = model_cfgs.get(model_key, {})
        sc.update(sp_raw)
        sc.update(md_raw)
        # CLI explicit overrides take precedence over species/model-specific config entries
        for k, v in global_override_keys.items():
            if v is not None:
                sc[k] = v
        if parsed.usePairFeatures is not None:
            sc["usePairFeatures"] = bool(parsed.usePairFeatures)
        if parsed.includeIndicators is not None:
            sc["includeIndicators"] = bool(parsed.includeIndicators)
        if parsed.excludeFeatures is not None:
            sc["excludeFeatures"] = featurePack.parse_exclude_features(parsed.excludeFeatures)
        else:
            sc["excludeFeatures"] = featurePack.parse_exclude_features(sc.get("excludeFeatures"))
        sc["scenarioId"] = sid
        sc["species"] = sp_key
        sc["modelType"] = model_key
        scenario_configs[sid] = sc

    for sp_key in ("human", "mouse"):
        if any(s.startswith(f"{sp_key}_") for s in selected_scenarios):
            ref_sid = f"{sp_key}_diffusion"
            ref_sc = scenario_configs[ref_sid]
            species_resources[sp_key] = _validate_species_resources(
                species_key=sp_key,
                sp_cfg=ref_sc,
                feature_set=ref_sc["featureSet"],
                include_indicators=bool(ref_sc["includeIndicators"]),
                exclude_features=ref_sc["excludeFeatures"],
                use_pair_features=bool(ref_sc["usePairFeatures"]),
            )

    if parsed.dryRun:
        print("=" * 72)
        print("4-SCENARIO BENCHMARK DRY-RUN REPORT")
        print(f"Output Root: {output_root}")
        print(f"Scenarios  : {selected_scenarios}")
        print(f"Stages     : {stages}")
        print("=" * 72)
        for sp_key, res in species_resources.items():
            status_tag = "READY" if res["ready"] else f"MISSING ({'; '.join(res['missing'])})"
            print(f"\n[SPECIES: {sp_key.upper()}] {res['label']} -> {status_tag}")
            print(f"  dataDir      : {res['data_dir']}")
            print(f"  chromatinDir : {res['chromatin_dir']}")
            print(f"  splitFile    : {res['split_file']}")
            if res["splits"]:
                print(
                    f"  splits       : train={len(res['splits'].get('train', []))}, "
                    f"val={len(res['splits'].get('val', []))}, test={len(res['splits'].get('test', []))}"
                )
            for w in res["warnings"]:
                print(f"  [WARN] {w}")
            fp_info = res.get("feature_pack_info")
            if fp_info:
                print(f"  binSource    : {fp_info['bin_source']}")
                print(f"  pairSource   : {fp_info['pair_source']} (effective_use_pair={res['effective_use_pair_features']})")
                print(
                    f"  featureSet   : {fp_info['feature_set']} | includeIndicators={fp_info['include_indicators']} "
                    f"| exclude={fp_info['exclude_features']}"
                )
                print(f"  selected 1D  : {fp_info['n_features_selected']} features -> {fp_info['selected_features']}")
        print("\n[PLANNED SCENARIOS]")
        for sid in selected_scenarios:
            sc = scenario_configs[sid]
            run_base, tr_dir, pr_dir = _resolve_scenario_dirs(sid, output_root, scenario_dir_overrides.get(sid))
            print(
                f"  - {sid:16s} | model={sc['modelType']:9s} | featureSet={sc['featureSet']} "
                f"| epochs={sc['epochs']} | binSize={sc['binSize']} | dir={run_base}"
            )
        return {"dry_run": True, "species_resources": species_resources, "selected_scenarios": selected_scenarios}

    os.makedirs(output_root, exist_ok=True)
    scenario_statuses: Dict[str, str] = {}
    scenarios_for_eval: Dict[str, dict] = {}

    for sid in ALL_SCENARIOS:
        sc = scenario_configs[sid]
        sp_key = sc["species"]
        run_base, train_dir, pred_dir = _resolve_scenario_dirs(sid, output_root, scenario_dir_overrides.get(sid))
        res = species_resources.get(sp_key)

        if sid not in selected_scenarios:
            scenario_statuses[sid] = "not_selected"
            scenarios_for_eval[sid] = {
                "species": sp_key,
                "model_type": sc["modelType"],
                "run_dir": run_base,
                "gt_dir": _resolve_path(sc.get("dataDir")),
                "chromatin_dir": _resolve_path(sc.get("chromatinDir")),
                "bin_size": int(sc["binSize"]),
                "feature_set": sc["featureSet"],
                "include_indicators": bool(sc["includeIndicators"]),
                "exclude_features": sc["excludeFeatures"],
                "use_pair_features": bool(sc["usePairFeatures"]),
                "status": "not_selected",
            }
            continue

        need_exec = ("train" in stages) or ("predict" in stages)
        has_preexisting = bool(scenario_dir_overrides.get(sid)) and _predictions_exist(pred_dir)
        if need_exec and (res is None or not res["ready"]) and not has_preexisting:
            msg = f"[{sid}] Required data missing: {res['missing'] if res else 'unknown'}"
            if parsed.skipMissingData:
                print(f"[SKIP-MISSING] {msg}", flush=True)
                scenario_statuses[sid] = "skipped_missing_data"
                scenarios_for_eval[sid] = {
                    "species": sp_key,
                    "model_type": sc["modelType"],
                    "run_dir": run_base,
                    "gt_dir": res["data_dir"] if res else None,
                    "chromatin_dir": res["chromatin_dir"] if res else None,
                    "bin_size": int(sc["binSize"]),
                    "feature_set": sc["featureSet"],
                    "include_indicators": bool(sc["includeIndicators"]),
                    "exclude_features": sc["excludeFeatures"],
                    "use_pair_features": res["effective_use_pair_features"] if res else False,
                    "status": "skipped_missing_data",
                }
                continue
            raise SystemExit(f"Aborting. {msg}")

        os.makedirs(run_base, exist_ok=True)
        n_feat_sel = res["feature_pack_info"]["n_features_selected"] if (res and res.get("feature_pack_info")) else None

        if "train" in stages:
            if parsed.skipExisting and _checkpoint_exists(train_dir, sc["modelType"]):
                print(f"[SKIP-EXISTING] [{sid}] Checkpoint already present in {train_dir}", flush=True)
            else:
                from . import training as hic_training

                os.makedirs(train_dir, exist_ok=True)
                train_argv = _build_train_argv(sc, res, train_dir)
                print(f"\n>>> [{sid}] TRAINING -> {train_dir}", flush=True)
                hic_training.main(train_argv)
                _cleanup_file_handlers()
                tf.keras.backend.clear_session()
                gc.collect()

        if "predict" in stages:
            if parsed.skipExisting and _predictions_exist(pred_dir):
                print(f"[SKIP-EXISTING] [{sid}] Predictions already present in {pred_dir}", flush=True)
            else:
                from . import predict as hic_predict

                os.makedirs(pred_dir, exist_ok=True)
                predict_argv = _build_predict_argv(sc, res, train_dir, pred_dir)
                print(f"\n>>> [{sid}] PREDICT + EVAL -> {pred_dir}", flush=True)
                hic_predict.main(predict_argv)
                _cleanup_file_handlers()
                tf.keras.backend.clear_session()
                gc.collect()

        scenario_statuses[sid] = "completed" if _predictions_exist(pred_dir) else "trained_no_predictions"
        scenarios_for_eval[sid] = {
            "species": sp_key,
            "model_type": sc["modelType"],
            "run_dir": run_base,
            "gt_dir": res["data_dir"] if res else _resolve_path(sc.get("dataDir")),
            "chromatin_dir": res["chromatin_dir"] if res else _resolve_path(sc.get("chromatinDir")),
            "bin_size": int(sc["binSize"]),
            "feature_set": sc["featureSet"],
            "include_indicators": bool(sc["includeIndicators"]),
            "exclude_features": sc["excludeFeatures"],
            "use_pair_features": res["effective_use_pair_features"] if res else bool(sc["usePairFeatures"]),
            "n_features": n_feat_sel,
            "status": scenario_statuses[sid],
        }

    compare_result = None
    if "compare" in stages:
        print("\n>>> RUNNING 4-SCENARIO COMPARISON ENGINE", flush=True)
        compare_result = evaluation.compare_four_scenarios(scenarios_for_eval, out_root=output_root)

    manifest = {
        "created_at": datetime.utcnow().isoformat(),
        "output_root": output_root,
        "selected_scenarios": selected_scenarios,
        "stages": stages,
        "defaults": defaults,
        "scenario_statuses": scenario_statuses,
        "comparison_files": compare_result["files"] if compare_result else {},
    }
    manifest_path = os.path.join(output_root, "benchmark_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    print(f"[BENCHMARK] Saved manifest -> {manifest_path}", flush=True)

    return {
        "dry_run": False,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "comparison": compare_result,
    }


if __name__ == "__main__":
    main()
