import argparse
import gc
import glob
import json
import logging
import os
import pickle
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import tensorflow as tf

from .lib import evaluation, featurePack, utils

log = logging.getLogger(__name__)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_CONFIG = os.path.join(_REPO_ROOT, "configs", "scenarios_default.json")
_DEFAULT_OUTPUT_BASE = "output_models/benchmark_4way"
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


def _format_path_template(template_str: Optional[str], bin_size: int) -> Optional[str]:
    if not template_str:
        return template_str
    bin_tag = utils.formatBinSizeTag(bin_size)
    return (
        str(template_str)
        .replace("{binSizeTag}", bin_tag)
        .replace("{bin_tag}", bin_tag)
        .replace("{binSize}", str(int(bin_size)))
    )


def _parse_kv_overrides(items: Optional[List[str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in (items or []):
        if "=" not in item:
            raise ValueError(f"Expected key=value override, got: {item!r}")
        k, v = item.split("=", 1)
        out[k.strip().lower()] = v.strip()
    return out


def _parse_path_list(val) -> List[str]:
    if val is None:
        return []
    raw = [val] if isinstance(val, str) else list(val)
    out: List[str] = []
    for item in raw:
        if not item:
            continue
        for tok in str(item).split(","):
            t = tok.strip()
            if t and t.lower() not in ("none", "off", "false"):
                out.append(t)
    return out


def _parse_bin_sizes(
    bin_size_arg: Optional[str],
    bin_sizes_arg: Optional[List[str]],
    default_bin_size: int,
    supported_bin_sizes: List[int],
) -> List[int]:
    raw_tokens: List[str] = []
    if bin_sizes_arg:
        for item in bin_sizes_arg:
            raw_tokens.extend([t.strip() for t in str(item).split(",") if t.strip()])
    elif bin_size_arg is not None:
        raw_tokens.extend([t.strip() for t in str(bin_size_arg).split(",") if t.strip()])

    if not raw_tokens:
        return [utils.parseBinSize(default_bin_size)]

    resolved: List[int] = []
    for tok in raw_tokens:
        if tok.lower() == "all":
            cands = [utils.parseBinSize(b) for b in supported_bin_sizes]
        else:
            cands = [utils.parseBinSize(tok)]
        for c in cands:
            if c not in resolved:
                resolved.append(c)
    return resolved


def _resolve_species_paths_for_binsize(
    species_key: str,
    sp_raw: dict,
    bin_size: int,
    data_overrides: Dict[str, str],
    chrom_overrides: Dict[str, str],
    split_overrides: Dict[str, str],
    requested_input_mode: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    bin_tag = utils.formatBinSizeTag(bin_size)
    res_map = sp_raw.get("resolutions") or {}
    res_cfg = res_map.get(bin_tag) or res_map.get(str(int(bin_size))) or {}
    fallback_defaults = utils.resolveDefaultSpeciesPaths(species_key, bin_size)

    if species_key in data_overrides:
        data_dir = _format_path_template(data_overrides[species_key], bin_size)
    elif res_cfg.get("dataDir"):
        data_dir = res_cfg["dataDir"]
    elif sp_raw.get("dataDirTemplate"):
        data_dir = _format_path_template(sp_raw["dataDirTemplate"], bin_size)
    elif res_map:
        data_dir = fallback_defaults["data_dir"]
    else:
        data_dir = sp_raw.get("dataDir") or fallback_defaults["data_dir"]

    if species_key in chrom_overrides:
        chrom_dir = _format_path_template(chrom_overrides[species_key], bin_size)
    elif str(requested_input_mode or "").lower() == "bigwig" and (res_cfg.get("bigwigDir") or sp_raw.get("bigwigDir")):
        chrom_dir = _format_path_template(res_cfg.get("bigwigDir") or sp_raw.get("bigwigDir"), bin_size)
    elif res_cfg.get("chromatinDir"):
        chrom_dir = res_cfg["chromatinDir"]
    elif sp_raw.get("chromatinDirTemplate"):
        chrom_dir = _format_path_template(sp_raw["chromatinDirTemplate"], bin_size)
    elif res_map:
        chrom_dir = fallback_defaults["chromatin_dir"]
    else:
        chrom_dir = sp_raw.get("chromatinDir") or fallback_defaults["chromatin_dir"]

    if species_key in split_overrides:
        split_file = _format_path_template(split_overrides[species_key], bin_size)
    elif res_cfg.get("splitFile"):
        split_file = res_cfg["splitFile"]
    elif sp_raw.get("splitFile"):
        split_file = _format_path_template(sp_raw["splitFile"], bin_size)
    else:
        split_file = fallback_defaults["split_file"]

    return data_dir, chrom_dir, split_file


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
    bin_size: int,
    feature_set: str,
    include_indicators: bool,
    exclude_features: List[str],
    use_pair_features: bool,
) -> dict:
    bin_tag = utils.formatBinSizeTag(bin_size)
    data_dir = _resolve_path(sp_cfg.get("dataDir"))
    chromatin_dir = _resolve_path(sp_cfg.get("chromatinDir"))
    split_file = _resolve_path(sp_cfg.get("splitFile"))
    requested_input_mode = str(sp_cfg.get("inputMode") or "").strip().lower() or None

    train_ovr = utils.normalizeChromList(sp_cfg.get("trainChromosomes"))
    val_ovr = utils.normalizeChromList(sp_cfg.get("valChromosomes"))
    test_ovr = utils.normalizeChromList(sp_cfg.get("testChromosomes"))
    all_explicit_splits = bool(train_ovr and val_ovr and test_ovr)

    missing: List[str] = []
    warnings: List[str] = []
    splits_map: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    fp_info = None

    if not data_dir or not os.path.exists(data_dir) or not utils.isNpzMatrixSource(data_dir):
        missing.append(f"dataDir ({data_dir})")

    if split_file and os.path.exists(split_file):
        try:
            splits_map = utils.parseSplitFile(split_file)
        except Exception as exc:
            if not all_explicit_splits:
                missing.append(f"splitFile parse error ({split_file}: {exc})")
    elif not all_explicit_splits:
        missing.append(f"splitFile ({split_file})")

    if train_ovr:
        splits_map["train"] = train_ovr
    if val_ovr:
        splits_map["val"] = val_ovr
    if test_ovr:
        splits_map["test"] = test_ovr

    if requested_input_mode == "random2d":
        input_mode = "random2d"
    else:
        input_mode = requested_input_mode or "feature_pack"
        if not chromatin_dir or not os.path.exists(chromatin_dir):
            missing.append(f"chromatinDir ({chromatin_dir})")
        elif requested_input_mode == "bigwig":
            if glob.glob(os.path.join(chromatin_dir, "*.bw")) or glob.glob(os.path.join(chromatin_dir, "*.bigwig")):
                input_mode = "bigwig"
            else:
                missing.append(f"chromatinDir has no .bw/.bigwig files ({chromatin_dir})")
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
        all_split_chroms = list(dict.fromkeys(
            splits_map.get("train", []) + splits_map.get("val", []) + splits_map.get("test", [])
        ))
        missing_chroms = [
            ch for ch in all_split_chroms
            if not os.path.exists(os.path.join(data_dir, f"chr{ch}.npz"))
        ]
        if missing_chroms:
            missing.append(f"missing target chrom .npz files in {data_dir}: {missing_chroms}")
        elif fp_info is not None and all_split_chroms:
            # Sanity-check bin count alignment between rna_gt and feature_pack on first split chromosome
            probe_ch = all_split_chroms[0]
            try:
                gt_mat, _ = utils.getMatrixFromNpz(data_dir, probe_ch, pBinSizeInt=bin_size)
                fp_arr, _ = featurePack.get_chrom_bin_features(
                    chromatin_dir,
                    probe_ch,
                    pFeatureSet=feature_set,
                    pIncludeIndicators=include_indicators,
                    pExcludeFeatures=exclude_features,
                )
                gt_bins = int(gt_mat.shape[0])
                fp_bins = int(fp_arr.shape[0])
                tol = max(5, int(round(0.05 * gt_bins)))
                if abs(gt_bins - fp_bins) > tol:
                    missing.append(
                        f"binSize mismatch on chr{probe_ch} at {bin_tag}: rna_gt has {gt_bins} bins "
                        f"but feature_pack has {fp_bins} bins"
                    )
            except Exception as exc:
                warnings.append(f"[{species_key}@{bin_tag}] Could not cross-check chr{probe_ch} bin counts: {exc}")

    effective_pair = bool(use_pair_features) and (input_mode == "feature_pack")
    if fp_info is not None and effective_pair and not fp_info["has_pair_features"]:
        effective_pair = False
        warnings.append(
            f"[{species_key}@{bin_tag}] pair_features source not found in {chromatin_dir}; disabling 2D pair channel for this species."
        )

    return {
        "species": species_key,
        "bin_size": int(bin_size),
        "bin_tag": bin_tag,
        "label": sp_cfg.get("label", species_key),
        "ready": len(missing) == 0,
        "missing": missing,
        "warnings": warnings,
        "data_dir": data_dir,
        "chromatin_dir": chromatin_dir if input_mode != "random2d" else None,
        "split_file": split_file if (split_file and os.path.exists(split_file)) else None,
        "splits": splits_map,
        "input_mode": input_mode,
        "feature_pack_info": fp_info,
        "effective_use_pair_features": effective_pair,
    }


def _resolve_scenario_dirs(
    scenario_id: str,
    output_root: str,
    override_dir: Optional[str],
    bin_size: Optional[int] = None,
) -> Tuple[str, str, str]:
    if override_dir:
        formatted = _format_path_template(override_dir, bin_size) if bin_size is not None else override_dir
        base = os.path.abspath(formatted)
        if os.path.isdir(os.path.join(base, "train_run")) or os.path.isdir(os.path.join(base, "predict_run")):
            return base, os.path.join(base, "train_run"), os.path.join(base, "predict_run")
        if os.path.isdir(os.path.join(base, "test_eval")):
            return base, base, os.path.join(base, "test_eval")
        return base, os.path.join(base, "train_run"), os.path.join(base, "predict_run")
    base = os.path.join(output_root, scenario_id)
    return base, os.path.join(base, "train_run"), os.path.join(base, "predict_run")


def _checkpoint_exists(train_dir: str, model_type: str, expected_bin_size: Optional[int] = None) -> bool:
    if not os.path.isdir(train_dir):
        return False
    names = (
        ("generator_best.keras", "generator_final.keras")
        if model_type == "cgan"
        else ("denoiser_best.keras", "denoiser_final.keras")
    )
    if not any(os.path.exists(os.path.join(train_dir, fn)) for fn in names):
        return False
    if expected_bin_size is not None:
        meta_path = os.path.join(train_dir, "hicgan_metadata.pkl")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "rb") as fh:
                    meta = pickle.load(fh)
                if isinstance(meta, dict) and meta.get("binSize") is not None:
                    if int(meta["binSize"]) != int(expected_bin_size):
                        log.warning(
                            "[CHECKPOINT-MISMATCH] Existing checkpoint in %s has binSize=%s != requested %s; will not reuse.",
                            train_dir,
                            meta.get("binSize"),
                            expected_bin_size,
                        )
                        return False
            except Exception:
                pass
    return True


def _predictions_exist(pred_dir: str, train_dir: Optional[str] = None, expected_bin_size: Optional[int] = None) -> bool:
    has_npz = bool(
        glob.glob(os.path.join(pred_dir, "npz_matrices", "chr*.npz"))
        or glob.glob(os.path.join(pred_dir, "chr*.npz"))
    )
    if not has_npz:
        return False
    if expected_bin_size is not None and train_dir:
        meta_path = os.path.join(train_dir, "hicgan_metadata.pkl")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "rb") as fh:
                    meta = pickle.load(fh)
                if isinstance(meta, dict) and meta.get("binSize") is not None:
                    if int(meta["binSize"]) != int(expected_bin_size):
                        return False
            except Exception:
                pass
    return True


def _append_padding_args(argv: List[str], scenario_cfg: dict) -> None:
    flank_pad = utils.normalizeFlankPadChromosomes(scenario_cfg.get("flankPadChromosomes"))
    if flank_pad is None:
        if scenario_cfg.get("flankPadMaxBins") is not None or scenario_cfg.get("flankPadMinRatio") is not None:
            argv.extend(["--flankPadChromosomes", "none"])
        else:
            argv.extend(["--flankPadChromosomes", "all"])
    elif len(flank_pad) == 0:
        argv.extend(["--flankPadChromosomes", "none"])
    else:
        argv.append("--flankPadChromosomes")
        argv.extend(flank_pad)

    if scenario_cfg.get("flankPadMaxBins") is not None:
        argv.extend(["--flankPadMaxBins", str(int(scenario_cfg["flankPadMaxBins"]))])
    if scenario_cfg.get("flankPadMinRatio") is not None:
        argv.extend(["--flankPadMinRatio", str(float(scenario_cfg["flankPadMinRatio"]))])

    argv.append("--padShortChromosomes" if scenario_cfg.get("padShortChromosomes", True) else "--noPadShortChromosomes")


def _build_train_argv(scenario_cfg: dict, res: dict, train_dir: str) -> List[str]:
    argv = [
        "--modelType", scenario_cfg["modelType"],
        "--species", scenario_cfg["species"],
        "--dataDir", res["data_dir"],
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
        "--validationSteps", str(int(scenario_cfg.get("validationSteps", 0))),
        "--recordSize", str(int(scenario_cfg.get("recordSize", 2000))),
        "--threads", str(int(scenario_cfg.get("threads", 4))),
        "--figureFileFormat", str(scenario_cfg.get("figureFileFormat", "png")),
        "--lossMode", str(scenario_cfg.get("lossMode", "current")),
        "--learningRate", str(float(scenario_cfg.get("learningRate", 2e-5))),
        "--beta1", str(float(scenario_cfg.get("beta1", 0.5))),
        "--seed", str(int(scenario_cfg["seed"])),
    ]
    if res.get("split_file"):
        argv.extend(["--splitFile", res["split_file"]])
    if scenario_cfg.get("trainChromosomes"):
        tr_list = utils.normalizeChromList(scenario_cfg["trainChromosomes"])
        if tr_list:
            argv.append("--trainingChromosomes")
            argv.extend(tr_list)
    if scenario_cfg.get("valChromosomes"):
        va_list = utils.normalizeChromList(scenario_cfg["valChromosomes"])
        if va_list:
            argv.append("--validationChromosomes")
            argv.extend(va_list)

    if res["input_mode"] != "random2d" and res.get("chromatin_dir"):
        argv.extend([
            "--trainingChromatinFolders", res["chromatin_dir"],
            "--validationChromatinFolders", res["chromatin_dir"],
        ])

    if scenario_cfg.get("logpNorm", True) is False:
        argv.append("--noLogpNorm")
    else:
        argv.append("--logpNorm")
    if scenario_cfg.get("logTransformTarget", False):
        argv.append("--logTransformTarget")
    if scenario_cfg.get("scaleTargetToUnitRange", False):
        argv.append("--scaleTargetToUnitRange")

    if scenario_cfg.get("excludeFeatures"):
        argv.extend(["--excludeFeatures", ",".join(scenario_cfg["excludeFeatures"])])

    _append_padding_args(argv, scenario_cfg)

    argv.append("--filterEmptyWindows" if scenario_cfg.get("filterEmptyWindows", True) else "--noFilterEmptyWindows")
    if scenario_cfg.get("minTargetCoverage") is not None and float(scenario_cfg["minTargetCoverage"]) > 0.0:
        argv.extend(["--minTargetCoverage", str(float(scenario_cfg["minTargetCoverage"]))])
    if scenario_cfg.get("flipSamples", False):
        argv.append("--flipSamples")
    else:
        argv.append("--noFlipSamples")
    if scenario_cfg.get("scaleFeatures", True) is False:
        argv.append("--noScaleNorm")
    else:
        argv.append("--scaleFeatures")
    excl_regs = _parse_path_list(scenario_cfg.get("excludeRegions"))
    if excl_regs:
        argv.append("--excludeRegions")
        argv.extend(excl_regs)

    if scenario_cfg.get("saveMemory", False):
        argv.append("--saveMemory")
    if scenario_cfg.get("mixedPrecision", False):
        argv.append("--mixedPrecision")
    if scenario_cfg.get("keepTFRecords", True):
        argv.append("--keepTFRecords")

    # Shared optional loss weight overrides
    for cfg_k, cli_flag in (
        ("lossWeightPixel", "--lossWeightPixel"),
        ("foregroundLossWeight", "--foregroundLossWeight"),
        ("bgL1Weight", "--bgL1Weight"),
    ):
        if scenario_cfg.get(cfg_k) is not None:
            argv.extend([cli_flag, str(float(scenario_cfg[cfg_k]))])

    if scenario_cfg["modelType"] == "cgan":
        argv.extend([
            "--learningRateDiscriminator", str(float(scenario_cfg.get("learningRateDiscriminator", 1e-6))),
            "--lossWeightDiscriminator", str(float(scenario_cfg.get("lossWeightDiscriminator", 0.5))),
            "--lossWeightAdversarial", str(float(scenario_cfg.get("lossWeightAdversarial", 1.0))),
            "--lossWeightTV", str(float(scenario_cfg.get("lossWeightTV", 1e-10))),
        ])
        if scenario_cfg.get("lossTypePixel") is not None:
            argv.extend(["--lossTypePixel", str(scenario_cfg["lossTypePixel"])])
        if scenario_cfg.get("underpredBoost") is not None:
            argv.extend(["--underpredBoost", str(float(scenario_cfg["underpredBoost"]))])
    else:
        argv.extend([
            "--timesteps", str(int(scenario_cfg.get("timesteps", 1000))),
            "--sampleSteps", str(int(scenario_cfg.get("sampleSteps", 25))),
        ])
        for cfg_k, cli_flag in (
            ("peakLossWeight", "--peakLossWeight"),
            ("x0LossWeight", "--x0LossWeight"),
            ("leakyClipSlope", "--leakyClipSlope"),
        ):
            if scenario_cfg.get(cfg_k) is not None:
                argv.extend([cli_flag, str(float(scenario_cfg[cfg_k]))])

    return argv


def _build_predict_argv(scenario_cfg: dict, res: dict, train_dir: str, pred_dir: str) -> List[str]:
    argv = [
        "--modelType", scenario_cfg["modelType"],
        "--trainedModel", train_dir,
        "--dataDir", res["data_dir"],
        "--gtDir", res["data_dir"],
        "--split", str(scenario_cfg.get("predictSplit", "test")),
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
        "--multiplier", str(int(scenario_cfg.get("multiplier", 10))),
        "--rebuildProcesses", str(int(scenario_cfg.get("rebuildProcesses", 0))),
        "--batchSize", str(int(scenario_cfg["batchSize"])),
        "--seed", str(int(scenario_cfg["seed"])),
        "--mode", "all",
        "--runEval",
    ]
    if res.get("split_file"):
        argv.extend(["--splitFile", res["split_file"]])
    if scenario_cfg.get("testChromosomes"):
        te_list = utils.normalizeChromList(scenario_cfg["testChromosomes"])
        if te_list:
            argv.append("--predictionChromosomes")
            argv.extend(te_list)
    if res["input_mode"] != "random2d" and res.get("chromatin_dir"):
        argv.extend(["--predictionChromosomesFolders", res["chromatin_dir"]])
    if scenario_cfg.get("excludeFeatures"):
        argv.extend(["--excludeFeatures", ",".join(scenario_cfg["excludeFeatures"])])
    if scenario_cfg.get("logTransformTarget", False):
        argv.append("--logTransformTarget")
    if scenario_cfg.get("saveMemory", False):
        argv.append("--saveMemory")
    incl_regs = _parse_path_list(scenario_cfg.get("includeRegions"))
    if incl_regs:
        argv.append("--includeRegions")
        argv.extend(incl_regs)

    _append_padding_args(argv, scenario_cfg)

    if scenario_cfg["modelType"] == "diffusion":
        argv.extend([
            "--timesteps", str(int(scenario_cfg.get("timesteps", 1000))),
            "--sampleSteps", str(int(scenario_cfg.get("sampleSteps", 25))),
        ])
    return argv


def parse_arguments(args=None):
    parser = argparse.ArgumentParser(
        description="Unified Multi-Resolution 4-Scenario (Human/Mouse x cGAN/Diffusion) Benchmark Pipeline"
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
        default=None,
        help="Root directory for scenario runs and comparison outputs (defaults to output_models/benchmark_4way/<binSizeTag>).",
    )
    parser.add_argument("--skipMissingData", action="store_true", default=False, help="Warn and skip species/resolutions whose data is not yet present.")
    parser.add_argument("--skipExisting", action="store_true", default=False, help="Skip train/predict if matching-binSize outputs already exist.")
    parser.add_argument("--dryRun", action="store_true", default=False, help="Validate paths and print selected features/settings without running.")

    # Resolution & input/windowing
    parser.add_argument(
        "--binSize",
        "-b",
        type=str,
        default=None,
        help="Bin size to run: 50000/50k/50kb, 100000/100k/100kb, 250000/250k/250kb, comma-separated list, or 'all'.",
    )
    parser.add_argument(
        "--binSizes",
        nargs="+",
        default=None,
        help="Run multiple bin sizes sequentially and compare across resolutions (e.g. --binSizes 50kb 100kb 250kb or --binSizes all).",
    )
    parser.add_argument("--inputMode", "-im", type=str, choices=["feature_pack", "bigwig", "random2d"], default=None, help="Override input feature mode.")
    parser.add_argument("--windowMode", "-wm", type=str, choices=["grid", "diagonal"], default=None, help="Override windowing mode ('grid' or 'diagonal').")
    parser.add_argument("--windowSize", "-ws", type=int, default=None, help="Override window size (e.g. 64, 128, 256, 512).")
    parser.add_argument("--gridStride", "-gs", type=int, default=None, help="Override grid stride in bins.")

    # Padding (rna-pred)
    parser.add_argument("--flankPadChromosomes", "-fpc", nargs="+", default=None, help="Chromosomes for start/end flank padding ('all', 'none', or list like '21 22').")
    parser.add_argument("--flankPadMaxBins", "-fpmb", type=int, default=None, help="Auto flank-pad chromosomes with n_bins < flankPadMaxBins.")
    parser.add_argument("--flankPadMinRatio", "-fpmr", type=float, default=None, help="Auto flank-pad chromosomes with active bin ratio < flankPadMinRatio.")
    parser.add_argument("--padShortChromosomes", "-psc", dest="padShortChromosomes", action="store_true", default=None, help="Enable tail zero-padding for short chromosomes.")
    parser.add_argument("--noPadShortChromosomes", "-npsc", dest="padShortChromosomes", action="store_false", help="Disable tail zero-padding for short chromosomes.")

    # Filtering, augmentation & region/split selection
    parser.add_argument("--filterEmptyWindows", "-few", dest="filterEmptyWindows", action="store_true", default=None, help="Enable SAT active-window filtering.")
    parser.add_argument("--noFilterEmptyWindows", "-nfew", dest="filterEmptyWindows", action="store_false", help="Disable SAT active-window filtering.")
    parser.add_argument("--minTargetCoverage", "-mtc", type=float, default=None, help="Minimum covered-bin fraction per window [0..1].")
    parser.add_argument("--flipSamples", "-fs", dest="flipSamples", action="store_true", default=None, help="Enable diagonal/flip sample augmentation.")
    parser.add_argument("--noFlipSamples", "-nfs", dest="flipSamples", action="store_false", help="Disable flip sample augmentation.")
    parser.add_argument("--scaleFeatures", dest="scaleFeatures", action="store_true", default=None, help="Scale chromatin features to [0, 1].")
    parser.add_argument("--noScaleNorm", dest="scaleFeatures", action="store_false", help="Disable chromatin feature [0, 1] scaling.")
    parser.add_argument("--excludeRegions", nargs="+", default=None, help="BED files of regions to exclude from training.")
    parser.add_argument("--includeRegions", nargs="+", default=None, help="BED files restricting prediction windows.")
    parser.add_argument("--predictSplit", type=str, choices=["test", "val", "train", "all"], default=None, help="Which split from splitFile to evaluate.")
    parser.add_argument("--trainChroms", nargs="+", default=None, help="Override training chromosomes (e.g. 1 2 3 or '1,2,3').")
    parser.add_argument("--valChroms", nargs="+", default=None, help="Override validation chromosomes.")
    parser.add_argument("--testChroms", nargs="+", default=None, help="Override test/prediction chromosomes.")

    # Flexible feature selection
    parser.add_argument("--featureSet", "-fset", type=str, default=None, help="Override featureSet preset or comma-separated feature names.")
    parser.add_argument("--excludeFeatures", type=str, default=None, help="Comma-separated feature column or sheet names to exclude.")
    parser.add_argument("--usePairFeatures", dest="usePairFeatures", action="store_true", default=None, help="Enable 2D pair features.")
    parser.add_argument("--noPairFeatures", dest="usePairFeatures", action="store_false", help="Disable 2D pair features.")
    parser.add_argument("--includeIndicators", dest="includeIndicators", action="store_true", default=None, help="Include binary indicator channels.")
    parser.add_argument("--noIndicators", dest="includeIndicators", action="store_false", help="Exclude binary indicator channels.")

    # Target normalization & matrix reconstruction
    parser.add_argument("--targetNorm", "-tn", type=str, choices=["p99_log10", "minmax_log1p", "unit_range", "none"], default=None, help="Override target normalization mode.")
    parser.add_argument("--logpNorm", dest="logpNorm", action="store_true", default=None, help="Enable P99 log normalization.")
    parser.add_argument("--noLogpNorm", "-nlpn", dest="logpNorm", action="store_false", help="Disable target normalization (raw counts).")
    parser.add_argument("--logTransformTarget", "-ltt", dest="logTransformTarget", action="store_true", default=None, help="Enable log1p target transform (for minmax_log1p / expm1).")
    parser.add_argument("--noLogTransformTarget", dest="logTransformTarget", action="store_false", help="Disable explicit log1p target transform.")
    parser.add_argument("--scaleTargetToUnitRange", "-stur", dest="scaleTargetToUnitRange", action="store_true", default=None, help="Map targets to [0, 1] using observed training range.")
    parser.add_argument("--blendMode", "-bm", type=str, choices=["raised_cosine_peak", "uniform"], default=None, help="Overlap blending mode for grid matrix reconstruction.")
    parser.add_argument("--multiplier", type=int, default=None, help="Cooler export multiplier.")
    parser.add_argument("--rebuildProcesses", "-rp", type=int, default=None, help="Parallel worker processes for chromosome matrix rebuild.")

    # Training, optimization & runtime
    parser.add_argument("--epochs", "-ep", type=int, default=None, help="Override number of training epochs.")
    parser.add_argument("--batchSize", "-bs", type=int, default=None, help="Override batch size.")
    parser.add_argument("--learningRate", "-lr", type=float, default=None, help="Override Adam learning rate for Generator / Denoiser.")
    parser.add_argument("--learningRateDiscriminator", "-lrd", type=float, default=None, help="Override cGAN Discriminator learning rate.")
    parser.add_argument("--beta1", type=float, default=None, help="Override Adam beta1.")
    parser.add_argument("--dropout", type=float, default=None, help="Override U-Net dropout rate.")
    parser.add_argument("--earlyStoppingPatience", "--earlyStop", "-es", dest="earlyStoppingPatience", type=int, default=None, help="Override EarlyStopping patience (0 = disabled).")
    parser.add_argument("--plotFrequency", "-pfreq", type=int, default=None, help="Override loss plot/checkpoint save frequency in epochs.")
    parser.add_argument("--validationSteps", "-vs", type=int, default=None, help="Limit validation batches per epoch (0 = all).")
    parser.add_argument("--recordSize", "-rs", type=int, default=None, help="Max samples per TFRecord shard.")
    parser.add_argument("--threads", type=int, default=None, help="Threads for TFRecord writing.")
    parser.add_argument("--saveMemory", dest="saveMemory", action="store_true", default=None, help="Enable memory-saving mode during data/prediction.")
    parser.add_argument("--noSaveMemory", dest="saveMemory", action="store_false", help="Disable memory-saving mode.")
    parser.add_argument("--mixedPrecision", "-mp", dest="mixedPrecision", action="store_true", default=None, help="Enable float16 mixed-precision training.")
    parser.add_argument("--noMixedPrecision", dest="mixedPrecision", action="store_false", help="Disable mixed-precision training.")
    parser.add_argument("--keepTFRecords", dest="keepTFRecords", action="store_true", default=None, help="Retain TFRecord files after training.")
    parser.add_argument("--noKeepTFRecords", dest="keepTFRecords", action="store_false", help="Delete TFRecord files after training.")
    parser.add_argument("--figureFileFormat", type=str, choices=["png", "pdf", "svg"], default=None, help="Output format for training plots.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")

    # Loss mode & fine-grained loss weight overrides
    parser.add_argument("--lossMode", "-lm", type=str, choices=["current", "paper", "balanced"], default=None, help="Override lossMode preset.")
    parser.add_argument("--lossWeightPixel", "-lwp", type=float, default=None, help="Override base pixel/noise loss weight.")
    parser.add_argument("--foregroundLossWeight", "-flw", type=float, default=None, help="Override foreground contact loss weight.")
    parser.add_argument("--bgL1Weight", "-bglw", type=float, default=None, help="Override silent background L1 penalty weight.")
    parser.add_argument("--lossTypePixel", "-ltp", type=str, choices=["L1", "L2"], default=None, help="Override cGAN pixel loss type ('L1' or 'L2').")
    parser.add_argument("--underpredBoost", "-upb", type=float, default=None, help="Override cGAN under-prediction multiplier.")
    parser.add_argument("--lossWeightDiscriminator", "-lwd", type=float, default=None, help="Override cGAN discriminator loss weight.")
    parser.add_argument("--lossWeightAdversarial", "-lwa", type=float, default=None, help="Override cGAN adversarial loss weight.")
    parser.add_argument("--lossWeightTV", "-lwtv", type=float, default=None, help="Override cGAN total-variation loss weight.")
    parser.add_argument("--peakLossWeight", "-plw", type=float, default=None, help="Override Diffusion peak loss weight.")
    parser.add_argument("--x0LossWeight", "-xlw", type=float, default=None, help="Override Diffusion x0 reconstruction loss weight.")
    parser.add_argument("--leakyClipSlope", "-lcs", type=float, default=None, help="Override Diffusion leaky-clip slope.")
    parser.add_argument("--timesteps", "-T", type=int, default=None, help="Override Diffusion timesteps.")
    parser.add_argument("--sampleSteps", "-ss", type=int, default=None, help="Override Diffusion DDIM sample steps.")

    # Per-species / per-scenario path overrides (supports optional {binSizeTag} placeholder)
    parser.add_argument("--speciesDataDir", nargs="*", default=None, help="Override dataDir as species=path (supports {binSizeTag}).")
    parser.add_argument("--speciesChromatinDir", nargs="*", default=None, help="Override chromatinDir as species=path (supports {binSizeTag}).")
    parser.add_argument("--speciesSplitFile", nargs="*", default=None, help="Override splitFile as species=path.")
    parser.add_argument("--scenarioDir", nargs="*", default=None, help="Reuse existing scenario dir as scenario_id=path.")
    return parser


def _collect_cli_overrides(parsed) -> dict:
    scalar_fields = (
        "inputMode",
        "windowMode",
        "windowSize",
        "gridStride",
        "flankPadMaxBins",
        "flankPadMinRatio",
        "padShortChromosomes",
        "filterEmptyWindows",
        "minTargetCoverage",
        "flipSamples",
        "scaleFeatures",
        "predictSplit",
        "featureSet",
        "usePairFeatures",
        "includeIndicators",
        "targetNorm",
        "logpNorm",
        "logTransformTarget",
        "scaleTargetToUnitRange",
        "blendMode",
        "multiplier",
        "rebuildProcesses",
        "epochs",
        "batchSize",
        "learningRate",
        "learningRateDiscriminator",
        "beta1",
        "dropout",
        "earlyStoppingPatience",
        "plotFrequency",
        "validationSteps",
        "recordSize",
        "threads",
        "saveMemory",
        "mixedPrecision",
        "keepTFRecords",
        "figureFileFormat",
        "seed",
        "lossMode",
        "lossWeightPixel",
        "foregroundLossWeight",
        "bgL1Weight",
        "lossTypePixel",
        "underpredBoost",
        "lossWeightDiscriminator",
        "lossWeightAdversarial",
        "lossWeightTV",
        "peakLossWeight",
        "x0LossWeight",
        "leakyClipSlope",
        "timesteps",
        "sampleSteps",
    )
    overrides = {}
    for k in scalar_fields:
        v = getattr(parsed, k, None)
        if v is not None:
            overrides[k] = v

    if parsed.excludeFeatures is not None:
        overrides["excludeFeatures"] = featurePack.parse_exclude_features(parsed.excludeFeatures)
    if parsed.excludeRegions is not None:
        overrides["excludeRegions"] = _parse_path_list(parsed.excludeRegions)
    if parsed.includeRegions is not None:
        overrides["includeRegions"] = _parse_path_list(parsed.includeRegions)
    if parsed.trainChroms is not None:
        overrides["trainChromosomes"] = utils.normalizeChromList(parsed.trainChroms)
    if parsed.valChroms is not None:
        overrides["valChromosomes"] = utils.normalizeChromList(parsed.valChroms)
    if parsed.testChroms is not None:
        overrides["testChromosomes"] = utils.normalizeChromList(parsed.testChroms)

    if parsed.flankPadChromosomes is not None:
        overrides["flankPadChromosomes"] = utils.normalizeFlankPadChromosomes(parsed.flankPadChromosomes)
    elif parsed.flankPadMaxBins is not None or parsed.flankPadMinRatio is not None:
        # Threshold-based flank padding should not be shadowed by config default ["all"]
        overrides["flankPadChromosomes"] = []

    if parsed.targetNorm == "none" and parsed.logpNorm is None:
        overrides["logpNorm"] = False
    elif parsed.logpNorm is False and parsed.targetNorm is None:
        overrides["targetNorm"] = "none"
        overrides["logTransformTarget"] = False

    return overrides


def _run_single_binsize(
    bin_size: int,
    output_root: str,
    base_defaults: dict,
    species_cfgs: Dict[str, dict],
    model_cfgs: Dict[str, dict],
    data_overrides: Dict[str, str],
    chrom_overrides: Dict[str, str],
    split_overrides: Dict[str, str],
    scenario_dir_overrides: Dict[str, str],
    selected_scenarios: List[str],
    stages: List[str],
    parsed,
) -> dict:
    bin_tag = utils.formatBinSizeTag(bin_size)
    cli_overrides = _collect_cli_overrides(parsed)

    defaults = dict(base_defaults)
    defaults["binSize"] = int(bin_size)
    defaults["excludeFeatures"] = featurePack.parse_exclude_features(defaults.get("excludeFeatures"))
    defaults.update(cli_overrides)

    scenario_configs: Dict[str, dict] = {}
    species_resources: Dict[str, dict] = {}

    for sid in ALL_SCENARIOS:
        sp_key, model_key = sid.split("_", 1)
        sc = dict(defaults)
        sp_raw = species_cfgs.get(sp_key, {})
        md_raw = model_cfgs.get(model_key, {})

        # Copy scalar species settings without clobbering resolution-specific paths or binSize
        for k_sp, v_sp in sp_raw.items():
            if k_sp not in ("resolutions", "dataDir", "chromatinDir", "splitFile", "binSize") and v_sp is not None:
                sc[k_sp] = v_sp

        # Apply model-specific config (preserving base defaults when model entry leaves optional override as null)
        for k_md, v_md in md_raw.items():
            if k_md not in sc or v_md is not None:
                sc[k_md] = v_md

        # CLI overrides take precedence over species/model entries
        sc.update(cli_overrides)

        eff_req_mode = sc.get("inputMode")
        data_dir_s, chrom_dir_s, split_file_s = _resolve_species_paths_for_binsize(
            species_key=sp_key,
            sp_raw=sp_raw,
            bin_size=bin_size,
            data_overrides=data_overrides,
            chrom_overrides=chrom_overrides,
            split_overrides=split_overrides,
            requested_input_mode=eff_req_mode,
        )
        sc["binSize"] = int(bin_size)
        sc["binSizeTag"] = bin_tag
        sc["dataDir"] = data_dir_s
        sc["chromatinDir"] = chrom_dir_s
        sc["splitFile"] = split_file_s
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
                bin_size=bin_size,
                feature_set=ref_sc["featureSet"],
                include_indicators=bool(ref_sc["includeIndicators"]),
                exclude_features=ref_sc["excludeFeatures"],
                use_pair_features=bool(ref_sc["usePairFeatures"]),
            )

    if parsed.dryRun:
        ref_sc = scenario_configs[selected_scenarios[0]] if selected_scenarios else defaults
        loss_ovr_str = ", ".join(
            f"{k}={ref_sc[k]}"
            for k in (
                "lossWeightPixel", "foregroundLossWeight", "bgL1Weight",
                "lossTypePixel", "underpredBoost", "peakLossWeight", "x0LossWeight", "leakyClipSlope",
            )
            if ref_sc.get(k) is not None
        ) or "none (using lossMode preset)"
        print("=" * 72)
        print(f"4-SCENARIO BENCHMARK DRY-RUN REPORT [{bin_tag} / {bin_size} bp]")
        print(f"Output Root: {output_root}")
        print(f"Resolution : {bin_tag} ({bin_size} bp)")
        print(f"Scenarios  : {selected_scenarios}")
        print(f"Stages     : {stages}")
        print("=" * 72)
        print("\n[PIPELINE SETTINGS]")
        print(
            f"  windowing    : inputMode={ref_sc.get('inputMode')} | windowMode={ref_sc.get('windowMode')} "
            f"| windowSize={ref_sc.get('windowSize')} | gridStride={ref_sc.get('gridStride')}"
        )
        print(
            f"  padding      : flankPadChromosomes={ref_sc.get('flankPadChromosomes')} "
            f"| flankPadMaxBins={ref_sc.get('flankPadMaxBins')} | flankPadMinRatio={ref_sc.get('flankPadMinRatio')} "
            f"| padShortChromosomes={ref_sc.get('padShortChromosomes')}"
        )
        print(
            f"  filter/norm  : filterEmptyWindows={ref_sc.get('filterEmptyWindows')} "
            f"| minTargetCoverage={ref_sc.get('minTargetCoverage')} | flipSamples={ref_sc.get('flipSamples')} "
            f"| scaleFeatures={ref_sc.get('scaleFeatures')}"
        )
        print(
            f"  target/recon : targetNorm={ref_sc.get('targetNorm')} | logpNorm={ref_sc.get('logpNorm')} "
            f"| logTransformTarget={ref_sc.get('logTransformTarget')} | blendMode={ref_sc.get('blendMode')} "
            f"| predictSplit={ref_sc.get('predictSplit')}"
        )
        print(
            f"  train/loss   : epochs={ref_sc.get('epochs')} | batchSize={ref_sc.get('batchSize')} "
            f"| lr={ref_sc.get('learningRate')} | dropout={ref_sc.get('dropout')} "
            f"| earlyStop={ref_sc.get('earlyStoppingPatience')} | mixedPrecision={ref_sc.get('mixedPrecision')} "
            f"| lossMode={ref_sc.get('lossMode')} | overrides=[{loss_ovr_str}]"
        )
        for sp_key, res in species_resources.items():
            status_tag = "READY" if res["ready"] else f"MISSING ({'; '.join(res['missing'])})"
            print(f"\n[SPECIES: {sp_key.upper()}] {res['label']} ({bin_tag}) -> {status_tag}")
            print(f"  inputMode    : {res['input_mode']}")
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
            run_base, _, _ = _resolve_scenario_dirs(sid, output_root, scenario_dir_overrides.get(sid), bin_size=bin_size)
            print(
                f"  - {sid:16s} | res={bin_tag:6s} | model={sc['modelType']:9s} | mode={sc.get('windowMode')}(ws={sc.get('windowSize')},gs={sc.get('gridStride')}) "
                f"| featureSet={sc['featureSet']} | epochs={sc['epochs']} | dir={run_base}"
            )
        return {
            "dry_run": True,
            "bin_size": int(bin_size),
            "bin_tag": bin_tag,
            "output_root": output_root,
            "pipeline_settings": {
                k: ref_sc.get(k)
                for k in (
                    "inputMode", "windowMode", "windowSize", "gridStride",
                    "flankPadChromosomes", "flankPadMaxBins", "flankPadMinRatio", "padShortChromosomes",
                    "filterEmptyWindows", "minTargetCoverage", "flipSamples", "scaleFeatures",
                    "targetNorm", "logpNorm", "logTransformTarget", "blendMode", "lossMode",
                    "foregroundLossWeight", "bgL1Weight", "mixedPrecision",
                )
            },
            "species_resources": species_resources,
            "selected_scenarios": selected_scenarios,
        }

    os.makedirs(output_root, exist_ok=True)
    scenario_statuses: Dict[str, str] = {}
    scenarios_for_eval: Dict[str, dict] = {}

    for sid in ALL_SCENARIOS:
        sc = scenario_configs[sid]
        sp_key = sc["species"]
        run_base, train_dir, pred_dir = _resolve_scenario_dirs(
            sid, output_root, scenario_dir_overrides.get(sid), bin_size=bin_size
        )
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
                "input_mode": sc.get("inputMode"),
                "window_mode": sc.get("windowMode"),
                "window_size": int(sc.get("windowSize", 64)),
                "grid_stride": int(sc.get("gridStride", 16)),
                "loss_mode": sc.get("lossMode"),
                "feature_set": sc["featureSet"],
                "include_indicators": bool(sc["includeIndicators"]),
                "exclude_features": sc["excludeFeatures"],
                "use_pair_features": bool(sc["usePairFeatures"]),
                "status": "not_selected",
            }
            continue

        need_exec = ("train" in stages) or ("predict" in stages)
        has_preexisting = bool(scenario_dir_overrides.get(sid)) and _predictions_exist(pred_dir, train_dir, bin_size)
        if need_exec and (res is None or not res["ready"]) and not has_preexisting:
            msg = f"[{sid} @ {bin_tag}] Required data missing: {res['missing'] if res else 'unknown'}"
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
                    "input_mode": res["input_mode"] if res else sc.get("inputMode"),
                    "window_mode": sc.get("windowMode"),
                    "window_size": int(sc.get("windowSize", 64)),
                    "grid_stride": int(sc.get("gridStride", 16)),
                    "loss_mode": sc.get("lossMode"),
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
            if parsed.skipExisting and _checkpoint_exists(train_dir, sc["modelType"], expected_bin_size=bin_size):
                print(f"[SKIP-EXISTING] [{sid} @ {bin_tag}] Checkpoint already present in {train_dir}", flush=True)
            else:
                from . import training as hic_training

                os.makedirs(train_dir, exist_ok=True)
                train_argv = _build_train_argv(sc, res, train_dir)
                print(f"\n>>> [{sid} @ {bin_tag}] TRAINING -> {train_dir}", flush=True)
                hic_training.main(train_argv)
                _cleanup_file_handlers()
                tf.keras.backend.clear_session()
                gc.collect()

        if "predict" in stages:
            if parsed.skipExisting and _predictions_exist(pred_dir, train_dir, expected_bin_size=bin_size):
                print(f"[SKIP-EXISTING] [{sid} @ {bin_tag}] Predictions already present in {pred_dir}", flush=True)
            else:
                from . import predict as hic_predict

                os.makedirs(pred_dir, exist_ok=True)
                predict_argv = _build_predict_argv(sc, res, train_dir, pred_dir)
                print(f"\n>>> [{sid} @ {bin_tag}] PREDICT + EVAL -> {pred_dir}", flush=True)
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
            "input_mode": res["input_mode"] if res else sc.get("inputMode"),
            "window_mode": sc.get("windowMode"),
            "window_size": int(sc.get("windowSize", 64)),
            "grid_stride": int(sc.get("gridStride", 16)),
            "loss_mode": sc.get("lossMode"),
            "feature_set": sc["featureSet"],
            "include_indicators": bool(sc["includeIndicators"]),
            "exclude_features": sc["excludeFeatures"],
            "use_pair_features": res["effective_use_pair_features"] if res else bool(sc["usePairFeatures"]),
            "n_features": n_feat_sel,
            "status": scenario_statuses[sid],
        }

    compare_result = None
    if "compare" in stages:
        print(f"\n>>> RUNNING 4-SCENARIO COMPARISON ENGINE [{bin_tag}]", flush=True)
        compare_result = evaluation.compare_four_scenarios(scenarios_for_eval, out_root=output_root)

    manifest = {
        "created_at": datetime.utcnow().isoformat(),
        "bin_size": int(bin_size),
        "bin_tag": bin_tag,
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
    print(f"[BENCHMARK] Saved manifest [{bin_tag}] -> {manifest_path}", flush=True)

    return {
        "dry_run": False,
        "bin_size": int(bin_size),
        "bin_tag": bin_tag,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "comparison": compare_result,
    }


def main(args=None) -> dict:
    parsed = parse_arguments().parse_args(args)
    with open(parsed.config, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    defaults = dict(cfg.get("defaults", {}))
    species_cfgs = {k: dict(v) for k, v in cfg.get("species", {}).items()}
    model_cfgs = {k: dict(v) for k, v in cfg.get("models", {}).items()}

    supported_bins = [utils.parseBinSize(b) for b in defaults.get("supportedBinSizes", list(utils.SUPPORTED_BIN_SIZES))]
    default_bin = utils.parseBinSize(defaults.get("binSize", 250000))
    bin_sizes = _parse_bin_sizes(parsed.binSize, parsed.binSizes, default_bin, supported_bins)

    data_overrides = _parse_kv_overrides(parsed.speciesDataDir)
    chrom_overrides = _parse_kv_overrides(parsed.speciesChromatinDir)
    split_overrides = _parse_kv_overrides(parsed.speciesSplitFile)
    scenario_dir_overrides = _parse_kv_overrides(parsed.scenarioDir)

    selected_scenarios = _expand_scenario_tokens(parsed.scenarios)
    stages = _parse_stages(parsed.stages)

    # Single-resolution execution (preserves exact flat outputRoot behavior when --outputRoot is explicit)
    if len(bin_sizes) == 1:
        b_sz = bin_sizes[0]
        b_tag = utils.formatBinSizeTag(b_sz)
        if parsed.outputRoot:
            eff_root = os.path.abspath(_format_path_template(parsed.outputRoot, b_sz))
        else:
            eff_root = os.path.abspath(os.path.join(_DEFAULT_OUTPUT_BASE, b_tag))
        return _run_single_binsize(
            bin_size=b_sz,
            output_root=eff_root,
            base_defaults=defaults,
            species_cfgs=species_cfgs,
            model_cfgs=model_cfgs,
            data_overrides=data_overrides,
            chrom_overrides=chrom_overrides,
            split_overrides=split_overrides,
            scenario_dir_overrides=scenario_dir_overrides,
            selected_scenarios=selected_scenarios,
            stages=stages,
            parsed=parsed,
        )

    # Multi-resolution sweep (e.g. --binSizes 50kb 100kb 250kb or --binSize all)
    multi_root = os.path.abspath(parsed.outputRoot if parsed.outputRoot else _DEFAULT_OUTPUT_BASE)
    res_outputs: Dict[str, dict] = {}
    for b_sz in bin_sizes:
        b_tag = utils.formatBinSizeTag(b_sz)
        sub_root = os.path.join(multi_root, b_tag)
        res_outputs[b_tag] = _run_single_binsize(
            bin_size=b_sz,
            output_root=sub_root,
            base_defaults=defaults,
            species_cfgs=species_cfgs,
            model_cfgs=model_cfgs,
            data_overrides=data_overrides,
            chrom_overrides=chrom_overrides,
            split_overrides=split_overrides,
            scenario_dir_overrides=scenario_dir_overrides,
            selected_scenarios=selected_scenarios,
            stages=stages,
            parsed=parsed,
        )

    if parsed.dryRun:
        return {
            "dry_run": True,
            "multi_resolution": True,
            "bin_sizes": bin_sizes,
            "resolutions": res_outputs,
            "selected_scenarios": selected_scenarios,
        }

    multires_cmp = None
    if "compare" in stages:
        print("\n>>> RUNNING MULTI-RESOLUTION (50kb / 100kb / 250kb) COMPARISON ENGINE", flush=True)
        multires_cmp = evaluation.compare_multi_resolution_benchmarks(res_outputs, out_root=multi_root)

    os.makedirs(multi_root, exist_ok=True)
    multi_manifest = {
        "created_at": datetime.utcnow().isoformat(),
        "multi_resolution": True,
        "bin_sizes": bin_sizes,
        "bin_tags": [utils.formatBinSizeTag(b) for b in bin_sizes],
        "output_root": multi_root,
        "selected_scenarios": selected_scenarios,
        "stages": stages,
        "resolutions": {k: v["manifest"] for k, v in res_outputs.items()},
        "multires_comparison_files": multires_cmp["files"] if multires_cmp else {},
    }
    manifest_path = os.path.join(multi_root, "benchmark_multires_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(multi_manifest, fh, indent=2, default=str)
    print(f"[BENCHMARK] Saved multi-resolution manifest -> {manifest_path}", flush=True)

    return {
        "dry_run": False,
        "multi_resolution": True,
        "manifest": multi_manifest,
        "manifest_path": manifest_path,
        "resolutions": res_outputs,
        "multires_comparison": multires_cmp,
    }


if __name__ == "__main__":
    main()
