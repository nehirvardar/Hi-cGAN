import argparse
import multiprocessing
import numpy as np
import os
import csv
import tensorflow as tf
from scipy import sparse
from .lib import dataContainer
from .lib import records
from .lib import hicGAN
from .lib import utils
from .lib import featurePack
from .lib import evaluation
import logging
from hicgan._version import __version__
import pickle

log = logging.getLogger(__name__)

def parse_arguments(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainedModel", "-trm", required=False,
                        type=str,
                        help="Trained model checkpoint or training output directory containing denoiser_best.keras / generator_best.keras")
    parser.add_argument("--modelType", "-mt", required=False,
                        type=str, choices=["cgan", "diffusion"], default=None,
                        help="Model family ('cgan' or 'diffusion'). Auto-detected from hicgan_metadata.pkl or checkpoint filename when omitted.")
    parser.add_argument("--dataDir", "-d", required=False,
                        type=str, default=None,
                        help="Directory containing ground-truth/reference .npz matrices (used for chromosome bin sizes and --runEval).")
    parser.add_argument("--splitFile", "-sf", required=False,
                        type=str, default=None,
                        help="Path to splits.txt (e.g. hicgan/data/splits.txt) to resolve chromosomes when --predictionChromosomes is omitted.")
    parser.add_argument("--split", "-sp", required=False,
                        type=str, choices=["test", "val", "train", "all"], default="test",
                        help="Which split from --splitFile to predict when --predictionChromosomes is omitted (default: 'test').")
    parser.add_argument("--predictionChromosomesFolders", "-tcp", required=False,
                        type=str, default=None,
                        help="Path where test data (feature_pack or bigwig files) resides, or path to .npz folder / chrom_index.csv in random2d mode")
    parser.add_argument("--chromSizesPath", "-csp", required=False,
                        type=str, default=None,
                        help="Path to chrom_index.csv, .npz directory, or .npz file to determine chromosome bin counts")
    parser.add_argument("--inputMode", "-im", required=False,
                        type=str, choices=["bigwig", "feature_pack", "random2d"], default=None,
                        help="Input feature mode: 'bigwig' (1D chromatin BigWig files), "
                             "'feature_pack' (bin_features.xlsx + optional 2D pair_features.xlsx), or "
                             "'random2d' (direct 2D symmetric random matrix). Auto-detected from -tcp / metadata when omitted.")
    parser.add_argument("--featureSet", "-fset", required=False,
                        type=str, default=None,
                        help="Feature subset preset or comma-separated sheet/column names when --inputMode is 'feature_pack' "
                             "(defaults to the featureSet stored in hicgan_metadata.pkl, or 'representative').")
    parser.add_argument("--includeIndicators", dest="includeIndicators",
                        action="store_true", default=None,
                        help="Include binary indicator channels in feature_pack mode (auto-loaded from hicgan_metadata.pkl when omitted).")
    parser.add_argument("--noIndicators", dest="includeIndicators",
                        action="store_false",
                        help="Exclude binary indicator channels in feature_pack mode.")
    parser.add_argument("--excludeFeatures", required=False,
                        type=str, default=None,
                        help="Comma-separated feature column or sheet names to exclude (auto-loaded from hicgan_metadata.pkl when omitted).")
    parser.add_argument("--usePairFeatures", "-upf", dest="usePairFeatures",
                        action="store_true", default=None,
                        help="Include 2D kmer7_revcomp_cosine from pair_features.xlsx when --inputMode is 'feature_pack'.")
    parser.add_argument("--noPairFeatures", "-npf", dest="usePairFeatures",
                        action="store_false",
                        help="Disable 2D pair_features.xlsx channel when --inputMode is 'feature_pack'.")
    parser.add_argument("--windowMode", "-wm", required=False,
                        type=str, choices=["diagonal", "grid"], default="grid",
                        help="Windowing mode: 'diagonal' (sliding windows along main diagonal) or 'grid' (default, 2D grid over upper triangle [i:i+W, j:j+W]).")
    parser.add_argument("--gridStride", "-gs", required=False,
                        type=int, default=16,
                        help="Stride in bins for 'grid' windowMode (default: 16).")
    parser.add_argument("--blendMode", "-bm", required=False,
                        type=str, choices=["raised_cosine_peak", "uniform"], default=None,
                        help="Overlap blending mode when rebuilding chromosome matrices in 'grid' windowMode: "
                             "'raised_cosine_peak' (default, 0.20 + 0.80*sin window + 1 + 2*sub peak weight) or 'uniform'.")
    parser.add_argument("--runEval", "-eval", required=False,
                        action="store_true", default=False,
                        help="Run unified referee evaluation (hicgan/lib/evaluation.py: Core 5 Metrics + P(d) baseline + Composite Score) after rebuilding matrices.")
    parser.add_argument("--gtDir", "-gt", required=False,
                        type=str, default=None,
                        help="Directory containing ground-truth .npz matrices for --runEval (defaults to --dataDir or hicgan/data/rna_gt).")
    parser.add_argument("--seed", "-sd", "-seed", required=False,
                        type=int, default=42,
                        help="Random seed for deterministic 2D random input matrix generation in 'random2d' mode (default: 42).")
    parser.add_argument("--logTransformTarget", "-ltt", required=False,
                        action="store_true", default=False,
                        help="Apply expm1(x) after rescaling from [0, 1] (automatically enabled if target_value_range.json has log_transform=true).")
    parser.add_argument("--flankPadChromosomes", "-fpc", required=False,
                        type=str, nargs='+', default=None,
                        help="Chromosome names (e.g. 21 22 or 'all') to pad with +flankingSize zero bins at both start and end "
                             "so that predicted windows cover the entire [0..n_bins) chromosome range.")
    parser.add_argument("--flankPadMaxBins", "-fpmb", required=False,
                        type=int, default=None,
                        help="Automatically apply start/end flank padding (+flankingSize at both ends) to any chromosome with "
                             "n_bins < flankPadMaxBins (e.g. 250).")
    parser.add_argument("--flankPadMinRatio", "-fpmr", required=False,
                        type=float, default=None,
                        help="Automatically apply start/end flank padding (+flankingSize at both ends) to any chromosome whose "
                             "unpadded predictable bin ratio (n_bins - 2*flankingSize)/n_bins is below this threshold "
                             "(accepts [0, 1] fraction like 0.5 or percentage like 50).")
    parser.add_argument("--padShortChromosomes", "-psc", dest="padShortChromosomes", required=False,
                        action="store_true", default=None,
                        help="Tail-pad short chromosomes with fewer than windowSize + 2*flankingSize bins (auto-loaded from metadata or True).")
    parser.add_argument("--noPadShortChromosomes", "-npsc", dest="padShortChromosomes", required=False,
                        action="store_false",
                        help="Disable tail zero-padding for short chromosomes during prediction.")
    parser.add_argument("--npzOutputFolder", "-no", required=False,
                        type=str, default=None,
                        help="Directory where predicted per-chromosome chr{X}.npz files and chrom_index.csv will be written (default: <outputFolder>/npz_matrices).")
    parser.add_argument("--predictionChromosomes", "-pc", required=False,
                        type=str,
                        nargs='+',
                        help="Chromosomes the matrix should be predicted for.")
    parser.add_argument("--matrixOutputName", "-mn", required=False,
                        type=str,
                        default="predMatrix.cool",
                        help="Name of the output cool-file")
    parser.add_argument("--parameterOutputFile", "-pf", required=False,
                        type=str,
                        default="predParams.csv",
                        help="Name of the parameter file")
    parser.add_argument("--outputFolder", "-o", required=False,
                        type=str,
                        default="./", 
                        help="Output path for predicted cool-file and npz matrices")
    parser.add_argument("--multiplier", "-mul", required=False,
                        type=int, 
                        default=10, 
                        help="Multiplier for scaling the predicted coolers")
    parser.add_argument("--binSize", "-b", required=False,
                        type=utils.parseBinSize, default=None,
                        help="Bin size in bp or shorthand like 50kb/100kb/250kb (defaults to trained model metadata or 250000).")
    parser.add_argument("--batchSize", "-bs", required=False,
                        type=int,
                        default=32, 
                        help="Batch size for predicting")
    parser.add_argument("--windowSize", "-ws", required=False,
                        type=int, default=64,
                        choices=[64, 128, 256, 512, 768, 1024],
                        help="Window size for predicting; must be the same as in trained model (default: 64).")
    parser.add_argument("--targetValueRange", "-tvr", required=False,
                        type=str,
                        help="Undo the [0, 1] mapping that training applied, so the "
                             "prediction comes back in the target's real units. Either a "
                             "path to the target_value_range.json written by hicTraining "
                             "--scaleTargetToUnitRange, or \"min,max\" given directly.")
    parser.add_argument("--rebuildProcesses", "-rp", required=False,
                        type=int, default=0,
                        help="How many chromosomes to rebuild into matrices at once.")
    parser.add_argument("--includeRegions", "-ir", required=False,
                        type=str,
                        nargs='+',
                        help="One or more BED files. Predict ONLY the sliding-window "
                             "positions whose target window lies entirely inside one of "
                             "these regions, instead of running over the whole chromosome.")
    parser.add_argument("--saveMemory", "-sm", action="store_true",
                        help="Enable memory-saving mode for prediction")
    parser.add_argument("--numberOfBatches", "-nb", required=False,
                        type=int,
                        default=20,
                        help="Number of batches to split predictions when --saveMemory is enabled")
    parser.add_argument("--whichGPU", "-wgpu", required=False,
                        type=int,
                        default=1,
                        help="Specify which GPU to use for prediction in the single GPU case.")
    parser.add_argument("--mode", "-m", required=False,
                        type=str,
                        choices=["create-data", "predict", "make-matrix", 'all'],
                        default="all",
                        help="Operation mode: 'create-data' (only create TFRecord data; CPU only), "
                                "'predict' (run prediction using the trained model; requires GPU), "
                                "'make-matrix' (build final matrix from existing predictions; CPU only), "
                                "'all' (run all steps sequentially)")
    parser.add_argument("--timesteps", "-T", required=False,
                        type=int, default=None,
                        help="Number of DDPM diffusion timesteps (auto-loaded from hicgan_metadata.pkl or default 1000).")
    parser.add_argument("--sampleSteps", "-ss", required=False,
                        type=int, default=None,
                        help="Number of deterministic DDIM inference steps (auto-loaded from hicgan_metadata.pkl or default 25).")
    parser.add_argument('--version', action='version',
                           version='%(prog)s {}'.format(__version__))
    return parser

def createDataContainer(pChromNameList, pOutputFolder, pChromatinFolder, pBinSize, 
                        scalefactors, clampfactors, scalematrix, windowSize, flankingsize, maxdist, batchSize,
                        includedRegions=None, inputMode="random2d", windowMode="diagonal", gridStride=None,
                        chromSizesPath=None, randomSeed=42,
                        flankPadChromosomes=None, flankPadMaxBins=None, flankPadMinRatio=None,
                        padShortChromosomes=True,
                        featureSet="representative", usePairFeatures=True,
                        includeIndicators=False, excludeFeatures=None):
    
    containerCls = dataContainer.DataContainer
    testdataContainerList = []
    chromSizesSource = chromSizesPath or pChromatinFolder
    if inputMode == "random2d" and chromSizesSource is None:
        default_gt_res = utils.resolveDefaultSpeciesPaths("human", pBinSize or 250000)["data_dir"]
        cand_gt_dirs = [default_gt_res]
        if (pBinSize or 250000) == 250000:
            cand_gt_dirs.extend(["data/human/rna_gt", "data/chrom_npz_homo_sapiens_GRCh38_250kb_tss_count"])
        for defaultNpzDir in cand_gt_dirs:
            if os.path.exists(defaultNpzDir) and utils.isNpzMatrixSource(defaultNpzDir):
                chromSizesSource = defaultNpzDir
                log.info("[PREDICT-DATA] Using default chromosome sizes source: %s", chromSizesSource)
                break

    for chrom in pChromNameList:
        numBinsChrom = None
        if inputMode == "random2d":
            if chromSizesSource is None:
                raise SystemExit(
                    "Aborting. In 'random2d' mode, please provide --chromSizesPath (-csp) or -tcp pointing to "
                    "chrom_index.csv or an .npz directory so chromosome bin counts can be determined."
                )
            numBinsChrom = utils.getChromBinsFromNpzSource(chromSizesSource, chrom, pBinSize=pBinSize)
            log.info("[PREDICT-DATA] Resolved n_bins=%d for chr%s from %s", numBinsChrom, str(chrom), str(chromSizesSource))
        elif chromSizesPath is not None and os.path.exists(chromSizesPath):
            try:
                numBinsChrom = utils.getChromBinsFromNpzSource(chromSizesPath, chrom, pBinSize=pBinSize)
                log.info("[PREDICT-DATA] Resolved target n_bins=%d for chr%s from %s (%s mode)", numBinsChrom, str(chrom), str(chromSizesPath), inputMode)
            except Exception:
                numBinsChrom = None
        testdataContainerList.append(
            containerCls(
                chromosome=chrom,
                matrixFilePath=None,
                chromatinFolder=pChromatinFolder if inputMode in ("bigwig", "feature_pack") else None,
                binSize=pBinSize,
                inputMode=inputMode,
                numBins=numBinsChrom,
                randomSeed=randomSeed,
                flankPadChromosomes=flankPadChromosomes,
                flankPadMaxBins=flankPadMaxBins,
                flankPadMinRatio=flankPadMinRatio,
                featureSet=featureSet,
                usePairFeatures=usePairFeatures,
                includeIndicators=includeIndicators,
                excludeFeatures=excludeFeatures,
            )
        )
    effectiveFlanking = 0 if inputMode == "random2d" else flankingsize
    loadParams = {
        "scaleFeatures": scalefactors,
        "clampFeatures": clampfactors,
        "scaleTargets": scalematrix,
        "windowSize": windowSize,
        "flankingSize": effectiveFlanking,
        "maximumDistance": maxdist,
        "includedRegions": includedRegions,
        "windowMode": windowMode,
        "gridStride": gridStride,
        "flankPadChromosomes": flankPadChromosomes,
        "flankPadMaxBins": flankPadMaxBins,
        "flankPadMinRatio": flankPadMinRatio,
        "padShortChromosomes": bool(padShortChromosomes),
        "featureSet": featureSet,
        "usePairFeatures": usePairFeatures,
        "includeIndicators": includeIndicators,
        "excludeFeatures": excludeFeatures,
    }
    if len(testdataContainerList) == 0:
        msg = "Exiting. No data found"
        print(msg)
        return
    required_bins = windowSize + 2 * effectiveFlanking
    container0 = None
    keptContainers = []
    tfRecordFilenames = []
    sampleSizeList = []
    windowStartsList = []
    windowCoordsList = []
    matrixSizeList = []
    originalBinsList = []
    flankingSizeList = []
    for container in testdataContainerList:
        container.loadData(**loadParams)
        if not container.hasEnoughBins():
            nr_bins = container.FactorDataArray.shape[0] if container.FactorDataArray is not None else 0
            msg = ("Skipping chr{:s}: {:d} bins at binSize {:s} < required {:d} "
                   "(windowSize {:d} + 2x flanking). Use a finer binSize to include it.").format(
                       str(container.chromosome), nr_bins, str(pBinSize), required_bins, windowSize)
            print(msg)
            log.warning(msg)
            container.unloadData()
            continue
        if container0 is None:
            container0 = container
        if not container0.checkCompatibility(container):
            msg = "Aborting. Incompatible data"
            raise SystemExit(msg)
        written_records = container.writeTFRecord(
            pOutputFolder=pOutputFolder,
            pRecordSize=2000,
            pSaveMemory=True,
            pThreads=1,
        )
        tfRecordFilenames.append(written_records[0] if len(written_records) == 1 else written_records)
        sampleSizeList.append(int(np.ceil(container.getNumberSamples() / batchSize)))
        nr_bins_chrom = container.FactorDataArray.shape[0] if container.FactorDataArray is not None else 0
        orig_bins_chrom = container.original_num_bins if container.original_num_bins is not None else nr_bins_chrom
        left_pad_chrom = int(getattr(container, "left_padded_bins", 0) or 0)
        matrixSizeList.append(int(nr_bins_chrom))
        if left_pad_chrom > 0:
            originalBinsList.append((int(orig_bins_chrom), left_pad_chrom))
        else:
            originalBinsList.append(int(orig_bins_chrom))
        flankingSizeList.append(int(container.flankingSize))
        windowStartsList.append(None if container.sampleIndices is None
                                else np.asarray(container.sampleIndices, dtype=np.int64))
        windowCoordsList.append(container.getWindowCoordinates())
        if container is not container0:
            container.unloadData()
        keptContainers.append(container)

    if container0 is None:
        msg = ("Exiting. No requested chromosome has enough bins at binSize {:s} for windowSize {:d} "
               "(need >= {:d} bins). Predict at a finer binSize (smaller -b).").format(
                   str(pBinSize), windowSize, required_bins)
        print(msg)
        raise SystemExit(msg)

    nr_factors = container0.nr_factors
    container0.unloadData()
    return (
        keptContainers,
        tfRecordFilenames,
        sampleSizeList,
        nr_factors,
        windowStartsList,
        matrixSizeList,
        originalBinsList,
        flankingSizeList,
        windowCoordsList,
    )

def prediction(pTrainedModel, pPredictionChromosomesFolders, pPredictionChromosomes, pOutputFolder, pMultiplier, pBinSize, pBatchSize, pWindowSize, pMatrixOutputName, pParameterOutputFile, pSaveMemory=False, pNumberOfBatches=20, pScope=None, pMode="all", pIncludeRegions=None, pTargetValueRange=None, pRebuildProcesses=0, pInputMode=None, pWindowMode="grid", pGridStride=16, pChromSizesPath=None, pSeed=42, pLogTransformTarget=False, pNpzOutputFolder=None, pFlankPadChromosomes=None, pFlankPadMaxBins=None, pFlankPadMinRatio=None, pPadShortChromosomes=None, pFeatureSet=None, pUsePairFeatures=None, pDataDir=None, pSplitFile=None, pSplit="test", pBlendMode=None, pRunEval=False, pGtDir=None, pTimesteps=None, pSampleSteps=None, pModelType=None, pIncludeIndicators=None, pExcludeFeatures=None):
    trainedmodel = pTrainedModel
    predictionChromosomesFolders = pPredictionChromosomesFolders
    predictionChromosomes = pPredictionChromosomes
    outputFolder = pOutputFolder
    multiplier = pMultiplier
    binSize = utils.parseBinSize(pBinSize) if pBinSize is not None else 250000
    batchSize = pBatchSize
    windowSize = pWindowSize if pWindowSize is not None else 64

    if pDataDir is not None and (not os.path.exists(pDataDir) or (os.path.isdir(pDataDir) and not utils.isNpzMatrixSource(pDataDir))):
        raise FileNotFoundError(f"Explicitly provided --dataDir does not exist or contains no .npz matrices: {pDataDir}")
    if pGtDir is not None and (not os.path.exists(pGtDir) or (os.path.isdir(pGtDir) and not utils.isNpzMatrixSource(pGtDir))):
        raise FileNotFoundError(f"Explicitly provided --gtDir does not exist or contains no .npz matrices: {pGtDir}")
    if pSplitFile is not None and not os.path.exists(pSplitFile):
        raise FileNotFoundError(f"Explicitly provided --splitFile does not exist: {pSplitFile}")

    os.makedirs(outputFolder, exist_ok=True)
    utils.configureLogging(os.path.join(outputFolder, "predict.log"))

    # Pre-load saved state when running phased --mode predict or --mode make-matrix
    preloaded_vars = None
    if pMode == "predict":
        cand_pkl = os.path.join(outputFolder, "prediction_vars.pkl")
        if os.path.exists(cand_pkl):
            with open(cand_pkl, "rb") as fh:
                preloaded_vars = pickle.load(fh)
    elif pMode == "make-matrix":
        cand_pkl = os.path.join(outputFolder, "predictions.pkl")
        if os.path.exists(cand_pkl):
            with open(cand_pkl, "rb") as fh:
                preloaded_vars = pickle.load(fh)

    if isinstance(preloaded_vars, dict):
        if not trainedmodel and preloaded_vars.get("trainedmodel"):
            trainedmodel = preloaded_vars.get("trainedmodel")
        if pModelType is None and preloaded_vars.get("modelType"):
            pModelType = preloaded_vars.get("modelType")
        if not predictionChromosomes and preloaded_vars.get("chromNameList"):
            predictionChromosomes = list(preloaded_vars.get("chromNameList"))
        if pBlendMode is None and preloaded_vars.get("blendMode"):
            pBlendMode = preloaded_vars.get("blendMode")
        if not pLogTransformTarget and preloaded_vars.get("logTransformTarget"):
            pLogTransformTarget = bool(preloaded_vars.get("logTransformTarget"))
        if pBinSize is None and preloaded_vars.get("binSize") is not None:
            binSize = int(preloaded_vars["binSize"])
        if pWindowSize is None and preloaded_vars.get("windowSize") is not None:
            windowSize = int(preloaded_vars["windowSize"])

    meta_obj = None
    if trainedmodel:
        meta_dir = os.path.abspath(trainedmodel) if os.path.isdir(trainedmodel) else os.path.dirname(os.path.abspath(trainedmodel))
        candidateMeta = os.path.join(meta_dir, "hicgan_metadata.pkl")
        if os.path.exists(candidateMeta):
            try:
                with open(candidateMeta, "rb") as mf:
                    loaded_m = pickle.load(mf)
                if isinstance(loaded_m, dict):
                    meta_obj = loaded_m
            except Exception as exc:
                log.debug("Could not read metadata from %s: %s", candidateMeta, str(exc))

    if isinstance(meta_obj, dict):
        if pBinSize is None and meta_obj.get("binSize") is not None:
            binSize = utils.parseBinSize(meta_obj["binSize"])
        if pWindowSize is None and meta_obj.get("windowSize") is not None:
            windowSize = int(meta_obj["windowSize"])

    eff_species = str((meta_obj.get("species") if isinstance(meta_obj, dict) else None) or "human").strip().lower()
    default_sp_paths = utils.resolveDefaultSpeciesPaths(eff_species, binSize)

    resolvedModelType = str(pModelType).strip().lower() if pModelType else None
    if resolvedModelType is None and isinstance(meta_obj, dict) and meta_obj.get("modelType"):
        resolvedModelType = str(meta_obj["modelType"]).strip().lower()
    if resolvedModelType is None and trainedmodel:
        if os.path.isfile(trainedmodel):
            bname = os.path.basename(trainedmodel).lower()
            if "generator" in bname:
                resolvedModelType = "cgan"
            elif "denoiser" in bname:
                resolvedModelType = "diffusion"
        elif os.path.isdir(trainedmodel):
            has_gen = any(os.path.exists(os.path.join(trainedmodel, f)) for f in ("generator_best.keras", "generator_final.keras"))
            has_den = any(os.path.exists(os.path.join(trainedmodel, f)) for f in ("denoiser_best.keras", "denoiser_final.keras"))
            if has_gen and not has_den:
                resolvedModelType = "cgan"
    if resolvedModelType is None:
        resolvedModelType = "diffusion"

    if trainedmodel and os.path.isdir(trainedmodel):
        if resolvedModelType == "cgan":
            cand_order = ("generator_best.keras", "generator_final.keras", "denoiser_best.keras", "denoiser_final.keras")
        else:
            cand_order = ("denoiser_best.keras", "denoiser_final.keras", "generator_best.keras", "generator_final.keras")
        for cand_name in cand_order:
            cand_p = os.path.join(trainedmodel, cand_name)
            if os.path.exists(cand_p):
                trainedmodel = cand_p
                if "generator" in cand_name:
                    resolvedModelType = "cgan"
                elif "denoiser" in cand_name:
                    resolvedModelType = "diffusion"
                break

    blendMode = pBlendMode or "raised_cosine_peak"

    # Resolve predictionChromosomes from splitFile when omitted
    if not predictionChromosomes:
        if pSplitFile:
            split_candidates = [pSplitFile]
        else:
            split_candidates = [default_sp_paths["split_file"]]
            if eff_species == "human":
                split_candidates.extend(["data/human/splits.txt", "hicgan/data/splits.txt", "data/splits.txt"])
        resolved_split = next((p for p in split_candidates if p and os.path.exists(p)), None)
        if resolved_split is None:
            if pMode in ("predict", "make-matrix"):
                predictionChromosomes = []
            else:
                raise SystemExit(
                    "Aborting. Provide --predictionChromosomes (-pc) or --splitFile (-sf) pointing to splits.txt."
                )
        else:
            splits_map = utils.parseSplitFile(resolved_split)
            split_key = (pSplit or "test").lower()
            if split_key == "all":
                predictionChromosomes = splits_map["train"] + splits_map["val"] + splits_map["test"]
            else:
                predictionChromosomes = splits_map.get(split_key, splits_map["test"])
            log.info("[PREDICT-SPLIT] Loaded %s chromosomes from %s: %s", split_key, resolved_split, predictionChromosomes)

    # Resolve chromSizesPath / dataDir (do NOT fall back to human/250kb defaults when explicit paths or other binSizes are requested)
    if pChromSizesPath is None:
        if pDataDir is not None or pGtDir is not None:
            data_candidates = [pDataDir, pGtDir]
        else:
            data_candidates = [default_sp_paths["data_dir"]]
            if eff_species == "human" and binSize == 250000:
                data_candidates.extend(["data/human/rna_gt", "hicgan/data/rna_gt", "data/chrom_npz_homo_sapiens_GRCh38_250kb_tss_count"])
        pChromSizesPath = next(
            (p for p in data_candidates if p and os.path.exists(p) and (not os.path.isdir(p) or utils.isNpzMatrixSource(p))),
            None,
        )

    # Auto-resolve feature_pack directory when predictionChromosomesFolders is omitted and inputMode is not random2d
    if not predictionChromosomesFolders and pInputMode != "random2d":
        fp_candidates = [default_sp_paths["chromatin_dir"]]
        if eff_species == "human" and binSize == 250000:
            fp_candidates.extend(["data/human/feature_pack", "data/feature_paketi_20261029", "data/feature_pack"])
        resolved_fp = next((p for p in fp_candidates if os.path.exists(p) and featurePack.is_feature_pack_source(p)), None)
        if resolved_fp is not None:
            predictionChromosomesFolders = resolved_fp

    inputMode = pInputMode
    if inputMode is None:
        if not predictionChromosomesFolders or utils.isNpzMatrixSource(predictionChromosomesFolders) or str(predictionChromosomesFolders).endswith(".csv"):
            inputMode = "random2d"
        elif featurePack.is_feature_pack_source(predictionChromosomesFolders):
            inputMode = "feature_pack"
        else:
            inputMode = "bigwig"
    elif inputMode == "bigwig" and featurePack.is_feature_pack_source(predictionChromosomesFolders):
        inputMode = "feature_pack"
    windowMode = pWindowMode or "grid"
    logTransformTarget = bool(pLogTransformTarget)
    featureSet = pFeatureSet
    usePairFeatures = pUsePairFeatures
    includeIndicators = pIncludeIndicators
    excludeFeatures = pExcludeFeatures

    pFlankPadChromosomes = utils.normalizeFlankPadChromosomes(pFlankPadChromosomes)

    # Auto-detect flank padding & feature_pack settings from hicgan_metadata.pkl
    has_cli_flank = (pFlankPadChromosomes is not None) or (pFlankPadMaxBins is not None) or (pFlankPadMinRatio is not None)
    has_meta_flank = False
    if isinstance(meta_obj, dict):
        has_meta_flank = (
            ("flankPadChromosomes" in meta_obj)
            or (meta_obj.get("flankPadMaxBins") is not None)
            or (meta_obj.get("flankPadMinRatio") is not None)
        )
        if not has_cli_flank and has_meta_flank:
            if "flankPadChromosomes" in meta_obj:
                pFlankPadChromosomes = utils.normalizeFlankPadChromosomes(meta_obj.get("flankPadChromosomes"))
            pFlankPadMaxBins = meta_obj.get("flankPadMaxBins")
            pFlankPadMinRatio = meta_obj.get("flankPadMinRatio")
            log.info(
                "[PREDICT-FLANK-PAD] Auto-loaded flank padding config from metadata: "
                "flankPadChromosomes=%s, flankPadMaxBins=%s, flankPadMinRatio=%s",
                str(pFlankPadChromosomes), str(pFlankPadMaxBins), str(pFlankPadMinRatio)
            )
        if featureSet is None and meta_obj.get("featureSet") is not None:
            featureSet = meta_obj.get("featureSet")
        if usePairFeatures is None and meta_obj.get("usePairFeatures") is not None:
            usePairFeatures = bool(meta_obj.get("usePairFeatures"))
        if includeIndicators is None and "includeIndicators" in meta_obj:
            includeIndicators = bool(meta_obj.get("includeIndicators"))
        if excludeFeatures is None and meta_obj.get("excludeFeatures") is not None:
            excludeFeatures = meta_obj.get("excludeFeatures")
        if pTimesteps is None and meta_obj.get("timesteps") is not None:
            pTimesteps = int(meta_obj.get("timesteps"))
        if pSampleSteps is None and meta_obj.get("sampleSteps") is not None:
            pSampleSteps = int(meta_obj.get("sampleSteps"))

    if pPadShortChromosomes is not None:
        padShortChromosomes = bool(pPadShortChromosomes)
    elif isinstance(meta_obj, dict) and "padShortChromosomes" in meta_obj:
        padShortChromosomes = bool(meta_obj["padShortChromosomes"])
    else:
        padShortChromosomes = True

    rawTargetMode = False
    resolvedTimesteps = int(pTimesteps) if pTimesteps is not None else 1000
    resolvedSampleSteps = int(pSampleSteps) if pSampleSteps is not None else 25

    if isinstance(meta_obj, dict):
        rawTargetMode = bool(meta_obj.get("rawTargetMode", False) or (meta_obj.get("targetNorm") == "none"))

    if not has_cli_flank and not has_meta_flank:
        pFlankPadChromosomes = ["all"]
    elif pFlankPadChromosomes is None:
        pFlankPadChromosomes = []
    if featureSet is None:
        featureSet = "representative"
    if includeIndicators is None:
        # Preserve legacy Phase 1/2 checkpoint compatibility when metadata omitted the key
        includeIndicators = bool(isinstance(meta_obj, dict))
    else:
        includeIndicators = bool(includeIndicators)
    excludeFeatures = featurePack.parse_exclude_features(excludeFeatures)
    if usePairFeatures is None:
        usePairFeatures = (inputMode == "feature_pack")
    else:
        usePairFeatures = bool(usePairFeatures) and (inputMode == "feature_pack")

    # Auto-detect target_value_range.json next to trainedModel if not explicitly passed
    if not pTargetValueRange and trainedmodel:
        candidateRange = os.path.join(os.path.dirname(os.path.abspath(trainedmodel)), "target_value_range.json")
        if os.path.exists(candidateRange):
            pTargetValueRange = candidateRange
            log.info("[PREDICT-SCALE] Auto-detected target_value_range.json at %s", candidateRange)
            print(f"[PREDICT-SCALE] Auto-detected target_value_range.json at {candidateRange}", flush=True)

    # Resolve the value range / target normalization config the model was trained against
    targetValueRange = None
    if pTargetValueRange:
        if os.path.exists(str(pTargetValueRange)):
            rangeCfg = utils.loadTargetRangeConfig(pTargetValueRange)
            method_l = str(rangeCfg.get("method", "")).lower()
            if method_l == "none":
                targetValueRange = None
                rawTargetMode = True
                logTransformTarget = False
                msg_sc = "[PREDICT-SCALE] Target normalization disabled (method='none'); predictions stay in raw count space."
            elif method_l == "p99_log10":
                targetValueRange = rangeCfg
                msg_sc = (
                    f"[PREDICT-SCALE] Undoing P99 ln(1+10x) mapping with hi={float(rangeCfg['hi']):.6f}, "
                    f"scale_factor={float(rangeCfg.get('scale_factor', 10.0)):.1f}"
                )
            else:
                lo, hi, log_flag = float(rangeCfg["min"]), float(rangeCfg["max"]), bool(rangeCfg.get("log_transform", False))
                targetValueRange = (lo, hi)
                if log_flag:
                    logTransformTarget = True
                msg_sc = f"[PREDICT-SCALE] Undoing unit-range mapping with [{lo:.4f}, {hi:.4f}] (expm1={logTransformTarget})"
        else:
            try:
                lo, hi = (float(x) for x in str(pTargetValueRange).split(","))
                targetValueRange = (lo, hi)
                msg_sc = f"[PREDICT-SCALE] Undoing unit-range mapping with [{lo:.4f}, {hi:.4f}] (expm1={logTransformTarget})"
            except Exception:
                raise SystemExit(
                    "--targetValueRange must be a path to target_value_range.json "
                    "or \"min,max\"; got {!r}".format(pTargetValueRange))
        log.info(msg_sc)
        print(msg_sc, flush=True)
    elif isinstance(preloaded_vars, dict) and preloaded_vars.get("targetValueRange") is not None:
        targetValueRange = preloaded_vars["targetValueRange"]
        log.info("[PREDICT-SCALE] Restored targetValueRange from phased pickle state: %s", str(targetValueRange))
    scalefactors = True
    clampfactors = False
    scalematrix = True
    maxdist = None
    windowSize = int(windowSize)
    flankingsize = 0 if inputMode == "random2d" else windowSize

    log.info(
        "[PREDICT-SETUP] modelType=%s, inputMode=%s, windowMode=%s, gridStride=%s, windowSize=%d, flankingSize=%d, "
        "featureSet=%s, includeIndicators=%s, excludeFeatures=%s, usePairFeatures=%s, binSize=%d, mode=%s, seed=%d",
        resolvedModelType, inputMode, windowMode, str(pGridStride), windowSize, flankingsize,
        featureSet, str(includeIndicators), str(excludeFeatures), str(usePairFeatures), binSize, pMode, pSeed
    )

    paramDict = locals().copy()
    predictionChunksDir = os.path.join(outputFolder, "prediction_chunks")
    matrixChunksDir = os.path.join(outputFolder, "matrix_chunks")
    npzOutDir = pNpzOutputFolder if pNpzOutputFolder else os.path.join(outputFolder, "npz_matrices")
    os.makedirs(predictionChunksDir, exist_ok=True)
    os.makedirs(matrixChunksDir, exist_ok=True)
    os.makedirs(npzOutDir, exist_ok=True)
        
    chromNameList = sorted([x.lstrip("chr") for x in predictionChromosomes])

    if pMode in ["create-data", "all"]:
        (
            testdataContainerList,
            tfRecordFilenames,
            sampleSizeList,
            nr_factors,
            windowStartsList,
            matrixSizeList,
            originalBinsList,
            flankingSizeList,
            windowCoordsList,
        ) = createDataContainer(
            pChromNameList=chromNameList, 
            pOutputFolder=outputFolder, 
            pChromatinFolder=predictionChromosomesFolders, 
            pBinSize=binSize, 
            scalefactors=scalefactors, 
            clampfactors=clampfactors, 
            scalematrix=scalematrix, 
            windowSize=windowSize, 
            flankingsize=flankingsize, 
            maxdist=maxdist, 
            batchSize=batchSize,
            includedRegions=pIncludeRegions,
            inputMode=inputMode,
            windowMode=windowMode,
            gridStride=pGridStride,
            chromSizesPath=pChromSizesPath,
            randomSeed=pSeed,
            flankPadChromosomes=pFlankPadChromosomes,
            flankPadMaxBins=pFlankPadMaxBins,
            flankPadMinRatio=pFlankPadMinRatio,
            padShortChromosomes=padShortChromosomes,
            featureSet=featureSet,
            usePairFeatures=usePairFeatures,
            includeIndicators=includeIndicators,
            excludeFeatures=excludeFeatures,
        )
        if pMode == "create-data":
            save_vars = {
                "testdataContainerList": testdataContainerList,
                "tfRecordFilenames": tfRecordFilenames,
                "sampleSizeList": sampleSizeList,
                "nr_factors": nr_factors,
                "windowStartsList": windowStartsList,
                "matrixSizeList": matrixSizeList,
                "originalBinsList": originalBinsList,
                "flankingSizeList": flankingSizeList,
                "windowCoordsList": windowCoordsList,
                "chromNameList": [c.chromosome for c in testdataContainerList],
                "windowSize": windowSize,
                "binSize": binSize,
                "gridStride": pGridStride,
                "inputMode": inputMode,
                "windowMode": windowMode,
                "padShortChromosomes": padShortChromosomes,
                "featureSet": featureSet,
                "includeIndicators": includeIndicators,
                "excludeFeatures": excludeFeatures,
                "usePairFeatures": usePairFeatures,
                "modelType": resolvedModelType,
                "targetValueRange": targetValueRange,
                "logTransformTarget": logTransformTarget,
                "blendMode": blendMode,
                "trainedmodel": trainedmodel,
            }

            pickle_path = os.path.join(outputFolder, "prediction_vars.pkl")
            with open(pickle_path, "wb") as fh:
                pickle.dump(save_vars, fh, protocol=pickle.HIGHEST_PROTOCOL)

            log.info("Wrote prediction variables to %s", pickle_path)
            return
    elif pMode == "predict":
        pickle_path = os.path.join(outputFolder, "prediction_vars.pkl")
        if not os.path.exists(pickle_path):
            log.error("Pickle file with prediction variables not found at %s. Please run with --mode create-data first.", pickle_path)
            return
        
        with open(pickle_path, "rb") as fh:
            loaded_vars = pickle.load(fh)

        testdataContainerList = loaded_vars["testdataContainerList"]
        tfRecordFilenames = loaded_vars["tfRecordFilenames"]
        sampleSizeList = loaded_vars["sampleSizeList"]
        nr_factors = loaded_vars["nr_factors"]
        windowStartsList = loaded_vars.get("windowStartsList")
        matrixSizeList = loaded_vars.get("matrixSizeList")
        originalBinsList = loaded_vars.get("originalBinsList", matrixSizeList)
        flankingSizeList = loaded_vars.get("flankingSizeList", [flankingsize] * len(testdataContainerList))
        windowCoordsList = loaded_vars.get("windowCoordsList", [None] * len(testdataContainerList))
        inputMode = loaded_vars.get("inputMode", inputMode)
        windowMode = loaded_vars.get("windowMode", windowMode)
        featureSet = loaded_vars.get("featureSet", featureSet)
        if "includeIndicators" in loaded_vars and pIncludeIndicators is None:
            includeIndicators = bool(loaded_vars["includeIndicators"])
        if "excludeFeatures" in loaded_vars and pExcludeFeatures is None:
            excludeFeatures = featurePack.parse_exclude_features(loaded_vars["excludeFeatures"])
        usePairFeatures = loaded_vars.get("usePairFeatures", usePairFeatures)
        if "modelType" in loaded_vars and pModelType is None:
            resolvedModelType = str(loaded_vars["modelType"]).lower()
        if "windowSize" in loaded_vars and loaded_vars["windowSize"] is not None:
            windowSize = int(loaded_vars["windowSize"])
        if "binSize" in loaded_vars and loaded_vars["binSize"] is not None:
            binSize = int(loaded_vars["binSize"])
        if targetValueRange is None and loaded_vars.get("targetValueRange") is not None:
            targetValueRange = loaded_vars["targetValueRange"]
        if not logTransformTarget and loaded_vars.get("logTransformTarget"):
            logTransformTarget = bool(loaded_vars["logTransformTarget"])
        if pBlendMode is None and loaded_vars.get("blendMode"):
            blendMode = loaded_vars["blendMode"]

    if pMode in ["predict", "all"]:
        use_embedding = (inputMode in ("bigwig", "feature_pack"))
        enforce_symmetry = (windowMode == "diagonal")
        if use_embedding and testdataContainerList and isinstance(testdataContainerList[0].storedFeatures, dict):
            sf_dict = testdataContainerList[0].storedFeatures
            if "factorData" in sf_dict and sf_dict["factorData"].get("shape") is not None:
                stored_shape = sf_dict["factorData"]["shape"]
                if len(stored_shape) >= 2:
                    nr_factors = int(stored_shape[1])
        trained_GAN = hicGAN.create_model(
            model_type=resolvedModelType,
            log_dir=outputFolder,
            number_factors=nr_factors,
            timesteps=resolvedTimesteps,
            sample_steps=resolvedSampleSteps,
            input_size=windowSize,
            scope=pScope,
            use_embedding=use_embedding,
            enforce_symmetry=enforce_symmetry,
            use_pair_features=bool(usePairFeatures) and (inputMode == "feature_pack"),
            raw_target_mode=rawTargetMode,
        )
        if resolvedModelType == "cgan":
            trained_GAN.loadGenerator(trainedModelPath=trainedmodel)
        else:
            trained_GAN.load_denoiser(trainedModelPath=trainedmodel)
        predictionFiles = []
        predictedChroms = []

        rebuildPool = None
        rebuildAsync = []
        isGridMode = (windowMode == "grid")
        useBand = (not isGridMode) and (pIncludeRegions is None) and bool(matrixSizeList)
        bandStarts = []
        if pMode == "all":
            nRebuild = utils.rebuildProcessCount(pRebuildProcesses, windowSize,
                                                 matrixSizeList, len(tfRecordFilenames))
            log.info("Overlapping rebuild with prediction, %d process(es)", nRebuild)
            print("rebuilding alongside prediction with {:d} process(es)".format(nRebuild),
                  flush=True)
            rebuildPool = multiprocessing.get_context("spawn").Pool(processes=nRebuild)

        def _remove_record_files(rec_entry):
            if isinstance(rec_entry, (list, tuple)):
                for rf in rec_entry:
                    if rf and os.path.exists(rf):
                        os.remove(rf)
            elif rec_entry and os.path.exists(rec_entry):
                os.remove(rec_entry)

        for idx, (record, container, nr_samples) in enumerate(
                zip(tfRecordFilenames, testdataContainerList, sampleSizeList)):
            chrom = container.chromosome
            storedFeaturesDict = container.storedFeatures
            actualFlanking = int(flankingSizeList[idx]) if flankingSizeList else flankingsize
            origBins = originalBinsList[idx] if originalBinsList else int(matrixSizeList[idx])
            origBinsScalar = int(origBins[0]) if isinstance(origBins, (tuple, list)) else int(origBins)
            leftPadScalar = int(origBins[1]) if isinstance(origBins, (tuple, list)) and len(origBins) > 1 else 0
            matrixSize = int(matrixSizeList[idx])

            testDs = tf.data.TFRecordDataset(record,
                                                num_parallel_reads=tf.data.experimental.AUTOTUNE,
                                                compression_type=records.TFRECORD_COMPRESSION or "")
            testDs = testDs.map(lambda x: records.parse_function(x, storedFeaturesDict), num_parallel_calls=tf.data.experimental.AUTOTUNE)
            testDs = testDs.batch(batchSize, drop_remainder=False)
            testDs = testDs.prefetch(tf.data.experimental.AUTOTUNE)

            if isGridMode:
                predFile = os.path.join(predictionChunksDir, f"pred_grid_chr{chrom}.npy")
                gridBatches = []
                for batchPred in trained_GAN.predict_stream(test_ds=testDs):
                    gridBatches.append(np.asarray(batchPred, dtype=np.float16))
                if gridBatches:
                    gridStack = np.concatenate(gridBatches, axis=0)
                else:
                    gridStack = np.zeros((0, windowSize, windowSize), dtype=np.float16)
                np.save(predFile, gridStack)
                written = int(gridStack.shape[0])
                del gridBatches, gridStack
                predictionFiles.append(predFile)
                predictedChroms.append(chrom)
                log.info(
                    "[PREDICT-GRID] Predicted %d 2D grid windows for chr%s -> %s (paddedBins=%d, origBins=%d, leftPad=%d)",
                    written, chrom, predFile, matrixSize, origBinsScalar, leftPadScalar
                )
                if rebuildPool is not None:
                    matrixFile = os.path.join(matrixChunksDir, f"matrix_chr{chrom}.npz")
                    job = (
                        predFile,
                        matrixFile,
                        windowSize,
                        matrixSize,
                        windowCoordsList[idx],
                        targetValueRange if isinstance(targetValueRange, dict) else (tuple(targetValueRange) if targetValueRange is not None else None),
                        multiplier,
                        origBins,
                        logTransformTarget,
                        blendMode,
                    )
                    rebuildAsync.append(
                        (chrom, matrixFile, rebuildPool.apply_async(
                            utils.rebuildChromosomeFromGrid, (job,))))
                _remove_record_files(record)
                continue

            if useBand:
                bandFile = os.path.join(predictionChunksDir, f"band_chr{chrom}.npy")
                band, starts = trained_GAN.predict_band(
                    test_ds=testDs,
                    window_size=windowSize,
                    matrix_size=matrixSize,
                    flanking_size=actualFlanking,
                    window_starts=windowStartsList[idx] if windowStartsList else None)
                written = int(starts.size)
                np.save(bandFile, band)
                del band
                predictionFiles.append(bandFile)
                predictedChroms.append(chrom)
                bandStarts.append(starts)
                log.info(
                    "[PREDICT-BAND] Summed %d windows for chr%s into %s (flanking=%d, paddedBins=%d, origBins=%d, leftPad=%d)",
                    written, chrom, bandFile, actualFlanking, matrixSize, origBinsScalar, leftPadScalar
                )

                if rebuildPool is not None:
                    matrixFile = os.path.join(matrixChunksDir, f"matrix_chr{chrom}.npz")
                    job = (
                        bandFile,
                        matrixFile,
                        windowSize,
                        matrixSize,
                        starts,
                        targetValueRange if isinstance(targetValueRange, dict) else (tuple(targetValueRange) if targetValueRange is not None else None),
                        multiplier,
                        origBins,
                        logTransformTarget,
                    )
                    rebuildAsync.append(
                        (chrom, matrixFile, rebuildPool.apply_async(
                            utils.rebuildChromosomeFromBand, (job,))))
                _remove_record_files(record)
                continue

            triu_r, triu_c = np.triu_indices(windowSize)
            log.debug("Streaming predictions and extracting triangles...")
            predFile = os.path.join(predictionChunksDir, f"pred_chr{chrom}.npy")

            rawFile = predFile + ".raw"
            written = 0
            with open(rawFile, "wb") as rawHandle:
                for tri in trained_GAN.predict_stream_triu(test_ds=testDs,
                                                           window_size=windowSize):
                    rawHandle.write(np.ascontiguousarray(tri).tobytes())
                    written += tri.shape[0]
                    del tri
            if written == 0:
                log.warning("No predictions produced for chr%s", chrom)
            shape = (written, int(triu_r.size))
            with open(predFile, "wb") as npyHandle:
                np.lib.format.write_array_header_2_0(
                    npyHandle, {"descr": np.lib.format.dtype_to_descr(np.dtype(np.float16)),
                                "fortran_order": False, "shape": shape})
                with open(rawFile, "rb") as rawHandle:
                    while True:
                        block = rawHandle.read(64 * 1024 * 1024)
                        if not block:
                            break
                        npyHandle.write(block)
            os.remove(rawFile)

            predictionFiles.append(predFile)
            predictedChroms.append(chrom)
            log.info("Wrote %d predictions for chr%s to %s", written, chrom, predFile)

            if rebuildPool is not None:
                matrixFile = os.path.join(matrixChunksDir, f"matrix_chr{chrom}.npz")
                job = (
                    predFile,
                    matrixFile,
                    windowSize,
                    actualFlanking,
                    pSaveMemory,
                    windowStartsList[idx] if windowStartsList else None,
                    matrixSize,
                    targetValueRange if isinstance(targetValueRange, dict) else (tuple(targetValueRange) if targetValueRange is not None else None),
                    multiplier,
                    origBins,
                    logTransformTarget,
                )
                rebuildAsync.append(
                    (chrom, matrixFile, rebuildPool.apply_async(
                        utils.rebuildChromosomeToFile, (job,))))

            _remove_record_files(record)
        log.debug("Prediction on all chromosomes completed.")
        if rebuildPool is not None and not rebuildAsync:
            rebuildPool.terminate()
            rebuildPool.join()
            rebuildPool = None
        chromNameList = predictedChroms

        log.info("Cleaning up temporary files...")
        for tfrecordfile in tfRecordFilenames:
            _remove_record_files(tfrecordfile)

        chunkFormat = "grid" if isGridMode else ("band" if useBand else "windows")
        save_vars = {
            "predictionFiles": predictionFiles,
            "chromNameList": chromNameList,
            "windowSize": windowSize,
            "binSize": binSize,
            "windowStartsList": windowStartsList,
            "matrixSizeList": matrixSizeList,
            "originalBinsList": originalBinsList,
            "flankingSizeList": flankingSizeList,
            "windowCoordsList": windowCoordsList,
            "chunkFormat": chunkFormat,
            "bandStarts": bandStarts if useBand else None,
            "inputMode": inputMode,
            "windowMode": windowMode,
            "padShortChromosomes": padShortChromosomes,
            "flankPadChromosomes": pFlankPadChromosomes,
            "flankPadMaxBins": pFlankPadMaxBins,
            "flankPadMinRatio": pFlankPadMinRatio,
            "featureSet": featureSet,
            "includeIndicators": includeIndicators,
            "excludeFeatures": excludeFeatures,
            "usePairFeatures": usePairFeatures,
            "modelType": resolvedModelType,
            "targetValueRange": targetValueRange,
            "rawTargetMode": rawTargetMode,
            "logTransformTarget": logTransformTarget,
            "blendMode": blendMode,
            "trainedmodel": trainedmodel,
        }

        pickle_path = os.path.join(outputFolder, "predictions.pkl")
        with open(pickle_path, "wb") as fh:
            pickle.dump(save_vars, fh, protocol=pickle.HIGHEST_PROTOCOL)
        log.info("Wrote predictions to %s", pickle_path)

        if pMode == "predict":
            return
    if pMode == "make-matrix":
        pickle_path = os.path.join(outputFolder, "predictions.pkl")
        if not os.path.exists(pickle_path):
            log.error("Pickle file with predictions not found at %s. Please run with --mode predict first.", pickle_path)
            return
        
        with open(pickle_path, "rb") as fh:
            loaded_vars = pickle.load(fh)

        predictionFiles = loaded_vars.get("predictionFiles")
        chromNameList = loaded_vars["chromNameList"]
        windowStartsList = loaded_vars.get("windowStartsList")
        matrixSizeList = loaded_vars.get("matrixSizeList")
        originalBinsList = loaded_vars.get("originalBinsList", matrixSizeList)
        flankingSizeList = loaded_vars.get("flankingSizeList")
        windowCoordsList = loaded_vars.get("windowCoordsList")
        chunkFormat = loaded_vars.get("chunkFormat", "windows")
        bandStarts = loaded_vars.get("bandStarts")
        if "windowSize" in loaded_vars and loaded_vars["windowSize"] is not None:
            windowSize = int(loaded_vars["windowSize"])
        if "binSize" in loaded_vars and loaded_vars["binSize"] is not None and pBinSize is None:
            binSize = int(loaded_vars["binSize"])
        if targetValueRange is None and loaded_vars.get("targetValueRange") is not None:
            targetValueRange = loaded_vars["targetValueRange"]
        if not logTransformTarget and loaded_vars.get("logTransformTarget"):
            logTransformTarget = bool(loaded_vars["logTransformTarget"])
        if pBlendMode is None and loaded_vars.get("blendMode"):
            blendMode = loaded_vars["blendMode"]

        if predictionFiles is None and "predList" in loaded_vars:
            predictionFiles = []
            for chrom, predArray in zip(chromNameList, loaded_vars["predList"]):
                predFile = os.path.join(predictionChunksDir, f"pred_chr{chrom}.npy")
                np.save(predFile, np.asarray(predArray, dtype=np.float16), allow_pickle=False)
                predictionFiles.append(predFile)
            log.info("Converted legacy in-memory predictions to disk-backed chunks in %s", predictionChunksDir)

    if pMode in ["make-matrix", "all"]:
        if pMode == "all" and rebuildAsync:
            matrixFiles = []
            for chrom, matrixFile, result in rebuildAsync:
                writtenFile, nnz = result.get()
                matrixFiles.append(writtenFile)
                print("  chr{:<3s} rebuilt, {:,d} stored pixels".format(str(chrom), nnz),
                      flush=True)
            rebuildPool.close()
            rebuildPool.join()

            log.info("[NPZ-EXPORT] Writing per-chromosome .npz files and chrom_index.csv to %s...", npzOutDir)
            utils.writeNpzDataset(
                pMatrixList=matrixFiles,
                pChromosomeList=chromNameList,
                pOutputDir=npzOutDir
            )

            matrixname = os.path.join(outputFolder, pMatrixOutputName)
            log.info("Writing predicted matrix to disk on %s..." % matrixname)
            utils.writeCooler(pMatrixList=matrixFiles,
                              pBinSizeInt=binSize,
                              pOutfile=matrixname,
                              pChromosomeList=chromNameList)

            parameterFile = os.path.join(outputFolder, pParameterOutputFile)
            with open(parameterFile, "w") as csvfile:
                dictWriter = csv.DictWriter(csvfile, fieldnames=sorted(list(paramDict.keys())))
                dictWriter.writeheader()
                dictWriter.writerow(paramDict)
            if pRunEval:
                _run_unified_eval(
                    npzOutDir,
                    outputFolder,
                    chromNameList,
                    binSize,
                    pGtDir,
                    pDataDir,
                    pChromSizesPath,
                    chromatin_dir=predictionChromosomesFolders,
                    feature_set=featureSet,
                    use_pair_features=bool(usePairFeatures),
                    include_indicators=bool(includeIndicators),
                    exclude_features=excludeFeatures,
                )
            return

        if pMode == "all":
            if "predictionFiles" not in locals():
                predictionFiles = []
                for chrom in chromNameList:
                    predFile = os.path.join(predictionChunksDir, f"pred_chr{chrom}.npy")
                    if os.path.exists(predFile):
                        predictionFiles.append(predFile)

        if not predictionFiles:
            log.error("No prediction chunk files found in %s", predictionChunksDir)
            return

        if not windowStartsList:
            windowStartsList = [None] * len(chromNameList)
        if not matrixSizeList:
            matrixSizeList = [None] * len(chromNameList)
        if not locals().get("originalBinsList"):
            originalBinsList = matrixSizeList
        if not locals().get("flankingSizeList"):
            flankingSizeList = [flankingsize] * len(chromNameList)
        if not locals().get("windowCoordsList"):
            windowCoordsList = [None] * len(chromNameList)

        fmt = locals().get("chunkFormat", "band" if locals().get("useBand") else "windows")
        if fmt == "grid":
            worker = utils.rebuildChromosomeFromGrid
        elif fmt == "band":
            worker = utils.rebuildChromosomeFromBand
        else:
            worker = utils.rebuildChromosomeToFile

        jobs = []
        for i, (chrom, predFile, windowStarts, matrixSize) in enumerate(zip(
                chromNameList, predictionFiles, windowStartsList, matrixSizeList)):
            matrixFile = os.path.join(matrixChunksDir, f"matrix_chr{chrom}.npz")
            origBins = originalBinsList[i] if originalBinsList else matrixSize
            actualFlanking = flankingSizeList[i] if flankingSizeList else flankingsize
            if fmt == "grid":
                jobs.append((
                    predFile,
                    matrixFile,
                    windowSize,
                    matrixSize,
                    windowCoordsList[i],
                    targetValueRange if isinstance(targetValueRange, dict) else (tuple(targetValueRange) if targetValueRange is not None else None),
                    multiplier,
                    origBins,
                    logTransformTarget,
                    blendMode,
                ))
            elif fmt == "band":
                starts = bandStarts[i] if bandStarts else None
                if starts is None:
                    raise ValueError(
                        "chr{:s} was summed into a band but its window starts are "
                        "missing from predictions.pkl".format(str(chrom)))
                jobs.append((
                    predFile,
                    matrixFile,
                    windowSize,
                    matrixSize,
                    starts,
                    targetValueRange if isinstance(targetValueRange, dict) else (tuple(targetValueRange) if targetValueRange is not None else None),
                    multiplier,
                    origBins,
                    logTransformTarget,
                ))
            else:
                jobs.append((
                    predFile,
                    matrixFile,
                    windowSize,
                    actualFlanking,
                    pSaveMemory,
                    windowStarts,
                    matrixSize,
                    targetValueRange if isinstance(targetValueRange, dict) else (tuple(targetValueRange) if targetValueRange is not None else None),
                    multiplier,
                    origBins,
                    logTransformTarget,
                ))

        nProcesses = utils.rebuildProcessCount(pRebuildProcesses, windowSize,
                                               matrixSizeList, len(jobs))
        log.info("Rebuilding %d chromosomes with %d process(es)", len(jobs), nProcesses)
        print("rebuilding {:d} chromosomes with {:d} process(es)".format(
            len(jobs), nProcesses), flush=True)
        matrixFiles = []
        if nProcesses > 1:
            ctx = multiprocessing.get_context("spawn")
            with ctx.Pool(processes=nProcesses) as pool:
                for chrom, (matrixFile, nnz) in zip(
                        chromNameList, pool.imap(worker, jobs)):
                    matrixFiles.append(matrixFile)
                    print("  chr{:<3s} rebuilt, {:,d} stored pixels".format(str(chrom), nnz),
                          flush=True)
        else:
            for chrom, job in zip(chromNameList, jobs):
                matrixFile, nnz = worker(job)
                matrixFiles.append(matrixFile)
                print("  chr{:<3s} rebuilt, {:,d} stored pixels".format(str(chrom), nnz),
                      flush=True)

        log.info("[NPZ-EXPORT] Writing per-chromosome .npz files and chrom_index.csv to %s...", npzOutDir)
        utils.writeNpzDataset(
            pMatrixList=matrixFiles,
            pChromosomeList=chromNameList,
            pOutputDir=npzOutDir
        )

        matrixname = os.path.join(outputFolder, pMatrixOutputName)
        log.info("Writing predicted matrix to disk on %s..." % matrixname)   

        utils.writeCooler(pMatrixList=matrixFiles, 
                      pBinSizeInt=binSize, 
                      pOutfile=matrixname, 
                      pChromosomeList=chromNameList)

        parameterFile = os.path.join(outputFolder, pParameterOutputFile) 
        with open(parameterFile, "w") as csvfile:
            dictWriter = csv.DictWriter(csvfile, fieldnames=sorted(list(paramDict.keys())))
            dictWriter.writeheader()
            dictWriter.writerow(paramDict)

        if pRunEval:
            _run_unified_eval(
                npzOutDir,
                outputFolder,
                chromNameList,
                binSize,
                pGtDir,
                pDataDir,
                pChromSizesPath,
                chromatin_dir=predictionChromosomesFolders,
                feature_set=featureSet,
                use_pair_features=bool(usePairFeatures),
                include_indicators=bool(includeIndicators),
                exclude_features=excludeFeatures,
            )


def _run_unified_eval(
    npzOutDir,
    outputFolder,
    chromNameList,
    binSize,
    pGtDir,
    pDataDir,
    pChromSizesPath,
    chromatin_dir=None,
    feature_set="representative",
    use_pair_features=True,
    include_indicators=False,
    exclude_features=None,
):
    if pGtDir is not None or pDataDir is not None:
        gt_candidates = [pGtDir, pDataDir]
    else:
        default_gt = utils.resolveDefaultSpeciesPaths("human", binSize)["data_dir"]
        gt_candidates = [pChromSizesPath, default_gt]
        if binSize == 250000:
            gt_candidates.extend(["data/human/rna_gt", "hicgan/data/rna_gt", "data/chrom_npz_homo_sapiens_GRCh38_250kb_tss_count"])
    resolved_gt = next((p for p in gt_candidates if p and os.path.exists(p) and utils.isNpzMatrixSource(p)), None)
    if resolved_gt is None:
        log.warning("[EVAL] Ground-truth .npz directory not found; skipping --runEval.")
        return
    eval_out_dir = os.path.join(outputFolder, "evaluation")
    log.info("[EVAL] Running unified referee evaluation against %s -> %s", resolved_gt, eval_out_dir)
    print(f"[EVAL] Running unified referee evaluation against {resolved_gt} -> {eval_out_dir}", flush=True)
    df_scorecard, _ = evaluation.evaluate_predictions_dir(
        pred_npz_dir=npzOutDir,
        gt_npz_dir=resolved_gt,
        chroms=chromNameList,
        eval_out_dir=eval_out_dir,
        bin_size=binSize,
        run_name=os.path.basename(os.path.normpath(outputFolder)) or "rna-benchmark-4way",
        make_plots=True,
        chromatin_dir=chromatin_dir,
        feature_set=feature_set,
        use_pair_features=use_pair_features,
        include_indicators=include_indicators,
        exclude_features=exclude_features,
    )
    if not df_scorecard.empty:
        print("\n=== UNIFIED EVALUATION SCORECARD ===", flush=True)
        print(df_scorecard.to_string(index=False), flush=True)


def main(args=None):
    args = parse_arguments().parse_args(args)

    if args.mode == "all" or args.mode == "predict":
        physical_gpus = tf.config.list_physical_devices('GPU')

        if physical_gpus:
            try:
                index = args.whichGPU - 1
                if index < 0 or index >= len(physical_gpus):
                    raise ValueError(f"Invalid GPU index: {index}. Available: {len(physical_gpus)}")

                tf.config.set_visible_devices(physical_gpus[index], 'GPU')
                tf.config.experimental.set_memory_growth(physical_gpus[index], True)

                log.info(f"Physically selected GPU: {physical_gpus[index].name}")
                log.info("Other GPUs are now invisible to TensorFlow.")

            except Exception as e:
                print("Error setting up GPU: {}".format(e))
        else:
            log.info("No GPUs found. Running on CPU.")
        
    prediction(pTrainedModel=args.trainedModel,
        pPredictionChromosomesFolders=args.predictionChromosomesFolders,
        pPredictionChromosomes=args.predictionChromosomes,
        pOutputFolder=args.outputFolder,
        pMultiplier=args.multiplier,
        pBinSize=args.binSize,
        pBatchSize=args.batchSize,
        pWindowSize=args.windowSize,
        pMatrixOutputName=args.matrixOutputName,
        pParameterOutputFile=args.parameterOutputFile,
        pSaveMemory=args.saveMemory,
        pNumberOfBatches=args.numberOfBatches,
        pScope=None, 
        pMode=args.mode,
        pIncludeRegions=args.includeRegions,
        pTargetValueRange=args.targetValueRange,
        pRebuildProcesses=args.rebuildProcesses,
        pInputMode=args.inputMode,
        pWindowMode=args.windowMode,
        pGridStride=args.gridStride,
        pChromSizesPath=args.chromSizesPath,
        pSeed=args.seed,
        pLogTransformTarget=args.logTransformTarget,
        pNpzOutputFolder=args.npzOutputFolder,
        pFlankPadChromosomes=args.flankPadChromosomes,
        pFlankPadMaxBins=args.flankPadMaxBins,
        pFlankPadMinRatio=args.flankPadMinRatio,
        pPadShortChromosomes=args.padShortChromosomes,
        pFeatureSet=args.featureSet,
        pUsePairFeatures=args.usePairFeatures,
        pDataDir=args.dataDir,
        pSplitFile=args.splitFile,
        pSplit=args.split,
        pBlendMode=args.blendMode,
        pRunEval=args.runEval,
        pGtDir=args.gtDir,
        pTimesteps=args.timesteps,
        pSampleSteps=args.sampleSteps,
        pModelType=args.modelType,
        pIncludeIndicators=args.includeIndicators,
        pExcludeFeatures=args.excludeFeatures)


if __name__ == "__main__":
    main()
