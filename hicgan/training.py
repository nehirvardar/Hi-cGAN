import csv
import os
import numpy as np
import tensorflow as tf
import concurrent.futures
import argparse
from datetime import datetime
try:
    import cooler
except ImportError:
    cooler = None
try:
    import h5py
except ImportError:
    h5py = None

from .lib import hicGAN
from .lib import dataContainer
from .lib import records
from .lib import utils
from .lib import featurePack

from hicgan._version import __version__

import logging
import pickle
log = logging.getLogger(__name__)


CGAN_LOSS_PRESETS = {
    "current": {
        "lossWeightPixel": 100.0,
        "lossTypePixel": "L1",
        "foregroundLossWeight": 10.0,
        "underpredBoost": 1.5,
        "bgL1Weight": 0.0,
    },
    "paper": {
        "lossWeightPixel": 100.0,
        "lossTypePixel": "L1",
        "foregroundLossWeight": 0.0,
        "underpredBoost": 1.0,
        "bgL1Weight": 0.0,
    },
    "balanced": {
        "lossWeightPixel": 100.0,
        "lossTypePixel": "L1",
        "foregroundLossWeight": 2.5,
        "underpredBoost": 1.0,
        "bgL1Weight": 0.5,
    },
}

DIFFUSION_LOSS_PRESETS = {
    "current": {
        "lossWeightPixel": 1.0,
        "foregroundLossWeight": 15.0,
        "peakLossWeight": 10.0,
        "x0LossWeight": 1.0,
        "bgL1Weight": 0.5,
        "leakyClipSlope": 0.25,
    },
    "paper": {
        "lossWeightPixel": 1.0,
        "foregroundLossWeight": 0.0,
        "peakLossWeight": 0.0,
        "x0LossWeight": 0.0,
        "bgL1Weight": 0.0,
        "leakyClipSlope": 0.25,
    },
    "balanced": {
        "lossWeightPixel": 1.0,
        "foregroundLossWeight": 3.0,
        "peakLossWeight": 2.0,
        "x0LossWeight": 0.5,
        "bgL1Weight": 1.0,
        "leakyClipSlope": 0.25,
    },
}


def resolve_loss_mode_params(args):
    """Resolve effective cGAN or Diffusion loss weights from --lossMode and any explicit CLI overrides."""
    model_type = str(getattr(args, "modelType", "diffusion") or "diffusion").strip().lower()
    mode = getattr(args, "lossMode", None) or "current"
    if model_type in ("cgan", "gan", "pix2pix"):
        preset = CGAN_LOSS_PRESETS[mode]
        return {
            "lossMode": mode,
            "lossWeightPixel": float(preset["lossWeightPixel"] if args.lossWeightPixel is None else args.lossWeightPixel),
            "lossTypePixel": str(preset["lossTypePixel"] if getattr(args, "lossTypePixel", None) is None else args.lossTypePixel),
            "foregroundLossWeight": float(preset["foregroundLossWeight"] if args.foregroundLossWeight is None else args.foregroundLossWeight),
            "underpredBoost": float(preset["underpredBoost"] if getattr(args, "underpredBoost", None) is None else args.underpredBoost),
            "bgL1Weight": float(preset["bgL1Weight"] if args.bgL1Weight is None else args.bgL1Weight),
        }
    preset = DIFFUSION_LOSS_PRESETS[mode]
    return {
        "lossMode": mode,
        "lossWeightPixel": float(preset["lossWeightPixel"] if args.lossWeightPixel is None else args.lossWeightPixel),
        "foregroundLossWeight": float(preset["foregroundLossWeight"] if args.foregroundLossWeight is None else args.foregroundLossWeight),
        "peakLossWeight": float(preset["peakLossWeight"] if args.peakLossWeight is None else args.peakLossWeight),
        "x0LossWeight": float(preset["x0LossWeight"] if args.x0LossWeight is None else args.x0LossWeight),
        "bgL1Weight": float(preset["bgL1Weight"] if args.bgL1Weight is None else args.bgL1Weight),
        "leakyClipSlope": float(preset["leakyClipSlope"] if args.leakyClipSlope is None else args.leakyClipSlope),
    }


def parse_arguments(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelType", "-mt", required=False,
                        type=str, choices=["cgan", "diffusion"], default="diffusion",
                        help="Model family to train: 'cgan' (Phase 1 Pix2Pix cGAN) or 'diffusion' (Phase 2 Conditional DDPM/DDIM, default).")
    parser.add_argument("--species", required=False,
                        type=str, default=None,
                        help="Optional species tag recorded into hicgan_metadata.pkl (e.g. 'human' or 'mouse').")
    parser.add_argument("--dataDir", "-d", required=False,
                        default=None, type=str,
                        help="Directory containing per-chromosome .npz target matrices (e.g. hicgan/data/rna_gt). "
                             "Used when --trainingMatrices / --validationMatrices are omitted.")
    parser.add_argument("--splitFile", "-sf", required=False,
                        default=None, type=str,
                        help="Path to splits.txt defining train/val/test chromosomes (e.g. hicgan/data/splits.txt). "
                             "Used when --trainingChromosomes / --validationChromosomes are omitted.")
    parser.add_argument("--trainingMatrices", "-tm", required=False,
                        default=None, type=str, nargs='+',
                        help="Target matrices for training (.cool files, .npz files, or folders of per-chromosome .npz files).")
    parser.add_argument("--trainingChromosomes", "-tchroms", required=False,
                        default=None, type=str, nargs='+',
                        help="Train chromosomes. Must be present in all train matrices.")
    parser.add_argument("--trainingChromatinFolders", "-tcp", required=False,
                        default=None, type=str, nargs='+',
                        help="Path where chromatin factors for training reside (feature_pack or bigwig files). Optional in 'random2d' inputMode.")
    parser.add_argument("--validationMatrices", "-vm", required=False,
                        default=None, type=str, nargs='+',
                        help="Target matrices for validation (.cool files, .npz files, or folders of per-chromosome .npz files).")
    parser.add_argument("--validationChromosomes", "-vchroms", required=False,
                        default=None, type=str, nargs='+',
                        help="Validation chromosomes. Must be present in all validation matrices.")
    parser.add_argument("--validationChromatinFolders", "-vcp", required=False,
                        default=None, type=str, nargs='+',
                        help="Path where chromatin factors for validation reside (feature_pack or bigwig files). Optional in 'random2d' inputMode.")
    parser.add_argument("--inputMode", "-im", required=False,
                        type=str, choices=["bigwig", "feature_pack", "random2d"], default=None,
                        help="Input feature mode: 'bigwig' (1D chromatin BigWig tracks + cnn_embedding), "
                             "'feature_pack' (bin_features.tsv.gz/.xlsx + optional 2D pair_features from feature_pack), or "
                             "'random2d' (direct 2D symmetric random matrix input, bypassing cnn_embedding). "
                             "Auto-detected from -tcp when omitted.")
    parser.add_argument("--featureSet", "-fset", required=False,
                        type=str, default="representative",
                        help="Feature subset preset or comma-separated sheet/column names when --inputMode is 'feature_pack': "
                             "'core_shared' (cross-species Tier 1-2 core excluding HeLa/m6A/total_rna_seq), "
                             "'representative' (default), 'direct', 'tier1_2', 'gm12878', 'hela', 'all', or comma-separated column/sheet names.")
    parser.add_argument("--includeIndicators", dest="includeIndicators",
                        action="store_true", default=False,
                        help="Include binary missingness/presence indicator channels in feature_pack mode (default: False).")
    parser.add_argument("--noIndicators", dest="includeIndicators",
                        action="store_false",
                        help="Exclude binary indicator channels in feature_pack mode (default).")
    parser.add_argument("--excludeFeatures", required=False,
                        type=str, default=None,
                        help="Comma-separated feature column or sheet names to exclude from the selected --featureSet.")
    parser.add_argument("--usePairFeatures", "-upf", dest="usePairFeatures",
                        action="store_true", default=True,
                        help="Include 2D kmer7_revcomp_cosine from pair_features when --inputMode is 'feature_pack' (default: True).")
    parser.add_argument("--noPairFeatures", "-npf", dest="usePairFeatures",
                        action="store_false",
                        help="Disable 2D pair_features channel when --inputMode is 'feature_pack' (1D bin_features only).")
    parser.add_argument("--windowMode", "-wm", required=False,
                        type=str, choices=["diagonal", "grid"], default="grid",
                        help="Windowing mode: 'diagonal' (sliding windows along main diagonal [i:i+W, i:i+W]) or "
                             "'grid' (default, 2D grid over upper triangle [i:i+W, j:j+W] with i <= j to cover off-diagonal contacts).")
    parser.add_argument("--gridStride", "-gs", required=False,
                        type=int, default=16,
                        help="Stride in bins for 'grid' windowMode (default: 16).")
    parser.add_argument("--binSize", "-b", required=False,
                        type=utils.parseBinSize, default=250000,
                        help="Bin size in bp or shorthand like 50kb/100kb/250kb (default: 250000).")
    parser.add_argument("--targetNorm", "-tn", required=False,
                        type=str, choices=["p99_log10", "minmax_log1p", "unit_range", "none"],
                        default="p99_log10",
                        help="Target matrix normalization scheme: 'p99_log10' (default, global P99 clipped ln(1+10x) computed on training chromosomes only), "
                             "'minmax_log1p' (min-max of log1p(x)), 'unit_range' (min-max of raw x), or 'none'.")
    parser.add_argument("--logpNorm", dest="logpNorm",
                        action="store_true", default=None,
                        help="Enable logp (p99_log10: ln(1+10x)/P99) target normalization (default: enabled).")
    parser.add_argument("--noLogpNorm", "-nlpn", dest="logpNorm",
                        action="store_false",
                        help="Disable logp target normalization and keep target matrices as raw unnormalized counts (sets targetNorm='none').")
    parser.add_argument("--logTransformTarget", "-ltt", required=False,
                        action="store_true", default=False,
                        help="Apply log1p(x) transform to target matrices before [0, 1] scaling (inverted via expm1 in hicPredict).")
    parser.add_argument("--flankPadChromosomes", "-fpc", required=False,
                        type=str, nargs='+', default=None,
                        help="Chromosome names (e.g. 21 22, 'all', or 'none' to disable) to pad with +flankingSize zero bins at both start and end "
                             "so that target windows cover the entire [0..n_bins) chromosome range (default: 'all' unless maxBins/minRatio given).")
    parser.add_argument("--flankPadMaxBins", "-fpmb", required=False,
                        type=int, default=None,
                        help="Automatically apply start/end flank padding (+flankingSize at both ends) to any chromosome with "
                             "n_bins < flankPadMaxBins (e.g. 250).")
    parser.add_argument("--flankPadMinRatio", "-fpmr", required=False,
                        type=float, default=None,
                        help="Automatically apply start/end flank padding (+flankingSize at both ends) to any chromosome whose "
                             "unpadded predictable bin ratio (n_bins - 2*flankingSize)/n_bins is below this threshold "
                             "(accepts [0, 1] fraction like 0.5 or percentage like 50).")
    parser.add_argument("--padShortChromosomes", "-psc", dest="padShortChromosomes",
                        action="store_true", default=True,
                        help="Tail-pad short chromosomes with fewer than windowSize + 2*flankingSize bins (default: True).")
    parser.add_argument("--noPadShortChromosomes", "-npsc", dest="padShortChromosomes",
                        action="store_false",
                        help="Disable tail zero-padding for short chromosomes.")
    parser.add_argument("--filterEmptyWindows", "-few", dest="filterEmptyWindows",
                        action="store_true", default=True,
                        help="Enable the 2D Integral Image (SAT) active window filter removing empty off-diagonal windows during training (default: True).")
    parser.add_argument("--noFilterEmptyWindows", "-nfew", dest="filterEmptyWindows",
                        action="store_false",
                        help="Disable the 2D Integral Image (SAT) active window filter that removes empty off-diagonal windows during training.")
    parser.add_argument("--windowSize", "-ws", required=False,
                        type=int, default=64, choices=[64, 128, 256, 512, 768, 1024],
                        help="window size for submatrices (default: 64).")
    parser.add_argument("--outputFolder", "-o", required=True,
                        type=str,
                        help="Folder where trained model and diverse outputs will be stored.")
    parser.add_argument("--epochs", "-ep", required=False,
                        type=int, default=50,
                        help="Number of epochs for training (default: 50).")
    parser.add_argument("--earlyStoppingPatience", "--earlyStop", "-es", dest="earlyStoppingPatience",
                        required=False, type=int, default=10,
                        help="EarlyStopping patience on deterministic validation diffusion loss (default: 10; set 0 to disable).")
    parser.add_argument("--dropout", "-drop", required=False,
                        type=float, default=0.0,
                        help="U-Net upsampling dropout rate in Diffusion Denoiser (default: 0.0 for Phase 1 parity).")
    parser.add_argument("--timesteps", "-T", required=False,
                        type=int, default=1000,
                        help="Number of DDPM diffusion timesteps (default: 1000).")
    parser.add_argument("--sampleSteps", "-ss", required=False,
                        type=int, default=25,
                        help="Number of deterministic DDIM sampling steps used during inference (default: 25).")
    parser.add_argument("--batchSize", "-bs", required=False,
                        type=int, default=32,
                        help="Batch size for training.")
    parser.add_argument("--lossMode", "-lm", required=False,
                        type=str, choices=["current", "paper", "balanced"],
                        default="current",
                        help="Loss preset for Diffusion: 'current' (weighted eps + leaky x0 + 0.5 bg_l1), "
                             "'paper' (standard unweighted DDPM epsilon MSE), or "
                             "'balanced' (softened fg=3, peak=2, x0=0.5, stronger bg_l1=1.0).")
    parser.add_argument("--lossWeightPixel", "-lwp", required=False,
                        type=float,
                        default=None,
                        help="Loss weight for weighted epsilon/noise prediction MSE in Diffusion loss (defaults to --lossMode preset).")
    parser.add_argument("--foregroundLossWeight", "-flw", required=False,
                        type=float,
                        default=None,
                        help="Extra epsilon-noise loss multiplier for non-zero foreground targets (x0 > 0) (defaults to --lossMode preset).")
    parser.add_argument("--peakLossWeight", "-plw", required=False,
                        type=float,
                        default=None,
                        help="Additional intensity-proportional epsilon-noise loss multiplier scaled by x0 (defaults to --lossMode preset).")
    parser.add_argument("--x0LossWeight", "-xlw", required=False,
                        type=float,
                        default=None,
                        help="Loss weight for alpha_bar_t-weighted leaky-clipped x0 reconstruction MSE loss (defaults to --lossMode preset).")
    parser.add_argument("--bgL1Weight", "-bglw", required=False,
                        type=float,
                        default=None,
                        help="Loss weight for silent background L1 penalty on (x0 == 0) pixels (defaults to --lossMode preset).")
    parser.add_argument("--leakyClipSlope", "-lcs", required=False,
                        type=float,
                        default=None,
                        help="Leaky clip slope outside [0, 1] for x0 reconstruction stabilization (defaults to --lossMode preset).")
    parser.add_argument("--learningRate", "--learningRateGenerator", "-lr", "-lrg",
                        dest="learningRate",
                        required=False,
                        type=float,
                        default=2e-5,
                        help="Learning rate for Adam optimizer of Generator / Diffusion Denoiser (default: 2e-5).")
    parser.add_argument("--learningRateDiscriminator", "-lrd", required=False,
                        type=float,
                        default=1e-6,
                        help="Learning rate for cGAN Discriminator Adam optimizer (default: 1e-6).")
    parser.add_argument("--lossWeightDiscriminator", "-lwd", required=False,
                        type=float,
                        default=0.5,
                        help="Loss weight for cGAN Discriminator (default: 0.5).")
    parser.add_argument("--lossWeightAdversarial", "-lwa", required=False,
                        type=float,
                        default=1.0,
                        help="Adversarial loss weight in cGAN Generator (default: 1.0).")
    parser.add_argument("--lossWeightTV", "-lwtv", required=False,
                        type=float,
                        default=1e-10,
                        help="Total variation loss weight in cGAN Generator (default: 1e-10).")
    parser.add_argument("--lossTypePixel", "-ltp", required=False,
                        type=str, choices=["L1", "L2"],
                        default=None,
                        help="Pixel reconstruction loss type in cGAN (defaults to --lossMode preset: L1).")
    parser.add_argument("--underpredBoost", "-upb", required=False,
                        type=float,
                        default=None,
                        help="Under-prediction multiplier for active contacts in cGAN loss (defaults to --lossMode preset).")
    parser.add_argument("--beta1", "-b1", required=False,
                        type=float,
                        default=0.5,
                        help="Beta1 parameter for Adam optimizer.")
    parser.add_argument("--flipSamples", "-fs", dest="flipSamples", required=False,
                        action='store_true', default=False,
                        help="Flip training matrices and chromatin features (data augmentation).")
    parser.add_argument("--noFlipSamples", "-nfs", dest="flipSamples", required=False,
                        action='store_false',
                        help="Disable flip augmentation on training samples (default).")
    parser.add_argument("--scaleFeatures", "-sftr", dest="noScaleNorm", required=False,
                        action='store_true', default=True,
                        help="Scale chromatin features to [0, 1] range (default: enabled).")
    parser.add_argument("--noScaleNorm", "-nsn", dest="noScaleNorm", required=False,
                        action='store_false',
                        help="Do not scale normalization of chromatin features to 0-1 range.")
    parser.add_argument("--scaleTargetToUnitRange", "-stur", required=False,
                        action="store_true",
                        help="Map the target matrices onto [0, 1] using the value range "
                             "MEASURED from the training targets themselves, and write that "
                             "range to target_value_range.json in the output folder so "
                             "hicPredict can invert it. Use this whenever the target can be "
                             "negative -- an Akita-style log observed/expected target is "
                             "about half negative, and the generator ends in a sigmoid, so "
                             "without this the model is asked for values it cannot emit and "
                             "the discriminator can tell real from generated by sign alone.")
    parser.add_argument("--targetValueRange", "-tvr", required=False, type=str,
                        help="Map the target onto [0, 1] at READ time, for TFRecords that "
                             "were written WITHOUT the mapping (i.e. with --noScaleNorm). "
                             "Takes a path to target_value_range.json, \"min,max\", or "
                             "\"auto\" to measure the range from the training matrices and "
                             "write the json. Use this to reuse existing records instead of "
                             "regenerating them: the mapping is a single affine step and "
                             "the expensive parts of a record -- window selection, "
                             "--excludeRegions, --minTargetCoverage -- are already correct "
                             "inside it. Mutually exclusive with --scaleTargetToUnitRange, "
                             "which does the same thing at WRITE time for new records. "
                             "NOTE a negative minimum must be passed with an equals sign, "
                             "--targetValueRange=-2,1.99 , or argparse reads the leading "
                             "minus as another option.")
    parser.add_argument("--validationSteps", "-vs", required=False,
                        type=int, default=0,
                        help="Evaluate only this many validation batches per epoch "
                             "(0 = all, the default). Validation is not distributed "
                             "across GPUs, so its cost is fixed while the training half "
                             "speeds up with every replica: on two GPUs it already takes "
                             "longer than the training itself. Set a few hundred batches "
                             "for multi-GPU runs.")
    parser.add_argument("--minTargetCoverage", "-mtc", required=False,
                        type=float,
                        default=0.0,
                        help="Skip holes in the target matrix: drop every training sample whose "
                             "target submatrix has a smaller fraction of covered bins than this. "
                             "Covered means the bin has at least one contact, so gaps of the Hi-C "
                             "matrix (unmappable regions, or regions a published dataset does not "
                             "cover) are not handed to the model as blocks of zeros. 0 (the default) "
                             "keeps every sample and reproduces the previous behaviour; 0.95 keeps "
                             "only near-fully covered windows.")
    parser.add_argument("--excludeRegions", "-exr", required=False,
                        type=str, nargs="+", default=None,
                        help="BED file(s) listing regions to leave out of training. Every sample "
                             "whose target window overlaps one of these regions is dropped. Use it "
                             "to hold regions out deliberately, e.g. another method's test set or "
                             "a blacklist. Chromosome names may be given with or without the 'chr' "
                             "prefix. The chromatin features of a kept sample may still reach into "
                             "an excluded region through its flanks; no target from an excluded "
                             "region is ever used.")
    parser.add_argument("--figureFileFormat", "-ft", required=False,
                        type=str, choices=["png", "pdf", "svg"],
                        default="png",
                        help="Figure type for all plots.")
    parser.add_argument("--recordSize", "-rs", required=False,
                        type=int,
                        default=2000,
                        help="Approx. size (number of samples) of the tfRecords used in the data pipeline for training.")
    parser.add_argument("--plotFrequency", "-pfreq", required=False,
                        type=int,
                        default=10,
                        help="Update loss over epoch plots after this number of epochs.")
    parser.add_argument("--multiGPUTraining", "-mgpu", required=False,
                        action="store_true",
                        help="Train on every visible GPU with MirroredStrategy. NOTE "
                             "--batchSize is the GLOBAL batch and is split across the "
                             "replicas, so pass N times the per-GPU batch you want. "
                             "Previously this was type=bool, which meant it DEMANDED a "
                             "value and then treated any non-empty string as True -- "
                             "'--multiGPUTraining False' switched multi-GPU ON. It is a "
                             "plain switch now, like every other boolean flag here.")
    parser.add_argument("--whichGPU", "-wgpu", required=False,
                        type=int,
                        default=1,
                        help="Specify which GPU to use for training in the single GPU case. "
                             "One-based: 1 is the first GPU. The default was the string \"\", "
                             "which argparse ran through type=int and rejected, so omitting this "
                             "argument aborted the run.")
    parser.add_argument("--saveMemory", "-sm", required=False,
                        action='store_true',
                        help="Save memory by not loading all data into memory at once.")
    parser.add_argument("--createDataOnly", "-cdo", required=False,
                        action='store_true',
                        default=False,
                        help="Only create TFRecords and exit (do not run training).")
    parser.add_argument("--trainOnly", "-to", required=False,
                        action='store_true',
                        default=False,
                        help="Only run training using existing TFRecords (do not create TFRecords).")
    parser.add_argument("--threads", "-t", required=False,
                        type=int,
                        default=4,
                        help="Number of threads to use for TFRecord writing.")
    parser.add_argument("--resume", "-r", required=False, action='store_true',
                        help="If set, attempt to resume training by loading the latest checkpoint from the output folder.")
    parser.add_argument("--mixedPrecision", "-mp", required=False, action='store_true',
                        help="Enable mixed-precision (float16) training. Faster and uses less GPU memory on modern GPUs; does not change system RAM usage.")
    parser.add_argument("--seed", "-sd", "-seed", required=False,
                        type=int, default=None,
                        help="Seed for Python, NumPy and TensorFlow random number "
                             "generators. Set it to make a run repeatable, or to "
                             "obtain independent runs of the same configuration "
                             "by varying it. Unset leaves the generators "
                             "unseeded, which is the previous behaviour.")
    parser.add_argument("--keepTFRecords", "-k", required=False,
                        action='store_true',
                        default=False,
                        help="Do not delete TFRecord files after training.")
    parser.add_argument('--version', action='version',
                           version='%(prog)s {}'.format(__version__))

    return parser

def create_container(chrom, matrix, chromatinpath, binSize=None, inputMode="bigwig", randomSeed=42,
                     flankPadChromosomes="all", flankPadMaxBins=None, flankPadMinRatio=None,
                     featureSet="representative", usePairFeatures=True, filterEmptyWindows=True,
                     includeIndicators=False, excludeFeatures=None):
    container = dataContainer.DataContainer(chromosome=chrom,
                                            matrixFilePath=matrix,
                                            chromatinFolder=chromatinpath,
                                            binSize=binSize,
                                            inputMode=inputMode,
                                            randomSeed=randomSeed,
                                            flankPadChromosomes=flankPadChromosomes,
                                            flankPadMaxBins=flankPadMaxBins,
                                            flankPadMinRatio=flankPadMinRatio,
                                            featureSet=featureSet,
                                            usePairFeatures=usePairFeatures,
                                            filterEmptyWindows=filterEmptyWindows,
                                            includeIndicators=includeIndicators,
                                            excludeFeatures=excludeFeatures)
    return container

def create_data(pTrainingMatrices, 
                pTrainingChromosomes, 
                ptrainingChromatinFolders, 
                pValidationMatrices, 
                pValidationChromosomes, 
                pvalidationChromatinFolders,
                pWindowSize,
                pOutputFolder,
                pBatchSize,
                pFlipSamples,
                pFigureFileFormat,
                pRecordSize,
                noScaleNorm=False,
                pSaveMemory=True,
                pThreads=4,
                pMinTargetCoverage=0.0,
                pExcludeRegions=None,
                pScaleTargetToUnitRange=False,
                pInputMode="feature_pack",
                pWindowMode="grid",
                pGridStride=16,
                pBinSize=250000,
                pRandomSeed=42,
                pLogTransformTarget=False,
                pTargetNorm="p99_log10",
                pFlankPadChromosomes="all",
                pFlankPadMaxBins=None,
                pFlankPadMinRatio=None,
                pPadShortChromosomes=True,
                pFeatureSet="representative",
                pUsePairFeatures=True,
                pFilterEmptyWindows=True,
                pIncludeIndicators=False,
                pExcludeFeatures=None,
                pSelectedFeaturesOut=None):
    os.makedirs(pOutputFolder, exist_ok=True)
    debugstate = None
    paramDict = locals().copy()

    trainChromRaw = [str(x).lstrip("chr") for x in pTrainingChromosomes]
    trainChromNameList = list(dict.fromkeys(trainChromRaw))
    paramDict["trainChromNameList"] = trainChromNameList

    valChromRaw = [str(x).lstrip("chr") for x in pValidationChromosomes]
    valChromNameList = list(dict.fromkeys(valChromRaw))
    paramDict["valChromNameList"] = valChromNameList

    if pInputMode == "random2d":
        if not ptrainingChromatinFolders:
            ptrainingChromatinFolders = [None] * len(pTrainingMatrices)
        if not pvalidationChromatinFolders:
            pvalidationChromatinFolders = [None] * len(pValidationMatrices)
    else:
        if not ptrainingChromatinFolders or not pvalidationChromatinFolders:
            raise SystemExit(f"Aborting. --trainingChromatinFolders (-tcp) and --validationChromatinFolders (-vcp) are required when --inputMode is '{pInputMode}'.")
        if len(ptrainingChromatinFolders) == 1 and len(pTrainingMatrices) > 1:
            ptrainingChromatinFolders = list(ptrainingChromatinFolders) * len(pTrainingMatrices)
        if len(pvalidationChromatinFolders) == 1 and len(pValidationMatrices) > 1:
            pvalidationChromatinFolders = list(pvalidationChromatinFolders) * len(pValidationMatrices)
        if len(pTrainingMatrices) != len(ptrainingChromatinFolders):
            msg = "Number of train matrices and chromatin paths must match\n"
            msg += "Current numbers: Matrices: {:d}; Chromatin Paths: {:d}"
            msg = msg.format(len(pTrainingMatrices), len(ptrainingChromatinFolders))
            raise SystemExit(msg)
        if len(pValidationMatrices) != len(pvalidationChromatinFolders):
            msg = "Number of validation matrices and chromatin paths must match\n"
            msg += "Current numbers: Matrices: {:d}; Chromatin Paths: {:d}"
            msg = msg.format(len(pValidationMatrices), len(pvalidationChromatinFolders))
            raise SystemExit(msg)

    log.info(
        "[CREATE-DATA] Preparing containers: inputMode=%s, windowMode=%s, gridStride=%s, windowSize=%d, "
        "featureSet=%s, usePairFeatures=%s, targetNorm=%s, filterEmptyWindows=%s, trainChroms=%s, valChroms=%s",
        pInputMode, pWindowMode, str(pGridStride), pWindowSize, pFeatureSet, str(pUsePairFeatures),
        str(pTargetNorm), str(pFilterEmptyWindows), trainChromNameList, valChromNameList
    )
    print(
        f"[CREATE-DATA] Preparing containers: inputMode={pInputMode}, windowMode={pWindowMode}, "
        f"gridStride={pGridStride}, windowSize={pWindowSize}, featureSet={pFeatureSet}, usePairFeatures={pUsePairFeatures}, "
        f"targetNorm={pTargetNorm}, filterEmptyWindows={pFilterEmptyWindows}, "
        f"trainChroms={trainChromNameList}, valChroms={valChromNameList}",
        flush=True
    )

    traindataContainerList = []
    if len(pTrainingMatrices) == len(trainChromRaw) and len(pTrainingMatrices) > 1 and all(str(m).endswith(".npz") for m in pTrainingMatrices):
        for chrom, matrix, chromatinpath in zip(trainChromRaw, pTrainingMatrices, ptrainingChromatinFolders):
            traindataContainerList.append(
                create_container(
                    chrom, matrix, chromatinpath, binSize=pBinSize, inputMode=pInputMode, randomSeed=pRandomSeed,
                    flankPadChromosomes=pFlankPadChromosomes, flankPadMaxBins=pFlankPadMaxBins, flankPadMinRatio=pFlankPadMinRatio,
                    featureSet=pFeatureSet, usePairFeatures=pUsePairFeatures, filterEmptyWindows=pFilterEmptyWindows,
                    includeIndicators=pIncludeIndicators, excludeFeatures=pExcludeFeatures
                )
            )
    else:
        for chrom in trainChromNameList:
            for matrix, chromatinpath in zip(pTrainingMatrices, ptrainingChromatinFolders):
                traindataContainerList.append(
                    create_container(
                        chrom, matrix, chromatinpath, binSize=pBinSize, inputMode=pInputMode, randomSeed=pRandomSeed,
                        flankPadChromosomes=pFlankPadChromosomes, flankPadMaxBins=pFlankPadMaxBins, flankPadMinRatio=pFlankPadMinRatio,
                        featureSet=pFeatureSet, usePairFeatures=pUsePairFeatures, filterEmptyWindows=pFilterEmptyWindows,
                        includeIndicators=pIncludeIndicators, excludeFeatures=pExcludeFeatures
                    )
                )

    valdataContainerList = []
    if len(pValidationMatrices) == len(valChromRaw) and len(pValidationMatrices) > 1 and all(str(m).endswith(".npz") for m in pValidationMatrices):
        for chrom, matrix, chromatinpath in zip(valChromRaw, pValidationMatrices, pvalidationChromatinFolders):
            valdataContainerList.append(
                create_container(
                    chrom, matrix, chromatinpath, binSize=pBinSize, inputMode=pInputMode, randomSeed=pRandomSeed,
                    flankPadChromosomes=pFlankPadChromosomes, flankPadMaxBins=pFlankPadMaxBins, flankPadMinRatio=pFlankPadMinRatio,
                    featureSet=pFeatureSet, usePairFeatures=pUsePairFeatures, filterEmptyWindows=pFilterEmptyWindows,
                    includeIndicators=pIncludeIndicators, excludeFeatures=pExcludeFeatures
                )
            )
    else:
        for chrom in valChromNameList:
            for matrix, chromatinpath in zip(pValidationMatrices, pvalidationChromatinFolders):
                valdataContainerList.append(
                    create_container(
                        chrom, matrix, chromatinpath, binSize=pBinSize, inputMode=pInputMode, randomSeed=pRandomSeed,
                        flankPadChromosomes=pFlankPadChromosomes, flankPadMaxBins=pFlankPadMaxBins, flankPadMinRatio=pFlankPadMinRatio,
                        featureSet=pFeatureSet, usePairFeatures=pUsePairFeatures, filterEmptyWindows=pFilterEmptyWindows,
                        includeIndicators=pIncludeIndicators, excludeFeatures=pExcludeFeatures
                    )
                )

    # Measure the target value range ONCE, strictly over training chromosomes,
    # and reuse it everywhere (no validation/test data leakage).
    hasNpzSource = any(utils.isNpzMatrixSource(m) for m in pTrainingMatrices)
    rangePath = os.path.join(pOutputFolder, "target_value_range.json")
    targetValueRange = None
    useGlobalTargetRange = False

    if pTargetNorm == "none":
        import json
        os.makedirs(pOutputFolder, exist_ok=True)
        with open(rangePath, "w", encoding="utf-8") as fh:
            json.dump({"method": "none", "scale_factor": 1.0, "hi": None}, fh, indent=2)
        paramDict["targetValueRange"] = None
    elif pTargetNorm == "p99_log10" and not pScaleTargetToUnitRange and not pLogTransformTarget:
        useGlobalTargetRange = True
        p99Cfg = utils.computeGlobalP99TargetRange(
            pTrainingMatrices,
            trainChromNameList,
            scale_factor=10.0,
            clip_percentile=99.0,
            pSavePath=rangePath,
        )
        targetValueRange = p99Cfg
        msg = (
            "[TARGET-SCALE] Global P99 ln(1 + 10*x) target scaling measured on training chromosomes only: "
            "hi={:.6f}, scale_factor={:.1f} -> mapped to [0, 1] (saved to {:s})"
        ).format(float(p99Cfg["hi"]), float(p99Cfg["scale_factor"]), rangePath)
        log.info(msg)
        print(msg, flush=True)
        paramDict["targetValueRange"] = targetValueRange
    else:
        effLogTransform = bool(pLogTransformTarget or (pTargetNorm == "minmax_log1p"))
        useGlobalTargetRange = bool(
            pScaleTargetToUnitRange
            or effLogTransform
            or (pTargetNorm in ("minmax_log1p", "unit_range"))
            or (hasNpzSource and noScaleNorm and pTargetNorm != "none")
        )
        if useGlobalTargetRange:
            lo, hi = utils.observedValueRange(
                pTrainingMatrices,
                trainChromNameList,
                pLogTransform=effLogTransform
            )
            targetValueRange = (lo, hi, effLogTransform)
            utils.saveValueRange(rangePath, lo, hi, pLogTransform=effLogTransform)
            msg = (
                "[TARGET-SCALE] Global target value range measured from training targets "
                "(log1p={:s}): [{:.4f}, {:.4f}] -> mapped to [0, 1] (saved to {:s})"
            ).format(str(effLogTransform), lo, hi, rangePath)
            log.info(msg)
            print(msg, flush=True)
            paramDict["targetValueRange"] = targetValueRange

    flankingSize = 0 if pInputMode == "random2d" else pWindowSize
    #define the load params for the containers
    loadParams = {
        "scaleFeatures": True,
        "clampFeatures": False,
        "scaleTargets": False if (useGlobalTargetRange or pTargetNorm == "none") else noScaleNorm,
        "windowSize": pWindowSize,
        "flankingSize": flankingSize,
        "maximumDistance": None,
        "minTargetCoverage": pMinTargetCoverage,
        "excludedRegions": pExcludeRegions,
        "targetValueRange": targetValueRange,
        "windowMode": pWindowMode,
        "gridStride": pGridStride,
        "logTransformTarget": pLogTransformTarget,
        "flankPadChromosomes": pFlankPadChromosomes,
        "flankPadMaxBins": pFlankPadMaxBins,
        "flankPadMinRatio": pFlankPadMinRatio,
        "padShortChromosomes": bool(pPadShortChromosomes),
        "featureSet": pFeatureSet,
        "usePairFeatures": pUsePairFeatures,
        "filterEmptyWindows": pFilterEmptyWindows,
        "includeIndicators": pIncludeIndicators,
        "excludeFeatures": pExcludeFeatures,
    }
    if pExcludeRegions:
        missing = [f for f in pExcludeRegions if not os.path.isfile(f)]
        if missing:
            msg = "Aborting. BED file(s) given to --excludeRegions not found: {:s}"
            raise SystemExit(msg.format(", ".join(missing)))
    #now load the data and write TFRecords, one container at a time.
    if len(traindataContainerList) == 0:
        msg = "Exiting. No data found"
        print(msg)
        return #nothing to do
    referenceContainer = traindataContainerList[0]
    tfRecordFilenames = []
    nr_samples_list = []
    usedTrainContainerList = []
    for container in traindataContainerList + valdataContainerList:
        role = "TRAIN" if container in traindataContainerList else "VAL"
        log.info("[CREATE-DATA] Loading %s container for chr%s...", role, str(container.chromosome))
        container.loadData(**loadParams)
        if not referenceContainer.checkCompatibility(container):
            msg = "Aborting. Incompatible data"
            raise SystemExit(msg)
        nr_samples = container.getNumberSamples()
        if not nr_samples:
            #only reachable with pMinTargetCoverage > 0: the whole chromosome is a
            #gap in the target matrix. Drop it instead of writing an empty record.
            msg = "Skipping chromosome {:s}: no sample left after skipping gaps in the target"
            print(msg.format(str(container.chromosome)))
            log.warning(msg.format(str(container.chromosome)))
            continue
        writtenRecords = container.writeTFRecord(
            pOutputFolder=pOutputFolder,
            pRecordSize=pRecordSize,
            pSaveMemory=pSaveMemory,
            pThreads=pThreads
        )
        tfRecordFilenames.append(writtenRecords)
        log.info(
            "[CREATE-DATA] Wrote %d TFRecord file(s) (%d samples) for %s chr%s",
            len(writtenRecords), nr_samples, role, str(container.chromosome)
        )
        if debugstate is not None:
            if isinstance(debugstate, int):
                idx = debugstate
            else:
                idx = None
            container.plotFeatureAtIndex(idx=idx,
                                        outpath=pOutputFolder,
                                        figureFileFormat=pFigureFileFormat)
            container.saveMatrix(outputpath=pOutputFolder, index=idx)
        nr_samples_list.append(nr_samples)
        if container in traindataContainerList:
            usedTrainContainerList.append(container)
    log.info("[CREATE-DATA] All TFRecords created successfully (%d container groups).", len(tfRecordFilenames))
    print('ALL TF RECORDS CREATED!')
    if len(usedTrainContainerList) == 0:
        msg = "Exiting. No training sample left after skipping gaps in the target matrix"
        raise SystemExit(msg)
    #metadata is taken from a container that actually produced records, because
    #storedFeatures is only set by writeTFRecord
    container0 = usedTrainContainerList[0]

    selected_feat_names = list(container0.factorNames or [])
    if isinstance(pSelectedFeaturesOut, list):
        pSelectedFeaturesOut[:] = selected_feat_names

    #data is no longer needed
    for container in traindataContainerList + valdataContainerList:
        container.unloadData()
    
    print(tfRecordFilenames)
    print(len(tfRecordFilenames))
    print(len(usedTrainContainerList))

    #different binSizes are ok
    #not clear which binSize to use for prediction when they differ during training.
    #For now, store the max.
    binSize = max([container.binSize for container in usedTrainContainerList])

    return tfRecordFilenames, len(usedTrainContainerList), nr_samples_list, container0.storedFeatures, container0.nr_factors

def training(pTfRecordFilenames,
             pLengthTrainDataContainerList,
             pWindowSize,
             pOutputFolder,
             pEpochs,
             pLossWeightPixel,
             pLearningRate,
             pBeta1,
             pFigureFileFormat,
             pPlotFrequency,
             pFlipSamples,
             pScope,
             pBatchSize,
             pRecordSize,
             pStoredFeaturesDict,
             pNumberSamplesList,
             pNumberOfFactors,
             pResume=False,
             pMixedPrecision=False,
             pValidationSteps=0,
             pTargetValueRange=None,
             pInputMode="feature_pack",
             pWindowMode="grid",
             pLogTransformTarget=False,
             pForegroundLossWeight=15.0,
             pPeakLossWeight=10.0,
             pX0LossWeight=1.0,
             pBgL1Weight=0.5,
             pLeakyClipSlope=0.25,
             pDropout=0.0,
             pEarlyStoppingPatience=10,
             pUsePairFeatures=True,
             pTimesteps=1000,
             pSampleSteps=25,
             pLossMode="current",
             pRawTargetMode=False,
             pModelType="diffusion",
             pLossWeightDiscriminator=0.5,
             pLossWeightAdversarial=1.0,
             pLossTypePixel="L1",
             pLossWeightTV=1e-10,
             pLearningRateDiscriminator=1e-6,
             pUnderpredBoost=1.5
             ):

        traindataRecords = [item for sublist in pTfRecordFilenames[0:pLengthTrainDataContainerList] for item in sublist]
        valdataRecords = [item for sublist in pTfRecordFilenames[pLengthTrainDataContainerList:] for item in sublist]

        nr_trainingSamples = sum(pNumberSamplesList[0:pLengthTrainDataContainerList])
        nr_valSamples = sum(pNumberSamplesList[pLengthTrainDataContainerList:])
        log.info(
            "[TRAINING-SETUP] Training samples=%d across %d TFRecords; Validation samples=%d across %d TFRecords; "
            "inputMode=%s, windowMode=%s, windowSize=%d, batchSize=%d, epochs=%d",
            nr_trainingSamples, len(traindataRecords), nr_valSamples, len(valdataRecords),
            pInputMode, pWindowMode, pWindowSize, pBatchSize, pEpochs
        )
        print(
            f"[TRAINING-SETUP] Training samples={nr_trainingSamples} ({len(traindataRecords)} TFRecords), "
            f"Validation samples={nr_valSamples} ({len(valdataRecords)} TFRecords), "
            f"inputMode={pInputMode}, windowMode={pWindowMode}, windowSize={pWindowSize}, "
            f"batchSize={pBatchSize}, epochs={pEpochs}",
            flush=True
        )

        #build the input streams for training
        shuffleBufferSize = 3*pRecordSize
        trainDs = tf.data.TFRecordDataset(traindataRecords,
                                            num_parallel_reads=tf.data.experimental.AUTOTUNE,
                                            compression_type=records.TFRECORD_COMPRESSION or "")
        trainDs = trainDs.map(lambda x: records.parse_function(x, pStoredFeaturesDict), num_parallel_calls=tf.data.experimental.AUTOTUNE)

        #Map an untransformed target onto [0, 1] here rather than at write time.
        #The generator ends in a sigmoid and cannot emit a negative number, while
        #an Akita-style target is about half negative; records written with
        #--noScaleNorm hold the raw values, so one affine step at read time makes
        #them usable without rewriting hundreds of GB.
        def _toUnitRange(x, y):
            raw_t = tf.cast(y["out_matrixData"], tf.float32)
            if isinstance(pTargetValueRange, dict) and str(pTargetValueRange.get("method", "")).lower().startswith("p99"):
                hi = float(pTargetValueRange.get("hi", pTargetValueRange.get("max", 1.0)))
                sf = float(pTargetValueRange.get("scale_factor", 10.0))
                t = tf.clip_by_value(tf.math.log1p(tf.maximum(raw_t, 0.0) * sf) / max(hi, 1e-12), 0.0, 1.0)
            else:
                if isinstance(pTargetValueRange, dict):
                    lo = float(pTargetValueRange.get("min", 0.0))
                    hi = float(pTargetValueRange.get("max", pTargetValueRange.get("hi", 1.0)))
                    eff_log = bool(pTargetValueRange.get("log_transform", pLogTransformTarget))
                else:
                    lo, hi = float(pTargetValueRange[0]), float(pTargetValueRange[1])
                    eff_log = bool(pTargetValueRange[2]) if len(pTargetValueRange) > 2 else bool(pLogTransformTarget)
                if eff_log:
                    raw_t = tf.math.log1p(tf.maximum(raw_t, 0.0))
                t = tf.clip_by_value((raw_t - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
            out = dict(y); out["out_matrixData"] = t
            return x, out

        if pTargetValueRange is not None:
            if isinstance(pTargetValueRange, dict) and str(pTargetValueRange.get("method", "")).lower().startswith("p99"):
                print("mapping the target onto [0, 1] at read time using P99 ln(1+10x) "
                      "(hi={:.6f}, scale_factor={:.1f})".format(
                          float(pTargetValueRange.get("hi", 1.0)),
                          float(pTargetValueRange.get("scale_factor", 10.0))))
            elif isinstance(pTargetValueRange, dict):
                print("mapping the target onto [0, 1] at read time using "
                      "[{:.4f}, {:.4f}]".format(float(pTargetValueRange.get("min", 0.0)), float(pTargetValueRange.get("max", 1.0))))
            else:
                print("mapping the target onto [0, 1] at read time using "
                      "[{:.4f}, {:.4f}]".format(float(pTargetValueRange[0]), float(pTargetValueRange[1])))
            trainDs = trainDs.map(_toUnitRange,
                                  num_parallel_calls=tf.data.experimental.AUTOTUNE)
        if pFlipSamples:
            is_2d_inp = (pInputMode == "random2d")
            is_grid_m = (pWindowMode == "grid")
            has_pair = bool(pUsePairFeatures) and (pInputMode == "feature_pack")
            flippedDs = trainDs.map(lambda a,b: records.mirror_function(a["factorData"], b["out_matrixData"], is_2d_input=is_2d_inp, is_grid_mode=is_grid_m, has_pair_2d=has_pair))
            trainDs = trainDs.concatenate(flippedDs)
        total_train_samples = int(nr_trainingSamples) * (2 if pFlipSamples else 1)
        trainDs = trainDs.shuffle(buffer_size=shuffleBufferSize, reshuffle_each_iteration=True)
        trainDs = trainDs.batch(pBatchSize, drop_remainder=(total_train_samples >= pBatchSize))
        trainDs = trainDs.prefetch(tf.data.experimental.AUTOTUNE)
        #build the input streams for validation
        validationDs = tf.data.TFRecordDataset(valdataRecords,
                                                num_parallel_reads=tf.data.experimental.AUTOTUNE,
                                                compression_type=records.TFRECORD_COMPRESSION or "")
        validationDs = validationDs.map(lambda x: records.parse_function(x, pStoredFeaturesDict) , num_parallel_calls=tf.data.experimental.AUTOTUNE)
        if pTargetValueRange is not None:
            validationDs = validationDs.map(_toUnitRange,
                                            num_parallel_calls=tf.data.experimental.AUTOTUNE)
        validationDs = validationDs.batch(pBatchSize)
        validationDs = validationDs.prefetch(tf.data.experimental.AUTOTUNE)
        
        steps_per_epoch = max(1, int(np.floor(total_train_samples / pBatchSize)))
        decay_steps = max(1, int(pEpochs) * int(steps_per_epoch))

        use_embedding = (pInputMode in ("bigwig", "feature_pack"))
        enforce_symmetry = (pWindowMode == "diagonal")
        if use_embedding and isinstance(pStoredFeaturesDict, dict) and "factorData" in pStoredFeaturesDict:
            stored_shape = pStoredFeaturesDict["factorData"].get("shape")
            if stored_shape is not None and len(stored_shape) >= 2:
                pNumberOfFactors = int(stored_shape[1])

        hicGanModel = hicGAN.create_model(
            model_type=pModelType,
            log_dir=pOutputFolder,
            number_factors=pNumberOfFactors,
            timesteps=pTimesteps,
            sample_steps=pSampleSteps,
            loss_weight_pixel=pLossWeightPixel,
            loss_weight_adversarial=pLossWeightAdversarial,
            loss_weight_discriminator=pLossWeightDiscriminator,
            loss_weight_tv=pLossWeightTV,
            loss_type_pixel=pLossTypePixel,
            foreground_loss_weight=pForegroundLossWeight,
            underpred_boost_factor=pUnderpredBoost,
            peak_loss_weight=pPeakLossWeight,
            x0_loss_weight=pX0LossWeight,
            bg_l1_weight=pBgL1Weight,
            leaky_clip_slope=pLeakyClipSlope,
            dropout_rate=pDropout,
            decay_steps=decay_steps,
            input_size=pWindowSize,
            learning_rate=pLearningRate,
            learning_rate_generator=pLearningRate,
            learning_rate_discriminator=pLearningRateDiscriminator,
            adam_beta_1=pBeta1,
            plot_type=pFigureFileFormat,
            plot_frequency=pPlotFrequency,
            scope=pScope,
            mixed_precision=pMixedPrecision,
            restore_checkpoint=pResume,
            use_embedding=use_embedding,
            enforce_symmetry=enforce_symmetry,
            use_pair_features=bool(pUsePairFeatures) and (pInputMode == "feature_pack"),
            loss_mode=pLossMode,
            raw_target_mode=pRawTargetMode,
        )
        
        hicGanModel.plotModels(pOutputPath=pOutputFolder, pFigureFileFormat=pFigureFileFormat)

        log.info("Starting training at %s" % datetime.now())
        hicGanModel.fit(train_ds=trainDs, epochs=pEpochs, test_ds=validationDs,
                        steps_per_epoch=steps_per_epoch,
                        validation_steps=pValidationSteps,
                        early_stopping_patience=pEarlyStoppingPatience)
        log.info("Training finished at %s" % datetime.now())


def delete_model_files(pTFRecordFiles):
    log.info("Cleaning up temporary files...")
    print(pTFRecordFiles)
    for tfRecordfile in pTFRecordFiles:
        for file in tfRecordfile:
            if os.path.exists(file):
                os.remove(file)

def main(args=None):
    args = parse_arguments().parse_args(args)
    os.makedirs(args.outputFolder, exist_ok=True)
    utils.configureLogging(os.path.join(args.outputFolder, "training.log"))

    # Reject mutually exclusive flags: both cannot be true at the same time
    if args.createDataOnly and args.trainOnly:
        print("Exiting. Flags --createDataOnly and --trainOnly are mutually exclusive; choose only one or neither.")
        return

    loaded_meta = None
    if args.trainOnly:
        meta_file = os.path.join(args.outputFolder, "hicgan_metadata.pkl")
        if not os.path.exists(meta_file):
            print(f"Metadata file not found: {meta_file}. Cannot proceed with training.")
            return
        with open(meta_file, "rb") as f:
            loaded_meta = pickle.load(f)
        if isinstance(loaded_meta, dict) and loaded_meta.get("modelType"):
            args.modelType = str(loaded_meta["modelType"]).lower()

    modelType = str(args.modelType or "diffusion").strip().lower()
    args.binSize = utils.parseBinSize(args.binSize if args.binSize is not None else (loaded_meta.get("binSize", 250000) if loaded_meta else 250000))
    eff_species = str(args.species or (loaded_meta.get("species") if loaded_meta else None) or "human").strip().lower()
    default_sp_paths = utils.resolveDefaultSpeciesPaths(eff_species, args.binSize)
    need_raw_sources = (not args.trainOnly) or (args.targetValueRange and str(args.targetValueRange).lower() == "auto")

    # Resolve splitFile for trainingChromosomes and validationChromosomes when omitted
    if need_raw_sources and (args.trainingChromosomes is None or args.validationChromosomes is None):
        if args.splitFile:
            if not os.path.exists(args.splitFile):
                raise SystemExit(f"Aborting. Provided --splitFile not found: {args.splitFile}")
            resolved_split = args.splitFile
        else:
            split_candidates = [default_sp_paths["split_file"]]
            if eff_species == "human":
                split_candidates.extend(["data/human/splits.txt", "hicgan/data/splits.txt", "data/splits.txt"])
            resolved_split = next((p for p in split_candidates if p and os.path.exists(p)), None)
        if resolved_split is None:
            raise SystemExit(
                "Aborting. Provide --trainingChromosomes (-tchroms) and --validationChromosomes (-vchroms), "
                "or provide --splitFile (-sf) pointing to splits.txt."
            )
        splits_map = utils.parseSplitFile(resolved_split)
        if args.trainingChromosomes is None:
            args.trainingChromosomes = splits_map["train"]
        if args.validationChromosomes is None:
            args.validationChromosomes = splits_map["val"]
        log.info("[MAIN] Loaded chromosome splits from %s: train=%s, val=%s", resolved_split, args.trainingChromosomes, args.validationChromosomes)

    # Resolve dataDir for trainingMatrices and validationMatrices when omitted
    if need_raw_sources and (args.trainingMatrices is None or args.validationMatrices is None):
        if args.dataDir:
            if not os.path.exists(args.dataDir) or (os.path.isdir(args.dataDir) and not utils.isNpzMatrixSource(args.dataDir)):
                raise SystemExit(f"Aborting. Provided --dataDir not found or contains no .npz matrices: {args.dataDir}")
            resolved_data = args.dataDir
        else:
            data_candidates = [default_sp_paths["data_dir"]]
            if eff_species == "human" and args.binSize == 250000:
                data_candidates.extend([
                    "data/human/rna_gt",
                    "hicgan/data/rna_gt",
                    "data/chrom_npz_homo_sapiens_GRCh38_250kb_tss_count",
                ])
            resolved_data = next((p for p in data_candidates if p and os.path.exists(p) and utils.isNpzMatrixSource(p)), None)
        if resolved_data is None:
            raise SystemExit(
                f"Aborting. Target .npz matrices for species='{eff_species}' at binSize={utils.formatBinSizeTag(args.binSize)} "
                f"not found (expected {default_sp_paths['data_dir']}). Provide --dataDir (-d) or --trainingMatrices (-tm)."
            )
        if args.trainingMatrices is None:
            args.trainingMatrices = [resolved_data]
        if args.validationMatrices is None:
            args.validationMatrices = [resolved_data]

    # Auto-resolve feature_pack directory ONLY when chromatin folders are completely omitted and inputMode is not random2d
    if (not args.trainOnly) and args.inputMode != "random2d" and (not args.trainingChromatinFolders or not args.validationChromatinFolders):
        fp_candidates = [default_sp_paths["chromatin_dir"]]
        if eff_species == "human" and args.binSize == 250000:
            fp_candidates.extend(["data/human/feature_pack", "data/feature_paketi_20261029", "data/feature_pack"])
        resolved_fp = next((p for p in fp_candidates if os.path.exists(p) and featurePack.is_feature_pack_source(p)), None)
        if resolved_fp is not None:
            if not args.trainingChromatinFolders:
                args.trainingChromatinFolders = [resolved_fp] * len(args.trainingMatrices)
            if not args.validationChromatinFolders:
                args.validationChromatinFolders = [resolved_fp] * len(args.validationMatrices)

    inputMode = args.inputMode
    if inputMode is None:
        if loaded_meta is not None and loaded_meta.get("inputMode") is not None:
            inputMode = loaded_meta["inputMode"]
        elif not args.trainingChromatinFolders:
            inputMode = "random2d"
        elif any(featurePack.is_feature_pack_source(p) for p in args.trainingChromatinFolders):
            inputMode = "feature_pack"
        else:
            inputMode = "bigwig"
    elif inputMode == "bigwig" and args.trainingChromatinFolders and any(featurePack.is_feature_pack_source(p) for p in args.trainingChromatinFolders):
        inputMode = "feature_pack"
    windowMode = args.windowMode
    featureSet = args.featureSet
    includeIndicators = bool(args.includeIndicators)
    excludeFeatures = featurePack.parse_exclude_features(args.excludeFeatures)
    usePairFeatures = bool(args.usePairFeatures) and (inputMode == "feature_pack")
    speciesTag = args.species or (loaded_meta.get("species") if loaded_meta else None)
    randomSeed = args.seed if args.seed is not None else (loaded_meta.get("seed", 42) if loaded_meta else 42)

    if args.logpNorm is False:
        args.targetNorm = "none"
        args.logTransformTarget = False
    elif args.logpNorm is True and args.targetNorm == "none":
        args.targetNorm = "p99_log10"

    flankPadChroms = utils.normalizeFlankPadChromosomes(args.flankPadChromosomes)
    if flankPadChroms is None:
        if args.flankPadMaxBins is not None or args.flankPadMinRatio is not None:
            args.flankPadChromosomes = []
        else:
            args.flankPadChromosomes = ["all"]
    else:
        args.flankPadChromosomes = flankPadChroms

    lossCfg = resolve_loss_mode_params(args)

    log.info(
        "[MAIN] Starting hicTraining (%s): species=%s, inputMode=%s, windowMode=%s, gridStride=%s, windowSize=%d, "
        "featureSet=%s, includeIndicators=%s, excludeFeatures=%s, usePairFeatures=%s, targetNorm=%s, logpNorm=%s, "
        "lossMode=%s, dropout=%s, earlyStoppingPatience=%s, binSize=%d, logTransformTarget=%s, seed=%s",
        modelType, str(speciesTag), inputMode, windowMode, str(args.gridStride), args.windowSize,
        featureSet, str(includeIndicators), str(excludeFeatures), str(usePairFeatures),
        str(args.targetNorm), str(args.targetNorm != "none"),
        lossCfg["lossMode"], str(args.dropout), str(args.earlyStoppingPatience),
        args.binSize, str(args.logTransformTarget), str(args.seed)
    )

    #seed every generator that can affect a run: weight initialisation, the
    #shuffle buffer and dropout all draw from these
    if args.seed is not None:
        import random
        os.environ["PYTHONHASHSEED"] = str(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)
        tf.random.set_seed(args.seed)
        print("random seed set to %d" % args.seed)

    # Resolve --targetValueRange once, here, so the training path gets a config dict,
    # a (min, max) tuple, or None.
    resolvedTargetRange = None
    if args.targetValueRange:
        if args.scaleTargetToUnitRange:
            print("Exiting. --targetValueRange maps the target at READ time and "
                  "--scaleTargetToUnitRange at WRITE time; using both would apply "
                  "the mapping twice. Choose one.")
            return
        if loaded_meta is not None and loaded_meta.get("targetsScaledAtWriteTime", False):
            msg_dup = (
                "[WARNING] Existing TFRecords in {:s} already had target scaling applied at write time "
                "(targetNorm={:s}). Skipping read-time --targetValueRange mapping to prevent double-scaling."
            ).format(args.outputFolder, str(loaded_meta.get("targetNorm")))
            log.warning(msg_dup)
            print(msg_dup, flush=True)
        else:
            if args.targetValueRange.lower() == "auto":
                range_json_out = os.path.join(args.outputFolder, "target_value_range.json")
                os.makedirs(args.outputFolder, exist_ok=True)
                if args.targetNorm == "p99_log10" and not args.logTransformTarget:
                    resolvedTargetRange = utils.computeGlobalP99TargetRange(
                        args.trainingMatrices,
                        [c.lstrip("chr") for c in args.trainingChromosomes],
                        scale_factor=10.0,
                        clip_percentile=99.0,
                        pSavePath=range_json_out,
                    )
                else:
                    eff_log = bool(args.logTransformTarget or (args.targetNorm == "minmax_log1p"))
                    lo, hi = utils.observedValueRange(
                        args.trainingMatrices,
                        [c.lstrip("chr") for c in args.trainingChromosomes],
                        pLogTransform=eff_log)
                    resolvedTargetRange = (lo, hi, eff_log)
                    utils.saveValueRange(range_json_out, lo, hi, pLogTransform=eff_log)
            elif os.path.exists(args.targetValueRange):
                cfg_loaded = utils.loadTargetRangeConfig(args.targetValueRange)
                if str(cfg_loaded.get("method", "")).lower().startswith("p99"):
                    resolvedTargetRange = cfg_loaded
                else:
                    resolvedTargetRange = (float(cfg_loaded["min"]), float(cfg_loaded["max"]), bool(cfg_loaded.get("log_transform", args.logTransformTarget)))
            else:
                try:
                    lo, hi = (float(x) for x in args.targetValueRange.split(","))
                    resolvedTargetRange = (lo, hi)
                except Exception:
                    print("Exiting. --targetValueRange must be 'auto', a path to "
                          "target_value_range.json, or 'min,max'; got "
                          f"{args.targetValueRange!r}")
                    return
            if isinstance(resolvedTargetRange, dict):
                print("target value range for the read-time P99 mapping: hi={:.6f}, scale_factor={:.1f}".format(
                    float(resolvedTargetRange["hi"]), float(resolvedTargetRange.get("scale_factor", 10.0))))
            else:
                print("target value range for the read-time mapping: "
                      "[{:.4f}, {:.4f}]".format(float(resolvedTargetRange[0]), float(resolvedTargetRange[1])))

    if not args.trainOnly:
        for matrix in (args.trainingMatrices or []) + (args.validationMatrices or []):
            if not os.path.exists(matrix):
                msg = "Exiting. Matrix file or folder not found: {:s}".format(matrix)
                print(msg)
                log.error(msg)
                return
            if not (matrix.endswith(".cool") or utils.isNpzMatrixSource(matrix)):
                msg = "Exiting. Only .cool files, .npz files, or directories of .npz files are supported: {:s}".format(matrix)
                print(msg)
                log.error(msg)
                return

    if (args.trainOnly and not args.createDataOnly) or (not args.createDataOnly and not args.trainOnly):
        physical_gpus = tf.config.list_physical_devices('GPU')

        try:
            if not physical_gpus:
                log.info("No physical GPUs detected. Falling back to CPU strategy (/CPU:0).")
                print("[DEVICE] No physical GPUs detected. Running on /CPU:0.", flush=True)
                strategy = tf.distribute.OneDeviceStrategy(device="/CPU:0")
            elif args.multiGPUTraining:
                # --- MULTI GPU SETUP ---
                try:
                    tf.config.set_visible_devices(physical_gpus, 'GPU')
                    for gpu_device in physical_gpus:
                        tf.config.experimental.set_memory_growth(gpu_device, True)
                except RuntimeError as rt_err:
                    log.warning("Skipping GPU device reconfiguration (already initialized): %s", rt_err)
                strategy = tf.distribute.MirroredStrategy()
                log.info(f"Using MirroredStrategy on {len(physical_gpus)} GPUs")
            else:
                # --- SINGLE GPU SETUP ---
                log.info("Using single GPU training")
                target_index = args.whichGPU - 1
                if target_index < 0 or target_index >= len(physical_gpus):
                    raise ValueError(f"Invalid GPU index: {target_index}. Available: {len(physical_gpus)}")

                try:
                    tf.config.set_visible_devices(physical_gpus[target_index], 'GPU')
                    tf.config.experimental.set_memory_growth(physical_gpus[target_index], True)
                    log.info("Physically selected GPU: {}".format(physical_gpus[target_index].name))
                except RuntimeError as rt_err:
                    log.warning("Skipping GPU device reconfiguration (already initialized): %s", rt_err)
                dev = "/GPU:0" if tf.config.list_logical_devices("GPU") else "/CPU:0"
                strategy = tf.distribute.OneDeviceStrategy(device=dev)

        except Exception as e:
            print("Error during GPU setup: {}".format(e))
            raise e

        if args.mixedPrecision and physical_gpus:
            tf.keras.mixed_precision.set_global_policy("mixed_float16")
            log.info("Mixed precision enabled: global policy = %s", tf.keras.mixed_precision.global_policy().name)
    # Only force the CPU strategy for a *pure* create-data run. In "all" mode
    # the GPU strategy selected above must survive, otherwise this line would
    # overwrite it and training would silently fall back to the CPU (~300 s/iter).
    if args.createDataOnly and not args.trainOnly:
        strategy = tf.distribute.OneDeviceStrategy(device="/CPU:0")


    with strategy.scope() as scope: 

        if (not args.trainOnly and args.createDataOnly) or (not args.createDataOnly and not args.trainOnly):
            writeTargetNorm = "none" if resolvedTargetRange is not None else args.targetNorm
            writeScaleNorm = False if resolvedTargetRange is not None else args.noScaleNorm
            writeLogTransform = False if resolvedTargetRange is not None else args.logTransformTarget
            selectedFeatureNames = []
            tfRecordFilenames, traindataContainerListLength, nr_samples_list, storedFeatures, nr_factors = create_data(
                args.trainingMatrices, 
                args.trainingChromosomes, 
                args.trainingChromatinFolders, 
                args.validationMatrices, 
                args.validationChromosomes, 
                args.validationChromatinFolders,
                args.windowSize,
                args.outputFolder,
                args.batchSize,
                args.flipSamples,
                args.figureFileFormat,
                args.recordSize,
                writeScaleNorm,
                args.saveMemory,
                args.threads,
                pMinTargetCoverage=args.minTargetCoverage,
                pExcludeRegions=args.excludeRegions,
                pScaleTargetToUnitRange=args.scaleTargetToUnitRange,
                pInputMode=inputMode,
                pWindowMode=windowMode,
                pGridStride=args.gridStride,
                pBinSize=args.binSize,
                pRandomSeed=randomSeed,
                pLogTransformTarget=writeLogTransform,
                pTargetNorm=writeTargetNorm,
                pFlankPadChromosomes=args.flankPadChromosomes,
                pFlankPadMaxBins=args.flankPadMaxBins,
                pFlankPadMinRatio=args.flankPadMinRatio,
                pPadShortChromosomes=args.padShortChromosomes,
                pFeatureSet=featureSet,
                pUsePairFeatures=usePairFeatures,
                pFilterEmptyWindows=args.filterEmptyWindows,
                pIncludeIndicators=includeIndicators,
                pExcludeFeatures=excludeFeatures,
                pSelectedFeaturesOut=selectedFeatureNames,
            )
            targetsScaledAtWriteTime = bool(
                writeTargetNorm != "none"
                or args.scaleTargetToUnitRange
                or writeLogTransform
                or writeScaleNorm
            )
            meta = {
                "tfRecordFilenames": tfRecordFilenames,
                "traindataContainerListLength": traindataContainerListLength,
                "nr_samples_list": nr_samples_list,
                "storedFeatures": storedFeatures,
                "nr_factors": nr_factors,
                "inputMode": inputMode,
                "windowMode": windowMode,
                "gridStride": args.gridStride,
                "binSize": args.binSize,
                "windowSize": args.windowSize,
                "targetNorm": writeTargetNorm,
                "logpNorm": (writeTargetNorm != "none"),
                "rawTargetMode": (writeTargetNorm == "none" and resolvedTargetRange is None),
                "targetsScaledAtWriteTime": targetsScaledAtWriteTime,
                "logTransformTarget": args.logTransformTarget,
                "flankPadChromosomes": args.flankPadChromosomes,
                "flankPadMaxBins": args.flankPadMaxBins,
                "flankPadMinRatio": args.flankPadMinRatio,
                "padShortChromosomes": bool(args.padShortChromosomes),
                "minTargetCoverage": float(args.minTargetCoverage),
                "flipSamples": bool(args.flipSamples),
                "scaleFeatures": bool(args.noScaleNorm),
                "filterEmptyWindows": args.filterEmptyWindows,
                "featureSet": featureSet,
                "includeIndicators": includeIndicators,
                "excludeFeatures": excludeFeatures,
                "selectedFeatureNames": selectedFeatureNames,
                "selectedFeatureCount": len(selectedFeatureNames),
                "usePairFeatures": usePairFeatures,
                "modelType": modelType,
                "species": speciesTag,
                "lossMode": lossCfg["lossMode"],
                "lossWeightPixel": lossCfg["lossWeightPixel"],
                "foregroundLossWeight": lossCfg["foregroundLossWeight"],
                "bgL1Weight": lossCfg["bgL1Weight"],
                "dropout": args.dropout,
                "earlyStoppingPatience": args.earlyStoppingPatience,
                "seed": randomSeed,
                "created_at": datetime.utcnow().isoformat()
            }
            if modelType == "cgan":
                meta.update({
                    "lossTypePixel": lossCfg["lossTypePixel"],
                    "underpredBoost": lossCfg["underpredBoost"],
                    "lossWeightDiscriminator": float(args.lossWeightDiscriminator),
                    "lossWeightAdversarial": float(args.lossWeightAdversarial),
                    "lossWeightTV": float(args.lossWeightTV),
                    "learningRateGenerator": float(args.learningRate),
                    "learningRateDiscriminator": float(args.learningRateDiscriminator),
                })
            else:
                meta.update({
                    "peakLossWeight": lossCfg["peakLossWeight"],
                    "x0LossWeight": lossCfg["x0LossWeight"],
                    "leakyClipSlope": lossCfg["leakyClipSlope"],
                    "timesteps": int(args.timesteps),
                    "sampleSteps": int(args.sampleSteps),
                })
            outfile = os.path.join(args.outputFolder, "hicgan_metadata.pkl")
            with open(outfile, "wb") as f:
                pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)
            log.info("[MAIN] Saved metadata to %s", outfile)
            print(f"Saved metadata to {outfile}")
        if (args.trainOnly and not args.createDataOnly) or (not args.createDataOnly and not args.trainOnly):
            if args.trainOnly:
                meta = loaded_meta
                tfRecordFilenames = meta["tfRecordFilenames"]
                traindataContainerListLength = meta["traindataContainerListLength"]
                nr_samples_list = meta["nr_samples_list"]
                storedFeatures = meta["storedFeatures"]
                nr_factors = meta["nr_factors"]
                inputMode = meta.get("inputMode", inputMode)
                windowMode = meta.get("windowMode", windowMode)
                featureSet = meta.get("featureSet", featureSet)
                includeIndicators = meta.get("includeIndicators", includeIndicators)
                excludeFeatures = meta.get("excludeFeatures", excludeFeatures)
                usePairFeatures = meta.get("usePairFeatures", usePairFeatures)
                modelType = meta.get("modelType", modelType)
                if "windowSize" in meta and meta["windowSize"] is not None:
                    args.windowSize = int(meta["windowSize"])
                if not args.logTransformTarget and meta.get("logTransformTarget"):
                    args.logTransformTarget = bool(meta["logTransformTarget"])
            eff_raw_target = bool(
                meta.get("rawTargetMode", False)
                or (meta.get("targetNorm") == "none" and not meta.get("targetsScaledAtWriteTime", False))
            )
            training(
                pTfRecordFilenames=tfRecordFilenames,
                pLengthTrainDataContainerList=traindataContainerListLength,
                pWindowSize=args.windowSize,
                pOutputFolder=args.outputFolder,
                pEpochs=args.epochs,
                pLossWeightPixel=lossCfg["lossWeightPixel"],
                pLearningRate=args.learningRate,
                pBeta1=args.beta1,
                pFigureFileFormat=args.figureFileFormat,
                pPlotFrequency=args.plotFrequency,
                pFlipSamples=args.flipSamples,
                pScope=scope,
                pBatchSize=args.batchSize,
                pRecordSize=args.recordSize,
                pStoredFeaturesDict=storedFeatures,
                pNumberSamplesList=nr_samples_list,
                pNumberOfFactors=nr_factors,
                pResume=args.resume,
                pMixedPrecision=args.mixedPrecision,
                pValidationSteps=args.validationSteps,
                pTargetValueRange=resolvedTargetRange,
                pInputMode=inputMode,
                pWindowMode=windowMode,
                pLogTransformTarget=args.logTransformTarget,
                pForegroundLossWeight=lossCfg["foregroundLossWeight"],
                pPeakLossWeight=lossCfg.get("peakLossWeight", 10.0),
                pX0LossWeight=lossCfg.get("x0LossWeight", 1.0),
                pBgL1Weight=lossCfg["bgL1Weight"],
                pLeakyClipSlope=lossCfg.get("leakyClipSlope", 0.25),
                pDropout=args.dropout,
                pEarlyStoppingPatience=args.earlyStoppingPatience,
                pUsePairFeatures=usePairFeatures,
                pTimesteps=args.timesteps,
                pSampleSteps=args.sampleSteps,
                pLossMode=lossCfg["lossMode"],
                pRawTargetMode=eff_raw_target,
                pModelType=modelType,
                pLossWeightDiscriminator=args.lossWeightDiscriminator,
                pLossWeightAdversarial=args.lossWeightAdversarial,
                pLossTypePixel=lossCfg.get("lossTypePixel", "L1"),
                pLossWeightTV=args.lossWeightTV,
                pLearningRateDiscriminator=args.learningRateDiscriminator,
                pUnderpredBoost=lossCfg.get("underpredBoost", 1.5),
            )
        if not args.keepTFRecords and ((args.trainOnly and not args.createDataOnly) or (not args.createDataOnly and not args.trainOnly)):
            delete_model_files(pTFRecordFiles=tfRecordFilenames)


if __name__ == "__main__":
    main()