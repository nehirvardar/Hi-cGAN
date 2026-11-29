import csv
import glob
import gzip
import logging
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz

log = logging.getLogger(__name__)

_NS_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_NS_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_BIN_CACHE_VERSION = 2

# Memory-level cache so repeated chromosome lookups within a process do not touch disk
_BIN_CACHE_MEM: Dict[str, Dict[str, np.ndarray]] = {}
_PAIR_CACHE_MEM: Dict[Tuple[str, str], csr_matrix] = {}


def _resolve_candidate_pack_path(pPath: str) -> str:
    if os.path.exists(pPath):
        return pPath
    norm = os.path.normpath(pPath)
    norm_l = norm.lower()
    base = os.path.basename(norm_l)
    # Only fall back for legacy human 250kb folder alias (feature_paketi*);
    # never redirect explicit mouse or explicit resolution (50kb / 100kb / etc.) paths.
    has_other_res = bool(re.search(r"(?:^|[_\-/\\])(?!250\s*k)\d+\s*(?:kb|k|mb|bp)(?:[_\-/\\]|$)", norm_l))
    if (
        base.startswith("feature_paket")
        and not has_other_res
        and not any(tok in norm_l for tok in ("mouse", "mm10", "mm39"))
    ):
        parent = os.path.dirname(norm) or "."
        alt = os.path.join(parent, "feature_pack")
        if os.path.exists(alt):
            return alt
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        for rel in (("data", "human", "250kb", "feature_pack"), ("data", "human", "feature_pack"), ("data", "feature_pack")):
            alt_repo = os.path.join(repo_root, *rel)
            if os.path.exists(alt_repo):
                return alt_repo
    return pPath


def _find_bin_source(pack_dir: str) -> Optional[str]:
    for fname in ("bin_features.tsv.gz", "bin_features.tsv", "bin_features.xlsx"):
        p = os.path.join(pack_dir, fname)
        if os.path.exists(p):
            return p
    return None


def _find_pair_source(pack_dir: str) -> Optional[str]:
    for fname in ("pair_features.tsv.gz", "pair_features.tsv", "pair_features.xlsx"):
        p = os.path.join(pack_dir, fname)
        if os.path.exists(p):
            return p
    return None


def has_pair_features_source(pPath: Optional[str]) -> bool:
    """Return True if a feature pack provides 2D pair features (.tsv.gz, .tsv, .xlsx, or cached .npz)."""
    if not pPath or not isinstance(pPath, str):
        return False
    pack_dir = resolve_feature_pack_dir(pPath)
    if _find_pair_source(pack_dir) is not None:
        return True
    return bool(glob.glob(os.path.join(pack_dir, "_cache", "pair_kmer7_chr*.npz")))


def is_feature_pack_source(pPath: Optional[str]) -> bool:
    """Return True if pPath points to a feature_pack directory or its .tsv.gz/.tsv/.xlsx/.csv files."""
    if not pPath or not isinstance(pPath, str):
        return False
    pPath = _resolve_candidate_pack_path(pPath)
    if os.path.isdir(pPath):
        for fname in (
            "bin_features.tsv.gz",
            "bin_features.tsv",
            "bin_features.xlsx",
            "feature_tiers.csv",
        ):
            if os.path.exists(os.path.join(pPath, fname)):
                return True
        if os.path.exists(os.path.join(pPath, "_cache", "bin_features_cache.npz")):
            return True
        return False
    if os.path.isfile(pPath):
        base = os.path.basename(pPath).lower()
        return base in (
            "bin_features.tsv.gz",
            "bin_features.tsv",
            "bin_features.xlsx",
            "pair_features.tsv.gz",
            "pair_features.tsv",
            "pair_features.xlsx",
            "feature_tiers.csv",
        )
    return False


def resolve_feature_pack_dir(pPath: str) -> str:
    """Return the directory containing the feature pack files."""
    pPath = _resolve_candidate_pack_path(pPath)
    if os.path.isfile(pPath):
        return os.path.dirname(os.path.abspath(pPath))
    return os.path.abspath(pPath)


def _col_letters_to_idx(cell_ref: str) -> int:
    idx = 0
    for ch in cell_ref:
        if ch.isalpha():
            idx = idx * 26 + (ord(ch.upper()) - 64)
        else:
            break
    return idx - 1


def _list_xlsx_sheets(zf: zipfile.ZipFile) -> List[Tuple[str, str]]:
    """Return list of (sheet_name, zip_member_path) in workbook order."""
    wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
    rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    rel_map = {}
    for rel in rels_root:
        r_id = rel.attrib.get("Id")
        target = rel.attrib.get("Target", "")
        if r_id and target:
            target = target.lstrip("/")
            if not target.startswith("xl/"):
                target = "xl/" + target
            rel_map[r_id] = target

    sheets = []
    for sh in wb_root.findall(f".//{_NS_MAIN}sheet"):
        name = sh.attrib.get("name", "")
        r_id = sh.attrib.get(f"{_NS_REL}id", "")
        target = rel_map.get(r_id, "")
        if name and target:
            sheets.append((name, target))
    return sheets


def _parse_bin_sheet_xml(zf: zipfile.ZipFile, member_path: str) -> Tuple[List[str], List[str], np.ndarray, np.ndarray]:
    """
    Parse one worksheet of bin_features.xlsx using streaming ET.iterparse.
    Returns (chroms, feat_headers, matrix_bin_indices, feat_matrix_float64).
    """
    tag_row = _NS_MAIN + "row"
    tag_c = _NS_MAIN + "c"
    tag_v = _NS_MAIN + "v"
    tag_is = _NS_MAIN + "is"
    tag_t = _NS_MAIN + "t"

    headers: List[str] = []
    chroms: List[str] = []
    bin_indices: List[int] = []
    rows_data: List[List[float]] = []
    n_cols = 0

    with zf.open(member_path) as f:
        for _, elem in ET.iterparse(f, events=("end",)):
            if elem.tag != tag_row:
                continue
            r_idx = int(elem.attrib.get("r", "0"))
            if r_idx == 1:
                col_dict = {}
                for c in elem.findall(tag_c):
                    c_idx = _col_letters_to_idx(c.attrib.get("r", "A1"))
                    val = None
                    v_el = c.find(tag_v)
                    if v_el is not None and v_el.text is not None:
                        val = v_el.text
                    else:
                        is_el = c.find(tag_is)
                        if is_el is not None:
                            t_el = is_el.find(tag_t)
                            if t_el is not None and t_el.text is not None:
                                val = t_el.text
                    col_dict[c_idx] = val or ""
                n_cols = max(col_dict.keys()) + 1 if col_dict else 0
                headers = [col_dict.get(i, "") for i in range(n_cols)]
            else:
                n_feat = max(0, n_cols - 5)
                feat_row = [np.nan] * n_feat
                chrom_val = ""
                m_bin_idx = r_idx - 2
                for c in elem.findall(tag_c):
                    c_idx = _col_letters_to_idx(c.attrib.get("r", "A1"))
                    t_attr = c.attrib.get("t", "n")
                    val_str = None
                    if t_attr == "inlineStr":
                        is_el = c.find(tag_is)
                        if is_el is not None:
                            t_el = is_el.find(tag_t)
                            if t_el is not None:
                                val_str = t_el.text
                    else:
                        v_el = c.find(tag_v)
                        if v_el is not None:
                            val_str = v_el.text
                    if val_str is None or val_str == "":
                        continue
                    if c_idx == 0:
                        chrom_val = str(val_str).strip()
                        if chrom_val.endswith(".0"):
                            chrom_val = chrom_val[:-2]
                        if chrom_val.lower().startswith("chr"):
                            chrom_val = chrom_val[3:]
                    elif c_idx == 4:
                        try:
                            m_bin_idx = int(float(val_str))
                        except ValueError:
                            pass
                    elif c_idx >= 5 and (c_idx - 5) < n_feat:
                        try:
                            feat_row[c_idx - 5] = float(val_str)
                        except ValueError:
                            pass
                chroms.append(chrom_val)
                bin_indices.append(m_bin_idx)
                rows_data.append(feat_row)
            elem.clear()

    feat_headers = headers[5:] if len(headers) > 5 else []
    feat_arr = np.asarray(rows_data, dtype=np.float64)
    return chroms, feat_headers, np.asarray(bin_indices, dtype=np.int32), feat_arr


def _normalize_feature_column(col: np.ndarray) -> np.ndarray:
    """
    Normalize a 1D feature column (with possible NaNs) to [0.0, 1.0].
    Applies log1p first for non-negative skewed count/signal/length columns.
    """
    valid_mask = np.isfinite(col)
    if not np.any(valid_mask):
        return np.zeros_like(col, dtype=np.float32)

    valid_vals = col[valid_mask]
    c_min = float(np.min(valid_vals))
    c_max = float(np.max(valid_vals))

    out = np.where(valid_mask, col, 0.0).astype(np.float64)
    # Apply log1p for non-negative columns whose range exceeds [0, 2]
    if c_min >= 0.0 and c_max > 2.0:
        out = np.log1p(np.maximum(out, 0.0))

    o_min = float(np.min(out))
    o_max = float(np.max(out))
    if o_max > o_min + 1e-12:
        out = (out - o_min) / (o_max - o_min)
    else:
        out = np.zeros_like(out)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _normalize_chrom_name(val: str) -> str:
    ch = str(val).strip()
    if ch.endswith(".0"):
        ch = ch[:-2]
    if ch.lower().startswith("chr"):
        ch = ch[3:]
    return ch


def _read_feature_tiers_meta(tiers_path: str) -> Dict[Tuple[str, str], Dict[str, str]]:
    tiers_meta: Dict[Tuple[str, str], Dict[str, str]] = {}
    if not os.path.exists(tiers_path):
        return tiers_meta
    with open(tiers_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            loc = (row.get("location") or row.get("sheet") or "").strip()
            sh = loc.split("/")[-1].strip() if "/" in loc else loc
            col = (
                row.get("feature")
                or row.get("feature_name")
                or row.get("column_name")
                or row.get("column")
                or ""
            ).strip()
            row_type = (row.get("type") or row.get("category") or "").strip().lower()
            if col and row_type != "id":
                row_copy = dict(row)
                if sh and not row_copy.get("_resolved_sheet"):
                    row_copy["_resolved_sheet"] = sh
                tiers_meta[(sh, col)] = row_copy
                tiers_meta[("", col)] = row_copy
    return tiers_meta


def _parse_bin_tsv(
    tsv_path: str,
    tiers_meta: Dict[Tuple[str, str], Dict[str, str]],
) -> Tuple[List[str], List[str], List[str], np.ndarray, np.ndarray]:
    """
    Parse bin_features.tsv or bin_features.tsv.gz.
    Returns (chroms, feat_headers, feat_sheets, bin_indices, feat_matrix_float64).
    """
    opener = gzip.open if tsv_path.lower().endswith(".gz") else open
    id_col_names = {"chrom", "chr", "chromosome", "start", "end", "bin", "matrix_bin_index"}
    nan_tokens = {"", "na", "nan", "null", "none"}

    chroms: List[str] = []
    bin_indices: List[int] = []
    rows_data: List[List[float]] = []
    chrom_counters: Dict[str, int] = {}

    with opener(tsv_path, "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        headers = next(reader, None)
        if not headers:
            raise ValueError(f"Empty TSV file: {tsv_path}")
        headers = [h.strip() for h in headers]
        lower_headers = [h.lower() for h in headers]

        if "chrom" in lower_headers:
            chrom_col = lower_headers.index("chrom")
        elif "chr" in lower_headers:
            chrom_col = lower_headers.index("chr")
        elif "chromosome" in lower_headers:
            chrom_col = lower_headers.index("chromosome")
        else:
            chrom_col = 0

        mbin_col = lower_headers.index("matrix_bin_index") if "matrix_bin_index" in lower_headers else None

        feat_col_indices: List[int] = []
        feat_headers: List[str] = []
        for idx, h in enumerate(headers):
            hl = h.lower()
            if not h:
                continue
            if idx == chrom_col or idx == mbin_col or hl in id_col_names:
                continue
            feat_col_indices.append(idx)
            feat_headers.append(h)

        n_feat = len(feat_col_indices)
        for row in reader:
            if not row or all(not c.strip() for c in row):
                continue
            ch_raw = row[chrom_col] if chrom_col < len(row) else ""
            ch = _normalize_chrom_name(ch_raw)
            if not ch:
                continue
            if mbin_col is not None and mbin_col < len(row) and row[mbin_col].strip() != "":
                try:
                    m_bin = int(float(row[mbin_col].strip()))
                except ValueError:
                    m_bin = chrom_counters.get(ch, 0)
            else:
                m_bin = chrom_counters.get(ch, 0)
            chrom_counters[ch] = max(chrom_counters.get(ch, 0), m_bin + 1)

            feat_row = [np.nan] * n_feat
            for out_j, col_idx in enumerate(feat_col_indices):
                if col_idx >= len(row):
                    continue
                val_s = row[col_idx].strip()
                if val_s.lower() in nan_tokens:
                    continue
                try:
                    feat_row[out_j] = float(val_s)
                except ValueError:
                    pass
            chroms.append(ch)
            bin_indices.append(m_bin)
            rows_data.append(feat_row)

    feat_sheets: List[str] = []
    for col_name in feat_headers:
        meta = tiers_meta.get(("", col_name), {})
        sh_name = str(meta.get("_resolved_sheet") or meta.get("sheet") or "tsv").strip()
        if "/" in sh_name:
            sh_name = sh_name.split("/")[-1].strip()
        feat_sheets.append(sh_name or "tsv")

    feat_arr = np.asarray(rows_data, dtype=np.float64)
    return chroms, feat_headers, feat_sheets, np.asarray(bin_indices, dtype=np.int32), feat_arr


def load_or_build_bin_features_cache(pPackDir: str) -> Dict[str, np.ndarray]:
    """
    Load cached normalized 1D bin features from <pPackDir>/_cache/bin_features_cache.npz,
    or build the cache from bin_features.tsv.gz/.tsv/.xlsx and feature_tiers.csv if needed.
    """
    pack_dir = resolve_feature_pack_dir(pPackDir)
    if pack_dir in _BIN_CACHE_MEM:
        return _BIN_CACHE_MEM[pack_dir]

    cache_dir = os.path.join(pack_dir, "_cache")
    cache_path = os.path.join(cache_dir, "bin_features_cache.npz")
    bin_src = _find_bin_source(pack_dir)
    tiers_path = os.path.join(pack_dir, "feature_tiers.csv")

    if os.path.exists(cache_path):
        if bin_src is None:
            # Synthetic test caches without raw source files are loaded directly as-is
            with np.load(cache_path, allow_pickle=False) as data:
                result = {k: data[k] for k in data.files}
            _BIN_CACHE_MEM[pack_dir] = result
            return result

        cache_mtime = os.path.getmtime(cache_path)
        src_mtime = os.path.getmtime(bin_src)
        tiers_mtime = os.path.getmtime(tiers_path) if os.path.exists(tiers_path) else 0.0
        if cache_mtime >= max(src_mtime, tiers_mtime):
            with np.load(cache_path, allow_pickle=False) as data:
                c_ver = int(data["cache_version"]) if "cache_version" in data.files else 0
                if c_ver >= _BIN_CACHE_VERSION:
                    result = {k: data[k] for k in data.files}
                    _BIN_CACHE_MEM[pack_dir] = result
                    return result

    if bin_src is None:
        raise FileNotFoundError(
            f"bin_features.tsv.gz / bin_features.tsv / bin_features.xlsx not found in feature pack directory: {pack_dir}"
        )

    log.info("Building 1D bin_features cache from %s ...", bin_src)
    os.makedirs(cache_dir, exist_ok=True)

    tiers_meta = _read_feature_tiers_meta(tiers_path)

    all_feat_names: List[str] = []
    all_feat_sheets: List[str] = []
    all_feat_tiers: List[str] = []
    all_feat_rep: List[str] = []
    all_feat_cell: List[str] = []
    raw_feat_blocks: List[np.ndarray] = []

    ref_chroms: Optional[List[str]] = None
    ref_bin_indices: Optional[np.ndarray] = None

    if bin_src.lower().endswith((".tsv.gz", ".tsv")):
        chroms, feat_headers, feat_sheets, bin_indices, feat_arr = _parse_bin_tsv(bin_src, tiers_meta)
        ref_chroms = chroms
        ref_bin_indices = bin_indices
        raw_feat_blocks.append(feat_arr)
        for col_name, sh_name in zip(feat_headers, feat_sheets):
            meta = tiers_meta.get((sh_name, col_name)) or tiers_meta.get(("", col_name), {})
            all_feat_names.append(col_name)
            all_feat_sheets.append(sh_name)
            all_feat_tiers.append(str(meta.get("tier", "0")).strip())
            all_feat_rep.append(str(meta.get("representative", "yes")).strip().lower())
            all_feat_cell.append(str(meta.get("cell_line", "none")).strip())
    else:
        with zipfile.ZipFile(bin_src, "r") as zf:
            sheets = _list_xlsx_sheets(zf)
            for sh_name, member_path in sheets:
                chroms, feat_headers, bin_indices, feat_arr = _parse_bin_sheet_xml(zf, member_path)
                if ref_chroms is None:
                    ref_chroms = chroms
                    ref_bin_indices = bin_indices
                raw_feat_blocks.append(feat_arr)
                for col_name in feat_headers:
                    meta = tiers_meta.get((sh_name, col_name)) or tiers_meta.get(("", col_name), {})
                    all_feat_names.append(col_name)
                    all_feat_sheets.append(sh_name)
                    all_feat_tiers.append(str(meta.get("tier", "0")).strip())
                    all_feat_rep.append(str(meta.get("representative", "yes")).strip().lower())
                    all_feat_cell.append(str(meta.get("cell_line", "none")).strip())

    raw_all = np.concatenate(raw_feat_blocks, axis=1) if len(raw_feat_blocks) > 1 else raw_feat_blocks[0]
    name_to_idx = {n: i for i, n in enumerate(all_feat_names)}
    n_bins = raw_all.shape[0]

    # Normalize each feature column globally to [0, 1]
    norm_cols = [_normalize_feature_column(raw_all[:, j]) for j in range(raw_all.shape[1])]

    # Dynamically construct binary presence/missingness indicators ONLY for source columns present in this pack
    for col_cand in (
        "gencode_protein_coding_count",
        "pc_gene_count",
        "refseq_mean_gene_transcript_length_nt",
        "mean_gene_length",
    ):
        if col_cand in name_to_idx:
            raw_col = raw_all[:, name_to_idx[col_cand]]
            if col_cand.endswith("_count"):
                ind_pc = (np.nan_to_num(raw_col, nan=0.0) > 0).astype(np.float32)
            else:
                ind_pc = np.isfinite(raw_col).astype(np.float32)
            norm_cols.append(ind_pc)
            all_feat_names.append("ind_has_pc_gene")
            all_feat_sheets.append("indicator")
            all_feat_tiers.append("0")
            all_feat_rep.append("yes")
            all_feat_cell.append("none")
            break

    for col_cand in ("mirna_expr_sum_log1p_cpm", "mesc_mirna_expr_sum_log1p_cpm", "mirna_mean_log2expr"):
        if col_cand in name_to_idx:
            c_idx = name_to_idx[col_cand]
            ind_mirna = np.isfinite(raw_all[:, c_idx]).astype(np.float32)
            norm_cols.append(ind_mirna)
            all_feat_names.append("ind_has_mirna_expr")
            all_feat_sheets.append("indicator")
            all_feat_tiers.append("0")
            all_feat_rep.append("yes")
            all_feat_cell.append(all_feat_cell[c_idx] if all_feat_cell[c_idx] else "none")
            break

    for col_cand in ("hela_mean_cytoplasm_TPM", "hela_mapped_genes", "hela_rnapii_chip_signal"):
        if col_cand in name_to_idx:
            raw_col = raw_all[:, name_to_idx[col_cand]]
            if "mapped_genes" in col_cand:
                ind_hela = (np.nan_to_num(raw_col, nan=0.0) > 0).astype(np.float32)
            else:
                ind_hela = np.isfinite(raw_col).astype(np.float32)
            norm_cols.append(ind_hela)
            all_feat_names.append("ind_has_hela_data")
            all_feat_sheets.append("indicator")
            all_feat_tiers.append("0")
            all_feat_rep.append("yes")
            all_feat_cell.append("HeLa")
            break

    features_norm = np.stack(norm_cols, axis=1).astype(np.float32)

    result = {
        "cache_version": np.asarray(_BIN_CACHE_VERSION, dtype=np.int32),
        "chroms": np.asarray(ref_chroms, dtype="<U8"),
        "matrix_bin_index": ref_bin_indices if ref_bin_indices is not None else np.arange(n_bins, dtype=np.int32),
        "feature_names": np.asarray(all_feat_names, dtype="<U64"),
        "feature_sheets": np.asarray(all_feat_sheets, dtype="<U32"),
        "feature_tiers": np.asarray(all_feat_tiers, dtype="<U8"),
        "feature_rep": np.asarray(all_feat_rep, dtype="<U8"),
        "feature_cell_line": np.asarray(all_feat_cell, dtype="<U32"),
        "features_norm": features_norm,
    }
    np.savez_compressed(cache_path, **result)
    _BIN_CACHE_MEM[pack_dir] = result
    log.info("Saved 1D bin_features cache (%d bins, %d features) to %s", n_bins, features_norm.shape[1], cache_path)
    return result


def parse_exclude_features(pExcludeFeatures: Optional[Union[str, Sequence[str]]]) -> List[str]:
    """Normalize comma-separated string or sequence of excluded feature names into a clean list."""
    if pExcludeFeatures is None:
        return []
    if isinstance(pExcludeFeatures, str):
        raw_items = pExcludeFeatures.split(",")
    else:
        raw_items = list(pExcludeFeatures)
    out: List[str] = []
    seen = set()
    for item in raw_items:
        tok = str(item).strip()
        if tok and tok.lower() not in seen:
            seen.add(tok.lower())
            out.append(tok)
    return out


def select_feature_columns(
    pCacheData: Dict[str, np.ndarray],
    pFeatureSet: Union[str, Sequence[str]] = "core_shared",
    pIncludeIndicators: bool = False,
    pExcludeFeatures: Optional[Union[str, Sequence[str]]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Resolve a featureSet preset or custom list of sheet/column names into column indices and names.

    Supported presets:
      - "core_shared" (default): representative == "yes" in tiers 1-2 excluding HeLa, m6A (gse65380), and total_rna_seq
      - "representative": representative == "yes" across all sheets
      - "direct": all columns from the 'direct' sheet
      - "tier1_2": representative == "yes" columns in tiers 0, 1, 2
      - "gm12878": representative == "yes" columns excluding HeLa
      - "hela": representative == "yes" columns excluding GM12878
      - "all": all feature columns
      - Custom comma-separated string or sequence of sheet names or feature column names.
    """
    names = [str(x) for x in pCacheData["feature_names"]]
    sheets = [str(x) for x in pCacheData["feature_sheets"]]
    tiers = [str(x) for x in pCacheData["feature_tiers"]]
    reps = [str(x) for x in pCacheData["feature_rep"]]
    cells = [str(x) for x in pCacheData["feature_cell_line"]]

    if isinstance(pFeatureSet, str):
        preset = pFeatureSet.strip().lower()
    else:
        preset = ""

    selected_idx: List[int] = []

    if preset in ("core_shared", "core", "shared", "default", ""):
        for i, (nm, sh, tr, rep, cell) in enumerate(zip(names, sheets, tiers, reps, cells)):
            nm_l = nm.lower()
            cell_l = cell.lower()
            if sh == "indicator":
                if pIncludeIndicators and "hela" not in cell_l and "hela" not in nm_l:
                    selected_idx.append(i)
                continue
            if (
                rep == "yes"
                and tr.startswith(("1", "2"))
                and "hela" not in cell_l
                and "hela" not in nm_l
                and "m6a" not in nm_l
                and "gse65380" not in nm_l
                and "total_rna_seq" not in nm_l
            ):
                selected_idx.append(i)
    elif preset in ("representative", "rep"):
        for i, (sh, rep) in enumerate(zip(sheets, reps)):
            if sh == "indicator":
                if pIncludeIndicators:
                    selected_idx.append(i)
            elif rep == "yes":
                selected_idx.append(i)
    elif preset == "direct":
        for i, (sh, cell) in enumerate(zip(sheets, cells)):
            if sh == "direct":
                selected_idx.append(i)
            elif sh == "indicator" and pIncludeIndicators and "hela" not in cell.lower():
                selected_idx.append(i)
    elif preset in ("tier1_2", "tier12", "tier0_1_2"):
        for i, (sh, rep, tr) in enumerate(zip(sheets, reps, tiers)):
            if sh == "indicator":
                if pIncludeIndicators:
                    selected_idx.append(i)
            elif rep == "yes" and tr.startswith(("0", "1", "2")):
                selected_idx.append(i)
    elif preset == "gm12878":
        for i, (sh, rep, cell) in enumerate(zip(sheets, reps, cells)):
            if "hela" in cell.lower():
                continue
            if sh == "indicator":
                if pIncludeIndicators:
                    selected_idx.append(i)
            elif rep == "yes":
                selected_idx.append(i)
    elif preset == "hela":
        for i, (sh, rep, cell) in enumerate(zip(sheets, reps, cells)):
            if "gm12878" in cell.lower():
                continue
            if sh == "indicator":
                if pIncludeIndicators:
                    selected_idx.append(i)
            elif rep == "yes":
                selected_idx.append(i)
    elif preset == "all":
        for i, sh in enumerate(sheets):
            if sh == "indicator" and not pIncludeIndicators:
                continue
            selected_idx.append(i)
    else:
        # Custom comma-separated tokens (either sheet names or feature column names)
        if isinstance(pFeatureSet, str):
            tokens = [t.strip() for t in pFeatureSet.split(",") if t.strip()]
        else:
            tokens = [str(t).strip() for t in pFeatureSet if str(t).strip()]
        token_set_lower = {t.lower() for t in tokens}
        for i, (nm, sh) in enumerate(zip(names, sheets)):
            if nm.lower() in token_set_lower or sh.lower() in token_set_lower:
                selected_idx.append(i)
        if pIncludeIndicators:
            for i, sh in enumerate(sheets):
                if sh == "indicator" and i not in selected_idx:
                    selected_idx.append(i)

    excl_list = parse_exclude_features(pExcludeFeatures)
    if excl_list:
        excl_lower = {e.lower() for e in excl_list}
        selected_idx = [
            i for i in selected_idx
            if names[i].lower() not in excl_lower and sheets[i].lower() not in excl_lower
        ]

    if not selected_idx:
        raise ValueError(
            f"No features matched featureSet={pFeatureSet!r} (exclude={excl_list!r}). "
            f"Valid presets: 'core_shared', 'representative', 'direct', 'tier1_2', 'gm12878', 'hela', 'all', "
            f"or sheet/column names."
        )

    idx_arr = np.asarray(selected_idx, dtype=np.int32)
    sel_names = [names[i] for i in selected_idx]
    return idx_arr, sel_names


def get_chrom_bin_features(
    pPackDir: str,
    pChrom: str,
    pFeatureSet: Union[str, Sequence[str]] = "core_shared",
    pNumBins: Optional[int] = None,
    pIncludeIndicators: bool = False,
    pExcludeFeatures: Optional[Union[str, Sequence[str]]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Return (features_array, feature_names) for chromosome pChrom.
    features_array has shape (n_bins, n_selected_features) and dtype float32.
    """
    cache_data = load_or_build_bin_features_cache(pPackDir)
    sel_idx, sel_names = select_feature_columns(
        cache_data,
        pFeatureSet=pFeatureSet,
        pIncludeIndicators=pIncludeIndicators,
        pExcludeFeatures=pExcludeFeatures,
    )

    chrom_norm = _normalize_chrom_name(pChrom)

    chroms = cache_data["chroms"]
    mask = chroms == chrom_norm
    if not np.any(mask):
        raise ValueError(f"Chromosome {pChrom!r} (normalized: {chrom_norm!r}) not found in feature pack {pPackDir}")

    bin_idx = cache_data["matrix_bin_index"][mask]
    feat_sub = cache_data["features_norm"][mask][:, sel_idx]

    # Sort by matrix_bin_index to guarantee exact 0..N-1 bin alignment
    order = np.argsort(bin_idx, kind="stable")
    feat_sub = feat_sub[order].astype(np.float32)

    if pNumBins is not None and feat_sub.shape[0] != pNumBins:
        if feat_sub.shape[0] > pNumBins:
            feat_sub = feat_sub[:pNumBins]
        else:
            pad = np.zeros((pNumBins - feat_sub.shape[0], feat_sub.shape[1]), dtype=np.float32)
            feat_sub = np.concatenate([feat_sub, pad], axis=0)

    return feat_sub, sel_names


def describe_feature_pack(
    pPackDir: str,
    pFeatureSet: Union[str, Sequence[str]] = "core_shared",
    pIncludeIndicators: bool = False,
    pExcludeFeatures: Optional[Union[str, Sequence[str]]] = None,
) -> Dict[str, object]:
    """Inspect a feature pack and return resolved source files, chromosomes, and selected feature columns."""
    pack_dir = resolve_feature_pack_dir(pPackDir)
    cache_data = load_or_build_bin_features_cache(pack_dir)
    sel_idx, sel_names = select_feature_columns(
        cache_data,
        pFeatureSet=pFeatureSet,
        pIncludeIndicators=pIncludeIndicators,
        pExcludeFeatures=pExcludeFeatures,
    )
    chroms_unique = sorted(
        {str(c) for c in cache_data["chroms"]},
        key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
    )
    bin_src = _find_bin_source(pack_dir)
    pair_src = _find_pair_source(pack_dir)
    return {
        "pack_dir": pack_dir,
        "bin_source": bin_src,
        "pair_source": pair_src,
        "has_pair_features": has_pair_features_source(pack_dir),
        "n_bins_total": int(len(cache_data["chroms"])),
        "n_features_total": int(cache_data["features_norm"].shape[1]),
        "n_features_selected": int(len(sel_idx)),
        "selected_features": list(sel_names),
        "feature_set": pFeatureSet,
        "include_indicators": bool(pIncludeIndicators),
        "exclude_features": parse_exclude_features(pExcludeFeatures),
        "chromosomes": chroms_unique,
    }


_PAIR_ROW_RE = re.compile(
    r'<row r="\d+"><c [^>]*>(?:<is><t>([^<]+)</t></is>|<v>([^<]+)</v>)</c>'
    r'<c [^>]*><v>(\d+)</v></c><c [^>]*><v>(\d+)</v></c><c [^>]*><v>([^<]+)</v></c></row>'
)


def _build_all_pair_feature_caches(pPackDir: str) -> None:
    """
    Parse pair_features.tsv.gz/.tsv/.xlsx once and save per-chromosome symmetric CSR .npz matrices
    in <pPackDir>/_cache/pair_kmer7_chr{chrom}.npz.
    """
    pack_dir = resolve_feature_pack_dir(pPackDir)
    pair_src = _find_pair_source(pack_dir)
    if pair_src is None:
        raise FileNotFoundError(
            f"pair_features.tsv.gz / pair_features.tsv / pair_features.xlsx not found in feature pack directory: {pack_dir}"
        )

    cache_dir = os.path.join(pack_dir, "_cache")
    os.makedirs(cache_dir, exist_ok=True)

    # Determine per-chromosome bin counts from bin_features cache
    bin_cache = load_or_build_bin_features_cache(pack_dir)
    chroms_arr = bin_cache["chroms"]
    unique_chroms, counts = np.unique(chroms_arr, return_counts=True)
    chrom_n_bins = {str(ch): int(cnt) for ch, cnt in zip(unique_chroms, counts)}

    log.info("Building 2D pair_features (kmer7_revcomp_cosine) CSR cache from %s ...", pair_src)
    rows_by_chrom: Dict[str, List[int]] = {ch: [] for ch in chrom_n_bins}
    cols_by_chrom: Dict[str, List[int]] = {ch: [] for ch in chrom_n_bins}
    vals_by_chrom: Dict[str, List[float]] = {ch: [] for ch in chrom_n_bins}

    if pair_src.lower().endswith((".tsv.gz", ".tsv")):
        opener = gzip.open if pair_src.lower().endswith(".gz") else open
        with opener(pair_src, "rt", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f, delimiter="\t")
            first_row = next(reader, None)
            c_idx, i_idx, j_idx, v_idx = 0, 1, 2, 3
            rows_iter = reader
            if first_row is not None:
                # Detect header vs data row
                is_header = False
                if len(first_row) >= 3:
                    try:
                        int(float(first_row[1].strip()))
                    except ValueError:
                        is_header = True
                if is_header:
                    hdr_l = [h.strip().lower() for h in first_row]
                    for cand in ("chrom", "chr", "chromosome"):
                        if cand in hdr_l:
                            c_idx = hdr_l.index(cand)
                            break
                    for cand in ("bin_i", "i"):
                        if cand in hdr_l:
                            i_idx = hdr_l.index(cand)
                            break
                    for cand in ("bin_j", "j"):
                        if cand in hdr_l:
                            j_idx = hdr_l.index(cand)
                            break
                    for cand in ("value", "val", "kmer7_revcomp_cosine"):
                        if cand in hdr_l:
                            v_idx = hdr_l.index(cand)
                            break
                else:
                    def _prepend(first, rest):
                        yield first
                        yield from rest
                    rows_iter = _prepend(first_row, reader)

            for row in rows_iter:
                if not row or len(row) <= max(c_idx, i_idx, j_idx, v_idx):
                    continue
                ch = _normalize_chrom_name(row[c_idx])
                if not ch:
                    continue
                bi = int(float(row[i_idx].strip()))
                bj = int(float(row[j_idx].strip()))
                val = float(row[v_idx].strip())
                if ch not in rows_by_chrom:
                    rows_by_chrom[ch] = []
                    cols_by_chrom[ch] = []
                    vals_by_chrom[ch] = []
                rows_by_chrom[ch].append(bi)
                cols_by_chrom[ch].append(bj)
                vals_by_chrom[ch].append(val)
    else:
        with zipfile.ZipFile(pair_src, "r") as zf:
            sheets = _list_xlsx_sheets(zf)
            for _, member_path in sheets:
                raw_xml = zf.read(member_path).decode("utf-8")
                for m in _PAIR_ROW_RE.finditer(raw_xml):
                    ch = _normalize_chrom_name(m.group(1) or m.group(2))
                    bi = int(m.group(3))
                    bj = int(m.group(4))
                    val = float(m.group(5))
                    if ch not in rows_by_chrom:
                        rows_by_chrom[ch] = []
                        cols_by_chrom[ch] = []
                        vals_by_chrom[ch] = []
                    rows_by_chrom[ch].append(bi)
                    cols_by_chrom[ch].append(bj)
                    vals_by_chrom[ch].append(val)

    for ch, r_list in rows_by_chrom.items():
        c_list = cols_by_chrom[ch]
        v_list = vals_by_chrom[ch]
        n_b = chrom_n_bins.get(ch, (max(max(r_list, default=0), max(c_list, default=0)) + 1))
        if r_list:
            r_arr = np.asarray(r_list, dtype=np.int32)
            c_arr = np.asarray(c_list, dtype=np.int32)
            v_arr = np.asarray(v_list, dtype=np.float32)
            # Symmetrize upper-triangle entries (bi != bj)
            off_diag = r_arr != c_arr
            r_sym = np.concatenate([r_arr, c_arr[off_diag]])
            c_sym = np.concatenate([c_arr, r_arr[off_diag]])
            v_sym = np.concatenate([v_arr, v_arr[off_diag]])
            mat = csr_matrix((v_sym, (r_sym, c_sym)), shape=(n_b, n_b), dtype=np.float32)
        else:
            mat = csr_matrix((n_b, n_b), dtype=np.float32)
        out_path = os.path.join(cache_dir, f"pair_kmer7_chr{ch}.npz")
        save_npz(out_path, mat)
        _PAIR_CACHE_MEM[(pack_dir, ch)] = mat

    log.info("Saved 2D pair_features CSR caches for %d chromosomes to %s", len(rows_by_chrom), cache_dir)


def get_chrom_pair_matrix(
    pPackDir: str,
    pChrom: str,
    pNumBins: Optional[int] = None,
) -> csr_matrix:
    """
    Return the symmetric (n_bins, n_bins) CSR sparse matrix of kmer7_revcomp_cosine
    for chromosome pChrom, building the .npz cache on first call if needed.
    """
    pack_dir = resolve_feature_pack_dir(pPackDir)
    chrom_norm = _normalize_chrom_name(pChrom)

    cache_key = (pack_dir, chrom_norm)
    if cache_key not in _PAIR_CACHE_MEM:
        cache_path = os.path.join(pack_dir, "_cache", f"pair_kmer7_chr{chrom_norm}.npz")
        pair_src = _find_pair_source(pack_dir)
        need_build = not os.path.exists(cache_path)
        if not need_build and pair_src is not None and os.path.exists(pair_src):
            if os.path.getmtime(cache_path) < os.path.getmtime(pair_src):
                need_build = True
        if need_build:
            _build_all_pair_feature_caches(pack_dir)
        if cache_key not in _PAIR_CACHE_MEM:
            if not os.path.exists(cache_path):
                raise ValueError(f"Pair feature matrix for chromosome {pChrom!r} not found in {pack_dir}")
            _PAIR_CACHE_MEM[cache_key] = load_npz(cache_path).tocsr().astype(np.float32)

    mat = _PAIR_CACHE_MEM[cache_key]
    if pNumBins is not None and mat.shape[0] != pNumBins:
        if mat.shape[0] > pNumBins:
            mat = mat[:pNumBins, :pNumBins].tocsr()
        else:
            mat = csr_matrix((mat.data, mat.indices, mat.indptr), shape=(pNumBins, pNumBins), dtype=np.float32)
    return mat
