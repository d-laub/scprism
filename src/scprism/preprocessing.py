from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numba
import numpy as np
import scipy.sparse


@numba.njit(cache=True)
def _collapse_csr_into_nb(
    out: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    row_group: np.ndarray,
) -> None:
    """Accumulate CSR rows by group in-place into float64 ``out`` ``(n_groups, n_cols)``."""
    n_rows = row_group.shape[0]
    for i in range(n_rows):
        grp = row_group[i]
        if grp < 0:
            continue
        start = indptr[i]
        end = indptr[i + 1]
        for p in range(start, end):
            out[grp, indices[p]] += float(data[p])


@numba.njit(cache=True)
def _collapse_csr_nb(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    row_group: np.ndarray,
    n_groups: int,
    n_cols: int,
) -> np.ndarray:
    """Sum CSR rows by group directly into float64 ``(n_groups, n_cols)``.

    Avoids copying ``data`` to float64 for float32/int32 scRNA-seq matrices and
    avoids allocating a sparse indicator matrix.
    """
    out = np.zeros((n_groups, n_cols), dtype=np.float64)
    _collapse_csr_into_nb(out, indptr, indices, data, row_group)
    return out


def norm_to_one(ref: np.ndarray, pseudo_min: float) -> np.ndarray:
    """Normalize ref (K, G) so each row sums to 1, replacing zeros with pseudo_min.

    Rows where every gene has non-zero expression are normalized without pseudo_min
    (plain division by row sum), matching the R reference implementation.
    All-zero rows fall back to the uniform distribution ``1 / G`` instead of ``NaN``.
    """
    G = ref.shape[1]
    if pseudo_min < 0.0 or pseudo_min * G >= 1.0:
        raise ValueError(
            f"pseudo_min={pseudo_min} must be non-negative with pseudo_min * G < 1 (G={G})"
        )
    row_sums = ref.sum(axis=1, keepdims=True)
    zero_rows = row_sums[:, 0] <= 0.0
    safe_sums = np.where(row_sums > 0.0, row_sums, 1.0)
    phi = ref / safe_sums * (1.0 - pseudo_min * G) + pseudo_min

    all_positive = (ref.min(axis=1) > 0) & (~zero_rows)
    if all_positive.any():
        phi[all_positive] = ref[all_positive] / safe_sums[all_positive]
    if zero_rows.any():
        phi[zero_rows] = 1.0 / G

    return phi


def _build_label_groups(
    labels: Sequence[str | None],
    n_rows: int,
) -> tuple[np.ndarray, list[str], list[int], list[int]]:
    """Map labels to first-occurrence group IDs, excluding None with a warning."""
    if len(labels) != n_rows:
        raise ValueError("labels length does not match ref rows")

    valid_indices: list[int] = []
    valid_labels: list[str] = []
    label_to_group: dict[str, int] = {}
    group_indices: list[int] = []
    row_group = np.full(n_rows, -1, dtype=np.int64)
    for idx, lbl in enumerate(labels):
        if lbl is None:
            continue
        lbl_str = str(lbl)
        grp = label_to_group.get(lbl_str)
        if grp is None:
            grp = len(label_to_group)
            label_to_group[lbl_str] = grp
            valid_labels.append(lbl_str)
        valid_indices.append(idx)
        group_indices.append(grp)
        row_group[idx] = grp

    n_dropped = len(labels) - len(valid_indices)
    if n_dropped > 0:
        warnings.warn(
            f"NA found in cell type/state labels. {n_dropped} cells excluded.",
            stacklevel=3,
        )

    return row_group, valid_labels, valid_indices, group_indices


def collapse(
    ref: np.ndarray | scipy.sparse.spmatrix | scipy.sparse.sparray,
    labels: Sequence[str | None],
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Sum rows of ref (M, G) within each label group, returning (K, G) and label order.

    None entries in labels are excluded with a warning. Label order in the output
    follows first-occurrence order of the input, matching R's unique() behaviour.
    Accepts dense arrays or scipy sparse matrices/arrays without densifying ``(M, G)``.
    """
    n_rows = ref.shape[0]
    row_group, valid_labels, valid_indices, group_indices = _build_label_groups(labels, n_rows)

    n_groups = len(valid_labels)
    if isinstance(ref, (scipy.sparse.csr_matrix, scipy.sparse.csr_array)):
        collapsed = _collapse_csr_nb(
            ref.indptr, ref.indices, ref.data, row_group, n_groups, ref.shape[1]
        )
        return collapsed, tuple(valid_labels)
    # Sparse (K, M) indicator multiply sums every group in a single C/SpMM pass
    # with zero row-slice copies and without densifying a sparse reference.
    indicator = scipy.sparse.csr_matrix(
        (
            np.ones(len(valid_indices), dtype=np.float64),
            (np.asarray(group_indices, dtype=np.int64), np.asarray(valid_indices, dtype=np.int64)),
        ),
        shape=(n_groups, n_rows),
    )
    collapsed_raw = indicator @ ref
    if scipy.sparse.issparse(collapsed_raw):
        collapsed = np.asarray(collapsed_raw.toarray(), dtype=np.float64)
    else:
        collapsed = np.asarray(collapsed_raw, dtype=np.float64)
    return collapsed, tuple(valid_labels)


def has_fractional_values(mat: Any, max_sample: int = 100_000) -> bool:
    """Return True if a sample of finite entries in ``mat`` contains fractional values."""
    if scipy.sparse.issparse(mat):
        vals = np.asarray(mat.data).ravel()
    else:
        vals = np.asarray(mat).ravel()
    if vals.size == 0 or not np.issubdtype(vals.dtype, np.floating):
        return False
    sample = vals[:max_sample]
    finite = sample[np.isfinite(sample)]
    if finite.size == 0:
        return False
    return bool(np.any(np.abs(finite - np.rint(finite)) > 1e-4))


def collapse_backed_with_stats(
    ref: Any,
    labels: Sequence[str | None],
    *,
    chunk_size: int = 8192,
    name: str = "reference",
) -> tuple[np.ndarray, tuple[str, ...], float, float, bool]:
    """Stream-collapse a backed/chunkable matrix while validating counts and gathering stats.

    Returns ``(collapsed, label_order, vmin, vmax, has_fractional)``.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")

    n_rows, n_cols = ref.shape
    row_group, valid_labels, _, _ = _build_label_groups(labels, n_rows)
    n_groups = len(valid_labels)
    out = np.zeros((n_groups, n_cols), dtype=np.float64)

    vmin = np.inf
    vmax = -np.inf
    seen_any = False
    has_frac = False

    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        chunk = ref[start:end]
        grp_chunk = row_group[start:end]

        if scipy.sparse.issparse(chunk):
            if chunk.format != "csr":
                chunk = chunk.tocsr()
            vals = np.asarray(chunk.data).ravel()
            if vals.size:
                cmin = float(vals.min())
                cmax = float(vals.max())
                if not (np.isfinite(cmin) and np.isfinite(cmax)):
                    raise ValueError(f"{name} contains NaN or infinite values.")
                if cmin < 0:
                    raise ValueError(f"{name} contains negative values; expected raw counts.")
                vmin = min(vmin, cmin)
                vmax = max(vmax, cmax)
                seen_any = True
                if not has_frac and np.issubdtype(vals.dtype, np.floating):
                    has_frac = bool(np.any(np.abs(vals - np.rint(vals)) > 1e-4))
            _collapse_csr_into_nb(out, chunk.indptr, chunk.indices, chunk.data, grp_chunk)
        else:
            arr = np.asarray(chunk)
            if arr.size:
                cmin = float(arr.min())
                cmax = float(arr.max())
                if not (np.isfinite(cmin) and np.isfinite(cmax)):
                    raise ValueError(f"{name} contains NaN or infinite values.")
                if cmin < 0:
                    raise ValueError(f"{name} contains negative values; expected raw counts.")
                vmin = min(vmin, cmin)
                vmax = max(vmax, cmax)
                seen_any = True
                if not has_frac and np.issubdtype(arr.dtype, np.floating):
                    has_frac = bool(np.any(np.abs(arr - np.rint(arr)) > 1e-4))
            mask = grp_chunk >= 0
            if mask.any() and n_groups > 0:
                valid_pos = np.flatnonzero(mask)
                indicator = scipy.sparse.csr_matrix(
                    (
                        np.ones(valid_pos.size, dtype=np.float64),
                        (grp_chunk[valid_pos], valid_pos),
                    ),
                    shape=(n_groups, arr.shape[0]),
                )
                out += np.asarray(indicator @ arr, dtype=np.float64)

    if not seen_any:
        vmin = 0.0
        vmax = 0.0

    return out, tuple(valid_labels), vmin, vmax, has_frac


def validate_input(
    arr: np.ndarray | scipy.sparse.spmatrix | scipy.sparse.sparray,
    name: str = "input",
) -> None:
    """Warn on likely-normalized or log-transformed input; raise on invalid values."""
    if not (isinstance(arr, np.ndarray) or scipy.sparse.issparse(arr)):
        raise TypeError(f"{name} must be a numpy array or scipy sparse matrix")

    # **Never densify to run three reductions.** This used to call
    # ``arr.toarray()``, which on a Visium HD 2 um mixture (10.65M spots x
    # 18,132 genes) attempts a 1,545 GB allocation purely to compute a min, a
    # max, and an isfinite -- all of which the stored values already answer.
    # Implicit zeros cannot be negative or non-finite, and for count data they
    # cannot be the maximum either unless the matrix is entirely zero, which
    # the ``size == 0`` fallback covers.
    if scipy.sparse.issparse(arr):
        values = np.asarray(arr.data).ravel()
        vmin = float(values.min()) if values.size else 0.0
        vmax = float(values.max()) if values.size else 0.0
    else:
        dense = np.asarray(arr)
        vmin = float(dense.min()) if dense.size else 0.0
        vmax = float(dense.max()) if dense.size else 0.0

    # min/max propagate NaN and +-inf in NumPy, so checking their finiteness
    # avoids allocating a full boolean array for a third pass over all entries.
    if not (np.isfinite(vmin) and np.isfinite(vmax)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    if vmin < 0:
        raise ValueError(f"{name} contains negative values; expected raw counts.")

    if vmax <= 1.0:
        warnings.warn(
            f"{name} seems to be normalized (max ≤ 1); expected raw counts.", stacklevel=2
        )
    elif vmax < 20:
        warnings.warn(
            f"{name} seems log-transformed (max < 20); expected raw counts.", stacklevel=2
        )


def _bulk_outlier_keep_mask(
    mixture: np.ndarray | scipy.sparse.spmatrix,
    outlier_cut: float = 0.01,
    outlier_fraction: float = 0.1,
) -> np.ndarray:
    """Boolean mask of bulk genes passing the outlier filter (True = keep)."""
    if scipy.sparse.issparse(mixture):
        assert isinstance(mixture, (scipy.sparse.spmatrix, scipy.sparse.sparray))
        # Sparse route: ``sum(axis=1)`` yields a matrix and takes no
        # ``keepdims``, and ``mixture / row_sums`` would densify. ``multiply``
        # by the reciprocal keeps the CSR, and only stored values can exceed a
        # positive ``outlier_cut``, so the comparison stays sparse too.
        row_sums = np.asarray(mixture.sum(axis=1)).reshape(-1, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = np.where(row_sums > 0, 1.0 / np.where(row_sums == 0, 1.0, row_sums), 0.0)
        norm = mixture.multiply(inv)
        over = np.asarray((norm > outlier_cut).sum(axis=0)).ravel()
        is_outlier: np.ndarray = over / mixture.shape[0] > outlier_fraction
    else:
        row_sums = mixture.sum(axis=1, keepdims=True)
        # Compare without dividing the full (N, G) matrix into a float64 copy.
        over = ((mixture > row_sums * outlier_cut) & (row_sums > 0)).sum(axis=0)
        is_outlier = over / mixture.shape[0] > outlier_fraction
    n_outliers = int(is_outlier.sum())
    print(f"Number of outlier genes filtered from mixture = {n_outliers}")
    return ~is_outlier


def filter_bulk_outlier(
    mixture: np.ndarray,
    gene_names: tuple[str, ...],
    outlier_cut: float = 0.01,
    outlier_fraction: float = 0.1,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Remove genes where expression fraction > outlier_cut in > outlier_fraction of samples."""
    keep = _bulk_outlier_keep_mask(mixture, outlier_cut, outlier_fraction)
    kept_genes = tuple(g for g, k in zip(gene_names, keep) if k)
    return mixture[:, keep], kept_genes
