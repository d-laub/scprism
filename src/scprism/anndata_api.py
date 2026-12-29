from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse

from .new_prism import _validate_and_disambiguate_states, new_prism
from .preprocessing import collapse_backed_with_stats, has_fractional_values
from .types import EmbeddingResult, JointPost, Prism, SCPrism, ThetaPost


def _require_attr(obj: Any, attr: str, obj_name: str) -> Any:
    if not hasattr(obj, attr):
        raise TypeError(f"{obj_name} must provide a '{attr}' attribute")
    return getattr(obj, attr)


def _is_backed_matrix(matrix: Any) -> bool:
    return (
        not isinstance(matrix, np.ndarray)
        and not scipy.sparse.issparse(matrix)
        and hasattr(matrix, "shape")
        and len(matrix.shape) == 2
        and hasattr(matrix, "__getitem__")
    )


def _get_layer_or_x(adata: Any, layer: str | None, obj_name: str) -> tuple[Any, str]:
    if layer is None:
        return _require_attr(adata, "X", obj_name), f"{obj_name}.X"
    layers = _require_attr(adata, "layers", obj_name)
    if layer not in layers:
        raise KeyError(f"{obj_name}.layers does not contain '{layer}'")
    return layers[layer], f"{obj_name}.layers[{layer!r}]"


def _to_in_memory_matrix(matrix: Any) -> np.ndarray | scipy.sparse.spmatrix:
    if scipy.sparse.issparse(matrix):
        # Preserve sparsity and native numeric dtype: ``new_prism`` collapses
        # sparse references directly and keeps sparse mixtures in CSR so
        # ST-scale slides never densify or unnecessarily double memory.
        return matrix if matrix.format == "csr" else matrix.tocsr()
    return np.asarray(matrix)


def _read_backed_mixture(matrix: Any, chunk_size: int) -> np.ndarray | scipy.sparse.spmatrix:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    n_rows, n_cols = matrix.shape
    if n_rows == 0:
        return np.empty((0, n_cols), dtype=np.float64)
    chunks: list[Any] = []
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        chunks.append(matrix[start:end])
    if scipy.sparse.issparse(chunks[0]):
        return scipy.sparse.vstack(chunks, format="csr")
    return np.vstack(chunks)


def _axis_names(
    adata: Any, axis_attr: str, fallback_prefix: str, expected_len: int
) -> tuple[str, ...]:
    names = getattr(adata, axis_attr, None)
    if names is None:
        return tuple(f"{fallback_prefix}{i + 1}" for i in range(expected_len))
    values = tuple(str(v) for v in names)
    if len(values) != expected_len:
        raise ValueError(f"{axis_attr} length does not match matrix shape")
    return values


def _obs_column(adata: Any, key: str) -> tuple[str, ...]:
    obs = _require_attr(adata, "obs", "reference_adata")
    if key not in obs:
        raise KeyError(f"reference_adata.obs does not contain '{key}'")
    return tuple(str(v) for v in obs[key])


def _matrix_max(mat: np.ndarray | scipy.sparse.spmatrix) -> float:
    if scipy.sparse.issparse(mat):
        data = np.asarray(mat.data)
        return float(data.max()) if data.size else 0.0
    arr = np.asarray(mat)
    return float(arr.max()) if arr.size else 0.0


def _format_counts_hint(adata: Any, is_reference: bool) -> str:
    hints: list[str] = []
    if is_reference and getattr(adata, "raw", None) is not None:
        hints.append("use_raw=True")
    layers = getattr(adata, "layers", None)
    if layers is not None:
        try:
            layer_keys = [str(k) for k in list(layers.keys())[:5]]
        except Exception:
            layer_keys = []
        if layer_keys:
            arg_name = "reference_layer" if is_reference else "mixture_layer"
            joined = ", ".join(repr(k) for k in layer_keys)
            hints.append(f"{arg_name}=... (available layers: {joined})")
    if hints:
        return "Pass " + " or ".join(hints) + " with raw counts, or check_raw_counts=False."
    layer_arg = "reference_layer" if is_reference else "mixture_layer"
    return f"Pass counts_layer=... / {layer_arg}=... with raw counts, or check_raw_counts=False."


def _check_raw_counts_stats(
    vmax: float,
    has_frac: bool,
    source_label: str,
    adata: Any,
    *,
    is_reference: bool,
) -> None:
    if vmax <= 1.0:
        hint = _format_counts_hint(adata, is_reference=is_reference)
        raise ValueError(f"{source_label} appears normalized (max <= 1). {hint}")
    if has_frac and vmax < 20.0:
        hint = _format_counts_hint(adata, is_reference=is_reference)
        raise ValueError(
            f"{source_label} appears log-normalized "
            f"(non-integer values with max={vmax:.2f} < 20). {hint}"
        )


def new_prism_from_adata(
    reference_adata: Any,
    mixture_adata: Any,
    cell_type_key: str,
    cell_state_key: str | None = None,
    malignant_key: str | None = None,
    counts_layer: str | None = None,
    use_raw: bool = False,
    reference_layer: str | None = None,
    mixture_layer: str | None = None,
    check_raw_counts: bool = True,
    chunk_size: int = 8192,
    **kwargs: Any,
) -> Prism:
    """Construct a Prism object from AnnData-like reference and bulk inputs.

    Parameters
    ----------
    reference_adata, mixture_adata:
        AnnData-like objects with ``X``, ``obs``, ``var_names``, and ``obs_names``.
        Backed matrices (``backed="r"`` / ``CSRDataset`` / ``CSCDataset`` /
        ``h5py.Dataset``) are streamed in chunks of ``chunk_size`` rows.
    cell_type_key:
        Column in ``reference_adata.obs`` holding cell type labels.
    cell_state_key:
        Optional column in ``reference_adata.obs`` holding cell state labels.
        Defaults to ``cell_type_key``.
    malignant_key:
        Optional malignant cell type name forwarded to ``new_prism(..., key=...)``.
    counts_layer:
        Fallback layer name containing raw counts for both inputs when
        ``reference_layer`` / ``mixture_layer`` are not specified.
    use_raw:
        If ``True``, read the reference matrix and gene names from
        ``reference_adata.raw``. Cannot be combined with ``reference_layer``.
    reference_layer:
        Layer name in ``reference_adata.layers`` holding raw counts. Overrides
        ``counts_layer`` for the reference.
    mixture_layer:
        Layer name in ``mixture_adata.layers`` holding raw counts. Overrides
        ``counts_layer`` for the mixture.
    check_raw_counts:
        If ``True``, validate that both reference and mixture matrices look like
        raw counts (not normalized or log-normalized floats).
    chunk_size:
        Number of rows per chunk when streaming backed matrices.
    kwargs:
        Forwarded to ``new_prism``.
    """
    if use_raw and reference_layer is not None:
        raise ValueError("Cannot specify both use_raw=True and reference_layer")

    if use_raw:
        raw = getattr(reference_adata, "raw", None)
        if raw is None:
            raise ValueError("reference_adata.raw is None; cannot set use_raw=True")
        ref_raw_matrix = _require_attr(raw, "X", "reference_adata.raw")
        ref_source_label = "reference_adata.raw.X"
        ref_var_source = raw
    else:
        eff_ref_layer = reference_layer if reference_layer is not None else counts_layer
        ref_raw_matrix, ref_source_label = _get_layer_or_x(
            reference_adata, eff_ref_layer, "reference_adata"
        )
        ref_var_source = reference_adata

    eff_mix_layer = mixture_layer if mixture_layer is not None else counts_layer
    mix_raw_matrix, mix_source_label = _get_layer_or_x(
        mixture_adata, eff_mix_layer, "mixture_adata"
    )

    forwarded_kwargs = dict(kwargs)
    if _is_backed_matrix(ref_raw_matrix):
        n_ref_cells, n_ref_genes = ref_raw_matrix.shape
        ref_gene_names = _axis_names(ref_var_source, "var_names", "gene-", n_ref_genes)
        raw_ct_labels = _obs_column(reference_adata, cell_type_key)
        raw_cs_labels = (
            None if cell_state_key is None else _obs_column(reference_adata, cell_state_key)
        )
        if len(raw_ct_labels) != n_ref_cells:
            raise ValueError(
                f"cell_type_labels length {len(raw_ct_labels)} "
                f"does not match reference rows {n_ref_cells}"
            )
        _ct_labels, cs_labels, state_to_type = _validate_and_disambiguate_states(
            raw_ct_labels,
            raw_cs_labels,
            disambiguate_states=bool(forwarded_kwargs.get("disambiguate_states", False)),
        )
        if malignant_key is not None and malignant_key not in set(_ct_labels):
            raise ValueError(f"key '{malignant_key}' not found in cell_type_labels")
        ref_collapsed, cs_names, _vmin, ref_vmax, ref_has_frac = collapse_backed_with_stats(
            ref_raw_matrix, cs_labels, chunk_size=chunk_size, name="reference"
        )
        if check_raw_counts:
            _check_raw_counts_stats(
                ref_vmax, ref_has_frac, ref_source_label, reference_adata, is_reference=True
            )
        reference: np.ndarray | scipy.sparse.spmatrix = ref_collapsed
        cell_type_labels: tuple[str, ...] = tuple(state_to_type[cs] for cs in cs_names)
        cell_state_labels: tuple[str, ...] | None = cs_names
        forwarded_kwargs["disambiguate_states"] = False
    else:
        reference = _to_in_memory_matrix(ref_raw_matrix)
        if check_raw_counts:
            _check_raw_counts_stats(
                _matrix_max(reference),
                has_fractional_values(reference),
                ref_source_label,
                reference_adata,
                is_reference=True,
            )
        ref_gene_names = _axis_names(ref_var_source, "var_names", "gene-", reference.shape[1])
        cell_type_labels = _obs_column(reference_adata, cell_type_key)
        cell_state_labels = (
            None if cell_state_key is None else _obs_column(reference_adata, cell_state_key)
        )

    if _is_backed_matrix(mix_raw_matrix):
        mixture: np.ndarray | scipy.sparse.spmatrix = _read_backed_mixture(
            mix_raw_matrix, chunk_size=chunk_size
        )
    else:
        mixture = _to_in_memory_matrix(mix_raw_matrix)

    if check_raw_counts:
        _check_raw_counts_stats(
            _matrix_max(mixture),
            has_fractional_values(mixture),
            mix_source_label,
            mixture_adata,
            is_reference=False,
        )

    mixture_gene_names = _axis_names(mixture_adata, "var_names", "gene-", mixture.shape[1])
    sample_names = _axis_names(mixture_adata, "obs_names", "sample-", mixture.shape[0])

    return new_prism(
        reference=reference,
        cell_type_labels=cell_type_labels,
        cell_state_labels=cell_state_labels,
        mixture=mixture,
        ref_gene_names=ref_gene_names,
        mixture_gene_names=mixture_gene_names,
        sample_names=sample_names,
        key=malignant_key,
        **forwarded_kwargs,
    )


def _copy_adata(adata: Any) -> Any:
    if not hasattr(adata, "copy"):
        raise TypeError("adata must provide a copy() method")
    return adata.copy()


def _theta_post(scp_result: SCPrism, which_theta: str) -> ThetaPost:
    if which_theta == "final":
        if scp_result.posterior_theta_f is None:
            raise ValueError(
                "scprism result has no final theta; run_prism(..., update_gibbs=True)."
            )
        return scp_result.posterior_theta_f
    if which_theta == "initial":
        jp = scp_result.posterior_initial_cell_type
        return ThetaPost(
            theta=jp.theta,
            theta_cv=jp.theta_cv,
            sample_names=jp.sample_names,
            cell_names=jp.cell_names,
        )
    raise ValueError("which_theta must be 'final' or 'initial'")


def _z_export(jp: JointPost, scp_result: SCPrism | None = None) -> dict[str, pd.DataFrame]:
    Z = jp.Z
    if Z is None and scp_result is not None:
        # Rebuilt rather than stored -- see run_prism.rebuild_cell_type_z.
        from .run_prism import rebuild_cell_type_z

        Z = rebuild_cell_type_z(scp_result)
    if Z is None:
        Z = jp.require_Z()
    return {
        cell_name: pd.DataFrame(
            Z[:, :, k],
            index=jp.sample_names,
            columns=jp.gene_names,
        )
        for k, cell_name in enumerate(jp.cell_names)
    }


def scprism_to_adata(
    scp_result: SCPrism,
    adata: Any,
    which_theta: str = "final",
    embedding_result: EmbeddingResult | None = None,
) -> Any:
    """Attach scprism outputs to an AnnData-like object and return a copy.

    Theta fields are exported from either the final theta-only pass or the
    initial cell-type posterior depending on ``which_theta``. ``Z`` is always
    exported from ``posterior_initial_cell_type``, because the final theta-only
    Gibbs pass does not produce gene-level allocations.
    """
    out = _copy_adata(adata)
    theta_post = _theta_post(scp_result, which_theta)
    joint_post = scp_result.posterior_initial_cell_type

    if not hasattr(out, "obsm"):
        raise TypeError("adata must provide an obsm mapping")
    if not hasattr(out, "uns"):
        raise TypeError("adata must provide an uns mapping")

    out.obsm["scprism_theta"] = pd.DataFrame(
        theta_post.theta,
        index=theta_post.sample_names,
        columns=theta_post.cell_names,
    )
    out.obsm["scprism_theta_cv"] = pd.DataFrame(
        theta_post.theta_cv,
        index=theta_post.sample_names,
        columns=theta_post.cell_names,
    )
    out.uns["scprism_theta_source"] = which_theta
    out.uns["scprism_theta_cell_types"] = list(theta_post.cell_names)
    out.uns["scprism_gene_names"] = list(scp_result.prism.gene_names)
    out.uns["scprism_initial_cell_type_Z"] = _z_export(joint_post, scp_result)
    out.uns["scprism_initial_cell_type_gene_names"] = list(joint_post.gene_names)
    out.uns["scprism_initial_cell_type_cell_types"] = list(joint_post.cell_names)
    if embedding_result is not None:
        out.obsm["scprism_embedding_omega"] = pd.DataFrame(
            embedding_result.omega,
            index=embedding_result.sample_names,
            columns=embedding_result.program_names,
        )
        if embedding_result.omega_cv is not None:
            out.obsm["scprism_embedding_omega_cv"] = pd.DataFrame(
                embedding_result.omega_cv,
                index=embedding_result.sample_names,
                columns=embedding_result.program_names,
            )
        out.uns["scprism_embedding_eta"] = pd.DataFrame(
            embedding_result.eta,
            index=embedding_result.program_names,
            columns=embedding_result.gene_names,
        )
        out.uns["scprism_embedding_eta_prior"] = pd.DataFrame(
            embedding_result.eta_prior,
            index=embedding_result.program_names,
            columns=embedding_result.gene_names,
        )
        out.uns["scprism_embedding_program_names"] = list(embedding_result.program_names)
        out.uns["scprism_embedding_gene_names"] = list(embedding_result.gene_names)
        out.uns["scprism_embedding_env_cell_names"] = list(embedding_result.env_cell_names)
        if embedding_result.elbo is not None:
            out.uns["scprism_embedding_elbo"] = embedding_result.elbo.copy()
    return out
