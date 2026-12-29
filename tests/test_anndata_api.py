"""Tests for optional AnnData interoperability wrappers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import scprism.anndata_api as anndata_api
from scprism.anndata_api import new_prism_from_adata, scprism_to_adata
from scprism.types import EmbeddingResult, JointPost, Prism, RefPhi, SCPrism, ThetaPost


@dataclass
class FakeRaw:
    X: Any
    var_names: tuple[str, ...]


class FakeBackedCSR:
    """Duck-typed backed CSR dataset that forbids full materialization."""

    def __init__(self, mat: sp.csr_matrix) -> None:
        self._mat = mat.tocsr()
        self.shape = self._mat.shape
        self.dtype = self._mat.dtype

    def __array__(self, dtype: Any = None) -> np.ndarray:
        raise AssertionError("must not materialize whole backed matrix")

    def __getitem__(self, idx: Any) -> sp.csr_matrix:
        return self._mat[idx]


class FakeBackedDense:
    """Duck-typed backed dense dataset that forbids full materialization."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)
        self.shape = self._arr.shape
        self.dtype = self._arr.dtype

    def __array__(self, dtype: Any = None) -> np.ndarray:
        raise AssertionError("must not materialize whole backed matrix")

    def __getitem__(self, idx: Any) -> np.ndarray:
        return self._arr[idx]


@dataclass
class FakeAnnData:
    X: Any
    obs: pd.DataFrame
    var_names: tuple[str, ...]
    obs_names: tuple[str, ...]
    layers: dict[str, Any] = field(default_factory=dict)
    raw: FakeRaw | None = None
    obsm: dict[str, object] = field(default_factory=dict)
    uns: dict[str, object] = field(default_factory=dict)

    def copy(self) -> FakeAnnData:
        return FakeAnnData(
            X=self.X.copy(),
            obs=self.obs.copy(),
            var_names=tuple(self.var_names),
            obs_names=tuple(self.obs_names),
            layers={k: v.copy() for k, v in self.layers.items()},
            raw=self.raw,
            obsm=dict(self.obsm),
            uns=dict(self.uns),
        )


def _make_reference_and_mixture() -> tuple[FakeAnnData, FakeAnnData]:
    gene_names = tuple(f"g{i:03d}" for i in range(1, 121))
    ref = np.array(
        [
            np.resize([25.0, 0.0, 8.0, 1.0, 4.0, 0.0], len(gene_names)),
            np.resize([21.0, 1.0, 7.0, 2.0, 3.0, 0.0], len(gene_names)),
            np.resize([0.0, 24.0, 1.0, 7.0, 0.0, 5.0], len(gene_names)),
            np.resize([1.0, 20.0, 0.0, 6.0, 1.0, 4.0], len(gene_names)),
        ]
    )
    mix = np.array(
        [
            np.resize([30.0, 15.0, 5.0, 2.0, 9.0, 1.0], len(gene_names)),
            np.resize([20.0, 18.0, 4.0, 3.0, 8.0, 2.0], len(gene_names)),
        ]
    )
    mix_order = tuple(reversed(gene_names))
    ref_obs = pd.DataFrame(
        {
            "cell_type": ["A", "A", "B", "B"],
            "cell_state": ["A_1", "A_2", "B_1", "B_2"],
        },
        index=["c1", "c2", "c3", "c4"],
    )
    mix_obs = pd.DataFrame(index=["s1", "s2"])
    reference_adata = FakeAnnData(
        X=ref,
        obs=ref_obs,
        var_names=gene_names,
        obs_names=("c1", "c2", "c3", "c4"),
    )
    mixture_adata = FakeAnnData(
        X=mix[:, ::-1],
        obs=mix_obs,
        var_names=mix_order,
        obs_names=("s1", "s2"),
    )
    return reference_adata, mixture_adata


def _make_scp_result() -> tuple[SCPrism, FakeAnnData]:
    gene_names = ("g1", "g2", "g3")
    sample_names = ("s1", "s2")
    cell_names = ("A", "B")
    phi = np.array([[0.7, 0.1, 0.2], [0.1, 0.7, 0.2]])
    prism = Prism(
        phi_cell_state=RefPhi(
            phi=phi, cell_names=cell_names, gene_names=gene_names, pseudo_min=1e-8
        ),
        phi_cell_type=RefPhi(
            phi=phi, cell_names=cell_names, gene_names=gene_names, pseudo_min=1e-8
        ),
        map={"A": ("A",), "B": ("B",)},
        key=None,
        mixture=np.array([[10.0, 5.0, 2.0], [8.0, 6.0, 1.0]]),
        sample_names=sample_names,
    )
    jp = JointPost(
        Z=np.array(
            [
                [[7.0, 3.0], [1.0, 4.0], [1.0, 1.0]],
                [[6.0, 2.0], [2.0, 4.0], [1.0, 0.0]],
            ]
        ),
        theta=np.array([[0.6, 0.4], [0.7, 0.3]]),
        theta_cv=np.array([[0.1, 0.2], [0.2, 0.3]]),
        constant=0.0,
        sample_names=sample_names,
        gene_names=gene_names,
        cell_names=cell_names,
    )
    theta_f = ThetaPost(
        theta=np.array([[0.55, 0.45], [0.72, 0.28]]),
        theta_cv=np.array([[0.08, 0.18], [0.12, 0.25]]),
        sample_names=sample_names,
        cell_names=cell_names,
    )
    scp_result = SCPrism(
        prism=prism,
        posterior_initial_cell_state=jp,
        posterior_initial_cell_type=jp,
        reference_update=prism.phi_cell_type,
        posterior_theta_f=theta_f,
        control_param={},
    )
    adata = FakeAnnData(
        X=np.zeros((2, 3)),
        obs=pd.DataFrame(index=sample_names),
        var_names=gene_names,
        obs_names=sample_names,
    )
    return scp_result, adata


class TestNewPrismFromAdata:
    def test_builds_prism_and_aligns_genes(self):
        reference_adata, mixture_adata = _make_reference_and_mixture()
        prism = new_prism_from_adata(
            reference_adata,
            mixture_adata,
            cell_type_key="cell_type",
            cell_state_key="cell_state",
            outlier_cut=0.9,
        )
        assert prism.sample_names == ("s1", "s2")
        assert prism.phi_cell_type.cell_names == ("A", "B")
        assert prism.gene_names == reference_adata.var_names

    def test_uses_layer_when_requested(self):
        reference_adata, mixture_adata = _make_reference_and_mixture()
        reference_adata.layers["counts"] = reference_adata.X.copy()
        mixture_adata.layers["counts"] = mixture_adata.X.copy()
        reference_adata.X = np.full_like(reference_adata.X, 0.5)
        mixture_adata.X = np.full_like(mixture_adata.X, 0.5)
        prism = new_prism_from_adata(
            reference_adata,
            mixture_adata,
            cell_type_key="cell_type",
            counts_layer="counts",
            outlier_cut=0.9,
        )
        assert prism.mixture.shape == (2, 120)

    def test_raw_counts_guard_raises_on_normalized_x(self):
        reference_adata, mixture_adata = _make_reference_and_mixture()
        reference_adata.X = np.full_like(reference_adata.X, 0.5)
        with pytest.raises(ValueError, match="reference_adata.X appears normalized"):
            new_prism_from_adata(reference_adata, mixture_adata, cell_type_key="cell_type")

    def test_missing_obs_key_raises(self):
        reference_adata, mixture_adata = _make_reference_and_mixture()
        with pytest.raises(KeyError, match="reference_adata.obs does not contain 'missing'"):
            new_prism_from_adata(reference_adata, mixture_adata, cell_type_key="missing")

    def test_preserves_sparse_mixture_and_collapses_sparse_reference(self):
        import scipy.sparse as sp

        reference_adata, mixture_adata = _make_reference_and_mixture()
        dense_prism = new_prism_from_adata(
            reference_adata,
            mixture_adata,
            cell_type_key="cell_type",
            cell_state_key="cell_state",
            outlier_cut=0.9,
        )
        reference_adata.X = sp.csr_matrix(reference_adata.X)
        mixture_adata.X = sp.csr_matrix(mixture_adata.X)
        sparse_prism = new_prism_from_adata(
            reference_adata,
            mixture_adata,
            cell_type_key="cell_type",
            cell_state_key="cell_state",
            outlier_cut=0.9,
        )
        assert sp.issparse(sparse_prism.mixture)
        np.testing.assert_allclose(
            sparse_prism.phi_cell_state.phi, dense_prism.phi_cell_state.phi, rtol=1e-12
        )
        np.testing.assert_allclose(
            sparse_prism.phi_cell_type.phi, dense_prism.phi_cell_type.phi, rtol=1e-12
        )
        np.testing.assert_allclose(sparse_prism.mixture.toarray(), dense_prism.mixture, rtol=1e-12)

    @pytest.mark.parametrize("dtype", [np.float32, np.int32])
    def test_sparse_reference_preserves_native_dtype(
        self, monkeypatch: pytest.MonkeyPatch, dtype: type[np.number[Any]]
    ) -> None:
        reference_adata, mixture_adata = _make_reference_and_mixture()
        reference_adata.X = sp.csr_matrix(reference_adata.X.astype(dtype))
        mixture_adata.X = sp.csr_matrix(mixture_adata.X.astype(dtype))

        captured: dict[str, Any] = {}

        def _fake_new_prism(**kwargs: Any) -> str:
            captured.update(kwargs)
            return "ok"

        monkeypatch.setattr(anndata_api, "new_prism", _fake_new_prism)
        result = new_prism_from_adata(reference_adata, mixture_adata, cell_type_key="cell_type")
        assert result == "ok"
        assert sp.issparse(captured["reference"])
        assert captured["reference"].format == "csr"
        assert captured["reference"].dtype == dtype
        assert sp.issparse(captured["mixture"])
        assert captured["mixture"].format == "csr"
        assert captured["mixture"].dtype == dtype

    def test_use_raw_reads_raw_x_and_var_names(self) -> None:
        reference_adata, mixture_adata = _make_reference_and_mixture()
        raw_x = reference_adata.X.copy()
        raw_genes = reference_adata.var_names
        # Corrupt main X and subset var_names to prove raw is actually used.
        reference_adata.X = np.full((4, 2), 0.1)
        reference_adata.var_names = ("bad1", "bad2")
        reference_adata.raw = FakeRaw(X=raw_x, var_names=raw_genes)

        prism = new_prism_from_adata(
            reference_adata,
            mixture_adata,
            cell_type_key="cell_type",
            cell_state_key="cell_state",
            use_raw=True,
            outlier_cut=0.9,
        )
        assert prism.gene_names == raw_genes
        assert prism.mixture.shape == (2, 120)

    def test_use_raw_errors(self) -> None:
        reference_adata, mixture_adata = _make_reference_and_mixture()
        with pytest.raises(ValueError, match="reference_adata.raw is None"):
            new_prism_from_adata(
                reference_adata,
                mixture_adata,
                cell_type_key="cell_type",
                use_raw=True,
            )
        reference_adata.raw = FakeRaw(
            X=reference_adata.X.copy(), var_names=reference_adata.var_names
        )
        with pytest.raises(
            ValueError, match="Cannot specify both use_raw=True and reference_layer"
        ):
            new_prism_from_adata(
                reference_adata,
                mixture_adata,
                cell_type_key="cell_type",
                use_raw=True,
                reference_layer="counts",
            )

    def test_reference_and_mixture_layers_override_counts_layer(self) -> None:
        reference_adata, mixture_adata = _make_reference_and_mixture()
        reference_adata.layers["ref_raw"] = reference_adata.X.copy()
        reference_adata.layers["wrong"] = np.full_like(reference_adata.X, 0.2)
        mixture_adata.layers["mix_raw"] = mixture_adata.X.copy()
        mixture_adata.layers["wrong"] = np.full_like(mixture_adata.X, 0.2)
        reference_adata.X = np.full_like(reference_adata.X, 0.1)
        mixture_adata.X = np.full_like(mixture_adata.X, 0.1)

        prism = new_prism_from_adata(
            reference_adata,
            mixture_adata,
            cell_type_key="cell_type",
            counts_layer="wrong",
            reference_layer="ref_raw",
            mixture_layer="mix_raw",
            outlier_cut=0.9,
        )
        assert prism.mixture.shape == (2, 120)

    def test_raw_counts_guard_rejects_log1p_with_actionable_hints(self) -> None:
        reference_adata, mixture_adata = _make_reference_and_mixture()
        reference_adata.raw = FakeRaw(
            X=reference_adata.X.copy(), var_names=reference_adata.var_names
        )
        reference_adata.layers["raw_counts"] = reference_adata.X.copy()
        reference_adata.X = np.log1p(reference_adata.X)

        with pytest.raises(ValueError, match="appears log-normalized") as exc_info:
            new_prism_from_adata(
                reference_adata,
                mixture_adata,
                cell_type_key="cell_type",
            )
        msg = str(exc_info.value)
        assert "use_raw=True" in msg
        assert "reference_layer=..." in msg
        assert "raw_counts" in msg

        # Bypass with check_raw_counts=False
        prism = new_prism_from_adata(
            reference_adata,
            mixture_adata,
            cell_type_key="cell_type",
            check_raw_counts=False,
            outlier_cut=0.9,
        )
        assert prism.mixture.shape == (2, 120)

    def test_raw_counts_guard_allows_integer_floats_and_rsem_counts(self) -> None:
        reference_adata, mixture_adata = _make_reference_and_mixture()
        # Integer-valued floats with max = 10.0 (< 20) must be allowed.
        int_ref = np.minimum(reference_adata.X, 10.0).astype(np.float64)
        reference_adata.X = int_ref
        prism_int = new_prism_from_adata(
            reference_adata,
            mixture_adata,
            cell_type_key="cell_type",
            outlier_cut=0.9,
        )
        assert prism_int.mixture.shape == (2, 120)

        # Fractional floats (e.g. RSEM expected counts) with max >= 20.0 must be allowed.
        rsem_ref = reference_adata.X.astype(np.float64) + 0.25
        rsem_ref[0, 0] = 25.5
        reference_adata.X = rsem_ref
        prism_rsem = new_prism_from_adata(
            reference_adata,
            mixture_adata,
            cell_type_key="cell_type",
            outlier_cut=0.9,
        )
        assert prism_rsem.mixture.shape == (2, 120)

    @pytest.mark.parametrize("backed_kind", ["csr", "dense"])
    def test_backed_adata_matches_in_memory(self, backed_kind: str) -> None:
        reference_adata, mixture_adata = _make_reference_and_mixture()
        mem_prism = new_prism_from_adata(
            reference_adata,
            mixture_adata,
            cell_type_key="cell_type",
            cell_state_key="cell_state",
            outlier_cut=0.9,
        )
        if backed_kind == "csr":
            backed_ref = FakeAnnData(
                X=FakeBackedCSR(sp.csr_matrix(reference_adata.X)),
                obs=reference_adata.obs.copy(),
                var_names=reference_adata.var_names,
                obs_names=reference_adata.obs_names,
            )
            backed_mix = FakeAnnData(
                X=FakeBackedCSR(sp.csr_matrix(mixture_adata.X)),
                obs=mixture_adata.obs.copy(),
                var_names=mixture_adata.var_names,
                obs_names=mixture_adata.obs_names,
            )
        else:
            backed_ref = FakeAnnData(
                X=FakeBackedDense(reference_adata.X),
                obs=reference_adata.obs.copy(),
                var_names=reference_adata.var_names,
                obs_names=reference_adata.obs_names,
            )
            backed_mix = FakeAnnData(
                X=FakeBackedDense(mixture_adata.X),
                obs=mixture_adata.obs.copy(),
                var_names=mixture_adata.var_names,
                obs_names=mixture_adata.obs_names,
            )

        backed_prism = new_prism_from_adata(
            backed_ref,
            backed_mix,
            cell_type_key="cell_type",
            cell_state_key="cell_state",
            chunk_size=2,
            outlier_cut=0.9,
        )
        if backed_kind == "csr":
            assert sp.issparse(backed_prism.mixture)
            assert backed_prism.mixture.format == "csr"
            np.testing.assert_array_equal(backed_prism.mixture.toarray(), mem_prism.mixture)
        else:
            np.testing.assert_array_equal(backed_prism.mixture, mem_prism.mixture)
        np.testing.assert_allclose(
            backed_prism.phi_cell_state.phi, mem_prism.phi_cell_state.phi, rtol=0.0, atol=0.0
        )
        np.testing.assert_allclose(
            backed_prism.phi_cell_type.phi, mem_prism.phi_cell_type.phi, rtol=0.0, atol=0.0
        )

    def test_backed_reference_raw_counts_guard_catches_log_normalized(self) -> None:
        reference_adata, mixture_adata = _make_reference_and_mixture()
        reference_adata.X = FakeBackedCSR(sp.csr_matrix(np.log1p(reference_adata.X)))
        with pytest.raises(ValueError, match="appears log-normalized"):
            new_prism_from_adata(
                reference_adata,
                mixture_adata,
                cell_type_key="cell_type",
                chunk_size=2,
            )

    def test_backed_reference_disambiguate_states_matches_in_memory(self) -> None:
        reference_adata, mixture_adata = _make_reference_and_mixture()
        # Same state name "shared" appears under both cell types A and B.
        reference_adata.obs["cell_state"] = ["shared", "unique_a", "shared", "unique_b"]
        mem_prism = new_prism_from_adata(
            reference_adata,
            mixture_adata,
            cell_type_key="cell_type",
            cell_state_key="cell_state",
            disambiguate_states=True,
            outlier_cut=0.9,
        )
        backed_ref = FakeAnnData(
            X=FakeBackedCSR(sp.csr_matrix(reference_adata.X)),
            obs=reference_adata.obs.copy(),
            var_names=reference_adata.var_names,
            obs_names=reference_adata.obs_names,
        )
        backed_prism = new_prism_from_adata(
            backed_ref,
            mixture_adata,
            cell_type_key="cell_type",
            cell_state_key="cell_state",
            disambiguate_states=True,
            chunk_size=2,
            outlier_cut=0.9,
        )
        assert backed_prism.map == mem_prism.map
        assert backed_prism.phi_cell_state.cell_names == mem_prism.phi_cell_state.cell_names
        np.testing.assert_allclose(
            backed_prism.phi_cell_state.phi, mem_prism.phi_cell_state.phi, rtol=0.0, atol=0.0
        )


class TestScprismToAdata:
    def test_exports_final_theta_and_z(self):
        scp_result, adata = _make_scp_result()
        out = scprism_to_adata(scp_result, adata, which_theta="final")
        assert list(out.obsm["scprism_theta"].columns) == ["A", "B"]
        assert list(out.obsm["scprism_theta"].index) == ["s1", "s2"]
        assert set(out.uns["scprism_initial_cell_type_Z"]) == {"A", "B"}
        assert out.uns["scprism_gene_names"] == ["g1", "g2", "g3"]
        assert out.uns["scprism_theta_source"] == "final"
        assert out.uns["scprism_initial_cell_type_cell_types"] == ["A", "B"]

    def test_exports_initial_theta_when_requested(self):
        scp_result, adata = _make_scp_result()
        out = scprism_to_adata(scp_result, adata, which_theta="initial")
        np.testing.assert_allclose(
            out.obsm["scprism_theta"].to_numpy(),
            scp_result.posterior_initial_cell_type.theta,
        )

    def test_returns_copy(self):
        scp_result, adata = _make_scp_result()
        out = scprism_to_adata(scp_result, adata)
        assert out is not adata
        assert "scprism_theta" not in adata.obsm

    def test_exports_embedding_result_when_provided(self):
        scp_result, adata = _make_scp_result()
        embedding = EmbeddingResult(
            eta_prior=np.array([[0.6, 0.2, 0.2], [0.2, 0.6, 0.2]]),
            eta=np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3]]),
            omega=np.array([[0.2, 0.3], [0.4, 0.1]]),
            omega_cv=np.array([[0.05, 0.04], [0.03, 0.08]]),
            elbo=np.array([1.0, 2.0]),
            sample_names=("s1", "s2"),
            gene_names=("g1", "g2", "g3"),
            program_names=("program-1", "program-2"),
            env_cell_names=("A", "B"),
            control_param={},
        )
        out = scprism_to_adata(scp_result, adata, embedding_result=embedding)
        assert list(out.obsm["scprism_embedding_omega"].columns) == ["program-1", "program-2"]
        assert list(out.obsm["scprism_embedding_omega_cv"].columns) == ["program-1", "program-2"]
        np.testing.assert_allclose(
            out.obsm["scprism_embedding_omega_cv"].to_numpy(),
            embedding.omega_cv,
        )
        assert list(out.uns["scprism_embedding_eta"].columns) == ["g1", "g2", "g3"]
        assert out.uns["scprism_embedding_program_names"] == ["program-1", "program-2"]
        np.testing.assert_allclose(out.uns["scprism_embedding_elbo"], [1.0, 2.0])
