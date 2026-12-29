import numpy as np
import pytest
import scipy.sparse

from scprism.new_prism import cleanup_genes, new_prism, select_gene_type


def _matrix(n_genes: int, n_rows: int = 3) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 10, size=(n_rows, n_genes)).astype(np.float64)


class TestCleanupGenesVendoredTable:
    def test_removes_known_group_members(self):
        gene_names = ["MALAT1", "HBA1", "GENE_A", "GENE_B"]
        input = _matrix(len(gene_names))
        filtered, kept = cleanup_genes(
            input,
            gene_names,
            "count.matrix",
            species="hs",
            gene_group=["MALAT1", "hb"],
            exp_cells=0,
        )
        assert kept == ("GENE_A", "GENE_B")
        assert filtered.shape == (3, 2)

    def test_unknown_group_raises(self):
        with pytest.raises(ValueError, match="Unknown gene groups"):
            cleanup_genes(
                _matrix(2),
                ["GENE_A", "GENE_B"],
                "count.matrix",
                species="hs",
                gene_group=["not_a_real_group"],
                exp_cells=0,
            )


class TestCleanupGenesCustomGenelist:
    def test_custom_genelist_overrides_vendored_table(self):
        gene_names = ["MALAT1", "HBA1", "GENE_A", "GENE_B"]
        input = _matrix(len(gene_names))
        # "hb" is a real vendored group, but with a custom list it should be
        # ignored entirely in favor of the user-supplied mapping.
        filtered, kept = cleanup_genes(
            input,
            gene_names,
            "count.matrix",
            species="hs",
            gene_group=["my_group"],
            exp_cells=0,
            custom_genelist={"my_group": ["GENE_A"]},
        )
        assert kept == ("MALAT1", "HBA1", "GENE_B")
        assert filtered.shape == (3, 3)

    def test_custom_genelist_strips_ensembl_version(self):
        gene_names = ["ENSG00000141510.14", "ENSG00000075624.12"]
        input = _matrix(len(gene_names))
        filtered, kept = cleanup_genes(
            input,
            gene_names,
            "count.matrix",
            species="hs",
            gene_group=["tp53_group"],
            exp_cells=0,
            custom_genelist={"tp53_group": ["ENSG00000141510"]},
        )
        assert kept == ("ENSG00000075624.12",)
        assert filtered.shape == (3, 1)

    def test_group_not_in_custom_genelist_raises(self):
        with pytest.raises(ValueError, match="Unknown gene groups"):
            cleanup_genes(
                _matrix(2),
                ["GENE_A", "GENE_B"],
                "count.matrix",
                species="hs",
                gene_group=["hb"],  # valid in the vendored table, not in custom_genelist
                exp_cells=0,
                custom_genelist={"my_group": ["GENE_A"]},
            )


class TestSelectGeneTypeVendoredTable:
    def test_keeps_only_requested_categories(self):
        gene_names = ["ACTB", "TP53", "NOT_A_REAL_GENE"]
        input = _matrix(len(gene_names))
        filtered, kept = select_gene_type(input, gene_names, ["protein_coding"])
        assert kept == ("ACTB", "TP53")
        assert filtered.shape == (3, 2)

    def test_unknown_gene_type_raises(self):
        with pytest.raises(ValueError, match="Unknown gene types"):
            select_gene_type(_matrix(2), ["ACTB", "TP53"], ["not_a_real_category"])


class TestSelectGeneTypeCustomCategories:
    def test_custom_categories_overrides_vendored_table(self):
        gene_names = ["ACTB", "TP53", "GENE_C"]
        input = _matrix(len(gene_names))
        filtered, kept = select_gene_type(
            input,
            gene_names,
            ["custom_category"],
            custom_gene_categories={"ACTB": "custom_category", "TP53": "other_category"},
        )
        assert kept == ("ACTB",)
        assert filtered.shape == (3, 1)

    def test_custom_categories_strips_ensembl_version(self):
        gene_names = ["ENSG00000141510.14", "ENSG00000075624.12"]
        input = _matrix(len(gene_names))
        filtered, kept = select_gene_type(
            input,
            gene_names,
            ["mock_type"],
            custom_gene_categories={"ENSG00000141510": "mock_type"},
        )
        assert kept == ("ENSG00000141510.14",)
        assert filtered.shape == (3, 1)

    def test_gene_type_not_in_custom_categories_raises(self):
        with pytest.raises(ValueError, match="Unknown gene types"):
            select_gene_type(
                _matrix(2),
                ["ACTB", "TP53"],
                ["protein_coding"],  # valid vendored category, not in custom map's values
                custom_gene_categories={"ACTB": "custom_category"},
            )


class TestNewPrismEnsemblVersions:
    def test_strip_ensembl_version_aligns_dense_and_sparse_mixture(self):
        ref = np.array(
            [
                [10.0, 20.0, 30.0],
                [5.0, 15.0, 25.0],
            ],
            dtype=np.float64,
        )
        mix_dense = np.array([[100.0, 200.0, 300.0]], dtype=np.float64)
        mix_sparse = scipy.sparse.csr_matrix(mix_dense)
        ref_genes = ["ENSG00000141510.1", "ENSG00000075624.12", "GENE.1"]
        mix_genes = ["ENSG00000141510", "ENSG00000075624", "GENE.1"]

        prism_dense = new_prism(
            reference=ref,
            cell_type_labels=["T", "B"],
            cell_state_labels=None,
            mixture=mix_dense,
            ref_gene_names=ref_genes,
            mixture_gene_names=mix_genes,
            outlier_cut=1.0,
            outlier_fraction=1.0,
            strip_ensembl_version=True,
        )
        prism_sparse = new_prism(
            reference=ref,
            cell_type_labels=["T", "B"],
            cell_state_labels=None,
            mixture=mix_sparse,
            ref_gene_names=ref_genes,
            mixture_gene_names=mix_genes,
            outlier_cut=1.0,
            outlier_fraction=1.0,
            strip_ensembl_version=True,
        )

        expected_genes = ("ENSG00000075624", "ENSG00000141510", "GENE.1")
        assert prism_dense.phi_cell_type.gene_names == expected_genes
        assert prism_sparse.phi_cell_type.gene_names == expected_genes
        np.testing.assert_allclose(
            prism_dense.phi_cell_type.phi,
            prism_sparse.phi_cell_type.phi,
        )
        np.testing.assert_allclose(
            prism_dense.mixture,
            prism_sparse.mixture.toarray(),
        )

    def test_strip_ensembl_version_sums_duplicates_and_preserves_par_y(self):
        ref = np.array(
            [
                [2.0, 3.0, 5.0],
                [4.0, 6.0, 10.0],
            ],
            dtype=np.float64,
        )
        mix = np.array([[10.0, 20.0, 30.0]], dtype=np.float64)
        ref_genes = [
            "ENSG00000167393.1",
            "ENSG00000167393.2",
            "ENSG00000167393.17_PAR_Y",
        ]
        mix_genes = [
            "ENSG00000167393.5",
            "ENSG00000167393.6",
            "ENSG00000167393.17_PAR_Y",
        ]

        with pytest.warns(UserWarning, match="duplicate gene ID"):
            prism = new_prism(
                reference=ref,
                cell_type_labels=["T", "B"],
                cell_state_labels=None,
                mixture=mix,
                ref_gene_names=ref_genes,
                mixture_gene_names=mix_genes,
                outlier_cut=1.0,
                outlier_fraction=1.0,
                strip_ensembl_version=True,
            )

        assert prism.phi_cell_type.gene_names == (
            "ENSG00000167393",
            "ENSG00000167393.17_PAR_Y",
        )
        # Summed duplicate counts: 10 + 20 = 30, PAR_Y stays 30
        np.testing.assert_allclose(prism.mixture, np.array([[30.0, 30.0]]))
        # Reference row 0: [2+3, 5] = [5, 5] -> normalized [0.5, 0.5]
        np.testing.assert_allclose(prism.phi_cell_type.phi[0], np.array([0.5, 0.5]))

    def test_zero_shared_genes_hints_strip_ensembl_version(self):
        ref = np.array([[10.0, 20.0]], dtype=np.float64)
        mix = np.array([[10.0, 20.0]], dtype=np.float64)

        with pytest.raises(ValueError, match="strip_ensembl_version=True"):
            new_prism(
                reference=ref,
                cell_type_labels=["T"],
                cell_state_labels=None,
                mixture=mix,
                ref_gene_names=["ENSG00000141510.1", "ENSG00000075624.2"],
                mixture_gene_names=["ENSG00000141510", "ENSG00000075624"],
                outlier_cut=1.0,
                outlier_fraction=1.0,
                strip_ensembl_version=False,
            )

    def test_few_shared_genes_warns_strip_ensembl_version(self):
        ref = np.array([[10.0, 20.0]], dtype=np.float64)
        mix = np.array([[10.0, 20.0]], dtype=np.float64)

        with pytest.warns(UserWarning, match="strip_ensembl_version=True"):
            new_prism(
                reference=ref,
                cell_type_labels=["T"],
                cell_state_labels=None,
                mixture=mix,
                ref_gene_names=["ACTB", "ENSG00000141510.1"],
                mixture_gene_names=["ACTB", "ENSG00000141510"],
                outlier_cut=1.0,
                outlier_fraction=1.0,
                strip_ensembl_version=False,
            )


class TestNewPrismStatesAndValidation:
    def test_colliding_state_raises_naming_both_types(self):
        ref = np.ones((3, 2), dtype=np.float64)
        mix = np.ones((1, 2), dtype=np.float64)
        genes = ["G1", "G2"]

        with pytest.raises(ValueError) as excinfo:
            new_prism(
                reference=ref,
                cell_type_labels=["TypeA", "TypeB", "TypeA"],
                cell_state_labels=["shared", "shared", "unique_a"],
                mixture=mix,
                ref_gene_names=genes,
                mixture_gene_names=genes,
                outlier_cut=1.0,
                outlier_fraction=1.0,
            )
        msg = str(excinfo.value)
        assert "TypeA" in msg
        assert "TypeB" in msg
        assert "disambiguate_states=True" in msg

    def test_disambiguate_states_prefixes_only_colliding(self):
        ref = np.array([[10.0, 1.0], [1.0, 10.0], [5.0, 5.0]], dtype=np.float64)
        mix = np.array([[10.0, 10.0]], dtype=np.float64)
        genes = ["G1", "G2"]

        prism = new_prism(
            reference=ref,
            cell_type_labels=["TypeA", "TypeB", "TypeA"],
            cell_state_labels=["shared", "shared", "unique_a"],
            mixture=mix,
            ref_gene_names=genes,
            mixture_gene_names=genes,
            outlier_cut=1.0,
            outlier_fraction=1.0,
            disambiguate_states=True,
        )
        assert set(prism.phi_cell_state.cell_names) == {
            "TypeA:shared",
            "TypeB:shared",
            "unique_a",
        }
        assert prism.map["TypeA"] == ("TypeA:shared", "unique_a")
        assert prism.map["TypeB"] == ("TypeB:shared",)

    def test_upfront_length_and_key_validations(self):
        ref = np.ones((2, 3), dtype=np.float64)
        mix = np.ones((2, 3), dtype=np.float64)
        genes = ["G1", "G2", "G3"]

        with pytest.raises(ValueError, match="ref_gene_names"):
            new_prism(
                reference=ref,
                cell_type_labels=["T", "B"],
                cell_state_labels=None,
                mixture=mix,
                ref_gene_names=["G1", "G2"],
                mixture_gene_names=genes,
            )

        with pytest.raises(ValueError, match="mixture_gene_names"):
            new_prism(
                reference=ref,
                cell_type_labels=["T", "B"],
                cell_state_labels=None,
                mixture=mix,
                ref_gene_names=genes,
                mixture_gene_names=["G1", "G2"],
            )

        with pytest.raises(ValueError, match="sample_names"):
            new_prism(
                reference=ref,
                cell_type_labels=["T", "B"],
                cell_state_labels=None,
                mixture=mix,
                ref_gene_names=genes,
                mixture_gene_names=genes,
                sample_names=["only_one"],
            )

        with pytest.raises(ValueError, match="key 'Missing'"):
            new_prism(
                reference=ref,
                cell_type_labels=["T", "B"],
                cell_state_labels=None,
                mixture=mix,
                ref_gene_names=genes,
                mixture_gene_names=genes,
                key="Missing",
            )

        with pytest.raises(ValueError, match="gene_names length"):
            cleanup_genes(
                _matrix(3),
                ["G1", "G2"],
                "count.matrix",
                species="hs",
                gene_group=[],
            )

        with pytest.raises(ValueError, match="gene_names length"):
            select_gene_type(
                _matrix(3),
                ["G1", "G2"],
                ["protein_coding"],
            )
