"""Gene identifier normalisation and STRING -> symbol alignment."""

import pytest

from cofi_gene.gene_ids import (align_string_to_symbols, normalize_symbol,
                               parse_string_protein_info, strip_version_suffix)


def test_symbol_normalisation_rules():
    assert normalize_symbol(" tp53 ") == "TP53"
    assert normalize_symbol("ENSG00000141510.17") == "ENSG00000141510"
    assert strip_version_suffix("9606.ENSP00000269305") == "9606.ENSP00000269305"
    for placeholder in ("", "  ", "nan", "None", "-", "N/A"):
        assert normalize_symbol(placeholder) == ""


# --------------------------------------- B: only Ensembl version suffixes
def test_only_ensembl_stable_id_versions_are_stripped():
    """A version suffix is stripped only when the *whole* id is an Ensembl id."""
    for versioned, expected in (
            ("ENSG00000141510.17", "ENSG00000141510"),     # gene
            ("ENST00000269305.8", "ENST00000269305"),      # transcript
            ("ENSP00000269305.2", "ENSP00000269305"),      # protein
            ("ENSMUSG00000059552.5", "ENSMUSG00000059552"),  # species in the id
            ("9606.ENSP00000269305.4", "9606.ENSP00000269305"),  # STRING prefix
    ):
        assert strip_version_suffix(versioned) == expected
    for untouched in ("ENSG00000141510", "9606.ENSP00000269305",
                      "TEST.1", "TEST.2", "ABC.123", "TP53", "HLA.DRA"):
        assert strip_version_suffix(untouched) == untouched


def test_plain_symbols_with_a_dot_number_stay_distinct():
    """``TEST.1`` and ``TEST.2`` are different genes, not one symbol ``TEST``."""
    assert normalize_symbol(" test.1 ") == "TEST.1"
    assert normalize_symbol("test.2") == "TEST.2"
    assert normalize_symbol("TEST.1") != normalize_symbol("TEST.2")
    # case/whitespace/placeholder semantics are unchanged
    assert normalize_symbol(" ENSG00000141510.17 ") == "ENSG00000141510"
    assert normalize_symbol(" nan ") == ""
    assert parse_string_protein_info(
        ["p1\tTEST.1\t10\t\n", "p2\tTEST.2\t10\t\n"]) == {"p1": "TEST.1", "p2": "TEST.2"}


def test_feature_rows_differing_only_by_a_dot_suffix_are_kept_in_order(tmp_path):
    import numpy as np

    from cofi_gene.pipeline import PipelineConfig, _load_features

    matrix = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    np.save(tmp_path / "features.npy", matrix)
    (tmp_path / "gene_order.txt").write_text("TEST.2\nTP53\nTEST.1\n", encoding="utf-8")
    symbols, loaded = _load_features(PipelineConfig(
        gene_text=str(tmp_path / "features.npy"),
        gene_order=str(tmp_path / "gene_order.txt")))
    assert symbols == ("TEST.2", "TP53", "TEST.1")
    assert np.array_equal(loaded, matrix)          # rows keep their original values


def test_feature_rows_that_still_collapse_are_rejected(tmp_path):
    import numpy as np

    from cofi_gene.pipeline import PipelineConfig, _load_features

    np.save(tmp_path / "features.npy", np.zeros((2, 2), dtype=np.float32))
    (tmp_path / "gene_order.txt").write_text("ENSG00000141510.17\nENSG00000141510\n",
                                            encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate symbols"):
        _load_features(PipelineConfig(gene_text=str(tmp_path / "features.npy"),
                                      gene_order=str(tmp_path / "gene_order.txt")))


def test_processed_build_records_the_gene_id_rule_version(processed_dataset):
    """A build names the normalisation rule it used (older datasets keep their own)."""
    from cofi_gene.gene_ids import GENE_ID_RULE_VERSION

    rule = processed_dataset.meta["gene_id_rule"]
    assert rule["version"] == GENE_ID_RULE_VERSION
    assert "Ensembl" in rule["version_suffix"]


def test_protein_info_parsing_skips_comments_and_unusable_symbols():
    lines = [
        "#string_protein_id\tpreferred_name\tprotein_size\tannotation\n",
        "9606.ENSP00000000001\tTP53\t393\t tumour protein\n",
        "9606.ENSP00000000002\tnan\t100\tbroken\n",
        "\n",
        "9606.ENSP00000000003\tEGFR\t1210\t\n",
    ]
    mapping = parse_string_protein_info(lines)
    assert mapping == {"9606.ENSP00000000001": "TP53", "9606.ENSP00000000003": "EGFR"}


def test_alignment_reports_conflicts_and_unmapped_proteins():
    protein_to_symbol = {
        "p1": "TP53", "p2": "TP53", "p3": "EGFR", "p4": "NOTINUNIVERSE"}
    chosen, report = align_string_to_symbols(
        ["p1", "p2", "p3", "p4", "p_missing"], protein_to_symbol,
        allowed_symbols={"TP53", "EGFR"})
    # deterministic winner among colliding proteins: lexicographically smallest id
    assert chosen == {"p1": "TP53", "p3": "EGFR"}
    assert report.n_symbol_conflicts == 1
    assert report.conflicts["TP53"] == ("p1", "p2")
    assert report.n_unmapped_proteins == 2
    assert report.n_unique_symbols == 2
    payload = report.as_dict()
    assert payload["n_mapped_proteins"] == 2
    assert "p_missing" in payload["examples_unmapped"]


def test_alignment_without_allowed_universe_keeps_every_mapped_symbol():
    chosen, report = align_string_to_symbols(["a", "b"], {"a": "X", "b": "Y"})
    assert chosen == {"a": "X", "b": "Y"}
    assert report.n_unmapped_proteins == 0
    with pytest.raises(TypeError):
        align_string_to_symbols(None, {})
