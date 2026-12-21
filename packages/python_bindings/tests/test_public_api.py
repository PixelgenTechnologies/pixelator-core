"""Check that the extension module exposes its public names."""

import pixelator_core


def test_public_api() -> None:
    for name in (
        "find_graph_statistics",
        "run_connected_components",
        "run_label_propagation",
        "run_leiden",
        "run_leiden_from_parquet",
        "run_leiden_from_edges",
        "run_hybrid_community_detection",
        "run_edgelist",
        "encode_dna_2bit",
        "decode_dna_2bit",
        "PyGraphProperties",
        "__version__",
    ):
        assert hasattr(pixelator_core, name), f"missing export: {name!r}"
