"""A pin-prick crack in the garment mesh must not hide the garment; a real hole must."""

from tryon.reconstruct.validate import MAX_TINY_HOLE_EDGES, ValidationReport, _report_holes


def test_no_holes_is_clean():
    r = ValidationReport()
    _report_holes(r, 0)
    assert r.ok and not r.warnings and r.metrics["hole_edges"] == 0


def test_one_open_edge_is_only_a_warning():
    r = ValidationReport()
    _report_holes(r, 1)
    assert r.ok and any("tiny crack" in w for w in r.warnings)


def test_more_than_the_limit_is_an_error():
    r = ValidationReport()
    _report_holes(r, MAX_TINY_HOLE_EDGES + 1)
    assert not r.ok and "holes" in r.errors[0]
