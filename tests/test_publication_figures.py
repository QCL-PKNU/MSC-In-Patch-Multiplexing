"""Publication inputs, standalone execution, and final figure semantics."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from pypdf import PdfReader
import pytest

from msc_multiplexing import plotting


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_frozen_measurements_and_site_coverage():
    for name in plotting.FIGURES:
        plotting.verify_inputs(plotting.DATA_ROOT / name)
    f7 = rows(plotting.DATA_ROOT / "figure7/measured.csv")
    f11 = rows(plotting.DATA_ROOT / "figure11/measured.csv")
    assert len(f7) == 240 and len(f11) == 228
    f7_index = {(int(r["d"]), float(r["p"]), r["method"], int(r["G_dB"])):
                tuple(int(r[k]) for k in ("shots", "kept", "errors")) for r in f7}
    for r in f11:
        key = int(r["d"]), float(r["p"]), r["method"], int(r["G_label"])
        assert f7_index[key] == tuple(int(r[k]) for k in ("attempts", "kept", "errors"))
    cases = {(int(r["d"]), float(r["p"])) for r in f7 if r["method"] == "connected"}
    assert len(cases) == 6
    assert {int(r["shots"]) for r in f7 if r["method"] == "connected"} == {2_000_000_000}
    assert any(int(r["errors"]) == 0 for r in f7)
    sites = rows(plotting.DATA_ROOT / "geometry/verified_sites.csv")
    assert len(sites) == 253
    assert all(r[k] == "True" for r in sites for k in (
        "IC_verified", "direct_escape_verified", "optimized_schedule_verified"))
    geometry = json.loads((plotting.DATA_ROOT / "geometry/layout_geometry.json").read_text())
    assert [r["N"] for r in geometry if r["d"] == 3] == [12, 20, 24, 48, 72]
    assert [r["N"] for r in geometry if r["d"] == 5] == [5, 8, 16, 20, 28]
    points = rows(plotting.DATA_ROOT / "tradeoff/scatter_points.csv")
    ratios = rows(plotting.DATA_ROOT / "tradeoff/ratios.csv")
    assert len(points) == len(ratios) == 40
    for p, r in zip(points, ratios, strict=True):
        assert (p["d"], p["D"], p["p"]) == (r["d"], r["D"], r["p"])
        assert math.isclose(float(p["cost"]), float(r["mux_qr"]) / float(r["gidney_qr"]), rel_tol=1e-13)
        assert float(p["speed_low95"]) == 1 / float(r["rounds_high95"])
        assert float(p["speed_high95"]) == 1 / float(r["rounds_low95"])


def test_modified_release_is_rejected(tmp_path):
    (tmp_path / "values.csv").write_text("altered data\n")
    (tmp_path / "manifest.json").write_text(json.dumps({
        "inputs_sha256": {"values.csv": hashlib.sha256(b"released data\n").hexdigest()}}))
    with pytest.raises(ValueError, match="checksum mismatch"):
        plotting.verify_inputs(tmp_path)


def test_all_final_renderers_are_standalone(tmp_path):
    assert plotting.main(["--figure", "all", "--output", str(tmp_path)]) == 0
    for name, stem in (("figure7", "Figure7"), ("figure11", "Figure11"),
                       ("geometry", "Figure12"), ("tradeoff", "Figure13")):
        for ext in ("png", "pdf", "svg"):
            assert (tmp_path / name / f"{stem}.{ext}").stat().st_size > 1000
        assert len(PdfReader(tmp_path / name / f"{stem}.pdf").pages) == 1
        plotting.verify_inputs(plotting.DATA_ROOT / name)
    for name in ("figure7", "figure11"):
        assert (tmp_path / name / "measured.csv").read_bytes() == (plotting.DATA_ROOT / name / "measured.csv").read_bytes()
        expected = rows(plotting.DATA_ROOT / name / "extrapolated.csv")
        actual = rows(tmp_path / name / "extrapolated.csv")
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            assert a.keys() == b.keys()
            for key in a:
                try:
                    np.testing.assert_allclose(float(a[key]), float(b[key]), rtol=1e-12, atol=0)
                except ValueError:
                    assert a[key] == b[key]
    geometry = json.loads((tmp_path / "geometry/geometry_validation.json").read_text())
    assert geometry["verified_sites"] == 253 and geometry["shared_interface_data"] == 2
    svg = ET.parse(tmp_path / "geometry/Figure12.svg")
    text = "".join(svg.getroot().itertext())
    assert "Compatible interface" in text and "Rotate the whole IC" in text
    assert all(label in text for label in ("Corner", "Edge", "Interior"))
    plain = PdfReader(tmp_path / "tradeoff/Figure13.pdf").pages[0]
    tight = PdfReader(tmp_path / "tradeoff/Figure13_tight.pdf").pages[0]
    assert plain.extract_text() == tight.extract_text()
    assert plain.get_contents().get_data() == tight.get_contents().get_data()
    box = json.loads((plotting.DATA_ROOT / "tradeoff/crop.json").read_text())["output_page_box_pt"]
    # PDF decimal serialization rounds coordinates below one millionth of a point.
    np.testing.assert_allclose(list(tight.mediabox), box, rtol=0, atol=1e-6)
    assert "Completion speedup" in tight.extract_text()
    assert "No speedup" in tight.extract_text()
    assert float(tight.mediabox.height) < float(plain.mediabox.height)
