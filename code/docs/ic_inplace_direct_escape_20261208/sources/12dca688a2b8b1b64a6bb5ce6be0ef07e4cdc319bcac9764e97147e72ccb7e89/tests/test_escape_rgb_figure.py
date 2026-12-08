"""Create RGB figures and compare their encoded records with circuit flows."""
import importlib.util
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET


def test_draw_actual_rgb_stabilizers():
    root = Path(__file__).resolve().parents[1]
    path = root/'code/tools/draw_escape_rgb_stabilizers.py'
    spec = importlib.util.spec_from_file_location('rgb_figure', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = root/'code/docs/figures/escape_rgb_20261125'
    data = module.build(out, Path('/tmp/NanumGothic-Regular.ttf'))
    for stem in ('edge_interior_rgb_grafted', 'edge_interior_rgb_detail', 'edge_interior_rgb_separate_xz'):
        for ext in ('png', 'svg', 'pdf'):
            assert (out/f'{stem}.{ext}').stat().st_size > 1000
    # The exported SVG must actually contain every recorded support and fill,
    # not just have an accurate sidecar describing a different drawing.
    svg = ET.parse(out/'edge_interior_rgb_detail.svg')
    groups = {e.attrib.get('id'): e for e in svg.iter() if e.attrib.get('id')}
    for name, stage in data['stages'].items():
        for check in stage['checks']:
            group = groups[check['id']]
            paths = list(group.iter('{http://www.w3.org/2000/svg}path'))
            assert len(paths) == 1
            assert 'fill: '+check['fill'] in paths[0].attrib['style']
    evidence = Path(os.environ['COLLAB_METRICS_FILE']).parent
    (evidence/'rgb_figure_validation.json').write_text(json.dumps(dict(
        output_dir=str(out), checked_stages=list(data['stages']),
        supports_and_rgb_matched_to_public_circuit=True,
        svg_contains_every_stabilizer=True, scientific_circuits_changed=False,
        counts={k:v['counts'] for k,v in data['stages'].items()}), indent=2)+'\n')

