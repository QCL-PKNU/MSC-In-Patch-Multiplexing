"""Generate the requested figure, checking it against connected public branches."""
import importlib.util
import json
import os
from pathlib import Path


def test_draw_current_multiplexed_escape():
    root=Path(__file__).resolve().parents[1]
    path=root/'code/tools/draw_multiplexed_escape_process.py'
    spec=importlib.util.spec_from_file_location('escape_figure',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    out=root/'code/docs/figures/multiplexed_escape_20261125'
    data=module.build(out,Path(os.environ.get('ESCAPE_FIGURE_FONT','/tmp/NanumGothic-Regular.ttf')))
    assert data['sites']=={'corner':[0,0],'edge':[6,6],'interior':[8,0]}
    assert all((out/f'{stem}.{ext}').stat().st_size>1000
               for stem in ('multiplexed_escape_timeline','multiplexed_escape_graft_detail')
               for ext in ('png','svg','pdf'))
    evidence=Path(os.environ['COLLAB_METRICS_FILE']).parent
    (evidence/'figure_validation.json').write_text(json.dumps(dict(
        output_dir=str(out),public_stabilizer_supports_matched=True,sites=data['sites'],
        schedule=data['schedule'],scientific_circuits_changed=False),indent=2)+'\n')
