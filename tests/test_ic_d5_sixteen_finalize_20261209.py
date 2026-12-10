"""Select an audited D23 witness, or explicitly retain unresolved winners."""
import shutil
import test_ic_d5_spaced_scale_20261209 as main
import test_ic_d5_d23_sixteen_20261209 as sixteen
import ic_d5_spaced_branches_20261209 as fixed

def test_finalize_branches(monkeypatch):
    sources=[main.OUT/'probes/d5_D23/0519.json',
             main.OUT/'templates/151/d5_D23/0519.json',main.OUT/'templates/77/d5_D23/0519.json']
    rows=[main.read(p) for p in sources];assert all(r['completed'] for r in rows)
    i=next((i for i,r in enumerate(rows) if r['passed']),0);source=sources[i];row=rows[i]
    dest=sixteen.OUT/'validation/d5_D23/jobs/0519.json'
    main.study.atlas.write(dest,dict(row,source_job=str(source.relative_to(main.ROOT)),source_job_sha256=main.study.sha(source),
        attempts=[dict(path=str(p.relative_to(main.ROOT)),sha256=main.study.sha(p),passed=r['passed'],status=r['status']) for p,r in zip(sources,rows)]))
    if row['passed']:shutil.copyfile(source.with_suffix('.stim'),dest.with_suffix('.stim'))
    monkeypatch.setattr(main.validation,'LAYOUTS',sixteen.OUT/'layouts')
    monkeypatch.setattr(main.validation,'OUT',sixteen.OUT/'validation')
    fixed.test_all_winners_in_full_parallel_layout(5,23)
