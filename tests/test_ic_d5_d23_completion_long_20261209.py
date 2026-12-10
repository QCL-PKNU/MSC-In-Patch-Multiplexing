import multiprocessing
import ic_d5_d23_completion_20261209 as completion

def test_long_search():
    with multiprocessing.get_context('spawn').Pool(2) as pool:
        rows=list(pool.imap_unordered(completion.long_worker,['native','template151']))
    assert all(r['completed'] for r in rows)
    completion.study.atlas.write(completion.OUT/'long_summary.json',dict(completed=True,rows=rows,
        passed=sum(r['passed'] for r in rows),scope='Individual passed flags decide physical acceptance.'))
