"""Tiny detector CPU/GPU parity, connected shapes, boundaries, and seeds."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from argparse import Namespace
import numpy as np
from reborn import Engine
from run_support import reserve_run, fresh_seed, ScoreDistribution


def main():
    Path('validation').mkdir(exist_ok=True)
    cpu,gpu = Engine('cpu',123),Engine('gpu',123)
    rng = np.random.RandomState(53)
    report = {}
    try:
        fixtures = {
            'line': [(29,15),(30,15),(31,15),(32,15)],
            'square_corner': [(62,62),(63,62),(62,63),(63,63)],
            'T': [(31,31),(30,32),(31,32),(32,32)],
            'zigzag': [(31,31),(32,31),(32,32),(33,32)],
            'L_left_edge': [(0,40),(0,41),(0,42),(1,42)]}
        for name,pixels in fixtures.items():
            image = rng.randint(0,256,(1,64,64,3)).astype(np.uint8)
            for x,y in pixels:
                image[0,y,x] = [17,143,239]
            c,g = cpu.tiny(image)[0],gpu.tiny(image)[0]
            assert c['score'] == g['score'] == 1, (name,c,g)
            assert set(map(tuple,g['pixels'])) == set(pixels), (name,g)
            assert c['clusters_tested'] == g['clusters_tested']
            report[name] = g
        for name,pixels in {'diagonal':[(20,20),(21,21),(22,22),(23,23)],
                            'row_wrap':[(62,20),(63,20),(0,21),(1,21)]}.items():
            image = rng.randint(0,256,(1,64,64,3)).astype(np.uint8)
            for x,y in pixels:
                image[0,y,x] = [17,143,239]
            c,g = cpu.tiny(image)[0],gpu.tiny(image)[0]
            assert c['score'] == g['score'] < 1
            report[name] = g
        for _ in range(5):
            image = rng.randint(0,256,(1,48,53,3)).astype(np.uint8)
            c,g = cpu.tiny(image)[0],gpu.tiny(image)[0]
            assert c['score'] == g['score'] and c['clusters_tested']==g['clusters_tested']
        # Explicit seeds reproduce samples; fresh defaults do not restart seed 42.
        a = cpu.generate(1,32,32,'independent')
        repeat = Engine('cpu',123)
        np.testing.assert_array_equal(a,repeat.generate(1,32,32,'independent'))
        repeat.close()
        one,two = Engine('cpu'),Engine('cpu')
        assert one.seed != two.seed
        assert not np.array_equal(one.generate(1,32,32,'independent'),two.generate(1,32,32,'independent'))
        one.close(); two.close()
        with TemporaryDirectory(dir='.') as tmp:
            args = Namespace(output=str(Path(tmp)/'explicit'),mode='independent',scoring='tiny',seed=fresh_seed())
            reserve_run(args)
            try:
                reserve_run(args)
            except FileExistsError:
                pass
            else:
                raise AssertionError('Explicit output must never overwrite a run')
        distribution = ScoreDistribution()
        distribution.update(np.array([0.,0.5,1.]))
        summary = distribution.summary()
        assert summary['mean']==0.5 and sum(summary['histogram'])==3
        print('Tiny shapes, nonconnections, edges, CPU/GPU parity, seeds and run collision checks passed')
        Path('validation/tiny_report.json').write_text(json.dumps(report,indent=2))
    finally:
        cpu.close(); gpu.close()
    assert gpu.xp.get_default_memory_pool().total_bytes()==0


if __name__ == '__main__':
    main()
