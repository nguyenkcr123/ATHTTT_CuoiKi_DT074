import json,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

class DatasetSplits(unittest.TestCase):
    def test_all_saved_splits_are_independent(self):
        for name in ['juliet','owasp','devign']:
            data=[json.loads(l) for l in (ROOT/f'data/processed/{name}.jsonl').read_text(encoding='utf8').splitlines()]
            for seed in [42,123,2026]:
                split=json.loads((ROOT/f'data/processed/{name}_seed{seed}_split.json').read_text())
                allids=[i for ix in split.values() for i in ix]
                self.assertEqual(len(allids),len(data));self.assertEqual(len(set(allids)),len(data))
                for a,b in [('train','validation'),('train','test'),('validation','test')]:
                    for field in ['group','code_sha256','template_sha256']:
                        self.assertFalse({data[i][field] for i in split[a]} & {data[i][field] for i in split[b]},(name,seed,a,b,field))
                for ix in split.values():self.assertEqual({data[i]['label'] for i in ix},{0,1})

if __name__=='__main__':unittest.main()
