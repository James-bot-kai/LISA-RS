import ast
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime import materialize_runtime, sha
from run import METHODS, training_args
from summarize import summarize


class ReleaseTest(unittest.TestCase):
    def test_all_runtime_sources_and_assembled_files_match(self):
        manifests = json.loads((ROOT/'runtime_manifest.json').read_text())
        for name, files in manifests.items():
            assembled = materialize_runtime(name)
            for relative, info in files.items():
                with self.subTest(runtime=name, file=relative):
                    self.assertEqual(sha(ROOT/info['file']), info['sha256'])
                    self.assertEqual(sha(assembled/relative), info['sha256'])
                    if relative.endswith('.py'):
                        ast.parse((assembled/relative).read_text())

    def test_formal_recipes_match_archived_hyperparameters(self):
        recipes = json.loads((ROOT/'recipes.json').read_text())
        paths = {'train':{'path':'train.json'},'validation':{'path':'dev.json'}}
        for method in METHODS:
            cli = training_args(method,42,paths,Path('/data'),Path('/weights'),Path('/out'))
            recipe = recipes['flair-mainline-native4-b2-s42-onepass' if method == 'baseline-rgbnir'
                             else 'flair-mainline-full-s42-onepass']['config']
            for key, expected in recipe.items():
                with self.subTest(method=method,key=key):
                    value = cli[cli.index('--'+key)+1]
                    if isinstance(expected,list):
                        actual = list(map(int,value.split(',')))
                    elif isinstance(expected,str):
                        actual = value
                    else:
                        actual = type(expected)(value)
                    self.assertEqual(actual,expected)
            self.assertIn('--no_auto_resume',cli)
            if method == 'baseline-rgbnir':
                self.assertEqual(cli[cli.index('--sam_unfreeze_first_blocks')+1],'2')
                self.assertEqual(cli[cli.index('--nir_kernel_init')+1],'mean')

    def test_sampler_is_a_complete_permutation(self):
        order = json.loads((ROOT/'sampler_order.json').read_text())
        self.assertEqual(sorted(order),list(range(44416)))

    def test_metrics_use_foreground_counts_and_keep_zero(self):
        import numpy as np
        spec = importlib.util.spec_from_file_location('archived_metrics',ROOT/'snapshot/utils/LISA_4C/metrics.py')
        metrics = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(metrics)
        result = metrics.compute_binary_metrics(np.array([1,1,0,0],bool),np.array([1,0,1,0],bool))
        self.assertEqual([result[k] for k in ['tp','fp','fn','tn']],[1,1,1,1])
        self.assertAlmostEqual(result['iou'],1/3)
        result = metrics.compute_binary_metrics(np.zeros(4,bool),np.array([1,0,0,0],bool))
        self.assertEqual(result['iou'],0)

    def make_results(self, directory):
        paths=[]
        for i,value in enumerate([.5,.6,.7]):
            row={'complete':True,'samples':42398,
                 'spec':{'checkpoint_sha256':str(i)*64,'model_type':'full',
                         'manifest_sha256':'b887a77baeeb7c11f58fa9e17e5bc99477b722f085273b7291583c28ac84a2cf'},
                 'modes':{'reference':{'gIoU':value,'cIoU':value,'mIoU':value}}}
            p=Path(directory)/f'{i}.json';p.write_text(json.dumps(row));paths.append(p)
        return paths

    def test_summary_uses_sample_sd(self):
        with tempfile.TemporaryDirectory() as d:
            result=summarize(self.make_results(d))
            self.assertAlmostEqual(result['metrics']['gIoU']['mean'],60)
            self.assertAlmostEqual(result['metrics']['gIoU']['sample_sd'],statistics.stdev([50,60,70]))

    def test_summary_rejects_repeated_checkpoint_and_changed_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            paths=self.make_results(d)
            with self.assertRaisesRegex(ValueError,'Repeated checkpoint'):
                summarize([paths[0],paths[0],paths[2]])
            row=json.loads(paths[1].read_text());row['spec']['manifest_sha256']='different'
            paths[1].write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError,'Mixed manifest'):
                summarize(paths)

    def test_summary_rejects_partial_evaluations(self):
        with tempfile.TemporaryDirectory() as d:
            paths=self.make_results(d)
            row=json.loads(paths[1].read_text());row['complete']=False
            paths[1].write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError,'complete'):
                summarize(paths)


if __name__ == '__main__':
    unittest.main()
