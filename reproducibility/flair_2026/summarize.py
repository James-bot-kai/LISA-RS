"""Compute three-run mean and sample SD from evaluator results (no table overrides)."""
import argparse
import json
from pathlib import Path
import statistics


def summarize(paths, mode='reference'):
    if len(paths) != 3:
        raise ValueError('Supply exactly three independently trained checkpoints')
    results = [json.loads(Path(p).read_text()) for p in paths]
    if not all(r.get('complete') for r in results):
        raise ValueError('Every evaluation must be complete')
    specs = [r['spec'] for r in results]
    if len({s['checkpoint_sha256'] for s in specs}) != 3:
        raise ValueError('Repeated checkpoint is not an independent training run')
    for key in ['manifest_sha256', 'model_type']:
        if len({s[key] for s in specs}) != 1:
            raise ValueError('Mixed '+key)
    counts = {r['samples'] for r in results}
    if len(counts) != 1:
        raise ValueError('Different query counts')
    if next(iter(counts)) != 42398:
        raise ValueError('This summary requires the complete 42398-query FLAIR test')
    if any(s['manifest_sha256'] != 'b887a77baeeb7c11f58fa9e17e5bc99477b722f085273b7291583c28ac84a2cf' for s in specs):
        raise ValueError('Not the published independent test manifest')
    metrics = {}
    for key in ['gIoU','cIoU','mIoU']:
        values = [float(r['modes'][mode][key])*100 for r in results]
        if any(not 0 <= v <= 100 for v in values):
            raise ValueError('Invalid metric: '+key)
        metrics[key] = {'mean':statistics.mean(values),'sample_sd':statistics.stdev(values),
                        'individual_values':values}
    return {'unit':'percent','mode':mode,'test_queries':next(iter(counts)),
            'model_type':specs[0]['model_type'],'metrics':metrics,
            'checkpoint_sha256':[s['checkpoint_sha256'] for s in specs]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',nargs=3,type=Path)
    parser.add_argument('--mode',choices=['reference','generated'],default='reference')
    args = parser.parse_args()
    print(json.dumps(summarize(args.results,args.mode),indent=2))
