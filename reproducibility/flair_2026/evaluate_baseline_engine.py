"""Locked baseline inference through the same BF16 execution engine as validation.

No optimizer update is performed. The saved compact tensors are reloaded and
verified exactly. Inputs, mask threshold, per-query records and aggregation
are the existing independently audited evaluator's implementations.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent
from runtime import materialize_runtime
sys.path.insert(0,str(materialize_runtime('baselines')))
sys.path.insert(0,str(ROOT))
import torch
import deepspeed
import train_baseline

parser=argparse.ArgumentParser(add_help=False)
parser.add_argument('--evaluation-spec',type=Path,required=True)
args,remaining=parser.parse_known_args()
sys.argv=[sys.argv[0],*remaining]
spec=json.loads(args.evaluation_spec.read_text())
assert spec['modes']==['reference']
assert spec['model_type']==remaining[remaining.index('--variant')+1]
output=Path(remaining[remaining.index('--audit-dir')+1]).parent
original_initialize=deepspeed.initialize


def initialize(*a,**kw):
    engine,optimizer,loader,scheduler=original_initialize(*a,**kw)
    module_spec=importlib.util.spec_from_file_location('audited_locked_evaluator',materialize_runtime('evaluation')/'scripts/evaluate_locked.py')
    evaluator=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(evaluator)
    assert evaluator.sha(spec['checkpoint'])==spec['checkpoint_sha256']
    assert evaluator.sha(spec['manifest'])==spec['manifest_sha256']
    assert not (output/'records.jsonl').exists(), 'Existing records require investigation'
    payload=torch.load(spec['checkpoint'],map_location='cpu')
    state=evaluator.align_state(payload['module'],engine.module)
    _,unexpected=engine.module.load_state_dict(state,strict=False)
    assert not unexpected
    own=engine.module.state_dict()
    for k,v in state.items():
        assert k in own and torch.equal(own[k].detach().cpu(),v.to(own[k].dtype)),k
    evaluator.dump(output/'checkpoint_load_audit.json',{
        'checkpoint':spec['checkpoint'],'sha256':spec['checkpoint_sha256'],
        'saved_tensors_exactly_loaded':len(state),'checkpoint_client_state':payload.get('client_state'),
        'execution':'training-compatible BF16 engine; inference only; zero optimizer updates',
        'cuda_device':torch.cuda.get_device_name(0)})
    del payload,state,own
    engine.eval()
    tokenizer=evaluator.build_tokenizer(spec['base_model'],512)
    dataset=evaluator.JsonPotsdamReasoningDataset(spec['manifest'],spec['dataset_base'],tokenizer=tokenizer,
              image_size=1024,clip_image_size=336,nir_mode='real')
    maximum=min(len(dataset),spec.get('max_samples',len(dataset)))
    records=[]
    for index in range(maximum):
        start=time.perf_counter();item=dataset[index];source=dataset.samples[index]
        gt=item[4][0].numpy();valid=gt>=0;target=gt>.5
        fraction=float(target.sum()/max(1,valid.sum()))
        area='<1%' if fraction<.01 else '1-5%' if fraction<.05 else '5-20%' if fraction<.2 else '>=20%'
        prediction=evaluator.reference_mask(engine,tokenizer,item)
        metrics=evaluator.compute_binary_metrics(prediction[valid],target[valid])
        row={'index':index,'id':source.get('id',str(index)),'class':source['sampled_classes'][0],
             'domain':source.get('source_domain'),'image':source['image_path_rgb'],
             'prompt_style':source.get('prompt_style','unspecified'),'mode':'reference',
             'gt_fraction':fraction,'area_bin':area,'seconds':time.perf_counter()-start,
             **{k:metrics[k] for k in ['tp','fp','fn','tn','iou']}}
        records.append(row)
        with (output/'records.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        if (index+1)%100==0 or index+1==maximum:
            evaluator.dump(output/'progress.json',{'samples_done':index+1,'total_samples':maximum,
                'modes':['reference'],'summary':{'reference':evaluator.aggregate(records)}})
            print('EVALUATED',index+1,'/',maximum,flush=True)
    evaluator.dump(output/'result.json',{'complete':True,'spec':spec,'samples':maximum,
        'modes':{'reference':evaluator.aggregate(records)},'scope':spec['scope'],
        'execution':'Training-compatible BF16 engine; no training updates',
        'source_hashes':{str(p.relative_to(ROOT)):evaluator.sha(p) for p in
            [Path(__file__),ROOT/'train_baseline.py',ROOT/'adaptation_audit.py',materialize_runtime('evaluation')/'scripts/evaluate_locked.py']}})
    print('BASELINE_EVALUATION_COMPLETE',evaluator.aggregate(records)['gIoU'],flush=True)
    raise SystemExit(0)


deepspeed.initialize=initialize
train_baseline.main()
