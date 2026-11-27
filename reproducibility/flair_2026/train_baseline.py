"""Portable launcher for the archived FLAIR recipe; see README.md."""
import argparse
import datetime
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
import types

ROOT = Path(__file__).resolve().parent
from runtime import materialize_runtime, load_inputs
SOURCE = materialize_runtime('baselines')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SOURCE))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()


def dump(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=['sam-lora-r64', 'sam-adapter'], required=True)
    parser.add_argument('--phase', choices=['smoke', 'formal'], required=True)
    parser.add_argument('--audit-dir', type=Path, required=True)
    args, forwarded = parser.parse_known_args()
    audit = args.audit_dir
    audit.mkdir(parents=True, exist_ok=True)
    plan = load_inputs()
    formal_order = json.loads((ROOT / 'sampler_order.json').read_text())
    import torch
    import deepspeed
    from torch.utils.data import DistributedSampler
    from utils.LISA_4C.Npy4CJsonDataset import JsonPotsdamReasoningDataset

    original_initialize = deepspeed.initialize
    consumption = {'microbatches': 0}

    def initialize(*positional, **kwargs):
        model = kwargs['model']
        parameters = dict(model.named_parameters())
        image_parameters = sum(v.numel() for k,v in parameters.items() if v.requires_grad and 'visual_model.image_encoder.' in k)
        total_parameters = sum(v.numel() for v in parameters.values() if v.requires_grad)
        assert image_parameters == (11797760 if args.variant=='sam-lora-r64' else 1509200)
        common = hashlib.sha256()
        for name,value in sorted(parameters.items()):
            if value.requires_grad and 'visual_model.image_encoder.' not in name:
                common.update(name.encode());common.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        dump(audit / 'parameter_audit.json', {'image_trainable_parameters': image_parameters,
             'total_trainable_parameters': total_parameters, 'common_initialization_sha256': common.hexdigest(),
             'variant': args.variant})
        result = original_initialize(*positional, **kwargs)
        engine, optimizer, loader, scheduler = result
        sampler = loader.data_sampler
        assert isinstance(sampler, DistributedSampler)
        assert sampler.seed==0 and sampler.epoch==0 and sampler.num_replicas==1 and sampler.rank==0
        before = torch.get_rng_state().clone()
        order = list(iter(sampler))
        assert torch.equal(before, torch.get_rng_state()), 'Sampler preview must not consume model RNG'
        dataset = loader.dataset
        if args.phase=='formal':
            assert len(dataset)==44416 and order==formal_order
        image_index = {os.path.abspath(dataset._resolve_path(row['image_path_rgb'])): i
                       for i,row in enumerate(dataset.samples)}
        dump(audit / 'sampler_audit.json', {'class': type(sampler).__name__, 'seed': sampler.seed,
             'epoch': sampler.epoch, 'samples': len(order), 'original_order_preserved': True,
             'preview_preserves_rng': True, 'order_sha256': hashlib.sha256(json.dumps(order).encode()).hexdigest()})
        original_step = engine.step
        step_counter = {'micro': 0}
        def audited_step(*a, **kw):
            step_counter['micro'] += 1
            if step_counter['micro'] == 20:
                gradients = model._adaptation_gradient_max
                dump(audit/'gradient_audit.json', gradients)
                missing = [k for k,v in gradients.items() if v <= 0]
                if missing: raise RuntimeError('No gradient after ten updates: '+repr(missing))
                for hook in model._adaptation_hooks: hook.remove()
            return original_step(*a, **kw)
        engine.step = audited_step
        original_forward = engine.forward
        def forward(this, *inputs, **batch):
            if this.training and not batch.get('inference', False):
                indices = [image_index[os.path.abspath(f)] for f in batch['image_paths']]
                start = consumption['microbatches']
                assert indices == order[start:start+len(indices)], 'Consumed sample order changed'
                consumption['microbatches'] += len(indices)
                with (audit/'input_order.jsonl').open('a') as f:
                    f.write(json.dumps({'microbatch': start, 'indices': indices, 'image_paths': batch['image_paths']})+'\n')
                if consumption['microbatches'] % 20==0 or start<2:
                    dump(audit/'training_progress.json', {'microbatches': consumption['microbatches'],
                         'optimizer_updates_approximately': consumption['microbatches']//2,
                         'target_updates': 22208 if args.phase=='formal' else 12})
            return original_forward(*inputs, **batch)
        engine.forward = types.MethodType(forward, engine)
        return result
    deepspeed.initialize = initialize
    os.environ['POTSDAM_CAPACITY_VARIANT'] = args.variant
    if args.variant == 'sam-lora-r64':
        from model.potsdam_sam_lora import install_controls
    else:
        from model.potsdam_sam_adapter import install_controls
    install_controls()
    from model.flair_adaptation import AdaptationLISA
    from utils.LISA_4C.atomic_trainable_checkpoint import save_training_checkpoint_atomic
    from adaptation_audit import finalize
    module = importlib.import_module('utils.LISA_4C.train_spca')
    module.LISAForCausalLM = AdaptationLISA
    module.finalize_adaptation_model = lambda model, config: finalize(model, config, args.variant, audit)
    module.save_training_checkpoint = save_training_checkpoint_atomic
    original_parse = module.parse_args
    def parse(argv):
        resolved = original_parse(argv)
        recipe = json.loads((ROOT/'recipes.json').read_text())[
            'flair-mainline-full-s42-onepass']['config']
        keys = ['batch_size','grad_accumulation_steps','val_batch_size','lr','beta1','beta2','precision',
                'image_size','clip_image_size','model_max_length','lora_r','lora_alpha','lora_dropout',
                'lora_target_modules','ce_loss_weight','bce_loss_weight','dice_loss_weight','nir_mode','rgb_indices']
        if args.phase=='formal':keys += ['epochs','steps_per_epoch','eval_every']
        for key in keys:
            value = getattr(resolved,key)
            if isinstance(value,tuple):value=list(value)
            assert value==recipe[key],(key,value,recipe[key])
        assert resolved.seed in (42,123,3407) and not resolved.auto_resume and not resolved.resume
        dump(audit/'recipe_audit.json',{'matches_original_recipe':True,'checked_keys':keys,
             'seed':resolved.seed,'phase':args.phase,'updates':resolved.epochs*resolved.steps_per_epoch})
        assert Path(resolved.train_json).resolve() == Path(plan['train']['path']).resolve()
        assert Path(resolved.val_json).resolve() == Path(plan['validation']['path']).resolve()
        return resolved
    module.parse_args = parse
    module.main(forwarded)
    assert consumption['microbatches'] == (44416 if args.phase=='formal' else 24)
    dump(audit/'wrapper_completion.json', {'complete': True, 'phase': args.phase, 'variant': args.variant,
         'consumed_queries': consumption['microbatches'], 'original_recipe_unchanged': True,
         'completed_at': datetime.datetime.now(datetime.timezone.utc).isoformat()})


if __name__ == '__main__': main()
