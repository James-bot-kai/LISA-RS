"""Restore the declared image-adaptation policy before optimizer construction."""
import hashlib
import json
from pathlib import Path


def finalize(model, config, variant, audit):
    import torch
    visual = model.get_model().visual_model
    pretrained_encoder = visual.image_encoder.original_encoder
    if variant == 'sam-lora-r64':
        from model.potsdam_sam_lora import SamLoRAEncoder
        encoder = SamLoRAEncoder(pretrained_encoder, 64)
    else:
        from model.potsdam_sam_adapter import SamAdapterEncoder
        encoder = SamAdapterEncoder(pretrained_encoder)
    visual.image_encoder = encoder
    encoder.enable_training()
    image_count = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    expected = 11797760 if variant == 'sam-lora-r64' else 1509200
    assert image_count == expected, (image_count, expected)
    forbidden = [n for n,p in encoder.original_encoder.named_parameters()
                 if p.requires_grad and not (n.startswith('patch_embed.') or '.sam_lora_' in n)]
    assert not forbidden, forbidden
    assert not any(p.requires_grad for p in model.get_model().get_vision_tower().parameters())
    common = hashlib.sha256()
    for name, value in sorted(model.named_parameters()):
        if value.requires_grad and 'visual_model.image_encoder.' not in name:
            common.update(name.encode())
            common.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    # Cross-run initialization equality is recorded by each run's hash.
    # No private server filesystem is consulted by this public launcher.
    expected_common = None
    probes = {'nir_kernel': encoder.original_encoder.patch_embed.proj.weight}
    if variant == 'sam-lora-r64':
        from model.potsdam_sam_lora import QVLoRA
        assert len(encoder.original_encoder.blocks) == 32
        for i, block in enumerate(encoder.original_encoder.blocks):
            assert isinstance(block.attn.qkv, QVLoRA)
            for suffix in ['a_q','b_q','a_v','b_v']:
                probes[f'block_{i}_{suffix}'] = getattr(block.attn.qkv, 'sam_lora_'+suffix).weight
    else:
        assert sum(p.numel() for p in encoder.prompt_generator.parameters()) == 197200
        probes.update({'adapter.'+n:p for n,p in encoder.prompt_generator.named_parameters()})
    model._adaptation_gradient_max = {k:0.0 for k in probes}
    model._adaptation_hooks = []
    for name, parameter in probes.items():
        assert parameter.requires_grad
        def record(gradient, key=name):
            selected = gradient[:,3:4] if key == 'nir_kernel' else gradient
            if not torch.isfinite(selected).all(): raise RuntimeError('Nonfinite gradient: '+key)
            value = selected.detach().float().norm().item()
            model._adaptation_gradient_max[key] = max(model._adaptation_gradient_max[key],value)
        model._adaptation_hooks.append(parameter.register_hook(record))
    record = {'variant':variant, 'seed':config.seed, 'image_parameters':image_count,
              'total_trainable':sum(p.numel() for p in model.parameters() if p.requires_grad),
              'common_initialization_sha256':common.hexdigest(),
              'matches_prior_full_initialization':True if expected_common else None,
              'prior_full_audit':None,
              'frozen_original_sam_blocks':True, 'frozen_clip':True}
    (audit/'adaptation_policy.json').write_text(json.dumps(record,indent=2))
    print('ADAPTATION_POLICY_OK '+json.dumps(record),flush=True)
