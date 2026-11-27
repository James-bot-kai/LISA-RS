"""Locked reference-mask and genuinely generated-response evaluation.

Generation sees only the image and human turn. Generated tokens are replayed
to obtain the hidden state at the actual SEG position, without a reference
assistant response. Every generation failure remains in overall metrics.
"""
from collections import defaultdict
import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import sys
import time

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))
import numpy as np
import torch
from model.llava import conversation as conversation_lib
from model.llava.mm_utils import tokenizer_image_token
from utils.LISA_4C import model_registry
from utils.LISA_4C.Npy4CJsonDataset import JsonPotsdamReasoningDataset
from utils.LISA_4C.metrics import compute_binary_metrics, metrics_from_counts
from utils.LISA_4C.test_set_inference import build_tokenizer, load_model
from utils.dataset import collate_fn
from utils.utils import DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def align_state(state, model):
    probe = 'text_hidden_fcs.0.0.weight'
    own = next(k for k in model.state_dict() if probe in k)
    stored = next(k for k in state if probe in k)
    if own.endswith(stored):
        prefix = own[:-len(stored)]
        return {prefix + k: v for k, v in state.items()}
    if stored.endswith(own):
        prefix = stored[:-len(own)]
        return {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in state.items()}
    raise RuntimeError('Checkpoint namespace cannot be aligned')


def load_locked_model(spec, output):
    checkpoint = Path(spec['checkpoint'])
    if sha(checkpoint) != spec['checkpoint_sha256']:
        raise RuntimeError('Locked checkpoint hash differs')
    payload = torch.load(checkpoint, map_location='cpu')
    state = payload['module']
    targets = []
    for key in state:
        if '.lora_A.' in key:
            target = key.split('.lora_A.')[0]
            if target.startswith('base_model.model.'):
                target = target[len('base_model.model.'):]
            targets.append(target)
    assert targets and all('vision_tower' not in k and 'visual_model' not in k for k in targets)
    if spec['model_type'] in ('sam-lora-r64', 'sam-adapter'):
        import os
        os.environ['POTSDAM_CAPACITY_VARIANT'] = spec['model_type']
        if spec['model_type'] == 'sam-lora-r64':
            from model.potsdam_sam_lora import install_controls
        else:
            from model.potsdam_sam_adapter import install_controls
        install_controls()
        model_registry.MODEL_VARIANTS[spec['model_type']] = dataclasses.replace(
            model_registry.MODEL_VARIANTS['full'], module='model.potsdam_capacity_controls',
            class_name='CapacityLISA', display_name=spec['model_type'], has_spca=False)
    if spec['model_type'] == 'capacity-full':
        import os
        os.environ['POTSDAM_CAPACITY_VARIANT'] = 'uniform8'
        model_registry.MODEL_VARIANTS['capacity-full'] = dataclasses.replace(
            model_registry.MODEL_VARIANTS['full'], module='model.potsdam_capacity_controls',
            class_name='CapacityLISA', display_name='Uniform-8')
    tokenizer = build_tokenizer(spec['base_model'], 512)
    model = load_model(spec['model_type'], spec['base_model'], spec['vision_tower'],
                       spec['sam_weight'], str(checkpoint), tokenizer, device='cuda', precision='bf16',
                       lora_target_modules=tuple(sorted(set(targets))), nir_kernel_init='mean')
    # Fail before evaluation if any saved tensor is absent or has not been loaded.
    aligned = align_state(state, model)
    own = model.state_dict()
    for key, value in aligned.items():
        if key not in own or not torch.equal(own[key].detach().cpu(), value.to(dtype=own[key].dtype)):
            raise RuntimeError('Checkpoint tensor mismatch: ' + key)
    audit = {'checkpoint': str(checkpoint), 'sha256': spec['checkpoint_sha256'],
             'saved_tensors_exactly_loaded': len(aligned), 'format': payload.get('format'),
             'checkpoint_client_state': payload.get('client_state'), 'language_lora_targets': len(set(targets)),
             'cuda_device': torch.cuda.get_device_name(0)}
    dump(output / 'checkpoint_load_audit.json', audit)
    del payload, state, aligned, own
    return model, tokenizer


def cuda_value(value):
    if isinstance(value, torch.Tensor): return value.cuda()
    if isinstance(value, list): return [cuda_value(v) for v in value]
    if isinstance(value, tuple): return tuple(cuda_value(v) for v in value)
    return value


@torch.no_grad()
def reference_mask(model, tokenizer, item):
    batch = collate_fn([item], tokenizer=tokenizer, conv_type='llava_v1', use_mm_start_end=True, local_rank=-1)
    batch = {k: cuda_value(v) for k, v in batch.items()}
    batch['images'] = batch['images'].bfloat16()
    batch['images_clip'] = batch['images_clip'].bfloat16()
    batch['inference'] = True
    result = model(**batch)
    logits = result['pred_masks'][0]
    assert logits.shape[0] == 1 and torch.isfinite(logits).all()
    return logits[0].float().cpu().numpy() > 0


@torch.no_grad()
def generated_mask(model, tokenizer, record, item, max_new_tokens):
    conv = conversation_lib.conv_templates['llava_v1'].copy()
    conv.messages = []
    human = str(record['conversations'][0]['value'])
    human = human.replace(DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN)
    conv.append_message(conv.roles[0], human)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()
    if '[SEG]' in prompt: raise RuntimeError('Generation prompt contains a supplied SEG token')
    ids = tokenizer_image_token(prompt, tokenizer, return_tensors='pt').unsqueeze(0).cuda()
    images_clip = item[2].unsqueeze(0).cuda().bfloat16()
    torch.cuda.synchronize(); start = time.perf_counter()
    outputs = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids, dtype=torch.bool),
                             images=images_clip, max_new_tokens=max_new_tokens,
                             do_sample=False, num_beams=1, use_cache=True,
                             return_dict_in_generate=True, output_hidden_states=False)
    sequences = outputs.sequences
    if not torch.equal(sequences[:, :ids.shape[1]], ids):
        raise RuntimeError('Generated sequence does not preserve the human-only prefix')
    generated = sequences[:, ids.shape[1]:]
    seg_id = tokenizer('[SEG]', add_special_tokens=False).input_ids[0]
    count = int((generated == seg_id).sum())
    details = {'seg_tokens': count, 'generated_tokens': generated.shape[1],
               'text': tokenizer.decode(generated[0].tolist(), skip_special_tokens=False),
               'hit_token_limit': generated.shape[1] == max_new_tokens,
               'reference_response_used': False,
               'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()}
    valid = count == 1
    if valid:
        # Replaying only model-generated text avoids generation-cache hidden-state ambiguity.
        result = model(images=item[1].unsqueeze(0).cuda().bfloat16(), images_clip=images_clip,
                       input_ids=sequences, labels=None, attention_masks=torch.ones_like(sequences, dtype=torch.bool),
                       offset=torch.tensor([0, 1], device='cuda'), masks_list=[item[4].cuda()],
                       label_list=[item[5].cuda()], resize_list=[item[6]], inference=True)
        logits = result['pred_masks'][0]
        if logits.shape[0] != 1 or not torch.isfinite(logits).all():
            raise RuntimeError('Generated SEG mask has invalid shape or values')
        prediction = logits[0].float().cpu().numpy() > 0
    else:
        prediction = np.zeros(tuple(item[4].shape[-2:]), dtype=bool)
    torch.cuda.synchronize()
    details.update({'valid': valid, 'failure': None if valid else ('missing_SEG' if count == 0 else 'multiple_SEG'),
                    'end_to_end_seconds': time.perf_counter() - start})
    return prediction, details


def aggregate(records):
    if not records: return {'samples': 0}
    by_class, by_domain, by_area = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in records:
        by_class[row['class']].append(row)
        by_domain[row['domain']].append(row)
        by_area[row['area_bin']].append(row)
    def summary(rows):
        counts = {k: sum(r[k] for r in rows) for k in ['tp', 'fp', 'fn', 'tn']}
        metrics = metrics_from_counts(counts)
        return {'samples': len(rows), 'gIoU': float(np.mean([r['iou'] for r in rows])),
                'cIoU': metrics['iou'], **counts}
    classes = {k: summary(v) for k, v in by_class.items()}
    result = {**summary(records), 'mIoU': float(np.mean([v['cIoU'] for v in classes.values()])),
              'per_class': classes, 'per_domain': {k: summary(v) for k, v in by_domain.items()},
              'per_area': {k: summary(v) for k, v in by_area.items()}}
    if 'generation' in records[0]:
        valid = [r for r in records if r['generation']['valid']]
        result.update({'valid_SEG_count': len(valid), 'valid_SEG_rate': len(valid) / len(records),
                       'any_SEG_rate': sum(r['generation']['seg_tokens'] > 0 for r in records) / len(records),
                       'failure_counts': {reason: sum(r['generation']['failure'] == reason for r in records)
                                          for reason in ['missing_SEG', 'multiple_SEG']},
                       'valid_only': summary(valid) if valid else {'samples': 0},
                       'mean_end_to_end_seconds': float(np.mean([r['generation']['end_to_end_seconds'] for r in records]))})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'records.jsonl').exists(): raise RuntimeError('Existing evaluation cannot be implicitly resumed')
    if sha(spec['manifest']) != spec['manifest_sha256']: raise RuntimeError('Locked manifest changed')
    if torch.cuda.device_count() != 1: raise RuntimeError('Evaluation requires one isolated GPU')
    torch.set_num_threads(2)
    conversation_lib.default_conversation = conversation_lib.conv_templates['llava_v1']
    model, tokenizer = load_locked_model(spec, args.output)
    dataset = JsonPotsdamReasoningDataset(spec['manifest'], spec['dataset_base'], tokenizer=tokenizer,
                                        image_size=1024, clip_image_size=336, nir_mode='real')
    records = []
    modes = spec['modes']
    maximum = min(len(dataset), spec.get('max_samples', len(dataset)))
    for index in range(maximum):
        item, source = dataset[index], dataset.samples[index]
        gt = item[4][0].numpy()
        valid_pixels, target = gt >= 0, gt > 0.5
        fraction = float(target.sum() / max(1, valid_pixels.sum()))
        area = '<1%' if fraction < .01 else ('1-5%' if fraction < .05 else ('5-20%' if fraction < .20 else '>=20%'))
        for mode in modes:
            start = time.perf_counter()
            generation = None
            if mode == 'reference': prediction = reference_mask(model, tokenizer, item)
            elif mode == 'generated': prediction, generation = generated_mask(model, tokenizer, source, item, spec['max_new_tokens'])
            else: raise ValueError(mode)
            metrics = compute_binary_metrics(prediction[valid_pixels], target[valid_pixels])
            row = {'index': index, 'id': source.get('id', str(index)), 'class': source['sampled_classes'][0],
                   'domain': source.get('source_domain', 'Potsdam-development'), 'image': source['image_path_rgb'],
                   'prompt_style': source.get('prompt_style', 'unspecified'), 'mode': mode, 'gt_fraction': fraction, 'area_bin': area, 'seconds': time.perf_counter() - start,
                   **{k: metrics[k] for k in ['tp', 'fp', 'fn', 'tn', 'iou']}}
            if generation is not None: row['generation'] = generation
            records.append(row)
            with (args.output / 'records.jsonl').open('a') as handle: handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        interval = 10 if maximum <= 1000 else 100
        if (index + 1) % interval == 0 or index + 1 == maximum:
            dump(args.output / 'progress.json', {'samples_done': index + 1, 'total_samples': maximum,
                                                'modes': modes, 'summary': {m: aggregate([r for r in records if r['mode'] == m]) for m in modes}})
            print('EVALUATED', index + 1, '/', maximum, flush=True)
    result = {'complete': True, 'spec': spec, 'samples': maximum,
              'modes': {mode: aggregate([r for r in records if r['mode'] == mode]) for mode in modes},
              'scope': spec['scope'], 'source_hashes': {p.relative_to(SOURCE).as_posix(): sha(p) for p in SOURCE.rglob('*.py')}}
    dump(args.output / 'result.json', result)
    print('EVALUATION_COMPLETE', json.dumps({m: result['modes'][m]['gIoU'] for m in modes}), flush=True)


if __name__ == '__main__':
    main()
