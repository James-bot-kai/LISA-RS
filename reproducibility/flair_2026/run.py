"""Public FLAIR training/evaluation CLI; --dry-run does not load GPU libraries."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from runtime import ROOT, load_inputs, materialize_runtime, sha

METHODS = ('full', 'baseline-rgbnir', 'sam-lora-r64', 'sam-adapter')


def training_args(method, seed, paths, prepared, weights, output, evaluation=False):
    values = {
        'version':weights/'LISA-7B-v1',
        'vision-tower':weights/'clip-vit-large-patch14-336',
        'vision_pretrained':weights/'sam_vit_h_4b8939.pth',
        'train_json':paths['train']['path'], 'val_json':paths['validation']['path'],
        'dataset_base_dir':prepared, 'val_dataset_base_dir':prepared,
        'log_base_dir':output/'experiments', 'vis_save_path':output/'visualizations',
        'exp_name':'flair-'+method+'-s'+str(seed),
        'epochs':1 if evaluation else 64, 'steps_per_epoch':12 if evaluation else 347,
        'eval_every':1 if evaluation else 8, 'checkpoint_mode':'trainable',
        'batch_size':1, 'grad_accumulation_steps':2, 'val_batch_size':1,
        'workers':2, 'lr':3e-5, 'seed':seed, 'nir_mode':'real',
        'nir_shuffle_seed':42, 'rgb_indices':'0,1,2', 'precision':'bf16',
        'image_size':1024, 'clip_image_size':336, 'model_max_length':512,
        'lora_r':8, 'lora_alpha':16, 'lora_dropout':.05,
        'lora_target_modules':'q_proj,v_proj', 'ce_loss_weight':1.0,
        'bce_loss_weight':.5, 'dice_loss_weight':1.0, 'beta1':.9, 'beta2':.95,
        'out_dim':256, 'max_val_visualizations':0, 'print_freq':10,
    }
    if method != 'baseline-rgbnir':
        values.update(sam_in_channels=4, spca_lr_mul=1.0)
    else:
        values.update(nir_kernel_init='mean', sam_unfreeze_first_blocks=2)
    args = ['--variant',method,'--phase','smoke' if evaluation else 'formal',
            '--audit-dir',str(output/'audit')]
    for key,value in values.items():
        args += ['--'+key,str(value)]
    return args + ['--no_auto_resume','--train_mask_decoder','--use_mm_start_end']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['train','evaluate'])
    parser.add_argument('--method',choices=METHODS,required=True)
    parser.add_argument('--seed',type=int,choices=[42,123,3407],required=True)
    parser.add_argument('--release',type=Path,required=True,help='Extracted FLAIR-Reasoning-v1.0.0')
    parser.add_argument('--prepared',type=Path,required=True,help='Reconstructed images_4c_npy/ and masks_common/')
    parser.add_argument('--weights',type=Path,required=True,help='Directory containing the three base checkpoints')
    parser.add_argument('--output',type=Path,required=True,help='New, empty output directory')
    parser.add_argument('--checkpoint',type=Path,help='Selected trainable_state.pt for evaluation')
    parser.add_argument('--split',choices=['validation','test'],default='test')
    parser.add_argument('--mode',choices=['reference','generated','both'],default='reference')
    parser.add_argument('--master-port',type=int,default=24999)
    parser.add_argument('--gpu',type=int,help='Single local GPU index; defaults to CUDA_VISIBLE_DEVICES or 0')
    parser.add_argument('--dry-run',action='store_true')
    args = parser.parse_args()
    for key in ['release','prepared','weights','output']:
        setattr(args,key,getattr(args,key).resolve())
    paths = load_inputs(args.release)
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output must be new or empty; implicit resume is disabled')
    if args.action == 'train' and args.mode != 'reference':
        parser.error('--mode applies only to evaluation')
    baseline = args.method in ('sam-lora-r64','sam-adapter')
    if baseline and args.mode != 'reference':
        parser.error('Published autonomous generation covers Full/Direct only')
    if not args.dry_run:
        for path in [args.prepared, args.weights/'LISA-7B-v1',
                     args.weights/'clip-vit-large-patch14-336',args.weights/'sam_vit_h_4b8939.pth']:
            if not path.exists():
                parser.error('Missing input: '+str(path))
    env = os.environ.copy()
    env['SPECTRAL_LISA_DATA_RELEASE'] = str(args.release)
    # Avoid accidental import of the older root model/utils through PYTHONPATH.
    env.pop('PYTHONPATH', None)
    device = str(args.gpu) if args.gpu is not None else env.get('CUDA_VISIBLE_DEVICES','0')
    if not device.isdecimal():
        parser.error('Select one numeric GPU index with --gpu (multi-device lists are not supported)')
    env['CUDA_VISIBLE_DEVICES'] = device
    # Explicit inclusion avoids DeepSpeed overriding CUDA_VISIBLE_DEVICES when
    # --num_gpus is supplied. Standalone inference uses the same selected device.
    cli = ['deepspeed','--include','localhost:'+device,'--master_port',str(args.master_port)]
    spec = None
    if args.action == 'train':
        script = 'train_baseline.py' if baseline else 'train_mainline.py'
        cli += [str(ROOT/script)] + training_args(args.method,args.seed,paths,args.prepared,args.weights,args.output)
    else:
        if args.checkpoint is None or not args.checkpoint.is_file():
            parser.error('--checkpoint must name an existing selected trainable_state.pt')
        modes = ['reference','generated'] if args.mode == 'both' else [args.mode]
        spec = {
            'model_name':args.method+'-s'+str(args.seed), 'model_type':args.method,
            'checkpoint':str(args.checkpoint.resolve()), 'checkpoint_sha256':sha(args.checkpoint),
            'base_model':str(args.weights/'LISA-7B-v1'),
            'vision_tower':str(args.weights/'clip-vit-large-patch14-336'),
            'sam_weight':str(args.weights/'sam_vit_h_4b8939.pth'),
            'manifest':paths[args.split]['path'], 'manifest_sha256':paths[args.split]['sha256'],
            'dataset_base':str(args.prepared), 'modes':modes, 'max_new_tokens':128,
            'scope':'FLAIR independent category test' if args.split == 'test' else 'FLAIR development checkpoint reproduction',
        }
        if baseline:
            cli += [str(ROOT/'evaluate_baseline_engine.py')]
            cli += training_args(args.method,args.seed,paths,args.prepared,args.weights,args.output,True)
            cli += ['--evaluation-spec',str(args.output/'spec.json')]
        else:
            runtime = materialize_runtime('evaluation')
            cli = [sys.executable,str(runtime/'scripts/evaluate_locked.py'),
                   '--spec',str(args.output/'spec.json'),'--output',str(args.output)]
    if args.dry_run:
        print(json.dumps({'command':cli,'spec':spec,'gpu_execution':False},indent=2))
        return
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'launch.json').write_text(json.dumps({'command':cli,'seed':args.seed,
        'method':args.method,'action':args.action},indent=2)+'\n')
    if spec:
        (args.output/'spec.json').write_text(json.dumps(spec,indent=2)+'\n')
    subprocess.run(cli,env=env,cwd=ROOT,check=True)


if __name__ == '__main__':
    main()
