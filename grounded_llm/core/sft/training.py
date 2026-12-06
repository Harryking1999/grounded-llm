"""Task-independent DDP/FSDP SFT on task-provided prepared trajectories."""
from contextlib import nullcontext
from itertools import islice
from collections import deque
import json, os, random, time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from grounded_llm.core.files import atomic_json
from grounded_llm.core.reader.batching import collate_examples, to_device, pseudo_timeline
from .modeling import build, infer_weights, split_map_readout
from .schedule import (training_steps, learning_rate_factor, validate_resume_contract,
                       batch_change_exposure, batch_change_lr_factor)


class OffsetDistributedSampler(DistributedSampler):
    """Resume an index-deterministic dataset without loading discarded examples."""
    offset = 0

    def __iter__(self):
        return islice(super().__iter__(), self.offset, None)

    def __len__(self):
        return max(0, super().__len__() - self.offset)


def checkpoint_directories(root):
    checkpoints = (path for path in root.glob('checkpoint-*')
                   if path.is_dir() and path.name.removeprefix('checkpoint-').isdigit())
    return sorted(checkpoints, key=lambda path: int(path.name.removeprefix('checkpoint-')))


def shard_model(model, local):
    from functools import partial
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    # Use the loaded backbone's layer type; wrapped reader layers keep the
    # original decoder layer as a child. This retains the Qwen2 wrap policy.
    base = model.base_model if hasattr(model, 'base_model') else model.base
    layer = base.model.layers[0]
    layer_type = type(layer.decoder_layer) if hasattr(layer, 'decoder_layer') else type(layer)
    return FSDP(model, device_id=local, use_orig_params=True,
                auto_wrap_policy=partial(transformer_auto_wrap_policy,
                                         transformer_layer_cls={layer_type}),
                mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,
                                                reduce_dtype=torch.float32,
                                                buffer_dtype=torch.bfloat16))


def save_sharded(model, optimizer, scheduler, out, config, baseline, step, steps_epoch, rank):
    from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP, StateDictType,
                                       FullStateDictConfig, FullOptimStateDictConfig)
    path = out / f'checkpoint-{step}'
    path.mkdir(parents=True, exist_ok=True)
    torch.save(dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                    python=random.getstate(), numpy=np.random.get_state()), path / f'rng_{rank}.pt')
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                             FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
                             FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)):
        weights = model.state_dict()
        optim = FSDP.optim_state_dict(model, optimizer)
    if rank == 0:
        inference = {k:v.to(torch.bfloat16) if v.is_floating_point() else v for k,v in weights.items()}
        torch.save(dict(baseline=baseline, **split_map_readout(inference, config['baselines'][baseline])),
                   path / 'weights.pt')
        torch.save(dict(model=weights, optimizer=optim, scheduler=scheduler.state_dict()), path / 'resume.pt')
        atomic_json(path / 'state.json', dict(step=step, epoch=step/steps_epoch, baseline=baseline, config=config))
    dist.barrier()
    if rank == 0:
        atomic_json(path / 'evaluation_ready.json', dict(step=step, epoch=step/steps_epoch, baseline=baseline))
        keep = config['training'].get('keep_resume_checkpoints', 2)
        for old in checkpoint_directories(out)[:-keep]:
            (old / 'resume.pt').unlink(missing_ok=True)
    dist.barrier()


def save(model,optimizer,scheduler,out,config,baseline,step,steps_epoch,rank,progress=None):
    path=out/f'checkpoint-{step}';path.mkdir(parents=True,exist_ok=True)
    torch.save(dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),python=random.getstate(),numpy=np.random.get_state()),path/f'rng_{rank}.pt')
    if rank==0:
        torch.save(infer_weights(model,config,baseline),path/'weights.pt')
        # FP32 training state is distinct from the BF16 inference export.
        torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items() if k in dict(model.named_parameters()) and dict(model.named_parameters())[k].requires_grad},optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict()),path/'resume.pt')
        atomic_json(path/'state.json',dict(step=step,epoch=step/steps_epoch,baseline=baseline,config=config) | (progress or {}))
    dist.barrier()
    if rank==0:
        atomic_json(path/'evaluation_ready.json',dict(step=step,epoch=(progress or {}).get('epoch',step/steps_epoch),baseline=baseline))
        keep=config['training'].get('keep_resume_checkpoints',2)
        if keep < 1:raise ValueError('At least one resume checkpoint must be retained')
        previous=checkpoint_directories(out)[:-keep]
        for old in previous:(old/'resume.pt').unlink(missing_ok=True)
    dist.barrier()


def train_update(model, microbatches, optimizer, scheduler, *, device,
                 interface, gradient_clip_norm, sharded=False):
    """One globally token-weighted update, also usable without distributed GPUs."""
    # A trajectory collator may split one loader batch into smaller forwards.
    microbatches = [part for batch in microbatches
                    for part in (batch if isinstance(batch, list) else (batch,))]
    device = torch.device(device)
    distributed = dist.is_available() and dist.is_initialized()
    world = dist.get_world_size() if distributed else 1
    def weight(inputs):
        return inputs['_loss_weight'] if '_loss_weight' in inputs else inputs['labels'][:, 1:].ne(-100).sum()
    count = torch.tensor(sum(int(weight(inputs))
                             for _, inputs in microbatches), device=device, dtype=torch.float64)
    if distributed:
        dist.all_reduce(count)
    if count <= 0:
        raise ValueError('An update needs supervised tokens')
    optimizer.zero_grad(set_to_none=True)
    loss_sum = torch.zeros((), device=device)
    for index, (timeline, inputs) in enumerate(microbatches):
        inputs = {k: v.to(device) for k, v in inputs.items()}
        n = weight(inputs)
        kwargs = dict(inputs)
        kwargs.pop('_loss_weight', None)
        if interface:
            kwargs['map_batch'] = to_device(timeline, device)
        sync = model.no_sync() if distributed and index < len(microbatches) - 1 else nullcontext()
        autocast = torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
        with sync:
            with autocast:
                output = model(**kwargs)
                loss = output.loss if hasattr(output, 'loss') else output
                scaled = loss * n * world / count
            scaled.backward()
        loss_sum += loss.detach() * n
    params = [p for p in model.parameters() if p.requires_grad]
    grad = (model.clip_grad_norm_(gradient_clip_norm) if sharded
            else torch.nn.utils.clip_grad_norm_(params, gradient_clip_norm))
    if not torch.isfinite(grad):
        raise FloatingPointError('Nonfinite training gradient')
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    if distributed:
        dist.all_reduce(loss_sum)
    return loss_sum / count, grad, count


def train(config, baseline, model_path, data, out, *, pad_token_id,
          smoke_steps=None, resume=None, extend_training=False, reinitialize_optimizer=False,
          allow_topology_change=False, collate_fn=None, reconfigure_training=False,
          allow_micro_batch_change=False):
    cfg = config
    out = Path(out)
    resume = Path(resume) if resume is not None else None
    spec = cfg['baselines'][baseline]
    t = dict(cfg['training'], **spec.get('training', {}))
    if extend_training and not resume:
        raise ValueError('Extension requires a resume checkpoint')
    calibration_steps = cfg.get('recovery', {}).get('optimizer_calibration_steps', 0)
    if reinitialize_optimizer and (not resume or extend_training or
                                  not isinstance(calibration_steps, int) or calibration_steps < 1):
        raise ValueError('Optimizer reinitialization requires source weights and positive calibration steps')
    if resume:
        state = json.loads((resume / 'state.json').read_text())
        validate_resume_contract(state, cfg, baseline, allow_horizon_extension=extend_training,
                                 allow_topology_change=allow_topology_change,allow_batch_change=reconfigure_training,
                                 allow_micro_batch_change=allow_micro_batch_change)
    rank,local,world=int(os.environ['RANK']),int(os.environ['LOCAL_RANK']),int(os.environ['WORLD_SIZE'])
    if rank==0 and allow_micro_batch_change:
        atomic_json(out/'config.json',cfg)
        atomic_json(out/'micro_batch_change.json',dict(source_checkpoint=str(resume),step=state['step'],
            old_micro_batch=state['config']['training']['micro_batch'],micro_batch=t['micro_batch'],
            gradient_accumulation_steps=t['gradient_accumulation_steps'],global_batch=t['global_batch'],
            optimizer_restored=True,scheduler_restored=True,rng_restored=True))
    accumulation=t['gradient_accumulation_steps']
    if world!=t['world_size'] or world*t['micro_batch']*accumulation!=t['global_batch']:
        raise ValueError('DDP topology differs from the configured global batch')
    torch.cuda.set_device(local);dist.init_process_group('nccl');device=torch.device('cuda',local)
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.set_num_threads(2)
    sharded=t.get('distributed_strategy','ddp')=='fsdp'
    model=build(cfg,baseline,model_path,
                checkpoint_path=resume if reinitialize_optimizer or spec.get('stage') else None)
    wrapped=shard_model(model,local) if sharded else DDP(model.to(device),device_ids=[local],gradient_as_bucket_view=True)
    params=[p for p in wrapped.parameters() if p.requires_grad]
    if rank == 0 and t.get('save_initial_weights') and not resume:
        torch.save({name: parameter.detach().cpu().clone()
                    for name, parameter in model.named_parameters() if parameter.requires_grad},
                   out / 'initial_trainable_weights.pt')
    if rank==0 and t.get('record_initialization') and not resume:
        import hashlib
        digest=hashlib.sha256();names=[]
        for name,parameter in model.named_parameters():
            if parameter.requires_grad:
                names.append(name);digest.update(name.encode())
                digest.update(parameter.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        encoder = getattr(model, 'memory_encoder', None)
        atomic_json(out/'initialization.json',dict(seed=cfg['seed'],trainable_sha256=digest.hexdigest(),
                    trainable_parameters=sum(p.numel() for p in params),trainable_names=names,
                    encoder_frozen=None if encoder is None else not any(p.requires_grad for p in encoder.parameters())))
    optimizer=torch.optim.AdamW(params,lr=t['learning_rate'],weight_decay=t['weight_decay'],fused=True)
    partial=t.get('allow_partial_global_batch',False)
    if len(data)%t['global_batch'] and not (partial and world==1):raise ValueError('Dataset must divide into complete global batches, or explicitly allow single-GPU partial tails')
    import math
    steps_epoch=math.ceil(len(data)/t['global_batch'])
    batch_plan=cfg.get('recovery',{}).get('batch_change')
    total=batch_plan['target_step'] if batch_plan else training_steps(dict(cfg,training=t))
    lr_factor=(lambda s:batch_change_lr_factor(batch_plan,s)) if batch_plan else (lambda s:learning_rate_factor(s,total,t))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_factor)
    step=0
    if resume and reinitialize_optimizer:
        step = state['step']
        if not 0 <= step < total:
            raise ValueError('Source checkpoint must precede the training budget')
        for group in optimizer.param_groups:
            group['initial_lr'] = t['learning_rate']
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda s: learning_rate_factor(s, total, t), last_epoch=step - 1)
    elif resume:
        saved=torch.load(resume/'resume.pt',map_location='cpu' if sharded else device,weights_only=False)
        if sharded:
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType, FullStateDictConfig
            with FSDP.state_dict_type(wrapped,StateDictType.FULL_STATE_DICT,FullStateDictConfig(offload_to_cpu=True,rank0_only=False)):
                wrapped.load_state_dict(saved['model'])
                optimizer.load_state_dict(FSDP.optim_state_dict_to_load(wrapped,optimizer,saved['optimizer']))
        else:
            model.load_state_dict(saved['model'],strict=False);optimizer.load_state_dict(saved['optimizer'])
        if not reconfigure_training:scheduler.load_state_dict(saved['scheduler'])
        step=state['step']
        rng_path = resume / f'rng_{rank}.pt'
        if allow_topology_change and rank == 1 and not rng_path.exists():
            # The additional rank starts from the saved single-rank RNG state.
            rng_path = resume / 'rng_0.pt'
        rng=torch.load(rng_path,weights_only=False,map_location='cpu');torch.set_rng_state(rng['torch']);torch.cuda.set_rng_state(rng['cuda']);random.setstate(rng['python']);np.random.set_state(rng['numpy'])
    out.mkdir(parents=True,exist_ok=True)
    sampler=OffsetDistributedSampler(data,num_replicas=world,rank=rank,seed=cfg['seed'])
    def collate(rows):
        if collate_fn is not None:
            return collate_fn(rows)
        timeline,inputs=collate_examples(rows,pad_token_id)
        if spec['interface'] and not spec['real_map']:timeline=pseudo_timeline(timeline)
        return timeline,inputs
    loader=DataLoader(data,batch_size=t['micro_batch'],sampler=sampler,num_workers=2,collate_fn=collate)
    if reinitialize_optimizer:
        # Zero LR leaves parameters and AdamW decay unchanged while Adam accumulates
        # clipped gradient moments. Its bias-correction age is the calibration count,
        # independent of the global LR schedule and data position.
        rates = [group['lr'] for group in optimizer.param_groups]
        for group in optimizer.param_groups:
            group['lr'] = 0.0
        calibration_epoch = step // steps_epoch
        data.epoch = calibration_epoch
        sampler.set_epoch(calibration_epoch)
        iterator = iter(loader)
        for _ in range((step % steps_epoch) * accumulation):
            next(iterator)
        try:
            for index in range(calibration_steps):
                micro = []
                for _ in range(accumulation):
                    try:
                        row = next(iterator)
                    except StopIteration:
                        calibration_epoch += 1
                        data.epoch = calibration_epoch
                        sampler.set_epoch(calibration_epoch)
                        iterator = iter(loader)
                        row = next(iterator)
                    micro.append(row)
                loss, grad, count = train_update(wrapped, micro, optimizer, None,
                    device=device, interface=spec['interface'],
                    gradient_clip_norm=t['gradient_clip_norm'], sharded=sharded)
                if rank == 0:
                    print(json.dumps(dict(stage='optimizer_calibration', batch=index + 1,
                                          loss=float(loss), grad_norm=float(grad))), flush=True)
        finally:
            for group, rate in zip(optimizer.param_groups, rates):
                group['lr'] = rate
        if rank == 0:
            atomic_json(out / 'optimizer_initialization.json', dict(
                source_checkpoint=str(resume), global_step=step,
                method='zero_lr_gradient_moment_calibration', batches=calibration_steps,
                examples=calibration_steps * t['global_batch'], optimizer_step=calibration_steps,
                learning_rates=rates, historical_optimizer_restored=False,
                rng_restored=False, calibration_weight_updates=0))
    windows=deque(maxlen=50);start=time.monotonic();limit=smoke_steps or total
    start_epoch=(batch_change_exposure(batch_plan,step-batch_plan['source_step'])//len(data)
                 if batch_plan else step//max(1,steps_epoch))
    for epoch in range(start_epoch,t['epochs']):
        data.epoch=epoch;sampler.set_epoch(epoch);skip=(step%max(1,steps_epoch))*accumulation
        if batch_plan:
            source_offset=batch_change_exposure(batch_plan,step-batch_plan['source_step'])%len(data)
            sampler.offset=source_offset
            epoch_end=step+math.ceil((len(data)-source_offset)/t['global_batch'])
        else:
            sampler.offset=skip*t['micro_batch'] if getattr(data,'deterministic_augmentation',False) else 0
            epoch_end=(epoch+1)*steps_epoch
        it=iter(loader)
        if not sampler.offset and not batch_plan:
            for _ in range(skip):next(it)
        while step<epoch_end and step<limit:
            micro=[next(it) for _ in range(accumulation)]
            began=time.monotonic()
            loss,grad,count=train_update(wrapped,micro,optimizer,scheduler,device=device,
                interface=spec['interface'],gradient_clip_norm=t['gradient_clip_norm'],sharded=sharded)
            step+=1;windows.append(time.monotonic()-began)
            progress=None
            if batch_plan:
                exposure=batch_change_exposure(batch_plan,step-batch_plan['source_step'])
                source_epoch,source_offset=divmod(exposure,len(data))
                progress=dict(epoch=exposure/len(data),source_samples=exposure,
                              source_epoch=source_epoch,source_offset=source_offset)
            if rank==0 and (step%t['log_steps']==0 or step==1):
                log=dict(step=step,epoch=(progress or {}).get('epoch',step/steps_epoch),loss=float(loss),lr=scheduler.get_last_lr()[0],grad_norm=float(grad),seconds_per_step=sum(windows)/len(windows),eta_seconds=(total-step)*sum(windows)/len(windows),peak_gib=torch.cuda.max_memory_allocated()/2**30)
                if progress:log['source_samples']=progress['source_samples']
                log['supervised_examples' if spec.get('stage') == 'abstraction' or t.get('sequence_mean_loss') else 'supervised_tokens'] = int(count)
                with (out/'train.jsonl').open('a') as f:f.write(json.dumps(log)+'\n')
                atomic_json(out/'progress.json',log);print(json.dumps(log),flush=True)
            stop=torch.tensor(int((out/'stop_after_checkpoint').exists()),device=device);dist.all_reduce(stop,op=dist.ReduceOp.MAX)
            epoch_checkpoint = t.get('save_epoch_end', False) and step == epoch_end
            checkpoint_due=step%t['save_steps']==0 or step in t.get('checkpoint_steps',[]) or step==limit or step==total or epoch_checkpoint or bool(stop)
            if checkpoint_due and (t.get('save_checkpoints',True) or bool(stop)):
                if sharded:save_sharded(wrapped,optimizer,scheduler,out,cfg,baseline,step,steps_epoch,rank)
                else:save(model,optimizer,scheduler,out,cfg,baseline,step,steps_epoch,rank,progress)
                if t.get('wait_for_fixed_evaluation') and not smoke_steps and not bool(stop):
                    deadline = time.monotonic() + t.get('evaluation_wait_timeout_seconds', 18000)
                    marker = out/'evaluation_released.json'
                    while not (out/'stop_after_checkpoint').exists():
                        if marker.is_file() and json.loads(marker.read_text())['step'] >= step:
                            break
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f'Fixed evaluation did not release checkpoint {step}')
                        time.sleep(2)
                    stop.fill_(int((out/'stop_after_checkpoint').exists()))
                    dist.all_reduce(stop, op=dist.ReduceOp.MAX)
                if bool(stop):
                    if rank==0:atomic_json(out/'finished.json',dict(status='stopped',step=step))
                    dist.destroy_process_group();return
        if step>=limit:break
    if rank==0:atomic_json(out/'finished.json',dict(status='smoke_completed' if smoke_steps else 'completed',step=step))
    dist.destroy_process_group()
