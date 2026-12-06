"""Training budgets, learning-rate schedule and resume compatibility."""
import math

def scheduler_factor(step, total, warmup, floor):
    if step < warmup:
        return step / max(1, warmup)
    progress = min(1., (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2


def steps_per_epoch(config):
    samples = config['data']['samples_per_epoch']
    batch = config['training']['global_batch']
    if samples <= 0 or batch <= 0 or (samples % batch and not config['training'].get('allow_partial_global_batch')):
        raise ValueError('Samples must divide into complete positive global batches')
    return math.ceil(samples / batch)


def make_batch_change_plan(saved, config, baseline, current_lr):
    """Explicit single-GPU relation continuation, preserving the source cursor."""
    from copy import deepcopy
    previous=saved['config'];old=previous['training'];new=config['training']
    if (saved['baseline']!=baseline or previous['baselines'][baseline].get('stage')!='abstraction'
            or old['world_size']!=1 or new['world_size']!=1
            or new['gradient_accumulation_steps']!=1 or new['micro_batch']!=new['global_batch']
            or not new.get('allow_partial_global_batch') or old.get('allow_partial_global_batch')):
        raise ValueError('Batch change requires an original full-batch, single-GPU abstraction run and an explicit partial-tail policy')
    for key in ('model','seed','data','map','maximum_sequence_tokens'):
        if previous[key]!=config[key]:raise ValueError(f'Batch change altered {key}')
    allowed={'epochs','micro_batch','gradient_accumulation_steps','global_batch','allow_partial_global_batch'}
    if ({k:v for k,v in old.items() if k not in allowed}!=
            {k:v for k,v in new.items() if k not in allowed}):
        raise ValueError('Batch change may only alter batch partition and epoch budget')
    a,b=deepcopy(previous['baselines'][baseline]),deepcopy(config['baselines'][baseline])
    a.get('training',{}).pop('epochs',None);b.get('training',{}).pop('epochs',None)
    if a!=b:raise ValueError('Batch change altered the baseline')
    samples=previous['data']['samples_per_epoch'];consumed=saved['step']*old['global_batch']
    epoch,offset=divmod(consumed,samples)
    if new['epochs']<=epoch or not 0<current_lr<=old['learning_rate']:
        raise ValueError('Invalid continuation horizon or starting learning rate')
    first=math.ceil((samples-offset)/new['global_batch'])
    remaining=first+(new['epochs']-epoch-1)*math.ceil(samples/new['global_batch'])
    return dict(source_step=saved['step'],source_samples=consumed,source_epoch=epoch,
                source_offset=offset,samples_per_epoch=samples,old_global_batch=old['global_batch'],
                global_batch=new['global_batch'],target_epochs=new['epochs'],
                target_samples=samples*new['epochs'],target_step=saved['step']+remaining,
                initial_learning_rate=current_lr,
                floor_learning_rate=old['learning_rate']*old['cosine_minimum_ratio'],
                base_learning_rate=old['learning_rate'],schedule='cosine_by_remaining_source_exposure_no_rewarmup')


def batch_change_exposure(plan, updates):
    """Exact sample count, including a short first-epoch tail and later tails."""
    n,g=plan['samples_per_epoch'],plan['global_batch']
    first=math.ceil((n-plan['source_offset'])/g)
    if updates<=first:
        return plan['source_samples']+min(updates*g,n-plan['source_offset'])
    epochs,within=divmod(updates-first,math.ceil(n/g))
    return (plan['source_epoch']+1+epochs)*n+min(within*g,n)


def batch_change_lr_factor(plan, updates):
    progress=(batch_change_exposure(plan,updates)-plan['source_samples'])/(plan['target_samples']-plan['source_samples'])
    progress=min(1.,max(0.,progress))
    rate=plan['floor_learning_rate']+(plan['initial_learning_rate']-plan['floor_learning_rate'])*(1+math.cos(math.pi*progress))/2
    return rate/plan['base_learning_rate']


def training_steps(config):
    horizon = steps_per_epoch(config) * config['training']['epochs']
    total = config['training'].get('maximum_updates', horizon)
    if not isinstance(total, int) or not 0 < total <= horizon:
        raise ValueError('Update limit must be positive and within the epoch horizon')
    return total


def learning_rate_factor(step,total,training):
    total=training.get('scheduler_total_steps',total)
    if total <= 0:raise ValueError('Scheduler horizon must be positive')
    warmup=training.get('warmup_steps',round(total*training['warmup_fraction']))
    schedule=training.get('scheduler','cosine')
    if schedule=='constant_with_warmup':return min(1.,step/max(1,warmup))
    if schedule!='cosine':raise ValueError('Unsupported learning-rate scheduler')
    return scheduler_factor(step,total,warmup,training['cosine_minimum_ratio'])


def validate_resume_contract(saved,config,baseline,allow_horizon_extension=False,allow_topology_change=False,allow_batch_change=False,allow_micro_batch_change=False):
    if saved['config'].get('relations',{})!=config.get('relations',{}):
        raise ValueError('Resume changed relation supervision or prompt policy')
    old_plan=saved['config'].get('recovery',{}).get('batch_change')
    new_plan=config.get('recovery',{}).get('batch_change')
    if allow_batch_change:
        if allow_horizon_extension or allow_topology_change or old_plan or not new_plan:
            raise ValueError('Batch change cannot be combined with another resume migration')
        if make_batch_change_plan(saved,config,baseline,new_plan['initial_learning_rate'])!=new_plan:
            raise ValueError('Batch change plan differs from the source checkpoint')
        return
    if old_plan!=new_plan:
        raise ValueError('Resume changed the recorded source-exposure continuation plan')
    if allow_micro_batch_change:
        from copy import deepcopy
        previous=saved['config']
        old=dict(previous['training'],**previous['baselines'][baseline].get('training',{}))
        new=dict(config['training'],**config['baselines'][baseline].get('training',{}))
        if (allow_horizon_extension or allow_topology_change or old_plan or new_plan or
                old['world_size']!=new['world_size'] or old['global_batch']!=new['global_batch'] or
                any(t.get('distributed_strategy','ddp')!='ddp' or
                    min(t['micro_batch'],t['gradient_accumulation_steps'])<1 or
                    t['world_size']*t['micro_batch']*t['gradient_accumulation_steps']!=t['global_batch']
                    for t in (old,new))):
            raise ValueError('Micro batch change requires unchanged DDP world size and effective batch')
        saved=deepcopy(saved);config=deepcopy(config)
        for cfg in (saved['config'],config):
            for recipe in (cfg['training'],cfg['baselines'][baseline].get('training',{})):
                for key in ('micro_batch','gradient_accumulation_steps'):recipe.pop(key,None)
            if cfg['baselines'][baseline].get('training')=={}:cfg['baselines'][baseline].pop('training')
    if allow_topology_change:
        from copy import deepcopy
        previous=saved['config']
        old=dict(previous['training'],**previous['baselines'][baseline].get('training',{}))
        new=dict(config['training'],**config['baselines'][baseline].get('training',{}))
        if (allow_horizon_extension or previous['baselines'][baseline]['full_llm'] or
                config['baselines'][baseline]['full_llm'] or
                {old['world_size'],new['world_size']}!={1,2} or
                old['micro_batch']!=new['micro_batch'] or
                old['global_batch']!=new['global_batch'] or
                any(t.get('distributed_strategy','ddp')!='ddp' or
                    t['world_size']*t['micro_batch']*t['gradient_accumulation_steps']!=t['global_batch']
                    for t in (old,new))):
            raise ValueError('Topology change requires frozen DDP between one and two ranks with unchanged effective batch')
        saved=deepcopy(saved);config=deepcopy(config)
        for cfg in (saved['config'],config):
            for recipe in (cfg['training'],cfg['baselines'][baseline].get('training',{})):
                for key in ('world_size','gradient_accumulation_steps'):recipe.pop(key,None)
            if cfg['baselines'][baseline].get('training')=={}:cfg['baselines'][baseline].pop('training')
    if allow_horizon_extension:
        previous=saved['config']
        old_training,new_training=previous['training'],config['training']
        old_total,new_total=training_steps(previous),training_steps(config)
        # Preserve the LR prefix. An exhausted cosine schedule may continue at
        # its terminal floor, without restarting warmup or stretching its past.
        old_horizon=old_training.get('scheduler_total_steps',old_total)
        new_horizon=new_training.get('scheduler_total_steps')
        terminal_extension=(saved.get('step')==old_total and old_horizon<=old_total
                            and old_training.get('scheduler','cosine')=='cosine')
        if (new_total<=old_total or new_horizon!=old_horizon or
                (new_horizon<new_total and not terminal_extension)):
            raise ValueError('Extension requires a longer budget and the original scheduler horizon; an exhausted cosine schedule continues at its floor')
        old_recipe={k:v for k,v in old_training.items() if k not in ('epochs','maximum_updates','scheduler_total_steps')}
        new_recipe={k:v for k,v in new_training.items() if k not in ('epochs','maximum_updates','scheduler_total_steps')}
        if old_recipe!=new_recipe:
            raise ValueError('Extension may only change epochs and maximum_updates')
        from copy import deepcopy
        old_spec=deepcopy(previous['baselines'][baseline])
        new_spec=deepcopy(config['baselines'][baseline])
        for spec in (old_spec,new_spec):
            for key in ('epochs','maximum_updates'):spec.get('training',{}).pop(key,None)
        if old_spec!=new_spec:
            raise ValueError('Extension may only change the baseline training budget')
        saved=deepcopy(saved)
        saved['config']['training']=dict(new_training)
        saved['config']['baselines'][baseline]=deepcopy(config['baselines'][baseline])
    recipe=('model','seed','data','training','maximum_sequence_tokens')
    missing = object()
    if (saved['baseline']!=baseline or saved['config']['baselines'][baseline]!=config['baselines'][baseline]
            or saved['config'].get('map',missing)!=config.get('map',missing)
            or any(saved['config'][key]!=config[key] for key in recipe)):
        raise ValueError('Resume training recipe mismatch')
