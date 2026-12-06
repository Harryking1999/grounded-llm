"""State-pair mode of the existing new_tasks_qmap entry; one task per invocation."""
import argparse
import json
from pathlib import Path
import time
from copy import deepcopy
import numpy as np
import torch
from torch.nn import functional as F
from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json, atomic_save
from grounded_llm.core.qmap.model import StateEncoder, soft_rank_loss, transition_difference_loss
from grounded_llm.core.qmap.exact_graph import edge_costs
from grounded_llm.core.qmap.sampling import StratifiedEpochSampler, CoverageSampler, GroupCoverageSampler
from .relation_data import prepare, load, sample_goals, BoardRelationSampler, decision_neighborhood_points, FailureReplaySampler, LocalPathSampler
from .relation_evaluate import evaluate, relative_candidate_loss, arithmetic_reachability_loss, arithmetic_feasible_rank_loss


class EncodeStates(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features):
        return self.model.encode(features)


def learning_rate_at_epoch(options,epoch):
    rate=options['learning_rate']
    schedule=options.get('learning_rate_schedule',[])
    if any(b['start_epoch']<=a['start_epoch'] for a,b in zip(schedule,schedule[1:])):
        raise ValueError('Learning-rate stages must have increasing start epochs')
    for stage in schedule:
        if stage['learning_rate']<=0 or stage['start_epoch']<0: raise ValueError('Invalid learning-rate stage')
        if epoch>=stage['start_epoch']: rate=stage['learning_rate']
    return rate


@torch.no_grad()
def training_probe(model,corpus,batches,options):
    """Fixed relations actually used by the optimizer; never select weights here."""
    if not batches: return None
    from .relation_evaluate import QCache,safe_scores
    model.eval();cache=QCache(model,corpus,next(model.parameters()).device)
    pairs=np.concatenate([b['pairs'] for b in batches]);truth=np.concatenate([b['point_truth'] for b in batches])
    tasks=np.concatenate([b['tasks'] for b in batches]);children=np.concatenate([b['children'] for b in batches])
    child_truth=np.concatenate([b['child_truth'] for b in batches]);valid=children>=0
    predictions=cache.scores(pairs[:,0],pairs[:,1]);finite=np.isfinite(truth)
    target=np.where(finite,truth,options['unreachable_target'])
    scores=safe_scores(cache,children,tasks[:,1]);device=next(model.parameters()).device
    costs=edge_costs(corpus,tasks[:,0])
    relative=options.get('game_relative_unreachable')
    reach=options.get('game_reachability_objective')
    rank_truth=child_truth if relative or reach else np.where(np.isfinite(child_truth),child_truth,options['unreachable_target'])
    args=(torch.as_tensor(np.where(valid,costs+scores,0),device=device),
          torch.as_tensor(costs+rank_truth,device=device),torch.as_tensor(valid,device=device),options['rank_temperature'])
    ranking=(arithmetic_feasible_rank_loss(*args[:3],reach['margin']) if reach else
        relative_candidate_loss(*args,relative['margin']) if relative else soft_rank_loss(*args))
    parent=corpus.distance(tasks[:,0],tasks[:,1]);eligible=np.isfinite(parent)&(parent>0)
    chosen=np.where(valid,costs+scores,np.inf).argmin(axis=1)
    optimal=(child_truth+costs)[np.arange(len(tasks)),chosen]==parent
    error=np.abs(predictions[finite]-truth[finite]) if relative or reach else np.abs(predictions-target)
    return dict(batches=len(batches),point_count=len(pairs),decision_count=len(tasks),
        reachability_loss=(float(arithmetic_reachability_loss(torch.as_tensor(predictions),torch.as_tensor(truth),
            reach['threshold'],reach['temperature'])) if reach else None),
        finite_mae=float(np.abs(predictions[finite]-truth[finite]).mean()) if finite.any() else None,
        distance_huber=float(np.where(error<1,.5*error**2,error-.5).mean()),candidate_soft_rank_loss=float(ranking),
        shortest_action_rate=float(optimal[eligible].mean()) if eligible.any() else None,
        by_distance={name:dict(count=int(mask.sum()),mae=float(np.abs(predictions[mask]-truth[mask]).mean()))
            for name,mask in [('1_5',finite&(truth>=1)&(truth<=5)),('6_20',finite&(truth>=6)&(truth<=20)),('21_plus',finite&(truth>=21))] if mask.any()},
        role='Fixed actual training batches; fitting diagnostic only, never checkpoint selection.')


def scope(config,corpus):
    if config['task']=='token_swapping': return corpus.scope
    if config['task']=='bridge': return dict(people=corpus.scenes[0].env.n,complete_goal=True,weighted=True)
    if config['task']=='game24': return dict(max_numbers=corpus.scenes[0].env.max_numbers,complete_goal=True,exact_rationals=True)
    if config['task']=='sokoban' and config.get('data',{}).get('fixed_layout'):
        if len(corpus.scenes)!=1:raise ValueError('A fixed-wall map requires one physical scene')
        return dict(board=[10,10],boxes=4,complete_goal=True,shared_across_layouts=False,
                    floor=sorted(corpus.scenes[0].env.floor),goal_markers=sorted(corpus.scenes[0].env.goals))
    return dict(board=[10,10] if config['task']=='sokoban' else [6,6],
                boxes=4 if config['task']=='sokoban' else None,wall_count=0 if config['task']=='rush_hour' else None,
                complete_goal=True,shared_across_layouts=True)


def restore_cuda_rng(states,device,source_device=None):
    """Restore the active stream explicitly when moving a run to another GPU."""
    if states is None or not torch.cuda.is_available():return None
    target=torch.device(device)
    if target.type!='cuda':return None
    count=torch.cuda.device_count();target_index=target.index if target.index is not None else torch.cuda.current_device()
    if source_device is None:
        if len(states)!=count:raise ValueError('Changed GPU count requires continuation.source_cuda_device')
        source_device=target_index
    if type(source_device) is not int or not 0<=source_device<len(states):raise ValueError('Invalid checkpoint CUDA source device')
    torch.cuda.set_rng_state_all([state.cpu() for state in states[:count]])
    torch.cuda.set_rng_state(states[source_device].cpu(),device=target)
    return dict(source_device=source_device,target_device=target_index,source_device_count=len(states),
                target_device_count=count,active_stream_restored=True)


def validate_continuation(previous,current,step):
    """Validate an explicit budget extension or recorded batch resize."""
    old,new=deepcopy(previous),deepcopy(current)
    resize=current.get('continuation',{}).get('mode')=='batch_resize'
    rank_change=current.get('continuation',{}).get('mode')=='rank_weight_change'
    current_failures=current.get('continuation',{}).get('mode')=='current_failure_replay'
    failure_coverage=current.get('continuation',{}).get('mode')=='current_failure_coverage'
    structural=current.get('continuation',{}).get('mode')=='structural_replay'
    failed_branches=current.get('continuation',{}).get('mode')=='sokoban_failed_branches'
    retention_paths=current.get('continuation',{}).get('mode')=='sokoban_retention_paths'
    game_points=current.get('continuation',{}).get('mode')=='game_point_sampling'
    for item in (old,new):
        for key in ('continuation','convergence','pilot'):item.pop(key,None)
        if item.get('failure_diagnosis'):
            # Reports moved their diagnostic references into archive/configs.
            item['failure_diagnosis']=item['failure_diagnosis'].replace('/archive/configs/','/configs/')
        # Trace compression changes I/O scheduling only; checkpoint saves wait
        # for every pending trace and preserve optimizer/sampling/RNG state.
        workers=item['training'].pop('trace_write_workers',0)
        if workers not in (0,1):raise ValueError('Only synchronous or one-worker trace writing is supported')
        preparation=item['training'].get('relation_sampling',{}).pop('preparation_workers',1)
        if not 1<=preparation<=32:raise ValueError('Preparation workers must be between1 and32')
    if game_points:
        if old['task']!='game24' or not old['training'].get('game_balanced_candidate_points'):
            raise ValueError('Arithmetic point correction requires the existing candidate sampler')
        before=old['training']['relation_sampling'];after=new['training']['relation_sampling']
        fields=('finite_point_fraction','unreachable_point_fraction')
        if not np.isclose(sum(before[k] for k in fields),sum(after[k] for k in fields)):
            raise ValueError('Point correction must retain the broad traversal quota')
        if not step<new['training']['steps'] or new['training']['steps']!=old['training']['steps']:
            raise ValueError('Point correction retains the original total update budget')
        for key in fields:after[key]=before[key]
        if old!=new:raise ValueError('Point correction changes a condition other than finite/unreachable sampling')
        return
    if retention_paths:
        before=old['training'].get('current_failure_replay',{})
        after=new['training'].get('current_failure_replay',{})
        retained=after.pop('retained_replay',None);paths=after.pop('path_groups',None)
        if (old.get('task')!='sokoban' or not before or not retained or not paths
                or 'retained_replay' in before or 'path_groups' in before):
            raise ValueError('Sokoban continuation adds retained decisions and complete walking-to-push groups')
        if set(retained)!={'bank','contexts_per_batch','critical_fraction'} or not 0<retained['critical_fraction']<1:
            raise ValueError('Retained replay declares its fixed bank, quota and critical fraction')
        if paths['mode']!='joint' or paths['finite_point_fraction']!=new['training']['relation_sampling']['finite_point_fraction']:
            raise ValueError('Whole walking-to-push groups share the original finite point supplement')
        if not 0<retained['contexts_per_batch']<before['contexts_per_batch']-paths['groups_per_batch']*paths['maximum_steps']:
            raise ValueError('Retained decisions and whole paths share the existing supplemental quota')
        if not step<=old['training']['steps']<new['training']['steps']:
            raise ValueError('Retention/path continuation requires an explicit additional update budget')
        new['training']['steps']=old['training']['steps']
        for item in (old,new):item.pop('hypothesis',None)
        if old!=new:raise ValueError('Retention/path continuation changes another training condition')
        return
    if failed_branches:
        before=old['training'].get('current_failure_replay',{})
        after=new['training'].get('current_failure_replay',{})
        if old.get('task')!='sokoban' or not before or before.get('include_failed_nonoptimal',False):
            raise ValueError('Failed-branch continuation expands the existing Sokoban failure pool')
        if after.pop('include_failed_nonoptimal',False) is not True:
            raise ValueError('Failed-branch continuation includes failed nonoptimal decisions')
        if 'include_failed_nonoptimal' in before:after['include_failed_nonoptimal']=False
        if not step<=old['training']['steps']<new['training']['steps']:
            raise ValueError('Failed-branch continuation requires an explicit additional budget')
        new['training']['steps']=old['training']['steps']
        if old!=new:raise ValueError('Failed-branch continuation changes another training condition')
        return
    if structural:
        before=old['training'].get('current_failure_replay',{})
        after=new['training'].get('current_failure_replay',{})
        spec=after.pop('structural_groups',None)
        if old.get('task')!='rush_hour' or not before or 'structural_groups' in before or not spec:
            raise ValueError('Structural continuation adds paired Rush Hour training groups')
        if set(spec)!={'bank','groups_per_batch'} or not 0<2*spec['groups_per_batch']<before['contexts_per_batch']:
            raise ValueError('Structural pairs share the existing supplemental quota with current failures')
        if not step<=old['training']['steps']<new['training']['steps']:
            raise ValueError('Structural continuation requires an explicit additional update budget')
        new['training']['steps']=old['training']['steps']
        if old!=new:raise ValueError('Structural continuation changes another training condition')
        return
    if failure_coverage:
        before=old['training'].get('current_failure_replay',{})
        after=new['training'].get('current_failure_replay',{})
        if not before or before.get('queries')=='all' or after.get('queries')!='all':
            raise ValueError('Failure coverage continuation expands the existing training-root query pool')
        coverage=after.pop('coverage_fraction',0.)
        if not 0<=coverage<=1:raise ValueError('Failure coverage fraction must be between zero and one')
        if 'coverage_fraction' in before:after['coverage_fraction']=coverage
        if not step<=old['training']['steps']<=new['training']['steps'] or step>=new['training']['steps']:
            raise ValueError('Failure coverage continuation preserves remaining updates or explicitly extends them')
        after['queries']=before['queries'];new['training']['steps']=old['training']['steps']
        if old!=new:raise ValueError('Failure coverage continuation changes another training condition')
        return
    if current_failures:
        if old.get('task')=='sokoban':
            # The archived width comparison describes its historical arm;
            # the resumed hypothesis is metadata, while all parameters stay checked.
            old.pop('hypothesis',None);new.pop('hypothesis',None)
        if 'current_failure_replay' in old['training'] or not new['training'].pop('current_failure_replay',None):
            raise ValueError('Current-failure continuation must explicitly add its own replay stream')
        if not step<new['training']['steps'] or new['training']['steps']<old['training']['steps']:
            raise ValueError('Current-failure continuation preserves the remaining update budget')
        new['training']['steps']=old['training']['steps']
        if old!=new:raise ValueError('Current-failure continuation changes an original training condition')
        return
    if resize:
        if not step<new['training']['steps']<=old['training']['steps']:
            raise ValueError('Batch resize must stay within the original update budget')
        ratios=[new['training'][k]/old['training'][k] for k in ('batch_size','decision_batch_size')]
        if ratios[0]<=1 or ratios[0]!=ratios[1]:raise ValueError('Resize point and decision batches by the same larger factor')
        for key in ('batch_size','decision_batch_size'):new['training'][key]=old['training'][key]
        if 'token_branch_replay' in old['training']:
            a,b=old['training']['token_branch_replay'],new['training']['token_branch_replay']
            if b['point_count']/a['point_count']!=ratios[0]:raise ValueError('Preserve supplemental point quota during batch resize')
            b['point_count']=a['point_count']
        for item in (old,new):item.get('data',{}).pop('prepared_from',None)
        new['training']['steps']=old['training']['steps']
        if old!=new:raise ValueError('Batch resize changes a condition other than batches or remaining updates')
        return
    if not step<=old['training']['steps']<new['training']['steps']:
        raise ValueError('Continuation must extend the original update budget')
    if rank_change:
        before,after=old['training']['rank_weight'],new['training']['rank_weight']
        if not np.isfinite([before,after]).all() or min(before,after)<=0 or before==after:
            raise ValueError('Ranking-weight comparison requires distinct positive finite weights')
        new['training']['rank_weight']=before
    new['training']['steps']=old['training']['steps']
    if old!=new:raise ValueError('Budget continuation changes data, sampler, model, loss, optimizer or evaluation')


def retain_checkpoint(source,target):
    """Preserve a full atomic checkpoint when last.pt is subsequently replaced."""
    import os,shutil
    source,target=Path(source),Path(target)
    temporary=target.with_name(target.name+'.link')
    try:os.link(source,temporary)
    except OSError:shutil.copy2(source,temporary)
    temporary.replace(target)


def completion_acceptance(metrics,required,criteria,coverage):
    """Keep absent required cohorts visible and failing, without losing results."""
    missing=[name for name in required if name not in metrics['cohorts']]
    rates={name:(metrics['cohorts'][name]['planning']['q']['success_rate'] if name not in missing else None)
           for name in required}
    return dict(minimum=criteria['minimum_completion_rate'],target=criteria['target_completion_rate'],
        rates=rates,missing_required_cohorts=missing,full_training_source_coverage=coverage,
        passed=coverage and all(rate is not None and rate>=criteria['minimum_completion_rate'] for rate in rates.values()),
        target_reached=coverage and all(rate is not None and rate>=criteria['target_completion_rate'] for rate in rates.values()))


def completion_criteria(filename,task):
    """Keep a training summary's completion profile separate from cost suites."""
    path=Path(filename)
    if not path.exists() and not path.is_absolute():
        source_path=Path(__file__).resolve().parents[3]/path
        if source_path.exists():path=source_path
    if not path.exists():path=Path(str(path).replace('/configs/','/archive/configs/').replace('\\configs\\','\\archive\\configs\\'))
    criteria=json.loads(path.read_text())
    if 'training_summary_criteria' in criteria:
        criteria=json.loads(Path(criteria['training_summary_criteria']).read_text())
    if (task not in criteria.get('required_test_cohorts',{})
            or not {'minimum_completion_rate','target_completion_rate'}<=criteria.keys()):
        raise ValueError('Training completion criteria require cohort names and thresholds; independent cost protocols must declare training_summary_criteria')
    return criteria


def write_trace(target,packed):
    started=time.monotonic();temporary=target.with_suffix('.tmp')
    with temporary.open('wb') as stream:np.savez_compressed(stream,**packed)
    temporary.replace(target)
    return dict(seconds=time.monotonic()-started,raw_bytes=sum(value.nbytes for value in packed.values()))


def train(config,out,source_commit,device,resume=False,prepare_only=False):
    out=Path(out)
    criteria=(completion_criteria(config['acceptance'],config['task']) if config.get('acceptance') else None)
    if out.exists() and not resume:
        raise FileExistsError('Existing exact-pair run; use --resume with its original config')
    out.mkdir(parents=True,exist_ok=True)
    if resume and read_config(out/'config.json')!=config:
        raise ValueError('Resume requires the unchanged formal configuration')
    atomic_json(out/'config.json',config)
    structure_options=config['training'].get('solution_structure')
    reference=config.get('data',{}).get('prepared_from') if not structure_options else None
    if reference and not (out/'data').exists():
        source=(out/reference).resolve()
        previous=read_config(source.parent/'config.json')
        if any(previous[key]!=config[key] for key in ('task','seed','relations')):
            raise ValueError('Prepared relation reference changes task, seed or fixed splits')
        if {k:v for k,v in previous['data'].items() if k!='prepared_from'}!={k:v for k,v in config['data'].items() if k!='prepared_from'}:
            raise ValueError('Prepared relation reference changes physical data scope')
        (out/'data').symlink_to(Path(reference),target_is_directory=True)
    prepared=time.monotonic()
    if structure_options:
        from .solution_structure import prepare as prepare_structure
        corpus,data,description=prepare_structure(config,out/'data')
    else:
        corpus,data,description=(load(config,out/'data') if (out/'data'/'relations.npz').exists() else prepare(config,out/'data'))
    base_corpus_size=corpus.size
    relative_options=config['training'].get('game_relative_unreachable')
    reach_options=config['training'].get('game_reachability_objective')
    if relative_options and reach_options:raise ValueError('Choose one arithmetic objective')
    retention_options=reach_options or relative_options
    retention_data=None
    if retention_options:
        if (config['task']!='game24' or config['model']['metric']!='linf'
                or config['training'].get('features_on_device')!='float32'
                or config['training'].get('game_slot_shuffle_fraction',0)
                or not 0<retention_options['margin']<1):
            raise ValueError('Relative arithmetic supervision requires unchanged linf/float features and a substep margin')
        if reach_options and (not 0<=reach_options['finite_weight']<1 or reach_options['temperature']<=0
                or not 0<reach_options['threshold']<config['model']['cap']):
            raise ValueError('Invalid arithmetic reachability calibration or auxiliary distance weight')
        from .game_finite_evaluate import numerical_queries
        from .relation_data import materialize
        retention_groups,_=numerical_queries(corpus,[21,24])
        retention_data={}
        for name,rows in retention_groups.items():
            retention_data.update({key+'_'+name:value for key,value in materialize(corpus,rows).items()})
    if config['training'].get('game_supplemental_relations'):
        if config['task']!='game24' or not config['training'].get('relation_sampling'):
            raise ValueError('Supplemental arithmetic relations require the board sampler')
        from .game_relation_supplement import attach
        corpus,data=attach(corpus,data,Path(config['training']['game_supplemental_relations']),config['input_encoding'])
    preparation_seconds=time.monotonic()-prepared
    if not (out/'preparation.json').exists(): atomic_json(out/'preparation.json',dict(seconds=preparation_seconds,data=description))
    preparation_seconds=json.loads((out/'preparation.json').read_text())['seconds']
    if prepare_only:
        print(json.dumps(dict(prepared=str(out),data=description)),flush=True)
        return
    options=config['training']
    game_slot_shuffle=options.get('game_slot_shuffle_fraction',0.)
    if game_slot_shuffle and (config['task']!='game24' or config.get('input_encoding')!='rational_bits'
                              or not 0<game_slot_shuffle<=1):
        raise ValueError('Slot augmentation requires exact arithmetic bit features and a fraction in (0, 1]')
    if options.get('compact_point_sources'):
        if structure_options:raise ValueError('Fixed path/structure banks require their original point indices')
        data=dict(data)
        original_count=len(data['pairs_train'])
        _,first=np.unique(data['pairs_train'][:,0],return_index=True)
        first=np.sort(first)
        data['pairs_train']=data['pairs_train'][first]
        data['pair_distances_train']=data['pair_distances_train'][first]
        atomic_json(out/'point_source_sampling.json',dict(original_rows=original_count,source_rows=len(first),
            rule='One original permitted fallback relation per physical source; online goals still resample queries. Ranking banks and protected relations unchanged. Coverage counters refer to source rows, not all state-goal pairs.'))
    if description.get('finite_max',0)>=min(config['model']['cap'],options['unreachable_target']):
        raise ValueError('Prepared finite oracle costs exceed the configured encoding scale')
    torch.set_num_threads(options['cpu_threads']); torch.manual_seed(config['seed'])
    rng=np.random.default_rng(config['seed']+options.get('sampling_seed_offset',2))
    neighborhood_rng=np.random.default_rng(config['seed']+2003)
    replay_rng=np.random.default_rng(config['seed']+62003)
    model=StateEncoder(input_dim=corpus.input_dim,**config['model']).to(device)
    encode_states = model.encode
    devices = options.get('encode_devices')
    if devices is not None:
        if (len(devices) < 2 or len(set(devices)) != len(devices) or
                str(device) != f'cuda:{devices[0]}' or
                any(gpu < 0 or gpu >= torch.cuda.device_count() for gpu in devices)):
            raise ValueError('Encoder data parallelism needs visible CUDA devices with the training device first')
        encode_states = torch.nn.DataParallel(EncodeStates(model), device_ids=devices)
    transition_weight=options.get('transition_difference_weight',0.)
    if transition_weight<0:raise ValueError('Transition difference weight must be nonnegative')
    if torch.device(device).type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=options['learning_rate'])
    point_truth=data['pair_distances_train']
    point_labels=np.where(np.isfinite(point_truth),point_truth,options['unreachable_target']).astype(np.float32)
    relation_sampler=(BoardRelationSampler(corpus,data,options['relation_sampling']) if options.get('relation_sampling') else None)
    relative_anchors=None
    if relative_options:
        from .relation_data import ArithmeticRelativeAnchors
        relative_anchors=ArithmeticRelativeAnchors(corpus,relation_sampler.points,data['reserved_relations'])
    if options.get('ranking_coverage_epochs'):
        if relation_sampler is None or relation_sampler.coverage_sampler is None:
            raise ValueError('Epoch budget requires an explicit ranking coverage traversal')
        per_step=round(options['decision_batch_size']*relation_sampler.coverage_fraction)
        expected=int(np.ceil(len(relation_sampler.ranks)*options['ranking_coverage_epochs']/per_step))
        if options['steps']!=expected: raise ValueError(('Step budget does not match ranking epochs',expected))
    if options.get('learning_rate_schedule') and (relation_sampler is None or relation_sampler.coverage_sampler is None):
        raise ValueError('Epoch learning-rate schedule requires ranking coverage')
    neighborhood_fraction=options.get('decision_neighborhood_point_fraction',0.)
    if neighborhood_fraction and (relation_sampler is None or neighborhood_fraction>relation_sampler.finite_fraction):
        raise ValueError('Neighborhood points must replace the finite supplement, preserving broad coverage')
    game_neighborhood=options.get('game_balanced_candidate_points',False)
    game_hard_points=options.get('game_hard_candidate_points',False)
    if game_hard_points and (not game_neighborhood or options.get('record_training_samples')):
        raise ValueError('Online candidate mining requires arithmetic point sampling and records actual batches in the training probe')
    if game_neighborhood:
        if (config['task']!='game24' or not neighborhood_fraction or options.get('failure_replay')
                or options.get('current_failure_replay') or options.get('token_branch_replay')):
            raise ValueError('Balanced arithmetic neighborhoods require the existing point quota')
        finite_quota=options['relation_sampling']['finite_point_fraction']
        if finite_quota<=neighborhood_fraction+options.get('action_edge_fraction',0):
            raise ValueError('Candidate sampling and unit edges must leave ordinary finite-distance point supervision')
        game_arity=np.fromiter((len(s) for scene in corpus.scenes for s in scene.values),dtype=np.uint8,count=corpus.size)
    if relation_sampler: atomic_json(out/'sampling_summary.json',relation_sampler.summary)
    replay_sampler=None;replay_draws=None
    if options.get('failure_replay'):
        if relation_sampler is not None and relation_sampler.coverage_sampler is not None:
            raise ValueError('Replay would overwrite coverage rows; use separate conditions')
        replay_options=options['failure_replay']
        if relation_sampler is None or neighborhood_fraction:
            raise ValueError('Failure replay requires board sampling and its own complete point neighborhoods')
        local_paths=replay_options.get('sampler')=='local_paths'
        if local_paths and options['steps']%replay_options['block_batches']:
            raise ValueError('Matched local-path budget must contain complete sampling blocks')
        maximum_contexts=(replay_options['groups_per_batch']*replay_options['maximum_steps'] if local_paths
                          else round(options['decision_batch_size']*replay_options['ranking_fraction']))
        maximum_replay_points=maximum_contexts*(corpus.max_candidates+1)
        if maximum_contexts>options['decision_batch_size']:raise ValueError('Replay exceeds ranking budget')
        if maximum_replay_points>round(options['batch_size']*relation_sampler.finite_fraction):
            raise ValueError('Replay would replace broad point coverage')
        source=(out/replay_options['bank']).resolve();snapshot=out/'failure_replay_bank.npz'
        if not snapshot.exists():
            import shutil
            temporary=snapshot.with_suffix('.tmp');shutil.copyfile(source,temporary);temporary.replace(snapshot)
        with np.load(snapshot) as archive: bank={key:archive[key] for key in archive.files}
        replay_sampler=(LocalPathSampler(corpus,data,bank,replay_options,replay_rng,relation_sampler.finite_fraction) if local_paths
                        else FailureReplaySampler(corpus,data,bank,replay_options))
        replay_draws=np.zeros(len(replay_sampler.tasks),dtype=np.uint32)
        atomic_json(out/'failure_replay_summary.json',replay_sampler.summary)
    def sampler(labels,broad_only=False):
        if options.get('broad_fraction') or broad_only:
            return CoverageSampler(labels,rng,len(labels),1. if broad_only else options['broad_fraction'])
        return StratifiedEpochSampler(labels,rng)
    pair_sampler=(GroupCoverageSampler(corpus.locate(data['pairs_train'][:,0]),rng,options.get('layouts_per_batch'))
                  if options.get('balance_layouts') else sampler(point_labels,broad_only=bool(relation_sampler)))
    rank_sampler=(GroupCoverageSampler(corpus.locate(data['tasks_train'][:,0]),rng,options.get('layouts_per_batch'))
                  if options.get('balance_rank_layouts') else sampler(data['distances_train']))
    solution_sampler=None
    if structure_options:
        from .solution_structure import SolutionSampler
        if structure_options['mode']=='connected_graphs':
            from .solution_graph_sampling import ConnectedGraphSampler
            SolutionSampler=ConnectedGraphSampler
        elif structure_options['mode']=='broad_graph_mixture':
            from .solution_mixture import MixtureSampler
            SolutionSampler=MixtureSampler
        if relation_sampler or options.get('online_goals') or replay_sampler:
            raise ValueError('Solution pilot uses fixed exact banks and its own sampling, without online replacement')
        solution_sampler=SolutionSampler(corpus,data,structure_options,rng)
    exposure=np.zeros(corpus.size,dtype=np.uint32)
    pair_draws=np.zeros(len(point_truth),dtype=np.uint32); rank_draws=np.zeros(len(data['tasks_train']),dtype=np.uint32)
    allowed=None
    if options.get('online_goals') and not hasattr(corpus,'scenes'):
        allowed=data.get('training_goal_pool')
        if allowed is None:allowed=np.flatnonzero(np.load(out/'data'/'endpoint_partition.npy')==0)
    edge_bank=None
    game_edge_groups=None
    if options.get('action_edge_fraction',0):
        fraction=options['action_edge_fraction']
        if not 0<fraction<1 or config['task']=='bridge':raise ValueError('Direct unit-edge quota requires a unit-cost task')
        from .relation_data import keys
        balance_game_edges=options.get('game_operation_edge_balance',0.)
        if balance_game_edges and (config['task']!='game24' or not 0<balance_game_edges<=1):
            raise ValueError('Operation balancing requires arithmetic and a fraction in (0, 1]')
        edge_actions=[]
        if hasattr(corpus,'scenes'):
            banks=[]
            for sid,scene in enumerate(corpus.scenes):
                if scene.metadata['split']!='train':continue
                parent,slot=np.nonzero(scene.children>=0);child=scene.children[parent,slot]
                held=scene.goals[scene.metadata['training_goals']:]
                safe=~np.isin(parent,held)&~np.isin(child,held)
                banks.append(np.column_stack([parent[safe]+corpus.offsets[sid],child[safe]+corpus.offsets[sid]]))
                if balance_game_edges:edge_actions.append(slot[safe])
            edge_bank=np.concatenate(banks)
        else:
            partition=np.load(out/'data'/'endpoint_partition.npy')
            parent,slot=np.nonzero((partition[:,None]==0)&(partition[corpus.children]==0))
            edge_bank=np.column_stack([parent,corpus.children[parent,slot]])
        safe=~np.isin(keys(edge_bank[:,0],edge_bank[:,1],corpus.size),data['reserved_relations'])
        edge_bank=edge_bank[safe]
        if not len(edge_bank):raise ValueError('No non-leaking direct physical edges')
        if balance_game_edges:
            from .relation_data import arithmetic_operation_edge_groups
            game_edge_groups=arithmetic_operation_edge_groups(corpus,edge_bank,np.concatenate(edge_actions)[safe])
        edge_summary=dict(count=len(edge_bank),fraction=fraction,label=1,
            scope='Real directed physical edges on training scenes/endpoints; protected goals and relation closures excluded.')
        if game_edge_groups is not None:
            edge_summary.update(operation_balance_fraction=balance_game_edges,
                                three_to_two_edges=len(game_edge_groups[1]),
                                operation_groups=len(game_edge_groups[2])-1)
        atomic_json(out/'action_edges.json',edge_summary)
    validation=[k[6:] for k in data if k.startswith('tasks_') and (k=='tasks_validation' or k.endswith('_validation'))]
    arithmetic_validation=None
    if options.get('game_two_step_validation'):
        if config['task']!='game24':raise ValueError('Two-step validation requires arithmetic')
        from .relation_data import materialize
        rows=data['tasks_unseen_goal_validation'][data['distances_unseen_goal_validation']==2]
        rows=np.unique(rows,axis=0)
        keep=np.zeros(len(rows),dtype=bool)
        for sid,mask in corpus._scene_groups(rows[:,1]):
            scene=corpus.scenes[sid];offset=corpus.offsets[sid]
            keep[mask]=[len(scene.values[g-offset])==2 for g in rows[mask,1]]
        rows=rows[keep]
        if len(rows)!=options['game_two_step_validation']:raise ValueError('Frozen two-step development cohort changed')
        arithmetic_validation={key+'_two_step_validation':value for key,value in materialize(corpus,rows).items()}
        arithmetic_evaluation=deepcopy(config)
        arithmetic_evaluation['evaluation'].update(decision_count=len(rows),rollout_count=len(rows))
    start_step,best,best_step,prior_seconds=0,float('inf'),0,0.
    probe_batches=[];loss_window=np.zeros(3,dtype=np.float64)
    token_replay=np.empty((0,2),dtype=np.int64)
    branch_replay=None
    if options.get('token_branch_replay'):
        from .token_branches import BranchReplay, COUPLED_POINT_ORIGIN, PRIORITY_POINT_ORIGIN
        import shutil
        branch_options=options['token_branch_replay']
        if config['task']!='token_swapping' or not options.get('online_goals') or options.get('token_cycle_replay'):
            raise ValueError('Frozen token branch replay requires its own online-goal condition')
        if not 0<branch_options['decision_fraction']<1 or branch_options['point_count']<1:
            raise ValueError('Positive bounded branch replay quotas required')
        snapshot=out/'token_branch_bank.npz'
        if not snapshot.exists():
            temporary=snapshot.with_suffix('.tmp');shutil.copyfile((out/branch_options['bank']).resolve(),temporary);temporary.replace(snapshot)
        with np.load(snapshot) as archive:bank={k:archive[k] for k in archive.files}
        fit_bank=None
        if branch_options.get('fit_bank'):
            fit_snapshot=out/'token_fit_bank.npz'
            if not fit_snapshot.exists():
                temporary=fit_snapshot.with_suffix('.tmp');shutil.copyfile((out/branch_options['fit_bank']).resolve(),temporary);temporary.replace(fit_snapshot)
            with np.load(fit_snapshot) as archive:fit_bank={key:archive[key] for key in ('tasks_seed','tasks_branches')}
        branch_replay=BranchReplay(corpus,data,np.load(out/'data/endpoint_partition.npy'),bank,branch_options,
            np.random.default_rng(config['seed']+87003),fit_bank=fit_bank)
    profiles=None;profile_options=options.get('anchor_profiles');profile_probe_ids=None;profile_window=np.zeros(2,dtype=np.float64)
    if profile_options:
        if config['task']!='token_swapping' or config['model']['metric']!='linf' or profile_options['weight']<0:
            raise ValueError('Anchor-coordinate supervision requires token Linf maps and a nonnegative weight')
        from .token_profiles import AnchorProfiles
        profiles=AnchorProfiles((out/profile_options['prepared_from']).resolve(),corpus,data,
            np.load(out/'data/endpoint_partition.npy'),config['model']['dimension'],device)
    continuation=config.get('continuation');external=False
    checkpoint=(out/'last.pt' if resume and (out/'last.pt').exists() else None)
    if checkpoint is None and continuation:
        checkpoint=Path(continuation['checkpoint']).resolve();external=True
    if checkpoint is not None:
        saved=torch.load(checkpoint,map_location=device,weights_only=False)
        if external:validate_continuation(saved['config'],config,saved['step'])
        elif saved['config']!=config:raise ValueError('Checkpoint scope mismatch')
        if saved['input_dim']!=corpus.input_dim:raise ValueError('Checkpoint input encoding mismatch')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        rng.bit_generator.state=saved['rng']; pair_sampler.load_state_dict(saved['pair_sampler']); rank_sampler.load_state_dict(saved['rank_sampler'])
        if relation_sampler: relation_sampler.load_coverage_state_dict(saved.get('relation_coverage'))
        probe_batches=saved.get('training_probe_batches',[]);loss_window=saved.get('loss_window',loss_window)
        profile_probe_ids=saved.get('anchor_probe_ids');profile_window=saved.get('anchor_loss_window',profile_window)
        token_replay=saved.get('token_cycle_replay',token_replay)
        if branch_replay:branch_replay.load_state_dict(saved['token_branch_state'])
        if neighborhood_fraction: neighborhood_rng.bit_generator.state=saved['neighborhood_rng']
        if replay_sampler:
            if not np.array_equal(saved['replay_tasks'],replay_sampler.tasks) or not np.array_equal(saved['replay_reasons'],replay_sampler.reason):
                raise ValueError('Replay bank identity changed during resume')
            replay_rng.bit_generator.state=saved['replay_rng'];replay_draws=saved['replay_draws']
            if isinstance(replay_sampler,LocalPathSampler):replay_sampler.load_state_dict(saved['replay_sampler_state'])
        torch.set_rng_state(saved['torch_rng'].cpu())
        cuda_restoration=restore_cuda_rng(saved['cuda_rng'],device,continuation.get('source_cuda_device') if external else None)
        exposure,pair_draws,rank_draws=saved['exposure'],saved['pair_draws'],saved['rank_draws']
        start_step,best,best_step,prior_seconds=saved['step'],saved['best_score'],saved['best_step'],saved['seconds']
        if external:
            import shutil
            for name in ('initial.json','initial_timing.json','best_eligible.json'):
                source=checkpoint.parent/name
                if source.exists() and not (out/name).exists():shutil.copy2(source,out/name)
            if (checkpoint.parent/'best.pt').exists() and not (out/'best.pt').exists():
                retain_checkpoint(checkpoint.parent/'best.pt',out/'best.pt')
            atomic_json(out/'continuation.json',dict(checkpoint=str(checkpoint),source_commit=saved['source_commit'],
                source_step=start_step,original_budget=saved['config']['training']['steps'],extended_budget=options['steps'],
                optimizer_restored=True,sampling_rng_restored=True,sampler_state_restored=True,exposure_restored=True,
                cuda_rng_restoration=cuda_restoration,
                rank_weight=dict(previous=saved['config']['training']['rank_weight'],current=options['rank_weight']),
                batch_sizes={k:dict(previous=saved['config']['training'][k],current=options[k]) for k in ('batch_size','decision_batch_size')},
                point_sampling=(dict(previous=saved['config']['training']['relation_sampling'],current=options['relation_sampling'])
                    if continuation.get('mode')=='game_point_sampling' else None),
                meaning=('Original optimizer/samplers/RNG/counters restored; add current failure forks with a separate recoverable stream.'
                    if continuation.get('mode')=='current_failure_replay' else
                    'Full optimizer/samplers/RNG/counters restored; include upstream nonoptimal decisions whose current policy fails, together with walking cycles and irreversible dead branches.'
                    if continuation.get('mode')=='sokoban_failed_branches' else
                    'Full optimizer/samplers/RNG/counters restored; share the existing supplemental quota among retained decisions, complete walking-to-push paths and current failures.'
                    if continuation.get('mode')=='sokoban_retention_paths' else
                    'Full optimizer/samplers/RNG/counters restored; share the existing supplemental quota between current failures and paired cross-layout training contexts.'
                    if continuation.get('mode')=='structural_replay' else
                    'Full optimizer/samplers/RNG/counters restored; refresh current failures over every permitted original training root.'
                    if continuation.get('mode')=='current_failure_coverage' else
                    'Full optimizer/RNG/counter restoration; only ranking weight changes explicitly, with the same future samples.'
                    if continuation.get('mode')=='rank_weight_change' else
                    'Full optimizer/RNG/counter restoration; batch sizes change explicitly, so the update trajectory changes.'
                    if continuation.get('mode')=='batch_resize' else
                    'Full optimizer/RNG/counter continuation with unchanged data, sampling and optimization; only update budget extends.')))
    else:
        initial_checkpoint=options.get('initialize_from')
        if initial_checkpoint:
            initial_path=(out/initial_checkpoint).resolve()
            saved=torch.load(initial_path,map_location=device,weights_only=False)
            widening=options.get('initialize_widen_factor',1)
            expected_model=deepcopy(saved['config']['model'])
            refit=options.get('metric_refit')
            if refit:
                if refit != {'source_metric':expected_model['metric'],'target_metric':config['model']['metric']}:
                    raise ValueError('Readout refit must explicitly name the old and new metrics')
                if config['model']['metric'] not in ('linf','directed_max') or options.get('initialize_optimizer',False):
                    raise ValueError('Readout refit uses max geometry with a fresh optimizer')
                expected_model['metric']=config['model']['metric']
            if widening!=1:
                if expected_model.get('architecture','mlp')!='mlp':raise ValueError('Only the existing MLP supports widening')
                expected_model['hidden']*=widening
            add_order_axes = (model.order_projection is not None
                              and 'permutation_order_axes' not in expected_model)
            if add_order_axes:
                if options.get('initialize_optimizer') or refit or widening != 1:
                    raise ValueError('Adding permutation order features requires an unchanged parent and fresh optimizer')
                expected_model['permutation_order_axes'] = config['model']['permutation_order_axes']
            if (saved['task']!=config['task'] or saved['scope']!=scope(config,corpus) or expected_model!=config['model']
                    or saved['config'].get('input_encoding','identity')!=config.get('input_encoding','identity')):
                raise ValueError('Warm-start model scope mismatch')
            initial_weights=saved['model']
            if add_order_axes:
                initial_weights = dict(initial_weights, **{'order_projection.weight': model.order_projection.weight.detach()})
            projection=options.get('initialize_projection','parent')
            if projection not in ('parent','fresh'):
                raise ValueError('Unknown coordinate projection initialization')
            if projection=='fresh':
                if not refit or widening!=1 or config['model'].get('architecture','mlp')!='mlp':
                    raise ValueError('Fresh projection requires a metric refit of the unchanged MLP')
                initial_weights=dict(initial_weights,**{key:value for key,value in model.state_dict().items()
                    if key.startswith('network.4.')})
            if widening!=1:
                from grounded_llm.core.qmap.model import widen_mlp_weights
                initial_weights=widen_mlp_weights(initial_weights,widening,config['seed']+91003)
            model.load_state_dict(initial_weights)
            if projection=='fresh':
                atomic_save(dict(model=model.state_dict(),config=config,input_dim=corpus.input_dim,
                                 parent=str(initial_path),source_commit=source_commit),out/'initial_model.pt')
            restore_initial_optimizer=options.get('initialize_optimizer',False)
            if restore_initial_optimizer:
                if widening!=1:raise ValueError('Cannot restore optimizer into a widened model')
                optimizer.load_state_dict(saved['optimizer'])
            initialization_match=None
            if widening!=1:
                old=StateEncoder(input_dim=corpus.input_dim,**saved['config']['model']).to(device);old.load_state_dict(saved['model']);old.eval()
                ids=np.random.default_rng(config['seed']+91004).choice(corpus.size,min(corpus.size,1024),replace=False)
                with torch.no_grad():
                    x=torch.as_tensor(corpus.features(ids),device=device)
                    difference=float((old.encode(x)-model.encode(x)).abs().max())
                if difference>.001:raise ValueError(('Widened initial function drift exceeds tolerance',difference))
                initialization_match=dict(widen_factor=widening,maximum_coordinate_drift=difference,tolerance=.001)
                del old,x
            transfer_exposure=not structure_options and 'exposure' in saved
            if not structure_options and not transfer_exposure and not refit:
                raise ValueError('A compact weight export can only warm-start an explicit new metric-refit phase')
            if transfer_exposure:
                prior=saved['exposure']
                if len(prior)==corpus.size:exposure=prior.copy()
                elif (options.get('game_supplemental_relations') and len(prior)==base_corpus_size
                      and config['data']==saved['config']['data'] and config['relations']==saved['config']['relations']):
                    exposure[:base_corpus_size]=prior
                elif (config['task'] in ('bridge','game24') and len(prior)<corpus.size
                      and config['data'].get('additional_training_scenes',0)>saved['config']['data'].get('additional_training_scenes',0)
                      and {k:v for k,v in config['data'].items() if k!='additional_training_scenes'}
                          =={k:v for k,v in saved['config']['data'].items() if k!='additional_training_scenes'}):
                    exposure[:len(prior)]=prior
                else:raise ValueError('Warm-start exposure IDs do not match the prepared corpus')
            atomic_json(out/'initialization.json',dict(checkpoint=str(initial_path),source_commit=saved['source_commit'],
                step=saved['step'],optimizer_restored=restore_initial_optimizer,sampler_restored=False,
                coordinate_projection_initialization=projection,
                function_match=initialization_match,
                prior_exposure_transferred=transfer_exposure,
                meaning=(('Weights and optimizer restored; fresh sampling phase, not an exact continuation. ' if restore_initial_optimizer
                          else 'Weights warm start; fresh optimizer and sampling phase, not an exact continuation. ')
                    + ('Small corpus has remapped state IDs; prior endpoint counters are not transferable.' if structure_options
                       else 'Prior gradient endpoint exposure retained separately from fresh source-row coverage.'))))
    current_replay=None
    if options.get('current_failure_replay'):
        if config['task'] not in ('rush_hour','sokoban') or relation_sampler is None:
            raise ValueError('Current board failures require the original broad relation sampler')
        if config['task']=='rush_hour' and replay_sampler is None:
            raise ValueError('Current Rush Hour failures retain the original whole-path sampler')
        from .current_failures import CurrentFailureReplay
        if options['current_failure_replay'].get('path_groups') and (config['task']!='sokoban' or replay_sampler):
            raise ValueError('Supplemental walking-to-push paths use the existing Sokoban failure quota')
        if resume:
            prior=saved.get('current_failure_state') or {}
            for option,key in [('retained_replay','retained'),('path_groups','path_groups')]:
                if options['current_failure_replay'].get(option) and not prior.get(key):
                    raise ValueError(('Resume checkpoint is missing a supplemental stream',key))
        current_replay=CurrentFailureReplay(corpus,data,options['current_failure_replay'],config['seed']+73103,out,
            saved.get('current_failure_state') if checkpoint is not None else None)
        if checkpoint is not None and not saved.get('current_failure_state'):
            current_replay.last_refresh=start_step
        if (continuation or {}).get('mode')=='current_failure_coverage' and not resume:
            current_replay.last_refresh=start_step-options['current_failure_replay']['refresh_every']
        if (continuation or {}).get('mode')=='sokoban_failed_branches' and not resume:
            current_replay.last_refresh=start_step-options['current_failure_replay']['refresh_every']
            current_replay.refresh(model,device,config,start_step)
        atomic_json(out/'current_failure_summary.json',current_replay.report())
    if not (out/'initial.json').exists():
        initial_started=time.monotonic()
        initial=evaluate(model,corpus,data,config,cohorts=validation if options.get('validation_only_initial') else None)
        for name,row in initial['cohorts'].items():
            if row['planning']['oracle']['count'] and row['planning']['oracle']['optimal_rate']!=1:
                raise ValueError(('Oracle planning gate failed',name,row['planning']['oracle']))
        atomic_json(out/'initial.json',initial)
        atomic_json(out/'initial_timing.json',dict(seconds=time.monotonic()-initial_started))
    started=time.monotonic()
    feature_cache=None; feature_ids=None; feature_started=time.monotonic()
    packed_features=options.get('features_on_device') in ('packed_bits','prepared_packed_bits')
    if options.get('features_on_device')=='prepared_packed_bits':
        if not solution_sampler or options.get('online_goals'):
            raise ValueError('Prepared feature cache requires a fixed exact relation bank')
        feature_ids=torch.as_tensor(np.load(out/'data/feature_ids.npy'),device=device)
        packed=np.load(out/'data/features_packed.npy',mmap_mode='r')
        if packed.shape!=(len(feature_ids),(corpus.input_dim+7)//8):raise ValueError('Prepared feature shape mismatch')
        feature_cache=torch.as_tensor(np.array(packed),dtype=torch.uint8,device=device)
    elif options.get('features_on_device'):
        width=(corpus.input_dim+7)//8 if packed_features else corpus.input_dim
        feature_cache=torch.empty((corpus.size,width),dtype=torch.float32 if options.get('features_on_device')=='float32' else torch.uint8,device=device)
        for start in range(0,corpus.size,65536):
            stop=min(start+65536,corpus.size); values=corpus.features(np.arange(start,stop))
            if options.get('features_on_device')!='float32' and not ((values==0)|(values==1)).all(): raise ValueError('Lossless bit-feature cache requires binary input')
            values=np.packbits(values.astype(np.uint8),axis=1,bitorder='little') if packed_features else values
            feature_cache[start:stop]=torch.as_tensor(values,dtype=feature_cache.dtype,device=device)
    feature_seconds=time.monotonic()-feature_started
    convergence=None
    if config.get('convergence'):
        from .solution_convergence import ConvergenceProbe
        convergence=ConvergenceProbe(corpus,data,config,out)
        if not (out/'convergence'/f'{start_step}.json').exists():
            baseline=evaluate(model,corpus,data,config,cohorts=validation,exposure=exposure,planning=True)
            convergence.inspect(model,start_step,pair_draws,rank_draws,baseline,checkpoint)
            if checkpoint is not None:convergence.retain_policy_bests(checkpoint,start_step,baseline)
    trace=[]; trace_number=0; trace_path=None;trace_executor=None;trace_pending=[]
    trace_io=dict(files=0,compression_seconds=0.,main_wait_seconds=0.,raw_bytes=0,attempt_only=True)
    workers=options.get('trace_write_workers',0)
    if workers not in (0,1):raise ValueError('Trace compression supports synchronous or one bounded background worker')
    if workers and options.get('record_training_samples'):
        from concurrent.futures import ThreadPoolExecutor
        trace_executor=ThreadPoolExecutor(max_workers=1)
    if options.get('record_training_samples'):
        parent=out/'samples'; parent.mkdir(exist_ok=True)
        attempt=0
        while (parent/f'attempt_{attempt:03d}').exists(): attempt+=1
        trace_path=parent/f'attempt_{attempt:03d}'; trace_path.mkdir()
    def account_trace(result):
        trace_io['files']+=1;trace_io['compression_seconds']+=result['seconds'];trace_io['raw_bytes']+=result['raw_bytes']
    def wait_trace():
        started=time.monotonic()
        account_trace(trace_pending.pop(0).result())
        trace_io['main_wait_seconds']+=time.monotonic()-started
    def flush_trace():
        nonlocal trace_number
        if not trace: return
        if trace_executor and len(trace_pending)>=2:wait_trace()
        packed={key:np.concatenate([row[key] for row in trace]) for key in trace[0]}
        target=trace_path/f'{trace_number:05d}.npz'
        if trace_executor:trace_pending.append(trace_executor.submit(write_trace,target,packed))
        else:account_trace(write_trace(target,packed))
        trace.clear(); trace_number+=1
    def save(step,path):
        flush_trace()
        # A complete recovery checkpoint must never get ahead of its traces.
        # Writer errors propagate here before the checkpoint is replaced.
        while trace_pending:wait_trace()
        atomic_save(dict(model_type='exact_state_pairs',task=config['task'],scope=scope(config,corpus),
            source_commit=source_commit,config=config,input_dim=corpus.input_dim,step=step,
            model=model.state_dict(),optimizer=optimizer.state_dict(),rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            pair_sampler=pair_sampler.state_dict(),rank_sampler=rank_sampler.state_dict(),neighborhood_rng=neighborhood_rng.bit_generator.state,
            exposure=exposure,pair_draws=pair_draws,rank_draws=rank_draws,
            replay_rng=replay_rng.bit_generator.state,replay_draws=replay_draws,
            replay_tasks=replay_sampler.tasks if replay_sampler else None,replay_reasons=replay_sampler.reason if replay_sampler else None,
            replay_sampler_state=replay_sampler.state_dict() if isinstance(replay_sampler,LocalPathSampler) else None,
            current_failure_state=current_replay.state_dict() if current_replay else None,
            relation_coverage=relation_sampler.coverage_state_dict() if relation_sampler else None,
            training_probe_batches=probe_batches,loss_window=loss_window,
            anchor_probe_ids=profile_probe_ids,anchor_loss_window=profile_window,
            token_cycle_replay=token_replay,
            token_branch_state=branch_replay.state_dict() if branch_replay else None,
            best_score=best,best_step=best_step,
            seconds=prior_seconds+time.monotonic()-started),path)
    step=start_step
    acceptance_steps = set(options.get('acceptance_checkpoint_steps', ()))
    if acceptance_steps and (not config.get('acceptance') or
                             any(s < 1 or s > options['steps'] for s in acceptance_steps)):
        raise ValueError('Acceptance selection requires fixed cohorts and checkpoint steps in the training budget')
    window_started=time.monotonic();window_batches=window_points=window_decisions=0
    plateau=options.get('game_validation_plateau')
    if plateau and (arithmetic_validation is None or not options.get('validation_only_final')):
        raise ValueError('Arithmetic stopping requires two-step validation and development-only final evaluation')
    best_completion=-1
    last_completion_gain=start_step
    if plateau and resume and (out/'progress.jsonl').exists():
        for line in (out/'progress.jsonl').read_text().splitlines():
            record=json.loads(line)
            score=(-float(np.floor(record['validation_score'])) if reach_options else
                -record['validation_score'] if relative_options else record['two_step_validation']['solved'])
            if retention_options and best_completion==-1:best_completion=-float('inf')
            if (record['step']<=start_step and record['full_source_coverage']
                    and score>best_completion):
                best_completion=score
                last_completion_gain=record['step']
    for step in range(start_step+1,options['steps']+1):
        model.train()
        epoch=relation_sampler.ranking_epochs if relation_sampler and relation_sampler.coverage_sampler is not None else 0.
        rate=learning_rate_at_epoch(options,epoch)
        for group in optimizer.param_groups: group['lr']=rate
        if solution_sampler:
            p,r=solution_sampler.draw(options['batch_size'],options['decision_batch_size'])
            pair=data['pairs_train'][p];tasks=data['tasks_train'][r];children=data['children_train'][r]
        elif relation_sampler:
            p,r,pair,tasks=relation_sampler.draw(pair_sampler,options['batch_size'],options['decision_batch_size'],rng)
            children=corpus.successors(tasks[:,0])
        else:
            p=pair_sampler.draw(options['batch_size']); r=rank_sampler.draw(options['decision_batch_size'])
            pair=data['pairs_train'][p]; tasks=data['tasks_train'][r]
            children=data['children_train'][r]
        if game_neighborhood:
            point_origin=np.zeros(len(pair),dtype=np.uint8)
        else:
            pair,p,point_origin=decision_neighborhood_points(pair,p,tasks,children,
                relation_sampler.point_index if neighborhood_fraction else None,neighborhood_fraction,neighborhood_rng)
        rank_origin=np.zeros(len(tasks),dtype=np.uint8);replay_ids=np.full(len(tasks),-1,dtype=np.int64)
        if replay_sampler:
            pair,p,tasks,r,point_origin,rank_origin,replay_ids=replay_sampler.apply(pair,p,tasks,r,
                relation_sampler.point_index,relation_sampler.rank_index,replay_rng)
            children=corpus.successors(tasks[:,0])
        current_ids=None
        if current_replay:
            pair,p,tasks,r,point_origin,rank_origin,current_ids=current_replay.apply(
                pair,p,tasks,r,relation_sampler.point_index,relation_sampler.rank_index,
                point_origin,rank_origin,relation_sampler.finite_fraction)
            children=corpus.successors(tasks[:,0])
        valid=children>=0
        costs=edge_costs(corpus,tasks[:,0])
        point_target=point_labels[p]
        child_truth=data['child_distances_train'][r]
        if options.get('online_goals') or relation_sampler:
            extra=dict(local_fraction=options.get('local_goal_fraction',0.),walk_max=options.get('goal_walk_max'),
                       distance_bins=options.get('goal_distance_bins'),proposal=options.get('goal_proposal','walk'))
            if not relation_sampler:
                point_proposal = dict(extra, distance_bins=options.get('point_goal_distance_bins', extra['distance_bins']))
                pair=sample_goals(corpus,pair[:,0],rng,data['reserved_relations'],allowed=allowed,
                                  fallback=pair[:,1],**point_proposal)
                tasks=sample_goals(corpus,tasks[:,0],rng,data['reserved_relations'],ranking=True,allowed=allowed,fallback=tasks[:,1],**extra)
                if len(token_replay):
                    count=round(len(tasks)*options['token_cycle_replay']['fraction'])
                    slots=rng.choice(len(tasks),count,replace=False)
                    tasks=tasks.copy();r=r.copy()
                    tasks[slots]=token_replay[rng.integers(len(token_replay),size=count)];r[slots]=-1
                    rank_origin[slots]=5
                    children=corpus.successors(tasks[:,0]);valid=children>=0
                    costs=edge_costs(corpus,tasks[:,0])
            child_truth=np.full(children.shape,np.inf,dtype=np.float32)
            child_truth[valid]=corpus.distance(children[valid],np.broadcast_to(tasks[:,1,None],children.shape)[valid])
            if game_neighborhood:
                feasible=np.isfinite(child_truth)&valid
                eligible=((game_arity[tasks[:,0]]==4)&(game_arity[tasks[:,1]]==2)
                          &feasible.any(axis=1)&(valid&~feasible).any(axis=1))
                if game_hard_points:
                    # Reserve the existing point quota before unit edges are drawn.
                    point_origin[-2*round(len(pair)*neighborhood_fraction/2):]=1
                else:
                    pair,p,point_origin=decision_neighborhood_points(pair,p,tasks,children,relation_sampler.point_index,
                        neighborhood_fraction,neighborhood_rng,feasible=feasible,eligible=eligible)
            point_true=corpus.distance(pair[:,0],pair[:,1])
            point_target=np.where(np.isfinite(point_true),point_true,options['unreachable_target'])
        else: point_true=point_truth[p]
        if branch_replay:
            pair,p,point_true,point_target,tasks,r,point_origin,rank_origin=branch_replay.apply(
                pair,p,point_true,point_target,tasks,r,point_origin,rank_origin)
            children=corpus.successors(tasks[:,0]);valid=children>=0;costs=edge_costs(corpus,tasks[:,0])
            child_truth=corpus.distance(children,np.broadcast_to(tasks[:,1,None],children.shape))
        if edge_bank is not None:
            nedge=round(len(pair)*options['action_edge_fraction'])
            if options.get('action_edges_replace_finite_only'):
                if relation_sampler is None or branch_replay:
                    raise ValueError('Finite-only action edges require board point supplements')
                finite_count=round(options['batch_size']*relation_sampler.finite_fraction)
                available=np.arange(len(pair)-finite_count,len(pair))
                available=available[point_origin[available]==0]
                if nedge>len(available):raise ValueError('Action edges would overwrite broad, negative or replay point labels')
                slots=rng.choice(available,nedge,replace=False)
            elif branch_replay and branch_replay.coupled_fraction:
                available=np.flatnonzero((point_origin!=COUPLED_POINT_ORIGIN)&(point_origin!=PRIORITY_POINT_ORIGIN))
                if nedge>len(available):raise ValueError('Unit edges would overwrite coupled branch supervision')
                slots=rng.choice(available,nedge,replace=False)
            else:slots=rng.choice(len(pair),nedge,replace=False)
            pair=pair.copy();p=p.copy();point_true=point_true.copy();point_target=point_target.copy()
            edge_ids=rng.integers(len(edge_bank),size=nedge)
            if game_edge_groups is not None:
                three_to_two,grouped,offsets=game_edge_groups
                replace=three_to_two[edge_ids] & (rng.random(nedge)<balance_game_edges)
                groups=rng.integers(len(offsets)-1,size=int(replace.sum()))
                edge_ids[replace]=grouped[offsets[groups]+rng.integers(np.diff(offsets)[groups])]
            pair[slots]=edge_bank[edge_ids]
            p[slots]=-1;point_origin[slots]=4;point_true[slots]=1;point_target[slots]=1
        if not game_hard_points and len(probe_batches)<options.get('training_probe_batches',0):
            probe_batches.append(dict(pairs=pair.copy(),point_truth=point_true.copy(),tasks=tasks.copy(),
                children=children.copy(),child_truth=child_truth.copy()))
        if trace_path is not None:
            parent_true=corpus.distance(tasks[:,0],tasks[:,1])
            row=dict(point_step=np.full(len(pair),step,dtype=np.int32),pairs=pair.copy(),point_distance=point_true.copy(),
                rank_step=np.full(len(tasks),step,dtype=np.int32),tasks=tasks.copy(),children=children.copy(),
                parent_distance=parent_true,child_distance=child_truth.copy(),
                point_reachability=np.isfinite(point_true),point_origin=point_origin,rank_origin=rank_origin,rank_replay_index=replay_ids,
                optimal=valid & (child_truth+costs==parent_true[:,None]),edge_costs=costs)
            if isinstance(replay_sampler,LocalPathSampler):row.update({key:value.copy() for key,value in replay_sampler.last_annotations.items()})
            if current_ids is not None:
                row.update(rank_current_failure_index=current_ids.copy(),
                           rank_current_failure_round=np.full(len(tasks),current_replay.round,dtype=np.int32))
                if current_replay.structural:row.update({key:value.copy() for key,value in current_replay.structural.last_annotations.items()})
                row.update({key:value.copy() for key,value in current_replay.last_annotations.items()})
            trace.append(row)
            if len(trace)>=100: flush_trace()
        ids=np.concatenate([pair[:,0],pair[:,1],children[valid],tasks[:,1]])
        if transition_weight:ids=np.r_[ids,tasks[:,0]]
        unique,inverse=np.unique(ids,return_inverse=True)
        cache_index=torch.as_tensor(unique,device=device)
        if feature_ids is not None:
            cache_index=torch.searchsorted(feature_ids,cache_index)
            if bool((cache_index>=len(feature_ids)).any()) or not torch.equal(feature_ids[cache_index],torch.as_tensor(unique,device=device)):
                raise ValueError('Training endpoint missing from exact prepared feature cache')
        features=(feature_cache[cache_index] if feature_cache is not None
                  else torch.as_tensor(corpus.features(unique),device=device))
        if packed_features:
            shifts=torch.arange(8,device=device,dtype=torch.uint8)
            features=((features[:,:,None]>>shifts)&1).flatten(1)[:,:corpus.input_dim]
        features=features.float()
        if game_slot_shuffle:
            slots=features.reshape(len(features),-1,34)
            # Sort only the occupied slots. Each state gets one view per batch,
            # shared by all point and ranking occurrences of that state ID.
            occupied=slots[:,:,0].bool()
            random_order=torch.rand(occupied.shape,device=device).masked_fill(~occupied,2.)
            canonical=torch.arange(slots.shape[1],device=device)[None,:]
            shuffled=torch.rand((len(slots),1),device=device)<game_slot_shuffle
            order=torch.where(shuffled,random_order.argsort(dim=1,stable=True),canonical)
            features=slots.gather(1,order[:,:,None].expand_as(slots)).flatten(1)
        vectors=encode_states(features)
        b,n=len(pair),len(tasks); nchild=int(valid.sum())
        qa,qg=vectors[inverse[:b]],vectors[inverse[b:2*b]]
        child=vectors[inverse[2*b:2*b+nchild]]; goal=vectors[inverse[2*b+nchild:2*b+nchild+n]]
        mask=torch.as_tensor(valid,device=device)
        scores=torch.zeros(children.shape,device=device)
        goals=goal[:,None].expand(-1,children.shape[1],-1)[mask]
        scores[mask]=torch.as_tensor(costs,device=device)[mask]+model.distance(child,goals)
        if game_hard_points:
            pair,p,mined_origin=decision_neighborhood_points(pair,p,tasks,children,relation_sampler.point_index,
                neighborhood_fraction,neighborhood_rng,feasible=feasible,eligible=eligible,
                scores=scores.detach().cpu().numpy())
            changed=mined_origin>0
            point_origin[changed]=mined_origin[changed]
            point_true=point_true.copy();point_target=point_target.copy()
            point_true[changed]=corpus.distance(pair[changed,0],pair[changed,1])
            point_target[changed]=np.where(np.isfinite(point_true[changed]),point_true[changed],options['unreachable_target'])
            qa=vectors[np.searchsorted(unique,pair[:,0])]
            qg=vectors[np.searchsorted(unique,pair[:,1])]
            ids=np.concatenate([pair[:,0],pair[:,1],children[valid],tasks[:,1]])
            if transition_weight:ids=np.r_[ids,tasks[:,0]]
            if len(probe_batches)<options.get('training_probe_batches',0):
                probe_batches.append(dict(pairs=pair.copy(),point_truth=point_true.copy(),tasks=tasks.copy(),
                    children=children.copy(),child_truth=child_truth.copy()))
        point_prediction=model.distance(qa,qg)
        relative_point=None;relative_sampling=None
        reachability_point=None
        if reach_options:
            labels=torch.as_tensor(point_true,device=device)
            finite=torch.isfinite(labels)
            pointwise=(F.smooth_l1_loss(point_prediction[finite],labels[finite]) if bool(finite.any()) else point_prediction.sum()*0)
            reachability_point=arithmetic_reachability_loss(point_prediction,labels,
                reach_options['threshold'],reach_options['temperature'])
            ranking=arithmetic_feasible_rank_loss(scores,torch.as_tensor(costs+child_truth,device=device),mask,reach_options['margin'])
            loss=reachability_point+reach_options['finite_weight']*pointwise+options['rank_weight']*ranking
        elif relative_options:
            finite=torch.as_tensor(np.isfinite(point_true),device=device)
            pointwise=F.smooth_l1_loss(point_prediction[finite],torch.as_tensor(point_true,device=device)[finite])
            positions,anchors,relative_sampling=relative_anchors.draw(pair,point_true,rng)
            if len(anchors):
                anchor_ids,anchor_inverse=np.unique(anchors,return_inverse=True)
                encoded=encode_states(feature_cache[torch.as_tensor(anchor_ids,device=device)].float())
                anchor_vectors=encoded[torch.as_tensor(anchor_inverse,device=device)].reshape(len(anchors),2,-1)
                reference=model.distance(anchor_vectors[:,0],anchor_vectors[:,1])
                violation=(relative_options['margin']+reference-point_prediction[torch.as_tensor(positions,device=device)]).clamp_min(0)
                relative_point=F.smooth_l1_loss(violation,torch.zeros_like(violation))
                ids=np.r_[ids,anchors.ravel()]
            else:relative_point=point_prediction.sum()*0
            ranking=relative_candidate_loss(scores,torch.as_tensor(costs+child_truth,device=device),mask,
                options['rank_temperature'],relative_options['margin'])
            loss=pointwise+relative_options['point_weight']*relative_point+options['rank_weight']*ranking
        else:
            pointwise=F.smooth_l1_loss(point_prediction,torch.as_tensor(point_target,device=device))
            truth=np.where(np.isfinite(child_truth),child_truth,options['unreachable_target'])
            ranking=soft_rank_loss(scores,torch.as_tensor(costs+truth,device=device),mask,options['rank_temperature'],
                target_mode=options.get('rank_target_mode','soft_distance'))
            loss=pointwise+options['rank_weight']*ranking
        transition_loss=None
        if transition_weight:
            parent_vectors=vectors[inverse[-n:]]
            parent_prediction=model.distance(parent_vectors,goal)
            child_prediction=scores-torch.as_tensor(costs,device=device)
            transition_loss=transition_difference_loss(parent_prediction,child_prediction,
                torch.as_tensor(corpus.distance(tasks[:,0],tasks[:,1]),device=device),
                torch.as_tensor(child_truth,device=device),mask)
            loss=loss+transition_weight*transition_loss
        profile_loss=None
        if profiles:
            profile_loss=profiles.loss(vectors,unique)
            loss=loss+profile_options['weight']*profile_loss
            if profile_probe_ids is None:profile_probe_ids=unique[:min(len(unique),4096)].copy()
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        loss_window+=np.array([float(pointwise.detach()),float(ranking.detach()),1.])
        if profile_loss is not None:profile_window+=np.array([float(profile_loss.detach()),1.])
        window_batches+=1;window_points+=len(pair);window_decisions+=len(tasks)
        np.add.at(exposure,ids,1); np.add.at(pair_draws,p[p>=0],1); np.add.at(rank_draws,r[r>=0],1)
        if replay_sampler: np.add.at(replay_draws,replay_ids[replay_ids>=0],1)
        if step==1 or step%options['eval_every']==0 or step==options['steps']:
            window_seconds=max(time.monotonic()-window_started,1e-9)
            planning=bool(convergence or (options.get('rollout_eval_every') and (step%options['rollout_eval_every']==0 or step==options['steps'])))
            values=evaluate(model,corpus,data,config,cohorts=validation,exposure=exposure,planning=planning)
            if current_replay:current_replay.refresh(model,device,config,step)
            if options.get('token_cycle_replay') and step%options['eval_every']==0:
                if config['task']!='token_swapping':raise ValueError('Permutation-cycle replay requires token swapping')
                from .relation_evaluate import QCache,rollout
                from .relation_data import keys
                settings=options['token_cycle_replay'];candidates=data['tasks_train']
                queries=candidates[rng.choice(len(candidates),min(len(candidates),settings['queries']),replace=False)]
                records=[];rollout(corpus,QCache(model,corpus,device),queries,settings['horizon'],'q',records)
                repeated=set();previous={};mined=[]
                for edge in records:
                    for j,q in enumerate(edge['query_index']):
                        row=(int(edge['source'][j]),int(edge['goal'][j]))
                        target=int(edge['children'][j,edge['choice'][j]])
                        if int(q) in previous and target==previous[int(q)][0]:
                            repeated.add(int(q));mined.extend([previous[int(q)],row])
                        previous[int(q)]=row
                rows=np.unique(np.concatenate([token_replay,np.asarray(mined,dtype=np.int64).reshape(-1,2)]),axis=0)
                if len(rows):
                    partition=np.load(out/'data'/'endpoint_partition.npy');kids=corpus.successors(rows[:,0])
                    safe=(partition[rows]==0).all(axis=1)&(partition[kids]==0).all(axis=1)
                    safe&=~np.isin(keys(rows[:,0],rows[:,1],corpus.size),data['reserved_relations'])
                    safe&=~np.isin(keys(kids,rows[:,1,None],corpus.size),data['reserved_relations']).any(axis=1)
                    token_replay=rows[safe]
                atomic_json(out/'token_cycle_replay.json',dict(step=step,relations=len(token_replay),
                    queries=len(queries),cycling_queries=len(repeated),scope='Full candidate decisions from training-only cyclic trajectories; all endpoint and relationship exclusions retained.'))
            objective=float(np.mean([row['finite_huber']+row['candidate_soft_rank_loss'] for row in values['cohorts'].values()]))
            arithmetic_result=None
            if arithmetic_validation is not None:
                metrics=evaluate(model,corpus,arithmetic_validation,arithmetic_evaluation)['cohorts']['two_step_validation']
                arithmetic_result=dict(count=metrics['count'],first_action=metrics['shortest_action_rate'],
                    strict_pairs=metrics['strict_candidate_order_accuracy'],solved=metrics['planning']['q']['solved'],
                    finite_mae=metrics['finite_mae'])
                objective=(metrics['count']-arithmetic_result['solved'])+objective/(1+objective)
            retention_result=None
            if retention_options:
                retention_config=deepcopy(config)
                retention_config['evaluation'].update(decision_count=12448,rollout_count=12448,horizon=4)
                retained=evaluate(model,corpus,retention_data,retention_config,
                    threshold=values['reachability_threshold'])['cohorts']
                retention_result={name:dict(solved=row['planning']['q']['solved'],count=row['planning']['q']['count'],
                    unreachable_recall=row['unreachable']['recall'],finite_false_positive=row['unreachable']['finite_false_positive'],
                    finite_mae=row['finite_mae']) for name,row in retained.items()}
                gate=all(row['solved']>=retention_options['retention_solved'][name]
                    and row['unreachable_recall']>=retention_options['minimum_unreachable_recall']
                    and row['finite_false_positive']<=retention_options['maximum_finite_false_positive']
                    for name,row in retention_result.items())
                tie=(float(np.mean([row['reachability_loss'] for row in values['cohorts'].values()]))
                     if reach_options else arithmetic_result['finite_mae'])
                objective=(0 if gate else 10000)+(arithmetic_result['count']-arithmetic_result['solved'])+tie/(1+tie)
            covered=bool((pair_draws>0).all())
            relation_options=config.get('relations',{})
            require_coverage=relation_options.get('complete_training_sources',False) or bool(relation_options.get('training_sources_per_scene'))
            eligible=covered or not require_coverage
            # Before full coverage the recovery checkpoint is provisional only.
            previous_eligible=(out/'best_eligible.json').exists()
            improved=(eligible and (not previous_eligible or objective<best)) or (not previous_eligible and objective<best)
            if improved: best,best_step=objective,step
            record=dict(step=step,seconds=round(prior_seconds+time.monotonic()-started,3),
                        throughput=dict(training_seconds=window_seconds,batches_per_second=window_batches/window_seconds,
                            point_pairs_per_second=window_points/window_seconds,complete_decisions_per_second=window_decisions/window_seconds,
                            point_batch_size=options['batch_size'],decision_batch_size=options['decision_batch_size'],
                            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if torch.device(device).type=='cuda' else None),
                        distance_loss=float(pointwise.detach()),rank_loss=float(ranking.detach()),
                        validation_score=objective,best_step=best_step,full_source_coverage=covered,
                        source_rows_seen=int((pair_draws>0).sum()),source_rows_total=len(pair_draws),
                        learning_rate=rate,ranking_coverage_epochs=relation_sampler.ranking_epochs if relation_sampler else None,
                        mean_distance_loss=float(loss_window[0]/loss_window[2]),mean_rank_loss=float(loss_window[1]/loss_window[2]),
                        loss_window_batches=int(loss_window[2]),training_probe=training_probe(model,corpus,probe_batches,options),
                        validation={name:dict(mae=row['finite_mae'],shortest_action_rate=row['shortest_action_rate'],
                            **(dict(success_rate=row['planning']['q']['success_rate']) if planning else {})) for name,row in values['cohorts'].items()})
            if arithmetic_result is not None:record['two_step_validation']=arithmetic_result
            if retention_result is not None:
                record['retention']=retention_result;record['retention_passed']=gate
            if relative_options:
                record['relative_unreachable']=dict(point_loss=float(relative_point.detach()),sampling=relative_sampling,
                    margin=relative_options['margin'],absolute_unreachable_regression=False)
            if reach_options:
                record['reachability_supervision']=dict(loss=float(reachability_point.detach()),
                    finite_auxiliary_weight=reach_options['finite_weight'],training_threshold=reach_options['threshold'],
                    rank_margin=reach_options['margin'],rank_margin_normalized=True)
            if options.get('point_goal_distance_bins'):
                labels, counts = np.unique(point_true[np.isfinite(point_true)], return_counts=True)
                record['point_distance_counts_in_batch'] = {str(int(label)): int(count)
                                                            for label, count in zip(labels, counts)}
            if profiles:
                record['anchor_profile_loss_mean']=float(profile_window[0]/max(profile_window[1],1))
                record['anchor_profile_probe']=profiles.probe(model,corpus,profile_probe_ids)
                profile_window[:]=0
            if transition_loss is not None:record['transition_difference_loss']=float(transition_loss.detach())
            if branch_replay:
                if branch_replay.coupled_fraction:
                    record['coupled_supervision'] = dict(groups_per_batch=int((point_origin==COUPLED_POINT_ORIGIN).sum())//(corpus.max_candidates+1),
                        cumulative_groups=branch_replay.coupled_groups, unit_edges_per_batch=int((point_origin==4).sum()),
                        cumulative_teacher_pairs=branch_replay.teacher_pairs)
                fitting=evaluate(model,corpus,branch_replay.fit,config,planning=True)
                record['branch_fit']={name:dict(mae=row['finite_mae'],shortest_action_rate=row['shortest_action_rate'],
                    **{k:row['planning']['q'][k] for k in ('count','solved','success_rate','cycles')}) for name,row in fitting['cohorts'].items()}
                gate=options['token_branch_replay'].get('fit_gate',{})
                if gate:
                    record['branch_fit_passed']=all(row['mae']<=gate['maximum_mae'] and row['shortest_action_rate']>=gate['minimum_shortest_action_rate']
                        and row['success_rate']>=gate['minimum_completion_rate'] and row['cycles']/max(row['count'],1)<=gate['maximum_cycle_rate']
                        for row in record['branch_fit'].values())
                atomic_json(out/'branch_fit_latest.json',dict(step=step,metrics=fitting,passed=record.get('branch_fit_passed'),
                    scope='Training-only seed and branch fitting diagnostics; never checkpoint selection or independent validation.'))
            loss_window[:]=0
            if current_replay:record['current_failure_replay']=current_replay.report()
            with (out/'progress.jsonl').open('a') as stream: stream.write(json.dumps(record)+'\n')
            atomic_json(out/'validation_latest.json',values)
            if improved:
                save(step,out/'best.pt')
                if eligible: atomic_json(out/'best_eligible.json',dict(step=step))
            save(step,out/'last.pt')
            if step in acceptance_steps:
                retain_checkpoint(out/'last.pt', out/f'acceptance_step_{step:06d}.pt')
            if convergence:
                convergence.retain_policy_bests(out/'last.pt',step,values)
                if step in config['convergence']['checkpoints']:
                    retain_checkpoint(out/'last.pt',out/f'checkpoint-{step}.pt')
                    convergence.inspect(model,step,pair_draws,rank_draws,values,out/f'checkpoint-{step}.pt')
            print(json.dumps(record),flush=True)
            window_started=time.monotonic();window_batches=window_points=window_decisions=0
            if plateau and covered:
                solved=(-float(np.floor(objective)) if reach_options else -objective if relative_options else arithmetic_result['solved'])
                if retention_options and best_completion==-1:best_completion=-float('inf')
                if solved>best_completion:
                    best_completion=solved
                    last_completion_gain=step
                if step>=plateau['minimum_steps'] and step-last_completion_gain>=plateau['patience_steps']:
                    atomic_json(out/'early_stop.json',dict(step=step,best_completion=best_completion,
                        last_completion_gain=last_completion_gain,reason=('Retention-gated development completion/distance plateau'
                            if retention_options else 'Two-step development completion plateau')))
                    break
    if trace_executor:trace_executor.shutdown(wait=True)
    final_checkpoint=options.get('evaluation_checkpoint','best.pt')
    if final_checkpoint not in ('best.pt','last.pt'): raise ValueError('Unknown final evaluation checkpoint')
    acceptance_comparison = []
    if acceptance_steps:
        required = criteria['required_test_cohorts'][config['task']]
        upper = options.get('acceptance_distance_upper_bounds', [])
        for candidate_step in sorted(acceptance_steps):
            name = f'acceptance_step_{candidate_step:06d}.pt'
            candidate = torch.load(out/name, map_location=device, weights_only=False)
            model.load_state_dict(candidate['model'])
            values = evaluate(model, corpus, data, config, cohorts=required, exposure=candidate['exposure'])
            coverage = bool((candidate['pair_draws'] > 0).all())
            judged = completion_acceptance(values, required, criteria, coverage)
            rates = dict(judged['rates'])
            strata = {}
            if upper:
                for cohort in required:
                    distances = values['cohorts'][cohort]['planning']['q']['by_distance']
                    lower = 0
                    for boundary in [*upper, float('inf')]:
                        rows = [row for depth, row in distances.items() if lower < float(depth) <= boundary]
                        count = sum(row['count'] for row in rows)
                        if count:
                            solved = sum(row['solved'] for row in rows)
                            label = f'{cohort}/{lower + 1}_{boundary}'
                            strata[label] = dict(count=count, solved=solved, rate=solved/count)
                        lower = boundary
            scores = [*rates.values(), *[row['rate'] for row in strata.values()]]
            complete = coverage and not judged['missing_required_cohorts']
            acceptance_comparison.append(dict(step=candidate_step, checkpoint=name, rates=rates, by_distance=strata,
                                              complete=complete, minimum=min(scores, default=0),
                                              passed=bool(complete and scores and min(scores) >= .90)))
        best = max(acceptance_comparison, key=lambda row: (row['complete'], row['minimum']))
        final_checkpoint = best['checkpoint']
        atomic_json(out/'fixed_acceptance_selection.json', dict(best=best, checkpoints=acceptance_comparison))
    saved=torch.load(out/final_checkpoint,map_location=device,weights_only=False)
    model.load_state_dict(saved['model'])
    final_started=time.monotonic()
    final=evaluate(model,corpus,data,config,
                   cohorts=validation if options.get('validation_only_final') else None,
                   exposure=saved['exposure'])
    summary=dict(task=config['task'],source_commit=source_commit,best_step=best_step,evaluated_step=saved['step'],
                 evaluated_checkpoint=final_checkpoint,last_step=step,
                 preparation_seconds=preparation_seconds,training_seconds=prior_seconds+time.monotonic()-started,
                 initial_evaluation_seconds=json.loads((out/'initial_timing.json').read_text())['seconds'] if (out/'initial_timing.json').exists() else None,
                 final_evaluation_seconds=time.monotonic()-final_started,
                 raw_feature_cache_seconds=feature_seconds,
                 peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device) if torch.device(device).type=='cuda' else 0,
                 peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device) if torch.device(device).type=='cuda' else 0,
                 gpu=torch.cuda.get_device_name(device) if torch.device(device).type=='cuda' else None,
                 data=description,model_parameters=sum(p.numel() for p in model.parameters()),
                 actual_exposure=dict(unique_gradient_states=int((exposure>0).sum()),available_states=corpus.size,
                                      unique_pair_rows=int((pair_draws>0).sum()),pair_rows=len(pair_draws),
                                      unique_decision_rows=int((rank_draws>0).sum()),decision_rows=len(rank_draws),
                                      minimum_pair_layer_passes=pair_sampler.passes,
                                      minimum_decision_layer_passes=None if relation_sampler else rank_sampler.passes),
                 trace_io=trace_io,metrics=final)
    if options.get('compact_point_sources'):
        summary['point_source_sampling']=json.loads((out/'point_source_sampling.json').read_text())
    if relation_sampler and relation_sampler.coverage_sampler is not None:
        summary['actual_exposure']['ranking_bank_epochs']=relation_sampler.ranking_epochs
        summary['actual_exposure']['ranking_bank_relations']=len(relation_sampler.ranks)
        summary['actual_exposure']['epoch_scope']='Prepared finite training (state, goal) ranking bank; not all physical states or all Boxoban layouts.'
    if replay_sampler:
        summary['failure_replay']=dict(decisions=len(replay_draws),unique_decisions_drawn=int((replay_draws>0).sum()),
            total_context_draws=int(replay_draws.sum()),snapshot=str(out/'failure_replay_bank.npz'),
            counter_scope='Full training budget; counters for the selected model are retained separately in best.pt.')
        if isinstance(replay_sampler,LocalPathSampler):
            summary['failure_replay']['local_paths']=dict(paths=len(replay_sampler.paths),actual_path_context_draws=int(replay_sampler.actual_path_steps.sum()),
                paths_with_any_context_draw=int((replay_sampler.actual_path_steps>0).sum()),completed_sampling_blocks=replay_sampler.blocks-int(replay_sampler.cursor<replay_sampler.options['block_batches']))
    if config.get('acceptance'):
        required=criteria['required_test_cohorts'][config['task']]
        coverage=bool((saved['pair_draws']>0).all())
        summary['acceptance']=completion_acceptance(final,required,criteria,coverage)
        if acceptance_comparison:
            summary['acceptance'].update(
                target_reached=best['passed'], passed=best['passed'],
                by_distance=best['by_distance'], minimum_across_subsets=best['minimum'],
                selection_file='fixed_acceptance_selection.json')
    if config['task']=='game24':
        exact_exposure={}
        for sid,scene in enumerate(corpus.scenes):
            counts=saved['exposure'][corpus.offsets[sid]:corpus.offsets[sid+1]]
            for state,count in zip(scene.values,counts):
                if count:
                    key=','.join(map(str,state));exact_exposure[key]=exact_exposure.get(key,0)+int(count)
        atomic_json(out/'exact_rational_exposure.json',dict(checkpoint=final_checkpoint,counts=exact_exposure,
            semantics='Loss-input occurrences aggregated by sorted reduced rational multiset across questions; not proven nonzero gradients.'))
        summary['exact_rational_exposure']=dict(unique_states=len(exact_exposure),file='exact_rational_exposure.json')
    if branch_replay:
        state=saved['token_branch_state']
        summary['token_branch_replay']=dict(kind=options['token_branch_replay']['kind'],
            decisions=len(branch_replay.tasks),distance_pairs=len(branch_replay.pairs),
            unique_decisions_drawn=int((state['rank_draws']>0).sum()),decision_draws=int(state['rank_draws'].sum()),
            unique_distance_pairs_drawn=int((state['point_draws']>0).sum()),distance_pair_draws=int(state['point_draws'].sum()),
            scope='Selected checkpoint counters. Supplemental distance examples do not displace the original point-source traversal.')
    atomic_json(out/'summary.json',summary)
    print(json.dumps(dict(complete=str(out),best_step=saved['step'])),flush=True)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--config',required=True,type=Path); parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--source-commit',required=True); parser.add_argument('--device',default='cpu')
    parser.add_argument('--resume',action='store_true'); parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    train(read_config(args.config),args.out,args.source_commit,args.device,args.resume,args.prepare_only)


if __name__=='__main__': main()
