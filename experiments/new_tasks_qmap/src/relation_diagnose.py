"""Teacher-only geometry probes; these vectors are never inference features."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from .relation_data import load


def _popcount(values):
    table=np.asarray([i.bit_count() for i in range(256)],dtype=np.uint8)
    return int(table[values.view(np.uint8)].sum(dtype=np.int64))


def vehicle_encoding_check(corpus,seed):
    """Verify the fixed component identity bijection before using lane_order."""
    from grounded_llm.tasks.rush_hour.environment import RushHour
    rng=np.random.default_rng(seed+701); counts=[]
    for sid,scene in enumerate(corpus.scenes):
        env=scene.env; states=scene.states
        base=np.array([(0 if horizontal else 36)+6*lane for _,horizontal,_,lane in env.pieces])
        order=np.argsort((states.astype(np.int64)+base)[:,1:],axis=1,kind='stable')+1
        if not (order==order[0]).all(): raise ValueError(('Vehicle order changed within a component',sid))
        ids=np.unique(np.concatenate([[0,len(states)-1],scene.goals[:2],rng.choice(len(states),min(16,len(states)),replace=False)]))
        selected=[tuple(map(int,states[i])) for i in ids]
        canonical=env.features(selected,encoding='lane_order')
        channels=np.zeros(len(env.pieces),dtype=int); channels[order[0]]=np.arange(1,len(env.pieces))
        identity=env.features(selected).reshape(len(selected),26,36)
        expected=np.zeros_like(identity)
        for i,(label,_,_,_) in enumerate(env.pieces): expected[:,channels[i]]=identity[:,ord(label)-65]
        if not np.array_equal(canonical,expected.reshape(len(selected),-1)): raise ValueError('Canonical features lost vehicle identity')
        labels=[piece[0] for piece in env.pieces[1:]]; renamed=rng.permutation(labels).tolist()
        if len(labels)>1 and labels==renamed: renamed=renamed[1:]+renamed[:1]
        translation=str.maketrans(dict(zip(labels,renamed)))
        other=RushHour(''.join(env.render(env.start)).translate(translation),feature_encoding='lane_order')
        mapped=[RushHour(''.join(env.render(s)).translate(translation)).start for s in selected]
        if not np.array_equal(canonical,other.features(mapped)): raise ValueError('Canonical encoding depends on arbitrary names')
        counts.append(dict(scene=sid,physical_states=len(states),sampled_feature_rows=len(selected),
            ordinary_vehicle_order=order[0].tolist()))
    return dict(physical_states=sum(row['physical_states'] for row in counts),scenes=len(counts),
        sampled_features_checked=sum(row['sampled_feature_rows'] for row in counts),all_component_vehicle_orders_constant=True,
        sampled_features_equal_fixed_identity_channel_permutation=True,sampled_joint_renaming_invariant=True,
        per_scene=counts,interpretation='All physical states were checked for constant ordinary-vehicle order. Thus channel assignment is a fixed identity bijection within each reachable component; separate identity planes preserve complete-state distinctions. Feature equality under arbitrary spelling changes was checked on the listed sample. This is structural validation, not evidence of learned navigation success.')


def isometry_feature_view(corpus,task,variant,seed):
    """One query-independent input isometry, with transported candidate order."""
    from types import SimpleNamespace
    if not 0<=variant<8: raise ValueError('Expected one of eight fixed diagnostic variants')
    mapping={}
    if task=='rush_hour':
        for sid,scene in enumerate(corpus.scenes):
            used=np.array([ord(piece[0])-ord('A') for piece in scene.env.pieces[1:]])
            permutation=np.arange(26)
            if variant and len(used)>1:
                shuffled=np.random.default_rng(seed+104729*variant+sid).permutation(used)
                if np.array_equal(shuffled,used): shuffled=np.roll(shuffled,1)
                permutation[used]=shuffled
            mapping[sid]=permutation
    elif task=='token_swapping':
        permutation=np.arange(corpus.n)
        if variant:
            permutation=np.random.default_rng(seed+104729*variant).permutation(corpus.n)
            if np.array_equal(permutation,np.arange(corpus.n)): permutation=np.roll(permutation,1)
        mapping[0]=permutation
    elif task!='sokoban': raise ValueError('Unsupported exact-pair task')
    def features(ids):
        ids=np.asarray(ids,dtype=np.int64); original=corpus.features(ids)
        if task=='sokoban':
            values=original.reshape(len(ids),4,10,10)
            values=np.rot90(values,variant%4,axes=(-2,-1))
            if variant//4: values=np.flip(values,axis=-1)
            return np.ascontiguousarray(values).reshape(len(ids),-1)
        if task=='token_swapping':
            values=original.reshape(len(ids),corpus.n,corpus.n); result=np.empty_like(values)
            result[:,:,mapping[0]]=values
        else:
            values=original.reshape(len(ids),26,36); result=np.empty_like(values)
            scenes=corpus.locate(ids)
            for sid in np.unique(scenes):
                mask=scenes==sid
                result[mask]=values[mask][:,np.argsort(mapping[int(sid)]),:]
        return result.reshape(len(ids),-1)
    return SimpleNamespace(features=features),{str(sid):permutation.tolist() for sid,permutation in mapping.items()}


def isometry_probe(model,corpus,data,config,cohorts,count):
    from .relation_evaluate import QCache,planning_ids,rollout,safe_scores
    result={}; archive={}; mappings={}
    for name in cohorts:
        rows=data['tasks_'+name]; truth=corpus.distance(rows[:,0],rows[:,1])
        rows=rows[planning_ids(corpus,rows,truth,count,np.random.default_rng(config['seed']+len(name)))]; archive['queries_'+name]=rows
        truth=corpus.distance(rows[:,0],rows[:,1]); children=corpus.successors(rows[:,0]); valid=children>=0
        child_truth=np.full(children.shape,np.inf,dtype=np.float32)
        child_truth[valid]=corpus.distance(children[valid],np.broadcast_to(rows[:,1,None],children.shape)[valid])
        optimal=valid & (child_truth+1==truth[:,None]); index=np.arange(len(rows)); result[name]={}
        base_prediction=base_choice=None
        for variant in range(8):
            view,mapping=isometry_feature_view(corpus,config['task'],variant,config['seed'])
            mappings[str(variant)]=mapping
            cache=QCache(model,view,'cpu'); predicted=cache.scores(rows[:,0],rows[:,1]); scores=safe_scores(cache,children,rows[:,1])
            choice=scores.argmin(axis=1)
            if variant==0: base_prediction,base_choice=predicted,choice
            plan=rollout(corpus,cache,rows,config['evaluation']['horizon'],'q')
            result[name][str(variant)]=dict(finite_mae=float(np.abs(predicted-truth).mean()),
                prediction_shift_mae_from_identity=float(np.abs(predicted-base_prediction).mean()),
                prediction_shift_max_from_identity=float(np.abs(predicted-base_prediction).max()),
                chosen_action_agreement_with_identity=float((choice==base_choice).mean()),
                true_optimal_action_rate=float(optimal[index,choice].mean()),
                planning={key:plan[key] for key in ('count','unique_state_goal_pairs','solved','success_rate','optimal','optimal_rate','cycles','entered_unreachable')})
            archive['predictions_'+name+'_'+str(variant)]=predicted
            archive['choices_'+name+'_'+str(variant)]=choice
    return dict(cohorts=result,channel_mappings=mappings,
        condition=('Validation-only input-isometry diagnosis. Sokoban variant k rotates the complete board90*(k mod4) degrees counterclockwise, then reflects columns for k>=4; all four channels move together. Rush Hour variants jointly rename only existing ordinary vehicle labels, preserving A. Token variants jointly rename token identities on the fixed labelled tree. Variant0 is identity. Each feature transform is independent of query goal. Physics, oracle distances, complete targets and candidate multiplicity are preserved. Candidate order is transported from the original query to isolate encoding; this need not match a freshly enumerated transformed board tie order. These are diagnostic variations, not acceptance results or training augmentation.')),archive


def near_endpoint_cases(corpus,partition,seed,count):
    """Fixed positive-distance validation cases, never extra training rows."""
    from grounded_llm.tasks.token_swapping.relation_data import rank
    if hasattr(corpus,'scenes') or count<5 or len(partition)!=corpus.size:
        raise ValueError('Token endpoint partition and at least five near queries required')
    pools={fold:np.flatnonzero(partition==fold) for fold in (0,1)}
    if any(not len(pool) for pool in pools.values()): raise ValueError('Both training and validation endpoint pools required')
    rng=np.random.default_rng(seed+1009); groups={}
    for name,source_fold,goal_fold in (('near_unseen_start_validation',1,0),('near_unseen_goal_validation',0,1),('near_unseen_both_validation',1,1)):
        pieces=[]
        for distance in range(1,6):
            quota=count//5+(distance<=count%5); shell=np.flatnonzero(corpus.distances==distance)
            if not len(shell): raise ValueError(('Missing exact near-distance shell',distance))
            candidates=np.empty((0,2),dtype=np.int64)
            for _ in range(64):
                missing=quota-len(candidates)
                if missing<=0: break
                goal=rng.choice(pools[goal_fold],max(1024,missing*24))
                relative=corpus.states[rng.choice(shell,len(goal))]
                source=rank(np.take_along_axis(corpus.states[goal],relative,axis=1))
                keep=partition[source]==source_fold
                candidates=np.unique(np.concatenate([candidates,np.column_stack([source[keep],goal[keep]])]),axis=0)
            if len(candidates)<quota: raise ValueError(('Insufficient unique held-endpoint near relations',name,distance))
            rows=candidates[rng.choice(len(candidates),quota,replace=False)]
            if not (corpus.distance(rows[:,0],rows[:,1])==distance).all(): raise ValueError('Relative near-distance proposal changed label')
            pieces.append(rows)
        rows=np.concatenate(pieces); rng.shuffle(rows)
        if len(np.unique(rows,axis=0))!=count: raise ValueError('Repeated near validation query')
        if not ((partition[rows[:,0]]==source_fold)&(partition[rows[:,1]]==goal_fold)).all(): raise ValueError('Near endpoint fold changed')
        groups[name]=rows
    return groups


def policy_boundaries(records):
    """Actual policy occupancy and cycle entrances; labels never select actions."""
    if not records: return {},{}
    edges={key:np.concatenate([batch[key] for batch in records]) for key in records[0]}
    valid=edges['children']>=0; index=np.arange(len(valid)); chosen=edges['choice']
    truth=edges['parent_distance']; child_truth=edges['child_distances']
    optimal=valid & np.isfinite(child_truth) & (child_truth+1==truth[:,None])
    optimal&=np.isfinite(truth)[:,None]
    score=edges['child_predictions']; predicted=edges['parent_prediction']
    drop=predicted-score[index,chosen]; selected_optimal=optimal[index,chosen]
    best_optimal=np.where(optimal,score,np.inf).min(axis=1)
    best_other=np.where(valid & ~optimal,score,np.inf).min(axis=1)
    margin=np.full(len(truth),np.nan,dtype=np.float32)
    np.subtract(best_other,best_optimal,out=margin,where=np.isfinite(best_other)&np.isfinite(best_optimal))
    non_descent=drop<=1e-6
    first=np.zeros(len(truth),dtype=bool)
    # Records are generated in execution order, interleaved across queries.
    _,first_ids=np.unique(edges['query_index'][non_descent],return_index=True)
    first[np.flatnonzero(non_descent)[first_ids]]=True
    def quantiles(values):
        return {str(q):float(np.quantile(values,q)) for q in (0,.1,.5,.9,1)} if len(values) else {}
    def describe(mask):
        finite=mask & np.isfinite(truth); comparable=finite & np.isfinite(margin)
        return dict(executed_edges=int(mask.sum()),
            unique_state_goal_pairs=len(np.unique(np.column_stack([edges['source'][mask],edges['goal'][mask]]),axis=0)),
            represented_queries=len(np.unique(edges['query_index'][mask])),
            true_distance_quantiles=quantiles(truth[finite]),
            finite_distance_mae=float(np.abs(predicted[finite]-truth[finite]).mean()) if finite.any() else None,
            true_optimal_action_rate=float(selected_optimal[mask].mean()) if mask.any() else None,
            predicted_non_descent_rate=float(non_descent[mask].mean()) if mask.any() else None,
            chosen_predicted_drop_quantiles=quantiles(drop[mask]),
            comparable_optimal_vs_other_edges=int(comparable.sum()),
            optimal_prediction_margin_quantiles=quantiles(margin[comparable]),
            optimal_prediction_margin_nonpositive_rate=float((margin[comparable]<=1e-6).mean()) if comparable.any() else None,
            optimal_prediction_margin_abs_le_half_rate=float((np.abs(margin[comparable])<=.5).mean()) if comparable.any() else None,
            entered_proven_unreachable=int((mask & np.isfinite(truth) & ~np.isfinite(child_truth[index,chosen])).sum()))
    from .relation_evaluate import distance_strata
    subsets=dict(all_executed=np.ones(len(truth),dtype=bool),first_non_descent=first,
        all_non_descent=non_descent,cycle_closing=edges['next_repeated'] & ~edges['next_is_goal'])
    result={name:dict(**describe(mask),by_true_distance={layer:describe(mask & layer_mask)
        for layer,layer_mask in distance_strata(truth) if (mask & layer_mask).any()}) for name,mask in subsets.items()}
    result['interpretation']='Execution-weighted records include repeated visits across queries; unique pair counts are also reported. First non-descent is the first visited state with no strictly lower predicted legal successor. A cycle-closing action is inspected after selection. Positive optimal-vs-other margin favors the best teacher-optimal child; ties depend on the unchanged candidate order. No evaluation record is added to training.'
    return result,edges


def trajectory_outcomes(corpus,rows,edges):
    """Per-query outcomes from complete frozen greedy records, with no updates."""
    rows=np.asarray(rows);n=len(rows);index=np.arange(len(edges['source']))
    chosen=edges['choice'];children=edges['children'];valid=children>=0
    truth=edges['parent_distance'];child_truth=edges['child_distances']
    selected_truth=child_truth[index,chosen]
    nonoptimal=np.isfinite(truth)&(selected_truth+1!=truth)
    entered_dead=np.isfinite(truth)&~np.isfinite(selected_truth)
    non_descent=edges['parent_prediction']-edges['child_predictions'][index,chosen]<=1e-6
    optimal=valid&np.isfinite(child_truth)&(child_truth+1==truth[:,None])&np.isfinite(truth)[:,None]
    best_optimal=np.where(optimal,edges['child_predictions'],np.inf).min(axis=1)
    def margins(other):
        other_score=np.where(other,edges['child_predictions'],np.inf).min(axis=1)
        result=np.full(len(truth),np.nan,dtype=np.float32)
        np.subtract(other_score,best_optimal,out=result,where=np.isfinite(other_score)&np.isfinite(best_optimal))
        return result
    all_margins=margins(valid&~optimal)
    finite_margins=margins(valid&~optimal&np.isfinite(child_truth))
    dead_margins=margins(valid&~np.isfinite(child_truth))
    result=dict(initial_distance=corpus.distance(rows[:,0],rows[:,1]),solved=np.zeros(n,dtype=bool),
        cycle_length=np.zeros(n,dtype=np.int32),cycle_entry_step=np.full(n,-1,dtype=np.int32),
        entered_dead=np.zeros(n,dtype=bool),initial_optimal_margin=np.full(n,np.nan,dtype=np.float32),
        initial_finite_other_margin=np.full(n,np.nan,dtype=np.float32),initial_dead_margin=np.full(n,np.nan,dtype=np.float32))
    for name in ['nonoptimal','dead','non_descent']:
        result['first_'+name+'_step']=np.full(n,-1,dtype=np.int32)
        result['first_'+name+'_distance']=np.full(n,np.nan,dtype=np.float32)
    order=np.argsort(edges['query_index'],kind='stable')
    queries,starts=np.unique(edges['query_index'][order],return_index=True)
    if not np.array_equal(queries,np.arange(n)):raise ValueError('Every positive-distance query must have a complete trajectory')
    for query,ids in zip(queries,np.split(order,starts[1:])):
        ids=ids[np.argsort(edges['step'][ids],kind='stable')];first=ids[0]
        if edges['step'][first]!=0 or edges['source'][first]!=rows[query,0] or not (edges['goal'][ids]==rows[query,1]).all():
            raise ValueError('Trajectory identity differs from its fixed query')
        result['solved'][query]=edges['next_is_goal'][ids].any();result['entered_dead'][query]=entered_dead[ids].any()
        result['initial_optimal_margin'][query]=all_margins[first]
        result['initial_finite_other_margin'][query]=finite_margins[first]
        result['initial_dead_margin'][query]=dead_margins[first]
        for name,mask in [('nonoptimal',nonoptimal),('dead',entered_dead),('non_descent',non_descent)]:
            take=ids[mask[ids]]
            if len(take):
                at=take[0];result['first_'+name+'_step'][query]=edges['step'][at]
                result['first_'+name+'_distance'][query]=truth[at]
        closing=ids[edges['next_repeated'][ids]&~edges['next_is_goal'][ids]]
        if len(closing):
            at=closing[0];target=children[at,chosen[at]]
            prior=ids[(edges['source'][ids]==target)&(edges['step'][ids]<=edges['step'][at])]
            if not len(prior):raise ValueError('Missing cycle entry in complete trajectory')
            begin=int(edges['step'][prior].min());result['cycle_entry_step'][query]=begin
            result['cycle_length'][query]=int(edges['step'][at])+1-begin
    return result


def paired_trajectory_summary(scene_ids,left,right,seed,repetitions=2000):
    """Paired differences and layout-cluster bootstrap; not training-seed CIs."""
    if not np.array_equal(left['initial_distance'],right['initial_distance']):raise ValueError('Unmatched query distances')
    if len(scene_ids)!=len(left['solved']) or repetitions<1:raise ValueError('Invalid paired comparison')
    rng=np.random.default_rng(seed);levels,inverse=np.unique(scene_ids,return_inverse=True)
    sizes=np.bincount(inverse);weights=rng.multinomial(len(levels),np.full(len(levels),1/len(levels)),size=repetitions)
    def delta(a,b,mask=None):
        mask=np.ones(len(a),dtype=bool) if mask is None else mask
        if not mask.any():return dict(count=0,control=None,coupled=None,difference=None,layout_cluster_95ci=None)
        sizes_=np.bincount(inverse[mask],minlength=len(levels))
        sums=np.bincount(inverse[mask],weights=b[mask].astype(float)-a[mask].astype(float),minlength=len(levels))
        denominator=weights@sizes_;keep=denominator>0
        estimates=(weights@sums)[keep]/denominator[keep]
        return dict(count=int(mask.sum()),control=float(a[mask].mean()),coupled=float(b[mask].mean()),
            difference=float((b[mask].astype(float)-a[mask].astype(float)).mean()),
            layout_cluster_95ci=np.quantile(estimates,[.025,.975]).tolist() if len(levels)>1 else None)
    result=dict(layouts=len(levels),queries=len(scene_ids),bootstrap_repetitions=repetitions,
        completion=delta(left['solved'],right['solved']),
        two_step_cycle=delta(left['cycle_length']==2,right['cycle_length']==2),
        entered_dead=delta(left['entered_dead'],right['entered_dead']),
        completion_gained=int((~left['solved']&right['solved']).sum()),
        completion_lost=int((left['solved']&~right['solved']).sum()),by_initial_distance={},initial_margin={})
    for lo,hi in [(1,5),(6,20),(21,np.inf)]:
        mask=(left['initial_distance']>=lo)&(left['initial_distance']<=hi)
        result['by_initial_distance'][f'{lo}_{hi}']=dict(completion=delta(left['solved'],right['solved'],mask),
            two_step_cycle=delta(left['cycle_length']==2,right['cycle_length']==2,mask))
    for key in ['initial_optimal_margin','initial_finite_other_margin','initial_dead_margin']:
        mask=np.isfinite(left[key])&np.isfinite(right[key])
        result['initial_margin'][key]=delta(left[key],right[key],mask)
    result['interpretation']='Differences are coupled minus control on identical queries. Bootstrap resamples whole layouts and is conditional on these two selected checkpoints, not independent training seeds. Nonoptimal steps may be recoverable detours; first dead entries are separate. Positive margin favors the best exact-optimal action.'
    return result


def pair_incompatibility_gaps(corpus,rows):
    """Positive gap means two undirected pairs cannot share a tight Linf axis."""
    a,b=rows[:,0],rows[:,1]; length=corpus.distance(a,b)
    cross_same=corpus.distance(a[:,None],a[None,:])+corpus.distance(b[:,None],b[None,:])
    cross_opposite=corpus.distance(a[:,None],b[None,:])+corpus.distance(b[:,None],a[None,:])
    return length[:,None]+length[None,:]-np.maximum(cross_same,cross_opposite)


def training_failure_bank(corpus,data,edges,*,continuation_seeds_per_layout=16,maximum_steps=256):
    """Mine only permitted training decisions from an unchanged greedy rollout.

    Keep cycle members and wrong/flat decisions, all their legal alternatives,
    and a bounded set of teacher-optimal continuations. Teacher actions are
    offline data construction, never a modification of the measured policy.
    """
    from .relation_data import training_decision_mask,materialize
    if continuation_seeds_per_layout<1 or maximum_steps<1: raise ValueError('Positive mining bounds required')
    rows=np.column_stack([edges['source'],edges['goal']]); count=len(rows)
    children=corpus.successors(rows[:,0])
    if not np.array_equal(children,edges['children']): raise ValueError('Missing or changed legal candidates')
    truth=corpus.distance(rows[:,0],rows[:,1]); valid=children>=0
    child_truth=np.full(children.shape,np.inf,dtype=np.float32)
    child_truth[valid]=corpus.distance(children[valid],np.broadcast_to(rows[:,1,None],children.shape)[valid])
    if not np.array_equal(truth,edges['parent_distance']) or not np.array_equal(child_truth,edges['child_distances']):
        raise ValueError('Recorded labels differ from exact physical graph')
    index=np.arange(count); choice=edges['choice']
    if not valid[index,choice].all(): raise ValueError('Recorded action is illegal')
    if not np.array_equal(edges['next_is_goal'],children[index,choice]==rows[:,1]):
        raise ValueError('Recorded completion differs from exact complete goal')
    chosen_truth=child_truth[index,choice]
    finite=np.isfinite(truth)
    nonoptimal=finite & (chosen_truth+1!=truth)
    dead=finite & ~np.isfinite(chosen_truth)
    non_descent=edges['parent_prediction']-edges['child_predictions'][index,choice]<=1e-6
    closing=edges['next_repeated'] & ~edges['next_is_goal']
    cycle=closing.copy()
    query_order=np.argsort(edges['query_index'],kind='stable')
    queries,starts=np.unique(edges['query_index'][query_order],return_index=True)
    groups={int(q):ids for q,ids in zip(queries,np.split(query_order,starts[1:]))}
    failed_query=np.zeros(count,dtype=bool)
    for ids in groups.values(): failed_query[ids]=not edges['next_is_goal'][ids].any()
    for at in np.flatnonzero(closing):
        ids=groups[int(edges['query_index'][at])]
        repeats=ids[(edges['source'][ids]==children[at,choice[at]]) & (edges['step'][ids]<=edges['step'][at])]
        if not len(repeats): raise ValueError('Cycle entrance missing from complete trajectory')
        begin=edges['step'][repeats].min()
        cycle[ids[(edges['step'][ids]>=begin)&(edges['step'][ids]<=edges['step'][at])]]=True
    allowed=training_decision_mask(corpus,data,rows)
    selected=(nonoptimal|non_descent|cycle)&allowed&failed_query
    critical=np.unique(rows[selected],axis=0)
    # Give every represented training layout a bounded number of seeds. Avoid
    # global truncation, which would silently privilege the first layouts.
    seeds=[]
    if len(critical):
        scene_ids=corpus.locate(critical[:,0])
        for sid in np.unique(scene_ids):
            local=critical[scene_ids==sid]
            take=np.linspace(0,len(local)-1,min(len(local),continuation_seeds_per_layout),dtype=int)
            seeds.append(local[take])
    current=np.concatenate(seeds) if seeds else np.empty((0,2),dtype=np.int64)
    continuation=[]; stopped_at_boundary=0
    for _ in range(maximum_steps):
        if not len(current): break
        positive=corpus.distance(current[:,0],current[:,1])>0
        current=current[positive]
        safe=training_decision_mask(corpus,data,current)
        stopped_at_boundary+=int((~safe).sum()); current=current[safe]
        if not len(current): break
        continuation.append(current.copy())
        teacher=materialize(corpus,current)
        if not teacher['optimal'].any(axis=1).all(): raise ValueError('No exact optimal continuation')
        slots=teacher['optimal'].argmax(axis=1)
        current=np.column_stack([teacher['children'][np.arange(len(current)),slots],current[:,1]])
    remaining=int((corpus.distance(current[:,0],current[:,1])>0).sum()) if len(current) else 0
    extra=np.unique(np.concatenate(continuation),axis=0) if continuation else np.empty((0,2),dtype=np.int64)
    bank=np.unique(np.concatenate([critical,extra]),axis=0)
    if not training_decision_mask(corpus,data,bank).all(): raise ValueError('Protected relation in mining bank')
    reason=np.zeros(len(bank),dtype=np.uint8)
    # Bit flags preserve overlapping causes without pretending they are disjoint.
    bank_keys=bank[:,0]*np.int64(corpus.size)+bank[:,1]
    for bit,mask in [(1,nonoptimal),(2,dead),(4,non_descent),(8,cycle)]:
        selected_keys=rows[mask&allowed&failed_query,0]*np.int64(corpus.size)+rows[mask&allowed&failed_query,1]
        reason[np.isin(bank_keys,selected_keys)]|=bit
    if len(extra): reason[np.isin(bank_keys,extra[:,0]*np.int64(corpus.size)+extra[:,1])]|=16
    summary=dict(visited_decisions=count,permitted_training_decisions=int(allowed.sum()),
        excluded_protected_decisions=int((~allowed).sum()),nonoptimal_decisions=int((nonoptimal&allowed).sum()),
        failed_queries=sum(not edges['next_is_goal'][ids].any() for ids in groups.values()),
        nonoptimal_on_failed_queries=int((nonoptimal&allowed&failed_query).sum()),
        entered_dead_decisions=int((dead&allowed).sum()),non_descent_decisions=int((non_descent&allowed).sum()),
        cycle_member_decisions=int((cycle&allowed).sum()),unique_critical_decisions=len(critical),
        continuation_seeds=sum(map(len,seeds)),unique_continuation_decisions=len(extra),
        continuation_stopped_at_protected_boundary=stopped_at_boundary,continuation_budget_remaining=remaining,
        unique_bank_decisions=len(bank),all_legal_candidates_preserved=True,all_rows_training_allowed=True,
        scope='Offline training-only candidate data; no optimizer update or policy change. Critical seeds come only from failed trajectories. A nonoptimal action may be a recoverable detour, not an independently established cause of failure. Flags overlap. Terminal anchors are not ranking decisions.')
    return summary,dict(**materialize(corpus,bank),reason=reason)


def permitted_optimal_prefix(corpus,data,sid,goal):
    """Offline teacher choices maximizing permitted exact-optimal continuation.

    An unsafe decision ends supervision, including when only one of its legal
    candidates touches a protected relation. Physical candidate arrays stay intact.
    """
    from .relation_data import training_decision_mask
    scene=corpus.scenes[sid];offset=corpus.offsets[sid];n=len(scene.states)
    local=np.arange(n,dtype=np.int64);target=int(goal-offset)
    truth=scene.distance(local,np.full(n,target));children=scene.children
    safe=training_decision_mask(corpus,data,np.column_stack([local+offset,np.full(n,goal)]))
    span=np.zeros(n,dtype=np.int32);choice=np.full(n,-1,dtype=np.int16)
    finite=truth[np.isfinite(truth)]
    if len(finite) and not np.equal(finite,np.floor(finite)).all():raise ValueError('Optimal-prefix teacher requires unit costs')
    for level in range(1,int(finite.max(initial=0))+1):
        ids=np.flatnonzero(safe&(truth==level));candidate=children[ids];valid=candidate>=0
        scores=np.full(candidate.shape,-1,dtype=np.int32)
        optimal=np.zeros(candidate.shape,bool);optimal[valid]=truth[candidate[valid]]==level-1
        scores[optimal]=span[candidate[optimal]]
        if len(ids) and not optimal.any(1).all():raise ValueError('No exact-optimal physical successor')
        if len(ids):
            slots=scores.argmax(1);choice[ids]=slots;span[ids]=1+scores[np.arange(len(ids)),slots]
    return span,choice


def training_local_paths(corpus,data,edges,*,minimum_steps=5,maximum_steps=10,seeds_per_layout=32,seed=0,
                         continuation_policy='first_optimal'):
    """Whole same-goal optimal path groups, with every legal branch at each step.

    Shorter groups are retained only when they reach the exact goal. A protected
    boundary can end a valid prefix of at least minimum_steps; shorter censored
    prefixes are rejected, with their distance/layout coverage reported.
    """
    from .relation_data import training_decision_mask,materialize
    from .relation_evaluate import distance_strata
    if not 1<=minimum_steps<=maximum_steps or seeds_per_layout<1:raise ValueError('Invalid local path bounds')
    if continuation_policy not in ('first_optimal','longest_permitted_prefix'):raise ValueError('Unknown offline continuation policy')
    _,critical=training_failure_bank(corpus,data,edges,continuation_seeds_per_layout=1,maximum_steps=1)
    take=(critical['reason']&15)>0;pool=critical['tasks'][take];reasons=critical['reason'][take]&15
    rng=np.random.default_rng(seed);scene_ids=corpus.locate(pool[:,0]);chosen=[]
    distances=critical['distances'][take];bins=np.searchsorted([5,10,20,40,80,np.inf],distances)
    for sid in np.unique(scene_ids):
        local=np.flatnonzero(scene_ids==sid)
        if len(local)<=seeds_per_layout:chosen.extend(local);continue
        layers=[rng.permutation(local[bins[local]==b]).tolist() for b in np.unique(bins[local])]
        rng.shuffle(layers);selected=[]
        while len(selected)<seeds_per_layout:
            for layer in layers:
                if layer and len(selected)<seeds_per_layout:selected.append(layer.pop())
        chosen.extend(selected)
    chosen=np.asarray(chosen,dtype=np.int64);seeds=pool[chosen];seed_reason=reasons[chosen]
    n=len(seeds);width=corpus.max_candidates
    tasks=np.full((n,maximum_steps,2),-1,dtype=np.int64)
    children=np.full((n,maximum_steps,width),-1,dtype=np.int64)
    labels=np.full((n,maximum_steps),np.nan,dtype=np.float32)
    child_labels=np.full((n,maximum_steps,width),np.inf,dtype=np.float32)
    optimal=np.zeros((n,maximum_steps,width),dtype=bool)
    teacher=np.full((n,maximum_steps),-1,dtype=np.int8)
    lengths=np.zeros(n,dtype=np.int16);reached=np.zeros(n,dtype=bool);protected=np.zeros(n,dtype=bool)
    active=np.ones(n,dtype=bool);current=seeds.copy()
    prefix_cache={};available=np.full(n,-1,dtype=np.int32)
    if continuation_policy=='longest_permitted_prefix':
        seed_scenes=scene_ids[chosen]
        for sid in np.unique(seed_scenes):
            mask=seed_scenes==sid
            for g in np.unique(seeds[mask,1]):
                span,preferred=permitted_optimal_prefix(corpus,data,int(sid),int(g));prefix_cache[(int(sid),int(g))]=preferred
                take=mask&(seeds[:,1]==g);available[take]=span[seeds[take,0]-corpus.offsets[sid]]
    for step in range(maximum_steps):
        ids=np.flatnonzero(active)
        if not len(ids):break
        safe=training_decision_mask(corpus,data,current[ids])
        blocked=ids[~safe];protected[blocked]=True;active[blocked]=False;ids=ids[safe]
        if not len(ids):continue
        exact=materialize(corpus,current[ids]);slots=exact['optimal'].argmax(axis=1)
        if prefix_cache:
            slots=np.asarray([prefix_cache[(int(sid),int(g))][s-corpus.offsets[sid]]
                for (s,g),sid in zip(current[ids],corpus.locate(current[ids,0]))])
            if (slots<0).any() or not exact['optimal'][np.arange(len(ids)),slots].all():raise ValueError('Offline prefix choice lost exact optimality')
        if not exact['optimal'].any(axis=1).all():raise ValueError('No optimal path continuation')
        tasks[ids,step]=current[ids];children[ids,step]=exact['children'];labels[ids,step]=exact['distances']
        child_labels[ids,step]=exact['child_distances'];optimal[ids,step]=exact['optimal'];teacher[ids,step]=slots
        next_state=exact['children'][np.arange(len(ids)),slots]
        if not (exact['child_distances'][np.arange(len(ids)),slots]+1==exact['distances']).all():raise ValueError('Optimal step does not decrease exact distance by one')
        lengths[ids]+=1;current[ids,0]=next_state;done=next_state==current[ids,1]
        reached[ids[done]]=True;active[ids[done]]=False
    keep=(lengths>=minimum_steps)|reached
    kept_tasks=tasks[keep];kept_lengths=lengths[keep]
    valid_step=np.arange(maximum_steps)[None,:]<kept_lengths[:,None]
    flat_rows=np.unique(kept_tasks[valid_step],axis=0)
    if not training_decision_mask(corpus,data,flat_rows).all():raise ValueError('Protected row in retained path group')
    flat=materialize(corpus,flat_rows);flat_reason=np.full(len(flat_rows),16,dtype=np.uint8)
    flat_keys=flat_rows[:,0]*np.int64(corpus.size)+flat_rows[:,1]
    if keep.any():
        seed_keys=seeds[keep,0]*np.int64(corpus.size)+seeds[keep,1]
        np.bitwise_or.at(flat_reason,np.searchsorted(flat_keys,seed_keys),seed_reason[keep])
    path_index=np.full(kept_tasks.shape[:2],-1,dtype=np.int64)
    path_index[valid_step]=np.searchsorted(flat_keys,kept_tasks[valid_step,0]*np.int64(corpus.size)+kept_tasks[valid_step,1])
    initial=distances[chosen]
    def distribution(mask):
        return {name:int((mask&layer).sum()) for name,layer in distance_strata(initial)}
    summary=dict(minimum_steps=minimum_steps,maximum_steps=maximum_steps,seeds_per_layout=seeds_per_layout,
        continuation_policy=continuation_policy,
        seeds_with_full_permitted_optimal_path=int((available==distances[chosen]).sum()) if prefix_cache else None,
        eligible_failure_seeds=len(pool),selected_seeds=n,retained_paths=int(keep.sum()),rejected_paths=int((~keep).sum()),
        retained_layouts=len(np.unique(corpus.locate(seeds[keep,0]))),selected_layouts=len(np.unique(corpus.locate(seeds[:,0]))),
        retained_lengths={str(i):int((kept_lengths==i).sum()) for i in np.unique(kept_lengths)},
        selected_by_initial_distance=distribution(np.ones(n,dtype=bool)),retained_by_initial_distance=distribution(keep),
        rejected_by_initial_distance=distribution(~keep),protected_boundary_paths=int(protected.sum()),
        retained_protected_prefixes=int((protected&keep).sum()),short_paths_reaching_goal=int((reached&(lengths<minimum_steps)).sum()),
        unique_decisions=len(flat_rows),all_legal_branches_preserved=True,exact_unit_descent=True,
        scope='Candidate whole path groups only. No optimizer update. Protected prefixes shorter than the minimum are excluded, never silently treated as complete paths.')
    return summary,dict(**flat,reason=flat_reason,path_tasks=kept_tasks,path_children=children[keep],
        path_distances=labels[keep],path_child_distances=child_labels[keep],path_optimal=optimal[keep],
        path_teacher_choice=teacher[keep],path_lengths=kept_lengths,path_context_index=path_index,
        path_seed_reason=seed_reason[keep],path_reached_goal=reached[keep],path_protected_boundary=protected[keep])


def linf_witness(corpus,config,count):
    """Exact finite metric obstruction, independent of learned encoder weights."""
    if config['task']!='token_swapping' or count<2: raise ValueError('At least two fixed-tree Token pairs required')
    from grounded_llm.tasks.token_swapping.relation_data import rank
    seed=config['seed']+721; rng=np.random.default_rng(seed)
    diameter=int(corpus.distances.max()); far=np.flatnonzero(corpus.distances==diameter)
    source=rng.choice(corpus.size,count,replace=False)
    relative=corpus.states[rng.choice(far,count)]
    goals=rank(np.take_along_axis(corpus.states[source],np.argsort(relative,axis=1),axis=1))
    rows=np.column_stack([source,goals])
    if not (corpus.distance(source,goals)==diameter).all(): raise ValueError('Witness is not at the exact diameter')
    gap=pair_incompatibility_gaps(corpus,rows); results={}
    for margin in (1,2,4,6,8):
        adjacent=gap>=margin; np.fill_diagonal(adjacent,False); best=[]
        for trial in range(16):
            candidates=rng.permutation(count); selected=[]
            if trial==0: candidates=candidates[np.argsort(-adjacent[candidates].sum(axis=1),kind='stable')]
            while len(candidates):
                chosen=int(candidates[0]); selected.append(chosen); candidates=candidates[adjacent[chosen,candidates]]
            if len(selected)>len(best): best=selected
        if len(best)<2: continue
        verified=gap[np.ix_(best,best)].copy(); np.fill_diagonal(verified,np.inf)
        minimum=float(verified.min())
        if minimum<margin: raise ValueError('Witness clique failed exact recheck')
        results[str(margin)]=dict(pairs=len(best),minimum_verified_gap=minimum,
            uniform_absolute_error_lower_bound_for_fewer_dimensions=minimum/4,
            witness_pair_ids=rows[best].tolist())
    return dict(seed=seed,diameter=diameter,proposed_pairs=count,results=results,
        proof='For pairs (a,b),(c,d) with lengths D1,D2, a shared tight absolute-max coordinate requires D1+D2 <= max(d(a,c)+d(b,d),d(a,d)+d(b,c)). Otherwise each orientation contradicts a cross-distance bound. With uniform additive error epsilon, the right side can gain at most4epsilon. A positive-gap clique of M pairs requires at least M coordinates for an exact fit; with fewer dimensions its minimum gap/4 bounds the uniform absolute error below.',
        scope='Exact finite lower-bound witness for independent Q and L-infinity only. Not an average-error bound, not a learned-map result, and not a proof that greedy80 percent is impossible. Oracle is used offline only; all witness endpoints and their cross-distances are part of the bounded domain.')


def stream_statistics(corpus,data,run,out):
    """Actual saved batches, not proposed sampler quotas or whole-graph priors."""
    if not hasattr(corpus,'scenes') or any(len(s.goals)>32 for s in corpus.scenes):
        raise ValueError('This exact goal-bit coverage probe is for the Sokoban goal bank')
    from .relation_data import keys
    reserved=data['reserved_relations']
    def forbidden(values):
        if not len(reserved): return np.zeros(values.shape,dtype=bool)
        at=np.searchsorted(reserved,values)
        return (at<len(reserved)) & (reserved[np.minimum(at,len(reserved)-1)]==values)
    columns=np.full(corpus.size,-1,dtype=np.int8)
    point_index=np.full(corpus.size,-1,dtype=np.int32)
    point_index[data['pairs_train'][:,0]]=np.arange(len(data['pairs_train']))
    ranking_source=np.zeros(corpus.size,dtype=bool)
    ranking_source[data['tasks_train'][:,0]]=True
    eligible=np.zeros(corpus.size,dtype=np.uint32); seen=np.zeros_like(eligible)
    point_layout_draws=np.zeros(len(corpus.scenes),dtype=np.int64)
    rank_layout_draws=np.zeros_like(point_layout_draws)
    train_layouts=np.asarray([s.metadata['split']=='train' for s in corpus.scenes])
    for sid,scene in enumerate(corpus.scenes):
        offset=corpus.offsets[sid]; columns[scene.goals+offset]=np.arange(len(scene.goals))
        if scene.metadata['split']!='train': continue
        nt=scene.metadata['training_goals']; blocked=scene.goals[nt:]
        safe=(~np.isin(np.arange(len(scene.states)),blocked) & ~np.isin(scene.children,blocked).any(axis=1)
              & ranking_source[offset:corpus.offsets[sid+1]])
        for j,g in enumerate(scene.goals[:nt]):
            s=np.flatnonzero(safe & np.isfinite(scene.distances[j]) & (scene.distances[j]>0))+offset
            children=corpus.successors(s); valid=children>=0; target=np.full(len(s),g+offset)
            bad=forbidden(keys(s,target,corpus.size))
            relation=np.full(children.shape,-1,dtype=np.int64)
            relation[valid]=keys(children[valid],np.broadcast_to(target[:,None],children.shape)[valid],corpus.size)
            bad|=forbidden(relation).any(axis=1)
            eligible[s[~bad]]|=np.uint32(1)<<np.uint32(j)
    replay_tasks=None;replay_reason=None
    snapshot=Path(run)/'failure_replay_bank.npz'
    if snapshot.exists():
        from .relation_data import training_decision_mask
        with np.load(snapshot) as archive: replay_tasks,replay_reason=archive['tasks'],archive['reason']
        if not training_decision_mask(corpus,data,replay_tasks).all(): raise ValueError('Protected replay bank in sample audit')
        replay_goals=columns[replay_tasks[:,1]]
        np.bitwise_or.at(eligible,replay_tasks[:,0],np.left_shift(np.uint32(1),replay_goals.astype(np.uint32)))
    files=sorted(Path(run).glob('samples/attempt_*/*.npz'))
    if not files: raise ValueError('No actual saved training sample shards')
    csv_path=Path(out).with_suffix('.csv.gz'); csv_path.parent.mkdir(parents=True,exist_ok=True)
    fields=['attempt','step','point_rows','point_finite','point_infinite','rank_rows','legal_candidates',
            'candidate_finite','candidate_infinite','boundary_decisions','optimal_candidates','rows_without_optimal',
            'point_initial_row_finite','initial_finite_to_actual_unreachable','initial_unreachable_to_actual_finite',
            'point_initial_row_near_1_5','initial_near_to_actual_zero','initial_near_to_actual_near_1_5','initial_near_to_actual_far','initial_near_to_actual_unreachable']
    fields+=['point_initial_unavailable','point_neighborhood_parent','point_neighborhood_child']
    fields+=['rank_replay_critical','rank_replay_continuation']
    intervals=[(0,0),(1,1),(2,2),(3,5),(6,10),(11,20),(21,40),(41,80),(81,np.inf)]
    bin_names=[f'{a}_{b}' for a,b in intervals]
    fields += ['point_distance_'+name for name in bin_names]+['rank_distance_'+name for name in bin_names]
    totals={key:0 for key in fields if key not in ('attempt','step')}
    proportions={'point_finite':[],'boundary_decisions':[],'candidate_infinite':[]}
    fields+=['point_layouts','rank_layouts','point_max_layout_share','rank_max_layout_share']
    proportions.update({key:[] for key in fields[-4:]})
    steps=[]; attempts=set()
    with gzip.open(csv_path,'wt',newline='',compresslevel=1) as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for path in files:
            with np.load(path) as archive:
                x={key:archive[key] for key in ('point_step','point_distance','pairs','rank_step','tasks','children','child_distance','parent_distance','optimal')}
                origin=archive['point_origin'] if 'point_origin' in archive else np.zeros(len(x['pairs']),dtype=np.uint8)
                rank_origin=archive['rank_origin'] if 'rank_origin' in archive else np.zeros(len(x['tasks']),dtype=np.uint8)
                replay_ids=archive['rank_replay_index'] if 'rank_replay_index' in archive else np.full(len(x['tasks']),-1,dtype=np.int64)
            if not np.isin(origin,[0,1,2]).all(): raise ValueError('Unknown point-supervision origin')
            if not np.isin(rank_origin,[0,1,2]).all(): raise ValueError('Unknown ranking-supervision origin')
            replay=rank_origin>0
            if ((~replay)&~ranking_source[x['tasks'][:,0]]).any(): raise ValueError('Main ranking source outside original training rows')
            if ((~replay)&(replay_ids!=-1)).any(): raise ValueError('Main ranking row has a replay index')
            if replay.any():
                if replay_tasks is None or (replay_ids[replay]<0).any() or (replay_ids[replay]>=len(replay_tasks)).any():
                    raise ValueError('Replay identity outside fixed bank')
                if not np.array_equal(x['tasks'][replay],replay_tasks[replay_ids[replay]]): raise ValueError('Replay decision identity changed')
                if not ((replay_reason[replay_ids[rank_origin==1]]&15)>0).all() or not ((replay_reason[replay_ids[rank_origin==2]]&16)>0).all():
                    raise ValueError('Replay reason quota does not match fixed bank')
            children=x['children']; valid=children>=0
            point_scenes=corpus.locate(x['pairs'][:,0]); rank_scenes=corpus.locate(x['tasks'][:,0])
            if not train_layouts[point_scenes].all() or not train_layouts[rank_scenes].all():
                raise ValueError(('Held-out layout entered actual training stream',path))
            point_layout_draws+=np.bincount(point_scenes,minlength=len(corpus.scenes))
            rank_layout_draws+=np.bincount(rank_scenes,minlength=len(corpus.scenes))
            source_rows=point_index[x['pairs'][:,0]]
            if ((source_rows<0)&(origin==0)).any(): raise ValueError(('Main point source outside original training rows',path))
            known_initial=source_rows>=0
            initial=np.full(len(source_rows),np.nan,dtype=np.float32)
            initial[known_initial]=data['pair_distances_train'][source_rows[known_initial]]
            if not np.array_equal(children,corpus.successors(x['tasks'][:,0])): raise ValueError(('Missing legal training candidate',path))
            if not np.array_equal(x['point_distance'],corpus.distance(x['pairs'][:,0],x['pairs'][:,1])): raise ValueError(('Point labels changed scale or identity',path))
            if not np.array_equal(x['child_distance'][valid],corpus.distance(children[valid],np.broadcast_to(x['tasks'][:,1,None],children.shape)[valid])): raise ValueError(('Child labels changed scale or identity',path))
            parent=corpus.distance(x['tasks'][:,0],x['tasks'][:,1])
            if not np.array_equal(x['parent_distance'],parent): raise ValueError(('Parent labels changed scale or identity',path))
            if not np.array_equal(x['optimal'],valid & np.isfinite(x['child_distance']) & (x['child_distance']+1==parent[:,None])):
                raise ValueError(('Optimal candidate mask changed',path))
            goals=columns[x['tasks'][:,1]]
            if (goals<0).any(): raise ValueError('Unknown complete training goal')
            np.bitwise_or.at(seen,x['tasks'][:,0],np.left_shift(np.uint32(1),goals.astype(np.uint32)))
            p_steps,p_start,p_count=np.unique(x['point_step'],return_index=True,return_counts=True)
            r_steps,r_start,r_count=np.unique(x['rank_step'],return_index=True,return_counts=True)
            if not np.array_equal(p_steps,r_steps): raise ValueError('Point and ranking batch identities differ')
            for step,p0,np_,r0,nr in zip(p_steps,p_start,p_count,r_start,r_count):
                pd=x['point_distance'][p0:p0+np_]; cd=x['child_distance'][r0:r0+nr]; mask=valid[r0:r0+nr]
                rd=x['parent_distance'][r0:r0+nr]; optimum=x['optimal'][r0:r0+nr] & mask
                initial_pd=initial[p0:p0+np_]; initial_finite=np.isfinite(initial_pd)
                initial_known=known_initial[p0:p0+np_]; role=origin[p0:p0+np_]
                point=x['pairs'][p0:p0+np_]; ranking=x['tasks'][r0:r0+nr]
                if (role>0).any():
                    ordered=point[:,0]*corpus.size+point[:,1]
                    parent_keys=ranking[:,0]*corpus.size+ranking[:,1]
                    candidate_keys=children[r0:r0+nr][mask]*corpus.size+np.broadcast_to(ranking[:,1,None],mask.shape)[mask]
                    if not np.isin(ordered[role==1],parent_keys).all() or not np.isin(ordered[role==2],candidate_keys).all():
                        raise ValueError('Supplemental point is not a same-batch same-goal parent or legal child')
                initial_near=initial_finite & (initial_pd>=1) & (initial_pd<=5)
                finite=np.isfinite(cd) & mask; dead=~np.isfinite(cd) & mask
                row=dict(attempt=path.parent.name,step=int(step),point_rows=int(np_),point_finite=int(np.isfinite(pd).sum()),
                    point_infinite=int((~np.isfinite(pd)).sum()),rank_rows=int(nr),legal_candidates=int(mask.sum()),
                    candidate_finite=int(finite.sum()),candidate_infinite=int(dead.sum()),
                    boundary_decisions=int((finite.any(axis=1)&dead.any(axis=1)).sum()),
                    optimal_candidates=int(optimum.sum()),rows_without_optimal=int((~optimum.any(axis=1)).sum()),
                    point_initial_row_finite=int(initial_finite.sum()),
                    initial_finite_to_actual_unreachable=int((initial_finite & ~np.isfinite(pd)).sum()),
                    initial_unreachable_to_actual_finite=int((initial_known & ~initial_finite & np.isfinite(pd)).sum()),
                    point_initial_unavailable=int((~initial_known).sum()),
                    point_neighborhood_parent=int((role==1).sum()),point_neighborhood_child=int((role==2).sum()),
                    rank_replay_critical=int((rank_origin[r0:r0+nr]==1).sum()),
                    rank_replay_continuation=int((rank_origin[r0:r0+nr]==2).sum()),
                    point_initial_row_near_1_5=int(initial_near.sum()),
                    initial_near_to_actual_zero=int((initial_near & (pd==0)).sum()),
                    initial_near_to_actual_near_1_5=int((initial_near & (pd>=1) & (pd<=5)).sum()),
                    initial_near_to_actual_far=int((initial_near & np.isfinite(pd) & (pd>5)).sum()),
                    initial_near_to_actual_unreachable=int((initial_near & ~np.isfinite(pd)).sum()))
                for name,(a,b) in zip(bin_names,intervals):
                    row['point_distance_'+name]=int((np.isfinite(pd)&(pd>=a)&(pd<=b)).sum())
                    row['rank_distance_'+name]=int((np.isfinite(rd)&(rd>=a)&(rd<=b)).sum())
                p_layout,p_count_=np.unique(point_scenes[p0:p0+np_],return_counts=True)
                r_layout,r_count_=np.unique(rank_scenes[r0:r0+nr],return_counts=True)
                row.update(point_layouts=len(p_layout),rank_layouts=len(r_layout),
                    point_max_layout_share=float(p_count_.max()/np_),rank_max_layout_share=float(r_count_.max()/nr))
                writer.writerow(row)
                for key in totals: totals[key]+=row[key]
                proportions['point_finite'].append(row['point_finite']/row['point_rows'])
                proportions['boundary_decisions'].append(row['boundary_decisions']/row['rank_rows'])
                proportions['candidate_infinite'].append(row['candidate_infinite']/row['legal_candidates'])
                for key in fields[-4:]: proportions[key].append(row[key])
                steps.append(int(step)); attempts.add(path.parent.name)
    if np.bitwise_and(seen,np.bitwise_not(eligible)).any(): raise ValueError('Ranking relation outside the declared training closure')
    available=_popcount(eligible); actual=_popcount(seen)
    def layout_summary(draws):
        values=draws[train_layouts]
        return dict(layouts=len(values),minimum=int(values.min()),maximum=int(values.max()),
                    max_min_ratio=float(values.max()/values.min()) if values.min()>0 else None,
                    top8_fraction=float(np.sort(values)[-8:].sum()/values.sum()),total=int(values.sum()))
    return dict(actual_batches=len(steps),first_step=min(steps),last_step=max(steps),attempts=sorted(attempts),
        per_batch_csv=str(csv_path),totals=totals,
        point_finite_fraction=totals['point_finite']/totals['point_rows'],
        boundary_decision_fraction=totals['boundary_decisions']/totals['rank_rows'],
        unique_ranking_source_goal_pairs=actual,eligible_ranking_source_goal_pairs=available,
        ranking_relation_coverage=actual/available,
        ranking_coverage_scope=('Original prepared ranking-source goal closure plus exact replay decisions; other goals at replay-only sources are not counted.' if replay_tasks is not None else
            'Allowed complete goals and held-out closure for the ranking sources selected in this run; sampled source banks do not imply coverage of every physical state.'),
        layout_sampling=dict(point=layout_summary(point_layout_draws),ranking=layout_summary(rank_layout_draws),
            by_layout=[dict(scene=sid,source=s.metadata.get('source'),point_draws=int(point_layout_draws[sid]),rank_draws=int(rank_layout_draws[sid]))
                       for sid,s in enumerate(corpus.scenes) if train_layouts[sid]]),
        initial_row_label_comparison='Initial labels belong to the saved source-row placeholder goals used by the baseline strata, not necessarily to the online-resampled actual goal. These transition counts quantify that mismatch without inferring which source draws came from the broad branch.',
        all_actual_point_and_child_labels_equal_physical_oracle=True,all_legal_candidates_preserved=True,
        per_batch_fractions={key:dict(mean=float(np.mean(values)),quantiles={str(q):float(np.quantile(values,q)) for q in (0,.1,.5,.9,1)}) for key,values in proportions.items()},
        note='Each CSV row is one saved actual optimizer batch. Repeated steps across attempts are retained explicitly. No historical per-step gradient was recorded or reconstructed here.')


def batch_gradient_probe(model,corpus,batch,config,optimizer_state=None):
    """Loss components on one actual batch at fixed weights, without an update."""
    import torch
    from torch.nn import functional as F
    from grounded_llm.core.qmap.model import soft_rank_loss,transition_difference_loss
    from grounded_llm.core.qmap.exact_graph import edge_costs
    device=next(model.parameters()).device; model.eval()
    pairs=batch['pairs']; tasks=batch['tasks']; children=batch['children']; valid=children>=0
    transition_weight=config['training'].get('transition_difference_weight',0.)
    ids=np.concatenate([pairs[:,0],pairs[:,1],children[valid],tasks[:,1]])
    if transition_weight:ids=np.r_[ids,tasks[:,0]]
    unique,inverse=np.unique(ids,return_inverse=True)
    vectors=model.encode(torch.as_tensor(corpus.features(unique),device=device))
    b=len(pairs); nchild=int(valid.sum()); options=config['training']
    predictions=model.distance(vectors[inverse[:b]],vectors[inverse[b:2*b]])
    finite=np.isfinite(batch['point_distance']); mask=torch.as_tensor(finite,device=device)
    targets=np.where(finite,batch['point_distance'],options['unreachable_target']).astype(np.float32)
    per_point=F.smooth_l1_loss(predictions,torch.as_tensor(targets,device=device),reduction='none')
    child=vectors[inverse[2*b:2*b+nchild]]; goal=vectors[inverse[2*b+nchild:2*b+nchild+len(tasks)]]
    legal=torch.as_tensor(valid,device=device); scores=torch.zeros(children.shape,device=device)
    costs=edge_costs(corpus,tasks[:,0]);tensor_costs=torch.as_tensor(costs,device=device)
    scores[legal]=tensor_costs[legal]+model.distance(child,goal[:,None].expand(-1,children.shape[1],-1)[legal])
    truth=np.where(np.isfinite(batch['child_distance']),batch['child_distance'],options['unreachable_target'])
    rank=soft_rank_loss(scores,torch.as_tensor(costs+truth,device=device),legal,options['rank_temperature'],
        target_mode=options.get('rank_target_mode','soft_distance'))
    losses=dict(finite_point=per_point[mask].sum()/b,unreachable_point=per_point[~mask].sum()/b,
                ranking=options['rank_weight']*rank)
    if transition_weight:
        parent=model.distance(vectors[inverse[-len(tasks):]],goal)
        losses['transition_difference']=transition_weight*transition_difference_loss(parent,scores-tensor_costs,
            torch.as_tensor(corpus.distance(tasks[:,0],tasks[:,1]),device=device),
            torch.as_tensor(batch['child_distance'],device=device),legal)
    parameters=list(model.parameters()); gradients={}
    for name,loss in losses.items():
        parts=torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True)
        gradients[name]=torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p,g in zip(parameters,parts)]).detach()
    total=sum(gradients.values()); squared=float(total.square().sum())
    metrics={}
    for name,g in gradients.items():
        norm=float(g.norm()); dot=float((g*total).sum())
        metrics[name]=dict(weighted_loss=float(losses[name].detach()),gradient_l2=norm,
            cosine_to_total=dot/(norm*squared**.5) if norm and squared else None,
            projection_on_total=dot/squared if squared else None)
    from itertools import combinations
    result=dict(point_count=b,finite_count=int(finite.sum()),components=metrics,total_gradient_l2=squared**.5,
        component_cosines={a+':'+b:float(torch.nn.functional.cosine_similarity(gradients[a],gradients[b],dim=0))
                           for a,b in combinations(gradients,2)})
    if optimizer_state is not None:
        from .solution_gradient_diagnosis import frozen_adam_direction
        direction=frozen_adam_direction(parameters,total,optimizer_state)
        result['frozen_adam_direction_l2']=float(direction.norm())
        for name,gradient in gradients.items():
            metrics[name]['adam_first_order_loss_change']=float(torch.dot(gradient,direction))
    with torch.no_grad():
        residual=(predictions-torch.as_tensor(targets,device=device)).abs()
        derivative=residual.clamp_max(1)
        result['point_huber_abs_derivative_mean']={name:float(derivative[m].mean()) if m.any() else None
            for name,m in (('finite',mask),('unreachable',~mask))}
        positive=mask & (torch.as_tensor(targets,device=device)>0)
        result['positive_finite_predicted_zero_fraction']=float((predictions[positive]<=1e-6).float().mean()) if positive.any() else None
    return result


def gradient_probe(model,corpus,run,config,checkpoint_step,count,optimizer_state=None):
    # Frozen checkpoint on recorded batches ending at its step. This is not a
    # reconstruction of optimizer-time gradients and never changes weights.
    rows=[]; first=max(1,checkpoint_step-count+1)
    for path in sorted(Path(run).glob('samples/attempt_*/*.npz')):
        with np.load(path) as archive:
            steps=archive['point_step']; selected=np.unique(steps[(steps>=first)&(steps<=checkpoint_step)])
            if not len(selected): continue
            x={key:archive[key] for key in ('pairs','tasks','children','point_distance','child_distance','rank_step')}
        for step in selected:
            point=steps==step; rank=x['rank_step']==step
            batch={key:x[key][point if key in ('pairs','point_distance') else rank]
                   for key in ('pairs','tasks','children','point_distance','child_distance')}
            rows.append(dict(attempt=path.parent.name,batch_step=int(step),
                             **batch_gradient_probe(model,corpus,batch,config,optimizer_state)))
    if len(rows)!=count: raise ValueError(('Expected unique contiguous actual batches',first,checkpoint_step,len(rows)))
    return dict(checkpoint_step=checkpoint_step,actual_batches=rows,
        note='Frozen weights on the specified recorded actual batches; no optimizer step. Components use the original full-batch denominator and rank weight. Optional Adam directions use the supplied frozen moments; their component loss changes are local first-order estimates. Gradient norms are not additive shares; signed projections onto the total sum to one and may be negative. Historical optimizer-time gradients were not recorded.')


def encoder_axes(model,corpus,data,config,cohorts):
    """Observed max-coordinate usage is diagnostic, not an impossibility proof."""
    import torch
    from .relation_evaluate import QCache
    model.eval(); cache=QCache(model,corpus,next(model.parameters()).device)
    rng=np.random.default_rng(config['seed']+219); result={}
    for name in cohorts:
        rows=data['tasks_'+name]
        if len(rows)>config['evaluation']['decision_count']:
            rows=rows[rng.choice(len(rows),config['evaluation']['decision_count'],replace=False)]
        rows=rows[rows[:,0]!=rows[:,1]]
        with torch.no_grad():
            source=cache.q(rows[:,0]).cpu().numpy(); goal=cache.q(rows[:,1]).cpu().numpy()
        difference=source-goal
        if config['model']['metric']=='linf': difference=np.abs(difference)
        elif config['model']['metric']!='directed_max': raise ValueError('Axis probe requires max-coordinate metric')
        counts=np.bincount(difference.argmax(axis=1),minlength=source.shape[1]); weights=counts[counts>0]/counts.sum()
        endpoints=np.concatenate([source,goal]); std=endpoints.std(axis=0)
        result[name]=dict(pairs=len(rows),winning_dimension_counts=counts.tolist(),
            active_winning_dimensions=int((counts>0).sum()),
            effective_winning_dimensions=float(np.exp(-(weights*np.log(weights)).sum())),
            top_four_winner_fraction=float(np.sort(counts)[-4:].sum()/counts.sum()),
            coordinate_standard_deviation_quantiles={str(q):float(np.quantile(std,q)) for q in (0,.5,.9,1)},
            output_activation=model.output_activation,
            fraction_near_sigmoid_boundary=(float(((endpoints<model.cap*1e-4)|(endpoints>model.cap*(1-1e-4))).mean())
                                           if model.output_activation=='sigmoid' else None),
            interpretation='Winning-coordinate counts across these queries do not measure full network capacity or prove a dimension limit. They can reveal sparse use or saturation of the max-distance readout.')
    return result


def local_path_stream_statistics(run):
    """Verify actual path-token identity and co-occurrence from saved batches.

    On recovery, the latest saved attempt for each optimizer step identifies
    its final execution. Older abandoned attempts remain in the raw archive.
    """
    run=Path(run);config=read_config(run/'config.json')
    with np.load(run/'failure_replay_bank.npz') as bank:
        paths,lengths=bank['path_context_index'],bank['path_lengths']
    records=[];batch_attempts=[]
    for attempt,directory in enumerate(sorted((run/'samples').glob('attempt_*'))):
        for file in sorted(directory.glob('*.npz')):
            with np.load(file) as archive:
                step=archive['rank_step'];replay=archive['rank_origin']>0
                ids=archive['rank_path_id'];position=archive['rank_path_step']
                occurrence=archive['rank_path_occurrence'];block=archive['rank_path_block']
                if (ids[~replay]!=-1).any() or (position[~replay]!=-1).any() or (occurrence[~replay]!=-1).any() or (block[~replay]!=-1).any():raise ValueError('Main decision has path annotations')
                p,s=ids[replay],position[replay]
                if (p<0).any() or (p>=len(paths)).any() or (s<0).any() or (s>=lengths[p]).any():raise ValueError('Actual path token outside fixed group')
                if not np.array_equal(archive['rank_replay_index'][replay],paths[p,s]):raise ValueError('Actual path context does not match its step')
                batch_attempts.append(np.column_stack([step,np.full(len(step),attempt)]))
                records.append(np.column_stack([np.full(replay.sum(),attempt),occurrence[replay],p,s,step[replay],block[replay]]))
    if not records:raise ValueError('No actual path samples')
    attempts=np.concatenate(batch_attempts);last=np.full(config['training']['steps']+1,-1,dtype=np.int32)
    if (attempts[:,0]<1).any() or (attempts[:,0]>=len(last)).any():raise ValueError('Actual optimizer step outside configured budget')
    np.maximum.at(last,attempts[:,0],attempts[:,1])
    if (last[1:]<0).any():raise ValueError('Missing final-lineage optimizer batch')
    tokens=np.concatenate(records);tokens=tokens[tokens[:,0]==last[tokens[:,4]]]
    tokens=tokens[np.lexsort((tokens[:,3],tokens[:,1]))]
    starts=np.r_[0,np.flatnonzero(np.diff(tokens[:,1]))+1];counts=np.diff(np.r_[starts,len(tokens)])
    same_occurrence=np.diff(tokens[:,1])==0
    if ((np.diff(tokens[:,3])==0)&same_occurrence).any():raise ValueError('Duplicate path step in final execution')
    path=np.minimum.reduceat(tokens[:,2],starts)
    if not np.array_equal(path,np.maximum.reduceat(tokens[:,2],starts)):raise ValueError('Path occurrence changed identity')
    if not np.array_equal(np.minimum.reduceat(tokens[:,5],starts),np.maximum.reduceat(tokens[:,5],starts)):raise ValueError('Path occurrence crosses sampling blocks')
    complete=counts==lengths[path]
    if (counts>lengths[path]).any():raise ValueError('Too many path tokens')
    same_batch=np.minimum.reduceat(tokens[:,4],starts)==np.maximum.reduceat(tokens[:,4],starts)
    return dict(optimizer_batches=config['training']['steps'],actual_context_tokens=len(tokens),
        unique_dataset_paths=len(np.unique(path)),path_occurrences=len(path),complete_occurrences=int(complete.sum()),
        incomplete_occurrences=int((~complete).sum()),complete_same_batch_occurrences=int((complete&same_batch).sum()),
        same_batch_fraction=float(same_batch[complete].mean()) if complete.any() else None,
        actual_sampling_blocks=len(np.unique(tokens[:,5])),all_context_identities_checked=True,
        attempt_resolution='Latest saved attempt for each optimizer step; abandoned records are preserved but excluded here.',
        scope='Actual loss-input exposure and same-batch path co-occurrence, not proven nonzero parameter gradients or learned navigation.')


def geometry(corpus,data,config,cohorts):
    """Compare exact shortest-path landmark coordinates to the model's metric.

    With every query goal included, d(s,landmark) coordinates give exact
    directed-max (or symmetric L-infinity) distances to that goal. This is an
    existence check for a scene's target domain, not an oracle-free encoder.
    A 128-landmark subset gives only a lower-bound probe when goals exceed it.
    """
    if config['model']['metric'] not in ('linf','directed_max'):
        raise ValueError('Landmark geometry probe is defined for Linf or directed max only')
    budget=config['evaluation'].get('landmarks',config['model']['dimension'])
    canonical=config.get('task')=='sokoban' and budget>=100
    rng=np.random.default_rng(config['seed']+211)
    landmarks={}
    if hasattr(corpus,'scenes'):
        for sid,scene in enumerate(corpus.scenes):
            goals=scene.goals+corpus.offsets[sid]
            landmarks[sid]=goals if len(goals)<=budget else rng.choice(goals,budget,replace=False)
    else:
        landmarks[0]=rng.choice(corpus.size,min(budget,corpus.size),replace=False)
    result={}
    for name in cohorts:
        rows=data['tasks_'+name]
        truth=data['distances_'+name]
        take=np.arange(len(rows))
        if len(take)>config['evaluation']['decision_count']:
            take=rng.choice(take,config['evaluation']['decision_count'],replace=False)
        rows=rows[take]; truth=truth[take]
        pred=np.empty(len(rows),dtype=np.float32)
        candidate_scores=np.full(data['children_'+name][take].shape,np.inf,dtype=np.float32)
        query_in_bank=np.zeros(len(rows),bool)
        scene_ids=corpus.locate(rows[:,0]) if hasattr(corpus,'scenes') else np.zeros(len(rows),int)
        for sid in np.unique(scene_ids):
            ids=np.flatnonzero(scene_ids==sid); bank=landmarks[int(sid)]
            children=data['children_'+name][take[ids]]; valid=children>=0
            states=np.concatenate([rows[ids].ravel(),children[valid]])
            unique,inverse=np.unique(states,return_inverse=True)
            width=100 if canonical else len(bank)
            profiles=np.zeros((len(unique),width),dtype=np.float32)
            for j,g in enumerate(bank):
                d=corpus.distance(unique,np.full(len(unique),g,dtype=np.int64))
                axis=int(corpus.scenes[int(sid)].states[g-corpus.offsets[int(sid)],0]) if canonical else j
                profiles[:,axis]=np.where(np.isfinite(d),d,config['training']['unreachable_target'])
            b=len(ids); parent=profiles[inverse[:2*b]].reshape(b,2,-1)
            difference=parent[:,0]-parent[:,1]
            pred[ids]=(np.maximum(difference.max(axis=1),0) if config['model']['metric']=='directed_max'
                       else np.abs(difference).max(axis=1))
            child=profiles[inverse[2*b:]]
            goals=np.broadcast_to(parent[:,1,None],(*children.shape,width))[valid]
            difference=child-goals
            scores=np.full(children.shape,np.inf,dtype=np.float32)
            scores[valid]=(np.maximum(difference.max(axis=1),0) if config['model']['metric']=='directed_max'
                           else np.abs(difference).max(axis=1))
            candidate_scores[ids]=scores
            query_in_bank[ids]=np.isin(rows[ids,1],bank)
        finite=np.isfinite(truth); decision=finite & (truth>0)
        chosen=candidate_scores.argmin(axis=1)
        optimal=data['optimal_'+name][take]
        result[name]=dict(count=len(rows),finite_count=int(finite.sum()),
            finite_mae=float(np.abs(pred[finite]-truth[finite]).mean()),
            finite_exact_fraction=float((np.abs(pred[finite]-truth[finite])<1e-5).mean()),
            query_goal_in_landmarks=int(query_in_bank.sum()),
            shortest_action_rate=float(optimal[np.flatnonzero(decision),chosen[decision]].mean()) if decision.any() else None,
            dimensions_per_scene={str(sid):100 if canonical else len(landmarks[int(sid)]) for sid in np.unique(scene_ids)},
            coordinate_assignment='Common100-cell player-position axes across every layout' if canonical else 'Per-scene landmark order',
            interpretation=('Oracle profiles only. In Sokoban a complete success goal is uniquely determined within a layout by its player cell, so100 globally shared axes suffice for the capped labels, without a query-goal-conditioned state vector. Padding to128 and a common coordinate shift fit the open Sigmoid output range. This does not establish that the fixed-width MLP or CNN can compute or learn those profiles, nor cover arbitrary intermediate goals or true infinity.' if canonical else
                'Oracle distance profiles only. Exact fit with all query goals in the bank establishes within-scene representability; it does not establish that the shared MLP learned or can generalize this map. Subset error is not an impossibility proof.'))
    return result


def training_start_queries(corpus,data,mode='prepared'):
    """Select diagnostic starts without admitting held layouts/goals/closures."""
    if mode=='prepared':return data['tasks_train'],data['distances_train']
    if mode!='original_starts':raise ValueError('Unknown training diagnostic source mode')
    from .relation_data import training_decision_mask
    groups=[]
    for sid,scene in enumerate(corpus.scenes):
        if scene.metadata['split']!='train':continue
        offset=corpus.offsets[sid];goals=scene.goals[:scene.metadata['training_goals']]+offset
        groups.append(np.column_stack([np.full(len(goals),int(scene.metadata['original_state'])+offset),goals]))
    if not groups:raise ValueError('No training scenes for original-start diagnosis')
    rows=np.concatenate(groups);rows=rows[training_decision_mask(corpus,data,rows)]
    if not len(rows):raise ValueError('No permitted positive original-start training query')
    return rows,corpus.distance(rows[:,0],rows[:,1])


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--cohorts',nargs='+',default=['validation'])
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--stream-statistics',action='store_true')
    parser.add_argument('--gradient-batches',type=int,default=0)
    parser.add_argument('--linf-witness-count',type=int,default=0)
    parser.add_argument('--near-endpoint-count',type=int,default=0)
    parser.add_argument('--policy-boundary-count',type=int,default=0)
    parser.add_argument('--isometry-count',type=int,default=0)
    parser.add_argument('--vehicle-encoding-check',action='store_true')
    parser.add_argument('--training-failures-config',type=Path)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args(); config=read_config(args.config)
    if args.out.exists(): raise FileExistsError('Keep previous diagnostics; choose a new output')
    corpus,data,_=load(config,args.run/'data')
    if args.training_failures_config:
        if config['task'] not in ('sokoban','rush_hour') or not args.checkpoint: raise ValueError('Physical board checkpoint required')
        import torch
        from grounded_llm.core.qmap.model import StateEncoder
        from .relation_data import training_decision_mask
        from .relation_evaluate import QCache,planning_ids,rollout,distance_strata
        options=read_config(args.training_failures_config)
        torch.set_num_threads(config['training']['cpu_threads'])
        saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        if saved['config']!=config: raise ValueError('Training failure checkpoint configuration mismatch')
        step,source_commit=saved['step'],saved['source_commit']
        model=StateEncoder(input_dim=corpus.input_dim,**config['model'])
        model.load_state_dict(saved['model']); model.to(args.device); model.requires_grad_(False); model.eval()
        del saved
        rows,truth=training_start_queries(corpus,data,options.get('source_mode','prepared'))
        selected=planning_ids(corpus,rows,truth,options['query_count'],
            np.random.default_rng(config['seed']+options['query_seed_offset']),options['planning_distance_bins'])
        rows=rows[selected]
        if not training_decision_mask(corpus,data,rows).all(): raise ValueError('Protected starting relation')
        records=[]; cache=QCache(model,corpus,args.device)
        metrics=rollout(corpus,cache,rows,options['maximum_steps'],'q',edge_records=records)
        boundaries,edges=policy_boundaries(records)
        if options.get('local_paths'):
            summary,bank=training_local_paths(corpus,data,edges,**options['local_paths'])
        else:
            summary,bank=training_failure_bank(corpus,data,edges,
                continuation_seeds_per_layout=options['continuation_seeds_per_layout'],maximum_steps=options['maximum_steps'])
        args.out.parent.mkdir(parents=True,exist_ok=True)
        archives={}
        for suffix,packed in [('edges',dict(queries=rows,**edges)),('bank',bank)]:
            target=args.out.with_suffix(f'.{suffix}.npz')
            if target.exists(): raise FileExistsError(target)
            temporary=target.with_suffix('.tmp')
            with temporary.open('wb') as stream: np.savez_compressed(stream,**packed)
            temporary.replace(target); archives[suffix]=str(target)
        atomic_json(args.out,dict(checkpoint=str(args.checkpoint),checkpoint_step=step,training_source_commit=source_commit,
            diagnostic_config=str(args.training_failures_config),options=options,archives=archives,
            planning=metrics,boundaries=boundaries,mining=summary,
            query_distance_counts={name:int(mask.sum()) for name,mask in distance_strata(truth[selected])},
            bank_distance_counts={name:int(mask.sum()) for name,mask in distance_strata(bank['distances'])},
            query_layouts=len(np.unique(corpus.locate(rows[:,0]))),
            bank_layouts=len(np.unique(corpus.locate(bank['tasks'][:,0])))))
        print(json.dumps(dict(training_only_diagnosis=str(args.out),completion=metrics['success_rate'],mining=summary)),flush=True)
        return
    if args.vehicle_encoding_check:
        if config['task']!='rush_hour' or config.get('input_encoding','identity')!='identity': raise ValueError('Use the original raw-identity Rush corpus')
        atomic_json(args.out,vehicle_encoding_check(corpus,config['seed'])); return
    if args.isometry_count:
        if args.isometry_count<1 or not args.checkpoint: raise ValueError('Positive query count and checkpoint required')
        if any('validation' not in name for name in args.cohorts): raise ValueError('Isometry diagnosis uses validation cohorts only')
        if config['task']=='rush_hour' and config.get('input_encoding','identity')!='identity':
            raise ValueError('Channel-permutation probe applies to raw identity-channel encoders only')
        import torch
        from grounded_llm.core.qmap.model import StateEncoder
        torch.set_num_threads(config['training']['cpu_threads'])
        saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        if saved['config']!=config: raise ValueError('Isometry checkpoint configuration mismatch')
        model=StateEncoder(input_dim=corpus.input_dim,**config['model']); model.load_state_dict(saved['model']); model.requires_grad_(False); model.eval()
        result,archive=isometry_probe(model,corpus,data,config,args.cohorts,args.isometry_count)
        target=args.out.with_suffix('.queries.npz'); temporary=target.with_suffix('.tmp'); target.parent.mkdir(parents=True,exist_ok=True)
        with temporary.open('wb') as stream: np.savez_compressed(stream,**archive)
        temporary.replace(target)
        atomic_json(args.out,dict(checkpoint_step=saved['step'],training_source_commit=saved['source_commit'],queries_archive=str(target),**result)); return
    if args.policy_boundary_count:
        if args.policy_boundary_count<1 or not args.checkpoint: raise ValueError('Positive query count and checkpoint required')
        if any('validation' not in name for name in args.cohorts): raise ValueError('Policy diagnosis uses validation cohorts only')
        import torch
        from grounded_llm.core.qmap.model import StateEncoder
        from .relation_evaluate import QCache,planning_ids,rollout
        torch.set_num_threads(config['training']['cpu_threads'])
        saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        if saved['config']!=config: raise ValueError('Policy diagnostic checkpoint configuration mismatch')
        model=StateEncoder(input_dim=corpus.input_dim,**config['model']); model.load_state_dict(saved['model']); model.requires_grad_(False); model.eval()
        cache=QCache(model,corpus,'cpu'); groups={}; archive={}
        for name in args.cohorts:
            rows=data['tasks_'+name]; truth=corpus.distance(rows[:,0],rows[:,1])
            rows=rows[planning_ids(corpus,rows,truth,args.policy_boundary_count,np.random.default_rng(config['seed']+len(name)))]
            records=[]; metrics=rollout(corpus,cache,rows,config['evaluation']['horizon'],'q',edge_records=records)
            summary,edges=policy_boundaries(records)
            groups[name]=dict(planning=metrics,boundaries=summary)
            archive['queries_'+name]=rows
            archive.update({key+'_'+name:value for key,value in edges.items()})
        target=args.out.with_suffix('.edges.npz'); temporary=target.with_suffix('.tmp'); target.parent.mkdir(parents=True,exist_ok=True)
        with temporary.open('wb') as stream: np.savez_compressed(stream,**archive)
        temporary.replace(target)
        atomic_json(args.out,dict(checkpoint_step=saved['step'],training_source_commit=saved['source_commit'],
            planning_protocol='unique_ordered_state_goal_pairs_v2',edges_archive=str(target),cohorts=groups)); return
    if args.near_endpoint_count:
        if config['task']!='token_swapping' or not args.checkpoint: raise ValueError('Token checkpoint required for near endpoint diagnosis')
        import torch
        from grounded_llm.core.qmap.model import StateEncoder
        from .relation_data import materialize
        from .relation_evaluate import evaluate
        torch.set_num_threads(config['training']['cpu_threads'])
        saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        if saved['config']!=config: raise ValueError('Near endpoint checkpoint configuration mismatch')
        partition=np.load(args.run/'data'/'endpoint_partition.npy')
        groups=near_endpoint_cases(corpus,partition,config['seed'],args.near_endpoint_count)
        diagnostic={key+'_'+name:value for name,rows in groups.items() for key,value in materialize(corpus,rows).items()}
        queries=args.out.with_suffix('.queries.npz'); temporary=queries.with_suffix('.tmp')
        queries.parent.mkdir(parents=True,exist_ok=True)
        with temporary.open('wb') as stream:
            np.savez_compressed(stream,**diagnostic,**{'endpoint_folds_'+name:partition[rows] for name,rows in groups.items()})
        temporary.replace(queries)
        model=StateEncoder(input_dim=corpus.input_dim,**config['model']); model.load_state_dict(saved['model']); model.requires_grad_(False)
        metrics=evaluate(model,corpus,diagnostic,config,cohorts=list(groups),exposure=saved['exposure'])
        atomic_json(args.out,dict(checkpoint_step=saved['step'],training_source_commit=saved['source_commit'],seed=config['seed']+1009,
            queries_archive=str(queries),
            condition='Validation-only near endpoints: exact distances1-5 with equal quotas; same deterministic cases for every model. At least one endpoint is validation fold, none is test fold. Full legal successors remain available, as in the original endpoint cohorts. Not a replacement acceptance set or training supervision.',
            cases={name:dict(count=len(rows),unique_pairs=len(np.unique(rows,axis=0)),
                by_true_distance={str(d):int((diagnostic['distances_'+name]==d).sum()) for d in range(1,6)}) for name,rows in groups.items()},
            metrics=metrics)); return
    if args.linf_witness_count:
        atomic_json(args.out,linf_witness(corpus,config,args.linf_witness_count)); return
    if args.stream_statistics:
        atomic_json(args.out,stream_statistics(corpus,data,args.run,args.out)); return
    if args.gradient_batches:
        if not args.checkpoint or args.gradient_batches<1: raise ValueError('Positive batch count and checkpoint required')
        import torch
        from grounded_llm.core.qmap.model import StateEncoder
        torch.set_num_threads(config['training']['cpu_threads'])
        saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        if saved['config']!=config: raise ValueError('Gradient probe checkpoint configuration mismatch')
        model=StateEncoder(input_dim=corpus.input_dim,**config['model']); model.load_state_dict(saved['model'])
        atomic_json(args.out,gradient_probe(model,corpus,args.run,config,saved['step'],args.gradient_batches)); return
    result=dict(teacher_only=True,used_by_encoder_or_planner=False,geometry=geometry(corpus,data,config,args.cohorts))
    if args.checkpoint:
        import torch
        from grounded_llm.core.qmap.model import StateEncoder
        saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        if saved['config']!=config: raise ValueError('Diagnostic checkpoint configuration mismatch')
        torch.set_num_threads(config['training']['cpu_threads'])
        model=StateEncoder(input_dim=corpus.input_dim,**config['model']); model.load_state_dict(saved['model'])
        model.requires_grad_(False)
        result.update(checkpoint_step=saved['step'],encoder_axes=encoder_axes(model,corpus,data,config,args.cohorts))
    atomic_json(args.out,result)


if __name__=='__main__': main()
