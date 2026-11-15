"""Independent training lanes and latest-first four-GPU evaluation workers."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from .metrics import summarize
from .contract import steps_per_epoch,checkpoint_steps,cohort_size,evaluation_modes,checkpoint_priority


def training_dependencies_ready(root, config, baseline):
    for dependency in config['execution'].get('training_dependencies', {}).get(baseline, []):
        if dependency not in config['baselines'] or dependency == baseline:
            raise ValueError(f'Invalid training dependency for {baseline}: {dependency}')
        path = Path(root) / 'training' / dependency / 'finished.json'
        if not path.exists():
            return False
        if json.loads(path.read_text()).get('status') not in ('completed', 'stopped'):
            return False
    return True


def next_training_job(root, config, pending, active, free_gpu):
    lanes = config['execution']['gpu_pairs']
    busy = {gpu for lane in active for gpu in lanes[int(lane)]}
    for baseline in pending:
        if not training_dependencies_ready(root, config, baseline):
            continue
        width = dict(config['training'], **config['baselines'][baseline].get('training', {}))['world_size']
        for lane, pair in enumerate(lanes):
            if lane in active or len(pair) != width or busy.intersection(pair):
                continue
            if all(free_gpu(gpu) for gpu in pair):
                return lane, pair, baseline
    return None


def evaluation_jobs(root,config,records=None):
    jobs=[]
    if records is None:
        records=[json.loads(marker.read_text()) for marker in Path(root).glob('models/B*/checkpoint-*/evaluation_ready.json')]
    for meta in records:
        base=meta['baseline'];step=meta['step']
        if base in config.get('execution',{}).get('retired_baselines',[]):continue
        only_steps=config.get('evaluation',{}).get('only_steps')
        if only_steps is not None and step not in only_steps:continue
        checkpoint=Path(root)/'models'/base/f'checkpoint-{step}'
        modes=evaluation_modes(config,base)
        for mode in modes:
            total=cohort_size(config,mode)
            for start in range(0,total,config['evaluation']['shard_tasks']):
                stop=min(start+config['evaluation']['shard_tasks'],total);out=Path(root)/'evaluation'/base/f'checkpoint-{step}'/f'{mode}_{start:04d}_{stop:04d}'
                if not (out/'summary.json').exists():jobs.append((step,meta['epoch'],base,mode,start,stop,checkpoint,out))
    return sorted(jobs,key=lambda j:(checkpoint_priority(j[0],config),
        {'RO':0,'RO_MAP_OFF':1,'TF':2,'probe':3}[j[3]],j[2],j[4]))

def collect(root,config):
    for base in config['baselines']:
        curve=[]
        for checkpoint in sorted((Path(root)/'evaluation'/base).glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1])):
            modes=evaluation_modes(config,base)
            all_metrics={};by_task={};by_cohort={};by_subclass={};valid=True
            for mode in modes:
                cases=[];total=cohort_size(config,mode)
                for start in range(0,total,config['evaluation']['shard_tasks']):
                    stop=min(start+config['evaluation']['shard_tasks'],total);path=checkpoint/f'{mode}_{start:04d}_{stop:04d}'
                    if not (path/'summary.json').exists():valid=False;break
                    cases.extend(json.loads(line) for line in (path/'cases.jsonl').read_text().splitlines())
                if not valid:break
                if len(cases)!=total or len({c['trajectory_id'] for c in cases})!=total:raise ValueError('Evaluation missing/duplicate IDs')
                all_metrics[mode]=summarize(cases)
                if config.get('task')=='multitask':
                    for task in config['data']['tasks']:
                        by_task.setdefault(task,{})[mode]=summarize([c for c in cases if c['task']==task])
                    for cohort in sorted({c['cohort'] for c in cases if 'cohort' in c}):
                        for task in config['data']['tasks']:
                            selected=[c for c in cases if c.get('cohort')==cohort and c['task']==task]
                            if selected:
                                by_cohort.setdefault(cohort,{}).setdefault(task,{})[mode]=summarize(selected)
                    subclasses=sorted({(c.get('cohort','id'),c['task'],c['variant']) for c in cases if 'variant' in c})
                    for cohort,task,variant in subclasses:
                        selected=[c for c in cases if (c.get('cohort','id'),c['task'],c.get('variant'))==(cohort,task,variant)]
                        by_subclass.setdefault(cohort,{}).setdefault(task,{}).setdefault(variant,{})[mode]=summarize(selected)
            if valid:
                step=int(checkpoint.name.split('-')[-1]);row=dict(step=step,epoch=step/steps_per_epoch(config),metrics=all_metrics)
                if by_task:row['by_task']=by_task
                if by_cohort:row['by_cohort']=by_cohort
                if by_subclass:row['by_subclass']=by_subclass
                atomic_json(checkpoint/'summary.json',row);curve.append(row)
        if curve:
            destination=Path(root)/'results'/base
            atomic_json(destination/'curve.json',curve)
            report_modes=[mode for mode in ('TF','RO','RO_MAP_OFF') if mode in evaluation_modes(config,base)]
            rollout_mode='RO' if 'RO' in report_modes else 'RO_MAP_OFF'
            mode_label='／'.join(report_modes)
            columns=['到达目标','保持可达 '+mode_label]
            names=['safe']
            if config['baselines'][base]['real_map']:
                columns+=[name+' '+mode_label for name in ['地图最优','位置 NDCG@1','位置 NDCG@10','距离 NDCG@1','距离 NDCG@10']]
                names+=['map_optimal','ndcg_inverse_rank_at_1','ndcg_inverse_rank_at_10','ndcg_minmax_distance_at_1','ndcg_minmax_distance_at_10']
            else:columns+=['单步最优率 '+mode_label];names+=['optimal']
            lines=[f'# {base} 半轮评测','', '| epoch | '+' | '.join(columns)+' |','|---|'+'---|'*len(columns)]
            lookup={r['step']:r for r in curve}
            def percent(x):return '—' if x is None else f'{100*x:.2f}%'
            tasks=cohort_size(config,'RO')
            for step in checkpoint_steps(config):
                row=lookup.get(step)
                if row:
                    metrics=row['metrics'];cells=[f"{metrics[rollout_mode]['arrival']}/{tasks}（{percent(metrics[rollout_mode]['arrival']/tasks)}）"]
                    for name in names:cells.append('／'.join(percent(metrics[mode][name]['value']) for mode in report_modes))
                else:cells=['—']*len(columns)
                lines.append(f'| {step/steps_per_epoch(config):g} | '+' | '.join(cells)+' |')
            (destination/'report.md').write_text('\n'.join(lines)+'\n')
            if any('by_cohort' in row for row in curve):
                lines=['# 原验证与类别内小 OOD（分别报告）','',
                       '| step | 题集 | 任务 | 到达目标 | 到达且正确停止 |',
                       '|---|---|---|---|---|']
                for row in curve:
                    for cohort,tasks_by_cohort in row.get('by_cohort',{}).items():
                        for task,metrics in tasks_by_cohort.items():
                            metric=metrics[rollout_mode];count=metric['tasks']
                            lines.append(f"| {row['step']} | {cohort} | {task} | {metric['arrival']}/{count} | {metric['arrival_and_stop']}/{count} |")
                (destination/'cohort_report.md').write_text('\n'.join(lines)+'\n')
            if any('by_subclass' in row for row in curve):
                lines=['# 各小类评测','',
                    '| step | 题组 | 大类 | 小类 | 题数 | 完成率RO | 正确停止率RO | 最优动作率TF／RO |',
                    '|---|---|---|---|---:|---:|---:|---|']
                for row in curve:
                    for cohort,tasks in row.get('by_subclass',{}).items():
                        for task,variants in tasks.items():
                            for variant,metrics in variants.items():
                                ro=metrics[rollout_mode];count=ro['tasks']
                                optimal='／'.join(percent(metrics[m]['optimal']['value']) for m in report_modes)
                                lines.append(f"| {row['step']} | {cohort} | {task} | {variant} | {count} | {percent(ro['arrival']/count)} | {percent(ro['arrival_and_stop']/count)} | {optimal} |")
                (destination/'subclass_report.md').write_text('\n'.join(lines)+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('role',choices=['train','evaluate'])
    for name in ('config','root','data','model-path'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--q-checkpoint',type=Path)
    p.add_argument('--node-id',default='local')
    p.add_argument('--gpus',help='Node-specific evaluation GPUs; does not alter the study config')
    p.add_argument('--workers-per-gpu',type=int,default=1,
                   help='Independent shard workers on each assigned GPU')
    p.add_argument('--worker-memory-gib',type=float,
                   help='Required free memory before admitting a worker; required for concurrency')
    p.add_argument('--poll-seconds',type=float,help='Runtime dispatcher polling interval')
    p.add_argument('--coordination-profile',type=Path,help='Ignored runtime SSH profile for the common shard authority')
    p.add_argument('--resume-workers',action='store_true')
    p.add_argument('--training-queue',type=Path,help='Use only released training GPUs, after pending training jobs are assigned')
    p.add_argument('--after-training',type=Path,help='Wait for this training finished.json to report completed before evaluating')
    p.add_argument('--after-evaluation',type=Path,nargs='+',help='Wait for complete checkpoint summaries before evaluating')
    a=p.parse_args();cfg=read_config(a.config);a.root.mkdir(parents=True,exist_ok=True)
    if a.role=='evaluate':
        from .evaluation_queue import run
        return run(a,cfg)
    active={};failed=[]
    def free_gpu(gpu):
        used=subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        return int(used.strip())<1000
    if a.role=='train':pending=list(cfg['execution']['initial_baselines'])+list(cfg['execution']['pending_baselines'])
    if a.role=='train' and a.resume_workers:
        from .evaluation_queue import ExistingWorker
        status=a.root/'training_queue.json'
        previous=json.loads(status.read_text()) if status.exists() else {}
        pending=[base for base in pending if not (a.root/'training'/base/'finished.json').exists()]
        for lane,record in previous.get('active',{}).items():
            base=record['baseline'];pid=record['pid'];out=a.root/'training'/base
            path=Path(f'/proc/{pid}/cmdline')
            argv=path.read_bytes().decode().split('\0') if path.exists() else []
            if 'torch.distributed.run' not in argv or '--out' not in argv or argv[argv.index('--out')+1]!=str(out):continue
            if base not in pending:raise RuntimeError('Unexpected live training lane; wait for requested stop')
            if record['gpus']!=cfg['execution']['gpu_pairs'][int(lane)]:raise RuntimeError('Live training GPU assignment changed')
            active[int(lane)]=(ExistingWorker(pid,out,completion_marker='finished.json'),base,None)
            pending.remove(base)
    while True:
        for lane,item in list(active.items()):
            process,job,handle=item
            code=process.poll()
            if code is None:continue
            if handle:handle.close()
            del active[lane]
            if code:failed.append(dict(job=str(job),code=code))
        if a.role=='train':
            if not (a.data/'ready.json').exists():
                atomic_json(a.root/'training_queue.json',dict(status='waiting_for_common_data',
                    active={str(k):dict(pid=v[0].pid,baseline=v[1],gpus=cfg['execution']['gpu_pairs'][k]) for k,v in active.items()},
                    pending=pending,failed=failed));time.sleep(30);continue
            for _ in cfg['execution']['gpu_pairs']:
                selected=next_training_job(a.root,cfg,pending,active,free_gpu)
                if selected is None:break
                lane,pair,base=selected
                pending.remove(base);out=a.root/'training'/base;out.mkdir(parents=True,exist_ok=True)
                log=(out/'launcher.log').open('a')
                command=[sys.executable,'-u','-m','torch.distributed.run','--standalone',f"--nproc-per-node={len(pair)}",'-m','experiments.map_sft_baselines.src.train','--config',str(a.config),'--data',str(a.data),'--model-path',str(a.model_path),'--out',str(out),'--baseline',base]
                if cfg['execution'].get('resume_existing'):
                    checkpoints=sorted((p for p in out.glob('checkpoint-*') if all((p/name).exists() for name in ('resume.pt','state.json','evaluation_ready.json','rng_0.pt'))),key=lambda p:int(p.name[11:]))
                    if checkpoints:
                        checkpoint=checkpoints[-1];command+=['--resume',str(checkpoint)]
                        saved=json.loads((checkpoint/'state.json').read_text())['config']
                        old=dict(saved['training'],**saved['baselines'][base].get('training',{}))
                        if old['world_size']!=len(pair):
                            if not cfg['execution'].get('allow_frozen_topology_change'):raise ValueError('Topology change requires explicit execution configuration')
                            command.append('--allow-topology-change')
                proc=subprocess.Popen(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(map(str,pair))),stdout=log,stderr=subprocess.STDOUT)
                active[lane]=(proc,base,log)
            atomic_json(a.root/'training_queue.json',dict(status='running' if active else ('waiting_for_resources_or_dependencies' if pending else 'finished'),active={str(k):dict(pid=v[0].pid,baseline=v[1],gpus=cfg['execution']['gpu_pairs'][k]) for k,v in active.items()},pending=pending,failed=failed))
            if not active and not pending:break
        time.sleep(cfg['execution']['poll_seconds'])

if __name__=='__main__':main()
