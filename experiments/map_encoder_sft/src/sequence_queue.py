"""Prepare, verify, train eight matched conditions and bridge results back."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import time
from paramiko import SSHException

from grounded_llm.core.config import read_config
from grounded_llm.core.files import atomic_json
from experiments.llm_task_sft.src.bridge import connect,execute

v=json.loads(Path(sys.argv[1]).read_text());root=Path(v['root']);code=Path(v['code']);base=Path(v['base'])
python=str(base/'.venv/bin/python');module='experiments.map_encoder_sft.src.sequence_ranking'
env=dict(os.environ,PYTHONPATH=str(code),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1')
conditions={name:dict(info,status='queued') for name,info in v['conditions'].items()}
phase='waiting_for_pilot';published={};returned={};evaluators=[];initial_hash=None
pilot=root/v.get('pilot_directory','pilot')


def status(**extra):atomic_json(root/'runtime.json',dict(phase=phase,observed=time.time(),source_commit=v['commit'],data=v['data'],conditions=conditions,published=list(published),returned=list(returned),**extra))


def load(path):return json.loads(path.read_text()) if path.is_file() else None


class ExistingTraining:
    """Observe an existing trainer without restarting or signalling it."""
    def __init__(self, pid, output):
        self.pid=pid;self.output=output;self.returncode=None
        proc=Path('/proc',str(pid),'cmdline')
        if proc.exists():
            command=proc.read_bytes().decode().split('\0')
            assert module in command and str(output) in command

    def poll(self):
        proc=Path('/proc',str(self.pid),'cmdline')
        if proc.exists() and proc.read_bytes():return None
        finished=load(self.output/'finished.json') or {}
        self.returncode=0 if finished.get('status')=='completed' else 1
        return self.returncode


def spawn(args,log,gpus):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as f:
        return subprocess.Popen([python,'-u',*map(str,args)],cwd=code,env=dict(env,CUDA_VISIBLE_DEVICES=','.join(map(str,gpus))),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)


def free_pairs():
    query=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
    active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    busy={s.split(',')[0].strip() for s in active.splitlines()}
    devices={int(i):(u.strip(),int(m)) for i,u,m in (s.split(',') for s in query.splitlines())}
    return [pair for pair in v['gpu_pairs'] if all(devices[i][0] not in busy and devices[i][1]<200 for i in pair)]


def train_args(name,data,out,smoke=False):
    result=['-m','torch.distributed.run','--standalone','--nproc-per-node=2','-m',module,'train','--config',v['config'],
            '--data',data,'--initialize-from',conditions[name]['first_stage'],'--model-path',v['model'],'--out',out]
    if smoke:result+=['--smoke-steps','20']
    elif (out/'config.json').exists():
        candidates=[p for p in out.glob('checkpoint-*') if all((p/n).is_file() for n in ['resume.pt','weights.pt','state.json','rng_0.pt','rng_1.pt','evaluation_ready.json'])]
        if not candidates:raise RuntimeError(f'{name} has existing output without a complete recovery checkpoint')
        checkpoint=max(candidates,key=lambda p:int(p.name.split('-')[-1]))
        assert load(out/'finished.json')['status']=='stopped'
        (out/'stop_after_checkpoint').unlink(missing_ok=True)
        result+=['--resume',checkpoint,'--micro-batch',str(v.get('micro_batch',8))]
    return result


def bridge():
    secrets=json.loads((root/'bridge_credentials.json').read_text())
    return connect(v['bridge_profile'],secrets)


def upload(files,source,destination):
    files.put(str(source),destination+'.part');files.posix_rename(destination+'.part',destination)


def main():
    global phase,initial_hash,published,returned
    assert subprocess.check_output(['hostname'],text=True).strip()=='nv-h100-028'
    if v.get('resume_existing'):
        published=load(root/'published_jobs.json') or {};returned=load(root/'returned_jobs.json') or {}
    jobs={}
    while not Path(v['pilot_data'],'ready.json').exists():
        status();time.sleep(15)
    phase='preflighting';status()
    if v.get('reuse_preflight'):
        expected=read_config(v['config']);pilot_sha=load(Path(v['pilot_data'])/'ready.json')['dataset_sha256']
        for name,c in conditions.items():
            out=pilot/name/'alignment';check=load(pilot/name/'stress.json');saved=load(out/'config.json');init=load(out/'initialization.json')
            assert load(out/'finished.json')==dict(status='smoke_completed',step=20)
            assert check['candidates']==664 and check['micro_batch']==expected['training']['micro_batch'] and check['encoder_matches_first_stage']
            assert saved['seed']==expected['seed'] and saved['maximum_sequence_tokens']==expected['maximum_sequence_tokens']
            assert saved['data']['sequence_dataset_sha256']==pilot_sha
            assert saved['baselines']['alignment']['initialize_from']==c['first_stage']
            for key in ['world_size','micro_batch','gradient_accumulation_steps','global_batch']:
                assert saved['training'][key]==expected['training'][key]
            assert init['encoder_frozen'] and all('.map_attention.' in n for n in init['trainable_names'])
            if initial_hash is None:initial_hash=init['trainable_sha256']
            assert init['trainable_sha256']==initial_hash
            c['status']='preflight_passed'
    while any(c['status']!='preflight_passed' for c in conditions.values()):
        for name,(process,stage) in list(jobs.items()):
            rc=process.poll()
            if rc is None:continue
            if rc:raise RuntimeError(f'{name} preflight {stage} failed, see logs')
            c=conditions[name]
            if stage=='stress':
                check=load(pilot/name/'stress.json');assert check['candidates']==664 and check['encoder_matches_first_stage'] and check['micro_batch']==v.get('micro_batch',8)
                assert check.get('supervise_separators')==read_config(v['config'])['relations']['supervise_separators']
                out=pilot/name/'alignment'
                process=spawn(train_args(name,v['pilot_data'],out,True),pilot/name/'train.log',c['gpus'])
                jobs[name]=process,'train';c.update(status='preflight_training',pid=process.pid)
            else:
                out=pilot/name/'alignment';assert load(out/'finished.json')==dict(status='smoke_completed',step=20)
                check=load(out/'initialization.json');assert check['encoder_frozen'] and all('.map_attention.' in n for n in check['trainable_names'])
                if initial_hash is None:initial_hash=check['trainable_sha256']
                assert check['trainable_sha256']==initial_hash
                c.update(status='preflight_passed');del jobs[name]
        for pair in free_pairs():
            if any(c.get('gpus')==pair and name in jobs for name,c in conditions.items()):continue
            pending=next((name for name,c in conditions.items() if c['status']=='queued'),None)
            if pending is None:break
            c=conditions[pending];c['gpus']=pair
            stress=['-m',module,'stress','--config',v['config'],'--data',v['pilot_data'],'--initialize-from',c['first_stage'],'--model-path',v['model'],'--out',pilot/pending/'stress.json']
            process=spawn(stress,pilot/pending/'stress.log',pair[:1]);jobs[pending]=process,'stress';c.update(status='preflight_stress',pid=process.pid)
        status(initial_trainable_sha256=initial_hash);time.sleep(10)
    atomic_json(root/'preflight_passed.json',dict(initial_trainable_sha256=initial_hash,conditions=list(conditions)))
    phase='waiting_for_full_data';status()
    while not Path(v['data'],'ready.json').exists():status();time.sleep(20)
    ready=load(Path(v['data'])/'ready.json');assert ready['train_steps']==3453273 and not ready['pilot']
    total=ready['padded_train_steps']//16;targets=[(total*k+3)//4 for k in [1,2,3]]+[total]
    recipe=read_config(v['config'])['training']
    evaluation_recipe=read_config(v['config'])['evaluation'];probe_step=evaluation_recipe.get('format_probe_step')
    publish_steps=([probe_step] if probe_step else [])+targets
    atomic_json(root/'protocol.json',dict(data_sha256=ready['dataset_sha256'],real_steps=ready['train_steps'],padded_steps=ready['padded_train_steps'],epochs=1,global_batch=recipe['global_batch'],micro_batch=recipe['micro_batch'],gradient_accumulation_steps=recipe['gradient_accumulation_steps'],checkpoint_steps=targets,initial_trainable_sha256=initial_hash))
    phase='exporting_evaluation_data';status()
    evaluation=Path(v['evaluation_source'])
    if not (evaluation/'ready.json').exists():
        p=spawn(['-m',module,'export','--data',v['data'],'--out',evaluation],root/'export.log',[])
        if p.wait():raise RuntimeError('Evaluation export failed')
    else:assert load(evaluation/'ready.json')['training_dataset_sha256']==ready['dataset_sha256']
    archive=Path(v['data']).parent/'sequence_eval_data.tar'
    with tarfile.open(archive,'w') as tar:
        for path in evaluation.iterdir():tar.add(path,arcname=path.name)
    jump,target=bridge()
    try:
        remote=v['evaluation_root'];execute(target,'mkdir -p '+shlex.quote(remote))
        if v.get('reuse_evaluation_data'):
            command="from pathlib import Path;import json;root=Path("+repr(remote)+");source=Path("+repr(v['reuse_evaluation_data'])+");assert json.loads((source/'ready.json').read_text())['training_dataset_sha256']=="+repr(ready['dataset_sha256'])+";(root/'data').symlink_to(source,target_is_directory=True)"
            execute(target,'python3 -c '+shlex.quote(command))
        elif v.get('resume_existing'):
            execute(target,'python3 -c '+shlex.quote("from pathlib import Path;import json;root=Path("+repr(remote)+");assert json.loads((root/'data/ready.json').read_text())['training_dataset_sha256']=="+repr(ready['dataset_sha256'])))
        else:
            with target.open_sftp() as files:upload(files,archive,remote+'/data.tar')
            digest=hashlib.sha256(archive.read_bytes()).hexdigest()
            execute(target,'python3 -c '+shlex.quote("from pathlib import Path;import tarfile,hashlib;root=Path("+repr(remote)+");assert hashlib.sha256((root/'data.tar').read_bytes()).hexdigest()=="+repr(digest)+";(root/'data').mkdir(exist_ok=False);tarfile.open(root/'data.tar').extractall(root/'data');(root/'data.tar').unlink()"))
        worker_source=json.loads((root/'evaluation_source.json').read_text())
        with target.open_sftp() as files:
            with files.open(remote+'/source.json','w') as stream:stream.write(json.dumps(worker_source))
        command="from pathlib import Path;import subprocess,os,json;r=Path("+repr(remote)+");v=json.loads((r/'source.json').read_text());[(r/n).mkdir(exist_ok=True) for n in ['queue','running','done','results','logs','weights']];pids=[]\nfor gpu in [1,2,3,4]:\n f=(r/('worker-'+str(gpu)+'.log')).open('a');p=subprocess.Popen([v['python'],str(r/'worker.py'),str(r),str(gpu)],cwd=v['code'],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);pids.append(p.pid)\n(r/'worker_pids.json').write_text(json.dumps(pids))"
        if v.get('resume_existing'):
            execute(target,'python3 -c '+shlex.quote("from pathlib import Path;import json,os;root=Path("+repr(remote)+");pids=json.loads((root/'worker_pids.json').read_text());[os.kill(p,0) for p in pids];assert len(pids)==4"))
        else:execute(target,'python3 -c '+shlex.quote(command))
    finally:target.close();jump.close()
    phase='training_and_evaluating'
    for c in conditions.values():c['status']='ready_to_train'
    jobs={}
    for name,existing in v.get('adopt_training',{}).items():
        process=ExistingTraining(existing['pid'],root/name/'alignment')
        jobs[name]=process
        conditions[name].update(status='training',gpus=existing['gpus'],pid=process.pid)
    while True:
        for name,process in list(jobs.items()):
            if process.poll() is None:continue
            if process.returncode:raise RuntimeError(f'{name} training failed')
            assert load(root/name/'alignment/finished.json')==dict(status='completed',step=total)
            conditions[name]['status']='trained';del jobs[name]
        for pair in free_pairs():
            if any(c.get('gpus')==pair and name in jobs for name,c in conditions.items()):continue
            name=next((n for n,c in conditions.items() if c['status']=='ready_to_train'),None)
            if name is None:break
            p=spawn(train_args(name,v['data'],root/name/'alignment'),root/name/'train.log',pair)
            jobs[name]=p;conditions[name].update(status='training',gpus=pair,pid=p.pid)
        jump=target=None
        try:
            jump,target=bridge()
            with target.open_sftp() as files:
                for name in conditions:
                    for step in publish_steps:
                        ck=root/name/'alignment'/('checkpoint-'+str(step))
                        if not (ck/'evaluation_ready.json').exists():continue
                        key=name+'__'+str(step);dest=v['evaluation_root']+'/weights/'+key
                        kinds=([('format_probe','dev','format_probe',evaluation_recipe.get('format_probe_examples',64))]
                               if step==probe_step else [('dev','dev','normal',2000)])
                        if step==total:
                            kinds += [('test','test','normal',10000)]
                            kinds += [(tag,'test',tag,1000) for tag in v.get('endpoint_conditions',['map_off','renumber','storage','prompt','goal'])]
                        if key not in published:
                            execute(target,'mkdir -p '+shlex.quote(dest))
                            for file in ['weights.pt','state.json','evaluation_ready.json']:upload(files,ck/file,dest+'/'+file)
                            published[key]=[]
                        for kind,partition,condition,limit in kinds:
                            job_id=key+'__'+kind
                            if job_id in published[key]:continue
                            job=dict(id=job_id,condition_name=name,step=step,kind=kind,checkpoint=dest,partition=partition,condition=condition,limit=limit,weights_sha256=hashlib.sha256((ck/'weights.pt').read_bytes()).hexdigest())
                            with files.open(v['evaluation_root']+'/queue/'+job_id+'.json.part','w') as stream:stream.write(json.dumps(job))
                            files.posix_rename(v['evaluation_root']+'/queue/'+job_id+'.json.part',v['evaluation_root']+'/queue/'+job_id+'.json')
                            published[key].append(job_id)
                        if step in targets and v.get('fewshot_execution'):
                            fewshot=v['fewshot_execution']
                            for task in fewshot['tasks']:
                                for cohort in ['id','small_ood']:
                                    for start in range(0,fewshot['examples_per_task_cohort'],25):
                                        job_id=f'{key}__fewshot__{cohort}__{task}__{start:03d}'
                                        if job_id in published[key]:continue
                                        job=dict(id=job_id,condition_name=name,step=step,kind='ranking_rollout',
                                                 checkpoint=dest,partition='test',condition='normal',limit=25,
                                                 weights_sha256=hashlib.sha256((ck/'weights.pt').read_bytes()).hexdigest(),
                                                 protocol='fewshot_execution',stop_policy='current',
                                                 data=fewshot['data'],task=task,cohort=cohort,start=start,
                                                 stop=min(start+25,fewshot['examples_per_task_cohort']),code=fewshot['code'])
                                        with files.open(v['evaluation_root']+'/queue/'+job_id+'.json.part','w') as stream:stream.write(json.dumps(job))
                                        files.posix_rename(v['evaluation_root']+'/queue/'+job_id+'.json.part',v['evaluation_root']+'/queue/'+job_id+'.json')
                                        published[key].append(job_id)
                for filename in files.listdir(v['evaluation_root']+'/done'):
                    job_id=filename[:-5]
                    if job_id.startswith(tuple(v.get('cancelled_job_prefixes',[]))):continue
                    if job_id in returned:continue
                    with files.open(v['evaluation_root']+'/done/'+filename) as stream:result=json.load(stream)
                    if result['returncode']:raise RuntimeError('Evaluation failed: '+json.dumps(result))
                    destination=root/'evaluation'/job_id;destination.mkdir(parents=True,exist_ok=True)
                    for name,metadata in result['files'].items():
                        path=destination/name;files.get(metadata['path'],str(path)+'.part')
                        temporary=Path(str(path)+'.part');assert hashlib.sha256(temporary.read_bytes()).hexdigest()==metadata['sha256'];temporary.replace(path)
                    atomic_json(destination/'returned.json',result);returned[job_id]=result
        except (OSError,EOFError,SSHException) as error:
            atomic_json(root/'bridge_retry.json',dict(error=type(error).__name__,observed=time.time()))
        finally:
            if target:target.close()
            if jump:jump.close()
        atomic_json(root/'published_jobs.json',published);atomic_json(root/'returned_jobs.json',returned)
        status(target_steps=total,data_sha256=ready['dataset_sha256'])
        expected=len(conditions)*(4+1+len(v.get('endpoint_conditions',['map_off','renumber','storage','prompt','goal']))+bool(probe_step))
        sequence_returned=sum(result.get('kind')!='ranking_rollout' for result in returned.values())
        current_jobs={job_id for values in published.values() for job_id in values}
        if all(c['status']=='trained' for c in conditions.values()) and sequence_returned==expected and current_jobs.issubset(returned):break
        time.sleep(30)
    jump,target=bridge()
    try:
        with target.open_sftp() as files:
            with files.open(v['evaluation_root']+'/stop_workers','w') as stream:stream.write('completed')
    finally:target.close();jump.close()
    phase='completed';status(target_steps=total)


try:main()
except Exception as error:
    phase='failed';status(error=str(error));raise
