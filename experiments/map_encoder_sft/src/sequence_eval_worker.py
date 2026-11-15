"""Detached single-GPU consumer of immutable sequence-evaluation jobs."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root=Path(sys.argv[1]);gpu=int(sys.argv[2]);v=json.loads((root/'source.json').read_text())
assert gpu in [1,2,3,4]


def atomic(path,value):
    p=path.with_suffix(path.suffix+'.tmp');p.write_text(json.dumps(value,indent=2));p.replace(path)


def available():
    query=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
    busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    active={line.split(',')[0].strip() for line in busy.splitlines()}
    devices={int(i):(u.strip(),int(m)) for i,u,m in (line.split(',') for line in query.splitlines())}
    return devices[gpu][0] not in active and devices[gpu][1]<200


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


ready=json.loads((Path(v['data'])/'ready.json').read_text())
for name,digest in ready['file_sha256'].items():
    assert sha(Path(v['data'])/name)==digest, name
endpoint = v.get('compact_endpoint')
if endpoint:
    compact_ready = json.loads((Path(endpoint['data'])/'ready.json').read_text())
    for name,digest in compact_ready['file_sha256'].items():
        assert sha(Path(endpoint['data'])/name)==digest, name


while not (root/'stop_workers').exists():
    if not available():time.sleep(15);continue
    jobs=sorted((root/'queue').glob('*.json'))
    if not jobs:time.sleep(10);continue
    selected=None
    for p in jobs:
        claimed=root/'running'/p.name
        try:p.rename(claimed);selected=claimed;break
        except FileNotFoundError:continue
    if selected is None:continue
    job=json.loads(selected.read_text());destination=root/'results'/job['id']
    assert sha(Path(job['checkpoint'])/'weights.pt')==job['weights_sha256']
    job_code=job.get('code',v['code'])
    env=dict(os.environ,PYTHONPATH=job_code,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
    data, limit = v['data'], job['limit']
    entry = ['-m','experiments.map_encoder_sft.src.sequence_ranking']
    if endpoint and job['partition']=='test':
        data = endpoint['data']
        count_key = {'test':'test', 'goal':'goal'}.get(job['kind'], 'special')
        limit = compact_ready['evaluation_counts'][count_key]
        entry = [endpoint['runner']] if endpoint.get('runner') else entry
    args=[v['python'],'-u',*entry,'evaluate',
          '--data',data,'--checkpoint',job['checkpoint'],'--model-path',v['model'],
          '--partition',job['partition'],'--condition',job['condition'],'--limit',str(limit),'--out',str(destination)]
    if job['kind']=='ranking_rollout':
        args=[v['python'],'-u','-m','experiments.map_encoder_sft.src.ranking_rollout',
              '--data',job['data'],'--checkpoint',job['checkpoint'],'--model-path',v['model'],
              '--cohorts',job['cohort'],'--task',job['task'],'--start',str(job['start']),
              '--stop',str(job['stop']),'--condition',job['condition'],'--out',str(destination),
              '--stop-policy',job.get('stop_policy','current'),
              '--protocol',job.get('protocol','fewshot_execution')]
    if job['kind'] == 'history':
        args = [v['python'], '-u', '-m', 'experiments.map_encoder_sft.src.diagnostic_history',
                '--data', data, '--checkpoint', job['checkpoint'], '--model-path', v['model'],
                '--predictions', job['predictions'], '--out', str(destination)]
    if endpoint and job['kind']=='test':
        cache = Path(endpoint.get('archive', str(root/'unused_prediction_cache')))/job['id']/'predictions.jsonl'
        if cache.exists():
            args.extend(['--reuse-predictions',str(cache)])
    with (root/'logs'/(job['id']+'.log')).open('a') as stream:
        process=subprocess.Popen(args,cwd=job_code,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        atomic(root/('worker-'+str(gpu)+'.json'),dict(job=job['id'],pid=process.pid,args=args))
        rc=process.wait()
    result=dict(id=job['id'],condition_name=job['condition_name'],step=job['step'],kind=job['kind'],returncode=rc,gpu=gpu,files={})
    if rc==0 and job['kind']=='ranking_rollout':
        actual=json.loads((destination/'protocol.json').read_text())
        expected=job.get('protocol','fewshot_execution')
        result['execution_protocol']=actual['protocol']
        result['source_code']=job_code
        if actual['protocol']!=expected:
            result.update(returncode=98,protocol_error=dict(expected=expected,actual=actual['protocol']))
    if rc==0:
        for p in destination.iterdir():
            if p.is_file():result['files'][p.name]={'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size}
        if 'metrics.json' not in result['files']:result['returncode']=99
    else:
        result['log_tail']=(root/'logs'/(job['id']+'.log')).read_text(errors='replace')[-2500:]
    atomic(root/'done'/(job['id']+'.json'),result);selected.unlink()
    atomic(root/('worker-'+str(gpu)+'.json'),dict(phase='idle'))
