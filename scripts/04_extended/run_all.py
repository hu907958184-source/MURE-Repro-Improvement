"""One independent process per timing; balanced cyclic order. Safe to resume sequentially."""
from pathlib import Path
import json,sys,os,subprocess,hashlib,time,csv,platform
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent
def stamp():return datetime.now(timezone.utc).isoformat()
def store(p,o):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(o,indent=2),encoding='utf-8');os.replace(t,p)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tasks():
 triples=[('adaptive','vanilla','mure'),('vanilla','mure','adaptive'),('mure','adaptive','vanilla')]
 # 12 blocks in each round. Rotate the ratios and method positions between rounds.
 for r in range(3):
  for i in range(3):
   for j,(m,s) in enumerate([('fcnn-mnist',42),('lenet5-mnist',43),('fcnn-mnist',43),('lenet5-mnist',42)]):
    pct=[5,1,3][(i+r+j)%3]
    for place,method in enumerate(triples[([5,1,3].index(pct)+j+r)%3]):
     key=f"{m}_{s}_{pct:02}_r{r+1}_{method}"
     yield dict(key=key,model=m,seed=s,pct=pct,repeat=r+1,method=method,position=place+1)
def main():
 os.chdir(ROOT)
 schedule=list(tasks())
 assert len(set(t['key'] for t in schedule))==108
 for v in schedule:
  assert sorted(t['position'] for t in schedule if all(t[k]==v[k] for k in ['model','seed','pct','method']))==[1,2,3]
 for d in ('logs','results','analysis'):Path(d).mkdir(exist_ok=True)
 if Path('schedule.json').exists():assert read(Path('schedule.json'))==schedule
 else:store(Path('schedule.json'),schedule)
 sf=Path("run_status.json")
 ident={str(f):sha(f) for f in [Path('setup_manifest.json'),Path('run_all.py'),Path('run_one.py')]}
 state=read(sf) if sf.exists() else dict(start=stamp(),total=len(schedule),hashes=ident,done={},errors=[],cpu=platform.processor(),os=platform.platform(),python=platform.python_version())
 assert state['hashes']==ident
 env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8',MPLCONFIGDIR=str(ROOT/'mplcache'))
 for number,t in enumerate(schedule,1):
  key=t['key']
  m,s,v,r,a=(t[i] for i in ('model','seed','pct','repeat','method'))
  out=Path('results')/m/f'seed_{s}'/f'ratio_{v:02}'/f'repeat_{r}'
  files=[out/(a+ext) for ext in ['.json','_labels.npz','_audit.json']]
  if key in state['done']:
   if all(f.exists() and sha(f)==state['done'][key]['files'][f.name] for f in files):continue
   raise RuntimeError('A previous result was changed; investigate '+key)
  if Path('pause').exists():
   state['active']=None;state['state']='paused';store(sf,state);return
  args=[sys.executable,'-B','-X','utf8','run_one.py','--model',m,'--seed',str(s),'--method',a,'--repeat',str(r),'--pct',str(v)]
  state.update(state='running',active=key,active_since=stamp());store(sf,state)
  print(stamp(),number,'/108',key,flush=True)
  log=Path('logs')/(key+'.log')
  tm=time.perf_counter()
  with log.open('wb') as f:proc=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,env=env)
  wall=time.perf_counter()-tm
  if proc.returncode or not all(f.is_file() for f in files):
   state['errors'].append([key,stamp(),proc.returncode]);state['state']='error';store(sf,state)
   print(log.read_text(encoding='utf-8',errors='replace')[-1500:]);sys.exit(1)
  y=read(files[0])
  assert y['ratio']==v/100 and y['method']==a and y['mutants']==y['tested'] and y['seed']==s and y['model']==m
  state['done'][key]=dict(start=state['active_since'],end=stamp(),test=y['seconds'],wall=wall,files={f.name:sha(f) for f in files})
  state['active']=None
  if t['position']==3:
   trio=[read(out/(kind+'.json')) for kind in ('vanilla','mure','adaptive')]
   for attr in ('model_sha256','dataset_sha256','archive_sha256','mutants','test_images','classic_score','deepmutation_score','killed_mutant_ids'):
    if not trio[0][attr]==trio[1][attr]==trio[2][attr]:state.setdefault('audit_flags',[]).append([key,attr])
  store(sf,state)
  print('DONE',number,round(y['seconds'],3),flush=True)
 state.update(state='finished',end=stamp());store(sf,state)
if __name__=='__main__':main()
