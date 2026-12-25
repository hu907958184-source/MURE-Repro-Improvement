"""Supplemental consistency and first-round sensitivity checks. No rows dropped from the primary analysis."""
from pathlib import Path
import json,statistics as stat,csv,itertools
R=Path(__file__).resolve().parent/'analysis'
def read(p):
 with (R/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def table(p,rows):
 with (R/p).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader();w.writerows(rows)
def main():
 raw=read('runs.csv')
 assert len(raw)==108
 summaries=read('summary.csv')
 details=[];summary=[]
 for s in summaries:
  m=s['model'];q=s['pct']
  rows=[z for z in raw if z['model']==m and z['pct']==q]
  assert len(rows)==18
  values=[]
  for seed,r in itertools.product(['42','43'],['1','2','3']):
   group=[z for z in rows if z['seed']==seed and z['repeat']==r]
   assert len(group)==3
   t={z['method']:float(z['elapsed_s']) for z in group}
   v,o,a=t['vanilla'],t['mure'],t['adaptive']
   values.append({'model':m,'pct':int(q),'seed':int(seed),'repeat':int(r),'adaptive_vs_mure_pct':(o-a)/o*100,'adaptive_vs_vanilla_pct':(v-a)/v*100,'mure_vs_vanilla_pct':(v-o)/v*100})
  for measure in ['adaptive_vs_mure','adaptive_vs_vanilla','mure_vs_vanilla']:
   x=measure+'_pct'
   gains=[z[x] for z in values]
   assert abs(stat.mean(gains)-float(s[x]))<1e-8
   assert abs(stat.median(gains)-float(s[measure+'_median_pct']))<1e-8
   assert sum(z>0 for z in gains)==int(s[measure+'_wins'])
   later=[z[x] for z in values if z['repeat']!=1]
   summary.append(dict(model=m,pct=q,comparison=measure,all_six_mean_pct=stat.mean(gains),all_six_median_pct=stat.median(gains),positive_of_six=sum(g>0 for g in gains),min_pct=min(gains),max_pct=max(gains),rounds_2_3_mean_pct=stat.mean(later),rounds_2_3_positive_of_four=sum(g>0 for g in later),direction_change=(stat.mean(gains)*stat.mean(later)<0)))
  for r in [1,2,3]:
   sub=[z for z in values if z['repeat']==r]
   details.append(dict(model=m,pct=q,repeat=r,seed_pairs=2,**{k:stat.mean(z[k] for z in sub) for k in values[0] if k.endswith('_pct')}))
 table('sensitivity.csv',summary)
 table('by_round.csv',details)
 for k in summary:
  if k['comparison']=='adaptive_vs_mure':
   print(k['model'],k['pct'],'mean, median, rounds2-3:',*[round(k[f],3) for f in ['all_six_mean_pct','all_six_median_pct','rounds_2_3_mean_pct']], 'wins',k['positive_of_six'])
if __name__=='__main__':main()
