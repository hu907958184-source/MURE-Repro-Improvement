"""Check saved input files and index mutation points without loading model objects."""
import json, hashlib, io, pickle, pickletools, tarfile, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parent
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()
class Plain(pickle.Unpickler):
    def find_class(self,*a):
        raise ValueError('Object references are unsupported')
def get_points(p):
    with tarfile.open(p,'r:gz') as tar:
        v=tar.extractfile('mutation_points.dict').read()
    invalid={'BUILD','NEWOBJ','PERSID','BINPERSID','STACK_GLOBAL','GLOBAL','REDUCE','OBJ','INST','NEWOBJ_EX','EXT1','EXT2','EXT4'}
    if any(op.name in invalid for op,_,_ in pickletools.genops(v)):
        raise ValueError('Non-primitive input')
    return Plain(io.BytesIO(v)).load()
def main():
    cfg=json.loads((ROOT/'setup_manifest.json').read_text(encoding='utf-8'))
    assert digest(ROOT/'data/mnist.npz')==cfg['dataset']['sha256']
    index={}
    for ent in cfg['inputs']:
        m,s,q=ent['model'],ent['seed'],round(ent['ratio']*100)
        p=ROOT/ent['archive_path']
        mdl=ROOT/'inputs'/m/('seed_%d'%s)/'model.keras'
        assert digest(mdl)==ent['model_file']['sha256']
        assert digest(p)==ent['archive']['sha256']
        g=json.loads((p.parent/'generation.json').read_text(encoding='utf-8-sig'))
        assert g['archive_sha256']==ent['archive']['sha256'] and g['ratio']==ent['ratio']
        uids=get_points(p)
        assert len(uids)==sum(g['mutators'].values())==ent['mutants']
        earliest=collections.Counter()
        per_mutant=collections.Counter()
        pos={}
        for k,v in uids.items():
            assert isinstance(v,list) and len(v)
            per_mutant[len(v)]+=1
            pts=[(int(i),int(j)) for i,j in v]
            earliest[min(i for i,j in pts)]+=1
            pos[str(k)]=pts
        assert len(pos)==len(uids) and len(per_mutant)==1
        key='%s_%d_%02d'%(m,s,q)
        index[key]=dict(model=m,seed=s,pct=q,archive_sha256=ent['archive']['sha256'],targets_per_mutant=next(iter(per_mutant)),earliest_layer_counts=dict(earliest),operators=g['mutators'],points=pos)
        print(key, next(iter(per_mutant)), sorted(earliest.items()), flush=True)
    target=ROOT/'point_index.json'
    assert len(index)==12
    target.write_text(json.dumps(index,sort_keys=True,separators=(',',':')),encoding='utf-8')
if __name__=='__main__': main()
