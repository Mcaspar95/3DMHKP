import hashlib
import json
from itertools import combinations
from pathlib import Path
import random
import shutil
import sys
sys.path.insert(0, str(Path.cwd()))
from direct_graph_sa import decode
from critical_triple_sa import ranks_of, relation
from instance_io import load_instance
from metaheuristics import Decoder

for directory in sys.argv[1:]:
    root=Path(directory)
    data=json.loads((root/'results.json').read_text())
    checked=0
    for row in data['results']:
        inst=load_instance(root/(row['instance']+'.json'),m=1,gamma=0)
        dec=Decoder(inst,allow_rotations=False)
        ids=dec.customers;n=len(ids);container=inst['vehicles'][1]
        if row['variant']=='triple80':
            _,dims,pos=dec._sequence_triple_state(ids,container,tuple(tuple(s) for s in row['genome']))
        else:
            dims={i:tuple(inst['items'][ids[i]]) for i in range(n)}
            pos=decode(n,dims,row['edges'])
            assert pos==row['positions']
            assert len(row['edges'])==n*(n-1)//2
            assert {tuple(sorted((u,v))) for u,v,a in row['edges']}==set(combinations(range(n),2))
            rng=random.Random(row['seed']);seq=[]
            for _ in range(3):
                order=list(range(n));rng.shuffle(order);seq.append(order)
            ranks=ranks_of(seq)
            for u,v,a in row['edges']:
                assert relation(ranks,u,v)[2]==a
                assert pos[u][a]+dims[u][a]<=pos[v][a]
        inside=[i for i in range(n) if all(0<=pos[i][a] and pos[i][a]+dims[i][a]<=container[a] for a in range(3))]
        assert sum(inst['revenues'][ids[i]] for i in inside)==row['objective']
        for i,j in combinations(range(n),2):
            assert any(pos[i][a]+dims[i][a]<=pos[j][a] or pos[j][a]+dims[j][a]<=pos[i][a] for a in range(3))
        saved={p['customer']:p for p in row['packing']}
        assert set(saved)=={ids[i] for i in inside}
        for i in inside:
            assert list(pos[i])==saved[ids[i]]['position']
            assert list(dims[i])==saved[ids[i]]['dimensions']
        checked+=1
    for source,digest in data['metadata']['source_hashes'].items():
        assert hashlib.sha256((root/'source_snapshot'/source).read_bytes()).hexdigest()==digest
    shutil.copy2('native_decoder.c',root/'source_snapshot/native_decoder.c')
    if Path(__file__).resolve() != (root/'audit_results.py').resolve():
        shutil.copy2(__file__,root/'audit_results.py')
    result=dict(status='passed',runs=checked,checks=['source hashes','full state reconstruction','full-layout nonoverlap','inside subset and profit','saved packing coordinates','one separation per pair','fixed pair-axis assignment'],native_source_sha256=hashlib.sha256(Path('native_decoder.c').read_bytes()).hexdigest())
    (root/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(root, result)
