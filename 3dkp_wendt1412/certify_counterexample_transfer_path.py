"""Exhibit a legal transfer/reversal path from a triple state to the GUI packing."""
import json,random
from pathlib import Path
from itertools import combinations
from critical_triple_sa import ranks_of,relation
from direct_graph_sa import decode,can_insert
from native_graph import NativeGraph
from visualize_robot_counterexample import BOXES,CONTAINER,validate


def main():
    validate();root=Path('experiments/counterexample_xyz_20261119')
    certificate=json.loads((root/'representation.json').read_text());n=len(BOXES)
    pairs=list(combinations(range(n),2));target={}
    for a,axis in enumerate('XYZ'):
        for u,v in certificate['edges_by_axis'][axis]:target[tuple(sorted((u-1,v-1)))]=(u-1,v-1,a)
    dims={i:BOXES[i][0] for i in range(n)}
    def evaluate(edges):
        pos=decode(n,dims,edges);assert pos is not None
        graph=NativeGraph(n,dims,edges)
        try:assert graph.decode()==pos
        finally:graph.close()
        return pos,sum(all(pos[i][a]+dims[i][a]<=CONTAINER[a] for a in range(3)) for i in range(n))
    # A deterministic witness, not an SA run or a claim about every starting state.
    seed=1;rng=random.Random(seed);seq=[rng.sample(range(n),n) for _ in range(3)]
    ranks=ranks_of(seq);edges=[relation(ranks,i,j) for i,j in pairs]
    initial_edges=list(edges);pos,score=evaluate(edges);initial_score=score;moves=[]
    while any(e!=target[p] for e,p in zip(edges,pairs)):
        for k,pair in enumerate(pairs):
            old=edges[k];new=target[pair]
            if old==new:continue
            trial=edges.copy();trial[k]=new
            if old[2]!=new[2] and not can_insert(edges,*new):continue
            if decode(n,dims,trial) is None:continue
            edges=trial;pos,score=evaluate(edges)
            moves.append(dict(pair=[i+1 for i in pair],before=[old[0]+1,old[1]+1,'XYZ'[old[2]]],after=[new[0]+1,new[1]+1,'XYZ'[new[2]]],move='reversal' if old[2]==new[2] else 'axis transfer',profit=score,positions=pos))
            break
        else:raise RuntimeError('Greedy witness construction stuck; no path claimed')
    assert pos==[list(p) for s,p in BOXES] and score==9
    for axis,order in certificate['topological_orders'].items():
        rank={i:k for k,i in enumerate(order)}
        assert all(rank[u]<rank[v] for u,v in certificate['edges_by_axis'][axis])
    result=dict(seed=seed,initial_triple=[[i+1 for i in s] for s in seq],initial_edges=[[u+1,v+1,'XYZ'[a]] for u,v,a in initial_edges],initial_profit=initial_score,moves=moves,final_profit=score,exact_saved_layout=True,scope='Explicit legal neighborhood path, selected using the known target; not a successful stochastic SA run. Intermediate packings may exclude boxes, as allowed by the SA objective.')
    (root/'legal_transfer_path.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(initial_triple=result['initial_triple'],initial_profit=initial_score,steps=len(moves),reversals=sum(m['move']=='reversal' for m in moves),transfers=sum(m['move']=='axis transfer' for m in moves),final_profit=score,profits=[initial_score]+[m['profit'] for m in moves]),indent=2))

if __name__=='__main__':main()
