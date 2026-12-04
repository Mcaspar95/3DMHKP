"""Random independent-axis XYZ states; no profit-guided construction/filtering."""
import copy
from itertools import combinations
import random
from rotation_population import initial_rotation_population,STATE,audit_rotations
from direct_graph_sa import decode


def union_is_acyclic(matrix):
    n=len(matrix);degree=[sum(bool(matrix[i][j]) for i in range(n)) for j in range(n)]
    ready=[i for i in range(n) if degree[i]==0];seen=0
    while ready:
        i=ready.pop();seen+=1
        for j in range(n):
            if matrix[i][j]:
                degree[j]-=1
                if degree[j]==0:ready.append(j)
    return seen==n


def initial_search_population(instance,chains=512,seed=1,mode='xyz_start',orientations='base'):
    if mode not in ('egeblad_start','xyz_start') or orientations not in ('base','random'):
        raise ValueError('unknown initialization mode')
    # Reuse the canonical validation/schema and exact existing local-search RNGs.
    # For XYZ, none of these temporary graphs or scores enter the returned state.
    initial=initial_rotation_population(instance,chains,seed)
    for key in STATE:initial[key]=copy.deepcopy(initial[key])
    n=initial['n'];orders=[]
    for b,chain_seed in enumerate(initial['chain_seeds']):
        if mode=='xyz_start':
            rng=random.Random(chain_seed);axis_orders=[];rank=[]
            for a in range(3):
                order=list(range(n));rng.shuffle(order);axis_orders.append(order)
                r=[0]*n
                for k,i in enumerate(order):r[i]=k
                rank.append(r)
            # Preserve the old initializer's search-RNG draw position.
            assert (rng.getrandbits(32) or 1)==initial['meta'][b][0]
            matrix=[[0]*n for _ in range(n)]
            for i,j in combinations(range(n),2):
                a=rng.randrange(3);u,v=(i,j) if rank[a][i]<rank[a][j] else (j,i)
                matrix[u][v]=a+1
            initial['adj'][b]=matrix;orders.append(axis_orders)
        if orientations=='random':
            # Identical orientations for paired arms, independent of graph draws.
            rng=random.Random(chain_seed^0x524f54415445)
            initial['dims'][b]=[list(initial['options'][i][rng.randrange(initial['counts'][i])]) for i in range(n)]
        if mode=='xyz_start' or orientations=='random':
            edges=[(i,j,initial['adj'][b][i][j]-1) for i in range(n) for j in range(n) if initial['adj'][b][i][j]]
            pos=decode(n,dict(enumerate(initial['dims'][b])),edges)
            if pos is None:raise AssertionError('axis cycle in initializer')
            score=sum(initial['profits'][i] for i in range(n) if all(pos[i][a]+initial['dims'][b][i][a]<=initial['cap'][a] for a in range(3)))
            initial['pos'][b]=pos;initial['meta'][b][1:3]=[score,score]
            for dest,src in [('best_adj','adj'),('best_pos','pos'),('best_dims','dims')]:initial[dest][b]=copy.deepcopy(initial[src][b])
    initial['initialization']=dict(mode=mode,orientations=orientations,axis_orders=orders,
        union_cyclic_chains=sum(not union_is_acyclic(m) for m in initial['adj']),
        minimum_profit=min(m[1] for m in initial['meta']),maximum_profit=max(m[1] for m in initial['meta']),
        mean_profit=sum(m[1] for m in initial['meta'])/chains,
        zero_profit_chains=sum(m[1]==0 for m in initial['meta']),
        local_rng_policy='Same initial search RNG as the existing Egeblad initializer; orientation stream separate and matched between arms.',
        sampling=('Three independent uniform axis permutations; each unordered pair independently chooses one axis uniformly and is directed forward in that axis order. No selection/rejection by profit. Not uniform over valid XYZ states.' if mode=='xyz_start' else 'Original initializer: three uniform permutations interpreted by the Egeblad relation rule. No constructive packing or profit selection.'))
    return initial
