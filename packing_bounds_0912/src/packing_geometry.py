"""Shared integer packing validation and deterministic greedy initialization.

Promoted from the validated standalone exact solver; no experiment imports.
"""
import itertools
import math
import time


def orientations(a,C,rotate):
    return sorted(o for o in (set(itertools.permutations(a)) if rotate else {tuple(a)})
                  if all(s<=c for s,c in zip(o,C)))


def validate_packing(payload,placements,selected=None):
    """Independent integer validation; returns the exact total profit."""
    C=payload['container'];seen=set();profit=0
    for p in placements:
        i=p['item'];pos=p['position'];dims=p['dimensions']
        if type(i) is not int or not 0<=i<len(payload['items']) or i in seen:
            raise ValueError('Unknown or duplicated packed item')
        if len(pos)!=3 or len(dims)!=3 or any(type(v) is not int for v in [*pos,*dims]):
            raise ValueError('Packing requires integer 3D coordinates and dimensions')
        a,value=payload['items'][i]
        if tuple(dims) not in orientations(a,C,payload['allow_rotations']):
            raise ValueError('Invalid item orientation')
        if any(x<0 or x+s>c for x,s,c in zip(pos,dims,C)):
            raise ValueError('Item outside container')
        seen.add(i);profit+=int(value)
    for p,q in itertools.combinations(placements,2):
        if not any(p['position'][k]+p['dimensions'][k]<=q['position'][k] or
                   q['position'][k]+q['dimensions'][k]<=p['position'][k] for k in range(3)):
            raise ValueError('Overlapping items')
    if selected is not None and seen!=set(selected):raise ValueError('Packing/selection mismatch')
    return profit


def greedy_packing(payload,deadline):
    """Three maximal-empty-space orders; only independently validated layouts count."""
    C=payload['container'];items=payload['items'];rotate=payload['allow_rotations']
    choices=[orientations(a,C,rotate) for a,_ in items]
    best=[];best_value=0
    # Always provide a cheap nonempty seed when a profitable item fits.
    if items:
        i=max(range(len(items)),key=lambda i:items[i][1])
        best=[dict(item=i,position=[0,0,0],dimensions=list(choices[i][0]))]
        best_value=validate_packing(payload,best)
    keys=[lambda i:(items[i][1]/math.prod(items[i][0]),items[i][1]),
          lambda i:(items[i][1],math.prod(items[i][0])),
          lambda i:(math.prod(items[i][0]),items[i][1])]
    for key in keys:
        spaces=[((0,0,0),C)];packed=[]
        for i in sorted(range(len(items)),key=key,reverse=True):
            if time.perf_counter()>=deadline:break
            if items[i][1]==0:continue
            options=[]
            for pos,extent in spaces:
                for dims in choices[i]:
                    if all(a<=b for a,b in zip(dims,extent)):
                        options.append(((math.prod(extent)-math.prod(dims),pos[2],pos[1],pos[0]),pos,dims))
            if not options:continue
            _,pos,dims=min(options)
            packed.append(dict(item=i,position=list(pos),dimensions=list(dims)))
            end=tuple(x+s for x,s in zip(pos,dims));new=[]
            for origin,extent in spaces:
                high=tuple(x+s for x,s in zip(origin,extent))
                if any(end[k]<=origin[k] or high[k]<=pos[k] for k in range(3)):
                    new.append((origin,extent));continue
                for k in range(3):
                    if pos[k]>origin[k]:
                        size=list(extent);size[k]=pos[k]-origin[k];new.append((origin,tuple(size)))
                    if end[k]<high[k]:
                        low=list(origin);size=list(extent);low[k]=end[k];size[k]=high[k]-end[k]
                        new.append((tuple(low),tuple(size)))
            # Retain a finite subset if fragmentation grows: heuristic only.
            spaces=sorted(set(new),key=lambda z:math.prod(z[1]),reverse=True)[:500]
        value=validate_packing(payload,packed)
        if value>best_value:best,best_value=packed,value
        if time.perf_counter()>=deadline:break
    return best
