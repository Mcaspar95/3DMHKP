"""Verify and illustrate the saved packing's independent XYZ DAG representation."""
from itertools import combinations
from pathlib import Path
import json
from visualize_robot_counterexample import BOXES,CONTAINER,validate
from direct_graph_sa import decode


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle,FancyArrowPatch,Circle
    validate();root=Path('experiments/counterexample_xyz_20261119');root.mkdir(exist_ok=True)
    edges=[];forced={}
    for i,j in combinations(range(9),2):
        options=[(u,v,a) for u,v in ((i,j),(j,i)) for a in range(3) if BOXES[u][1][a]+BOXES[u][0][a]<=BOXES[v][1][a]]
        assert options;edges.append(options[0])
        if len(options)==1:forced[f'{i+1},{j+1}']=[options[0][0]+1,options[0][1]+1,'XYZ'[options[0][2]]]
    expected=[list(pos) for size,pos in BOXES]
    actual=decode(9,{i:BOXES[i][0] for i in range(9)},edges);assert actual==expected
    cycle=[(0,3,1),(3,8,2),(8,0,0)]
    for u,v,a in cycle:
        assert forced[','.join(map(str,sorted((u+1,v+1))))]==[u+1,v+1,'XYZ'[a]]
    orders={}
    for a in range(3):
        pending=set(range(9));order=[]
        while pending:
            ready=sorted(i for i in pending if not any(v==i and u in pending and axis==a for u,v,axis in edges));assert ready
            order.extend(ready);pending.difference_update(ready)
        orders['XYZ'[a]]=[i+1 for i in order]
    certificate=dict(container=CONTAINER,boxes=[dict(id=i+1,dimensions=s,position=p) for i,(s,p) in enumerate(BOXES)],edges_by_axis={axis:[[u+1,v+1] for u,v,a in edges if a==k] for k,axis in enumerate('XYZ')},topological_orders=orders,forced_cycle=[[u+1,v+1,'XYZ'[a]] for u,v,a in cycle],decoded_positions=actual,scope='This verifies the displayed layout, not impossibility of every rearrangement of the box set.')
    (root/'representation.json').write_text(json.dumps(certificate,indent=2)+'\n')
    colors={1:'#e8b84c',4:'#63b1e5',9:'#cf88c6'}
    fig=plt.figure(figsize=(13,8),layout='constrained');grid=fig.add_gridspec(2,3,height_ratios=[1.25,1])
    for column,(height,title) in enumerate([(2,'Lower slice: z = 2'),(6,'Upper slice: z = 6')]):
        ax=fig.add_subplot(grid[0,column]);ax.set_xlim(0,900);ax.set_ylim(0,90);ax.set_box_aspect(1)
        for i,(size,pos) in enumerate(BOXES,1):
            if pos[2]<=height<pos[2]+size[2]:
                ax.add_patch(Rectangle(pos[:2],size[0],size[1],facecolor=colors.get(i,'#eef0f3'),edgecolor='#354052',lw=1.4))
                ax.text(pos[0]+size[0]/2,pos[1]+size[1]/2,str(i),ha='center',va='center',fontsize=16 if i in colors else 11,weight='bold' if i in colors else 'normal')
        ax.set(title=title,xlabel='x',ylabel='y',xticks=[0,400,600,900],yticks=[0,20,60,90])
        ax.set_title(title,weight='bold')
    ax=fig.add_subplot(grid[0,2]);ax.set(xlim=(0,1),ylim=(0,1));ax.set_aspect('equal');ax.axis('off');ax.set_title('Combining the axis constraints',weight='bold')
    points={1:(.5,.86),4:(.87,.20),9:(.13,.20)}
    for u,v,a in cycle:
        u+=1;v+=1;x,y=points[u];xx,yy=points[v]
        ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',mutation_scale=19,shrinkA=28,shrinkB=28,lw=2.4,color='#334155'))
    for i,(x,y) in points.items():
        ax.add_patch(Circle((x,y),.085,facecolor=colors[i],edgecolor='#334155',lw=1.5));ax.text(x,y,str(i),ha='center',va='center',fontsize=17,weight='bold')
    for x,y,label in [(.83,.58,'Y'),(.5,.10,'Z'),(.17,.58,'X')]:ax.text(x,y,label,ha='center',fontsize=16,weight='bold')
    ax.text(.5,-.03,'1 → 4 → 9 → 1\nNo common topological order',ha='center',va='top',fontsize=12)
    equations=[('X',9,1,'x₉ + 400 ≤ x₁','0 + 400 = 400'),('Y',1,4,'y₁ + 40 ≤ y₄','20 + 40 = 60'),('Z',4,9,'z₄ + 4 ≤ z₉','0 + 4 = 4')]
    for col,(axis,u,v,eq,value) in enumerate(equations):
        ax=fig.add_subplot(grid[1,col]);ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1));ax.set_title(f'{axis} graph: valid independently',weight='bold',pad=14)
        for x,i in [(.2,u),(.8,v)]:ax.text(x,.72,str(i),ha='center',va='center',fontsize=20,weight='bold',bbox=dict(boxstyle='circle,pad=.45',fc=colors[i],ec='#334155'))
        ax.annotate('',xy=(.68,.72),xytext=(.32,.72),arrowprops=dict(arrowstyle='-|>',lw=2))
        ax.text(.5,.43,eq,ha='center',fontsize=16);ax.text(.5,.28,value,ha='center',fontsize=13)
        ax.text(.5,.08,'The other two coordinate intervals overlap.\nThis separating axis is therefore forced.',ha='center',va='center',fontsize=10)
    fig.suptitle('The nine-box packing: three valid axis DAGs, but no common order\nHighlighted boxes 1, 4 and 9 force a mixed-axis cycle',fontsize=17)
    fig.savefig(root/'xyz_cycle.png',dpi=170);plt.close(fig)
    (root/'README.md').write_text('''# Explicit XYZ representation of the saved counterexample

`representation.json` contains all nine boxes, one valid directed separation
for each of the 36 unordered pairs, and a topological ordering for each axis.
The existing XYZ longest-path decoder reproduces every saved coordinate exactly.
All six axis-aligned dimension permutations were checked: only the original
orientation fits the container for each box, because of the axis scaling.

The pairs (1,4), (4,9), (9,1) each have exactly one available separation:
1 -> 4 on Y, 4 -> 9 on Z, and 9 -> 1 on X. These constraints are forced by
positive overlap on the other two axes. Their union contains a cycle, though
each axis graph is acyclic. Our triple decoder directs every separating edge
forward in B, so it cannot reproduce this layout: it would require
B(1) < B(4) < B(9) < B(1).

This certificate concerns the displayed configuration. It does not by itself
prove that no different arrangement of these boxes is triple-representable,
nor characterize arbitrary physical robot motions. The three illustrated edges
are the obstruction; the full nine-box representation is in the JSON file.
''')
    print(json.dumps(dict(edge_counts={a:len(certificate['edges_by_axis'][a]) for a in 'XYZ'},topological_orders=orders,forced_cycle=certificate['forced_cycle'],exact_decode=True),indent=2))

if __name__=='__main__':main()
