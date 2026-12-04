/* Targeted one-box reinsertion on an axis DAG. s: special,target,axis,blocker,
   cut_rank,edge_count. Sorted (coordinate,ID) is a topological ordering for
   positive dimensions. Moving blocker after cut_rank reverses all its outgoing
   axis edges to crossed vertices; all other edges remain. This preserves a DAG.
   Choose a critical ancestor of an excluded target with >=2 outgoing axis edges.
   The cut is the earliest rank past target and at least two outgoing neighbours.
   Up to four target/axis draws; no fallback to a different move type.
   Counter slots0..8 match sp_finish;9draws,10no_target,11no_blocker,
   12target_axis_reduced,13target_became_feasible,14accepted_target_feasible. */
#define TC_COUNT 15
PC_INLINE void tg_select(int percent,int rotation_percent,int n,
        PC_LOCAL int *dims,PC_TABLE int *options,PC_TABLE int *counts,
        PC_LOCAL PC_UINT *m,PC_LOCAL int *p,PC_LOCAL int *r,
        PC_LOCAL int *s,PC_LOCAL PC_ULONG *c){
    s[0]=0;r[0]=0;
    if(!percent){rp_propose(n,dims,options,counts,m,p,r,rotation_percent);return;}
    int kind=pc_draw(m,100);
    if(kind<rotation_percent){rp_propose(n,dims,options,counts,m,p,r,100);return;}
    if(kind>=rotation_percent+percent)return;
    for(int k=0;k<6;++k)s[k]=0;s[0]=1;s[3]=-1;
    for(int k=0;k<11;++k)p[k]=0;
    ++m[PM_STEPS];++c[0];
}
PC_INLINE int tg_weight(int i,PC_READ int *dims,PC_READ int *profits,
        PC_READ int *cap,PC_LOCAL int *pos){
    int sum=0,fit=1;
    for(int a=0;a<3;++a){sum+=pc_excess(pos[3*i+a],dims[3*i+a],cap[a]);if(dims[3*i+a]>cap[a])fit=0;}
    if(!fit || sum==0 || profits[i]<=0)return 0;
    int w=(int)(((PC_ULONG)profits[i]*4096)/(4096+(PC_ULONG)sum));return w>0?w:1;
}
PC_INLINE void tg_draw(int n,PC_READ int *dims,PC_READ int *cap,
        PC_LOCAL int *pos,PC_LOCAL int *weights,int total,
        PC_LOCAL PC_UINT *m,PC_LOCAL int *s,PC_LOCAL PC_ULONG *c){
    ++c[9];int draw=pc_draw(m,total),target=n-1;
    for(int i=0;i<n;++i){if(draw<weights[i]){target=i;break;}draw-=weights[i];}
    int e0=pc_excess(pos[3*target],dims[3*target],cap[0]);
    int e1=pc_excess(pos[3*target+1],dims[3*target+1],cap[1]);
    int e2=pc_excess(pos[3*target+2],dims[3*target+2],cap[2]);
    draw=pc_draw(m,e0+e1+e2);s[1]=target;s[2]=draw<e0?0:(draw<e0+e1?1:2);
}
PC_INLINE int tg_rank(int n,int i,PC_LOCAL int *pos,int axis){
    int rank=0,v=pos[3*i+axis];
    for(int j=0;j<n;++j)rank+=pos[3*j+axis]<v || (pos[3*j+axis]==v && j<i);
    return rank;
}
PC_INLINE int tg_cut(int n,int i,int target,int axis,PC_READ int *g,
        PC_LOCAL int *ranks,PC_LOCAL int *mark){
    if(!mark[i] || i==target)return -1;
    int first=n,second=n;
    for(int j=0;j<n;++j)if(g[i*n+j]==axis+1){
        int rank=ranks[j];if(rank<first){second=first;first=rank;}else if(rank<second)second=rank;
    }
    if(second==n)return -1;
    return ranks[target]>second?ranks[target]:second;
}
PC_INLINE void tg_finish(PC_LOCAL PC_UINT *m,PC_LOCAL int *p,PC_LOCAL PC_ULONG *c,
        PC_LOCAL int *s,PC_LOCAL int *current,PC_LOCAL int *trial,
        PC_READ int *dims,PC_READ int *cap,int valid,int score,
        PC_UINT temperature,PC_TABLE PC_UINT *acceptance){
    int i=s[1],fits=valid && trial[3*i]<=cap[0]-dims[3*i] && trial[3*i+1]<=cap[1]-dims[3*i+1] && trial[3*i+2]<=cap[2]-dims[3*i+2];
    if(valid && trial[3*i+s[2]]<current[3*i+s[2]])++c[12];
    c[13]+=fits;
    sp_finish(m,p,c,s[5],valid,score,temperature,acceptance);
    if(p[9] && fits)++c[14];
}
