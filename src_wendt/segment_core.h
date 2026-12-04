/* XYZ block reversal. Positive box dimensions make (axis coordinate, box ID)
   a topological ordering. Reverse only selected-axis edges with both endpoints
   in a contiguous interval of this ordering. The reversed interval is a new
   topological ordering, proving acyclicity. Other-axis relations are untouched.
   Counters: tried, nonempty, accepted, improvements, edges tried, edges accepted,
   errors, downhill trials, downhill accepted. Counts stay local on migration. */
#define SP_COUNT 9
PC_INLINE void sp_select(int n,int length,int percent,int rotation_percent,
        PC_LOCAL int *dims,PC_TABLE int *options,PC_TABLE int *counts,
        PC_LOCAL PC_UINT *m,PC_LOCAL int *p,PC_LOCAL int *r,
        PC_LOCAL int *s,PC_LOCAL PC_ULONG *counts_out) {
    s[0]=0;r[0]=0;
    if(!percent){rp_propose(n,dims,options,counts,m,p,r,rotation_percent);return;}
    int kind=pc_draw(m,100);
    if(kind<rotation_percent){rp_propose(n,dims,options,counts,m,p,r,100);return;}
    if(kind>=rotation_percent+percent)return;
    s[0]=1;s[3]=0;++m[PM_STEPS];++counts_out[0];
    for(int k=0;k<11;++k)p[k]=0;
    if(n<length)return;
    s[1]=pc_draw(m,3);s[2]=pc_draw(m,n-length+1);
}
PC_INLINE int sp_member(int n,int i,PC_LOCAL int *pos,int axis,int start,int length){
    int rank=0,v=pos[3*i+axis];
    for(int j=0;j<n;++j)rank+=pos[3*j+axis]<v || (pos[3*j+axis]==v && j<i);
    return rank>=start && rank<start+length;
}
PC_INLINE void sp_finish(PC_LOCAL PC_UINT *m,PC_LOCAL int *p,
        PC_LOCAL PC_ULONG *c,int edges,int valid,int score,
        PC_UINT temperature,PC_TABLE PC_UINT *acceptance){
    int take=0,downhill=0;
    if(!valid){++m[PM_CYCLES];++m[PM_ERRORS];++c[6];}
    else if((PC_UINT)score>=m[PM_SCORE])take=1;
    else{
        downhill=1;++c[7];
        PC_ULONG q=((PC_ULONG)(m[PM_SCORE]-(PC_UINT)score)*1048576)/(PC_ULONG)temperature;
        PC_UINT random=pc_rand(m);take=q<65536 && random<acceptance[(int)q];
    }
    p[9]=take;p[10]=0;
    if(take){
        ++m[PM_ACCEPT];++c[2];c[5]+=edges;c[8]+=downhill;m[PM_SCORE]=(PC_UINT)score;
        if((PC_UINT)score>m[PM_BEST]){m[PM_BEST]=(PC_UINT)score;m[PM_BESTSTEP]=m[PM_STEPS];p[10]=1;++c[3];}
    }
}
