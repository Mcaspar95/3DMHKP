/* Shared integer proposal/acceptance policy for CPU and Metal populations.
   Macros declare address spaces/types; no platform math functions or RNG. */
#define PM_RNG 0
#define PM_SCORE 1
#define PM_BEST 2
#define PM_STEPS 3
#define PM_ACCEPT 4
#define PM_CYCLES 5
#define PM_GUIDED 6
#define PM_TRANSFERS 7
#define PM_ERRORS 8
#define PM_BESTSTEP 9
#define PM_SIZE 10

PC_INLINE PC_UINT pc_rand(PC_LOCAL PC_UINT *m) {
    PC_UINT x=m[PM_RNG]; x^=x<<13; x^=x>>17; x^=x<<5;
    m[PM_RNG]=x; return x;
}
PC_INLINE int pc_draw(PC_LOCAL PC_UINT *m, int bound) {
    return (int)(((PC_ULONG)pc_rand(m)*(PC_ULONG)bound)>>32);
}
PC_INLINE int pc_excess(int pos,int size,int cap) {
    int over=pos+size-cap;
    return over>0 ? (int)(((PC_ULONG)over*4096)/(PC_ULONG)cap) : 0;
}
PC_INLINE int pc_axis(PC_WRITE int *adj,int n,int i,int j) {
    return adj[i*n+j] ? adj[i*n+j]-1 : adj[j*n+i]-1;
}
/* p: active, old_u,old_v,old_axis,new_u,new_v,new_axis,transfer,guided,accepted,improved */
PC_INLINE void pc_propose(int n, PC_WRITE int *adj, PC_READ int *dims,
        PC_READ int *profits, PC_READ int *cap, PC_LOCAL int *pos,
        PC_LOCAL PC_UINT *m, PC_LOCAL int *scratch, PC_LOCAL int *p) {
    for (int k=0;k<11;++k) p[k]=0;
    ++m[PM_STEPS]; if(n<2)return;
    int u=-1,v=-1,a=-1;
    PC_LOCAL int *weights=scratch;
    PC_LOCAL int *mark=scratch+n;
    PC_LOCAL int *queue=scratch+2*n;
    if(pc_draw(m,10)<8) {
        int total=0;
        for(int i=0;i<n;++i) {
            int sum=0,fit=1;
            for(int k=0;k<3;++k) {sum+=pc_excess(pos[3*i+k],dims[3*i+k],cap[k]);if(dims[3*i+k]>cap[k])fit=0;}
            int w=0;
            if(sum>0 && fit && profits[i]>0) {
                w=(int)(((PC_ULONG)profits[i]*4096)/(4096+(PC_ULONG)sum));
                if(w<1)w=1;
            }
            weights[i]=w;total+=w;
        }
        if(total>0) {
            int t=pc_draw(m,total),target=n-1;
            for(int i=0;i<n;++i) {if(t<weights[i]){target=i;break;}t-=weights[i];}
            int e0=pc_excess(pos[3*target],dims[3*target],cap[0]);
            int e1=pc_excess(pos[3*target+1],dims[3*target+1],cap[1]);
            int e2=pc_excess(pos[3*target+2],dims[3*target+2],cap[2]);
            t=pc_draw(m,e0+e1+e2);a=t<e0?0:(t<e0+e1?1:2);
            for(int i=0;i<n;++i)mark[i]=0;
            int head=0,tail=0;queue[tail++]=target;mark[target]=1;
            while(head<tail) {
                int j=queue[head++];
                for(int i=0;i<n;++i)if(adj[i*n+j]==a+1 && pos[3*i+a]+dims[3*i+a]==pos[3*j+a] && !mark[i]) {
                    mark[i]=1;queue[tail++]=i;
                }
            }
            int count=0;
            for(int i=0;i<n;++i)for(int j=i+1;j<n;++j) {
                int s=adj[i*n+j]?i:j, d=adj[i*n+j]?j:i;
                if(adj[s*n+d]==a+1 && mark[d] && pos[3*s+a]+dims[3*s+a]==pos[3*d+a])++count;
            }
            if(count) {
                t=pc_draw(m,count);
                for(int i=0;i<n && u<0;++i)for(int j=i+1;j<n;++j) {
                    int s=adj[i*n+j]?i:j, d=adj[i*n+j]?j:i;
                    if(adj[s*n+d]==a+1 && mark[d] && pos[3*s+a]+dims[3*s+a]==pos[3*d+a]) {
                        if(t--==0){u=s;v=d;break;}
                    }
                }
                p[8]=1;++m[PM_GUIDED];
            }
        }
    }
    if(u<0) {
        int t=pc_draw(m,n*(n-1)/2);
        for(int i=0;i<n && u<0;++i)for(int j=i+1;j<n;++j)if(t--==0) {
            u=adj[i*n+j]?i:j;v=adj[i*n+j]?j:i;a=pc_axis(adj,n,i,j);break;
        }
    }
    p[1]=u;p[2]=v;p[3]=a;
    int nu=v,nv=u,na=a;
    if(pc_draw(m,2)) {
        p[7]=1;++m[PM_TRANSFERS];
        int choice=pc_draw(m,4),which=choice/2;
        for(int k=0;k<3;++k)if(k!=a && which--==0){na=k;break;}
        nu=(choice%2)?v:u;nv=(choice%2)?u:v;
        /* Reject iff destination already contains nv -> ... -> nu. */
        for(int i=0;i<n;++i)mark[i]=0;
        int head=0,tail=0;queue[tail++]=nv;mark[nv]=1;
        while(head<tail && !mark[nu]) {
            int i=queue[head++];
            for(int j=0;j<n;++j)if(adj[i*n+j]==na+1 && !mark[j]) {mark[j]=1;queue[tail++]=j;}
        }
        if(mark[nu]){++m[PM_CYCLES];return;}
    }
    p[4]=nu;p[5]=nv;p[6]=na;p[0]=1;
    adj[u*n+v]=0;adj[nu*n+nv]=na+1;
}
PC_INLINE void pc_finish(int n,PC_WRITE int *adj,PC_READ int *dims,
        PC_READ int *profits,PC_READ int *cap,PC_LOCAL int *trial,
        PC_LOCAL PC_UINT *m,PC_LOCAL int *p,int valid,PC_UINT temperature,
        PC_TABLE PC_UINT *acceptance) {
    int take=0,score=0;
    if(!valid) {
        ++m[PM_CYCLES];
        if(p[7] || p[8])++m[PM_ERRORS];
    } else {
        for(int i=0;i<n;++i)if(trial[3*i]<=cap[0]-dims[3*i] && trial[3*i+1]<=cap[1]-dims[3*i+1] && trial[3*i+2]<=cap[2]-dims[3*i+2])score+=profits[i];
        if((PC_UINT)score>=m[PM_SCORE])take=1;
        else {
            PC_ULONG q=((PC_ULONG)(m[PM_SCORE]-(PC_UINT)score)*1048576)/(PC_ULONG)temperature;
            PC_UINT random=pc_rand(m);
            take=q<65536 && random<acceptance[(int)q];
        }
    }
    p[9]=take;p[10]=0;
    if(take) {
        ++m[PM_ACCEPT];m[PM_SCORE]=(PC_UINT)score;
        if((PC_UINT)score>m[PM_BEST]){m[PM_BEST]=(PC_UINT)score;m[PM_BESTSTEP]=m[PM_STEPS];p[10]=1;}
    } else {
        adj[p[4]*n+p[5]]=0;adj[p[1]*n+p[2]]=p[3]+1;
    }
}
