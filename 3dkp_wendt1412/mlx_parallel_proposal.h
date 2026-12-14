/* Cooperative variants. RNG draws and lexicographic choices retain CPU ordering.
   Stages: 1 selection; 2 also score/convergence; 3 also dense frontiers;
   4 replaces dense frontier tests with per-query bitsets.
   ctl[0:3] hold selected u/v/axis, then proposed new u/v/axis;
   ctl[3] is the guided-mode flag, ctl[4] the weight sum, ctl[5] the target.
   Frontier membership order may differ from BFS; the closure and ordered
   eligible-edge selection remain identical. All barriers are group-uniform. */
inline int pg_sum(int value,uint tid,uint width,threadgroup int *reduce) {
    reduce[tid]=value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint stride=width/2;stride>0;stride/=2) {
        if(tid<stride)reduce[tid]+=reduce[tid+stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    int result=reduce[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}
inline void pg_traverse(int n,device int *adj,const threadgroup int *pos,
        const threadgroup int *dims,int axis,int root,int stop,int binding,
        uint tid,uint width,int stage,threadgroup int *mark,threadgroup int *frontier,
        threadgroup int *next,threadgroup int *reduce,threadgroup uint *masks) {
    int words=(n+31)/32;
    for(int i=tid;i<n;i+=width)mark[i]=frontier[i]=(i==root);
    if(stage>=4) {
        // Each row lists nodes whose presence in the frontier discovers this node.
        for(int k=tid;k<n*words;k+=width) {
            int i=k/words,w=k%words;uint bits=0;
            for(int b=0;b<32;++b) {
                int j=w*32+b;if(j>=n)break;
                bool edge=binding ? adj[i*n+j]==axis+1 && pos[3*i+axis]+dims[3*i+axis]==pos[3*j+axis]
                                  : adj[j*n+i]==axis+1;
                if(edge)bits|=uint(1)<<b;
            }
            masks[k]=bits;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(int round=0;round<n;++round) {
        if(stage>=4) {
            for(int w=tid;w<words;w+=width) {
                uint bits=0;
                for(int b=0;b<32 && 32*w+b<n;++b)if(frontier[32*w+b])bits|=uint(1)<<b;
                masks[n*words+w]=bits;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        int found=0;
        for(int i=tid;i<n;i+=width) {
            int hit=0;
            if(!mark[i]) {
                if(stage>=4) {
                    for(int w=0;w<words;++w)hit|=(masks[i*words+w]&masks[n*words+w])!=0;
                } else {
                    for(int j=0;j<n;++j)if(frontier[j]) {
                        bool edge=binding ? adj[i*n+j]==axis+1 && pos[3*i+axis]+dims[3*i+axis]==pos[3*j+axis]
                                          : adj[j*n+i]==axis+1;
                        if(edge){hit=1;break;}
                    }
                }
            }
            next[i]=hit;found+=hit;
        }
        int count=pg_sum(found,tid,width,reduce);
        for(int i=tid;i<n;i+=width){mark[i]|=next[i];frontier[i]=next[i];}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!count || (stop>=0 && mark[stop]))break;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
PC_INLINE void pg_propose(int n, PC_WRITE int *adj, PC_READ int *dims,
        PC_READ int *profits, PC_READ int *cap, PC_LOCAL int *pos,
        PC_LOCAL PC_UINT *m, PC_LOCAL int *scratch, PC_LOCAL int *p, uint tid, uint width, int stage, PC_LOCAL int *ctl, PC_LOCAL int *reduce, PC_LOCAL uint *masks) {
    if(tid==0) {
        for(int k=0;k<11;++k)p[k]=0;
        ++m[PM_STEPS];ctl[0]=-1;ctl[1]=-1;ctl[2]=-1;
        ctl[3]=n>1 && pc_draw(m,10)<8;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(n<2)return;
    PC_LOCAL int *weights=scratch;
    PC_LOCAL int *mark=scratch+n;
    PC_LOCAL int *queue=scratch+2*n;
    if(ctl[3]) {
        for(int i=tid;i<n;i+=width) {
            int sum=0,fit=1;
            for(int k=0;k<3;++k) {sum+=pc_excess(pos[3*i+k],dims[3*i+k],cap[k]);if(dims[3*i+k]>cap[k])fit=0;}
            int w=0;
            if(sum>0 && fit && profits[i]>0) {
                w=(int)(((PC_ULONG)profits[i]*4096)/(4096+(PC_ULONG)sum));
                if(w<1)w=1;
            }
            weights[i]=w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid==0) {ctl[4]=0;for(int i=0;i<n;++i)ctl[4]+=weights[i];}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(ctl[4]>0) {
            if(tid==0) {
            int t=pc_draw(m,ctl[4]),target=n-1;
            for(int i=0;i<n;++i) {if(t<weights[i]){target=i;break;}t-=weights[i];}
            int e0=pc_excess(pos[3*target],dims[3*target],cap[0]);
            int e1=pc_excess(pos[3*target+1],dims[3*target+1],cap[1]);
            int e2=pc_excess(pos[3*target+2],dims[3*target+2],cap[2]);
            t=pc_draw(m,e0+e1+e2);int a=t<e0?0:(t<e0+e1?1:2);ctl[2]=a;ctl[5]=target;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int a=ctl[2],target=ctl[5];
            if(stage>=3) {pg_traverse(n,adj,pos,dims,a,target,-1,1,tid,width,stage,mark,queue,scratch+3*n,reduce,masks);}
            else if(tid==0) {
            for(int i=0;i<n;++i)mark[i]=0;
            int head=0,tail=0;queue[tail++]=target;mark[target]=1;
            while(head<tail) {
                int j=queue[head++];
                for(int i=0;i<n;++i)if(adj[i*n+j]==a+1 && pos[3*i+a]+dims[3*i+a]==pos[3*j+a] && !mark[i]) {
                    mark[i]=1;queue[tail++]=i;
                }
            }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(int i=tid;i<n;i+=width) {
                int count=0;
                for(int j=i+1;j<n;++j) {
                int s=adj[i*n+j]?i:j, d=adj[i*n+j]?j:i;
                if(adj[s*n+d]==a+1 && mark[d] && pos[3*s+a]+dims[3*s+a]==pos[3*d+a])++count;
            }
                weights[i]=count;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(tid==0) {
            int count=0;for(int i=0;i<n;++i)count+=weights[i];
            if(count) {
                int t=pc_draw(m,count),row=0;
                while(t>=weights[row])t-=weights[row++];
                int i=row;
                for(int j=i+1;j<n;++j) {
                    int s=adj[i*n+j]?i:j, d=adj[i*n+j]?j:i;
                    if(adj[s*n+d]==a+1 && mark[d] && pos[3*s+a]+dims[3*s+a]==pos[3*d+a]) {
                        if(t--==0){ctl[0]=s;ctl[1]=d;break;}
                    }
                }
                p[8]=1;++m[PM_GUIDED];
            }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0) {
    int u=ctl[0],v=ctl[1],a=ctl[2];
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
    }
    ctl[0]=nu;ctl[1]=nv;ctl[2]=na;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int nu=ctl[0],nv=ctl[1],na=ctl[2];
    if(p[7]) {
        if(stage>=3)pg_traverse(n,adj,pos,dims,na,nv,nu,0,tid,width,stage,mark,queue,scratch+3*n,reduce,masks);
        else if(tid==0) {
        /* Reject iff destination already contains nv -> ... -> nu. */
        for(int i=0;i<n;++i)mark[i]=0;
        int head=0,tail=0;queue[tail++]=nv;mark[nv]=1;
        while(head<tail && !mark[nu]) {
            int i=queue[head++];
            for(int j=0;j<n;++j)if(adj[i*n+j]==na+1 && !mark[j]) {mark[j]=1;queue[tail++]=j;}
        }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(mark[nu]){if(tid==0)++m[PM_CYCLES];return;}
    }
    if(tid==0) {
    p[4]=nu;p[5]=nv;p[6]=na;p[0]=1;
    adj[p[1]*n+p[2]]=0;adj[nu*n+nv]=na+1;
    }
}
PC_INLINE void pg_finish(int n,PC_WRITE int *adj,PC_READ int *dims,
        PC_READ int *profits,PC_READ int *cap,PC_LOCAL int *trial,
        PC_LOCAL PC_UINT *m,PC_LOCAL int *p,int valid,PC_UINT temperature,
        PC_TABLE PC_UINT *acceptance,int score) {
    int take=0;
    if(!valid) {
        ++m[PM_CYCLES];
        if(p[7] || p[8])++m[PM_ERRORS];
    } else {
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
