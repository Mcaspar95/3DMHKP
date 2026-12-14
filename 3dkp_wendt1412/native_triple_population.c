/* Native implementation of critical_triple_sa.propose and population SA.
   CPython MT19937/random sampling semantics retained for trajectory parity. */
#include <stdint.h>
#include <string.h>
#include <math.h>
#define NT_MAX 128
static uint32_t nt_word(uint32_t *r) {
    if(r[624]>=624) {
        for(int k=0;k<624;++k) {
            uint32_t y=(r[k]&0x80000000u)|(r[(k+1)%624]&0x7fffffffu);
            r[k]=r[(k+397)%624]^(y>>1)^((y&1u)?0x9908b0dfu:0);
        }
        r[624]=0;
    }
    uint32_t y=r[r[624]++];y^=y>>11;y^=(y<<7)&0x9d2c5680u;y^=(y<<15)&0xefc60000u;y^=y>>18;return y;
}
static double nt_random(uint32_t *r) {
    uint32_t a=nt_word(r)>>5,b=nt_word(r)>>6;
    return (a*67108864.0+b)/9007199254740992.0;
}
static int nt_below(uint32_t *r,int n) {
    int bits=0;for(unsigned v=(unsigned)n;v;v>>=1)++bits;
    uint32_t v;do{v=nt_word(r)>>(32-bits);}while(v>=(uint32_t)n);return (int)v;
}
static void nt_ranks(int n,const int *seq,int *rank) {
    for(int a=0;a<3;++a)for(int j=0;j<n;++j)rank[a*n+seq[a*n+j]]=j;
}
static int nt_axis(int n,const int *r,int u,int v) {
    int a=r[u]<r[v],c=r[2*n+u]<r[2*n+v];return a&&!c?0:c&&!a?1:2;
}
static int nt_relation(int n,const int *r,int i,int j) {
    int reverse=r[n+i]>r[n+j];
    return 3*reverse+nt_axis(n,r,reverse?j:i,reverse?i:j);
}
static void nt_swap(int n,int *seq,int *rank,int i,int j,int mask) {
    for(int a=0;a<3;++a)if(mask&(1<<a)) {
        int u=rank[a*n+i],v=rank[a*n+j];seq[a*n+u]=j;seq[a*n+v]=i;rank[a*n+i]=v;rank[a*n+j]=u;
    }
}
static void nt_decode(int n,const int *seq,const int *rank,const int *dims,int *pos) {
    memset(pos,0,(size_t)3*n*sizeof(int));
    for(int k=0;k<n;++k) {
        int v=seq[n+k];
        for(int j=0;j<k;++j) {
            int u=seq[n+j],a=nt_axis(n,rank,u,v),end=pos[3*u+a]+dims[3*u+a];
            if(end>pos[3*v+a])pos[3*v+a]=end;
        }
    }
}
static void nt_propose(int n,int *seq,int *rank,const int *dims,const int *profit,const int *cap,const int *pos,uint32_t *rng,int *out) {
    out[0]=out[1]=out[2]=out[3]=0;if(n<2)return;
    if(nt_random(rng)<.8) {
        double weights[NT_MAX],excess[3*NT_MAX],total=0;int targets[NT_MAX],count=0;
        for(int k=0;k<n;++k) {
            int i=seq[n+k],fit=1;double sum=0,e[3];
            for(int a=0;a<3;++a) {e[a]=fmax(0.0,((double)pos[3*i+a]+dims[3*i+a]-cap[a])/cap[a]);sum+=e[a];if(dims[3*i+a]>cap[a])fit=0;}
            if(sum>0 && fit && profit[i]>0) {
                targets[count]=i;for(int a=0;a<3;++a)excess[3*count+a]=e[a];
                total+=(double)profit[i]/(1+sum);weights[count++]=total;
            }
        }
        if(count) {
            double t=nt_random(rng)*total;int k=0;while(k<count-1 && t>=weights[k])++k;
            int target=targets[k];double *e=excess+3*k;t=nt_random(rng)*(e[0]+e[1]+e[2]);int axis=t<e[0]?0:t<e[0]+e[1]?1:2;
            int mark[NT_MAX]={0};mark[target]=1;
            for(int q=rank[n+target];q>=0;--q) {
                int v=seq[n+q];if(!mark[v])continue;
                for(int p=0;p<q;++p) {int u=seq[n+p];if(nt_axis(n,rank,u,v)==axis && pos[3*u+axis]+dims[3*u+axis]==pos[3*v+axis])mark[u]=1;}
            }
            int edges=0;
            for(int u=0;u<n;++u)for(int v=0;v<n;++v)if(mark[v] && rank[n+u]<rank[n+v] && nt_axis(n,rank,u,v)==axis && pos[3*u+axis]+dims[3*u+axis]==pos[3*v+axis])++edges;
            if(edges) {
                int choice=nt_below(rng,edges),i=-1,j=-1;
                for(int u=0;u<n && i<0;++u)for(int v=0;v<n;++v)if(mark[v] && rank[n+u]<rank[n+v] && nt_axis(n,rank,u,v)==axis && pos[3*u+axis]+dims[3*u+axis]==pos[3*v+axis]) {
                    if(choice--==0){i=u;j=v;break;}
                }
                int original=nt_relation(n,rank,i,j),masks[7],options=0;
                for(int mask=1;mask<8;++mask) {
                    nt_swap(n,seq,rank,i,j,mask);int other=nt_relation(n,rank,i,j);nt_swap(n,seq,rank,i,j,mask);
                    if(other!=original)masks[options++]=mask;
                }
                out[0]=i;out[1]=j;out[2]=masks[nt_below(rng,options)];out[3]=1;return;
            }
        }
    }
    int i=nt_below(rng,n),j;
    if(n<=21) {j=nt_below(rng,n-1);if(j==i)j=n-1;} // random.sample's small-pool branch
    else {do{j=nt_below(rng,n);}while(j==i);}
    out[0]=i;out[1]=j;out[2]=1+nt_below(rng,7);
}
int nt_run(int n,int batch,int steps,int *seq,int *pos,int *best_seq,int *best_pos,uint32_t *meta,uint32_t *rng,const int *dims,const int *profits,const int *cap,const uint32_t *schedule,int schedule_count) {
    if(n<1 || n>NT_MAX || steps<0 || batch<1 || schedule_count<1)return -1;
    for(int b=0;b<batch;++b) {
        int *s=seq+(size_t)b*3*n,*p=pos+(size_t)b*3*n,rank[3*NT_MAX],trial[3*NT_MAX],move[4];
        uint32_t *m=meta+b*10,*r=rng+b*625;nt_ranks(n,s,rank);
        for(int step=0;step<steps;++step) {
            uint32_t tq=schedule[m[3]<(uint32_t)schedule_count?m[3]:schedule_count-1];
            nt_propose(n,s,rank,dims,profits,cap,p,r,move);++m[3];m[6]+=move[3];
            nt_swap(n,s,rank,move[0],move[1],move[2]);nt_decode(n,s,rank,dims,trial);
            int score=0;for(int i=0;i<n;++i)if(trial[3*i]<=cap[0]-dims[3*i] && trial[3*i+1]<=cap[1]-dims[3*i+1] && trial[3*i+2]<=cap[2]-dims[3*i+2])score+=profits[i];
            int take=(uint32_t)score>=m[1];if(!take)take=nt_random(r)<exp(((double)score-m[1])/(tq/1024.0));
            if(take) {
                ++m[4];m[1]=score;memcpy(p,trial,(size_t)3*n*sizeof(int));
                if((uint32_t)score>m[2]) {m[2]=score;m[9]=m[3];memcpy(best_seq+(size_t)b*3*n,s,(size_t)3*n*sizeof(int));memcpy(best_pos+(size_t)b*3*n,p,(size_t)3*n*sizeof(int));}
            } else nt_swap(n,s,rank,move[0],move[1],move[2]);
        }
    }
    return 0;
}
