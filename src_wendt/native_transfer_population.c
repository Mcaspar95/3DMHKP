#include <stdint.h>
#include <string.h>
#define PC_INLINE static inline
#define PC_UINT uint32_t
#define PC_ULONG uint64_t
#define PC_READ const
#define PC_TABLE const
#define PC_WRITE
#define PC_LOCAL
#include "transfer_population_core.h"

static int decode_population(int n,const int *adj,const int *dims,int *pos) {
    int degree[256],queue[256];
    memset(pos,0,3*(size_t)n*sizeof(int));
    for(int a=0;a<3;++a) {
        for(int j=0;j<n;++j) {degree[j]=0;for(int i=0;i<n;++i)degree[j]+=adj[i*n+j]==a+1;}
        int head=0,tail=0;
        for(int i=0;i<n;++i)if(!degree[i])queue[tail++]=i;
        while(head<tail) {
            int i=queue[head++],end=pos[3*i+a]+dims[3*i+a];
            for(int j=0;j<n;++j)if(adj[i*n+j]==a+1) {
                if(end>pos[3*j+a])pos[3*j+a]=end;
                if(--degree[j]==0)queue[tail++]=j;
            }
        }
        if(tail<n)return 0;
    }
    return 1;
}
int tp_run(int n,int batch,int steps,uint32_t temperature,int *adj,int *pos,
    int *best_adj,int *best_pos,uint32_t *meta,const int *dims,const int *profits,
    const int *cap,const uint32_t *acceptance,const uint32_t *schedule,int schedule_count) {
    if(n<1 || n>256 || steps<0 || !temperature)return -1;
    for(int b=0;b<batch;++b) {
        int *g=adj+(size_t)b*n*n,*p=pos+(size_t)b*n*3;
        uint32_t *m=meta+(size_t)b*PM_SIZE;
        int scratch[3*256],proposal[11],trial[3*256];
        for(int s=0;s<steps;++s) {
            uint32_t temp=temperature;
            if(schedule_count>0)temp=schedule[m[PM_STEPS]<(uint32_t)schedule_count?m[PM_STEPS]:schedule_count-1];
            pc_propose(n,g,dims,profits,cap,p,m,scratch,proposal);
            if(!proposal[0])continue;
            int valid=decode_population(n,g,dims,trial);
            pc_finish(n,g,dims,profits,cap,trial,m,proposal,valid,temp,acceptance);
            if(proposal[9])memcpy(p,trial,3*(size_t)n*sizeof(int));
            if(proposal[10]) {
                memcpy(best_adj+(size_t)b*n*n,g,(size_t)n*n*sizeof(int));
                memcpy(best_pos+(size_t)b*n*3,p,(size_t)n*3*sizeof(int));
            }
        }
    }
    return 0;
}
