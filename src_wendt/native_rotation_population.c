/* Reuse the untouched fixed-orientation CPU decoder and graph policy. */
#include "native_transfer_population.c"
#include "rotation_core.h"

int rp_run(int n,int batch,int steps,int rotation_percent,int *adj,int *pos,
        int *best_adj,int *best_pos,uint32_t *meta,int *dims,int *best_dims,
        const int *options,const int *counts,const int *profits,const int *cap,
        const uint32_t *acceptance,const uint32_t *schedule,int schedule_count) {
    if(n<1 || n>128 || batch<1 || steps<0 || rotation_percent<0 || rotation_percent>100 || schedule_count<1)return -1;
    for(int b=0;b<batch;++b){
        int *g=adj+(size_t)b*n*n,*p=pos+(size_t)b*3*n,*d=dims+(size_t)b*3*n;
        uint32_t *m=meta+(size_t)b*12;
        int scratch[3*256],proposal[11],trial[3*256],rotation[5];
        for(int s=0;s<steps;++s){
            uint32_t temp=schedule[m[PM_STEPS]<(uint32_t)schedule_count?m[PM_STEPS]:schedule_count-1];
            rp_propose(n,d,options,counts,m,proposal,rotation,rotation_percent);
            if(!rotation[0])pc_propose(n,g,d,profits,cap,p,m,scratch,proposal);
            if(!proposal[0])continue;
            int valid=decode_population(n,g,d,trial);
            if(rotation[0]){
                int score=0;
                if(valid)for(int i=0;i<n;++i)if(trial[3*i]<=cap[0]-d[3*i] && trial[3*i+1]<=cap[1]-d[3*i+1] && trial[3*i+2]<=cap[2]-d[3*i+2])score+=profits[i];
                rp_finish(d,m,proposal,rotation,valid,score,temp,acceptance);
            }else pc_finish(n,g,d,profits,cap,trial,m,proposal,valid,temp,acceptance);
            if(proposal[9])memcpy(p,trial,3*(size_t)n*sizeof(int));
            if(proposal[10]){
                memcpy(best_adj+(size_t)b*n*n,g,(size_t)n*n*sizeof(int));
                memcpy(best_pos+(size_t)b*n*3,p,(size_t)n*3*sizeof(int));
                memcpy(best_dims+(size_t)b*n*3,d,(size_t)n*3*sizeof(int));
            }
        }
    }
    return 0;
}
