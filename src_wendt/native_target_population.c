#include "native_rotation_population.c"
#include "segment_core.h"
#include "target_core.h"

static void tg_toggle(int n,int *g,const int *member,int blocker){
    for(int j=0;j<n;++j)if(member[j]){
        int old=g[blocker*n+j];g[blocker*n+j]=g[j*n+blocker];g[j*n+blocker]=old;
    }
}
static void tg_propose(int n,int *g,const int *d,const int *profits,const int *cap,
        int *pos,uint32_t *m,int *scratch,int *p,int *s,uint64_t *c,int *member){
    int *weights=scratch,*mark=scratch+n,*queue=scratch+2*n,*ranks=scratch+3*n;
    int total=0;
    for(int i=0;i<n;++i){weights[i]=tg_weight(i,d,profits,cap,pos);total+=weights[i];}
    if(!total){++c[10];return;}
    for(int attempt=0;attempt<4;++attempt){
        tg_draw(n,d,cap,pos,weights,total,m,s,c);int axis=s[2],target=s[1];
        for(int i=0;i<n;++i){mark[i]=0;ranks[i]=tg_rank(n,i,pos,axis);}
        int head=0,tail=0;mark[target]=1;queue[tail++]=target;
        while(head<tail){int j=queue[head++];for(int i=0;i<n;++i)
            if(g[i*n+j]==axis+1 && pos[3*i+axis]+d[3*i+axis]==pos[3*j+axis] && !mark[i]){mark[i]=1;queue[tail++]=i;}}
        int eligible[128],count=0;
        for(int i=0;i<n;++i){eligible[i]=tg_cut(n,i,target,axis,g,ranks,mark);count+=eligible[i]>=0;}
        if(!count)continue;
        int chosen=pc_draw(m,count),blocker=-1;
        for(int i=0;i<n;++i)if(eligible[i]>=0 && chosen--==0){blocker=i;break;}
        s[3]=blocker;s[4]=eligible[blocker];s[5]=0;
        for(int j=0;j<n;++j){member[j]=g[blocker*n+j]==axis+1 && ranks[j]<=s[4];s[5]+=member[j];}
        if(s[5]<2){++c[6];++m[PM_ERRORS];return;}
        tg_toggle(n,g,member,blocker);p[0]=1;++c[1];c[4]+=s[5];return;
    }
    ++c[11];
}
/* Exported for independent Python proposal-selection and transform checks. */
int tg_debug(int n,int *g,int *d,int *profits,int *cap,int *pos,uint32_t *m,int *s,uint64_t *c){
    int scratch[4*128],p[11]={0},member[128];s[3]=-1;
    tg_propose(n,g,d,profits,cap,pos,m,scratch,p,s,c,member);return p[0];
}
int tg_run(int n,int batch,int steps,int rotation_percent,int percent,
        int *adj,int *pos,int *best_adj,int *best_pos,uint32_t *meta,
        int *dims,int *best_dims,const int *options,const int *counts,
        const int *profits,const int *cap,const uint32_t *acceptance,
        const uint32_t *schedule,uint64_t *counters,int schedule_count){
    if(n<1 || n>128 || batch<1 || steps<0 || rotation_percent<0 || percent<0 || rotation_percent+percent>100 || schedule_count<1)return -1;
    for(int b=0;b<batch;++b){
        int *g=adj+(size_t)b*n*n,*pos_b=pos+(size_t)b*3*n,*d=dims+(size_t)b*3*n;
        uint32_t *m=meta+(size_t)b*12;uint64_t *c=counters+b*TC_COUNT;
        int scratch[4*128],proposal[11],trial[3*128],rotation[5],target[6],member[128];
        for(int step=0;step<steps;++step){
            uint32_t temp=schedule[m[PM_STEPS]<(uint32_t)schedule_count?m[PM_STEPS]:schedule_count-1];
            tg_select(percent,rotation_percent,n,d,options,counts,m,proposal,rotation,target,c);
            if(target[0])tg_propose(n,g,d,profits,cap,pos_b,m,scratch,proposal,target,c,member);
            else if(!rotation[0])pc_propose(n,g,d,profits,cap,pos_b,m,scratch,proposal);
            if(!proposal[0])continue;
            int valid=decode_population(n,g,d,trial),score=0;
            if(valid)for(int i=0;i<n;++i)if(trial[3*i]<=cap[0]-d[3*i] && trial[3*i+1]<=cap[1]-d[3*i+1] && trial[3*i+2]<=cap[2]-d[3*i+2])score+=profits[i];
            if(target[0]){
                tg_finish(m,proposal,c,target,pos_b,trial,d,cap,valid,score,temp,acceptance);
                if(!proposal[9])tg_toggle(n,g,member,target[3]);
            }else if(rotation[0])rp_finish(d,m,proposal,rotation,valid,score,temp,acceptance);
            else pc_finish(n,g,d,profits,cap,trial,m,proposal,valid,temp,acceptance);
            if(proposal[9])memcpy(pos_b,trial,3*(size_t)n*sizeof(int));
            if(proposal[10]){
                memcpy(best_adj+(size_t)b*n*n,g,(size_t)n*n*sizeof(int));
                memcpy(best_pos+(size_t)b*n*3,pos_b,(size_t)n*3*sizeof(int));
                memcpy(best_dims+(size_t)b*n*3,d,(size_t)n*3*sizeof(int));
            }
        }
    }
    return 0;
}
