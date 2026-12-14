#define _POSIX_C_SOURCE 200809L
#include <time.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "native_anchor_repair.h"
#define MAX_N 128
typedef struct { uint32_t mt[624]; int index; } RNG;
typedef struct { int assignment[MAX_N],order[MAX_N],orientation[MAX_N],anchor[3*MAX_N]; } State;
typedef struct { int n,cap[3],ids[MAX_N],base[3*MAX_N],options[MAX_N][6][3],counts[MAX_N]; int64_t profits[MAX_N],total; } Instance;
static void mt_init(RNG *r,uint32_t seed){r->mt[0]=seed;for(int i=1;i<624;i++)r->mt[i]=1812433253U*(r->mt[i-1]^(r->mt[i-1]>>30))+(uint32_t)i;r->index=624;}
static void rng_seed(RNG *r,uint64_t seed){
 uint32_t key[2]={(uint32_t)seed,(uint32_t)(seed>>32)};int size=key[1]?2:1;
 mt_init(r,19650218U);int i=1,j=0;
 for(int k=624;k;k--){r->mt[i]=(r->mt[i]^((r->mt[i-1]^(r->mt[i-1]>>30))*1664525U))+key[j]+(uint32_t)j;
  i++;j++;if(i>=624){r->mt[0]=r->mt[623];i=1;}if(j>=size)j=0;}
 for(int k=623;k;k--){r->mt[i]=(r->mt[i]^((r->mt[i-1]^(r->mt[i-1]>>30))*1566083941U))-(uint32_t)i;
  i++;if(i>=624){r->mt[0]=r->mt[623];i=1;}}
 r->mt[0]=0x80000000U;
}
static uint32_t rng_word(RNG *r){
 if(r->index>=624){
  for(int i=0;i<624;i++){uint32_t y=(r->mt[i]&0x80000000U)|(r->mt[(i+1)%624]&0x7fffffffU);
   r->mt[i]=r->mt[(i+397)%624]^(y>>1)^((y&1U)?0x9908b0dfU:0U);}
  r->index=0;
 }
 uint32_t y=r->mt[r->index++];y^=y>>11;y^=(y<<7)&0x9d2c5680U;y^=(y<<15)&0xefc60000U;y^=y>>18;return y;
}
static uint32_t below(RNG *r,uint32_t n){int bits=0;for(uint32_t x=n;x;x>>=1)bits++;uint32_t x;do{x=rng_word(r)>>(32-bits);}while(x>=n);return x;}
static double uniform(RNG *r){uint32_t a=rng_word(r)>>5,b=rng_word(r)>>6;return(a*67108864.0+b)/9007199254740992.0;}
static void initial_state(State *s,const Instance *in,RNG *r){
 memset(s,0,sizeof(*s));int n=in->n;
 for(int i=0;i<n;i++)s->assignment[i]=1+(int)below(r,1);
 for(int i=0;i<n;i++)s->order[i]=i;
 for(int i=n-1;i>0;i--){int j=(int)below(r,(uint32_t)i+1),t=s->order[i];s->order[i]=s->order[j];s->order[j]=t;}
 for(int i=0;i<n;i++)s->orientation[i]=(int)below(r,(uint32_t)in->counts[i]);
 for(int i=0;i<n;i++)for(int a=0;a<3;a++)s->anchor[3*i+a]=(int)below(r,(uint32_t)in->cap[a]+1);
}
static int position(const State *s,int n,int value){for(int i=0;i<n;i++)if(s->order[i]==value)return i;return 0;}
static int propose(State *trial,const State *s,const Instance *in,RNG *r){
 *trial=*s;int n=in->n,move=(int)below(r,6),index=(int)below(r,(uint32_t)n);
 if(move==0){(void)below(r,1);trial->assignment[index]=1-trial->assignment[index];}
 else if(move==1){int a=(int)below(r,3);trial->anchor[3*index+a]=(int)below(r,(uint32_t)in->cap[a]+1);}
 else if(move==2){int a=(int)below(r,3),v=trial->anchor[3*index+a]+(int)below(r,7)-3;trial->anchor[3*index+a]=v<0?0:(v>in->cap[a]?in->cap[a]:v);}
 else if(move==3){int count=in->counts[index];if(count>1){int v=(int)below(r,(uint32_t)count-1);trial->orientation[index]=v>=s->orientation[index]?v+1:v;}else trial->orientation[index]=0;}
 else if(move==4&&n>1){
  int a=(int)below(r,(uint32_t)n),b;
  if(n<=21){int j=(int)below(r,(uint32_t)n-1);b=j==a?n-1:j;}
  else{do{b=(int)below(r,(uint32_t)n);}while(b==a);}
  int ia=position(s,n,a),ib=position(s,n,b);trial->order[ia]=b;trial->order[ib]=a;
 }else if(n>1){int old=position(s,n,index),dest=(int)below(r,(uint32_t)n);
  if(old<dest)for(int j=old;j<dest;j++)trial->order[j]=trial->order[j+1];
  else {for(int j=old;j>dest;j--)trial->order[j]=trial->order[j-1];}
  trial->order[dest]=index;
 }
 return move;
}
static int64_t evaluate(const State *s,const Instance *in,Box *packed,int *count){
 int order[MAX_N],dims[3*MAX_N],k=0;double weights[MAX_N]={0};
 for(int i=0;i<in->n;i++){memcpy(dims+3*i,in->options[i][s->orientation[i]],3*sizeof(int));if(s->assignment[s->order[i]])order[k++]=s->order[i];}
 *count=nd_anchor_pack(k,order,dims,weights,-1,in->cap,s->anchor,packed);int64_t score=0;
 for(int i=0;i<*count;i++)score+=in->profits[packed[i].item];
 return score;
}

#include "native_anchor_sa/src/incremental.h"
#include "native_anchor_sa/src/schedule.h"

/* Reusable in-process engine derived from the validated standalone C port.
   No files, subprocesses, or callbacks in the proposal loop. */
typedef struct {
    Instance in; RNG rng; State current, best; AnchorCache cache;
    int64_t score, best_score; uint64_t steps, accepted;
    AnnealStage plan[MAX_STAGES];
    Plateau plateau;
    int stages, stage, relaxation;
    double start, deadline, next_sample, temperature;
} Anchor;
void *na_create(int n,const int *cap,const int *counts,const int *options,
                const int64_t *profits,uint64_t seed) {
    if(n<1||n>MAX_N)return NULL;
    Anchor *a=calloc(1,sizeof(*a));if(!a)return NULL;
    a->in.n=n;memcpy(a->in.cap,cap,3*sizeof(int));
    for(int i=0;i<n;i++) {
        a->in.counts[i]=counts[i];a->in.profits[i]=profits[i];a->in.total+=profits[i];
        memcpy(a->in.options[i],options+18*i,18*sizeof(int));
    }
    rng_seed(&a->rng,seed);initial_state(&a->current,&a->in,&a->rng);
    anchor_reset(&a->cache,&a->in,&a->current);
    a->score=anchor_current(&a->cache)->profit;
    a->best=a->current;a->best_score=a->score;return a;
}
void na_free(void *p){free(p);}
static inline double monotonic(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* Return zero if a timed proposal crossed the end of the run. */
static inline int step(Anchor *a, double temperature, int timed) {
    State next;
    propose(&next,&a->current,&a->in,&a->rng);
    int changed=memcmp(&next,&a->current,sizeof next)!=0;
    int64_t score=changed ? anchor_trial(&a->cache,&a->in,&a->current,&next)->profit : a->score;
    double delta=(double)(score-a->score);
    int accept=delta>=0 || uniform(&a->rng)<exp(delta/fmax(temperature,1e-12));
    (void)uniform(&a->rng); /* Original zero-cooperation draw. */
    if (timed && monotonic()>a->deadline) return 0;
    if (accept) {
        if(changed){a->current=next;a->score=score;anchor_commit(&a->cache);}
        a->accepted++;
    }
    if(score>a->best_score){a->best=next;a->best_score=score;}
    a->steps++;
    return 1;
}

double na_advance(void *p,int steps,double temperature,double cooling) {
    for(int j=0;j<steps;j++) {
        step(p,temperature,0);
        temperature*=cooling;
    }
    return temperature;
}

double na_start_timed(void *p, double seconds, int relaxation) {
    Anchor *a=p;
    a->relaxation=relaxation;
    if (relaxation) {
        relaxation_plan(a->plan,seconds,a->in.total);
        a->stages=RELAX_BINS;
    } else {
        a->stages=reheating_plan(a->plan,seconds,a->in.total);
    }
    a->stage=0;
    a->plateau=(Plateau){0};
    a->temperature=a->plan[0].target;
    a->start=monotonic();
    a->deadline=a->start+seconds;
    a->next_sample=a->start+a->plan[0].interval;
    return a->temperature;
}

static void update_temperature(Anchor *a, double now) {
    while (a->stage+1<a->stages && now-a->start>=a->plan[a->stage+1].start) {
        const AnnealStage *stage=&a->plan[++a->stage];
        a->temperature=a->relaxation ? stage->target : fmax(a->temperature,stage->target);
        a->plateau=(Plateau){0};
        a->next_sample=now+stage->interval;
    }
    if (!a->relaxation && now>=a->next_sample) {
        plateau_sample(&a->plateau,a->score,&a->temperature);
        a->next_sample=now+a->plan[a->stage].interval;
    }
}

/* Return to Tk regularly for Stop and progress. Sampling and proposals
   stay in C, and time spent publishing snapshots counts toward the limit. */
int na_timed_slice(void *p, double *temperature) {
    Anchor *a=p;
    double now=monotonic(), until=fmin(now+.05,a->deadline);
    while (now<until) {
        update_temperature(a,now);
        if (!step(a,a->temperature,1)) break;
        now=monotonic();
    }
    *temperature=a->temperature;
    return monotonic()<a->deadline;
}
int na_snapshot(void *p,int best,Box *boxes,int *assignment,int *order,uint64_t *stats) {
    Anchor *a=p;State *s=best?&a->best:&a->current;int count;
    evaluate(s,&a->in,boxes,&count);
    for(int i=0;i<count;i++)for(int j=0;j<i;j++)if(overlaps(boxes+i,boxes+j))return -1;
    memcpy(assignment,s->assignment,(size_t)a->in.n*sizeof(int));
    memcpy(order,s->order,(size_t)a->in.n*sizeof(int));
    stats[0]=a->steps;stats[1]=a->accepted;return count;
}
