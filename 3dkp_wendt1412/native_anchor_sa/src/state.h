/* Shared by the standalone solver and the GUI library. */
#ifndef ANCHOR_STATE_H
#define ANCHOR_STATE_H
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "repair_core.h"

#ifndef MAX_N
#define MAX_N 1024
#endif
typedef struct { uint32_t mt[624]; int index; } RNG;
typedef struct { int id, count, options[6][3]; int64_t profit; } AnchorItem;
typedef struct { int n, cap[3]; AnchorItem *items; int64_t total; int planar; } Instance;

/* A unit-depth container alone is insufficient: a genuine 3D item may
   need to rotate onto a different face to fit it. Keep orientation indices
   in permutation order, including for rectangles with a unit side. */
static inline void configure_geometry(Instance *in) {
    in->planar=0;
    if (in->cap[2]!=1) return;
    for (int i=0;i<in->n;i++) if (in->items[i].options[0][2]!=1) return;
    in->planar=1;
    for (int i=0;i<in->n;i++) {
        AnchorItem *item=in->items+i;
        int count=0;
        for (int k=0;k<item->count;k++) {
            if (item->options[k][2]!=1) continue;
            if (count!=k) memcpy(item->options[count],item->options[k],3*sizeof(int));
            ++count;
        }
        item->count=count;
    }
}

/* Each state is a view into 6*n adjacent integers owned by the search. */
typedef struct { int *assignment, *order, *orientation, *anchor; } State;
static inline State state_view(int *p, int n) {
    return (State){p, p+n, p+2*n, p+3*n};
}
static inline void state_copy(State to, State from, int n) {
    memcpy(to.assignment, from.assignment, (size_t)6*n*sizeof(int));
}

/* Preserve the draw order of Python random.Random(int), including no-ops. */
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
 int n=in->n;
 for(int i=0;i<n;i++)s->assignment[i]=1+(int)below(r,1);
 for(int i=0;i<n;i++)s->order[i]=i;
 for(int i=n-1;i>0;i--){int j=(int)below(r,(uint32_t)i+1),t=s->order[i];s->order[i]=s->order[j];s->order[j]=t;}
 for(int i=0;i<n;i++)s->orientation[i]=(int)below(r,(uint32_t)in->items[i].count);
 for(int i=0;i<n;i++){
  for(int a=0;a<(in->planar?2:3);a++)s->anchor[3*i+a]=(int)below(r,(uint32_t)in->cap[a]+1);
  if(in->planar)s->anchor[3*i+2]=0;
 }
}

static inline int position(const State *s, int n, int item) {
    for (int i=0; i<n; ++i) if (s->order[i]==item) return i;
    abort(); /* Initial, proposed and imported orders must be permutations. */
}

/* Trial and current agree between proposals. Commit or undo only the touched
   range. No need to compare or copy the entire state in the proposal loop. */
typedef struct { int move, offset, length; } Change;

static inline void sync_change(State to, State from, Change change) {
    int *dst=to.assignment+change.offset;
    const int *src=from.assignment+change.offset;
    if (change.length==1) *dst=*src;
    else if (change.length) memcpy(dst,src,(size_t)change.length*sizeof(int));
}

static Change propose(State *trial, const Instance *in, RNG *r) {
    int n=in->n, move=(int)below(r,6), i=(int)below(r,(uint32_t)n);
    Change change={move,0,0};
    int *field, value;
    if (move==0) {
        (void)below(r,1);
        field=trial->assignment+i;
        value=1-*field;
    } else if (move==1 || move==2) {
        int a=(int)below(r,in->planar?2:3);
        field=trial->anchor+3*i+a;
        if (move==1) value=(int)below(r,(uint32_t)in->cap[a]+1);
        else {
            value=*field+(int)below(r,7)-3;
            if (value<0) value=0;
            if (value>in->cap[a]) value=in->cap[a];
        }
    } else if (move==3) {
        int count=in->items[i].count;
        if (count==1) return change;
        field=trial->orientation+i;
        value=(int)below(r,(uint32_t)count-1);
        if (value>=*field) ++value;
    } else {
        if (n==1) return change;
        int from, to;
        int *order=trial->order;
        if (move==4) {
            int a=(int)below(r,(uint32_t)n), b;
            if (n<=21) {
                b=(int)below(r,(uint32_t)n-1);
                if (b==a) b=n-1;
            } else {
                do { b=(int)below(r,(uint32_t)n); } while (b==a);
            }
            from=position(trial,n,a);
            to=position(trial,n,b);
            order[from]=b;
            order[to]=a;
        } else {
            from=position(trial,n,i);
            to=(int)below(r,(uint32_t)n);
            if (from==to) return change;
            if (from<to) memmove(order+from,order+from+1,(size_t)(to-from)*sizeof(int));
            else memmove(order+to+1,order+to,(size_t)(from-to)*sizeof(int));
            order[to]=i;
        }
        change.offset=n+(from<to ? from : to);
        change.length=abs(to-from)+1;
        return change;
    }
    if (*field!=value) {
        change.offset=(int)(field-trial->assignment);
        change.length=1;
        *field=value;
    }
    return change;
}

/* Independent, full-width reference for exchange imports and verification. */
static inline int64_t evaluate(const State *s,const Instance *in,Box *packed,int *count) {
    int order[in->n], dims[3*in->n], k=0;
    double weights[in->n];
    memset(weights,0,sizeof weights);
    for (int i=0;i<in->n;i++) {
        memcpy(dims+3*i,in->items[i].options[s->orientation[i]],3*sizeof(int));
        if (s->assignment[s->order[i]]) order[k++]=s->order[i];
    }
    *count=nd_anchor_pack(k,order,dims,weights,-1,in->cap,s->anchor,packed);
    int64_t score=0;
    for (int i=0;i<*count;i++) score+=in->items[packed[i].item].profit;
    return score;
}
#endif
