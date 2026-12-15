/* Single-container unweighted AnchorSA only. Include after State, Instance,
   Box and the original evaluate(). Trial writes never change the accepted cache. */
#ifndef ANCHOR_INCREMENTAL_H
#define ANCHOR_INCREMENTAL_H
#include <limits.h>
#include "projections.h"

#define ANCHOR_MASK_WORDS ((MAX_N + 63) / 64)

typedef struct {
    uint64_t before[MAX_N][ANCHOR_MASK_WORDS]; /* preceding placed item IDs */
    int index[MAX_N];           /* -1 means the assigned item failed to fit */
    Box boxes[MAX_N];
    int count;
    int64_t profit;
} AnchorLayout;

typedef struct {
    AnchorLayout layouts[2];
    int active, compact;
} AnchorCache;

static inline AnchorLayout *anchor_current(AnchorCache *cache) {
    return &cache->layouts[cache->active];
}

/* Project onto the two transverse axes. A slide in x needs no second x
   scan: the same obstacles give exactly the same extrema at the new x.
   Slides in y or z still restart from x. */
#define ANCHOR_SCAN(X,Y,Z,A,B,C) do {                                      \
    for (int j=0; j<n; ++j) {                                               \
        const Box *q=boxes+j;                                                \
        if (q->Y>=p[B]+d[B] || q->Y+q->d##Y<=p[B] ||                         \
            q->Z>=p[C]+d[C] || q->Z+q->d##Z<=p[C]) continue;                \
        int far=q->X+q->d##X;                                                \
        if (far<=p[A]) { if (far>lo) lo=far; }                               \
        else if (q->X<hi) hi=q->X;                                           \
    }                                                                         \
} while (0)

static inline int anchor_slide(const Box *boxes,int n,int p[3],const int *d) {
    for (int axis=0; axis<3;) {
        int lo=0, hi=INT_MAX;
        if (axis==0) ANCHOR_SCAN(x,y,z,0,1,2);
        else if (axis==1) ANCHOR_SCAN(y,x,z,1,0,2);
        else ANCHOR_SCAN(z,x,y,2,0,1);
        if (hi-lo<d[axis]) return 0;
        if (p[axis]>lo) {
            p[axis]=lo;
            axis=axis==0 ? 1 : 0;
        } else ++axis;
    }
    return 1;
}
#undef ANCHOR_SCAN

static void anchor_decode(const Instance *in,const State *s,AnchorLayout *out,
                          const State *prev,const AnchorLayout *base,int compact) {
#ifdef ANCHOR_VECTORS
    AnchorPlanes planes={0};
#else
    (void)compact;
#endif
    uint64_t mask[ANCHOR_MASK_WORDS]={0};
    int n=0, unchanged=base!=NULL;
    int64_t score=0;
    for (int k=0; k<in->n; ++k) {
        int i=s->order[k];
        if (!s->assignment[i]) continue;
        memcpy(out->before[i],mask,sizeof mask);
        out->index[i]=-1;
        const int known=unchanged && prev->assignment[i];
        const int idx=known ? base->index[i] : -1;
        /* Extrema depend on the set of preceding boxes, not their order.
           A failed placement can be reused under the same conditions. */
        if (known && !memcmp(mask,base->before[i],sizeof mask)
            && s->orientation[i]==prev->orientation[i] &&
            !memcmp(s->anchor+3*i,prev->anchor+3*i,3*sizeof(int))) {
            if (idx<0) continue;
            out->boxes[n]=base->boxes[idx];
        } else {
            const int *d=in->options[i][s->orientation[i]];
            int p[3];
            memcpy(p,s->anchor+3*i,sizeof p);
            int fits;
#ifdef ANCHOR_VECTORS
            if (compact) fits=anchor_project(&planes,n,p,d);
            else
#endif
                fits=anchor_slide(out->boxes,n,p,d);
            if (!fits ||
                p[0]+d[0]>in->cap[0] || p[1]+d[1]>in->cap[1] ||
                p[2]+d[2]>in->cap[2]) continue;
            out->boxes[n]=(Box){i,p[0],p[1],p[2],d[0],d[1],d[2]};
            /* Once geometry differs, matching IDs alone cannot prove reuse. */
            if (idx<0 || memcmp(out->boxes+n,base->boxes+idx,sizeof(Box)))
                unchanged=0;
        }
#ifdef ANCHOR_VECTORS
        if (compact) anchor_insert(&planes,n,out->boxes+n);
#endif
        mask[i>>6] |= UINT64_C(1)<<(i&63);
        out->index[i]=n++;
        score+=in->profits[i];
    }
    out->count=n;
    out->profit=score;
#ifdef ANCHOR_VERIFY
    Box full[MAX_N]; int count;
    int64_t ref=evaluate(s,in,full,&count);
    if (ref!=score || count!=n || memcmp(full,out->boxes,n*sizeof(Box))) abort();
#endif
}

static inline void anchor_reset(AnchorCache *cache,const Instance *in,const State *s) {
    cache->active=0;
    cache->compact=0;
#ifdef ANCHOR_VECTORS
    /* Every coordinate and anchor+edge must fit in uint16_t. */
    cache->compact=in->n<=64;
    for (int a=0;a<3;a++) {
        if (in->cap[a]>INT16_MAX) cache->compact=0;
        for (int i=0;i<in->n;i++)
            if (in->options[i][0][a]>INT16_MAX) cache->compact=0;
    }
#endif
    anchor_decode(in,s,anchor_current(cache),NULL,NULL,cache->compact);
}

static inline AnchorLayout *anchor_trial(AnchorCache *cache,const Instance *in,
                                         const State *current,const State *next) {
    AnchorLayout *trial=&cache->layouts[1-cache->active];
    anchor_decode(in,next,trial,current,anchor_current(cache),cache->compact);
    return trial;
}

static inline void anchor_commit(AnchorCache *cache) {
    cache->active=1-cache->active;
}
#endif
