/* Single-container unweighted AnchorSA only. Include after State, Instance,
   Box and the original evaluate(). Trial writes never change the accepted cache. */
#ifndef ANCHOR_INCREMENTAL_H
#define ANCHOR_INCREMENTAL_H
#include <limits.h>
#include "projections.h"

typedef struct {
    int before; /* number of placed predecessors */
    int index;  /* -1 for a failed placement */
} AnchorEntry;

typedef struct {
    AnchorEntry *entry;
    Box *boxes;
    int count;
    int64_t profit;
} AnchorLayout;

typedef struct {
    AnchorLayout layouts[2];
    int active;
    Projection project;
    AnchorPlanes planes;
    int *states;
    Box *best_boxes;
} AnchorCache;

static void anchor_release(AnchorCache *cache) {
    free(cache->states);
    free(cache->layouts[0].boxes);
    free(cache->layouts[0].entry);
    free(cache->planes.lo[0]);
}

/* The two layouts, archived packing, proposal scratch and states are sized
   once per run. Nothing is allocated or freed in the ordinary SA loop. */
static int anchor_allocate(AnchorCache *cache,const Instance *in,
                           State *current,State *trial,State *best) {
    int n=in->n;
    *cache=(AnchorCache){0};
    cache->project=select_projection(in);
    cache->states=calloc(18*n,sizeof(int));
    cache->layouts[0].boxes=calloc(3*n,sizeof(Box));
    cache->layouts[0].entry=calloc(2*n,sizeof(AnchorEntry));
    int stride=(n+31)&~31;
    int axes=in->planar ? 2 : 3;
    if (cache->project) cache->planes.lo[0]=calloc(2*axes*stride,sizeof(uint16_t));
    if (!cache->states || !cache->layouts[0].boxes || !cache->layouts[0].entry ||
        (cache->project && !cache->planes.lo[0])) {
        anchor_release(cache);
        return 0;
    }
    cache->layouts[1].boxes=cache->layouts[0].boxes+n;
    cache->layouts[1].entry=cache->layouts[0].entry+n;
    cache->best_boxes=cache->layouts[0].boxes+2*n;
    if (cache->project) {
        cache->planes.stride=stride;
        for (int a=0;a<axes;a++) {
            cache->planes.lo[a]=cache->planes.lo[0]+a*stride;
            cache->planes.hi[a]=cache->planes.lo[0]+(a+axes)*stride;
        }
    }
    *current=state_view(cache->states,n);
    *trial=state_view(cache->states+6*n,n);
    *best=state_view(cache->states+12*n,n);
    return 1;
}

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
                          const State *prev,const AnchorLayout *base,AnchorCache *cache) {
    AnchorPlanes *planes=&cache->planes;
    int axes=in->planar ? 2 : 3;
    if (cache->project) memset(planes->hi[0],0,axes*planes->stride*sizeof(uint16_t));
    int max_prior_index=-1;
    int n=0, unchanged=base!=NULL;
    int64_t score=0;
    for (int k=0; k<in->n; ++k) {
        int i=s->order[k];
        if (!s->assignment[i]) continue;
        AnchorEntry *entry=out->entry+i;
        entry->before=n;
        entry->index=-1;
        const int known=unchanged && prev->assignment[i];
        const int idx=known ? base->entry[i].index : -1;
        /* While geometry agrees, n distinct prior indices below n must
           span [0,n). This proves exact prefix-set equality regardless of
           order, including for previously failed placements. */
        if (known && n==base->entry[i].before && max_prior_index<n
            && s->orientation[i]==prev->orientation[i] &&
            !memcmp(s->anchor+3*i,prev->anchor+3*i,3*sizeof(int))) {
            if (idx<0) continue;
            out->boxes[n]=base->boxes[idx];
        } else {
            const int *d=in->items[i].options[s->orientation[i]];
            int p[3];
            memcpy(p,s->anchor+3*i,sizeof p);
            int fits;
            if (!n) {
                p[0]=p[1]=p[2]=0;
                fits=1;
            } else if (cache->project) {
#ifdef ANCHOR_NEON
                fits=in->planar ? project2d_neon(planes,n,p,d) : anchor_project(planes,n,p,d);
#else
                fits=cache->project(planes,n,p,d);
#endif
            } else fits=in->planar ? anchor_slide2d(out->boxes,n,p,d) : anchor_slide(out->boxes,n,p,d);
            if (!fits ||
                p[0]+d[0]>in->cap[0] || p[1]+d[1]>in->cap[1] ||
                (!in->planar && p[2]+d[2]>in->cap[2])) continue;
            out->boxes[n]=(Box){i,p[0],p[1],p[2],d[0],d[1],d[2]};
            /* Once geometry differs, matching IDs alone cannot prove reuse. */
            if (idx<0 || memcmp(out->boxes+n,base->boxes+idx,sizeof(Box)))
                unchanged=0;
        }
        if (cache->project) anchor_insert(planes,n,out->boxes+n);
        if (idx>max_prior_index) max_prior_index=idx;
        entry->index=n++;
        score+=in->items[i].profit;
    }
    out->count=n;
    out->profit=score;
#ifdef ANCHOR_VERIFY
    Box full[in->n]; int count;
    int64_t ref=evaluate(s,in,full,&count);
    if (ref!=score || count!=n || memcmp(full,out->boxes,n*sizeof(Box))) abort();
#endif
}

static inline void anchor_reset(AnchorCache *cache,const Instance *in,const State *s) {
    cache->active=0;
    anchor_decode(in,s,anchor_current(cache),NULL,NULL,cache);
}

static inline AnchorLayout *anchor_trial(AnchorCache *cache,const Instance *in,
                                         const State *current,const State *next) {
    AnchorLayout *trial=&cache->layouts[1-cache->active];
    anchor_decode(in,next,trial,current,anchor_current(cache),cache);
    return trial;
}

static inline void anchor_commit(AnchorCache *cache) {
    cache->active=1-cache->active;
}
#endif
