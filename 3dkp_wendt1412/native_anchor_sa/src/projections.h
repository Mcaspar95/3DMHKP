/* Optional acceleration for small integral coordinates. The build always
   retains the full-width scalar path. No unaligned type punning. */
#ifndef ANCHOR_PROJECTIONS_H
#define ANCHOR_PROJECTIONS_H
#if !defined(ANCHOR_SCALAR) && (defined(__AVX512BW__) || (defined(__aarch64__) && defined(__ARM_NEON)))
#define ANCHOR_VECTORS 1
typedef struct {
    uint16_t lo[3][MAX_N], hi[3][MAX_N];
} AnchorPlanes;

static inline void anchor_insert(AnchorPlanes *planes,int n,const Box *q) {
    planes->lo[0][n]=q->x; planes->hi[0][n]=q->x+q->dx;
    planes->lo[1][n]=q->y; planes->hi[1][n]=q->y+q->dy;
    planes->lo[2][n]=q->z; planes->hi[2][n]=q->z+q->dz;
}

#ifdef __AVX512BW__
#include <immintrin.h>
/* Track the boxes overlapping each 1-D interval as a bit set. Only the
   interval on the axis that just moved needs to be recomputed. */
static inline uint64_t anchor_intervals(const AnchorPlanes *v,int n,int a,int p,int d) {
    __m512i lo=_mm512_set1_epi16((short)p), hi=_mm512_set1_epi16((short)(p+d));
    uint64_t result=0;
    for(int j=0;j<n;j+=32) {
        __mmask32 mask=_mm512_cmplt_epu16_mask(_mm512_loadu_si512(v->lo[a]+j),hi);
        mask=_mm512_mask_cmpgt_epu16_mask(mask,_mm512_loadu_si512(v->hi[a]+j),lo);
        result|=(uint64_t)mask<<j;
    }
    return result;
}

static inline int anchor_project(const AnchorPlanes *v,int n,int *p,const int *d) {
    /* At most 63 predecessors in a trial with <=64 items. */
    uint64_t valid=(UINT64_C(1)<<n)-1;
    uint64_t mask[3];
    for(int a=0;a<3;a++) mask[a]=anchor_intervals(v,n,a,p[a],d[a]);
    for(int a=0;a<3;) {
        uint64_t hits=valid & mask[(a+1)%3] & mask[(a+2)%3];
        int lo=0,hi=INT_MAX;
        while(hits) {
            unsigned j=__builtin_ctzll(hits);
            hits&=hits-1;
            int far=v->hi[a][j];
            if(far<=p[a]) { if(far>lo) lo=far; }
            else if(v->lo[a][j]<hi) hi=v->lo[a][j];
        }
        if(hi-lo<d[a]) return 0;
        if(p[a]>lo) {
            p[a]=lo;
            mask[a]=anchor_intervals(v,n,a,lo,d[a]);
            a=a==0 ? 1 : 0;
        } else ++a;
    }
    return 1;
}
#else
#include <arm_neon.h>
static inline int anchor_project(const AnchorPlanes *v,int n,int *p,const int *d) {
    for(int a=0;a<3;) {
        int b=(a+1)%3,c=(a+2)%3;
        uint16x8_t lo=vdupq_n_u16(0), hi=vdupq_n_u16(UINT16_MAX);
        for(int j=0;j<n;j+=8) {
            /* Unused lanes have zero upper endpoints, hence no overlap. */
            uint16x8_t hit=vcltq_u16(vld1q_u16(v->lo[b]+j),vdupq_n_u16(p[b]+d[b]));
            hit=vandq_u16(hit,vcgtq_u16(vld1q_u16(v->hi[b]+j),vdupq_n_u16(p[b])));
            hit=vandq_u16(hit,vcltq_u16(vld1q_u16(v->lo[c]+j),vdupq_n_u16(p[c]+d[c])));
            hit=vandq_u16(hit,vcgtq_u16(vld1q_u16(v->hi[c]+j),vdupq_n_u16(p[c])));
            uint16x8_t far=vld1q_u16(v->hi[a]+j);
            uint16x8_t below=vcleq_u16(far,vdupq_n_u16(p[a]));
            lo=vmaxq_u16(lo,vandq_u16(far,vandq_u16(hit,below)));
            hi=vminq_u16(hi,vbslq_u16(vbicq_u16(hit,below),vld1q_u16(v->lo[a]+j),hi));
        }
        int lower=vmaxvq_u16(lo),upper=vminvq_u16(hi);
        if(upper-lower<d[a]) return 0;
        if(p[a]>lower) {
            p[a]=lower;
            a=a==0 ? 1 : 0;
        } else ++a;
    }
    return 1;
}
#endif
#endif
#endif
