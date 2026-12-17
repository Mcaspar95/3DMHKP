/* The full-width scalar decoder is always available. */
#ifndef ANCHOR_PROJECTIONS_H
#define ANCHOR_PROJECTIONS_H
#if !defined(ANCHOR_SCALAR) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define ANCHOR_X86
#include <immintrin.h>
#elif !defined(ANCHOR_SCALAR) && defined(__aarch64__) && defined(__ARM_NEON)
#define ANCHOR_NEON
#include <arm_neon.h>
#endif

/* Padded to a multiple of 32. Upper endpoints in unused lanes are zero. */
typedef struct {
    uint16_t *lo[3], *hi[3];
    int stride;
} AnchorPlanes;
typedef int (*Projection)(const AnchorPlanes *,int,int *,const int *);

static inline void anchor_insert(AnchorPlanes *planes,int n,const Box *q) {
    planes->lo[0][n]=q->x; planes->hi[0][n]=q->x+q->dx;
    planes->lo[1][n]=q->y; planes->hi[1][n]=q->y+q->dy;
    if (planes->hi[2]) { planes->lo[2][n]=q->z; planes->hi[2][n]=q->z+q->dz; }
}

#ifdef ANCHOR_NEON

/* Constant dimensions specialize the loop and the transverse test. */
static inline __attribute__((always_inline))
int project_neon(const AnchorPlanes *v,int n,int *p,const int *d,int axes) {
    for(int a=0;a<axes;) {
        int b=axes==2 ? 1-a : (a+1)%3,c=(a+2)%3;
        uint16x8_t lo=vdupq_n_u16(0), hi=vdupq_n_u16(UINT16_MAX);
        for(int j=0;j<n;j+=8) {
            /* Unused lanes have zero upper endpoints, hence no overlap. */
            uint16x8_t hit=vcltq_u16(vld1q_u16(v->lo[b]+j),vdupq_n_u16(p[b]+d[b]));
            hit=vandq_u16(hit,vcgtq_u16(vld1q_u16(v->hi[b]+j),vdupq_n_u16(p[b])));
            if (axes==3) {
                hit=vandq_u16(hit,vcltq_u16(vld1q_u16(v->lo[c]+j),vdupq_n_u16(p[c]+d[c])));
                hit=vandq_u16(hit,vcgtq_u16(vld1q_u16(v->hi[c]+j),vdupq_n_u16(p[c])));
            }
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
static inline int anchor_project(const AnchorPlanes *v,int n,int *p,const int *d) {
    return project_neon(v,n,p,d,3);
}
static inline int project2d_neon(const AnchorPlanes *v,int n,int *p,const int *d) {
    return project_neon(v,n,p,d,2);
}
#endif

#ifdef ANCHOR_X86
/* Each kernel emits one mask per 32 predecessors, including a padded tail.
   The target attributes keep portable builds runnable without AVX support. */
#ifndef ANCHOR_AVX2_ONLY
__attribute__((target("avx512f,avx512bw")))
static void intervals512(const AnchorPlanes *v,int blocks,int a,int p,int d,uint32_t *out) {
    __m512i lo=_mm512_set1_epi16((short)p), hi=_mm512_set1_epi16((short)(p+d));
    for (int b=0;b<blocks;b++) {
        __mmask32 mask=_mm512_cmplt_epu16_mask(_mm512_loadu_si512(v->lo[a]+32*b),hi);
        out[b]=_mm512_mask_cmpgt_epu16_mask(mask,_mm512_loadu_si512(v->hi[a]+32*b),lo);
    }
}
#endif

__attribute__((target("avx2")))
static void intervals256(const AnchorPlanes *v,int blocks,int a,int p,int d,uint32_t *out) {
    /* Placed endpoints and anchor coordinates are at most INT16_MAX.
       Every placed lower endpoint is strictly below that bound, so clipping
       the candidate's upper endpoint preserves the strict comparison. */
    __m256i lo=_mm256_set1_epi16((short)p);
    __m256i hi=_mm256_set1_epi16((short)(p+d>INT16_MAX ? INT16_MAX : p+d));
    for (int b=0;b<blocks;b++) {
        __m256i hit[2];
        for (int k=0;k<2;k++) {
            int j=32*b+16*k;
            __m256i left=_mm256_loadu_si256((const __m256i *)(v->lo[a]+j));
            __m256i right=_mm256_loadu_si256((const __m256i *)(v->hi[a]+j));
            hit[k]=_mm256_and_si256(_mm256_cmpgt_epi16(hi,left),_mm256_cmpgt_epi16(right,lo));
        }
        /* packs interleaves the two inputs in 128-bit lanes. */
        __m256i bytes=_mm256_permute4x64_epi64(_mm256_packs_epi16(hit[0],hit[1]),0xd8);
        out[b]=(uint32_t)_mm256_movemask_epi8(bytes);
    }
}

typedef void (*Intervals)(const AnchorPlanes *,int,int,int,int,uint32_t *);
static inline __attribute__((always_inline))
int project_blocks(const AnchorPlanes *v,int blocks,int *p,const int *d,Intervals intervals) {
    uint32_t mask[3][(MAX_N+31)/32];
    for (int a=0;a<3;a++) intervals(v,blocks,a,p[a],d[a],mask[a]);
    for (int a=0;a<3;) {
        int lo=0, hi=INT_MAX;
        const uint32_t *y=mask[(a+1)%3], *z=mask[(a+2)%3];
        for (int b=0;b<blocks;b++) {
            uint32_t hits=y[b]&z[b];
            while (hits) {
                int j=32*b+__builtin_ctz(hits);
                hits&=hits-1;
                int far=v->hi[a][j];
                if (far<=p[a]) { if (far>lo) lo=far; }
                else if (v->lo[a][j]<hi) hi=v->lo[a][j];
            }
        }
        if (hi-lo<d[a]) return 0;
        if (p[a]>lo) {
            p[a]=lo;
            intervals(v,blocks,a,lo,d[a],mask[a]);
            a=a==0 ? 1 : 0;
        } else ++a;
    }
    return 1;
}

#ifndef ANCHOR_AVX2_ONLY
__attribute__((target("avx512f,avx512bw")))
static int project512(const AnchorPlanes *v,int n,int *p,const int *d) {
    /* Specialize the common one-block case, including padded lanes. */
    if (n<=32) return project_blocks(v,1,p,d,intervals512);
    return project_blocks(v,(n+31)/32,p,d,intervals512);
}
#endif
__attribute__((target("avx2")))
static int project256(const AnchorPlanes *v,int n,int *p,const int *d) {
    if (n<=32) return project_blocks(v,1,p,d,intervals256);
    return project_blocks(v,(n+31)/32,p,d,intervals256);
}
#endif

#include "planar.h"

static inline Projection select_projection(const Instance *in) {
    for (int a=0;a<3;a++) if (in->cap[a]>INT16_MAX) return NULL;
    for (int i=0;i<in->n;i++)
        for (int a=0;a<3;a++)
            if (in->items[i].options[0][a]>INT16_MAX) return NULL;
#ifdef ANCHOR_NEON
    return in->planar ? project2d_neon : anchor_project;
#elif defined(ANCHOR_X86)
#ifndef ANCHOR_AVX2_ONLY
    if (__builtin_cpu_supports("avx512bw")) {
        if (!in->planar) return project512;
        if (__builtin_cpu_supports("avx2")) return project2d512;
    }
#endif
    if (__builtin_cpu_supports("avx2")) return in->planar ? project2d256 : project256;
#endif
    return NULL;
}

static inline const char *projection_name(Projection project) {
    if (!project) return "scalar";
#ifdef ANCHOR_X86
    return (project==project256 || project==project2d256) ? "avx2" : "avx512bw";
#else
    return "neon";
#endif
}
#endif
