/* Each slide needs only the transverse interval in the plane. A move in y
   invalidates the previous x test. A move in x can proceed directly to y. */
#ifndef ANCHOR_PLANAR_H
#define ANCHOR_PLANAR_H
static inline int anchor_slide2d(const Box *boxes,int n,int *p,const int *d) {
    for (int a=0;a<2;) {
        int b=1-a,lower=0,upper=INT_MAX;
        for (int j=0;j<n;j++) {
            const Box *q=boxes+j;
            int left=a ? q->x : q->y, right=left+(a ? q->dx : q->dy);
            if (left>=p[b]+d[b] || right<=p[b]) continue;
            int near=a ? q->y : q->x, far=near+(a ? q->dy : q->dx);
            if (far<=p[a]) { if (far>lower) lower=far; }
            else if (near<upper) upper=near;
        }
        if (upper-lower<d[a]) return 0;
        if (p[a]>lower) { p[a]=lower; a=1-a; } else ++a;
    }
    return 1;
}

#ifdef ANCHOR_X86
/* Reduce the nearest bounds in registers. Upper endpoints of unused lanes
   are zero, so the strict overlap test excludes the padded tail. */
__attribute__((target("avx2")))
static inline int min16_256(__m256i w) {
    __m128i q=_mm_min_epu16(_mm256_castsi256_si128(w),_mm256_extracti128_si256(w,1));
    return _mm_extract_epi16(_mm_minpos_epu16(q),0);
}

__attribute__((target("avx2")))
static int project2d256(const AnchorPlanes *v,int n,int *p,const int *d) {
    for (int a=0;a<2;) {
        int b=1-a, end=p[b]+d[b];
        /* As in intervals256, every placed lower endpoint is < INT16_MAX. */
        __m256i left=_mm256_set1_epi16(p[b]);
        __m256i right=_mm256_set1_epi16(end>INT16_MAX ? INT16_MAX : end);
        __m256i pos=_mm256_set1_epi16(p[a]), ones=_mm256_set1_epi16(-1);
        __m256i lo=_mm256_setzero_si256(), hi=ones;
        for (int j=0;j<n;j+=16) {
            __m256i start=_mm256_loadu_si256((const __m256i *)(v->lo[b]+j));
            __m256i stop=_mm256_loadu_si256((const __m256i *)(v->hi[b]+j));
            __m256i hit=_mm256_and_si256(_mm256_cmpgt_epi16(right,start),_mm256_cmpgt_epi16(stop,left));
            __m256i far=_mm256_loadu_si256((const __m256i *)(v->hi[a]+j));
            __m256i near=_mm256_loadu_si256((const __m256i *)(v->lo[a]+j));
            __m256i above=_mm256_cmpgt_epi16(far,pos);
            lo=_mm256_max_epu16(lo,_mm256_and_si256(far,_mm256_andnot_si256(above,hit)));
            hi=_mm256_min_epu16(hi,_mm256_blendv_epi8(ones,near,_mm256_and_si256(above,hit)));
        }
        int lower=UINT16_MAX-min16_256(_mm256_xor_si256(lo,ones)), upper=min16_256(hi);
        if (upper-lower<d[a]) return 0;
        if (p[a]>lower) { p[a]=lower; a=1-a; } else ++a;
    }
    return 1;
}

#ifndef ANCHOR_AVX2_ONLY
__attribute__((target("avx512f,avx512bw,avx2")))
static inline int min16_512(__m512i v) {
    return min16_256(_mm256_min_epu16(_mm512_castsi512_si256(v),_mm512_extracti64x4_epi64(v,1)));
}
__attribute__((target("avx512f,avx512bw,avx2")))
static int project2d512(const AnchorPlanes *v,int n,int *p,const int *d) {
    for(int a=0;a<2;) {
        int b=1-a;
        __m512i left=_mm512_set1_epi16(p[b]), right=_mm512_set1_epi16(p[b]+d[b]);
        __m512i pos=_mm512_set1_epi16(p[a]);
        __m512i lo=_mm512_setzero_si512(),hi=_mm512_set1_epi16(-1);
        for(int j=0;j<n;j+=32) {
            __mmask32 mask=_mm512_cmplt_epu16_mask(_mm512_loadu_si512(v->lo[b]+j),right);
            mask=_mm512_mask_cmpgt_epu16_mask(mask,_mm512_loadu_si512(v->hi[b]+j),left);
            __m512i far=_mm512_loadu_si512(v->hi[a]+j);
            __mmask32 before=_mm512_cmple_epu16_mask(far,pos);
            lo=_mm512_mask_max_epu16(lo,mask&before,lo,far);
            hi=_mm512_mask_min_epu16(hi,mask&~before,hi,_mm512_loadu_si512(v->lo[a]+j));
        }
        int lower=UINT16_MAX-min16_512(_mm512_xor_si512(lo,_mm512_set1_epi16(-1)));
        int upper=min16_512(hi);
        if(upper-lower<d[a]) return 0;
        if(p[a]>lower){p[a]=lower;a=1-a;}else ++a;
    }
    return 1;
}
#endif
#endif
#endif
