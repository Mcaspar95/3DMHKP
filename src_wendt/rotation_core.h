/* Rotation extension shared by native C and CUDA. Existing graph policy stays
   in transfer_population_core.h. r: selected, box, old_dx, old_dy, old_dz.
   Metadata 0..9 retains the original meaning; 10/11 count rotations tried/taken.
   Options are distinct axis permutations, padded to six orientations per box. */
PC_INLINE void rp_propose(int n,PC_LOCAL int *dims,PC_TABLE int *options,
        PC_TABLE int *counts,PC_LOCAL PC_UINT *m,PC_LOCAL int *p,
        PC_LOCAL int *r,int rotation_percent) {
    r[0]=0;
    /* Disabled rotations consume no extra RNG, preserving the old trajectory. */
    if(!rotation_percent || pc_draw(m,100)>=rotation_percent)return;
    r[0]=1;++m[PM_STEPS];++m[10];
    for(int k=0;k<11;++k)p[k]=0;
    int i=pc_draw(m,n),count=counts[i];r[1]=i;
    if(count<2)return;
    int current=0;
    for(int k=0;k<count;++k) {
        int offset=i*18+k*3;
        if(options[offset]==dims[3*i] && options[offset+1]==dims[3*i+1]
                && options[offset+2]==dims[3*i+2]){current=k;break;}
    }
    int choice=pc_draw(m,count-1);if(choice>=current)++choice;
    for(int a=0;a<3;++a){r[2+a]=dims[3*i+a];dims[3*i+a]=options[i*18+choice*3+a];}
    p[0]=1;
}

PC_INLINE void rp_finish(PC_LOCAL int *dims,PC_LOCAL PC_UINT *m,
        PC_LOCAL int *p,PC_LOCAL int *r,int valid,int score,
        PC_UINT temperature,PC_TABLE PC_UINT *acceptance) {
    int take=0;
    if(!valid){++m[PM_CYCLES];++m[PM_ERRORS];}
    else if((PC_UINT)score>=m[PM_SCORE])take=1;
    else {
        PC_ULONG q=((PC_ULONG)(m[PM_SCORE]-(PC_UINT)score)*1048576)/(PC_ULONG)temperature;
        PC_UINT random=pc_rand(m);take=q<65536 && random<acceptance[(int)q];
    }
    p[9]=take;p[10]=0;
    if(take){
        ++m[PM_ACCEPT];++m[11];m[PM_SCORE]=(PC_UINT)score;
        if((PC_UINT)score>m[PM_BEST]){m[PM_BEST]=(PC_UINT)score;m[PM_BESTSTEP]=m[PM_STEPS];p[10]=1;}
    }else{
        for(int a=0;a<3;++a)dims[3*r[1]+a]=r[2+a];
    }
}
