#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { int item; double p[3], d[3]; } HBox;
typedef struct { double p[3]; } Point;
static int overlap(const double *p,const double *d,const HBox *b) {
    for(int a=0;a<3;a++) if(!(p[a]<b->p[a]+b->d[a] && b->p[a]<p[a]+d[a])) return 0;
    return 1;
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static int add_point(Point **points,int *count,int *capacity,const double *p) {
    for(int i=0;i<*count;i++) if(!memcmp((*points)[i].p,p,3*sizeof(double))) return 1;
    if(*count==*capacity) {
        int size=*capacity?2*(*capacity):32;
        Point *next=realloc(*points,(size_t)size*sizeof(Point)); if(!next)return 0;
        *points=next;*capacity=size;
    }
    memcpy((*points)[(*count)++].p,p,3*sizeof(double));return 1;
}
static int corners(Point **points,int *count,int *capacity,const HBox *b) {
    for(int a=0;a<3;a++) {
        double p[3];memcpy(p,b->p,sizeof(p));p[a]+=b->d[a];
        if(!add_point(points,count,capacity,p))return 0;
        int other[2],j=0;for(int k=0;k<3;k++)if(k!=a)other[j++]=k;
        for(int mask=1;mask<4;mask++) {
            double q[3];memcpy(q,p,sizeof(q));
            for(int k=0;k<2;k++)if(mask&(1<<k))q[other[k]]=0;
            if(!add_point(points,count,capacity,q))return 0;
        }
    }return 1;
}
static int lex_less(const double *a,const double *b,int n) {
    for(int k=0;k<n;k++){if(a[k]<b[k])return 1;if(a[k]>b[k])return 0;}return 0;
}
/* Preserve the Python nested-pair accumulation order and strict contact rule. */
double nh_overlap(int n,const HBox *b,unsigned char *hit,double total) {
    memset(hit,0,(size_t)n);
    for(int i=0;i<n;i++)for(int j=0;j<i;j++) {
        double volume=1;
        for(int a=0;a<3;a++) {
            double high=fmin(b[i].p[a]+b[i].d[a],b[j].p[a]+b[j].d[a]);
            double low=fmax(b[i].p[a],b[j].p[a]);volume*=fmax(0,high-low);
        }
        total+=volume;if(volume>0)hit[i]=hit[j]=1;
    }return total;
}
/* Stable coordinate sorting matters when boxes share the same position. */
int nh_compact(int n,HBox *b,const int *axes) {
    int *order=malloc((size_t)(n?n:1)*sizeof(int));if(!order)return -1;
    int changed=1;
    while(changed) {
        changed=0;
        for(int k=0;k<3;k++) {
            int a=axes[k];for(int i=0;i<n;i++)order[i]=i;
            for(int i=1;i<n;i++){int v=order[i],j=i;while(j>0&&b[order[j-1]].p[a]>b[v].p[a]){order[j]=order[j-1];j--;}order[j]=v;}
            for(int t=0;t<n;t++) {
                HBox *box=b+order[t];double lower=0;
                for(int j=0;j<n;j++)if(b[j].item!=box->item && b[j].p[a]+b[j].d[a]<=box->p[a]) {
                    int touches=1;for(int q=0;q<3;q++)if(q!=a && !(box->p[q]<b[j].p[q]+b[j].d[q]&&b[j].p[q]<box->p[q]+box->d[q]))touches=0;
                    if(touches)lower=fmax(lower,b[j].p[a]+b[j].d[a]);
                }
                if(lower<box->p[a]){box->p[a]=lower;changed=1;}
            }
        }
    }free(order);return n;
}
int nh_fill(int n,const int *ids,const double *dims,const double *weights,
            const double *container,const int *axes,double capacity,double load,
            int count,HBox *boxes) {
    Point *points=NULL;int pc=0,allocated=0;double zero[3]={0},extent[3]={0};
    if(!add_point(&points,&pc,&allocated,zero))return -1;
    for(int i=0;i<count;i++) {
        if(!corners(&points,&pc,&allocated,boxes+i)){free(points);return -1;}
        for(int a=0;a<3;a++)extent[a]=fmax(extent[a],boxes[i].p[a]+boxes[i].d[a]);
    }
    for(int i=0;i<n;i++) {
        if(capacity>=0 && load+weights[i]>capacity+1e-9)continue;
        const double *d=dims+3*i;int found=0;double best[7]={0},best_extent[3]={0};
        for(int j=0;j<pc;j++) {
            double *p=points[j].p;int valid=1;
            for(int a=0;a<3;a++)if(p[a]+d[a]>container[a])valid=0;
            if(!valid)continue;
            for(int b=0;b<count;b++)if(overlap(p,d,boxes+b)){valid=0;break;}
            if(!valid)continue;
            double ext[3];for(int a=0;a<3;a++)ext[a]=fmax(extent[a],p[a]+d[a]);
            double score[7]={ext[0]*ext[1]*ext[2],p[axes[0]],p[axes[1]],p[axes[2]],p[0],p[1],p[2]};
            if(!found||lex_less(score,best,7)){found=1;memcpy(best,score,sizeof(best));memcpy(best_extent,ext,sizeof(ext));}
        }
        if(!found)continue;
        HBox *box=boxes+count++;box->item=ids[i];memcpy(box->p,best+4,sizeof(box->p));memcpy(box->d,d,sizeof(box->d));
        memcpy(extent,best_extent,sizeof(extent));
        if(!corners(&points,&pc,&allocated,box)){free(points);return -1;}
        int kept=0;for(int j=0;j<pc;j++) {
            int inside=1;for(int a=0;a<3;a++)if(!(box->p[a]<=points[j].p[a]&&points[j].p[a]<box->p[a]+box->d[a]))inside=0;
            if(!inside)points[kept++]=points[j];
        }pc=kept;load+=weights[i];
    }free(points);return count;
}
int nh_insert(int n,const HBox *boxes,int np,const double *points,int no,
              const double *dims,const double *container,double seconds,double *out) {
    double extent[3]={0},best[7]={0};int found=0;double deadline=now()+fmax(0,seconds);
    for(int i=0;i<n;i++)for(int a=0;a<3;a++)extent[a]=fmax(extent[a],boxes[i].p[a]+boxes[i].d[a]);
    for(int o=0;o<no;o++)for(int j=0;j<np;j++) {
        if(j%32==0 && now()>=deadline)return found;
        const double *p=points+3*j,*d=dims+3*o;int valid=1;
        for(int a=0;a<3;a++)if(p[a]+d[a]>container[a])valid=0;
        if(!valid)continue;
        for(int i=0;i<n;i++)if(overlap(p,d,boxes+i)){valid=0;break;}
        if(!valid)continue;
        double ext[3];for(int a=0;a<3;a++)ext[a]=fmax(extent[a],p[a]+d[a]);
        double score[7]={ext[0]*ext[1]*ext[2],p[2],p[1],p[0],d[0],d[1],d[2]};
        if(!found||lex_less(score,best,7)) {
            found=1;memcpy(best,score,sizeof(best));memcpy(out,p,3*sizeof(double));memcpy(out+3,d,3*sizeof(double));
        }
    }return found;
}

typedef struct { int item, x, y, z; } Triple;
/* Prepare ranks, orientations and B-order decoding in one native call. */
int nh_triple(int n,const int *a,const int *b,const int *c,const int *orientation,
              const unsigned char *active,const int *counts,const int *options,Triple *out) {
    int *rank=malloc((size_t)(3*n)*sizeof(int));if(!rank)return -1;
    for(int i=0;i<3*n;i++)rank[i]=-1;
    for(int i=0;i<n;i++) {
        if(a[i]<0||a[i]>=n||b[i]<0||b[i]>=n||c[i]<0||c[i]>=n||
           rank[a[i]]>=0||rank[n+c[i]]>=0||rank[2*n+b[i]]>=0){free(rank);return -2;}
        rank[a[i]]=i;rank[n+c[i]]=i;rank[2*n+b[i]]=i;
    }
    int count=0;
    for(int step=0;step<n;step++) {
        int i=b[step];if(!active[i])continue;
        int o=orientation[i]%counts[i];if(o<0)o+=counts[i];
        (void)o;
        int pos[3]={0};
        for(int j=0;j<count;j++) {
            int previous=out[j].item;
            int before_a=rank[previous]<rank[i],before_c=rank[n+previous]<rank[n+i];
            int axis=before_a&&!before_c?0:(!before_a&&before_c?1:2);
            int previous_o=orientation[previous]%counts[previous];if(previous_o<0)previous_o+=counts[previous];
            int previous_pos[3]={out[j].x,out[j].y,out[j].z};
            int edge=previous_pos[axis]+options[18*previous+3*previous_o+axis];
            if(edge>pos[axis])pos[axis]=edge;
        }
        out[count++]=(Triple){i,pos[0],pos[1],pos[2]};
    }free(rank);return count;
}
