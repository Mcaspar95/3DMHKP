/* Persistent workspace for independent packing DAGs. No random decisions here. */
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include <limits.h>

typedef struct {
    int n, m;
    int *edges, *head, *next, *degree, *stack, *seen, *selected;
    double *dims, *pos;
} Graph;

void ng_free(Graph *g) {
    if (!g) return;
    free(g->edges); free(g->head); free(g->next); free(g->degree);
    free(g->stack); free(g->seen); free(g->selected);
    free(g->dims); free(g->pos); free(g);
}

Graph *ng_create(int n, int m, const double *dims, const int *edges) {
    if (n < 0 || m < 0 || n > INT_MAX/3 || m > INT_MAX/3) return NULL;
    Graph *g = calloc(1, sizeof(Graph));
    if (!g) return NULL;
    g->n=n; g->m=m;
    size_t nn = n ? (size_t)n : 1, mm = m ? (size_t)m : 1;
    g->edges=calloc(3*mm,sizeof(int)); g->head=calloc(nn,sizeof(int));
    g->next=calloc(mm,sizeof(int)); g->degree=calloc(nn,sizeof(int));
    g->stack=calloc(nn,sizeof(int)); g->seen=calloc(nn,sizeof(int));
    g->selected=calloc(mm,sizeof(int));
    g->dims=calloc(3*nn,sizeof(double)); g->pos=calloc(3*nn,sizeof(double));
    if (!g->edges || !g->head || !g->next || !g->degree || !g->stack ||
        !g->seen || !g->selected || !g->dims || !g->pos) { ng_free(g); return NULL; }
    memcpy(g->dims,dims,3*(size_t)n*sizeof(double));
    memcpy(g->edges,edges,3*(size_t)m*sizeof(int));
    return g;
}

int ng_set(Graph *g, int k, int u, int v, int a) {
    if (!g || k<0 || k>=g->m || u<0 || u>=g->n || v<0 || v>=g->n || a<0 || a>2) return -1;
    g->edges[3*k]=u; g->edges[3*k+1]=v; g->edges[3*k+2]=a;
    return 0;
}

/* 1 = DAG, 0 = cycle. Distances are written in box/axis order. */
int ng_decode(Graph *g, double *out) {
    memset(g->pos,0,3*(size_t)g->n*sizeof(double));
    for (int a=0; a<3; ++a) {
        for (int i=0; i<g->n; ++i) { g->head[i]=-1; g->degree[i]=0; }
        for (int k=0; k<g->m; ++k) if (g->edges[3*k+2]==a) {
            int u=g->edges[3*k], v=g->edges[3*k+1];
            g->next[k]=g->head[u]; g->head[u]=k; ++g->degree[v];
        }
        int top=0, count=0;
        for (int i=0; i<g->n; ++i) if (!g->degree[i]) g->stack[top++]=i;
        while (top) {
            int u=g->stack[--top]; ++count;
            double end=g->pos[3*u+a]+g->dims[3*u+a];
            for (int k=g->head[u]; k!=-1; k=g->next[k]) {
                int v=g->edges[3*k+1];
                if (end>g->pos[3*v+a]) g->pos[3*v+a]=end;
                if (--g->degree[v]==0) g->stack[top++]=v;
            }
        }
        if (count!=g->n) return 0;
    }
    memcpy(out,g->pos,3*(size_t)g->n*sizeof(double)); return 1;
}

/* Edge belongs to a different axis before transfer; test v -> ... -> u. */
int ng_can_insert(Graph *g, int u, int v, int a) {
    if (u<0 || u>=g->n || v<0 || v>=g->n || a<0 || a>2) return -1;
    for (int i=0; i<g->n; ++i) { g->head[i]=-1; g->seen[i]=0; }
    for (int k=0; k<g->m; ++k) if (g->edges[3*k+2]==a) {
        int from=g->edges[3*k]; g->next[k]=g->head[from]; g->head[from]=k;
    }
    int top=0; g->stack[top++]=v; g->seen[v]=1;
    while (top) {
        int node=g->stack[--top]; if (node==u) return 0;
        for (int k=g->head[node]; k!=-1; k=g->next[k]) {
            int to=g->edges[3*k+1];
            if (!g->seen[to]) { g->seen[to]=1; g->stack[top++]=to; }
        }
    }
    return 1;
}

/* Current accepted coordinates supplied because the last decode may be rejected. */
int ng_critical(Graph *g, const double *pos, int target, int a, int *out) {
    if (target<0 || target>=g->n || a<0 || a>2) return -1;
    for (int i=0; i<g->n; ++i) { g->head[i]=-1; g->seen[i]=0; }
    memset(g->selected,0,(size_t)g->m*sizeof(int));
    for (int k=0; k<g->m; ++k) if (g->edges[3*k+2]==a) {
        int u=g->edges[3*k], v=g->edges[3*k+1];
        if (pos[3*u+a]+g->dims[3*u+a]==pos[3*v+a]) {
            g->next[k]=g->head[v]; g->head[v]=k;
        }
    }
    int top=0; g->stack[top++]=target; g->seen[target]=1;
    while (top) {
        int v=g->stack[--top];
        for (int k=g->head[v]; k!=-1; k=g->next[k]) {
            int u=g->edges[3*k]; g->selected[k]=1;
            if (!g->seen[u]) { g->seen[u]=1; g->stack[top++]=u; }
        }
    }
    int count=0;
    for (int k=0; k<g->m; ++k) if (g->selected[k]) out[count++]=k;
    return count;
}

/* Serial native batch reference: one host call, no per-graph Python overhead. */
void ng_decode_batch(Graph **graphs, int count, double *out, int *valid) {
    size_t offset=0;
    for (int i=0; i<count; ++i) {
        valid[i]=ng_decode(graphs[i], out+offset);
        offset+=3*(size_t)graphs[i]->n;
    }
}
