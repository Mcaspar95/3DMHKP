#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int x, y, z; } Point;
typedef struct { int item, x, y, z, dx, dy, dz; } Box;
typedef struct { double x, y, z; } DPoint;

static int overlaps(const Box *a, const Box *b) {
    return a->x < b->x + b->dx && b->x < a->x + a->dx &&
           a->y < b->y + b->dy && b->y < a->y + a->dy &&
           a->z < b->z + b->dz && b->z < a->z + a->dz;
}

static int add_point(Point *points, int *count, Point p) {
    for (int i = 0; i < *count; ++i)
        if (points[i].x == p.x && points[i].y == p.y && points[i].z == p.z)
            return 0;
    points[(*count)++] = p;
    return 1;
}

static int better(long long volume, Point p, int dx, int dy, int dz,
                  long long best_volume, Point best_p, int bdx, int bdy, int bdz) {
    if (volume != best_volume) return volume < best_volume;
    if (p.z != best_p.z) return p.z < best_p.z;
    if (p.y != best_p.y) return p.y < best_p.y;
    if (p.x != best_p.x) return p.x < best_p.x;
    if (dx != bdx) return dx < bdx;
    if (dy != bdy) return dy < bdy;
    return dz < bdz;
}

/* dims and weights are in the requested greedy order. Returns box count. */
int nd_greedy(int n, const int *dims, const double *weights, double capacity,
              const int *container, int allow_rotations, Box *out) {
    Point *points = calloc((size_t)(3 * n + 1), sizeof(Point));
    if (!points) return -1;
    int point_count = 1, placed_count = 0;
    double load = 0.0;
    int ex = 0, ey = 0, ez = 0;
    static const int perm[6][3] = {
        {0,1,2}, {0,2,1}, {1,0,2}, {1,2,0}, {2,0,1}, {2,1,0}
    };
    for (int item = 0; item < n; ++item) {
        if (capacity >= 0.0 && load + weights[item] > capacity + 1e-9) continue;
        int found = 0, bdx = 0, bdy = 0, bdz = 0;
        Point bp = {0,0,0};
        long long bv = 0;
        for (int o = 0; o < (allow_rotations ? 6 : 1); ++o) {
            int dx = dims[3*item + perm[o][0]];
            int dy = dims[3*item + perm[o][1]];
            int dz = dims[3*item + perm[o][2]];
            int duplicate = 0;
            for (int q = 0; q < o; ++q)
                if (dx == dims[3*item + perm[q][0]] &&
                    dy == dims[3*item + perm[q][1]] &&
                    dz == dims[3*item + perm[q][2]]) duplicate = 1;
            if (duplicate) continue;
            for (int j = 0; j < point_count; ++j) {
                Point p = points[j];
                if (p.x + dx > container[0] || p.y + dy > container[1] ||
                    p.z + dz > container[2]) continue;
                Box candidate = {item,p.x,p.y,p.z,dx,dy,dz};
                int collision = 0;
                for (int k = 0; k < placed_count; ++k)
                    if (overlaps(&candidate, &out[k])) { collision = 1; break; }
                if (collision) continue;
                long long volume = (long long)(ex > p.x+dx ? ex : p.x+dx) *
                    (ey > p.y+dy ? ey : p.y+dy) * (ez > p.z+dz ? ez : p.z+dz);
                if (!found || better(volume,p,dx,dy,dz,bv,bp,bdx,bdy,bdz)) {
                    found=1; bv=volume; bp=p; bdx=dx; bdy=dy; bdz=dz;
                }
            }
        }
        if (!found) continue;
        out[placed_count++] = (Box){item,bp.x,bp.y,bp.z,bdx,bdy,bdz};
        load += weights[item];
        if (bp.x+bdx > ex) ex=bp.x+bdx;
        if (bp.y+bdy > ey) ey=bp.y+bdy;
        if (bp.z+bdz > ez) ez=bp.z+bdz;
        add_point(points,&point_count,(Point){bp.x+bdx,bp.y,bp.z});
        add_point(points,&point_count,(Point){bp.x,bp.y+bdy,bp.z});
        add_point(points,&point_count,(Point){bp.x,bp.y,bp.z+bdz});
    }
    free(points);
    return placed_count;
}

static double route_cost(const int *route, int n, const double *cost, int stride) {
    double total=0.0;
    for (int i=0; i<n-1; ++i) total += cost[route[i]*stride+route[i+1]];
    return total;
}

void nd_two_opt(int *route, int n, const double *cost, int stride) {
    if (n < 5) return;
    int *trial=malloc((size_t)n*sizeof(int));
    if (!trial) return;
    double current=route_cost(route,n,cost,stride);
    for (;;) {
        double best=current; int best_l=-1,best_r=-1;
        for (int left=1; left<n-2; ++left) for (int right=left+1; right<n-1; ++right) {
            memcpy(trial,route,(size_t)n*sizeof(int));
            for (int a=left,b=right; a<=right; ++a,--b) trial[a]=route[b];
            double value=route_cost(trial,n,cost,stride);
            if (value < best-1e-9) { best=value; best_l=left; best_r=right; }
        }
        if (best_l < 0) break;
        for (int a=best_l,b=best_r; a<b; ++a,--b) {
            int t=route[a]; route[a]=route[b]; route[b]=t;
        }
        current=best;
    }
    free(trial);
}

/* Decode a sequence triple. Inputs are in B-sequence order; rank_a/rank_c
   contain each box's positions in A and C. Output coordinates share that order. */
void nd_sequence_triple(int n, const int *dims, const int *rank_a,
                        const int *rank_c, Box *out) {
    for (int i = 0; i < n; ++i) {
        int x = 0, y = 0, z = 0;
        for (int j = 0; j < i; ++j) {
            int a_before = rank_a[j] < rank_a[i];
            int c_before = rank_c[j] < rank_c[i];
            if (a_before && !c_before) {
                int edge = out[j].x + out[j].dx;
                if (edge > x) x = edge;
            } else if (!a_before && c_before) {
                int edge = out[j].y + out[j].dy;
                if (edge > y) y = edge;
            } else {
                int edge = out[j].z + out[j].dz;
                if (edge > z) z = edge;
            }
        }
        out[i] = (Box){i, x, y, z, dims[3*i], dims[3*i+1], dims[3*i+2]};
    }
}

/* Historical GA absolute-anchor decoder. Each requested coordinate is an
   anchor; the box is repeatedly shifted toward the origin around boxes that
   were admitted earlier. Returns an always-feasible packing. */
int nd_anchor_pack(int n, const int *order, const int *dims,
                   const double *weights, double capacity,
                   const int *container, const int *anchors, Box *out) {
    int placed = 0;
    double load = 0.0;
    for (int step = 0; step < n; ++step) {
        int item = order[step];
        int dx=dims[3*item], dy=dims[3*item+1], dz=dims[3*item+2];
        int pos[3] = {anchors[3*item], anchors[3*item+1], anchors[3*item+2]};
        int edge[3] = {dx,dy,dz};
        int axis = 0, feasible = 1;
        while (axis < 3 && feasible) {
            int lower=0, upper=2147483647;
            for (int p=0; p<placed; ++p) {
                int qpos[3]={out[p].x,out[p].y,out[p].z};
                int qedge[3]={out[p].dx,out[p].dy,out[p].dz};
                int touches=1;
                for (int d=0; d<3; ++d) if (d != axis &&
                    (qpos[d] >= pos[d]+edge[d] || qpos[d]+qedge[d] <= pos[d])) {
                    touches=0; break;
                }
                if (touches) {
                    int far=qpos[axis]+qedge[axis];
                    if (far <= pos[axis]) {
                        if (far > lower) lower=far;
                    } else if (qpos[axis] < upper) upper=qpos[axis];
                }
            }
            if ((long long)upper-lower < edge[axis]) feasible=0;
            else if (pos[axis] > lower) { pos[axis]=lower; axis=0; }
            else ++axis;
        }
        if (!feasible || pos[0]+dx>container[0] || pos[1]+dy>container[1] ||
            pos[2]+dz>container[2] || (capacity>=0 && load+weights[item]>capacity+1e-9))
            continue;
        out[placed++] = (Box){item,pos[0],pos[1],pos[2],dx,dy,dz};
        load += weights[item];
    }
    return placed;
}

/* Experimental absolute-coordinate relaxation. Boxes attract toward the
   lower-left-back corner while overlap pairs repel along their least
   penetration axis. Lower-profit boxes receive the larger displacement. */
void nd_absolute_relax(int n, const int *dims, const double *profit,
                       const int *container, const double *initial,
                       int iterations, double attraction, DPoint *out) {
    DPoint *force = calloc((size_t)n, sizeof(DPoint));
    if (!force) return;
    for (int i = 0; i < n; ++i) {
        out[i] = (DPoint){initial[3*i], initial[3*i+1], initial[3*i+2]};
        double hi_x = container[0] - dims[3*i];
        double hi_y = container[1] - dims[3*i+1];
        double hi_z = container[2] - dims[3*i+2];
        if (out[i].x < 0) out[i].x = 0; if (out[i].x > hi_x) out[i].x = hi_x;
        if (out[i].y < 0) out[i].y = 0; if (out[i].y > hi_y) out[i].y = hi_y;
        if (out[i].z < 0) out[i].z = 0; if (out[i].z > hi_z) out[i].z = hi_z;
    }
    for (int it = 0; it < iterations; ++it) {
        for (int i = 0; i < n; ++i)
            force[i] = (DPoint){-attraction*out[i].x,
                                -attraction*out[i].y,
                                -attraction*out[i].z};
        for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j) {
            double ox = fmin(out[i].x+dims[3*i], out[j].x+dims[3*j]) -
                        fmax(out[i].x, out[j].x);
            double oy = fmin(out[i].y+dims[3*i+1], out[j].y+dims[3*j+1]) -
                        fmax(out[i].y, out[j].y);
            double oz = fmin(out[i].z+dims[3*i+2], out[j].z+dims[3*j+2]) -
                        fmax(out[i].z, out[j].z);
            if (ox <= 0 || oy <= 0 || oz <= 0) continue;
            int axis = ox <= oy && ox <= oz ? 0 : (oy <= oz ? 1 : 2);
            double overlap = axis == 0 ? ox : (axis == 1 ? oy : oz);
            double ci = (axis == 0 ? out[i].x+dims[3*i]/2.0 :
                         axis == 1 ? out[i].y+dims[3*i+1]/2.0 :
                                     out[i].z+dims[3*i+2]/2.0);
            double cj = (axis == 0 ? out[j].x+dims[3*j]/2.0 :
                         axis == 1 ? out[j].y+dims[3*j+1]/2.0 :
                                     out[j].z+dims[3*j+2]/2.0);
            double direction = ci <= cj ? -1.0 : 1.0;
            double total = fmax(1e-12, profit[i] + profit[j]);
            double move_i = (overlap + 1e-3) * profit[j] / total;
            double move_j = (overlap + 1e-3) * profit[i] / total;
            double *fi = axis == 0 ? &force[i].x : (axis == 1 ? &force[i].y : &force[i].z);
            double *fj = axis == 0 ? &force[j].x : (axis == 1 ? &force[j].y : &force[j].z);
            *fi += direction * move_i;
            *fj -= direction * move_j;
        }
        double step = 0.55 / (1.0 + 0.01*it);
        for (int i = 0; i < n; ++i) {
            out[i].x += step*force[i].x; out[i].y += step*force[i].y;
            out[i].z += step*force[i].z;
            double hi_x=container[0]-dims[3*i], hi_y=container[1]-dims[3*i+1];
            double hi_z=container[2]-dims[3*i+2];
            out[i].x=fmin(fmax(0,out[i].x),hi_x); out[i].y=fmin(fmax(0,out[i].y),hi_y);
            out[i].z=fmin(fmax(0,out[i].z),hi_z);
        }
    }
    free(force);
}
