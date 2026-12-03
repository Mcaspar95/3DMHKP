#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t type, orient_start, orient_count;
    int64_t volume;
    double value;
} Box;

typedef struct {
    int64_t width, height;
    int32_t original_index;
} Orientation;

typedef struct {
    int64_t x, y;
} Point;

typedef struct {
    int64_t x, y, width, height;
} Placed;

typedef struct {
    int32_t box, orientation;
    int64_t x, y;
} Result;

static int64_t overlap(int64_t a, int64_t b, int64_t c, int64_t d)
{
    int64_t length = (b < d ? b : d) - (a > c ? a : c);
    return length > 0 ? length : 0;
}

typedef struct {
    int32_t n, ntypes;
    Point *points;
    Placed *placed;
    unsigned char *failed, *packed;
} Workspace;

void free_2d_workspace(Workspace *w)
{
    if (!w) return;
    free(w->points); free(w->placed); free(w->failed); free(w->packed); free(w);
}

Workspace *create_2d_workspace(int32_t n, int32_t ntypes)
{
    if (n < 0 || n > (INT32_MAX - 1) / 2 || ntypes < 0) return NULL;
    Workspace *w = calloc(1, sizeof(*w));
    if (!w) return NULL;
    w->n = n; w->ntypes = ntypes;
    w->points = calloc(2 * (size_t)n + 1, sizeof(Point));
    w->placed = calloc((size_t)n + 1, sizeof(Placed));
    w->failed = malloc((size_t)ntypes + 1);
    w->packed = malloc((size_t)n + 1);
    if (!w->points || !w->placed || !w->failed || !w->packed) {
        free_2d_workspace(w); return NULL;
    }
    return w;
}

int decode_2d_workspace(int32_t n, int32_t ntypes, int64_t width, int64_t height,
              const Box *boxes, const Orientation *orientations,
              const int32_t *order, const int32_t *preferences, int32_t ep_limit,
              Result *results, double *value, int32_t contact_points, Workspace *w)
{
    if (!w || n != w->n || ntypes != w->ntypes) return -1;
    Point *points = w->points;
    Placed *placed = w->placed;
    unsigned char *failed = w->failed, *packed = w->packed;
    memset(failed, 0, (size_t)ntypes + 1);
    memset(packed, 0, (size_t)n + 1);

    int32_t npoints = 1, nplaced = 0, status = 0;
    int64_t free_volume = width * height;
    points[0] = (Point){0, 0};
    *value = 0.0;
    for (int32_t o = 0; o < n; ++o) {
        int32_t j = order[o];
        if (j < 0 || j >= n) { status = -2; break; }
        const Box *box = &boxes[j];
        int32_t t = box->type;
        if (packed[j] || failed[t] || !box->orient_count) continue;
        if (box->volume > free_volume) continue;

        int32_t start = preferences[j] % box->orient_count;
        if (start < 0) start += box->orient_count;
        int32_t hit_point = -1, hit_orientation = -1, truncated = 0;
        int32_t feasible = 0;
        int64_t best_score = -1;
        for (int32_t p = 0; p < npoints && feasible < contact_points; ++p) {
            if (ep_limit && p >= ep_limit) { truncated = 1; break; }
            int64_t x = points[p].x, y = points[p].y;
            for (int32_t i = 0; i < box->orient_count; ++i) {
                int32_t r = box->orient_start + (start + i) % box->orient_count;
                int64_t dx = orientations[r].width, dy = orientations[r].height;
                if (x + dx > width || y + dy > height) continue;
                int ok = 1;
                for (int32_t q = 0; q < nplaced; ++q) {
                    Placed b = placed[q];
                    if (x < b.x + b.width && b.x < x + dx &&
                        y < b.y + b.height && b.y < y + dy) {
                        ok = 0;
                        break;
                    }
                }
                if (!ok) continue;
                int64_t score = 0;
                if (contact_points > 1) {
                    score = ((x == 0) + (x + dx == width)) * dy
                          + ((y == 0) + (y + dy == height)) * dx;
                    for (int32_t q = 0; q < nplaced; ++q) {
                        Placed b = placed[q];
                        if (x + dx == b.x || b.x + b.width == x)
                            score += overlap(y, y + dy, b.y, b.y + b.height);
                        if (y + dy == b.y || b.y + b.height == y)
                            score += overlap(x, x + dx, b.x, b.x + b.width);
                    }
                }
                if (score > best_score) {
                    best_score = score; hit_point = p; hit_orientation = r;
                }
                ++feasible;
                break; /* retain first feasible orientation at this point */
            }
        }
        if (hit_point < 0) {
            if (!truncated) failed[t] = 1;
            continue;
        }

        Point p = points[hit_point];
        Orientation orientation = orientations[hit_orientation];
        results[nplaced] = (Result){j, orientation.original_index, p.x, p.y};
        *value += box->value;
        free_volume -= box->volume;
        placed[nplaced++] = (Placed){p.x, p.y, orientation.width, orientation.height};
        packed[j] = 1;
        memmove(points + hit_point, points + hit_point + 1,
                (size_t)(npoints - hit_point - 1) * sizeof(*points));
        --npoints;
        Point candidates[2] = {{p.x + orientation.width, p.y},
                               {p.x, p.y + orientation.height}};
        for (int c = 0; c < 2; ++c) {
            Point next = candidates[c];
            if (next.x >= width || next.y >= height) continue;
            int32_t at = 0;
            while (at < npoints &&
                   (points[at].y < next.y ||
                    (points[at].y == next.y && points[at].x < next.x))) ++at;
            if (at < npoints && points[at].x == next.x && points[at].y == next.y)
                continue;
            int inside = 0;
            for (int32_t q = 0; q < nplaced; ++q) {
                Placed b = placed[q];
                if (b.x <= next.x && next.x < b.x + b.width &&
                    b.y <= next.y && next.y < b.y + b.height) {
                    inside = 1;
                    break;
                }
            }
            if (!inside) {
                memmove(points + at + 1, points + at,
                        (size_t)(npoints - at) * sizeof(*points));
                points[at] = next;
                ++npoints;
            }
        }
    }
    if (!status) status = nplaced;
    return status;
}

int decode_2d_contact(int32_t n, int32_t ntypes, int64_t width, int64_t height,
              const Box *boxes, const Orientation *orientations,
              const int32_t *order, const int32_t *preferences, int32_t ep_limit,
              Result *results, double *value, int32_t contact_points)
{
    Workspace *w = create_2d_workspace(n, ntypes);
    int status = decode_2d_workspace(n, ntypes, width, height, boxes, orientations,
        order, preferences, ep_limit, results, value, contact_points, w);
    free_2d_workspace(w);
    return status;
}

int decode_2d(int32_t n, int32_t ntypes, int64_t width, int64_t height,
              const Box *boxes, const Orientation *orientations,
              const int32_t *order, const int32_t *preferences, int32_t ep_limit,
              Result *results, double *value)
{
    return decode_2d_contact(n, ntypes, width, height, boxes, orientations, order,
                             preferences, ep_limit, results, value, 1);
}
