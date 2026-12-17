// Accumulates many polylines into a float32 density buffer (used by sgd_hairs.py).
// Each segment is sampled every 0.35 px and splatted bilinearly, so lines are antialiased
// and the ink per unit length does not depend on the step size.
// args: W H M K points.bin weights.bin out.bin
// points.bin: float32 [M][K][2] in pixel coords; weights.bin: float32 [M][K] (weight of segment k -> k+1)
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
int main(int argc, char **argv){
    int W = atoi(argv[1]), H = atoi(argv[2]), M = atoi(argv[3]), K = atoi(argv[4]);
    float *P = malloc(sizeof(float) * 2 * (size_t)M * K), *Wt = malloc(sizeof(float) * (size_t)M * K);
    FILE *f = fopen(argv[5], "rb"); if (!f || fread(P, sizeof(float), 2 * (size_t)M * K, f) != 2 * (size_t)M * K) return 1; fclose(f);
    f = fopen(argv[6], "rb"); if (!f || fread(Wt, sizeof(float), (size_t)M * K, f) != (size_t)M * K) return 1; fclose(f);
    double *D = calloc((size_t)W * H, sizeof(double));
    for (int m = 0; m < M; m++){
        const float *p = P + 2 * (size_t)m * K; const float *w = Wt + (size_t)m * K;
        for (int k = 0; k < K - 1; k++){
            float x0 = p[2*k], y0 = p[2*k+1], x1 = p[2*k+2], y1 = p[2*k+3];
            float L = hypotf(x1 - x0, y1 - y0);
            int n = (int)ceilf(L / 0.35f); if (n < 1) n = 1;
            float ws = w[k] * L / n;
            for (int s = 0; s < n; s++){
                float t = (s + 0.5f) / n, x = x0 + (x1 - x0) * t - 0.5f, y = y0 + (y1 - y0) * t - 0.5f;
                int ix = (int)floorf(x), iy = (int)floorf(y); float fx = x - ix, fy = y - iy;
                if (ix < 0 || iy < 0 || ix >= W - 1 || iy >= H - 1) continue;
                size_t id = (size_t)iy * W + ix;
                D[id] += ws * (1 - fx) * (1 - fy); D[id + 1] += ws * fx * (1 - fy);
                D[id + W] += ws * (1 - fx) * fy;   D[id + W + 1] += ws * fx * fy;
            }
        }
    }
    float *o = malloc(sizeof(float) * (size_t)W * H);
    for (size_t i = 0; i < (size_t)W * H; i++) o[i] = (float)D[i];
    f = fopen(argv[7], "wb"); fwrite(o, sizeof(float), (size_t)W * H, f); fclose(f);
    return 0;
}
