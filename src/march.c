// Heightfield ray marcher used by inside_the_gradient.py.
// For every pixel it writes the hit point (x, y, z) and ray distance t as float32; t < 0 means sky.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static int GW, GH; static float X0, Y0, DX, DY; static float *Hf;
static inline float hgt(float x, float y){
    float gx = (x - X0) / DX, gy = (y - Y0) / DY;
    gx = fminf(fmaxf(gx, 0.f), GW - 1.001f);
    gy = fminf(fmaxf(gy, 0.f), GH - 1.001f);
    int ix = (int)gx, iy = (int)gy; float fx = gx - ix, fy = gy - iy;
    const float *r0 = Hf + (size_t)iy * GW + ix, *r1 = r0 + GW;
    return (r0[0]*(1-fx) + r0[1]*fx)*(1-fy) + (r1[0]*(1-fx) + r1[1]*fx)*fy;
}
int main(int argc, char **argv){
    // args: W H f cx cy  camx camy camz  fx fy fz  rx ry rz  ux uy uz  hfile GW GH X0 Y0 DX DY out tmax
    int W = atoi(argv[1]), H = atoi(argv[2]); float f = atof(argv[3]), cx = atof(argv[4]), cy = atof(argv[5]);
    float c[3], F[3], R[3], U[3];
    for (int i = 0; i < 3; i++){ c[i]=atof(argv[6+i]); F[i]=atof(argv[9+i]); R[i]=atof(argv[12+i]); U[i]=atof(argv[15+i]); }
    const char *hfile = argv[18]; GW = atoi(argv[19]); GH = atoi(argv[20]);
    X0 = atof(argv[21]); Y0 = atof(argv[22]); DX = atof(argv[23]); DY = atof(argv[24]);
    const char *out = argv[25]; float tmax = atof(argv[26]);
    Hf = malloc(sizeof(float) * GW * GH);
    FILE *fp = fopen(hfile, "rb");
    if (!fp || fread(Hf, sizeof(float), (size_t)GW * GH, fp) != (size_t)GW * GH) { fprintf(stderr, "failed to read %s\n", hfile); return 1; }
    fclose(fp);
    float *o = malloc(sizeof(float) * 4 * (size_t)W * H);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int j = 0; j < H; j++){
        for (int i = 0; i < W; i++){
            float sx = (i + 0.5f - cx) / f, sy = -(j + 0.5f - cy) / f;
            float d[3]; for (int k = 0; k < 3; k++) d[k] = F[k] + sx * R[k] + sy * U[k];
            float n = sqrtf(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]); for (int k = 0; k < 3; k++) d[k] /= n;
            float t = 0.002f, tp = t, hit = -1.f;
            float px, py, pz, gap;
            for (int s = 0; s < 4000 && t < tmax; s++){
                px = c[0] + t*d[0]; py = c[1] + t*d[1]; pz = c[2] + t*d[2];
                gap = pz - hgt(px, py);
                if (gap < 0){
                    float a = tp, b = t;                    // refine
                    for (int it = 0; it < 20; it++){
                        float m = 0.5f*(a+b);
                        float qz = c[2] + m*d[2], g = qz - hgt(c[0] + m*d[0], c[1] + m*d[1]);
                        if (g < 0) b = m; else a = m;
                    }
                    hit = 0.5f*(a+b); break;
                }
                tp = t;
                float dt = 0.3f * gap;
                float mn = fmaxf(0.0015f * t, 0.0008f);
                if (dt < mn) dt = mn;
                t += dt;
            }
            size_t id = 4 * ((size_t)j * W + i);
            if (hit > 0){ o[id] = c[0]+hit*d[0]; o[id+1] = c[1]+hit*d[1]; o[id+2] = c[2]+hit*d[2]; o[id+3] = hit; }
            else { o[id] = o[id+1] = o[id+2] = 0; o[id+3] = -1; }
        }
    }
    fp = fopen(out, "wb"); fwrite(o, sizeof(float), 4 * (size_t)W * H, fp); fclose(fp);
    return 0;
}
