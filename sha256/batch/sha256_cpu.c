// Batch SHA-256 on the CPU: OpenSSL's SHA256 (the same code hashlib calls; it uses the SHA extensions of the CPU),
// one independent message per OpenMP iteration. Reads messages.bin, writes digests_cpu_<threads>.bin, prints JSON.
//
//   gcc -O3 -fopenmp sha256_cpu.c -lcrypto -o sha256_cpu.exe
//   sha256_cpu.exe <messages.bin> <B> <L> <repeats> <threads> <digests out>
//
// Per batch: wall time from before the parallel loop to after it. Per hash: the time from the batch start until that
// hash is done (its completion latency), pooled over all repeats.
#include <omp.h>
#include <openssl/sha.h>
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double freq;
static double now(void) {  // QueryPerformanceCounter: omp_get_wtime has only 1 ms resolution with MinGW
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return t.QuadPart / freq;
}

static int cmp(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

static double q(double* s, size_t n, double p) {
    size_t i = (size_t)(p * (n - 1) + 0.5);
    return s[i < n ? i : n - 1];
}

int main(int argc, char** argv) {
    if (argc < 7) { fprintf(stderr, "usage: %s messages.bin B L repeats threads out.bin\n", argv[0]); return 2; }
    int B = atoi(argv[2]), L = atoi(argv[3]), reps = atoi(argv[4]), threads = atoi(argv[5]);
    unsigned char* msgs = malloc((size_t)B * L);
    unsigned char* out = malloc((size_t)B * 32);
    FILE* f = fopen(argv[1], "rb");
    if (fread(msgs, 1, (size_t)B * L, f) != (size_t)B * L) { fprintf(stderr, "short read\n"); return 1; }
    fclose(f);
    LARGE_INTEGER fq;
    QueryPerformanceFrequency(&fq);
    freq = (double)fq.QuadPart;
    omp_set_num_threads(threads);
    double* batch = malloc(sizeof(double) * reps);
    double* lat = malloc(sizeof(double) * (size_t)reps * B);
    for (int w = 0; w < 20; ++w) {                                      // warm-up (threads, caches, clocks)
#pragma omp parallel for schedule(static)
        for (int i = 0; i < B; ++i) SHA256(msgs + (size_t)i * L, L, out + (size_t)i * 32);
    }
    for (int r = 0; r < reps; ++r) {
        memset(out, 0, (size_t)B * 32);
        double* lr = lat + (size_t)r * B;
        double t0 = now();
#pragma omp parallel for schedule(static)
        for (int i = 0; i < B; ++i) {
            SHA256(msgs + (size_t)i * L, L, out + (size_t)i * 32);
            lr[i] = now() - t0;
        }
        batch[r] = now() - t0;
    }
    FILE* o = fopen(argv[6], "wb");
    fwrite(out, 1, (size_t)B * 32, o);
    fclose(o);
    size_t nl = (size_t)reps * B;
    qsort(batch, reps, sizeof(double), cmp);
    qsort(lat, nl, sizeof(double), cmp);
    printf("{\"threads\": %d, \"B\": %d, \"L\": %d, \"runs\": %d, \"batch_s_p50\": %.9g, \"batch_s_p95\": %.9g, "
           "\"batch_s_min\": %.9g, \"hashes_per_s\": %.9g, \"latency_s_p50\": %.9g, \"latency_s_p95\": %.9g}\n",
           threads, B, L, reps, q(batch, reps, 0.5), q(batch, reps, 0.95), batch[0], B / q(batch, reps, 0.5),
           q(lat, nl, 0.5), q(lat, nl, 0.95));
    return 0;
}
