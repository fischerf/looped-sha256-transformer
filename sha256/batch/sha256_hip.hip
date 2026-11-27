// Batch SHA-256 on an AMD GPU (HIP): one thread per message, the 64 rounds fully unrolled, state in registers,
// the padding done in the kernel. Reads messages.bin (B messages of L bytes), writes digests_hip.bin and prints JSON.
//
//   hipcc --offload-arch=gfx1100 -O3 sha256_hip.hip -o sha256_hip.exe
//   sha256_hip.exe <messages.bin> <B> <L> <repeats> <block size> <digests out>
//
// Timings are host wall clock (std::chrono) around each batch, including the launch and the final synchronisation:
//   kernel:   the messages are already on the GPU and the digests stay there
//   transfer: copy the messages to the GPU, run the kernel, copy the digests back (pinned host memory)
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e)); exit(1); } } while (0)

__constant__ uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

__device__ __forceinline__ uint32_t rotr(uint32_t x, int r) { return (x >> r) | (x << (32 - r)); }

__global__ void sha256_batch(const uint8_t* __restrict__ msgs, uint32_t L, uint32_t stride, uint32_t B,
                             uint32_t* __restrict__ out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B) return;
    const uint8_t* m = msgs + (size_t)i * stride;
    uint32_t H[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    const uint32_t nb = (L + 9 + 63) / 64;
    const uint64_t bits = 8ull * L;
    for (uint32_t b = 0; b < nb; ++b) {
        uint32_t W[16];
        const uint32_t base = 64 * b;
        if (base + 64 <= L && (stride & 3) == 0) {          // a full message block: 16 aligned word loads
            const uint32_t* w = (const uint32_t*)(m + base);
#pragma unroll
            for (int t = 0; t < 16; ++t) W[t] = __builtin_bswap32(w[t]);
        } else {                                             // the tail: message bytes, 0x80, zeros, length
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                uint32_t x = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t p = base + 4 * t + k;
                    uint32_t byte = p < L ? m[p] : (p == L ? 0x80u : 0u);
                    x = (x << 8) | byte;
                }
                W[t] = x;
            }
            if (b == nb - 1) { W[14] = (uint32_t)(bits >> 32); W[15] = (uint32_t)bits; }
        }
        uint32_t a = H[0], bb = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
#pragma unroll
        for (int t = 0; t < 64; ++t) {
            uint32_t w;
            if (t < 16) {
                w = W[t];
            } else {
                uint32_t x = W[(t - 15) & 15], y = W[(t - 2) & 15];
                w = W[t & 15] = W[t & 15] + (rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)) + W[(t - 7) & 15]
                              + (rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10));
            }
            uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[t] + w;
            uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & bb) ^ (a & c) ^ (bb & c));
            h = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + t2;
        }
        H[0] += a; H[1] += bb; H[2] += c; H[3] += d; H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) out[(size_t)i * 8 + k] = H[k];
}

static void summary(const char* name, std::vector<double> s, uint32_t B, bool last) {
    std::sort(s.begin(), s.end());
    auto q = [&](double p) { return s[std::min(s.size() - 1, (size_t)(p * (s.size() - 1) + 0.5))]; };
    printf("  \"%s\": {\"batch_s_p50\": %.9g, \"batch_s_p95\": %.9g, \"batch_s_min\": %.9g, \"runs\": %zu, "
           "\"hashes_per_s\": %.9g}%s\n", name, q(0.5), q(0.95), s[0], s.size(), B / q(0.5), last ? "" : ",");
}

int main(int argc, char** argv) {
    if (argc < 7) { fprintf(stderr, "usage: %s messages.bin B L repeats block out.bin\n", argv[0]); return 2; }
    const uint32_t B = atoi(argv[2]), L = atoi(argv[3]), reps = atoi(argv[4]), block = atoi(argv[5]);
    const uint32_t stride = (L + 3) & ~3u;
    uint8_t *h_msgs, *d_msgs;
    uint32_t *h_out, *d_out;
    CHECK(hipHostMalloc((void**)&h_msgs, (size_t)B * stride));
    CHECK(hipHostMalloc((void**)&h_out, (size_t)B * 32));
    FILE* f = fopen(argv[1], "rb");
    for (uint32_t i = 0; i < B; ++i) {
        if (fread(h_msgs + (size_t)i * stride, 1, L, f) != L) { fprintf(stderr, "short read\n"); return 1; }
    }
    fclose(f);
    CHECK(hipMalloc((void**)&d_msgs, (size_t)B * stride));
    CHECK(hipMalloc((void**)&d_out, (size_t)B * 32));
    const uint32_t grid = (B + block - 1) / block;
    using clk = std::chrono::steady_clock;
    auto secs = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); };

    CHECK(hipMemcpy(d_msgs, h_msgs, (size_t)B * stride, hipMemcpyHostToDevice));
    for (int w = 0; w < 20; ++w) sha256_batch<<<grid, block>>>(d_msgs, L, stride, B, d_out);   // warm-up
    CHECK(hipDeviceSynchronize());

    std::vector<double> kern, xfer;
    for (uint32_t r = 0; r < reps; ++r) {
        auto t0 = clk::now();
        sha256_batch<<<grid, block>>>(d_msgs, L, stride, B, d_out);
        CHECK(hipDeviceSynchronize());
        kern.push_back(secs(t0, clk::now()));
    }
    for (uint32_t r = 0; r < reps; ++r) {
        CHECK(hipMemset(d_out, 0, (size_t)B * 32));
        CHECK(hipDeviceSynchronize());
        auto t0 = clk::now();
        CHECK(hipMemcpyAsync(d_msgs, h_msgs, (size_t)B * stride, hipMemcpyHostToDevice, 0));
        sha256_batch<<<grid, block>>>(d_msgs, L, stride, B, d_out);
        CHECK(hipMemcpyAsync(h_out, d_out, (size_t)B * 32, hipMemcpyDeviceToHost, 0));
        CHECK(hipStreamSynchronize(0));
        xfer.push_back(secs(t0, clk::now()));
    }
    CHECK(hipGetLastError());
    FILE* o = fopen(argv[6], "wb");
    for (uint32_t i = 0; i < B; ++i)
        for (int k = 0; k < 8; ++k) {
            uint32_t x = h_out[(size_t)i * 8 + k];
            uint8_t be[4] = {(uint8_t)(x >> 24), (uint8_t)(x >> 16), (uint8_t)(x >> 8), (uint8_t)x};
            fwrite(be, 1, 4, o);
        }
    fclose(o);
    hipDeviceProp_t p;
    CHECK(hipGetDeviceProperties(&p, 0));
    printf("{\"device\": \"%s\", \"B\": %u, \"L\": %u, \"block\": %u,\n", p.name, B, L, block);
    summary("kernel", kern, B, false);
    summary("transfer", xfer, B, true);
    printf("}\n");
    return 0;
}
