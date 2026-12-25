#include <cuda_bf16.h>
#include <mma.h>

namespace wmma = nvcuda::wmma;

__device__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ float softplus(float x) { return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x))); }

__device__ float warp_sum(float x) {
    for (int stride = 16; stride; stride /= 2)
        x += __shfl_down_sync(0xffffffff, x, stride);
    return __shfl_sync(0xffffffff, x, 0);
}

extern "C" __global__ void pack(float const *x, __nv_bfloat16 *hi, __nv_bfloat16 *lo,
                              int count, int padded) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < padded) {
        float v = i < count ? x[i] : 0.0f;
        hi[i] = __float2bfloat16(v);
        lo[i] = __float2bfloat16(v - __bfloat162float(hi[i]));
    }
}

// A is tokens by input width. Each checkpoint weight row is a column of B.
extern "C" __global__ void gemm(__nv_bfloat16 const *hi, __nv_bfloat16 const *lo,
                              __nv_bfloat16 const *w, float *out, int width, int rows) {
    int tile = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 16;
    if (tile >= rows) return;
    int token = blockIdx.y * 16;
    wmma::fragment<wmma::matrix_a,16,16,16,__nv_bfloat16,wmma::row_major> a;
    wmma::fragment<wmma::matrix_b,16,16,16,__nv_bfloat16,wmma::col_major> b;
    wmma::fragment<wmma::accumulator,16,16,16,float> major, minor;
    wmma::fill_fragment(major, 0.0f);
    wmma::fill_fragment(minor, 0.0f);
    for (int k = 0; k < width; k += 16) {
        wmma::load_matrix_sync(b, w + tile * width + k, width);
        wmma::load_matrix_sync(a, hi + token * width + k, width);
        wmma::mma_sync(major, a, b, major);
        wmma::load_matrix_sync(a, lo + token * width + k, width);
        wmma::mma_sync(minor, a, b, minor);
    }
    for (int i = 0; i < major.num_elements; ++i) major.x[i] += minor.x[i];
    wmma::store_matrix_sync(out + token * rows + tile, major, rows, wmma::mem_row_major);
}

extern "C" __global__ void rms(float const *x, float *out, float const *weight,
                              float const *scale, float const *shift,
                              float const *skip, float const *mix, int width, int groups) {
    constexpr int threads = 128;
    __shared__ float warp_totals[threads / 32];
    int start = blockIdx.x * width;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float total = 0;
    for (int i = threadIdx.x; i < width; i += threads) {
        float v = x[start+i]; total += v*v;
    }
    total = warp_sum(total);
    if (lane == 0) warp_totals[warp] = total;
    __syncthreads();
    total = 0;
    for (int i = 0; i < threads / 32; ++i) total += warp_totals[i];
    float norm = rsqrtf(total / width + 1e-5f);
    for (int i = threadIdx.x; i < width; i += threads) {
        float v = x[start+i] * norm * weight[(blockIdx.x % groups)*width+i];
        if (scale) v = v * scale[i] + shift[i];
        if (skip) v += skip[start+i] * mix[i];
        out[start+i] = v;
    }
}

extern "C" __global__ void add(float *x, float const *other, float const *gate, int width, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += other[i] * (gate ? gate[i % width] : 1.0f);
}

extern "C" __global__ void activate(float *x, float const *gate, int width, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = gate ? x[i] : fmaxf(x[i], 0.0f);
        x[i] = v * (gate ? gate[i % width] : v);
    }
}

extern "C" __global__ void blend(float *state, float const *result, float const *steps,
                                float const *bias, float const *alpha, float const *gate, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int j = i % 3072;
        float old = state[i];
        float updated = old + sigmoid(steps[i] + bias[j]) * alpha[j] * (result[i] - old);
        state[i] = old + gate[j] * (updated - old);
    }
}

extern "C" __global__ void attention(float const *query, float const *keys, float const *values,
                                    float *out, int past) {
    int head = blockIdx.x, token = blockIdx.y, lane = threadIdx.x;
    int offset = head / 3 * 128 + lane;
    float q[4], o[4] = {};
    #pragma unroll
    for (int j = 0; j < 4; ++j) q[j] = query[token*3072 + head*128 + lane + j*32];
    float max = -INFINITY, total = 0;
    for (int t = 0; t <= past + token; ++t) {
        int index = t*1024 + offset;
        float s = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) s += q[j]*keys[index+j*32];
        s = warp_sum(s) * rsqrtf(128.0f);
        float next = fmaxf(s,max), retain = expf(max-next), add = expf(s-next);
        total = total*retain + add;
        max = next;
        #pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = o[j]*retain + add*values[index+j*32];
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) out[token*3072 + head*128 + lane + j*32] = o[j]/total;
}

extern "C" __global__ void convolve(float *v, float *k, float *q, float *history,
                                   float const *weights, int count) {
    constexpr int v_width = 9216, k_width = 1536, q_width = 512;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= v_width+k_width+q_width) return;
    float *x;
    int width;
    if (i < v_width) { x = v+i; width = v_width; }
    else if (i < v_width+k_width) { x = k+i-v_width; width = k_width; }
    else { x = q+i-v_width-k_width; width = q_width; }
    float a = history[i*3], b = history[i*3+1], c = history[i*3+2];
    float const *w = weights + i*4;
    for (int t = 0; t < count; ++t) {
        float raw = x[t*width];
        float value = a*w[0] + b*w[1] + c*w[2] + raw*w[3];
        x[t*width] = value * sigmoid(value);
        a = b; b = c; c = raw;
    }
    history[i*3] = a; history[i*3+1] = b; history[i*3+2] = c;
}

extern "C" __global__ void l2(float *x) {
    float *p = x + blockIdx.x * 64 + threadIdx.x;
    float a = *p, b = p[32];
    float s = rsqrtf(warp_sum(a*a+b*b)+1e-6f);
    *p = a*s;
    p[32] = b*s;
}

extern "C" __global__ void delta(float const *v, float const *k, float const *q,
                                float const *a, float const *beta, float const *gate,
                                float const *scale, float const *bias,
                                float *state, float *out, int count) {
    int head = blockIdx.x, lane = threadIdx.x;
    int group = head / 12;
    float *storage = state + head*64*32 + lane;
    float s[64];
    #pragma unroll
    for (int j = 0; j < 64; ++j) s[j] = storage[j*32];
    for (int t = 0; t < count; ++t) {
        float d = expf(-scale[head]*softplus(a[t*96+head]+bias[head]));
        #pragma unroll
        for (int j = 0; j < 64; ++j) s[j] *= d;
        #pragma unroll
        for (int step = 0; step < 3; ++step) {
            const float *key = k+t*1536+step*512+group*64;
            float predicted = 0;
            #pragma unroll
            for (int j = 0; j < 64; ++j) predicted += s[j]*key[j];
            float change = (v[t*9216+step*3072+head*32+lane]-predicted)
                           * sigmoid(beta[t*288+step*96+head]);
            #pragma unroll
            for (int j = 0; j < 64; ++j) s[j] += change*key[j];
        }
        float value = 0;
        const float *query = q+t*512+group*64;
        #pragma unroll
        for (int j = 0; j < 64; ++j) value += s[j]*query[j];
        int index = t*3072+head*32+lane;
        float z = gate[index];
        out[index] = value * 0.125f * (z * sigmoid(z));
    }
    #pragma unroll
    for (int j = 0; j < 64; ++j) storage[j*32] = s[j];
}
