#include <cuda_bf16.h>
#include <mma.h>
#include "dory_gemm_n1x.cuh"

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

// Cooperatively load one weight panel for all 64 tokens in a block.
extern "C" __global__ void gemm_tiled(
    __nv_bfloat16 const *hi, __nv_bfloat16 const *lo, __nv_bfloat16 const *weights,
    float *out, int width, int rows, int tokens) {
    constexpr int RowWarps = 4, TokenWarps = 2, Depth = 64;
    constexpr int local_tiles = 2;
    constexpr int tile_rows = RowWarps * 16;
    constexpr int tile_tokens = TokenWarps * local_tiles * 16;
    constexpr int threads = RowWarps * TokenWarps * 32;
    constexpr int stride = Depth + 16;
    constexpr int vectors = Depth / 8;
    __shared__ __align__(32) __nv_bfloat16 shared_weights[tile_rows][stride];
    __shared__ __align__(32) __nv_bfloat16 shared_hi[tile_tokens][stride];
    __shared__ __align__(32) __nv_bfloat16 shared_lo[tile_tokens][stride];

    using OperandA = wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major>;
    using OperandB = wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>;
    using Accum = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
    Accum major[local_tiles], minor[local_tiles];
    #pragma unroll
    for (int tile = 0; tile < local_tiles; ++tile) {
        wmma::fill_fragment(major[tile], 0.0f);
        wmma::fill_fragment(minor[tile], 0.0f);
    }
    int row = blockIdx.x * tile_rows;
    int token = blockIdx.y * tile_tokens;
    int warp = threadIdx.x / 32;
    int warp_row = warp % RowWarps * 16;
    int warp_token = warp / RowWarps * local_tiles * 16;
    for (int k = 0; k < width; k += Depth) {
        for (int i = threadIdx.x; i < tile_rows * vectors; i += threads) {
            int r = i / vectors, col = i % vectors * 8;
            uint4 value = {};
            if (row + r < rows) {
                value = *reinterpret_cast<uint4 const *>(weights + (row+r)*width + k+col);
            }
            *reinterpret_cast<uint4 *>(&shared_weights[r][col]) = value;
        }
        for (int i = threadIdx.x; i < tile_tokens * vectors; i += threads) {
            int t = i / vectors, col = i % vectors * 8;
            uint4 high = {}, low = {};
            if (token + t < tokens) {
                high = *reinterpret_cast<uint4 const *>(hi + (token+t)*width + k+col);
                low = *reinterpret_cast<uint4 const *>(lo + (token+t)*width + k+col);
            }
            *reinterpret_cast<uint4 *>(&shared_hi[t][col]) = high;
            *reinterpret_cast<uint4 *>(&shared_lo[t][col]) = low;
        }
        __syncthreads();
        #pragma unroll
        for (int panel = 0; panel < Depth; panel += 16) {
            OperandB b;
            wmma::load_matrix_sync(b, &shared_weights[warp_row][panel], stride);
            #pragma unroll
            for (int tile = 0; tile < local_tiles; ++tile) {
                OperandA a;
                wmma::load_matrix_sync(a, &shared_hi[warp_token+tile*16][panel], stride);
                wmma::mma_sync(major[tile], a, b, major[tile]);
                wmma::load_matrix_sync(a, &shared_lo[warp_token+tile*16][panel], stride);
                wmma::mma_sync(minor[tile], a, b, minor[tile]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int tile = 0; tile < local_tiles; ++tile) {
        int t = token + warp_token + tile * 16;
        if (t < tokens && row + warp_row < rows) {
            #pragma unroll
            for (int i = 0; i < major[tile].num_elements; ++i) major[tile].x[i] += minor[tile].x[i];
            wmma::store_matrix_sync(
                out + t*rows + row + warp_row, major[tile], rows, wmma::mem_row_major);
        }
    }
}

// Each block reduces one output row. Stream the BF16 weight loads through
// L2 so the repeatedly used FP32 input vector can stay in L1.
extern "C" __global__ void matvec_decode(unsigned short const *weights, float const *input,
                                        float *output, unsigned rows, unsigned columns) {
    constexpr unsigned threads = 256, warps = threads / 32;
    __shared__ float warp_totals[warps];
    unsigned row = blockIdx.x, lane = threadIdx.x % 32;
    if (row >= rows) return;
    auto weight = reinterpret_cast<uint2 const *>(weights + size_t(row) * columns);
    auto values = reinterpret_cast<float4 const *>(input);
    float4 sum = {};
    #pragma unroll 2
    for (unsigned group = threadIdx.x; group < columns / 4; group += threads) {
        uint2 packed;
        asm("ld.global.cg.v2.u32 {%0,%1}, [%2];"
            : "=r"(packed.x), "=r"(packed.y) : "l"(weight + group) : "memory");
        float4 v = values[group];
        sum.x = __fmaf_rn(__uint_as_float(packed.x << 16), v.x, sum.x);
        sum.y = __fmaf_rn(__uint_as_float(packed.x & 0xffff0000u), v.y, sum.y);
        sum.z = __fmaf_rn(__uint_as_float(packed.y << 16), v.z, sum.z);
        sum.w = __fmaf_rn(__uint_as_float(packed.y & 0xffff0000u), v.w, sum.w);
    }

    float partial = warp_sum((sum.x + sum.y) + (sum.z + sum.w));
    if (lane == 0) warp_totals[threadIdx.x / 32] = partial;
    __syncthreads();
    if (threadIdx.x < 32) {
        float total = warp_sum(lane < warps ? warp_totals[lane] : 0.0f);
        if (lane == 0) output[row] = total;
    }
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

extern "C" __global__ void merge_products(
    float4 *out, float4 const *hi, float4 const *lo, int quads) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < quads) {
        float4 a = hi[i], b = lo[i];
        out[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

extern "C" __global__ void merge_relu_squared_pack(
    float4 const *product_hi, float4 const *product_lo,
    __nv_bfloat162 *packed_hi, __nv_bfloat162 *packed_lo, int quads, int padded_quads) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= padded_quads) return;
    float4 activated = {};
    if (i < quads) {
        float4 hi = product_hi[i], lo = product_lo[i];
        activated = make_float4(fmaxf(hi.x + lo.x, 0.0f), fmaxf(hi.y + lo.y, 0.0f),
                                fmaxf(hi.z + lo.z, 0.0f), fmaxf(hi.w + lo.w, 0.0f));
        activated.x *= activated.x;
        activated.y *= activated.y;
        activated.z *= activated.z;
        activated.w *= activated.w;
    }
    __nv_bfloat162 high_xy = __floats2bfloat162_rn(activated.x, activated.y);
    __nv_bfloat162 high_zw = __floats2bfloat162_rn(activated.z, activated.w);
    float2 rounded_xy = __bfloat1622float2(high_xy), rounded_zw = __bfloat1622float2(high_zw);
    packed_hi[2 * i] = high_xy;
    packed_hi[2 * i + 1] = high_zw;
    packed_lo[2 * i] = __floats2bfloat162_rn(activated.x - rounded_xy.x, activated.y - rounded_xy.y);
    packed_lo[2 * i + 1] = __floats2bfloat162_rn(activated.z - rounded_zw.x, activated.w - rounded_zw.y);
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

extern "C" __global__ void append_kv(float *keys, float *values, float const *key,
                                    float const *value, int const *position) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    int index = *position * 1024 + lane;
    keys[index] = key[lane];
    values[index] = value[lane];
}

struct AttentionPartial {
    float maximum;
    float total;
    float values[4];
};

__device__ __forceinline__ AttentionPartial attention_range(
    float const *query, float const *keys, float const *values,
    int head, int token, int lane, int begin, int end) {
    const int kv_offset = head / 3 * 128 + lane;
    AttentionPartial partial = {-INFINITY, 0.0f, {}};
    float q[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) q[j] = query[token*3072 + head*128 + lane + j*32];
    for (int t = begin; t < end; ++t) {
        int index = t*1024 + kv_offset;
        float s = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) s += q[j]*keys[index+j*32];
        s = warp_sum(s) * rsqrtf(128.0f);
        float next = fmaxf(s, partial.maximum);
        float retain = expf(partial.maximum - next), add = expf(s - next);
        partial.total = partial.total * retain + add;
        partial.maximum = next;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            partial.values[j] = partial.values[j] * retain + add * values[index+j*32];
        }
    }
    return partial;
}

__device__ __forceinline__ void write_attention(
    float *out, int lane, AttentionPartial const &partial) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) out[lane+j*32] = partial.values[j] / partial.total;
}

extern "C" __global__ void attention(float const *query, float const *keys, float const *values,
                                    float *out, int past, int const *position) {
    int head = blockIdx.x, token = blockIdx.y, lane = threadIdx.x;
    int count = (position ? *position : past) + token + 1;
    AttentionPartial partial = attention_range(query, keys, values, head, token, lane, 0, count);
    write_attention(out + token*3072 + head*128, lane, partial);
}

// One CTA per query head and token. Each warp scores a contiguous strip, then the
// first warp merges the unnormalized FP32 softmax states.
extern "C" __global__ void attention_split(float const *query, float const *keys,
                                           float const *values, float *out,
                                           int past, int const *position) {
    constexpr int splits = 8;
    __shared__ float maxima[splits], totals[splits], partials[splits][128];
    int head = blockIdx.x, token = blockIdx.y, lane = threadIdx.x % 32, split = threadIdx.x / 32;
    int count = (position ? *position : past) + token + 1;
    float *destination = out + token*3072 + head*128;
    if (count < 128) {
        if (split == 0) {
            AttentionPartial partial = attention_range(query, keys, values, head, token, lane, 0, count);
            write_attention(destination, lane, partial);
        }
        return;
    }
    int begin = count * split / splits, end = count * (split + 1) / splits;
    AttentionPartial partial = attention_range(query, keys, values, head, token, lane, begin, end);
    if (lane == 0) {
        maxima[split] = partial.maximum;
        totals[split] = partial.total;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) partials[split][lane+j*32] = partial.values[j];
    __syncthreads();
    if (split != 0) return;

    AttentionPartial merged = {-INFINITY, 0.0f, {}};
    #pragma unroll
    for (int part = 0; part < splits; ++part) {
        merged.maximum = fmaxf(merged.maximum, maxima[part]);
    }
    #pragma unroll
    for (int part = 0; part < splits; ++part) {
        float scale = expf(maxima[part] - merged.maximum);
        merged.total += totals[part] * scale;
        #pragma unroll
        for (int j = 0; j < 4; ++j) merged.values[j] += partials[part][lane+j*32] * scale;
    }
    write_attention(destination, lane, merged);
}

// A CTA covers up to eight (query token, query head) pairs in one KV
// group. The warps load a shared tile of cached keys and values, then each
// query warp handles the causal mask for its own token.
extern "C" __global__ __launch_bounds__(256, 2) void attention_prefill_tile(
    float const *query, float const *keys, float const *values, float *output,
    int past, int count
) {
    constexpr int tile = 16, width = 128, stride = width + 4;
    constexpr int kv_width = 8 * width, q_width = 24 * width;
    constexpr unsigned lanes = 0xffffffffu;
    __shared__ float cached_keys[tile][stride];
    __shared__ float cached_values[tile][width];

    int group = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int first = blockIdx.y * 8, row = first + warp, token = row / 3;
    int head = group * 3 + row % 3;
    int visible = past + token + 1;
    int max_visible = past + (min(first + 8, count * 3) + 2) / 3;
    int key_lane = lane % 4, key_slot = lane / 4;

    float q[32] = {};
    if (token < count) {
        const float *q_row = query + token * q_width + head * width + key_lane;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            q[j] = q_row[j * 4];
        }
    }

    float maximum = -INFINITY, normalizer = 0.0f;
    float numerator[4] = {};
    for (int base = 0; base < max_visible; base += tile) {
        // Store cache rows with four extra columns to separate the banks
        // used by the eight score groups in a query warp.
        #pragma unroll
        for (int i = threadIdx.x; i < tile * width; i += 256) {
            int key = i / width, feature = i % width;
            int absolute = base + key;
            int index = absolute * kv_width + group * width + feature;
            cached_keys[key][feature] = absolute < max_visible ? keys[index] : 0.0f;
            cached_values[key][feature] = absolute < max_visible ? values[index] : 0.0f;
        }
        __syncthreads();

        if (token < count && base < visible) {
            float scores[2];
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                int key = half * 8 + key_slot;
                float score = 0.0f;
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    score += q[j] * cached_keys[key][j * 4 + key_lane];
                }
                score += __shfl_xor_sync(lanes, score, 2, 4);
                score += __shfl_xor_sync(lanes, score, 1, 4);
                scores[half] = base + key < visible ? score * rsqrtf(128.0f) : -INFINITY;
            }

            float tile_max = fmaxf(scores[0], scores[1]);
            #pragma unroll
            for (int offset = 16; offset >= 4; offset /= 2) {
                tile_max = fmaxf(tile_max, __shfl_xor_sync(lanes, tile_max, offset));
            }
            float new_max = fmaxf(maximum, tile_max);
            float retain = expf(maximum - new_max);
            float weight[2] = {expf(scores[0] - new_max), expf(scores[1] - new_max)};
            float total = weight[0] + weight[1];
            #pragma unroll
            for (int offset = 16; offset >= 4; offset /= 2) {
                total += __shfl_xor_sync(lanes, total, offset);
            }
            normalizer = normalizer * retain + total;
            maximum = new_max;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                numerator[j] *= retain;
            }
            #pragma unroll
            for (int key = 0; key < tile; ++key) {
                if (base + key < visible) {
                    float p = __shfl_sync(lanes, weight[key / 8], (key % 8) * 4);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        numerator[j] += p * cached_values[key][lane + j * 32];
                    }
                }
            }
        }
        __syncthreads();
    }
    if (token < count) {
        float *destination = output + token * q_width + head * width + lane;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            destination[j * 32] = numerator[j] / normalizer;
        }
    }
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

extern "C" __global__ void delta_prepare(
    float *a, float *beta, const float *scale, const float *bias, int count
) {
    constexpr int heads = 96;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * heads) return;
    int head = i % heads, token = i / heads;
    a[i] = expf(-scale[head] * softplus(a[i] + bias[head]));
    #pragma unroll
    for (int step = 0; step < 3; ++step) {
        int j = token * 288 + step * heads + head;
        beta[j] = sigmoid(beta[j]);
    }
}

// Four lanes per value channel, with sixteen FP32 state cells per lane.
// For large batches, each block advances eight independent value channels.
template<bool Prepared>
__device__ __forceinline__ void delta_prefill_impl(
    const float *__restrict__ v, const float *__restrict__ k, const float *__restrict__ q,
    const float *__restrict__ a, const float *__restrict__ beta, const float *__restrict__ gate,
    const float *__restrict__ scale, const float *__restrict__ bias,
    float *__restrict__ state, float *__restrict__ out, int count
) {
    constexpr int parts = 4;
    constexpr int key_size = 64;
    constexpr int value_size = 32;
    constexpr int keys_per_lane = key_size / parts;
    const int head = blockIdx.x;
    const int part = threadIdx.x % parts;
    const int channel = blockIdx.y * (Prepared ? 8 : 32) + threadIdx.x / parts;
    const int group = head / 12;
    float *storage = state + head * key_size * value_size + part * value_size + channel;

    float s[keys_per_lane];
    #pragma unroll
    for (int j = 0; j < keys_per_lane; ++j) {
        s[j] = storage[j * parts * value_size];
    }

    for (int token = 0; token < count; ++token) {
        float decay = a[token * 96 + head];
        if constexpr (!Prepared) {
            decay = expf(-scale[head] * softplus(decay + bias[head]));
        }
        #pragma unroll
        for (int j = 0; j < keys_per_lane; ++j) {
            s[j] *= decay;
        }
        #pragma unroll
        for (int step = 0; step < 3; ++step) {
            const float *key = k + token * 1536 + step * 512 + group * key_size + part;
            float predicted = 0.0f;
            #pragma unroll
            for (int j = 0; j < keys_per_lane; ++j) {
                predicted += s[j] * key[j * parts];
            }
            predicted += __shfl_xor_sync(0xffffffffu, predicted, 2, parts);
            predicted += __shfl_xor_sync(0xffffffffu, predicted, 1, parts);
            float rate = beta[token * 288 + step * 96 + head];
            if constexpr (!Prepared) {
                rate = sigmoid(rate);
            }
            const float change =
                (v[token * 9216 + step * 3072 + head * value_size + channel] - predicted) * rate;
            #pragma unroll
            for (int j = 0; j < keys_per_lane; ++j) {
                s[j] += change * key[j * parts];
            }
        }
        const float *query = q + token * 512 + group * key_size + part;
        float value = 0.0f;
        #pragma unroll
        for (int j = 0; j < keys_per_lane; ++j) {
            value += s[j] * query[j * parts];
        }
        value += __shfl_xor_sync(0xffffffffu, value, 2, parts);
        value += __shfl_xor_sync(0xffffffffu, value, 1, parts);
        if (part == 0) {
            const int index = token * 3072 + head * value_size + channel;
            const float z = gate[index];
            out[index] = value * 0.125f * (z * sigmoid(z));
        }
    }
    #pragma unroll
    for (int j = 0; j < keys_per_lane; ++j) {
        storage[j * parts * value_size] = s[j];
    }
}

extern "C" __global__ __launch_bounds__(128) void delta_prefill(
    const float *v, const float *k, const float *q, const float *a,
    const float *beta, const float *gate, const float *scale, const float *bias,
    float *state, float *out, int count
) {
    delta_prefill_impl<false>(v, k, q, a, beta, gate, scale, bias, state, out, count);
}

extern "C" __global__ __launch_bounds__(32) void delta_prefill_prepared(
    const float *v, const float *k, const float *q, const float *a,
    const float *beta, const float *gate, const float *scale, const float *bias,
    float *state, float *out, int count
) {
    delta_prefill_impl<true>(v, k, q, a, beta, gate, scale, bias, state, out, count);
}
