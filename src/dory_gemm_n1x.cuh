#pragma once

#include <cuda_bf16.h>

namespace dory_n1x {

constexpr int k_panel = 32;
constexpr int threads = 256;

// Each 16-byte vector occupies four banks. Swizzle the vectors so the
// eight rows fetched by an ldmatrix instruction use separate bank groups.
__device__ __forceinline__ int swizzled_offset(int row, int vector) {
    return (vector ^ ((row / 2) & 3)) * 8;
}

template<int PanelRows>
__device__ __forceinline__ void load_panel(
    __nv_bfloat16 (*destination)[k_panel], const __nv_bfloat16 *source,
    int first_row, int first_k, int rows, int width
) {
    constexpr int vectors = k_panel / 8;
    #pragma unroll
    for (int index = threadIdx.x; index < PanelRows * vectors; index += threads) {
        int row = index / vectors;
        int vector = index % vectors;
        bool valid = first_row + row < rows;
        auto input = valid ? source + size_t(first_row + row) * width + first_k + vector * 8 : source;
        auto output = &destination[row][swizzled_offset(row, vector)];
        unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(output));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
            :: "r"(address), "l"(input), "r"(valid ? 16 : 0) : "memory");
    }
}

__device__ __forceinline__ uint4 load_fragment(
    const __nv_bfloat16 (*panel)[k_panel], int row, int vector
) {
    auto entry = &panel[row][swizzled_offset(row, vector)];
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(entry));
    uint4 fragment;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(fragment.x), "=r"(fragment.y), "=r"(fragment.z), "=r"(fragment.w)
        : "r"(address) : "memory");
    return fragment;
}

__device__ __forceinline__ void accumulate(float4 &result, uint4 a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(result.x), "+f"(result.y), "+f"(result.z), "+f"(result.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// Write the activation terms for the down projection directly into two BF16 planes.
__device__ __forceinline__ void store_pair(
    __nv_bfloat162 *output, size_t at, size_t plane_elements, float first, float second
) {
    float x = fmaxf(first, 0.0f);
    float y = fmaxf(second, 0.0f);
    x *= x;
    y *= y;
    __nv_bfloat162 high = __floats2bfloat162_rn(x, y);
    float2 rounded = __bfloat1622float2(high);
    output[at / 2] = high;
    output[(plane_elements + at) / 2] =
        __floats2bfloat162_rn(x - rounded.x, y - rounded.y);
}

// The input token count is padded to a multiple of 16. Input width is a
// multiple of k_panel and the output row count is a multiple of 16.
__device__ __forceinline__ void gemm(
    const __nv_bfloat16 *__restrict__ hi, const __nv_bfloat16 *__restrict__ lo,
    const __nv_bfloat16 *__restrict__ weights, __nv_bfloat162 *__restrict__ output,
    int width, int rows, int tokens
) {
    constexpr int row_warps = 4;
    constexpr int token_warps = 2;
    constexpr int row_tiles = 4;
    constexpr int token_tiles = 2;
    constexpr int group_rows = 4;
    constexpr int tile_rows = row_warps * row_tiles * 8;
    constexpr int tile_tokens = token_warps * token_tiles * 16;
    __shared__ __align__(128) __nv_bfloat16 shared[2][tile_rows + 2 * tile_tokens][k_panel];
    float4 high[token_tiles][row_tiles] = {};
    float4 low[token_tiles][row_tiles] = {};

    // Visit several token tiles while the same weight panels are resident in L2.
    int row_blocks = gridDim.x;
    int linear = blockIdx.x + row_blocks * blockIdx.y;
    int group_ctas = group_rows * int(gridDim.y);
    int first_row_tile = (linear / group_ctas) * group_rows;
    int local = linear % group_ctas;
    int active_rows = row_blocks - first_row_tile;
    int row_tile, token_tile;
    if (active_rows < group_rows) {
        row_tile = first_row_tile + local % active_rows;
        token_tile = local / active_rows;
    } else {
        row_tile = first_row_tile + local % group_rows;
        token_tile = local / group_rows;
    }
    int row = row_tile * tile_rows;
    int token = token_tile * tile_tokens;
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int warp_row = warp % row_warps * row_tiles * 8;
    int warp_token = warp / row_warps * token_tiles * 16;
    int a_lane_row = lane & 15;
    int a_lane_vector = lane >> 4;
    int b_lane_row = (lane & 7) + ((lane >> 4) * 8);
    int b_lane_vector = (lane >> 3) & 1;

    auto stage = [&](int buffer, int k) {
        load_panel<tile_rows>(shared[buffer], weights, row, k, rows, width);
        load_panel<tile_tokens>(shared[buffer] + tile_rows, hi, token, k, tokens, width);
        load_panel<tile_tokens>(
            shared[buffer] + tile_rows + tile_tokens, lo, token, k, tokens, width);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    stage(0, 0);
    for (int k = 0, buffer = 0; k < width; k += k_panel, buffer ^= 1) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        // Publish this panel and let all warps release the previous buffer.
        __syncthreads();
        if (k + k_panel < width) stage(buffer ^ 1, k + k_panel);

        #pragma unroll
        for (int column = 0; column < k_panel; column += 16) {
            const auto panel = shared[buffer];
            uint4 a_high[token_tiles], a_low[token_tiles], b[row_tiles / 2];
            #pragma unroll
            for (int t = 0; t < token_tiles; ++t) {
                int token_row = warp_token + t * 16 + a_lane_row;
                int vector = column / 8 + a_lane_vector;
                a_high[t] = load_fragment(panel + tile_rows, token_row, vector);
                a_low[t] = load_fragment(panel + tile_rows + tile_tokens, token_row, vector);
            }
            #pragma unroll
            for (int r = 0; r < row_tiles; r += 2) {
                int weight_row = warp_row + r * 8 + b_lane_row;
                b[r / 2] = load_fragment(panel, weight_row, column / 8 + b_lane_vector);
            }
            #pragma unroll
            for (int r = 0; r < row_tiles; r += 2) {
                uint4 weights_pair = b[r / 2];
                #pragma unroll
                for (int t = 0; t < token_tiles; ++t) {
                    accumulate(high[t][r], a_high[t], weights_pair.x, weights_pair.y);
                    accumulate(low[t][r], a_low[t], weights_pair.x, weights_pair.y);
                    accumulate(high[t][r + 1], a_high[t], weights_pair.z, weights_pair.w);
                    accumulate(low[t][r + 1], a_low[t], weights_pair.z, weights_pair.w);
                }
            }
        }
    }

    size_t plane_elements = size_t(tokens) * rows;
    #pragma unroll
    for (int t = 0; t < token_tiles; ++t) {
        int output_token = token + warp_token + t * 16 + (lane >> 2);
        #pragma unroll
        for (int r = 0; r < row_tiles; ++r) {
            int output_col = row + warp_row + r * 8 + (lane & 3) * 2;
            if (output_col < rows && output_token < tokens) {
                size_t at = size_t(output_token) * rows + output_col;
                float4 a = high[t][r];
                float4 b = low[t][r];
                store_pair(output, at, plane_elements, a.x + b.x, a.y + b.y);
                if (output_token + 8 < tokens) {
                    store_pair(
                        output, at + size_t(8) * rows, plane_elements, a.z + b.z, a.w + b.w);
                }
            }
        }
    }
}

} // namespace dory_n1x

extern "C" __global__ __launch_bounds__(256) void gemm_n1x_mlp(
    const __nv_bfloat16 *hi, const __nv_bfloat16 *lo, const __nv_bfloat16 *weights,
    __nv_bfloat162 *output, int width, int rows, int tokens
) {
    dory_n1x::gemm(hi, lo, weights, output, width, rows, tokens);
}
