#include <ATen/ATen.h>
#include <cstdint>
#include <cuda_runtime.h>
#include <vector>

namespace {

constexpr int kBlockThreads = 256;
constexpr int kWarpSize = 32;

__global__ void xor_delta_count_kernel(
    const uint16_t* __restrict__ w_prev,
    const uint16_t* __restrict__ w_new,
    uint32_t* __restrict__ hi_masks,
    uint32_t* __restrict__ lo_masks,
    int64_t* __restrict__ warp_bytes,
    int64_t num_elems,
    int64_t num_warps) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t warp_id = idx >> 5;
    const int lane = threadIdx.x & 31;

    uint8_t hi = 0;
    uint8_t lo = 0;
    if (idx < num_elems) {
        const uint16_t d = __ldg(&w_prev[idx]) ^ __ldg(&w_new[idx]);
        hi = static_cast<uint8_t>(d >> 8);
        lo = static_cast<uint8_t>(d & 0xFFu);
    }

    const uint32_t hi_mask = __ballot_sync(0xFFFFFFFFu, hi != 0);
    const uint32_t lo_mask = __ballot_sync(0xFFFFFFFFu, lo != 0);

    if (lane == 0 && warp_id < num_warps) {
        hi_masks[warp_id] = hi_mask;
        lo_masks[warp_id] = lo_mask;
        warp_bytes[warp_id] = static_cast<int64_t>(__popc(hi_mask) + __popc(lo_mask));
    }
}

__global__ void xor_delta_pack_kernel(
    const uint16_t* __restrict__ w_prev,
    const uint16_t* __restrict__ w_new,
    const uint32_t* __restrict__ hi_masks,
    const uint32_t* __restrict__ lo_masks,
    const int64_t* __restrict__ warp_ends,
    uint8_t* __restrict__ packed_bytes,
    int64_t num_elems,
    int64_t num_warps) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t warp_id = idx >> 5;
    if (warp_id >= num_warps) {
        return;
    }

    const uint32_t hi_mask = hi_masks[warp_id];
    const uint32_t lo_mask = lo_masks[warp_id];
    if ((hi_mask | lo_mask) == 0u) {
        return;
    }

    const int lane = threadIdx.x & 31;
    const int hi_total = __popc(hi_mask);
    const int lo_total = __popc(lo_mask);
    const int64_t warp_base = warp_ends[warp_id] - static_cast<int64_t>(hi_total + lo_total);
    const uint32_t lane_mask = (1u << lane) - 1u;

    if (idx < num_elems) {
        const uint16_t d = __ldg(&w_prev[idx]) ^ __ldg(&w_new[idx]);
        const uint8_t hi = static_cast<uint8_t>(d >> 8);
        const uint8_t lo = static_cast<uint8_t>(d & 0xFFu);

        if (hi != 0) {
            const int pos = __popc(hi_mask & lane_mask);
            packed_bytes[warp_base + pos] = hi;
        }
        if (lo != 0) {
            const int pos = hi_total + __popc(lo_mask & lane_mask);
            packed_bytes[warp_base + pos] = lo;
        }
    }
}

__global__ void xor_delta_decode_counts_kernel(
    const uint32_t* __restrict__ hi_masks,
    const uint32_t* __restrict__ lo_masks,
    int64_t* __restrict__ warp_bytes,
    int64_t num_warps) {
    const int64_t warp_id = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (warp_id < num_warps) {
        warp_bytes[warp_id] = static_cast<int64_t>(
            __popc(hi_masks[warp_id]) + __popc(lo_masks[warp_id]));
    }
}

__global__ void xor_delta_unpack_inplace_kernel(
    uint16_t* __restrict__ w_prev,
    const uint32_t* __restrict__ hi_masks,
    const uint32_t* __restrict__ lo_masks,
    const int64_t* __restrict__ warp_ends,
    const uint8_t* __restrict__ packed_bytes,
    int64_t num_elems,
    int64_t num_warps) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t warp_id = idx >> 5;
    if (warp_id >= num_warps) {
        return;
    }

    const uint32_t hi_mask = hi_masks[warp_id];
    const uint32_t lo_mask = lo_masks[warp_id];
    if ((hi_mask | lo_mask) == 0u) {
        return;
    }

    const int lane = threadIdx.x & 31;
    const int hi_total = __popc(hi_mask);
    const int lo_total = __popc(lo_mask);
    const int64_t warp_base = warp_ends[warp_id] - static_cast<int64_t>(hi_total + lo_total);
    const uint32_t lane_mask = (1u << lane) - 1u;

    if (idx < num_elems) {
        const uint8_t hi = ((hi_mask >> lane) & 1u)
            ? packed_bytes[warp_base + __popc(hi_mask & lane_mask)]
            : 0u;
        const uint8_t lo = ((lo_mask >> lane) & 1u)
            ? packed_bytes[warp_base + hi_total + __popc(lo_mask & lane_mask)]
            : 0u;
        const uint16_t delta = (static_cast<uint16_t>(hi) << 8) | static_cast<uint16_t>(lo);
        if (delta != 0u) {
            w_prev[idx] ^= delta;
        }
    }
}

} // namespace

std::vector<at::Tensor> encode_xor_delta_cuda(
    at::Tensor w_prev,
    at::Tensor w_new) {
    TORCH_CHECK(w_prev.is_cuda() && w_new.is_cuda(), "Tensors must be on CUDA");
    TORCH_CHECK(w_prev.dtype() == at::kBFloat16 && w_new.dtype() == at::kBFloat16,
                "Tensors must be bfloat16");
    TORCH_CHECK(w_prev.is_contiguous() && w_new.is_contiguous(),
                "Tensors must be contiguous");
    TORCH_CHECK(w_prev.numel() == w_new.numel(), "Element counts must match");

    const int64_t num_elems = w_prev.numel();
    const int64_t num_warps = (num_elems + kWarpSize - 1) / kWarpSize;

    auto opts_u32 = w_prev.options().dtype(at::kUInt32);
    auto opts_i64 = w_prev.options().dtype(at::kLong);
    auto opts_u8 = w_prev.options().dtype(at::kByte);

    auto hi_masks = at::empty({num_warps}, opts_u32);
    auto lo_masks = at::empty({num_warps}, opts_u32);
    auto warp_bytes = at::empty({num_warps}, opts_i64);

    if (num_elems == 0) {
        return {hi_masks, lo_masks, at::empty({0}, opts_u8)};
    }

    const int64_t blocks = (num_warps * kWarpSize + kBlockThreads - 1) / kBlockThreads;
    const uint16_t* prev_ptr = reinterpret_cast<const uint16_t*>(w_prev.data_ptr<at::BFloat16>());
    const uint16_t* new_ptr = reinterpret_cast<const uint16_t*>(w_new.data_ptr<at::BFloat16>());

    xor_delta_count_kernel<<<blocks, kBlockThreads>>>(
        prev_ptr,
        new_ptr,
        hi_masks.data_ptr<uint32_t>(),
        lo_masks.data_ptr<uint32_t>(),
        warp_bytes.data_ptr<int64_t>(),
        num_elems,
        num_warps);

    auto warp_ends = at::cumsum(warp_bytes, 0, at::kLong);
    const int64_t total_bytes = warp_ends[-1].item<int64_t>();
    auto packed_bytes = at::empty({total_bytes}, opts_u8);

    if (total_bytes > 0) {
        xor_delta_pack_kernel<<<blocks, kBlockThreads>>>(
            prev_ptr,
            new_ptr,
            hi_masks.data_ptr<uint32_t>(),
            lo_masks.data_ptr<uint32_t>(),
            warp_ends.data_ptr<int64_t>(),
            packed_bytes.data_ptr<uint8_t>(),
            num_elems,
            num_warps);
    }

    return {hi_masks, lo_masks, packed_bytes};
}

void decode_xor_delta_inplace_cuda(
    at::Tensor w_prev,
    at::Tensor hi_masks,
    at::Tensor lo_masks,
    at::Tensor packed_bytes) {
    TORCH_CHECK(w_prev.is_cuda(), "w_prev must be on CUDA");
    TORCH_CHECK(w_prev.dtype() == at::kBFloat16, "w_prev must be bfloat16");
    TORCH_CHECK(w_prev.is_contiguous(), "w_prev must be contiguous");
    TORCH_CHECK(hi_masks.is_cuda() && hi_masks.dtype() == at::kUInt32 &&
                    hi_masks.is_contiguous(),
                "hi_masks must be contiguous uint32 CUDA tensor");
    TORCH_CHECK(lo_masks.is_cuda() && lo_masks.dtype() == at::kUInt32 &&
                    lo_masks.is_contiguous(),
                "lo_masks must be contiguous uint32 CUDA tensor");
    TORCH_CHECK(packed_bytes.is_cuda() && packed_bytes.dtype() == at::kByte &&
                    packed_bytes.is_contiguous(),
                "packed_bytes must be contiguous uint8 CUDA tensor");
    TORCH_CHECK(hi_masks.numel() == lo_masks.numel(),
                "hi_masks and lo_masks must have the same length");

    const int64_t num_elems = w_prev.numel();
    const int64_t expected_warps = (num_elems + kWarpSize - 1) / kWarpSize;
    TORCH_CHECK(hi_masks.numel() == expected_warps,
                "mask length must equal ceil(num_elems / 32)");
    TORCH_CHECK(packed_bytes.numel() <= 2 * num_elems,
                "packed_bytes longer than 2 bytes per element");
    const int64_t num_warps = hi_masks.numel();
    if (num_elems == 0 || packed_bytes.numel() == 0) {
        return;
    }

    auto warp_bytes = at::empty({num_warps}, w_prev.options().dtype(at::kLong));
    const int64_t count_blocks = (num_warps + kBlockThreads - 1) / kBlockThreads;
    xor_delta_decode_counts_kernel<<<count_blocks, kBlockThreads>>>(
        hi_masks.data_ptr<uint32_t>(),
        lo_masks.data_ptr<uint32_t>(),
        warp_bytes.data_ptr<int64_t>(),
        num_warps);

    auto warp_ends = at::cumsum(warp_bytes, 0, at::kLong);
    const int64_t blocks = (num_warps * kWarpSize + kBlockThreads - 1) / kBlockThreads;
    uint16_t* prev_ptr = reinterpret_cast<uint16_t*>(w_prev.data_ptr<at::BFloat16>());

    xor_delta_unpack_inplace_kernel<<<blocks, kBlockThreads>>>(
        prev_ptr,
        hi_masks.data_ptr<uint32_t>(),
        lo_masks.data_ptr<uint32_t>(),
        warp_ends.data_ptr<int64_t>(),
        packed_bytes.data_ptr<uint8_t>(),
        num_elems,
        num_warps);
}
