#include <torch/extension.h>
#include <vector>

std::vector<at::Tensor> encode_xor_delta_cuda(
    at::Tensor w_prev,
    at::Tensor w_new);

void decode_xor_delta_inplace_cuda(
    at::Tensor w_prev,
    at::Tensor hi_masks,
    at::Tensor lo_masks,
    at::Tensor packed_bytes);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("encode_xor_delta_cuda", &encode_xor_delta_cuda, "BF16 XOR-delta encode (CUDA)");
    m.def("decode_xor_delta_inplace_cuda", &decode_xor_delta_inplace_cuda, "BF16 XOR-delta in-place decode (CUDA)");
}
