// NIXL Allocation-Level Registration, Split-Path, and Coalescing Ablation Harness
// Target tiers: aikosh-5g, aikosh-20g, spot-h100-b200 (Linux + ai-dynamo/nixl)

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <nixl.h>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_us(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

struct BenchConfig {
    size_t num_tensors = 1024;
    size_t tensor_bytes = 64 * 1024; // 64 KB each -> 64 MB total slab
    int xfer_iters = 200;
    bool skip_desc_merge = false;
};

BenchConfig parse_args(int argc, char** argv) {
    BenchConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--num-tensors" && i + 1 < argc) {
            cfg.num_tensors = std::stoull(argv[++i]);
        } else if (arg == "--tensor-bytes" && i + 1 < argc) {
            cfg.tensor_bytes = std::stoull(argv[++i]);
        } else if (arg == "--iters" && i + 1 < argc) {
            cfg.xfer_iters = std::stoi(argv[++i]);
        } else if (arg == "--skip-desc-merge") {
            cfg.skip_desc_merge = true;
        }
    }
    return cfg;
}

} // namespace

int main(int argc, char** argv) {
    const BenchConfig cfg = parse_args(argc, argv);
    const size_t total_bytes = cfg.num_tensors * cfg.tensor_bytes;

    std::vector<uint8_t> src_arena(total_bytes, 0x3C);
    std::vector<uint8_t> dst_arena(total_bytes, 0x00);

    nixlAgentConfig agent_cfg(true);
    nixlAgent sender("p2_sender", agent_cfg);
    nixlAgent receiver("p2_receiver", agent_cfg);

    nixl_b_params_t init_params;
    nixlBackendH* ucx_s = nullptr;
    nixlBackendH* ucx_r = nullptr;
    if (sender.createBackend("UCX", init_params, ucx_s) != NIXL_SUCCESS ||
        receiver.createBackend("UCX", init_params, ucx_r) != NIXL_SUCCESS) {
        std::cerr << "Failed to create UCX backend (ensure UCX is installed on Linux tier)\n";
        return 1;
    }

    // 1. Per-tensor registration (1,024+ descriptors)
    nixl_reg_dlist_t per_tensor_src(DRAM_SEG);
    nixl_reg_dlist_t per_tensor_dst(DRAM_SEG);
    for (size_t i = 0; i < cfg.num_tensors; ++i) {
        per_tensor_src.addDesc(nixlBlobDesc(
            reinterpret_cast<uintptr_t>(src_arena.data() + i * cfg.tensor_bytes),
            cfg.tensor_bytes, 0));
        per_tensor_dst.addDesc(nixlBlobDesc(
            reinterpret_cast<uintptr_t>(dst_arena.data() + i * cfg.tensor_bytes),
            cfg.tensor_bytes, 0));
    }

    auto t0 = Clock::now();
    sender.registerMem(per_tensor_src);
    auto t1 = Clock::now();
    const double per_tensor_reg_us = elapsed_us(t0, t1);
    receiver.registerMem(per_tensor_dst);

    // 2. Contiguous slab registration (1 descriptor)
    nixl_reg_dlist_t slab_src(DRAM_SEG);
    slab_src.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(src_arena.data()), total_bytes, 0));
    auto t2 = Clock::now();
    sender.registerMem(slab_src);
    auto t3 = Clock::now();
    const double slab_reg_us = elapsed_us(t2, t3);

    // Exchange metadata
    std::string recv_md;
    receiver.getLocalMD(recv_md);
    std::string remote_name;
    sender.loadRemoteMD(recv_md, remote_name);

    // 3. Split-path (prepXferDlist + makeXferReq) vs repeated createXferReq
    nixl_opt_args_t extra_params;
    extra_params.skipDescMerge = cfg.skip_desc_merge;

    nixl_xfer_dlist_t src_dlist(DRAM_SEG);
    nixl_xfer_dlist_t dst_dlist(DRAM_SEG);
    for (size_t i = 0; i < cfg.num_tensors; ++i) {
        src_dlist.addDesc(nixlBasicDesc(
            reinterpret_cast<uintptr_t>(src_arena.data() + i * cfg.tensor_bytes),
            cfg.tensor_bytes, 0));
        dst_dlist.addDesc(nixlBasicDesc(
            reinterpret_cast<uintptr_t>(dst_arena.data() + i * cfg.tensor_bytes),
            cfg.tensor_bytes, 0));
    }

    nixlDlistH* src_h = nullptr;
    nixlDlistH* dst_h = nullptr;
    auto t_prep0 = Clock::now();
    sender.prepXferDlist(NIXL_INIT_AGENT, src_dlist, src_h, &extra_params);
    sender.prepXferDlist(remote_name, dst_dlist, dst_h, &extra_params);
    auto t_prep1 = Clock::now();

    std::vector<int> indices(cfg.num_tensors);
    std::iota(indices.begin(), indices.end(), 0);

    double make_req_us = 0.0;
    double create_req_us = 0.0;
    double total_post_us = 0.0;
    double total_xfer_us = 0.0;
    size_t total_telem_bytes = 0;

    for (int it = 0; it < cfg.xfer_iters; ++it) {
        nixlXferReqH* req = nullptr;
        auto m0 = Clock::now();
        sender.makeXferReq(NIXL_WRITE, src_h, indices, dst_h, indices, req, &extra_params);
        auto m1 = Clock::now();
        make_req_us += elapsed_us(m0, m1);

        sender.postXferReq(req);
        while (sender.getXferStatus(req) == NIXL_IN_PROG) {}

        nixl_xfer_telem_t telem{};
        if (sender.getXferTelemetry(req, telem) == NIXL_SUCCESS) {
            total_post_us += static_cast<double>(telem.postDuration.count());
            total_xfer_us += static_cast<double>(telem.xferDuration.count());
            total_telem_bytes += telem.totalBytes;
        }
        sender.releaseXferReq(req);
    }

    for (int it = 0; it < cfg.xfer_iters; ++it) {
        nixlXferReqH* req = nullptr;
        auto c0 = Clock::now();
        sender.createXferReq(NIXL_WRITE, src_dlist, dst_dlist, remote_name, req, &extra_params);
        auto c1 = Clock::now();
        create_req_us += elapsed_us(c0, c1);
        sender.releaseXferReq(req);
    }

    std::cout << "{\n"
              << "  \"num_tensors\": " << cfg.num_tensors << ",\n"
              << "  \"total_bytes\": " << total_bytes << ",\n"
              << "  \"skip_desc_merge\": " << (cfg.skip_desc_merge ? "true" : "false") << ",\n"
              << "  \"per_tensor_reg_us\": " << per_tensor_reg_us << ",\n"
              << "  \"slab_reg_us\": " << slab_reg_us << ",\n"
              << "  \"reg_speedup_x\": " << (per_tensor_reg_us / std::max(slab_reg_us, 1e-6)) << ",\n"
              << "  \"prep_dlist_us\": " << elapsed_us(t_prep0, t_prep1) << ",\n"
              << "  \"avg_make_xfer_req_us\": " << (make_req_us / cfg.xfer_iters) << ",\n"
              << "  \"avg_create_xfer_req_us\": " << (create_req_us / cfg.xfer_iters) << ",\n"
              << "  \"lookup_speedup_x\": " << (create_req_us / std::max(make_req_us, 1e-6)) << ",\n"
              << "  \"avg_post_duration_us\": " << (total_post_us / cfg.xfer_iters) << ",\n"
              << "  \"avg_xfer_duration_us\": " << (total_xfer_us / cfg.xfer_iters) << ",\n"
              << "  \"telemetry_total_bytes\": " << total_telem_bytes << "\n"
              << "}\n";

    sender.releasedDlistH(src_h);
    sender.releasedDlistH(dst_h);
    return 0;
}
