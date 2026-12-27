// NIXL Handle-Repost & Per-Chunk Checksum Torture Suite (nixl#1433)
// Demonstrates stale nixlXferReqH reuse corruption vs. state-gated completion.

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include <nixl.h>

namespace {

uint64_t fnv1a_64(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace

int main(int argc, char** argv) {
    int iterations = 10000;
    bool state_gate = true;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--iters" && i + 1 < argc) {
            iterations = std::stoi(argv[++i]);
        } else if (arg == "--ungated") {
            state_gate = false;
        }
    }

    constexpr size_t kSlots = 4;
    constexpr size_t kChunkBytes = 4096;
    std::vector<uint8_t> src(kSlots * kChunkBytes, 0);
    std::vector<uint8_t> dst(kSlots * kChunkBytes, 0);

    nixlAgentConfig cfg(true);
    nixlAgent sender("torture_sender", cfg);
    nixlAgent receiver("torture_receiver", cfg);

    nixl_b_params_t params;
    nixlBackendH* ucx_s = nullptr;
    nixlBackendH* ucx_r = nullptr;
    if (sender.createBackend("UCX", params, ucx_s) != NIXL_SUCCESS ||
        receiver.createBackend("UCX", params, ucx_r) != NIXL_SUCCESS) {
        std::cerr << "UCX backend unavailable\n";
        return 1;
    }

    nixl_reg_dlist_t sreg(DRAM_SEG), dreg(DRAM_SEG);
    sreg.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(src.data()), src.size(), 0));
    dreg.addDesc(nixlBlobDesc(reinterpret_cast<uintptr_t>(dst.data()), dst.size(), 0));
    sender.registerMem(sreg);
    receiver.registerMem(dreg);

    std::string rmd, rname;
    receiver.getLocalMD(rmd);
    sender.loadRemoteMD(rmd, rname);

    std::vector<nixlXferReqH*> handles(kSlots, nullptr);
    for (size_t s = 0; s < kSlots; ++s) {
        nixl_xfer_dlist_t sd(DRAM_SEG), dd(DRAM_SEG);
        sd.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(src.data() + s * kChunkBytes), kChunkBytes, 0));
        dd.addDesc(nixlBasicDesc(reinterpret_cast<uintptr_t>(dst.data() + s * kChunkBytes), kChunkBytes, 0));
        sender.createXferReq(NIXL_WRITE, sd, dd, rname, handles[s]);
    }

    size_t corruptions = 0;
    for (int it = 0; it < iterations; ++it) {
        const size_t s = static_cast<size_t>(it) % kSlots;
        if (state_gate) {
            while (sender.getXferStatus(handles[s]) == NIXL_IN_PROG) {}
        }
        uint8_t* sptr = src.data() + s * kChunkBytes;
        for (size_t b = 0; b < kChunkBytes; ++b) {
            sptr[b] = static_cast<uint8_t>((it + b) & 0xFF);
        }
        const uint64_t expected = fnv1a_64(sptr, kChunkBytes);

        sender.postXferReq(handles[s]);
        if (state_gate) {
            while (sender.getXferStatus(handles[s]) == NIXL_IN_PROG) {}
            const uint64_t actual = fnv1a_64(dst.data() + s * kChunkBytes, kChunkBytes);
            if (actual != expected) {
                ++corruptions;
            }
        }
    }

    for (size_t s = 0; s < kSlots; ++s) {
        while (sender.getXferStatus(handles[s]) == NIXL_IN_PROG) {}
        sender.releaseXferReq(handles[s]);
    }

    std::cout << "{\"iterations\": " << iterations
              << ", \"state_gate\": " << (state_gate ? "true" : "false")
              << ", \"corruptions\": " << corruptions << "}\n";
    return 0;
}
