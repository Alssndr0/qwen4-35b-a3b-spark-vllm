// pf-qsa union builder: for each slot of G adjacent rows, the sorted union of the rows' selected compressed blocks
// plus each row's open-group causal tail block, with one 4-bit token-membership mask per row.
//
// Output per slot s (row stride ustride entries):
//   ublk[s][u]  block id of union entry u (sorted ascending within a request segment), -1 padding up to the next
//               multiple of 16 entries (one 64-token tile);
//   umem[s][u]  bits 4*i .. 4*i+3: tokens 4*blk + j (j = 0..3) that row i of the slot selects (0xF for a selected
//               complete block, (1 << tail) - 1 for the row's open group, 0 when row i does not select the block);
//   ucount[s]   number of union entries.
// Rows of different requests (a slot across a request boundary, or decode rows) are kept in separate consecutive
// segments, never merged: a block id means a different cache page in each request. Rows with an invalid request or
// no visible token contribute nothing (the attention kernel then writes zeros for them, as cake does).
//
// Row i's selection is exactly what qsa_selected_tokens expands for cake: block_ids[r][0 .. min(visible, topk)) with
// visible = (position + 1) / 4 (negative ids skipped), plus tokens 4 * visible .. position. It relies on the indexer's
// contract (checked on the real dumps): selected ids are distinct and below `visible`.
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>

template <int G, int THREADS>
__global__ void __launch_bounds__(THREADS) pfqsa_union_kernel(
    const int* __restrict__ block_ids, long long ids_stride, int topk_blocks,
    const void* __restrict__ positions, int pos_is_64, const int* __restrict__ token_to_req, int num_rows,
    int num_requests, int words, int* __restrict__ ublk, unsigned short* __restrict__ umem,
    int* __restrict__ ucount, long long ustride) {
    extern __shared__ unsigned int bm[];  // [G][words]
    using Scan = cub::BlockScan<int, THREADS>;
    __shared__ typename Scan::TempStorage scan_tmp;
    const int slot = blockIdx.x;
    const int tid = threadIdx.x;
    int vis[G], tail[G], req[G];
#pragma unroll
    for (int i = 0; i < G; ++i) {
        const long long r = (long long)slot * G + i;
        int seq = 0, q = -1;
        if (r < num_rows) {
            const long long p = pos_is_64 ? reinterpret_cast<const long long*>(positions)[r]
                                          : (long long)reinterpret_cast<const int*>(positions)[r];
            seq = p + 1 > 0 ? (int)(p + 1) : 0;
            q = token_to_req[r];
            if (q < 0 || q >= num_requests) { q = -1; seq = 0; }
        }
        vis[i] = seq >> 2;
        tail[i] = seq & 3;
        req[i] = q;
    }
    unsigned short* const mem_out = umem + (long long)slot * ustride;
    int* const blk_out = ublk + (long long)slot * ustride;
    int base = 0;
    int i0 = 0;
    while (i0 < G) {
        int i1 = i0 + 1;
        while (i1 < G && req[i1] == req[i0]) ++i1;
        // Segment rows [i0, i1): one request (or all invalid).
        int nb = 0;
#pragma unroll
        for (int i = 0; i < G; ++i)
            if (i >= i0 && i < i1) nb = max(nb, vis[i] + (tail[i] > 0 ? 1 : 0));
        const int nw = min((nb + 31) >> 5, words);
        if (req[i0] >= 0 && nw > 0) {
#pragma unroll
            for (int i = 0; i < G; ++i)
                if (i >= i0 && i < i1)
                    for (int w = tid; w < nw; w += THREADS) bm[i * words + w] = 0u;
            __syncthreads();
#pragma unroll
            for (int i = 0; i < G; ++i) {
                if (i < i0 || i >= i1) continue;
                const long long r = (long long)slot * G + i;
                const int nsel = min(vis[i], topk_blocks);
                const int* ids = block_ids + r * ids_stride;
                for (int c = tid; c < nsel; c += THREADS) {
                    const int b = ids[c];
                    if (b >= 0 && b < nw * 32) atomicOr(&bm[i * words + (b >> 5)], 1u << (b & 31));
                }
                if (tid == 0 && tail[i] > 0 && vis[i] < nw * 32)
                    atomicOr(&bm[i * words + (vis[i] >> 5)], 1u << (vis[i] & 31));
            }
            __syncthreads();
            const int per = (nw + THREADS - 1) / THREADS;
            const int w0 = min(tid * per, nw), w1 = min(w0 + per, nw);
            int cnt = 0;
            for (int w = w0; w < w1; ++w) {
                unsigned int o = 0u;
#pragma unroll
                for (int i = 0; i < G; ++i)
                    if (i >= i0 && i < i1) o |= bm[i * words + w];
                cnt += __popc(o);
            }
            int off, total;
            Scan(scan_tmp).ExclusiveSum(cnt, off, total);
            off += base;
            for (int w = w0; w < w1; ++w) {
                unsigned int o = 0u;
#pragma unroll
                for (int i = 0; i < G; ++i)
                    if (i >= i0 && i < i1) o |= bm[i * words + w];
                while (o != 0u) {
                    const int bit = __ffs(o) - 1;
                    o &= o - 1u;
                    const int b = w * 32 + bit;
                    unsigned int mem = 0u;
#pragma unroll
                    for (int i = 0; i < G; ++i) {
                        if (i < i0 || i >= i1) continue;
                        if ((bm[i * words + w] >> bit) & 1u)
                            mem |= (b == vis[i] ? ((1u << tail[i]) - 1u) : 0xFu) << (4 * i);
                    }
                    blk_out[off] = b;
                    mem_out[off] = (unsigned short)mem;
                    ++off;
                }
            }
            base += total;
            __syncthreads();  // bm and scan_tmp are reused by the next segment
        }
        i0 = i1;
    }
    const int padded = (int)min((long long)((base + 15) & ~15), ustride);
    for (int u = base + tid; u < padded; u += THREADS) {
        blk_out[u] = -1;
        mem_out[u] = 0;
    }
    if (tid == 0) ucount[slot] = base;
}

template <int G>
static int launch_union(const void* block_ids, long long ids_stride, int topk_blocks, const void* positions,
                        int pos_is_64, const void* token_to_req, int num_rows, int num_requests, int words,
                        void* ublk, void* umem, void* ucount, long long ustride, void* stream) {
    constexpr int THREADS = 256;
    const int slots = (num_rows + G - 1) / G;
    if (slots <= 0) return 0;
    const size_t smem = (size_t)G * words * sizeof(unsigned int);
    static size_t prepared = 0;
    if (smem > 48 * 1024 && smem > prepared) {
        cudaError_t e = cudaFuncSetAttribute(pfqsa_union_kernel<G, THREADS>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (e != cudaSuccess) return (int)e;
        prepared = smem;
    }
    pfqsa_union_kernel<G, THREADS><<<slots, THREADS, smem, (cudaStream_t)stream>>>(
        (const int*)block_ids, ids_stride, topk_blocks, positions, pos_is_64, (const int*)token_to_req, num_rows,
        num_requests, words, (int*)ublk, (unsigned short*)umem, (int*)ucount, ustride);
    return (int)cudaGetLastError();
}

extern "C" int pfqsa_union_launch(int G, const void* block_ids, long long ids_stride, int topk_blocks,
                                  const void* positions, int pos_is_64, const void* token_to_req, int num_rows,
                                  int num_requests, int words, void* ublk, void* umem, void* ucount,
                                  long long ustride, void* stream) {
    if (G == 2)
        return launch_union<2>(block_ids, ids_stride, topk_blocks, positions, pos_is_64, token_to_req, num_rows,
                               num_requests, words, ublk, umem, ucount, ustride, stream);
    if (G == 4)
        return launch_union<4>(block_ids, ids_stride, topk_blocks, positions, pos_is_64, token_to_req, num_rows,
                               num_requests, words, ublk, umem, ucount, ustride, stream);
    return -1;
}
