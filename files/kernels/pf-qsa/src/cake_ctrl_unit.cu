// Control build: cake's ecb46 kernel source, unmodified, compiled with our flags and launched like cake's split-form
// whole-tile call (splits = 1). Bitwise equal to FlashInfer's JIT build => our toolchain reproduces cake's code.
#include "cake_ecb46_kernel.orig.cu"
#include "launch_common.h"

extern "C" int pfqsa_cake_ctrl_launch(void* q, void* k_data, void* v_data, void* k_sf, void* v_sf, void* indices,
                                      void* block_table, void* token_to_req, void* gate, void* out,
                                      long long q_stride_row, long long q_stride_head, long long data_stride_block,
                                      long long data_stride_token, long long data_stride_head,
                                      long long sf_stride_block, long long sf_stride_token, long long sf_stride_head,
                                      long long indices_stride_row, long long table_stride_req,
                                      long long out_stride_row, long long out_stride_head, float score_scale,
                                      float output_scale, int num_rows, int num_requests, int num_blocks,
                                      int page_size, int table_width, int topk, int group_size, int num_qo_heads,
                                      int num_kv_heads, void* stream) {
    static bool prepared = false;
    if (!prepared) {
        cudaError_t e = cudaFuncSetAttribute(kernel_cake_qsa_nvfp4_ecb46ae2b040daa1c35d,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_TOTAL);
        if (e != cudaSuccess) return (int)e;
        prepared = true;
    }
    if (num_rows <= 0) return 0;
    const int num_tiles = (topk + 63) / 64;
    dim3 grid(num_rows, num_kv_heads, 1);
    kernel_cake_qsa_nvfp4_ecb46ae2b040daa1c35d<<<grid, THREADS, SMEM_TOTAL, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)q, (uint8_t*)k_data, (uint8_t*)v_data, (uint8_t*)k_sf, (uint8_t*)v_sf, (int*)indices,
        (int*)block_table, (int*)token_to_req, (__nv_bfloat16*)gate, (__nv_bfloat16*)out, nullptr, nullptr, nullptr,
        q_stride_row, q_stride_head, data_stride_block, data_stride_token, data_stride_head, sf_stride_block,
        sf_stride_token, sf_stride_head, indices_stride_row, table_stride_req, out_stride_row, out_stride_head,
        score_scale, output_scale, num_rows, num_requests, num_blocks, pf_make_divmod(page_size), table_width, topk,
        group_size, num_qo_heads, num_tiles, 1);
    return (int)cudaGetLastError();
}
