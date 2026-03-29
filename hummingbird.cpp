#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

#define num_tokens 64
#define dim 64
#define blocks_per_sm 4
const int num_threads = 1024/blocks_per_sm;

__global__ void __launch_bounds__(num_threads, blocks_per_sm) batched_t_kernel(
    half* q,
    half* k,
    half* v,
    half* o,
    int causal
    )
{
    //TODO h2exp for loads etx
    const float softmax_scale = 1.0f / sqrtf(dim);
    const int num_warps = num_threads/warpSize;

    //if float scoresf[num_tokens*num_tokens] >= half qh[num_tokens*dim] or vice versa we can use only one
    // extern __shared__ uint8_t raw_smem[];
    // float* scoresf = (float*)raw_smem;
    // half* qh     = (half*)(scoresf + num_tokens * num_tokens);
    // half* kvh    =            qh +   num_tokens * dim;

    __shared__ float scoresf[num_tokens*num_tokens];
    __shared__ half qh[num_tokens*dim];
    __shared__ half kvh[num_tokens*dim];

    half* scoresh = reinterpret_cast<half*>(scoresf);

    int batch = blockIdx.x*gridDim.y + blockIdx.y;    // batch index

    const int vector_size = 8;
    const int num_vectors = num_tokens * dim / vector_size;

    int row = threadIdx.x / (num_threads/num_tokens);  // 512/128 = 4 threads per row
    int lane = threadIdx.x % (num_threads/num_tokens);
    int warpId = threadIdx.x / warpSize;
    int laneId = threadIdx.x % warpSize;

    uint4* q_4 = reinterpret_cast<uint4*>(qh);
    uint4* kv_4 = reinterpret_cast<uint4*>(kvh);
    const uint4* q4 = reinterpret_cast<const uint4*>(q + batch * num_tokens*dim);
    const uint4* k4 = reinterpret_cast<const uint4*>(k + batch * num_tokens*dim);
    const uint4* v4 = reinterpret_cast<const uint4*>(v + batch * num_tokens*dim);

    #pragma unroll
    for(int i = threadIdx.x; i < num_vectors; i += num_threads) {
        q_4[i] = q4[i]; // maybe two for loops is better?
        kv_4[i] = k4[i];
    }

    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;

    for (int w = warpId; w < (num_tokens/16)*(num_tokens/16); w+= num_warps){ //36
        int tile_row = w / (num_tokens/16);  // 0 or 1
        int tile_col = w % (num_tokens/16);  // 0 or 1

        wmma::fill_fragment(c_frag, 0.0f);

        for (int k_tile = 0; k_tile < (dim/16); ++k_tile) {
            const half* a_ptr = &qh[(tile_row * 16) * dim + k_tile * 16];
            wmma::load_matrix_sync(a_frag, a_ptr, dim);
            const half* b_ptr = &kvh[( tile_col * 16) * dim + k_tile * 16];
            wmma::load_matrix_sync(b_frag, b_ptr, dim);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }

        float* c_ptr = &scoresf[(tile_row * 16) * num_tokens + tile_col * 16];
        wmma::store_matrix_sync(c_ptr, c_frag, num_tokens, wmma::mem_row_major);
    }

    __syncthreads();

    // #pragma unroll
    // for(int i = threadIdx.x; i < num_tokens * num_tokens; i += num_threads) {
    //     scores[i] = __float2half(expf(scoresf[i]*softmax_scale)); //vectorize
    // }

    // Each thread handles multiple elements in its row
    // if (threadIdx.x < num_tokens){
    //     float row_total = 0.0f;
    //     #pragma unroll
    //     for(int i = 0; i <  num_tokens; i ++) {
    //         float val = expf(scoresf[threadIdx.x*32 + i]*softmax_scale);
    //         scoresf[threadIdx.x*32 + i] = val;
    //         row_total += val;

    //     }
    //     #pragma unroll
    //     for(int i = 0; i <  num_tokens; i ++) {
    //         scores[threadIdx.x*32 + i] = __float2half(scoresf[threadIdx.x*32 + i]/row_total);
    //     }
    // }

    #pragma unroll
    for(int i = threadIdx.x; i < num_vectors; i += num_threads) {
        kv_4[i] = v4[i];
    }


    // float row_sum = 0.0f;

    // // float row_max = -FLT_MAX;
    // // #pragma unroll
    // // for (int i = lane; i < 32; i += 8) {
    // //     int idx = row * 32 + i;
    // //     row_max = max(row_max, scoresf[idx]);
    // // }
    // // for (int offset = 16; offset > 0; offset /= 2)
    // //     row_max = max(row_max, __shfl_down_sync(0xffffffff, row_max, offset));

    // // __syncthreads();

    // // Compute exponentials
    // #pragma unroll
    // for(int i = lane; i < num_tokens; i += 8) {
    //     int idx = row * num_tokens + i;
    //     if ((causal==1) && (i>row)){
    //         scoresf[idx] = 0.0f;
    //     }
    //     else{
    //         scoresf[idx] = expf(scoresf[idx] * softmax_scale);
    //         // scoresf[idx] = expf((scoresf[idx] - row_max) * softmax_scale);
    //         row_sum += scoresf[idx];
    //     }
    // }

    // for(int offset = 4; offset > 0; offset /= 2) {
    //     float other_sum = __shfl_down_sync(0xffffffff, row_sum, offset);
    //     row_sum += other_sum;
    // }
    // row_sum = __shfl_sync(0xffffffff, row_sum, 0, 8);  // Broadcast sum to all threads in the row

    // __syncthreads();

    // #pragma unroll
    // for(int i = lane; i < num_tokens; i += 8) {
    //     int idx = row * num_tokens + i;
    //     scoresf[idx] /= row_sum;
    // }

    __syncthreads();


    #pragma unroll
    for(int i = threadIdx.x; i < num_tokens*num_tokens; i += num_threads) {
       scoresh[i] = __float2half( scoresf[i]);
    }

    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, half> c2_frag;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a2_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b2_frag;

    for (int w = warpId; w < (num_tokens/16)*(dim/16); w += num_warps){

        int tile_row = w / (dim/16);  // 0 or 1
        int tile_col = w % (dim/16);  // 0 or 1

        wmma::fill_fragment(c2_frag, __float2half(0.0f));//__float2half(0.0f)

        for (int k_tile = 0; k_tile < (num_tokens/16); ++k_tile) {
            const half* a_ptr = &scoresh[(tile_row * 16) * num_tokens + k_tile * 16];
            wmma::load_matrix_sync(a2_frag, a_ptr, num_tokens);
            const half* b_ptr = &kvh[(k_tile * 16) * dim + tile_col * 16];
            wmma::load_matrix_sync(b2_frag, b_ptr, dim);
            wmma::mma_sync(c2_frag, a2_frag, b2_frag, c2_frag);
	}
        half* c_ptr = &o[batch * num_tokens * dim + (tile_row * 16) * dim + tile_col * 16];
        //float* c_ptr = &of[(tile_row * 16) * dim + tile_col * 16];
        wmma::store_matrix_sync(c_ptr, c2_frag, dim, wmma::mem_row_major);
	}
}

torch::Tensor t_kernel(torch::Tensor q, torch::Tensor k, torch::Tensor v, int causal, int debug) {

    auto o = torch::empty_like(q); //FASTER!
    const auto batch_size = q.size(0); //
    const auto num_heads = q.size(1); //
    //assert num_warps matches num_tiles*num_tiles
    if (debug){
        const auto t = q.size(2); //32
        const auto d = q.size(3); //32
        //TODO assert div by 16
        assert(t == num_tokens && "num tokens must equal kernel num_tokens");
        assert(d == dim && "input dim must equal kernel dim");
    }
    // auto o = torch::zeros({1, 1, num_tokens, num_tokens}, q.options());

    //Try this:
    // cudaFuncSetCacheConfig(humming_kernel_row_fp16_batched, cudaFuncCachePreferShared);
    //cudaFuncSetAttribute(batched_t_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 128 * 1024);
    // cudaFuncSetAttribute(batched_t_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    // int maxOptin = 0;
    // cudaDeviceGetAttribute(&maxOptin,
    //                     cudaDevAttrMaxSharedMemoryPerBlockOptin,
    //                     /* device */ 0);

    // cudaFuncSetAttribute(batched_t_kernel,
    //                     cudaFuncAttributeMaxDynamicSharedMemorySize,
    //                     maxOptin);

    // cudaFuncSetAttribute(batched_t_kernel,
    //                     cudaFuncAttributePreferredSharedMemoryCarveout,
    //                     cudaSharedmemCarveoutMaxShared);

    // size_t shm = sizeof(float)*(num_tokens*num_tokens)
    //        + sizeof(half)*(num_tokens*dim)*2;

    dim3 grid_dim(batch_size, num_heads);

    dim3 block_dim(num_threads);

    batched_t_kernel<<<grid_dim, block_dim >>>(//shm
        reinterpret_cast<half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<half*>(k.data_ptr<at::Half>()),
        reinterpret_cast<half*>(v.data_ptr<at::Half>()),
        reinterpret_cast<half*>(o.data_ptr<at::Half>()),
        causal
        );

    return o;
}



// #include <torch/types.h>
// #include <cuda.h>
// #include <cuda_runtime.h>
// #include <cfloat>
// #include <cuda_fp16.h>
// #include <mma.h>
// using namespace nvcuda;

// #define num_tokens 32 //MUST BE DIVISIBLE BY num_threads_x
// #define dim 128        ////MUST BE DIVISIBLE BY num_threads_x
// #define blocks_per_sm 2
// const int num_threads = 1024/blocks_per_sm;

// __global__ void __launch_bounds__(num_threads, blocks_per_sm) batched_t_kernel(
//     half* q,
//     half* k,
//     half* v,
//     half* o
//     )
// {
//     //TODO h2exp for loads etx
//     const float softmax_scale = 1.0f / sqrtf(dim);
//     const int num_warps = num_threads/warpSize;

//     __shared__ half scores[num_tokens*num_tokens];
//     __shared__ float scoresf[num_tokens*num_tokens];
//     __shared__ half qh[num_tokens*dim];
//     __shared__ half kvh[num_tokens*dim];



//     int batch = blockIdx.x*gridDim.y + blockIdx.y;    // batch index

//     const int vector_size = 8;
//     const int num_vectors = num_tokens * dim / vector_size;

//     int row = threadIdx.x / (num_threads/num_tokens);  // 512/128 = 4 threads per row
//     int lane = threadIdx.x % (num_threads/num_tokens);
//     int warpId = threadIdx.x / warpSize;
//     int laneId = threadIdx.x % warpSize;

//     uint4* q_4 = reinterpret_cast<uint4*>(qh);
//     uint4* kv_4 = reinterpret_cast<uint4*>(kvh);
//     const uint4* q4 = reinterpret_cast<const uint4*>(q + batch * num_tokens*dim);
//     const uint4* k4 = reinterpret_cast<const uint4*>(k + batch * num_tokens*dim);
//     const uint4* v4 = reinterpret_cast<const uint4*>(v + batch * num_tokens*dim);

//     #pragma unroll
//     for(int i = threadIdx.x; i < num_vectors; i += num_threads) {
//         q_4[i] = q4[i];
//         kv_4[i] = k4[i];
//     }

//     __syncthreads();

//     if (warpId < (num_tokens/16)*(num_tokens/16)) {
//         int tile_row = warpId / (num_tokens/16);  // 0 or 1
//         int tile_col = warpId % (num_tokens/16);  // 0 or 1

//         wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
//         wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
//         wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;

//         wmma::fill_fragment(c_frag, 0.0f);

//         for (int k_tile = 0; k_tile < (dim/16); ++k_tile) {
//             const half* a_ptr = &qh[(tile_row * 16) * dim + k_tile * 16];
//             wmma::load_matrix_sync(a_frag, a_ptr, dim);
//             const half* b_ptr = &kvh[( tile_col * 16) * dim + k_tile * 16];
//             wmma::load_matrix_sync(b_frag, b_ptr, dim);
//             wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
//         }

//         float* c_ptr = &scoresf[(tile_row * 16) * num_tokens + tile_col * 16];
//         wmma::store_matrix_sync(c_ptr, c_frag, num_tokens, wmma::mem_row_major);
//     }

//     __syncthreads();

//     // #pragma unroll
//     // for(int i = threadIdx.x; i < num_tokens * num_tokens; i += num_threads) {
//     //     scores[i] = __float2half(expf(scoresf[i]*softmax_scale)); //vectorize
//     // }

//     // Each thread handles multiple elements in its row
//     // if (threadIdx.x < num_tokens){
//     //     float row_total = 0.0f;
//     //     #pragma unroll
//     //     for(int i = 0; i <  num_tokens; i ++) {
//     //         float val = expf(scoresf[threadIdx.x*32 + i]*softmax_scale);
//     //         scoresf[threadIdx.x*32 + i] = val;
//     //         row_total += val;

//     //     }
//     //     #pragma unroll
//     //     for(int i = 0; i <  num_tokens; i ++) {
//     //         scores[threadIdx.x*32 + i] = __float2half(scoresf[threadIdx.x*32 + i]/row_total);
//     //     }
//     // }

//     #pragma unroll
//     for(int i = threadIdx.x; i < num_vectors; i += num_threads) {
//         kv_4[i] = v4[i];
//     }

//     float row_sum = 0.0f;

//     // Compute exponentials
//     #pragma unroll
//     for(int i = lane; i < num_tokens; i += 4) {
//         int idx = row * num_tokens + i;
//         scoresf[idx] = expf(scoresf[idx] * softmax_scale);
//         row_sum += scoresf[idx];
//     }

//     // Reduce sum within each row using warp shuffle
//     for(int offset = 4; offset > 0; offset /= 2) {
//         float other_sum = __shfl_down_sync(0xffffffff, row_sum, offset);
//         row_sum += other_sum;
//     }
//     row_sum = __shfl_sync(0xffffffff, row_sum, 0, 8);  // Broadcast sum to all threads in the row

//     __syncthreads();

//     #pragma unroll
//     for(int i = lane; i < 32; i += 4) {
//         int idx = row * 32 + i;
//         scoresf[idx] /= row_sum;
//     }

//     __syncthreads();


//     #pragma unroll
//     for(int i = threadIdx.x; i < 1024; i += num_threads) {
//        scores[i] = __float2half( scoresf[i]);
//     }

//     __syncthreads();

//     if (warpId < (num_tokens/16)*(dim/16)) {

//         wmma::fragment<wmma::accumulator, 16, 16, 16, half> c_frag;
//         wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
//         wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;

//             wmma::fill_fragment(c_frag, __float2half(0.0f));

//             int tile_row = (warpId / (dim/16));  // 0 or 1
//             int tile_col = warpId % (dim/16);  // 0 or 1
//             for (int k_tile = 0; k_tile < (num_tokens/16); ++k_tile) {
//                 const half* a_ptr = &scores[(tile_row * 16) * num_tokens + k_tile * 16];
//                 wmma::load_matrix_sync(a_frag, a_ptr, num_tokens);
//                 const half* b_ptr = &kvh[(k_tile * 16) * dim + tile_col * 16];
//                 wmma::load_matrix_sync(b_frag, b_ptr, dim);
//                 wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
//             }

//             half* c_ptr = &o[batch * num_tokens * dim + (tile_row * 16) * dim + tile_col * 16];
//             wmma::store_matrix_sync(c_ptr, c_frag, dim, wmma::mem_row_major);

//     }
//     __syncthreads();



// }

// torch::Tensor t_kernel(torch::Tensor q, torch::Tensor k, torch::Tensor v, int debug) {

//     auto o = torch::zeros_like(q);
//     const auto batch_size = q.size(0); //
//     const auto num_heads = q.size(1); //
//     //assert num_warps matches num_tiles*num_tiles
//     if (debug){
//         const auto t = q.size(2); //32
//         const auto d = q.size(3); //32
//         //TODO assert div by 16
//         assert(t == num_tokens && "num tokens must equal kernel num_tokens");
//         assert(d == dim && "input dim must equal kernel dim");
//     }
//     // auto o = torch::zeros({1, 1, num_tokens, num_tokens}, q.options());

//     //Try this:
//     //cudaFuncSetCacheConfig(humming_kernel_row_fp16_batched, cudaFuncCachePreferShared);
//     //cudaFuncSetAttribute(batched_t_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 128 * 1024);
//     cudaFuncSetAttribute(batched_t_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);

//     dim3 grid_dim(batch_size, num_heads);

//     dim3 block_dim(num_threads);

//     batched_t_kernel<<<grid_dim, block_dim>>>(
//         reinterpret_cast<half*>(q.data_ptr<at::Half>()),
//         reinterpret_cast<half*>(k.data_ptr<at::Half>()),
//         reinterpret_cast<half*>(v.data_ptr<at::Half>()),
//         reinterpret_cast<half*>(o.data_ptr<at::Half>())
//         );

//     return o;
// }
