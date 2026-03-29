# HummingBird

A fast IO-aware CUDA attention kernel optimized for small sequence lengths. Benchmarked in December 2024 on an NVIDIA RTX 4090.

HummingBird runs almost 3x faster than flash attention for sequences of <= 64 tokens by keeping all intermediate computations (Q, K, V, scores) in shared memory and fusing the entire attention operation into a single kernel. It uses WMMA tensor core operations for both the QK^T and score-V matrix multiplications in float16 precision.

## Benchmarks

32 tokens, head dimension 64, 4090 (`torch.profiler.ProfilerActivity`):

| batch_size | num_heads | hummingbird | torch    | flash_attn |
|------------|-----------|-------------|----------|------------|
| 1          | 1         | 2.720us     | 7.169us  | 6.624us    |
| 1          | 32        | 2.688us     | 7.072us  | 6.784us    |
| 1          | 128       | 3.168us     | 7.744us  | 7.232us    |
| 10         | 128       | 14.624us    | 43.040us | 38.720us   |
| 100        | 128       | 130.271us   | 408.545us| 377.185us  |
| 1000       | 128       | 1.266ms     | 4.039ms  | 4.138ms    |

Speed-ups scale with batch size and model dimension (HBM permitting) for the supported token counts and head dimensions.

## Acknowledgements

Part of my research advised by [Dr. Emily Wenger](https://www.emilywenger.com/).
