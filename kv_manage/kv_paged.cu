// Simple CUDA paged KV cache.
// 1) Allocate one large GPU pool of physical blocks up front.
// 2) Map each sequence's logical token pages onto those blocks with a page table.
//
// Layout:
//   physical K/V: [num_blocks, block_size, num_heads, head_dim]
//   page_table:   [max_seqs, max_pages_per_seq]  -> physical block id, or -1

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <queue>
#include <cassert>
#include <cmath>

#define CUDA_CHECK(expr)                                                       \
  do {                                                                         \
    cudaError_t err = (expr);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__,         \
              __LINE__, cudaGetErrorString(err));                              \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

struct KvConfig {
  int num_blocks;
  int block_size;
  int num_heads;
  int head_dim;
  int max_seqs;
  int max_pages_per_seq; // max sequence length / block_size
};

struct KvPool {
  float *k; // [num_blocks, block_size, num_heads, head_dim]
  float *v;
  int *page_table; // [max_seqs, max_pages_per_seq], device
  KvConfig cfg;
};

__host__ __device__ inline int elem_stride(const KvConfig &c) {
  return c.block_size * c.num_heads * c.head_dim;
}

__host__ __device__ inline int token_stride(const KvConfig &c) {
  return c.num_heads * c.head_dim;
}

// Write one new token's K/V into the pool using the page table.
// One thread handles one (head, dim) component of one token.
__global__ void kv_append_kernel(float *k_pool, float *v_pool,
                                 const int *page_table, const float *k_in,
                                 const float *v_in, int seq_id, int token_pos,
                                 KvConfig cfg) {
  int logical_page = token_pos / cfg.block_size;
  int offset = token_pos % cfg.block_size;
  int phys = page_table[seq_id * cfg.max_pages_per_seq + logical_page];
  if (phys < 0)
    return;

  int hd = cfg.num_heads * cfg.head_dim;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= hd)
    return;

  int dst = phys * elem_stride(cfg) + offset * hd + i;
  k_pool[dst] = k_in[i];
  v_pool[dst] = v_in[i];
}

// Gather K for positions [0, seq_len) of one sequence into a contiguous buffer.
// Used here as a sanity check that paging is correct.
__global__ void kv_gather_kernel(const float *k_pool, const int *page_table,
                                 float *k_out, int seq_id, int seq_len,
                                 KvConfig cfg) {
  int pos = blockIdx.x;
  if (pos >= seq_len)
    return;
  int hd = cfg.num_heads * cfg.head_dim;
  int i = threadIdx.x;
  if (i >= hd)
    return;

  int logical_page = pos / cfg.block_size;
  int offset = pos % cfg.block_size;
  int phys = page_table[seq_id * cfg.max_pages_per_seq + logical_page];
  if (phys < 0)
    return;

  int src = phys * elem_stride(cfg) + offset * hd + i;
  k_out[pos * hd + i] = k_pool[src];
}

class BlockAllocator {
public:
  explicit BlockAllocator(int num_blocks) {
    for (int i = 0; i < num_blocks; ++i)
      free_.push(i);
  }

  int alloc() {
    if (free_.empty())
      return -1;
    int id = free_.front();
    free_.pop();
    return id;
  }

  void free(int id) {
    if (id >= 0)
      free_.push(id);
  }

  int available() const { return (int)free_.size(); }

private:
  std::queue<int> free_;
};

class PagedKvManager {
public:
  PagedKvManager(KvConfig cfg) : cfg_(cfg), alloc_(cfg.num_blocks) {
    seq_len_.assign(cfg.max_seqs, 0);
    host_pt_.assign((size_t)cfg.max_seqs * cfg.max_pages_per_seq, -1);

    size_t pool_elems =
        (size_t)cfg.num_blocks * cfg.block_size * cfg.num_heads * cfg.head_dim;
    CUDA_CHECK(cudaMalloc(&pool_.k, pool_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&pool_.v, pool_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&pool_.page_table,
                          host_pt_.size() * sizeof(int)));
    CUDA_CHECK(cudaMemset(pool_.k, 0, pool_elems * sizeof(float)));
    CUDA_CHECK(cudaMemset(pool_.v, 0, pool_elems * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(pool_.page_table, host_pt_.data(),
                          host_pt_.size() * sizeof(int),
                          cudaMemcpyHostToDevice));
    pool_.cfg = cfg;
    printf("Allocated KV pool: %.2f KB K + %.2f KB V  (%d blocks x %d tokens)\n",
           pool_elems * sizeof(float) / 1024.0,
           pool_elems * sizeof(float) / 1024.0, cfg.num_blocks, cfg.block_size);
  }

  ~PagedKvManager() {
    cudaFree(pool_.k);
    cudaFree(pool_.v);
    cudaFree(pool_.page_table);
  }

  // Grow sequence by one token: maybe allocate a new physical page, then write.
  bool append_token(int seq_id, const float *k_host, const float *v_host) {
    int pos = seq_len_[seq_id];
    int logical_page = pos / cfg_.block_size;
    if (logical_page >= cfg_.max_pages_per_seq)
      return false;

    int idx = seq_id * cfg_.max_pages_per_seq + logical_page;
    if (host_pt_[idx] < 0) {
      int phys = alloc_.alloc();
      if (phys < 0)
        return false; // out of GPU KV pages
      host_pt_[idx] = phys;
      CUDA_CHECK(cudaMemcpy(pool_.page_table + idx, &phys, sizeof(int),
                            cudaMemcpyHostToDevice));
    }

    int hd = cfg_.num_heads * cfg_.head_dim;
    float *k_dev = nullptr, *v_dev = nullptr;
    CUDA_CHECK(cudaMalloc(&k_dev, hd * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&v_dev, hd * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(k_dev, k_host, hd * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(v_dev, v_host, hd * sizeof(float),
                          cudaMemcpyHostToDevice));

    int threads = 128;
    int blocks = (hd + threads - 1) / threads;
    kv_append_kernel<<<blocks, threads>>>(pool_.k, pool_.v, pool_.page_table,
                                          k_dev, v_dev, seq_id, pos, cfg_);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaFree(k_dev);
    cudaFree(v_dev);
    seq_len_[seq_id] = pos + 1;
    return true;
  }

  void free_seq(int seq_id) {
    for (int p = 0; p < cfg_.max_pages_per_seq; ++p) {
      int idx = seq_id * cfg_.max_pages_per_seq + p;
      alloc_.free(host_pt_[idx]);
      host_pt_[idx] = -1;
    }
    seq_len_[seq_id] = 0;
    CUDA_CHECK(cudaMemcpy(
        pool_.page_table + seq_id * cfg_.max_pages_per_seq,
        host_pt_.data() + seq_id * cfg_.max_pages_per_seq,
        cfg_.max_pages_per_seq * sizeof(int), cudaMemcpyHostToDevice));
  }

  std::vector<float> gather_k(int seq_id) {
    int len = seq_len_[seq_id];
    int hd = cfg_.num_heads * cfg_.head_dim;
    std::vector<float> out((size_t)len * hd);
    float *dev = nullptr;
    CUDA_CHECK(cudaMalloc(&dev, out.size() * sizeof(float)));
    kv_gather_kernel<<<len, hd>>>(pool_.k, pool_.page_table, dev, seq_id, len,
                                  cfg_);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out.data(), dev, out.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    cudaFree(dev);
    return out;
  }

  int seq_len(int seq_id) const { return seq_len_[seq_id]; }
  int free_blocks() const { return alloc_.available(); }

  void dump_page_table(int seq_id) const {
    printf("seq %d len=%d pages:", seq_id, seq_len_[seq_id]);
    int pages = (seq_len_[seq_id] + cfg_.block_size - 1) / cfg_.block_size;
    for (int p = 0; p < pages; ++p)
      printf(" [%d]->phys%d", p,
             host_pt_[seq_id * cfg_.max_pages_per_seq + p]);
    printf("\n");
  }

private:
  KvConfig cfg_;
  KvPool pool_{};
  BlockAllocator alloc_;
  std::vector<int> host_pt_;
  std::vector<int> seq_len_;
};

int main() {
  KvConfig cfg{};
  cfg.num_blocks = 8;        // tiny pool so paging is visible
  cfg.block_size = 4;        // tokens per physical page
  cfg.num_heads = 2;
  cfg.head_dim = 4;
  cfg.max_seqs = 2;
  cfg.max_pages_per_seq = 4; // max 16 tokens per seq

  PagedKvManager kv(cfg);
  int hd = cfg.num_heads * cfg.head_dim;

  auto make_kv = [&](int seq, int pos, std::vector<float> &k,
                     std::vector<float> &v) {
    k.resize(hd);
    v.resize(hd);
    for (int i = 0; i < hd; ++i) {
      k[i] = (float)(seq * 100 + pos * 10 + i);
      v[i] = k[i] + 0.5f;
    }
  };

  // Two concurrent sequences share the same physical pool.
  std::vector<float> k, v;
  for (int t = 0; t < 6; ++t) { // seq0: 6 tokens -> 2 pages
    make_kv(0, t, k, v);
    if (!kv.append_token(0, k.data(), v.data())) {
      printf("seq0 OOM at token %d\n", t);
      return 1;
    }
  }
  for (int t = 0; t < 5; ++t) { // seq1: 5 tokens -> 2 pages
    make_kv(1, t, k, v);
    if (!kv.append_token(1, k.data(), v.data())) {
      printf("seq1 OOM at token %d\n", t);
      return 1;
    }
  }

  kv.dump_page_table(0);
  kv.dump_page_table(1);
  printf("free physical blocks: %d / %d\n", kv.free_blocks(), cfg.num_blocks);

  auto k0 = kv.gather_k(0);
  bool ok = true;
  for (int t = 0; t < kv.seq_len(0); ++t) {
    make_kv(0, t, k, v);
    for (int i = 0; i < hd; ++i) {
      if (std::fabs(k0[t * hd + i] - k[i]) > 1e-5f) {
        printf("mismatch seq0 pos=%d i=%d got=%f expect=%f\n", t, i,
               k0[t * hd + i], k[i]);
        ok = false;
      }
    }
  }

  // Finish seq0, return its pages to the free list, then reuse for seq1 growth.
  kv.free_seq(0);
  printf("after free seq0, free blocks: %d\n", kv.free_blocks());
  for (int t = 5; t < 9; ++t) {
    make_kv(1, t, k, v);
    if (!kv.append_token(1, k.data(), v.data())) {
      printf("seq1 OOM after reuse at token %d\n", t);
      return 1;
    }
  }
  kv.dump_page_table(1);

  auto k1 = kv.gather_k(1);
  for (int t = 0; t < kv.seq_len(1); ++t) {
    make_kv(1, t, k, v);
    for (int i = 0; i < hd; ++i) {
      if (std::fabs(k1[t * hd + i] - k[i]) > 1e-5f) {
        printf("mismatch seq1 pos=%d i=%d got=%f expect=%f\n", t, i,
               k1[t * hd + i], k[i]);
        ok = false;
      }
    }
  }

  printf(ok ? "OK: paged KV round-trip matched.\n"
            : "FAILED: gathered K does not match written K.\n");
  return ok ? 0 : 1;
}
