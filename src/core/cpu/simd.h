#ifndef __SD_CORE_CPU_SIMD_H__
#define __SD_CORE_CPU_SIMD_H__

#include <cstdint>

// CPU custom-op kernels, bit-identical to the scalar loops they replace.
namespace sd_cpu::simd {
    // (column block, row block) tiles; each thread takes one contiguous column-major range.
    struct TileGrid {
        int64_t rows, n, row_block, col_block, row_blocks, tiles;
        // Column blocks, then row blocks (down to 4), shrink until each worker has a tile.
        TileGrid(int64_t rows_, int64_t n_, int64_t k, int64_t row_block_, int nth, int64_t col_align = 2) : rows(rows_), n(n_), row_block(row_block_) {
            col_block  = col_block_for(k, col_align);
            row_blocks = (rows + row_block - 1) / row_block;
            while (count() < nth && col_block > col_align) {
                col_block = col_block / 2 - (col_block / 2) % col_align;
                col_block = col_block < col_align ? col_align : col_block;
            }
            while (count() < nth && row_block > 4) {
                row_block  = row_block / 2 < 4 ? 4 : row_block / 2;
                row_blocks = (rows + row_block - 1) / row_block;
            }
            tiles = count();
        }
        int64_t count() const {
            return ((n + col_block - 1) / col_block) * row_blocks;
        }
        // About 256 KiB of int8 weights, at most 64 columns, a multiple of col_align.
        static int64_t col_block_for(int64_t k, int64_t col_align) {
            int64_t columns = 256 * 1024 / (k > 0 ? k : 1);
            columns         = columns < 64 ? columns : 64;
            columns -= columns % col_align;
            return columns < col_align ? col_align : columns;
        }
        void range(int ith, int nth, int64_t* begin, int64_t* end) const {
            *begin = tiles * ith / nth;
            *end   = tiles * (ith + 1) / nth;
        }
        void tile(int64_t t, int64_t* r0, int64_t* rr, int64_t* c0, int64_t* cc) const {
            *c0 = (t / row_blocks) * col_block;
            *r0 = (t % row_blocks) * row_block;
            *cc = (col_block < n - *c0 ? col_block : n - *c0);
            *rr = (row_block < rows - *r0 ? row_block : rows - *r0);
        }
    };
    const char* isa_name();

    // out[i] = (x[i] + x[i] * scale[i]) (+ shift[i]); *_broadcast reads element 0.
    void modulate_row(float* out, const float* x, const float* scale, bool scale_broadcast,
                      const float* shift, bool shift_broadcast, int64_t n);

    // sums[r * lds + c] = wrapping uint32 sum over i < k of a[r * lda + i] * w[c * ldw + i].
    void i8_dot_block(const int8_t* a, int64_t lda, int64_t rows,
                      const int8_t* w, int64_t ldw, int64_t cols,
                      int64_t k, uint32_t* sums, int64_t lds);

    bool has_w4a8_panel();

    // sums[r * lds + c] = in-order float sum of panel[i * 8 + c] * float(x[r * ldx + i]).
    void w4a8_dot_panel(const float* panel, const int8_t* x, int64_t ldx, int64_t rows,
                        int64_t k, float* sums, int64_t lds);
}

#endif
