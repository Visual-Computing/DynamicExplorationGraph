#pragma once

// Compact C++20 implementation of E-Means (Algorithm 1, "E-Means: Scaling Laws
// for Mini-Batch K-Means", Bessa et al., arXiv:2611.09501), adapted for
// deglib medoid entry-point selection.

#include "deglib/concurrent.h"
#include "deglib/distance/fp16.h"
#include "deglib/distances.h"
#include "deglib/graph/internal_graph.h"
#include "deglib/utils/memory.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace deglib::search::cluster {

// Callable invoked as `distance(a, b)` returning a float distance between two
// dim-sized float vectors. Lower means more similar.
template <typename F>
concept DistanceCallable = requires(F f, const float* a, const float* b) {
    { f(a, b) } -> std::convertible_to<float>;
};

template <typename F>
concept StridedDistanceCallable = requires(F f, const void* q, const void* targets, size_t stride, size_t count, float* out) {
    f(q, targets, stride, count, out);
};

namespace emeans_detail {

inline constexpr float kAlphaMinFactor = 0.1f;
inline constexpr uint32_t kCheckUnusedEvery = 5;
inline constexpr float kInitUsage = 1.0f / 65536.0f;  // 2^-16
inline constexpr float kRemovalThreshold = 0.3f;
inline constexpr double kSplitGain = 2.0 / 3.14159265358979323846;
inline constexpr uint32_t kAutoQualityMaxD = 16;
inline constexpr uint32_t kNoRevivalMaxD = 2;

[[nodiscard]] inline uint32_t round_power_of_two(double value) noexcept {
    if (value <= 1.0) return 1;
    const double log2_v = std::log2(value);
    const uint32_t low = static_cast<uint32_t>(std::floor(log2_v));
    const double low_val = std::ldexp(1.0, static_cast<int>(low));
    const double high_val = 2.0 * low_val;
    const uint64_t rounded = (value / low_val < high_val / value) ? static_cast<uint64_t>(low_val) : static_cast<uint64_t>(high_val);
    return static_cast<uint32_t>(std::min<uint64_t>(rounded, std::numeric_limits<uint32_t>::max()));
}

[[nodiscard]] inline uint32_t resolve_batch_size(size_t n, uint32_t k, uint32_t d, double nepochs) noexcept {
    const bool quality = (d <= kAutoQualityMaxD);
    const double coeff = quality ? 0.00439175 : 0.035134;
    const double raw = coeff * std::pow(static_cast<double>(k), 0.134749) * std::pow(static_cast<double>(n), 0.876473) *
                       std::pow(nepochs, 0.813344);
    uint32_t batch = round_power_of_two(raw);
    const uint32_t cap = quality ? static_cast<uint32_t>(std::max<size_t>(1, n / 2))
                                 : round_power_of_two(static_cast<double>(n) / 2.0);
    batch = std::min(batch, cap);
    return static_cast<uint32_t>(std::clamp<size_t>(batch, 1, n));
}

[[nodiscard]] inline double step_law(size_t n, uint32_t k, double nepochs, uint32_t batch_size) noexcept {
    const double alpha0 = 0.8244 * std::pow(static_cast<double>(k), -0.4617) *
                          std::pow(static_cast<double>(batch_size), 0.9003) *
                          std::pow(static_cast<double>(n), -0.4498) * std::pow(nepochs, -0.1057);
    return std::clamp(alpha0, 1e-4, 1.0);
}

[[nodiscard]] inline float scheduled_alpha(double alpha0, uint32_t step, uint32_t total_steps) noexcept {
    const double frac = static_cast<double>(std::min(step, total_steps)) / static_cast<double>(std::max<uint32_t>(1, total_steps));
    const double cosine = 0.5 * (1.0 + std::cos(3.14159265358979323846 * frac));
    return static_cast<float>(alpha0 * (kAlphaMinFactor + (1.0 - kAlphaMinFactor) * cosine));
}

inline void normalize_vec(float* v, uint32_t dim) noexcept {
    double norm_sq = 0.0;
    for (uint32_t d = 0; d < dim; ++d) {
        norm_sq += static_cast<double>(v[d]) * static_cast<double>(v[d]);
    }
    if (norm_sq <= 1e-12) return;
    const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm_sq));
    for (uint32_t d = 0; d < dim; ++d) {
        v[d] *= inv_norm;
    }
}

[[nodiscard]] inline std::vector<size_t> build_epoch_rows(size_t n, double nepochs) {
    const size_t whole = static_cast<size_t>(std::floor(nepochs));
    const size_t rem = static_cast<size_t>(std::llround((nepochs - static_cast<double>(whole)) * static_cast<double>(n)));
    if (whole == 0) {
        return {std::max<size_t>(1, rem)};
    }
    std::vector<size_t> passes;
    passes.reserve(whole + 1);
    for (size_t i = 0; i + 1 < whole; ++i) passes.push_back(n);
    if (rem > 0) passes.push_back(rem);
    passes.push_back(n);
    return passes;
}

}  // namespace emeans_detail

/**
 * E-Means clustering over caller-provided row pointers (Algorithm 1, arXiv:2611.09501).
 *
 * Uses scaling-law mini-batch sizing, cosine-annealed EMA centroid updates,
 * periodic dead-cluster revival via mass-weighted donor splitting, and a final
 * closing-pass unweighted mean, returning the nearest dataset row (medoid) per cluster.
 *
 * @tparam DistFn    Inlined SIMD distance functor satisfying DistanceCallable.
 * @param rows       Span of pointers to float vectors (dim-sized).
 * @param dim        Vector dimensionality.
 * @param distance   Distance callable invoked as `distance(a, b)`.
 * @param n_clusters Target number of clusters (medoids).
 * @param nepochs    Epoch budget T (default 5).
 * @param seed       Random seed for initialization, shuffling, and splits.
 * @param threads    Number of parallel worker threads.
 * @param spherical  If true, projects centroids onto the unit sphere (for IP / cosine).
 * @return           Indices (medoid positions) relative to `rows`.
 */
template <DistanceCallable DistFn, StridedDistanceCallable StridedFn>
[[nodiscard]] std::vector<uint32_t> emeans_medoids(
    std::span<const float* const> rows,
    uint32_t dim,
    DistFn&& distance,
    StridedFn&& strided_distance,
    uint32_t n_clusters,
    double nepochs = 3.0,
    uint32_t seed = 42,
    size_t threads = 1,
    bool spherical = false
) {
    if (rows.empty() || dim == 0) {
        throw std::invalid_argument("emeans_medoids: empty input");
    }
    if (n_clusters == 0) {
        throw std::invalid_argument("emeans_medoids: n_clusters must be > 0");
    }
    if (nepochs <= 0.0 || !std::isfinite(nepochs)) {
        throw std::invalid_argument("emeans_medoids: nepochs must be > 0");
    }

    const size_t n = rows.size();
    n_clusters = std::min(n_clusters, static_cast<uint32_t>(n));
    threads = std::max<size_t>(1, threads);

    const uint32_t batch_size = emeans_detail::resolve_batch_size(n, n_clusters, dim, nepochs);
    const double alpha0 = emeans_detail::step_law(n, n_clusters, nepochs, batch_size);
    const auto epoch_rows = emeans_detail::build_epoch_rows(n, nepochs);

    uint32_t total_steps = 0;
    for (const size_t er : epoch_rows) {
        total_steps += static_cast<uint32_t>((er + batch_size - 1) / batch_size);
    }

    std::mt19937 rng(seed);

    // Initialize centroids by sampling distinct rows without replacement.
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::vector<float> centroids(static_cast<size_t>(n_clusters) * dim);
    for (uint32_t c = 0; c < n_clusters; ++c) {
        const size_t remaining = n - c;
        const size_t j = c + (remaining > 1 ? rng() % remaining : 0);
        std::swap(order[c], order[j]);
        float* dst = centroids.data() + static_cast<size_t>(c) * dim;
        std::copy_n(rows[order[c]], dim, dst);
        if (spherical) emeans_detail::normalize_vec(dst, dim);
    }

    // 64-byte aligned strided readout buffer for SIMD batch distance kernels.
    constexpr size_t kAlign = 64;
    const size_t row_bytes = static_cast<size_t>(dim) * sizeof(float);
    const size_t stride_bytes = (row_bytes + kAlign - 1) & ~(kAlign - 1);
    const size_t stride_floats = stride_bytes / sizeof(float);
    std::vector<std::byte> readout_storage(static_cast<size_t>(n_clusters) * stride_bytes + kAlign);
    void* rptr = readout_storage.data();
    size_t rspace = readout_storage.size();
    float* aligned_readout = reinterpret_cast<float*>(std::align(kAlign, static_cast<size_t>(n_clusters) * stride_bytes, rptr, rspace));
    std::memset(aligned_readout, 0, static_cast<size_t>(n_clusters) * stride_bytes);

    auto sync_readout = [&]() {
        for (uint32_t c = 0; c < n_clusters; ++c) {
            float* dst = aligned_readout + static_cast<size_t>(c) * stride_floats;
            std::copy_n(centroids.data() + static_cast<size_t>(c) * dim, dim, dst);
            if (spherical) emeans_detail::normalize_vec(dst, dim);
        }
    };

    std::vector<float> usage(n_clusters, emeans_detail::kInitUsage);
    std::vector<uint32_t> batch_labels(batch_size);
    std::vector<float> batch_margins(batch_size);
    std::vector<float> batch_sums(static_cast<size_t>(n_clusters) * dim);
    std::vector<uint32_t> batch_counts(n_clusters);
    std::vector<float> removal(n_clusters, 0.0f);
    std::vector<float> batch_removal(n_clusters);
    std::vector<float> axes(static_cast<size_t>(n_clusters) * dim);
    std::vector<float> axis_sums(static_cast<size_t>(n_clusters) * dim, 0.0f);
    std::vector<float> batch_axis_sums(static_cast<size_t>(n_clusters) * dim);
    std::vector<double> pass_sums(static_cast<size_t>(n_clusters) * dim, 0.0);
    std::vector<uint64_t> pass_counts(n_clusters, 0);

    {
        std::normal_distribution<float> norm01(0.0f, 1.0f);
        for (uint32_t c = 0; c < n_clusters; ++c) {
            float* ax = axes.data() + static_cast<size_t>(c) * dim;
            for (uint32_t d = 0; d < dim; ++d) ax[d] = norm01(rng);
            emeans_detail::normalize_vec(ax, dim);
        }
    }

    uint32_t step = 0;

    for (size_t ep = 0; ep < epoch_rows.size(); ++ep) {
        const bool is_last_epoch = (ep + 1 == epoch_rows.size());
        const size_t rows_in_epoch = epoch_rows[ep];

        // Deterministic per-epoch shuffle (re-seeded so init draw is never replayed).
        std::mt19937 ep_rng(seed * 1000003u + static_cast<uint32_t>(ep) + 0x9E3779B9u);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), ep_rng);

        for (size_t offset = 0; offset < rows_in_epoch; offset += batch_size) {
            const size_t cur_batch = std::min<size_t>(batch_size, rows_in_epoch - offset);
            sync_readout();

            // 1. Parallel mini-batch assignment via strided SIMD batch distance kernel.
            deglib::concurrent::parallel_batch_for(
                0, cur_batch, threads,
                [&](size_t b_begin, size_t b_end, size_t) {
                    std::vector<float> dists(n_clusters);
                    for (size_t i = b_begin; i < b_end; ++i) {
                        const float* vec = rows[order[offset + i]];
                        strided_distance(vec, aligned_readout, stride_bytes, n_clusters, dists.data());
                        float best_dist = std::numeric_limits<float>::max();
                        float second_dist = std::numeric_limits<float>::max();
                        uint32_t best_c = 0;
                        for (uint32_t c = 0; c < n_clusters; ++c) {
                            const float d = dists[c];
                            if (d < best_dist) {
                                second_dist = best_dist;
                                best_dist = d;
                                best_c = c;
                            } else if (d < second_dist) {
                                second_dist = d;
                            }
                        }
                        batch_labels[i] = best_c;
                        batch_margins[i] = (n_clusters > 1) ? std::max(0.0f, second_dist - best_dist) : 0.0f;
                    }
                },
                4
            );

            // 2. Accumulate batch counts, sums, removal margins, and Oja axis projections.
            std::fill(batch_sums.begin(), batch_sums.end(), 0.0f);
            std::fill(batch_counts.begin(), batch_counts.end(), 0);
            std::fill(batch_removal.begin(), batch_removal.end(), 0.0f);
            std::fill(batch_axis_sums.begin(), batch_axis_sums.end(), 0.0f);
            for (size_t i = 0; i < cur_batch; ++i) {
                const uint32_t c = batch_labels[i];
                batch_counts[c]++;
                batch_removal[c] += batch_margins[i];
                const float* vec = rows[order[offset + i]];
                const float* cent_snap = aligned_readout + static_cast<size_t>(c) * stride_floats;
                const float* ax = axes.data() + static_cast<size_t>(c) * dim;
                float* bsum = batch_sums.data() + static_cast<size_t>(c) * dim;
                float* basum = batch_axis_sums.data() + static_cast<size_t>(c) * dim;

                float proj = 0.0f;
                for (uint32_t d = 0; d < dim; ++d) {
                    bsum[d] += vec[d];
                    proj += (vec[d] - cent_snap[d]) * ax[d];
                }
                for (uint32_t d = 0; d < dim; ++d) {
                    basum[d] += proj * (vec[d] - cent_snap[d]);
                }
                if (is_last_epoch) {
                    pass_counts[c]++;
                    double* psum = pass_sums.data() + static_cast<size_t>(c) * dim;
                    for (uint32_t d = 0; d < dim; ++d) {
                        psum[d] += static_cast<double>(vec[d]);
                    }
                }
            }

            // 3. EMA centroid, removal-cost, & Oja axis update (Algorithm 1, line 8).
            const float alpha = emeans_detail::scheduled_alpha(alpha0, step, total_steps);
            const float decay = 1.0f - alpha;
            const bool replace_usage = (alpha >= 1.0f);
            for (uint32_t c = 0; c < n_clusters; ++c) {
                removal[c] = decay * removal[c] + alpha * batch_removal[c];
                float* asum = axis_sums.data() + static_cast<size_t>(c) * dim;
                const float* basum = batch_axis_sums.data() + static_cast<size_t>(c) * dim;
                for (uint32_t d = 0; d < dim; ++d) {
                    asum[d] = decay * asum[d] + alpha * basum[d];
                }

                if (!replace_usage) usage[c] *= decay;
                const uint32_t cnt = batch_counts[c];
                if (cnt == 0) continue;

                float* ax = axes.data() + static_cast<size_t>(c) * dim;
                std::copy_n(asum, dim, ax);
                emeans_detail::normalize_vec(ax, dim);

                const float fcnt = static_cast<float>(cnt);
                const float retained = replace_usage ? 0.0f : usage[c];
                const float mass = retained + alpha * fcnt;
                const float weight = (mass > 0.0f) ? (alpha * fcnt / mass) : 1.0f;
                const float inv_cnt = 1.0f / fcnt;

                const float* bsum = batch_sums.data() + static_cast<size_t>(c) * dim;
                float* cent = centroids.data() + static_cast<size_t>(c) * dim;
                if (weight >= 1.0f) {
                    for (uint32_t d = 0; d < dim; ++d) cent[d] = bsum[d] * inv_cnt;
                } else {
                    for (uint32_t d = 0; d < dim; ++d) {
                        const float mean_d = bsum[d] * inv_cnt;
                        cent[d] += weight * (mean_d - cent[d]);
                    }
                }
                usage[c] = mass;
            }

            // 4. Periodic removal-cost revival via Oja-axis donor splitting (Algorithm 1, line 9).
            if (n_clusters > 1 && dim > emeans_detail::kNoRevivalMaxD && (step + 1) % emeans_detail::kCheckUnusedEvery == 0) {
                std::vector<float> r_sorted(removal);
                const size_t mid = r_sorted.size() / 2;
                std::nth_element(r_sorted.begin(), r_sorted.begin() + static_cast<std::ptrdiff_t>(mid), r_sorted.end());
                float median_r = r_sorted[mid];
                if (r_sorted.size() % 2 == 0) {
                    const float left_max = *std::max_element(r_sorted.begin(), r_sorted.begin() + static_cast<std::ptrdiff_t>(mid));
                    median_r = 0.5f * (left_max + median_r);
                }
                const float r_thresh = emeans_detail::kRemovalThreshold * median_r;

                std::vector<bool> is_cand(n_clusters, false);
                std::vector<uint32_t> candidates;
                for (uint32_t c = 0; c < n_clusters; ++c) {
                    if (removal[c] <= 0.0f || removal[c] < r_thresh) {
                        is_cand[c] = true;
                        candidates.push_back(c);
                    }
                }
                if (!candidates.empty()) {
                    std::stable_sort(candidates.begin(), candidates.end(), [&](uint32_t a, uint32_t b) { return removal[a] < removal[b]; });

                    std::vector<double> ax_norms(n_clusters, 0.0);
                    std::vector<uint32_t> donors;
                    for (uint32_t c = 0; c < n_clusters; ++c) {
                        const float* asum = axis_sums.data() + static_cast<size_t>(c) * dim;
                        double sq = 0.0;
                        for (uint32_t d = 0; d < dim; ++d) sq += static_cast<double>(asum[d]) * static_cast<double>(asum[d]);
                        ax_norms[c] = std::sqrt(sq);
                        if (!is_cand[c] && usage[c] > 0.0f) donors.push_back(c);
                    }
                    std::stable_sort(donors.begin(), donors.end(), [&](uint32_t a, uint32_t b) { return ax_norms[a] > ax_norms[b]; });

                    const size_t max_pairs = std::min(candidates.size(), donors.size());
                    for (size_t s = 0; s < max_pairs; ++s) {
                        const uint32_t src = donors[s];
                        const uint32_t dst = candidates[s];
                        const double gain = emeans_detail::kSplitGain * ax_norms[src];
                        if (removal[dst] > 0.0f && gain <= static_cast<double>(removal[dst])) break;

                        const float half_u = usage[src] * 0.5f;
                        usage[src] = half_u;
                        usage[dst] = half_u;
                        removal[src] *= 0.5f;
                        removal[dst] = removal[src];

                        float* src_c = centroids.data() + static_cast<size_t>(src) * dim;
                        float* dst_c = centroids.data() + static_cast<size_t>(dst) * dim;
                        float* src_asum = axis_sums.data() + static_cast<size_t>(src) * dim;
                        float* dst_asum = axis_sums.data() + static_cast<size_t>(dst) * dim;
                        const float* src_ax = axes.data() + static_cast<size_t>(src) * dim;
                        float* dst_ax = axes.data() + static_cast<size_t>(dst) * dim;

                        const double mass = static_cast<double>(half_u) * 2.0;
                        const double spread = (ax_norms[src] > 0.0 && mass > 0.0)
                                                  ? std::sqrt((2.0 * ax_norms[src]) / (3.14159265358979323846 * mass))
                                                  : 0.0;

                        for (uint32_t d = 0; d < dim; ++d) {
                            const double base = static_cast<double>(src_c[d]);
                            const double off = spread * static_cast<double>(src_ax[d]);
                            src_c[d] = static_cast<float>(base - off);
                            dst_c[d] = static_cast<float>(base + off);
                            src_asum[d] *= 0.5f;
                        }
                        std::copy_n(src_asum, dim, dst_asum);
                        std::copy_n(src_ax, dim, dst_ax);

                        // Separate identical twin centroids along coordinate 0 so they do not collapse.
                        if (std::equal(src_c, src_c + dim, dst_c)) {
                            const float next_val = std::nextafter(dst_c[0], std::numeric_limits<float>::infinity());
                            dst_c[0] = std::isfinite(next_val) ? next_val : std::nextafter(dst_c[0], -std::numeric_limits<float>::infinity());
                        }
                        if (spherical) {
                            emeans_detail::normalize_vec(src_c, dim);
                            emeans_detail::normalize_vec(dst_c, dim);
                        }
                    }
                }
            }

            ++step;
        }
    }

    // 5. Finalize: closing-pass unweighted means for non-empty clusters (Algorithm 1, line 12).
    for (uint32_t c = 0; c < n_clusters; ++c) {
        float* cent = centroids.data() + static_cast<size_t>(c) * dim;
        if (pass_counts[c] > 0) {
            const double inv = 1.0 / static_cast<double>(pass_counts[c]);
            const double* psum = pass_sums.data() + static_cast<size_t>(c) * dim;
            for (uint32_t d = 0; d < dim; ++d) {
                cent[d] = static_cast<float>(psum[d] * inv);
            }
        }
        if (spherical) emeans_detail::normalize_vec(cent, dim);
    }

    // 6. Medoid per cluster via strided batch distances (parallel over rows).
    sync_readout();
    std::vector<float> best_dists(threads * n_clusters, std::numeric_limits<float>::max());
    std::vector<uint32_t> best_ids(threads * n_clusters, 0);
    deglib::concurrent::parallel_batch_for(
        0, n, threads,
        [&](size_t b_begin, size_t b_end, size_t tid) {
            std::vector<float> dists(n_clusters);
            float* t_dists = best_dists.data() + tid * n_clusters;
            uint32_t* t_ids = best_ids.data() + tid * n_clusters;
            for (size_t i = b_begin; i < b_end; ++i) {
                strided_distance(rows[i], aligned_readout, stride_bytes, n_clusters, dists.data());
                for (uint32_t c = 0; c < n_clusters; ++c) {
                    if (dists[c] < t_dists[c]) {
                        t_dists[c] = dists[c];
                        t_ids[c] = static_cast<uint32_t>(i);
                    }
                }
            }
        },
        16
    );

    std::vector<uint32_t> medoids(n_clusters, 0);
    for (uint32_t c = 0; c < n_clusters; ++c) {
        float min_d = std::numeric_limits<float>::max();
        uint32_t min_i = 0;
        for (size_t t = 0; t < threads; ++t) {
            const float d = best_dists[t * n_clusters + c];
            if (d < min_d) {
                min_d = d;
                min_i = best_ids[t * n_clusters + c];
            }
        }
        medoids[c] = min_i;
    }
    return medoids;
}

template <DistanceCallable DistFn>
[[nodiscard]] std::vector<uint32_t> emeans_medoids(
    std::span<const float* const> rows,
    uint32_t dim,
    DistFn&& distance,
    uint32_t n_clusters,
    double nepochs = 3.0,
    uint32_t seed = 42,
    size_t threads = 1,
    bool spherical = false
) {
    auto fallback_strided = [&distance](const void* q, const void* targets, size_t stride, size_t count, float* out) {
        const float* qf = static_cast<const float*>(q);
        const std::byte* base = static_cast<const std::byte*>(targets);
        for (size_t c = 0; c < count; ++c) {
            out[c] = distance(qf, reinterpret_cast<const float*>(base + c * stride));
        }
    };
    return emeans_medoids(rows, dim, std::forward<DistFn>(distance), fallback_strided, n_clusters, nepochs, seed, threads, spherical);
}

}  // namespace deglib::search::cluster

namespace deglib::search {

/**
 * Manages e-means entry vertices (medoids) for fast query initialization on a graph.
 *
 * `fit()` clusters caller-provided candidate features, maps medoid rows to final graph vertex IDs,
 * and copies medoid features into a compact contiguous cache. At search time, distances to all
 * candidate medoids are computed with the graph's native batch-distance kernel. The number of medoids
 * is bounded to 512 so the routing scan can use fixed-size scratch arrays.
 *
 * Crucially, EntrySelector is a query router owned by Searcher; it never mutates the graph.
 */
class EntrySelector {
  public:
    /** Maximum number of routing medoids supported by the fixed-size top-entry scratch buffers. */
    static constexpr size_t kMaxMedoids = 512;

    explicit EntrySelector(const deglib::graph::InternalGraph& graph) : graph_(&graph) {
        // If graph already has non-default entry vertices (e.g. loaded from .deg TAG_ENTR), initialize with them
        if (graph.getEntryVertexIndices().size() > 1 || (!graph.getEntryVertexIndices().empty() && graph.getEntryVertexIndices()[0] != 0)) {
            set_graph_entries(graph.getEntryVertexIndices());
        }
    }

    /**
     * Fit cluster medoids on provided candidate features and store final graph entry IDs.
     *
     * @param candidate_features Pointers to dim-sized float vectors used by E-Means.
     * @param candidate_ids      Final graph vertex IDs matching `candidate_features` row-by-row.
     * @param dim                Vector dimensionality.
     * @param is_l2              True for L2 metric, false for Inner Product.
     * @param n_clusters         Number of clusters / medoids to generate. Must be <= 512.
     * @param n_iter             Maximum number of Lloyd iterations.
     * @param seed               Random seed.
     * @param threads            Worker thread count.
     */
    void fit(
        std::span<const float* const> candidate_features,
        std::span<const uint32_t> candidate_ids,
        uint32_t dim,
        bool is_l2,
        uint32_t n_clusters = 128,
        uint32_t n_iter = 3,
        uint32_t seed = 7,
        size_t threads = 1
    ) {
        if (candidate_features.empty() || dim == 0) return;
        if (n_clusters == 0) {
            throw std::invalid_argument("EntrySelector::fit: n_clusters must be > 0");
        }
        if (n_clusters > kMaxMedoids) {
            throw std::invalid_argument("EntrySelector::fit: n_clusters must be <= 512");
        }
        if (candidate_ids.size() != candidate_features.size()) {
            throw std::invalid_argument("EntrySelector::fit: candidate_ids must match candidate_features size");
        }

        const deglib::distances::FloatSpace float_space(dim, is_l2 ? deglib::distances::Metric::FP32_L2 : deglib::distances::Metric::FP32_InnerProduct);
        const auto dist_func = float_space.get_dist_func();
        const auto strided_dist_func = float_space.get_strided_dist_func();
        const auto dist_param = float_space.get_dist_func_param();
        const auto positions = cluster::emeans_medoids(
            candidate_features, dim,
            [dist_func, dist_param](const float* a, const float* b) -> float { return dist_func(a, b, dist_param); },
            [strided_dist_func, dist_param](const void* q, const void* targets, size_t stride, size_t count, float* out) {
                strided_dist_func(q, targets, stride, count, dist_param, out, 1, stride);
            },
            n_clusters, static_cast<double>(n_iter), seed, threads, /*spherical=*/!is_l2
        );

        entries_.clear();
        entries_.reserve(positions.size());
        for (const uint32_t pos : positions) {
            if (pos >= candidate_ids.size()) {
                throw std::runtime_error("EntrySelector::fit: medoid index is outside candidate_ids");
            }
            entries_.push_back(candidate_ids[pos]);
        }
        if (entries_.size() > kMaxMedoids) {
            throw std::runtime_error("EntrySelector::fit: produced more than 512 medoids");
        }

        update_medoid_features();
    }

    /**
     * Zero-allocation overload writing up to `count` nearest entry vertex indices into `out`.
     */
    void top_entries(std::span<const std::byte> query, size_t count, std::vector<uint32_t>& out) const {
        out.clear();
        if (!graph_ || graph_->size() == 0 || count == 0) return;
        if (entries_.empty()) {
            out.push_back(0);
            return;
        }
        if (entries_.size() <= count) {
            out.assign(entries_.begin(), entries_.end());
            return;
        }

        const size_t num_entries = entries_.size();
        if (num_entries > kMaxMedoids || aligned_medoids_ == nullptr || medoid_stride_ == 0) {
            out.assign(entries_.begin(), entries_.end());
            return;
        }

        const auto& feature_space = graph_->getFeatureSpace();
        const auto dist_param = feature_space.get_dist_func_param();
        const size_t stride = medoid_stride_;
        const size_t pf_bytes = (pl_ > 0) ? static_cast<size_t>(pl_) * deglib::memory::L1_CACHE_LINE_SIZE : stride;

        float dists[kMaxMedoids];
        feature_space.get_strided_dist_func()(query.data(), aligned_medoids_, stride, num_entries, dist_param, dists, po_, pf_bytes);

        if (count == 1) {
            uint32_t best_ep = entries_[0];
            float min_dist = dists[0];
            for (size_t i = 1; i < num_entries; ++i) {
                if (dists[i] < min_dist) {
                    min_dist = dists[i];
                    best_ep = entries_[i];
                }
            }
            out.push_back(best_ep);
            return;
        }

        if (count == 2) {
            uint32_t ep1 = entries_[0], ep2 = entries_[1];
            float dist1 = dists[0], dist2 = dists[1];
            if (dist2 < dist1) {
                std::swap(dist1, dist2);
                std::swap(ep1, ep2);
            }
            for (size_t i = 2; i < num_entries; ++i) {
                if (dists[i] < dist1) {
                    dist2 = dist1;
                    ep2 = ep1;
                    dist1 = dists[i];
                    ep1 = entries_[i];
                } else if (dists[i] < dist2) {
                    dist2 = dists[i];
                    ep2 = entries_[i];
                }
            }
            out.push_back(ep1);
            if (ep1 != ep2) out.push_back(ep2);
            return;
        }

        std::vector<std::pair<float, uint32_t>> scored;
        scored.reserve(num_entries);
        for (size_t i = 0; i < num_entries; ++i) {
            scored.emplace_back(dists[i], entries_[i]);
        }
        std::nth_element(scored.begin(), scored.begin() + count, scored.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        scored.resize(count);
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

        out.reserve(count);
        for (const auto& s : scored) out.push_back(s.second);
    }

    /**
     * Finds the nearest entry vertices for a given native query vector, ordered nearest-first.
     */
    [[nodiscard]] std::vector<uint32_t> top_entries(std::span<const std::byte> query, size_t count = 2) const {
        std::vector<uint32_t> top;
        top_entries(query, count, top);
        return top;
    }

    /** Stored entry vertices as graph internal indices. */
    [[nodiscard]] const std::vector<uint32_t>& entries() const noexcept { return entries_; }

    /** True when no medoids are stored. */
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }

    /** True when medoids are stored. */
    [[nodiscard]] bool has_entries() const noexcept { return !entries_.empty(); }

    /** Number of stored entry vertices. */
    [[nodiscard]] size_t size() const noexcept { return entries_.size(); }

    [[nodiscard]] int32_t getPo() const noexcept { return po_; }
    [[nodiscard]] int32_t getPl() const noexcept { return pl_; }

  private:
    void setPrefetch(int32_t po, int32_t pl) noexcept {
        po_ = (po > 0) ? po : 0;
        pl_ = (pl > 0) ? pl : 0;
    }

  public:

    /**
     * Auto-tunes prefetch parameters (po, pl) for top_entries() on sample native queries from the graph.
     */
    void optimize_prefetch(size_t num_sample_queries = 300) {
        if (!graph_ || graph_->size() == 0 || aligned_medoids_ == nullptr || entries_.size() <= 2 || medoid_stride_ == 0) {
            po_ = 0;
            pl_ = 0;
            return;
        }

        const size_t feature_bytes = graph_->getFeatureSpace().get_data_size();
        if (feature_bytes == 0) return;

        num_sample_queries = std::min<size_t>(num_sample_queries, graph_->size());
        std::vector<uint32_t> sample_ids(num_sample_queries);
        uint32_t rng = 1337;
        for (auto& id : sample_ids) {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            id = rng % static_cast<uint32_t>(graph_->size());
        }

        const int32_t pl_max = static_cast<int32_t>((medoid_stride_ + deglib::memory::L1_CACHE_LINE_SIZE - 1) / deglib::memory::L1_CACHE_LINE_SIZE);
        std::vector<int32_t> try_pls{0};
        for (const int32_t lines : {2, 4, 8, 16, 32}) {
            if (lines <= pl_max) try_pls.push_back(lines);
        }
        const std::vector<int32_t> try_pos = {0, 1, 2, 4, 8};

        std::vector<uint32_t> out;
        out.reserve(2);
        auto timeit = [&]() -> double {
            double best = std::numeric_limits<double>::max();
            for (int pass = 0; pass < 3; ++pass) {
                auto t0 = std::chrono::high_resolution_clock::now();
                for (const uint32_t id : sample_ids) {
                    top_entries(std::span<const std::byte>(graph_->getFeatureVector(id), feature_bytes), 2, out);
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                best = std::min(best, std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
            return best;
        };

        double best_time = std::numeric_limits<double>::max();
        int32_t best_po = 0;
        int32_t best_pl = 0;
        for (const int32_t po : try_pos) {
            for (const int32_t pl : try_pls) {
                setPrefetch(po, pl);
                timeit();  // warm-up
                if (const double dur = timeit(); dur < best_time) {
                    best_time = dur;
                    best_po = po;
                    best_pl = pl;
                }
            }
        }
        setPrefetch(best_po, best_pl);
    }

    /** Drop all stored medoids -> has_entries() becomes false (forces the static-entry path). */
    void clear() {
        entries_.clear();
        medoid_features_.clear();
        aligned_medoids_ = nullptr;
        medoid_stride_ = 0;
        po_ = 0;
        pl_ = 0;
    }

  private:
    const deglib::graph::InternalGraph* graph_ = nullptr;
    std::vector<uint32_t> entries_;
    std::vector<std::byte> medoid_features_;
    const std::byte* aligned_medoids_ = nullptr;
    size_t medoid_stride_ = 0;
    int32_t po_ = 0;
    int32_t pl_ = 0;

    void set_graph_entries(std::vector<uint32_t> entries) {
        if (entries.size() > kMaxMedoids) {
            throw std::invalid_argument("EntrySelector: maximum number of medoids is 512");
        }
        entries_ = std::move(entries);
        update_medoid_features();
    }

    void update_medoid_features() {
        aligned_medoids_ = nullptr;
        medoid_stride_ = 0;
        medoid_features_.clear();
        if (!graph_ || entries_.empty()) return;

        const size_t bytes = graph_->getFeatureSpace().get_data_size();
        if (bytes == 0 || entries_.size() > kMaxMedoids) return;

        constexpr size_t kAlignment = 64;
        const size_t stride = (bytes + kAlignment - 1) & ~(kAlignment - 1);
        const size_t total_bytes = entries_.size() * stride;

        medoid_features_.resize(total_bytes + kAlignment);
        void* ptr = medoid_features_.data();
        size_t space = medoid_features_.size();
        std::byte* aligned_base = static_cast<std::byte*>(std::align(kAlignment, total_bytes, ptr, space));
        if (aligned_base == nullptr) {
            throw std::runtime_error("EntrySelector: failed to align medoid feature storage");
        }
        std::memset(aligned_base, 0, total_bytes);

        for (size_t i = 0; i < entries_.size(); ++i) {
            std::memcpy(aligned_base + i * stride, graph_->getFeatureVector(entries_[i]), bytes);
        }
        aligned_medoids_ = aligned_base;
        medoid_stride_ = stride;
        optimize_prefetch();
    }
};

}  // namespace deglib::search
