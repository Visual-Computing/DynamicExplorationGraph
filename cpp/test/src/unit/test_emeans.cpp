#include "deglib/builder.h"
#include "deglib/search/entry_selector.h"
#include "deglib/utils/cpu.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>

namespace {

float l2_sq(const float* a, const float* b, uint32_t dim) {
    float s = 0.0f;
    for (uint32_t d = 0; d < dim; ++d) {
        const float diff = a[d] - b[d];
        s += diff * diff;
    }
    return s;
}

float neg_ip(const float* a, const float* b, uint32_t dim) {
    float s = 0.0f;
    for (uint32_t d = 0; d < dim; ++d) s += a[d] * b[d];
    return -s;
}

TEST(EmeansTest, ScalingLawsMatchReferenceProperties) {
    using namespace deglib::search::cluster::emeans_detail;

    EXPECT_EQ(round_power_of_two(0.5), 1u);
    EXPECT_EQ(round_power_of_two(1.0), 1u);
    EXPECT_EQ(round_power_of_two(3.0), 4u);
    EXPECT_EQ(round_power_of_two(1500.0), 2048u);

    // High-D uses throughput law, low-D (<=16) uses quality law (smaller batch).
    const uint32_t b_high = resolve_batch_size(50000, 128, 128, 5.0);
    const uint32_t b_low = resolve_batch_size(50000, 128, 8, 5.0);
    EXPECT_GT(b_high, b_low);
    EXPECT_GE(b_low, 1u);
    EXPECT_LE(b_high, 25000u);

    const double alpha0 = step_law(50000, 128, 5.0, b_high);
    EXPECT_GE(alpha0, 1e-4);
    EXPECT_LE(alpha0, 1.0);

    // Cosine schedule decays from alpha0 to 0.1 * alpha0.
    const float a_start = scheduled_alpha(alpha0, 0, 100);
    const float a_end = scheduled_alpha(alpha0, 100, 100);
    EXPECT_NEAR(a_start, static_cast<float>(alpha0), 1e-5f);
    EXPECT_NEAR(a_end, static_cast<float>(0.1 * alpha0), 1e-5f);
}

TEST(EmeansTest, ValidationThrowsOnInvalidInputs) {
    float dummy[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    const float* ptr = dummy;
    std::vector<const float*> empty_rows;
    auto dist = [](const float* a, const float* b) { return l2_sq(a, b, 4); };

    EXPECT_THROW((void)deglib::search::cluster::emeans_medoids(empty_rows, 4, dist, 2), std::invalid_argument);
    EXPECT_THROW((void)deglib::search::cluster::emeans_medoids(std::span<const float* const>(&ptr, 1), 0, dist, 1), std::invalid_argument);
    EXPECT_THROW((void)deglib::search::cluster::emeans_medoids(std::span<const float* const>(&ptr, 1), 4, dist, 0), std::invalid_argument);
    EXPECT_THROW((void)deglib::search::cluster::emeans_medoids(std::span<const float* const>(&ptr, 1), 4, dist, 1, 0.0), std::invalid_argument);
}

TEST(EmeansTest, RecoversWellSeparatedEuclideanClusters) {
    constexpr uint32_t kDim = 8;
    constexpr uint32_t kClusters = 6;
    constexpr uint32_t kPerCluster = 200;
    constexpr uint32_t kN = kClusters * kPerCluster;

    std::mt19937 rng(123);
    std::normal_distribution<float> noise(0.0f, 0.05f);
    std::vector<float> data(kN * kDim);
    std::vector<const float*> rows(kN);

    for (uint32_t c = 0; c < kClusters; ++c) {
        for (uint32_t i = 0; i < kPerCluster; ++i) {
            const uint32_t idx = c * kPerCluster + i;
            float* dst = data.data() + idx * kDim;
            rows[idx] = dst;
            for (uint32_t d = 0; d < kDim; ++d) {
                dst[d] = (d == c ? 10.0f : 0.0f) + noise(rng);
            }
        }
    }

    auto dist = [](const float* a, const float* b) { return l2_sq(a, b, kDim); };
    const auto medoids = deglib::search::cluster::emeans_medoids(rows, kDim, dist, kClusters, 5.0, 42, 2, false);
    ASSERT_EQ(medoids.size(), kClusters);

    std::unordered_set<uint32_t> hit_clusters;
    for (uint32_t m : medoids) {
        ASSERT_LT(m, kN);
        hit_clusters.insert(m / kPerCluster);
    }
    EXPECT_EQ(hit_clusters.size(), kClusters);
}

TEST(EmeansTest, RecoversSphericalClustersWithInnerProduct) {
    constexpr uint32_t kDim = 16;
    constexpr uint32_t kClusters = 8;
    constexpr uint32_t kPerCluster = 150;
    constexpr uint32_t kN = kClusters * kPerCluster;

    std::mt19937 rng(77);
    std::normal_distribution<float> noise(0.0f, 0.03f);
    std::vector<float> data(kN * kDim);
    std::vector<const float*> rows(kN);

    for (uint32_t c = 0; c < kClusters; ++c) {
        for (uint32_t i = 0; i < kPerCluster; ++i) {
            const uint32_t idx = c * kPerCluster + i;
            float* dst = data.data() + idx * kDim;
            rows[idx] = dst;
            for (uint32_t d = 0; d < kDim; ++d) {
                dst[d] = (d == c ? 1.0f : 0.0f) + noise(rng);
            }
            deglib::search::cluster::emeans_detail::normalize_vec(dst, kDim);
        }
    }

    auto dist = [](const float* a, const float* b) { return neg_ip(a, b, kDim); };
    const auto medoids = deglib::search::cluster::emeans_medoids(rows, kDim, dist, kClusters, 5.0, 7, 2, true);
    ASSERT_EQ(medoids.size(), kClusters);

    std::unordered_set<uint32_t> hit_clusters;
    for (uint32_t m : medoids) {
        ASSERT_LT(m, kN);
        hit_clusters.insert(m / kPerCluster);
    }
    EXPECT_EQ(hit_clusters.size(), kClusters);
}

TEST(EmeansTest, DeterministicAcrossRepeatedCallsAndClampsExcessClusters) {
    constexpr uint32_t kDim = 4;
    constexpr uint32_t kN = 32;
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> data(kN * kDim);
    std::vector<const float*> rows(kN);
    for (uint32_t i = 0; i < kN; ++i) {
        rows[i] = data.data() + i * kDim;
        for (uint32_t d = 0; d < kDim; ++d) data[i * kDim + d] = uni(rng);
    }

    auto dist = [](const float* a, const float* b) { return l2_sq(a, b, kDim); };
    const auto m1 = deglib::search::cluster::emeans_medoids(rows, kDim, dist, 8, 3.0, 42, 1, false);
    const auto m2 = deglib::search::cluster::emeans_medoids(rows, kDim, dist, 8, 3.0, 42, 1, false);
    EXPECT_EQ(m1, m2);

    const auto clamped = deglib::search::cluster::emeans_medoids(rows, kDim, dist, 100, 2.0, 42, 1, false);
    EXPECT_EQ(clamped.size(), kN);
}

TEST(EmeansTest, CpuCacheInfoReturnsPlausibleHierarchy) {
    const auto& c1 = deglib::cpu::cache_info();
    const auto& c2 = deglib::cpu::cache_info();
    EXPECT_EQ(&c1, &c2);
    EXPECT_GE(c1.l1d_bytes, 16u * 1024u);
    EXPECT_GE(c1.l2_bytes, c1.l1d_bytes);
    EXPECT_GE(c1.l3_bytes, c1.l2_bytes);
}

TEST(EmeansTest, EntrySelectorTwoLevelRoutingAndFlatFallback) {
    constexpr uint32_t kDim = 16;
    constexpr uint32_t kN = 1200;

    std::mt19937 rng(2025);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> data(kN * kDim);
    for (auto& v : data) v = uni(rng);

    auto graph = deglib::builder::build_from_data(std::span<const float>(data), kDim, {}, 8, deglib::distances::Metric::FP32_L2);
    const auto& internal = graph.internal();

    std::vector<const float*> ptrs(kN);
    std::vector<uint32_t> ids(kN);
    for (uint32_t i = 0; i < kN; ++i) {
        ptrs[i] = reinterpret_cast<const float*>(internal.getFeatureVector(i));
        ids[i] = i;
    }

    // 1. Small candidate set (< 1024) stays in 1-level flat mode
    deglib::search::EntrySelector flat_sel(internal);
    flat_sel.fit(std::span<const float* const>(ptrs.data(), 200), std::span<const uint32_t>(ids.data(), 200), kDim, true, 64, 3, 42, 2);
    EXPECT_FALSE(flat_sel.is_two_level());
    EXPECT_EQ(flat_sel.size(), 64u);

    // 2. Production-sized candidate set (>= 1024, < 4096) activates 32x32 2-level routing
    deglib::search::EntrySelector two_lvl_sel(internal);
    two_lvl_sel.fit(ptrs, ids, kDim, true, 128, 3, 42, 2);
    EXPECT_TRUE(two_lvl_sel.is_two_level());
    EXPECT_GE(two_lvl_sel.coarse_count(), 16u);
    EXPECT_LE(two_lvl_sel.coarse_count(), 32u);
    EXPECT_EQ(two_lvl_sel.fine_count(), 32u);
    EXPECT_GT(two_lvl_sel.size(), 64u);
    EXPECT_LE(two_lvl_sel.size(), kN);

    two_lvl_sel.optimize_prefetch(50);

    // Query with an actual fine entry vertex: top_entries(1), (2), (5) must return valid, distinct IDs
    const uint32_t probe_id = two_lvl_sel.entries().front();
    const auto probe_bytes = std::span<const std::byte>(internal.getFeatureVector(probe_id), kDim * sizeof(float));

    const auto top1 = two_lvl_sel.top_entries(probe_bytes, 1);
    ASSERT_EQ(top1.size(), 1u);
    EXPECT_LT(top1[0], kN);

    const auto top2 = two_lvl_sel.top_entries(probe_bytes, 2);
    ASSERT_EQ(top2.size(), 2u);
    EXPECT_NE(top2[0], top2[1]);
    EXPECT_EQ(top2[0], top1[0]);

    const auto top5 = two_lvl_sel.top_entries(probe_bytes, 5);
    ASSERT_EQ(top5.size(), 5u);
    std::unordered_set<uint32_t> uniq(top5.begin(), top5.end());
    EXPECT_EQ(uniq.size(), 5u);
}

}  // namespace
