#include "deglib/filter.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

TEST(FilterRegression, VaryingFillRatesStressTest) {
    constexpr size_t max_value = 999'999;
    constexpr size_t max_id_count = 1'000'000;
    std::vector<int> valid_ids;

    // Deterministic uniform distribution for reproducible regression checks
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, static_cast<int>(max_value));
    const size_t num_queries = 100'000;
    std::vector<int> query_ids(num_queries);
    for (size_t i = 0; i < num_queries; ++i) {
        query_ids[i] = dist(rng);
    }

    std::cout << "\n=== Filter Regression / Stress Test (1M elements) ===\n";

    for (size_t fill_rate = 0; fill_rate <= 1'000'000; fill_rate += 100'000) {
        valid_ids.clear();
        valid_ids.reserve(fill_rate);
        for (size_t i = 0; i < fill_rate; ++i) {
            valid_ids.push_back(static_cast<int>(i));
        }

        // Measure time for Filter creation
        auto start_creation = std::chrono::high_resolution_clock::now();
        deglib::search::Filter filter(valid_ids.data(), valid_ids.size(), max_value, max_id_count);
        auto end_creation = std::chrono::high_resolution_clock::now();
        double creation_ms = std::chrono::duration<double, std::milli>(end_creation - start_creation).count();

        EXPECT_EQ(filter.size(), fill_rate);
        const double expected_rate = static_cast<double>(fill_rate) / static_cast<double>(max_id_count);
        EXPECT_NEAR(filter.get_inclusion_rate(), expected_rate, 1e-6);

        // Measure iteration via for_each_valid_label
        auto start_retrieval = std::chrono::high_resolution_clock::now();
        uint64_t retrieved_ids_count = 0;
        filter.for_each_valid_label([&retrieved_ids_count](uint32_t /*valid_label*/) { retrieved_ids_count++; });
        auto end_retrieval = std::chrono::high_resolution_clock::now();
        double retrieval_ms = std::chrono::duration<double, std::milli>(end_retrieval - start_retrieval).count();

        EXPECT_EQ(retrieved_ids_count, fill_rate);

        // Perform 100k random is_valid checks
        size_t valid_count = 0;
        auto start_is_valid = std::chrono::high_resolution_clock::now();
        for (size_t i = 0; i < num_queries; ++i) {
            if (filter.is_valid(query_ids[i])) {
                valid_count++;
            }
        }
        auto end_is_valid = std::chrono::high_resolution_clock::now();
        double is_valid_ms = std::chrono::duration<double, std::milli>(end_is_valid - start_is_valid).count();

        std::cout << std::fixed << std::setprecision(3) << "Fill rate: " << std::setw(7) << fill_rate << " | Creation: " << std::setw(6) << creation_ms << " ms"
                  << " | ForEach: " << std::setw(6) << retrieval_ms << " ms"
                  << " | 100k isValid: " << std::setw(6) << is_valid_ms << " ms"
                  << " | Valid in queries: " << valid_count << "\n";
    }
}

TEST(FilterRegression, SparseScatteredSelectivityBenchmark) {
    constexpr size_t max_value = 999'999;
    constexpr size_t max_id_count = 1'000'000;
    constexpr size_t num_queries = 10'000'000;

    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> query_dist(-50'000, static_cast<int>(max_value) + 50'000);
    std::vector<int> query_ids(num_queries);
    for (size_t i = 0; i < num_queries; ++i) {
        query_ids[i] = query_dist(rng);
    }

    std::vector<int> all_ids(max_id_count);
    for (size_t i = 0; i < max_id_count; ++i) {
        all_ids[i] = static_cast<int>(i);
    }
    std::shuffle(all_ids.begin(), all_ids.end(), rng);

    constexpr size_t fill_counts[] = {1'000, 10'000, 50'000, 100'000, 500'000, 1'000'000};
    constexpr int for_each_iters = 50;

    std::cout << "\n=== Sparse Scattered Selectivity Benchmark (1M domain, 10M is_valid, 50x for_each) ===\n";
    uint64_t total_checksum = 0;

    for (const size_t fill_count : fill_counts) {
        std::vector<int> valid_ids(all_ids.begin(), all_ids.begin() + static_cast<std::ptrdiff_t>(fill_count));

        auto t0 = std::chrono::high_resolution_clock::now();
        deglib::search::Filter filter(valid_ids.data(), valid_ids.size(), max_value, max_id_count);
        auto t1 = std::chrono::high_resolution_clock::now();
        double creation_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        EXPECT_EQ(filter.size(), fill_count);

        uint64_t fe_checksum = 0;
        auto t2 = std::chrono::high_resolution_clock::now();
        for (int iter = 0; iter < for_each_iters; ++iter) {
            filter.for_each_valid_label([&fe_checksum](int label) { fe_checksum += static_cast<uint64_t>(label); });
        }
        auto t3 = std::chrono::high_resolution_clock::now();
        double for_each_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

        size_t valid_count = 0;
        auto t4 = std::chrono::high_resolution_clock::now();
        for (size_t i = 0; i < num_queries; ++i) {
            if (filter.is_valid(query_ids[i])) {
                ++valid_count;
            }
        }
        auto t5 = std::chrono::high_resolution_clock::now();
        double is_valid_ms = std::chrono::duration<double, std::milli>(t5 - t4).count();

        total_checksum += fe_checksum + valid_count;
        const double pct = 100.0 * static_cast<double>(fill_count) / static_cast<double>(max_id_count);
        std::cout << std::fixed << std::setprecision(3) << "Selectivity: " << std::setw(6) << std::setprecision(1) << pct << "%"
                  << std::setprecision(3) << " | Creation: " << std::setw(7) << creation_ms << " ms"
                  << " | 50x ForEach: " << std::setw(7) << for_each_ms << " ms"
                  << " | 10M isValid: " << std::setw(7) << is_valid_ms << " ms"
                  << " | Valid: " << valid_count << "\n";
    }
    std::cout << "Checksum: " << total_checksum << "\n";
}
