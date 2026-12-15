#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace deglib::search {

/**
 * Compact bitset filter restricting graph search, exploration, or candidate reranking
 * to a subset of non-negative integer labels.
 */
class Filter {
  private:
    std::vector<uint64_t> bitset_;  // Bitset as a vector of 64-bit words
    size_t max_value_;              // Maximum valid label value
    size_t max_label_count_;        // Total possible valid labels (denominator for inclusion rate)
    size_t current_valid_count_;    // Current number of unique valid labels

    template <typename LabelT>
    void init_from_span(std::span<const LabelT> valid_labels) {
        const size_t bitset_size = (max_value_ >> 6) + 1;
        bitset_.assign(bitset_size, 0);

        uint64_t* words = bitset_.data();
        for (const LabelT raw_label : valid_labels) {
            if constexpr (std::is_signed_v<LabelT>) {
                if (raw_label < 0) continue;
            }
            const size_t label = static_cast<size_t>(raw_label);
            if (label <= max_value_) {
                const size_t index = label >> 6;
                const uint64_t bit = uint64_t{1} << (label & 63);
                if ((words[index] & bit) == 0) {
                    words[index] |= bit;
                    ++current_valid_count_;
                }
            }
        }
    }

  public:
    /// Construct from pointer and length of valid int labels.
    Filter(const int* valid_labels, size_t size, size_t max_value, size_t max_label_count)
        : max_value_(max_value), max_label_count_(max_label_count), current_valid_count_(0) {
        init_from_span(std::span<const int>(valid_labels, valid_labels ? size : 0));
    }

    /// Construct from a span of valid int labels.
    Filter(std::span<const int> valid_labels, size_t max_value, size_t max_label_count)
        : max_value_(max_value), max_label_count_(max_label_count), current_valid_count_(0) {
        init_from_span(valid_labels);
    }

    /// Construct from a span of valid uint32_t labels.
    Filter(std::span<const uint32_t> valid_labels, size_t max_value, size_t max_label_count)
        : max_value_(max_value), max_label_count_(max_label_count), current_valid_count_(0) {
        init_from_span(valid_labels);
    }

    /// Check if an unsigned 32-bit label is valid.
    [[nodiscard]] inline bool is_valid(uint32_t label) const noexcept {
        if (static_cast<size_t>(label) > max_value_) [[unlikely]] {
            return false;
        }
        return (bitset_[label >> 6] & (uint64_t{1} << (label & 63))) != 0;
    }

    /// Check if a signed integer label is valid (negative values fail the single unsigned bounds check).
    [[nodiscard]] inline bool is_valid(int label) const noexcept {
        const size_t ulabel = static_cast<size_t>(static_cast<int64_t>(label));
        if (ulabel > max_value_) [[unlikely]] {
            return false;
        }
        return (bitset_[ulabel >> 6] & (uint64_t{1} << (ulabel & 63))) != 0;
    }

    /// Get the number of unique valid labels.
    [[nodiscard]] size_t size() const noexcept { return current_valid_count_; }

    /// Check whether zero valid labels are set.
    [[nodiscard]] bool empty() const noexcept { return current_valid_count_ == 0; }

    /// Apply a function to each valid label using C++20 bit-scan (std::countr_zero).
    template <typename FUNC>
    void for_each_valid_label(FUNC&& func) const {
        const size_t n_words = bitset_.size();
        const uint64_t* words = bitset_.data();
        for (size_t i = 0; i < n_words; ++i) {
            uint64_t bits = words[i];
            const uint32_t base = static_cast<uint32_t>(i << 6);
            while (bits != 0) {
                const uint32_t bit_pos = static_cast<uint32_t>(std::countr_zero(bits));
                func(static_cast<int>(base + bit_pos));
                bits &= (bits - 1);
            }
        }
    }

    /// Get the inclusion rate: ratio of valid labels to max possible labels.
    [[nodiscard]] double get_inclusion_rate() const noexcept {
        return max_label_count_ > 0 ? static_cast<double>(current_valid_count_) / static_cast<double>(max_label_count_) : 0.0;
    }
};

}  // namespace deglib::search
