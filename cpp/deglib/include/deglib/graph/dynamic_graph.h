#pragma once

#include "deglib/concurrent.h"
#include "deglib/graph/mutable_graph.h"
#include "deglib/graph/visited_list_pool.h"
#include "deglib/search.h"
#include "deglib/serialization.h"
#include "deglib/transformation.h"
#include "deglib/utils/memory.h"
#include "deglib/utils/random.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <random>
#include <span>
#include <unordered_map>
#include <vector>

namespace deglib::graph {

/**
 * A dynamic, undirected and weighted n-regular graph with chunk-based memory management.
 *
 * Unlike SizeBoundedGraph, DynamicGraph does not require a fixed maximum vertex count at construction.
 * Memory is allocated in chunks of vertices (rounded up to the nearest power of two). Looking up a vertex
 * by internal ID is performed with bit-shifts and bitwise AND operations for O(1) addressing.
 *
 * When vertices are removed, the last vertex in the last chunk is moved into the freed slot
 * (swap-with-last), maintaining a compact, contiguous index space [0, size - 1].
 * Empty chunks are automatically freed.
 */
class DynamicGraph : public deglib::graph::MutableGraph {
    friend class deglib::graph::InternalGraph;

  public:
    /**
     * Construct an empty DynamicGraph with chunk-based dynamic memory allocation.
     *
     * @param edges_per_vertex Number of edges per vertex (must be even).
     * @param feature_space Distance metric and vector dimensionality.
     * @param chunk_size Target number of vertices per memory chunk (default = 1024).
     *                   Will be automatically rounded up to the nearest power of 2 (e.g., 600 -> 1024)
     *                   to enable fast bit-shift indexing (2 <= chunk_size <= 2^24).
     *                   Guidelines:
     *                   - Small (64 - 512): Low memory overhead for small graphs or frequent shrinking.
     *                   - Medium (1024 - 4096): Balanced performance and allocation frequency (recommended).
     *                   - Large (8192 - 65536): High throughput for very large static/semi-static graphs (>1M vertices).
     */
    DynamicGraph(const uint8_t edges_per_vertex, const deglib::distances::FloatSpace feature_space, const uint32_t chunk_size = 1024)
        : edges_per_vertex_(edges_per_vertex),
          feature_byte_size_(uint16_t(feature_space.get_data_size())),
          chunk_shift_(compute_chunk_shift(chunk_size)),
          chunk_capacity_(1u << chunk_shift_),
          chunk_mask_(chunk_capacity_ - 1),

          byte_size_per_vertex_(compute_aligned_byte_size_per_vertex(edges_per_vertex, uint16_t(feature_space.get_data_size()), object_alignment)),
          neighbor_indices_offset_(uint32_t(feature_space.get_data_size())),
          neighbor_weights_offset_(neighbor_indices_offset_ + uint32_t(edges_per_vertex) * sizeof(uint32_t)),
          external_label_offset_(neighbor_weights_offset_ + uint32_t(edges_per_vertex) * sizeof(float)),
          chunk_byte_size_(size_t(chunk_capacity_) * byte_size_per_vertex_ + object_alignment),

          feature_space_(feature_space),
          visited_list_pool_(std::make_unique<VisitedListPool>(1, chunk_capacity_)) {
        if (edges_per_vertex % 2 != 0) throw std::invalid_argument("edges_per_vertex must be even.");
        initAoSPrefetch(feature_space_);
    }

    /**
     * Create an empty DynamicGraph with the given edges per vertex and feature space.
     *
     * @param edges_per_vertex Number of edges per vertex (must be even).
     * @param feature_space Distance metric and vector dimensionality.
     * @param chunk_size Target number of vertices per memory chunk (rounded up to nearest power of 2, default = 1024).
     */
    static DynamicGraph create_empty(const uint8_t edges_per_vertex, const deglib::distances::FloatSpace& feature_space, const uint32_t chunk_size = 1024) {
        return DynamicGraph(edges_per_vertex, feature_space, chunk_size);
    }

    static DynamicGraph loadGraph(const char* path_graph, const uint32_t chunk_size = 1024) {
        auto [is, header] = deglib::serialization::open_graph_file(path_graph);
        DynamicGraph graph(header.edges_per_vertex, *header.feature_space, chunk_size);
        graph.label_to_index_.reserve(header.size);
        const uint32_t file_byte_size_per_vertex =
            compute_aligned_byte_size_per_vertex(header.edges_per_vertex, uint16_t(header.feature_space->get_data_size()), 0);

        constexpr size_t BATCH_SIZE = 256;
        std::vector<char> batch_buf(BATCH_SIZE * file_byte_size_per_vertex);

        for (uint32_t offset = 0; offset < header.size; offset += BATCH_SIZE) {
            const uint32_t current_batch = std::min<uint32_t>(BATCH_SIZE, header.size - offset);
            const size_t bytes_to_read = current_batch * file_byte_size_per_vertex;
            if (!is.read(batch_buf.data(), bytes_to_read)) {
                throw std::runtime_error("DynamicGraph::loadGraph: unexpected end of stream reading vertices");
            }

            const char* ptr = batch_buf.data();
            for (uint32_t b = 0; b < current_batch; ++b) {
                const uint32_t i = offset + b;
                if (i >= graph.capacity()) {
                    graph.allocate_chunk();
                }
                std::memcpy(graph.vertex_by_index(i), ptr, file_byte_size_per_vertex);
                ptr += file_byte_size_per_vertex;
                const uint32_t lbl = graph.getExternalLabel(i);
                graph.label_to_index_.emplace(lbl, i);
            }
        }

        graph.setPrefetch(header.po, header.pl, header.nl);
        graph.setEntryVertexIndices(header.entry_vertex_indices);
        return graph;
    }

    /**
     * Create a DynamicGraph by copying topology, labels, and features from an existing InternalGraph,
     * recalculating all edge weights with the given feature space (or copying them directly if the input
     * graph is a MutableGraph with the same metric).
     *
     * If transformations are provided, features are transformed directly into destination chunk memory.
     *
     * @param input_graph Source graph to copy topology and labels from.
     * @param target_feature_space Optional target feature space.
     * @param custom_features Optional raw byte pointer to new feature vectors in the graph's internal index order (0 .. size()-1, see
     * input_graph.getExternalLabels()).
     * @param transformations Optional sequence of feature transformations/quantizers to attach.
     * @param chunk_size Target number of vertices per memory chunk (rounded up to nearest power of 2, default = 1024).
     */
  private:
    static void copy_topology_and_labels(const deglib::graph::InternalGraph& input_graph, DynamicGraph& target) {
        const uint32_t n = input_graph.size();
        const uint8_t k = input_graph.getEdgesPerVertex();
        target.label_to_index_.reserve(n);
        while (target.capacity() < n) {
            target.allocate_chunk();
        }
        for (uint32_t i = 0; i < n; ++i) {
            auto* v = target.vertex_by_index(i);
            std::memcpy(v + target.neighbor_indices_offset_, input_graph.getNeighborIndices(i), sizeof(uint32_t) * k);
            const uint32_t label = input_graph.getExternalLabel(i);
            std::memcpy(v + target.external_label_offset_, &label, sizeof(uint32_t));
            target.label_to_index_.emplace(label, i);
        }
        target.setPrefetch(input_graph.getPo(), input_graph.getPl(), input_graph.getNl());
        target.setEntryVertexIndices(input_graph.getEntryVertexIndices());
    }

    void recompute_edge_weights(const size_t num_threads = 0) {
        const uint32_t n = size();
        if (n == 0) return;
        const auto dist_func = feature_space_.get_dist_func();
        const auto dist_func_param = feature_space_.get_dist_func_param();

        auto compute_vertex = [&](uint32_t i) {
            auto* v = vertex_by_index(i);
            const auto* neighbors = reinterpret_cast<const uint32_t*>(v + neighbor_indices_offset_);
            auto* weights = reinterpret_cast<float*>(v + neighbor_weights_offset_);
            for (uint8_t e = 0; e < edges_per_vertex_; ++e) {
                weights[e] = dist_func(v, getFeatureVector(neighbors[e]), dist_func_param);
            }
        };

        if (num_threads == 1 || n == 1) {
            for (uint32_t i = 0; i < n; ++i) {
                compute_vertex(i);
            }
        } else {
            deglib::concurrent::parallel_batch_for(
                uint32_t{0}, n, num_threads,
                [&](uint32_t begin, uint32_t end, size_t) {
                    for (uint32_t i = begin; i < end; ++i) {
                        compute_vertex(i);
                    }
                },
                64
            );
        }
    }

  public:
    /**
     * @brief Copy topology, labels, and stored features 1:1 from an existing InternalGraph.
     *
     * Copies stored edge weights directly when `input_graph` is a MutableGraph; otherwise
     * recomputes edge weights in parallel using `num_threads`.
     *
     * @param input_graph Source graph to copy from.
     * @param chunk_size Target number of vertices per memory chunk (rounded up to the next power of two, default = 1024).
     * @param num_threads Number of worker threads for edge-weight recomputation if `input_graph` is not mutable (`0` = hardware concurrency).
     * @return Dynamically growing mutable DynamicGraph.
     */
    static DynamicGraph from_graph(
        const deglib::graph::InternalGraph& input_graph,
        const uint32_t chunk_size = 1024,
        const size_t num_threads = 0
    ) {
        const uint32_t n = input_graph.size();
        DynamicGraph target(input_graph.getEdgesPerVertex(), input_graph.getFeatureSpace(), chunk_size);
        copy_topology_and_labels(input_graph, target);

        const size_t feat_bytes = target.feature_space_.get_data_size();
        for (uint32_t i = 0; i < n; ++i) {
            std::memcpy(target.vertex_by_index(i), input_graph.getFeatureVector(i), feat_bytes);
        }

        if (const auto* src_mutable = dynamic_cast<const deglib::graph::MutableGraph*>(&input_graph)) {
            const size_t w_bytes = sizeof(float) * target.edges_per_vertex_;
            for (uint32_t i = 0; i < n; ++i) {
                std::memcpy(target.vertex_by_index(i) + target.neighbor_weights_offset_, src_mutable->getNeighborWeights(i), w_bytes);
            }
        } else {
            target.recompute_edge_weights(num_threads);
        }
        return target;
    }

    /**
     * @brief Reorder vertices according to `internal_order` (`internal_order[new_idx] = old_internal_idx`),
     *        remapping and ascending-sorting neighbor lists (paired with weights), preserving prefetch settings,
     *        and remapping entry vertices.
     */
    static DynamicGraph reordered(
        const deglib::graph::InternalGraph& input_graph,
        std::span<const uint32_t> internal_order,
        const uint32_t chunk_size = 1024,
        const size_t num_threads = 0
    ) {
        const uint32_t n = input_graph.size();
        const auto inv_order = invert_permutation(internal_order, n);
        const uint8_t k = input_graph.getEdgesPerVertex();
        DynamicGraph target(k, input_graph.getFeatureSpace(), chunk_size);
        target.setPrefetch(input_graph.getPo(), input_graph.getPl(), input_graph.getNl());
        if (n == 0) {
            return target;
        }

        target.label_to_index_.reserve(n);
        while (target.capacity() < n) {
            target.allocate_chunk();
        }

        const size_t feat_bytes = target.feature_space_.get_data_size();
        const auto* src_mutable = dynamic_cast<const deglib::graph::MutableGraph*>(&input_graph);
        std::vector<std::pair<uint32_t, float>> edge_pairs(k);

        for (uint32_t new_idx = 0; new_idx < n; ++new_idx) {
            const uint32_t old_idx = internal_order[new_idx];
            auto* v = target.vertex_by_index(new_idx);
            std::memcpy(v, input_graph.getFeatureVector(old_idx), feat_bytes);

            const uint32_t label = input_graph.getExternalLabel(old_idx);
            std::memcpy(v + target.external_label_offset_, &label, sizeof(uint32_t));
            target.label_to_index_.emplace(label, new_idx);

            const uint32_t* old_neighbors = input_graph.getNeighborIndices(old_idx);
            auto* dst_neighbors = reinterpret_cast<uint32_t*>(v + target.neighbor_indices_offset_);
            if (src_mutable != nullptr) {
                const float* old_weights = src_mutable->getNeighborWeights(old_idx);
                auto* dst_weights = reinterpret_cast<float*>(v + target.neighbor_weights_offset_);
                for (uint8_t j = 0; j < k; ++j) {
                    const uint32_t old_nbr = old_neighbors[j];
                    edge_pairs[j] = {old_nbr < n ? inv_order[old_nbr] : new_idx, old_weights[j]};
                }
                std::sort(edge_pairs.begin(), edge_pairs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                for (uint8_t j = 0; j < k; ++j) {
                    dst_neighbors[j] = edge_pairs[j].first;
                    dst_weights[j] = edge_pairs[j].second;
                }
            } else {
                for (uint8_t j = 0; j < k; ++j) {
                    const uint32_t old_nbr = old_neighbors[j];
                    dst_neighbors[j] = old_nbr < n ? inv_order[old_nbr] : new_idx;
                }
                std::sort(dst_neighbors, dst_neighbors + k);
            }
        }

        if (src_mutable == nullptr) {
            target.recompute_edge_weights(num_threads);
        }
        target.setEntryVertexIndices(remap_entry_indices(input_graph.getEntryVertexIndices(), inv_order));
        return target;
    }

    /**
     * @brief Feature-swap: copy topology and labels while replacing features with external `custom_features` and recomputing edge weights.
     *
     * @param input_graph Source graph whose topology and external labels are preserved.
     * @param target_space FloatSpace describing the dimensionality and metric of `custom_features`.
     * @param custom_features Non-null raw byte buffer ordered by internal vertex index (`0 .. size()-1`, see `input_graph.getExternalLabels()`).
     * @param chunk_size Target number of vertices per memory chunk (rounded up to the next power of two, default = 1024).
     * @param num_threads Number of worker threads for parallel edge-weight recomputation (`0` = hardware concurrency).
     * @return Dynamically growing mutable DynamicGraph storing `custom_features`.
     */
    static DynamicGraph from_graph(
        const deglib::graph::InternalGraph& input_graph,
        deglib::distances::FloatSpace target_space,
        const void* custom_features,
        const uint32_t chunk_size = 1024,
        const size_t num_threads = 0
    ) {
        if (custom_features == nullptr) {
            throw std::invalid_argument("DynamicGraph::from_graph: custom_features must not be null");
        }
        const uint32_t n = input_graph.size();
        DynamicGraph target(input_graph.getEdgesPerVertex(), std::move(target_space), chunk_size);
        copy_topology_and_labels(input_graph, target);

        const auto* src_bytes = static_cast<const std::byte*>(custom_features);
        const size_t feat_bytes = target.feature_space_.get_data_size();
        for (uint32_t i = 0; i < n; ++i) {
            std::memcpy(target.vertex_by_index(i), src_bytes + size_t(i) * feat_bytes, feat_bytes);
        }
        target.recompute_edge_weights(num_threads);
        return target;
    }

    /**
     * @brief Self-transform: copy topology and labels while transforming `input_graph`'s stored FP32/FP16 features directly into target memory and recomputing edge weights.
     *
     * @param input_graph Source graph storing FP32 or FP16 features.
     * @param target_feature_space Optional target FloatSpace. Derived automatically from `transformations` if `std::nullopt`.
     * @param transformations Non-empty sequence of fitted transformations applied sequentially per vertex.
     * @param chunk_size Target number of vertices per memory chunk (rounded up to the next power of two, default = 1024).
     * @param num_threads Number of worker threads for parallel feature transformation and edge-weight recomputation (`0` = hardware concurrency).
     * @return Dynamically growing mutable DynamicGraph holding the transformed features.
     */
    static DynamicGraph from_graph(
        const deglib::graph::InternalGraph& input_graph,
        std::optional<deglib::distances::FloatSpace> target_feature_space,
        std::span<const std::shared_ptr<deglib::transformation::FeatureTransformation>> transformations,
        const uint32_t chunk_size = 1024,
        const size_t num_threads = 0
    ) {
        auto resolved_space =
            deglib::transformation::resolve_transform_space(input_graph.getFeatureSpace(), target_feature_space, transformations);
        const uint32_t n = input_graph.size();
        DynamicGraph target(input_graph.getEdgesPerVertex(), std::move(resolved_space), chunk_size);
        copy_topology_and_labels(input_graph, target);

        if (n > 0) {
            const size_t dst_bytes = target.feature_space_.get_data_size();
            if (transformations.empty()) {
                for (uint32_t i = 0; i < n; ++i) {
                    std::memcpy(target.vertex_by_index(i), input_graph.getFeatureVector(i), dst_bytes);
                }
            } else {
                const auto src_dt = input_graph.getFeatureSpace().metric().get_data_type();
                const size_t src_bytes = input_graph.getFeatureSpace().get_data_size();

                auto transform_vertex = [&](uint32_t i) {
                    deglib::transformation::apply_on_database(
                        transformations,
                        std::span<const std::byte>(input_graph.getFeatureVector(i), src_bytes),
                        src_dt,
                        std::span<std::byte>(target.vertex_by_index(i), dst_bytes),
                        /*num_threads=*/1
                    );
                };

                if (num_threads == 1 || n == 1) {
                    for (uint32_t i = 0; i < n; ++i) {
                        transform_vertex(i);
                    }
                } else {
                    deglib::concurrent::parallel_batch_for(
                        uint32_t{0}, n, num_threads,
                        [&](uint32_t begin, uint32_t end, size_t) {
                            for (uint32_t i = begin; i < end; ++i) {
                                transform_vertex(i);
                            }
                        },
                        64
                    );
                }
            }
            target.recompute_edge_weights(num_threads);
        }
        return target;
    }

    /**
     * Number of allocated chunks.
     */
    uint32_t chunk_count() const { return static_cast<uint32_t>(chunks_.size()); }

    /**
     * Capacity of an individual chunk.
     */
    uint32_t chunk_capacity() const { return chunk_capacity_; }

    /**
     * Current allocated capacity across all chunks.
     */
    uint32_t capacity() const { return chunk_count() * chunk_capacity(); }

    /**
     * Number of vertices in the graph.
     */
    [[nodiscard]] uint32_t size() const noexcept override { return static_cast<uint32_t>(this->label_to_index_.size()); }

    [[nodiscard]] uint8_t getEdgesPerVertex() const noexcept override { return this->edges_per_vertex_; }

    [[nodiscard]] const deglib::distances::FloatSpace& getFeatureSpace() const noexcept override { return this->feature_space_; }

    [[nodiscard]] uint32_t getInternalIndex(uint32_t external_label) const noexcept override {
        if (external_label < size() && label_by_index(external_label) == external_label) [[likely]] {
            return external_label;
        }
        return label_to_index_.find(external_label)->second;
    }

    [[nodiscard]] uint32_t getExternalLabel(uint32_t internal_idx) const noexcept override { return label_by_index(internal_idx); }

    [[nodiscard]] const std::byte* getFeatureVector(uint32_t internal_idx) const noexcept override { return feature_by_index(internal_idx); }

    [[nodiscard]] const uint32_t* getNeighborIndices(uint32_t internal_idx) const noexcept override { return neighbors_by_index(internal_idx); }

    inline const float* getNeighborWeights(const uint32_t internal_idx) const override { return weights_by_index(internal_idx); }

    inline const float getEdgeWeight(const uint32_t internal_index, const uint32_t neighbor_index) const override {
        auto neighbor_indices = neighbors_by_index(internal_index);
        auto neighbor_indices_end = neighbor_indices + this->edges_per_vertex_;
        auto neighbor_ptr = std::lower_bound(neighbor_indices, neighbor_indices_end, neighbor_index);
        if (neighbor_ptr != neighbor_indices_end && *neighbor_ptr == neighbor_index) {
            auto weight_index = neighbor_ptr - neighbor_indices;
            return weights_by_index(internal_index)[weight_index];
        }
        return -1.0f;
    }

    [[nodiscard]] bool hasVertex(uint32_t external_label) const noexcept override {
        if (external_label < size() && label_by_index(external_label) == external_label) [[likely]] {
            return true;
        }
        return label_to_index_.find(external_label) != label_to_index_.end();
    }

    [[nodiscard]] bool hasEdge(uint32_t internal_index, uint32_t neighbor_index) const noexcept override {
        auto neighbor_indices = neighbors_by_index(internal_index);
        auto neighbor_indices_end = neighbor_indices + this->edges_per_vertex_;
        return std::binary_search(neighbor_indices, neighbor_indices_end, neighbor_index);
    }

    inline const std::byte* getVertexRecord(const uint32_t internal_idx) const override { return vertex_by_index(internal_idx); }

    const bool saveGraph(const char* path_to_graph) const override { return deglib::serialization::save_graph(path_to_graph, *this); }

    /**
     * Add a new vertex. The neighbor indices will be prefilled with a self-loop, the weights will be 0.
     *
     * @return the internal index of the new vertex
     */
    uint32_t addVertex(const uint32_t external_label, const std::byte* feature_vector) override {
        const auto new_internal_index = static_cast<uint32_t>(label_to_index_.size());
        if (new_internal_index >= capacity()) {
            allocate_chunk();
        }
        label_to_index_.emplace(external_label, new_internal_index);

        auto vertex_memory = vertex_by_index(new_internal_index);
        std::memcpy(vertex_memory, feature_vector, feature_byte_size_);
        std::fill_n(reinterpret_cast<uint32_t*>(vertex_memory + neighbor_indices_offset_), edges_per_vertex_, new_internal_index);
        std::fill_n(reinterpret_cast<float*>(vertex_memory + neighbor_weights_offset_), edges_per_vertex_, 0.0f);
        std::memcpy(vertex_memory + external_label_offset_, &external_label, sizeof(uint32_t));

        return new_internal_index;
    }

    /**
     * Remove an existing vertex by swapping with the last vertex in the graph.
     */
    std::vector<uint32_t> removeVertex(const uint32_t external_label) override {
        const auto internal_index = getInternalIndex(external_label);
        const auto last_internal_index = static_cast<uint32_t>(this->label_to_index_.size() - 1);

        // since the last_internal_index will be moved to the internal_index,
        // update the current neighbor list if the last_internal_index is present
        if (hasEdge(internal_index, last_internal_index)) {
            changeEdge(internal_index, last_internal_index, internal_index, 0);
            changeEdge(last_internal_index, internal_index, last_internal_index, 0);
        }

        // copy the neighbor list to return it later
        const auto neighbor_indices = neighbors_by_index(internal_index);
        const auto involved_indices = std::vector<uint32_t>(neighbor_indices, neighbor_indices + this->edges_per_vertex_);

        // replace all references to the internal_index with a self-reference of the corresponding vertex
        for (size_t index = 0; index < this->edges_per_vertex_; index++) changeEdge(neighbor_indices[index], internal_index, neighbor_indices[index], 0);

        // the last index will be moved to the internal_index position and overwrite its content
        if (internal_index != last_internal_index) {
            // update the neighbor list of the last vertex to reflect its new vertex index
            const auto last_neighbor_indices = neighbors_by_index(last_internal_index);
            const auto last_neighbor_weights = weights_by_index(last_internal_index);
            for (size_t index = 0; index < this->edges_per_vertex_; index++)
                changeEdge(last_neighbor_indices[index], last_internal_index, internal_index, last_neighbor_weights[index]);

            // copy the last vertex to the vertex which gets removed
            std::memcpy(vertex_by_index(internal_index), vertex_by_index(last_internal_index), this->byte_size_per_vertex_);

            // update the index position of the last label
            const auto last_label = label_by_index(last_internal_index);
            label_to_index_[last_label] = internal_index;
        }

        // remove the external label from the hash map
        label_to_index_.erase(external_label);

        // If the removed element was the only vertex in the last chunk, free the chunk
        if ((last_internal_index & chunk_mask_) == 0) {
            chunks_.pop_back();
            chunks_memory_.pop_back();
        }

        // return all neighbors of the deleted vertex
        return involved_indices;
    }

    /**
     * Swap a neighbor with another neighbor and its weight.
     */
    bool changeEdge(const uint32_t internal_index, const uint32_t replace_index, const uint32_t new_index, const float new_weight) override {
        auto vertex_memory = vertex_by_index(internal_index);

        auto neighbor_indices = reinterpret_cast<uint32_t*>(vertex_memory + neighbor_indices_offset_);
        auto neighbor_indices_end = neighbor_indices + edges_per_vertex_;
        uint32_t* replace_pos = std::lower_bound(neighbor_indices, neighbor_indices_end, replace_index);
        size_t replace_idx = replace_pos - neighbor_indices;

        if (replace_pos == neighbor_indices_end || *replace_pos != replace_index) {
            std::cerr << "changeEdge: vertex " << internal_index << " does not have an edge to " << replace_index << " and therefore can not be swapped with "
                      << new_index << " and distance " << new_weight << std::endl;
            return false;
        }

        uint32_t* insert_pos = std::lower_bound(neighbor_indices, neighbor_indices_end, new_index);
        size_t insert_idx = insert_pos - neighbor_indices;

        auto neighbor_weights = reinterpret_cast<float*>(vertex_memory + neighbor_weights_offset_);
        if (insert_idx > replace_idx) {
            std::memmove(neighbor_indices + replace_idx, neighbor_indices + replace_idx + 1, (insert_idx - replace_idx - 1) * sizeof(uint32_t));
            std::memmove(neighbor_weights + replace_idx, neighbor_weights + replace_idx + 1, (insert_idx - replace_idx - 1) * sizeof(float));
            --insert_idx;
        } else if (insert_idx < replace_idx) {
            std::memmove(neighbor_indices + insert_idx + 1, neighbor_indices + insert_idx, (replace_idx - insert_idx) * sizeof(uint32_t));
            std::memmove(neighbor_weights + insert_idx + 1, neighbor_weights + insert_idx, (replace_idx - insert_idx) * sizeof(float));
        }

        neighbor_indices[insert_idx] = new_index;
        neighbor_weights[insert_idx] = new_weight;

        return true;
    }

    /**
     * Change all edges of a vertex.
     */
    void changeEdges(const uint32_t internal_index, const uint32_t* neighbor_indices, const float* neighbor_weights) override {
        auto vertex_memory = vertex_by_index(internal_index);
        std::memcpy(vertex_memory + neighbor_indices_offset_, neighbor_indices, uint32_t(edges_per_vertex_) * sizeof(uint32_t));
        std::memcpy(vertex_memory + neighbor_weights_offset_, neighbor_weights, uint32_t(edges_per_vertex_) * sizeof(float));
    }

    /**
     * Perform a search stopping when to_vertex was found.
     */
    std::vector<deglib::graph::ObjectDistance>
    hasPath(const std::vector<uint32_t>& entry_vertex_indices, const uint32_t to_vertex, const float eps, const uint32_t k) const override {
        return hasPathImpl(*this, entry_vertex_indices, to_vertex, eps, k);
    }

  protected:
    using InternalGraph::search_ef_intern;
    using InternalGraph::search_intern;

    void search_ef_intern(
        SearchWorkspace& ws,
        std::span<const uint32_t> entry_vertex_indices,
        const std::byte* query,
        const uint32_t k,
        const uint32_t ef,
        const bool include_entry = true,
        const deglib::search::Filter* filter = nullptr,
        const uint32_t max_distance_computation_count = 0
    ) const override {
        searchEfInternImpl(ws, *this, entry_vertex_indices, query, k, ef, include_entry, filter, max_distance_computation_count);
    }

    void search_intern(
        SearchWorkspace& ws,
        std::span<const uint32_t> entry_vertex_indices,
        const std::byte* query,
        const uint32_t k,
        const float eps = 0.0f,
        const bool include_entry = true,
        const deglib::search::Filter* filter = nullptr,
        const uint32_t max_distance_computation_count = 0
    ) const override {
        searchInternImpl(ws, *this, entry_vertex_indices, query, k, eps, include_entry, filter, max_distance_computation_count);
    }

  private:
    static uint32_t compute_aligned_byte_size_per_vertex(const uint8_t edges_per_vertex, const uint16_t feature_byte_size, const uint8_t alignment) {
        const uint32_t byte_size = uint32_t(feature_byte_size) + uint32_t(edges_per_vertex) * (sizeof(uint32_t) + sizeof(float)) + sizeof(uint32_t);
        if (alignment == 0)
            return byte_size;
        else {
            return ((byte_size + alignment - 1) / alignment) * alignment;
        }
    }

    static std::byte* compute_aligned_pointer(const std::unique_ptr<std::byte[]>& arr, const uint8_t alignment) {
        if (alignment == 0)
            return arr.get();
        else {
            void* ptr = arr.get();
            size_t space = std::numeric_limits<size_t>::max();
            std::align(alignment, 0, ptr, space);
            return static_cast<std::byte*>(ptr);
        }
    }

    static uint32_t compute_chunk_shift(uint32_t chunk_size) {
        if (chunk_size == 0) chunk_size = 1024;
        uint32_t shift = 0;
        while ((1u << shift) < chunk_size && shift < 24) {
            ++shift;
        }
        return std::max(1u, shift);
    }

    void allocate_chunk() {
        auto chunk = std::make_unique<std::byte[]>(chunk_byte_size_);
        auto* aligned_ptr = compute_aligned_pointer(chunk, object_alignment);
        chunks_.emplace_back(std::move(chunk));
        chunks_memory_.emplace_back(aligned_ptr);
        visited_list_pool_ = std::make_unique<VisitedListPool>(1, capacity());
    }

    static const uint8_t object_alignment = 32;

    inline std::byte* vertex_by_index(const uint32_t internal_idx) const {
        const auto chunk_idx = internal_idx >> chunk_shift_;
        const auto idx_in_chunk = internal_idx & chunk_mask_;
        return chunks_memory_[chunk_idx] + size_t(idx_in_chunk) * byte_size_per_vertex_;
    }

    inline const uint32_t label_by_index(const uint32_t internal_idx) const {
        return *reinterpret_cast<const uint32_t*>(vertex_by_index(internal_idx) + external_label_offset_);
    }

    inline const std::byte* feature_by_index(const uint32_t internal_idx) const { return vertex_by_index(internal_idx); }

    inline const uint32_t* neighbors_by_index(const uint32_t internal_idx) const {
        return reinterpret_cast<uint32_t*>(vertex_by_index(internal_idx) + neighbor_indices_offset_);
    }

    inline const float* weights_by_index(const uint32_t internal_idx) const {
        return reinterpret_cast<const float*>(vertex_by_index(internal_idx) + neighbor_weights_offset_);
    }

    const uint8_t edges_per_vertex_;
    const uint16_t feature_byte_size_;
    const uint32_t chunk_shift_;
    const uint32_t chunk_capacity_;
    const uint32_t chunk_mask_;

    const uint32_t byte_size_per_vertex_;
    const uint32_t neighbor_indices_offset_;
    const uint32_t neighbor_weights_offset_;
    const uint32_t external_label_offset_;
    const size_t chunk_byte_size_;

    std::vector<std::unique_ptr<std::byte[]>> chunks_;
    std::vector<std::byte*> chunks_memory_;

    std::unordered_map<uint32_t, uint32_t> label_to_index_;
    const deglib::distances::FloatSpace feature_space_;

    mutable std::unique_ptr<VisitedListPool> visited_list_pool_;
};

/**
 * Load a DynamicGraph from disk.
 *
 * @param path_graph File path to the saved graph file.
 * @param chunk_size Target number of vertices per memory chunk (rounded up to nearest power of 2, default = 1024).
 */
inline auto load_dynamic_graph(const char* path_graph, uint32_t chunk_size = 1024) { return DynamicGraph::loadGraph(path_graph, chunk_size); }

/**
 * @brief Convert the given graph to a mutable DynamicGraph (pure backend copy).
 *
 * Copies topology, labels, and stored features 1:1. Existing edge weights are copied
 * directly when `input_graph` is a MutableGraph; when converting from a ReadOnlyGraph,
 * edge weights are recomputed in parallel using `num_threads`.
 *
 * @param input_graph Source graph to convert from.
 * @param chunk_size Target number of vertices per memory chunk (rounded up to nearest power of 2, default = 1024).
 * @param num_threads Number of worker threads for edge-weight recomputation if `input_graph` is not mutable (`0` = hardware concurrency).
 * @return Dynamically growing mutable DynamicGraph.
 */
inline auto convert_to_dynamic_graph(
    const deglib::graph::InternalGraph& input_graph,
    const uint32_t chunk_size = 1024,
    const size_t num_threads = 0
) {
    return deglib::graph::DynamicGraph::from_graph(input_graph, chunk_size, num_threads);
}

/**
 * @brief Convert the given graph to a DynamicGraph, overriding feature space and feature vectors.
 *
 * Replaces stored features with `custom_features` and recomputes all edge weights in `feature_space`.
 *
 * @param input_graph Source graph to convert from.
 * @param feature_space Target feature space (dimension and metric).
 * @param custom_features Optional raw byte pointer to replacement feature vectors ordered by internal index (`0 .. size()-1`, see
 * `input_graph.getExternalLabels()`). Must not be null when changing `feature_space`.
 * @param chunk_size Target number of vertices per memory chunk (rounded up to nearest power of 2, default = 1024).
 * @param num_threads Number of worker threads for parallel edge-weight recomputation (`0` = hardware concurrency).
 * @return Dynamically growing mutable DynamicGraph.
 */
inline auto convert_to_dynamic_graph(
    const deglib::graph::InternalGraph& input_graph,
    const deglib::distances::FloatSpace feature_space,
    const void* custom_features = nullptr,
    const uint32_t chunk_size = 1024,
    const size_t num_threads = 0
) {
    if (custom_features == nullptr) {
        if (feature_space.dim() != input_graph.getFeatureSpace().dim() || feature_space.metric() != input_graph.getFeatureSpace().metric()) {
            throw std::invalid_argument("convert_to_dynamic_graph: custom_features must not be null when changing feature_space");
        }
        return deglib::graph::DynamicGraph::from_graph(input_graph, chunk_size, num_threads);
    }
    return deglib::graph::DynamicGraph::from_graph(input_graph, feature_space, custom_features, chunk_size, num_threads);
}

}  // namespace deglib::graph
