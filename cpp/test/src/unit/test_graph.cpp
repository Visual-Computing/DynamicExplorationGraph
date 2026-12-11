// test_graph.cpp — Unit tests for DynamicExplorationGraph facade
//
// Verifies that DynamicExplorationGraph strictly uses external labels (User Object IDs)
// for all inputs and outputs, while the underlying InternalGraph implementations
// operate strictly on internal indices (0..N-1).
//
// Non-sequential external labels (1005, 9999, 42, 707, 12345) are used so that
// any accidental swap of external labels and internal indices will instantly
// fail test assertions.

#include "deglib/analysis.h"
#include "deglib/deglib.h"
#include "deglib/graph/mutable_graph.h"
#include "deglib/graph/readonly_graph.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <unordered_set>
#include <vector>

namespace {

// Non-sequential, arbitrary external labels — deliberately distinct from 0..N-1
constexpr std::array<uint32_t, 5> kExternalLabels = {1005, 9999, 42, 707, 12345};

// Internal indices are always 0..N-1
constexpr std::array<uint32_t, 5> kInternalIndices = {0, 1, 2, 3, 4};

inline std::vector<float> make_vec_4d(float x, float y, float z, float w) { return {x, y, z, w}; }

inline std::unique_ptr<std::byte[]> make_float_bytes(const std::vector<float>& v) {
    auto bytes = std::make_unique<std::byte[]>(v.size() * sizeof(float));
    std::memcpy(bytes.get(), v.data(), v.size() * sizeof(float));
    return bytes;
}

// Helper: set up edges for a MutableGraph using changeEdges (bypasses self-loop requirement)
void set_edges(deglib::graph::MutableGraph& graph, uint32_t vertex, const std::vector<uint32_t>& neighbors, const std::vector<float>& weights) {
    graph.changeEdges(vertex, neighbors.data(), weights.data());
}

// Build a fully-connected mutable graph with non-sequential external labels.
// Vertices are placed at distinct positions so search/explore return deterministic results.
// Internal indices: 0..4, External labels: 1005, 9999, 42, 707, 12345
deglib::graph::SizeBoundedGraph build_test_graph() {
    deglib::distances::FloatSpace space(4, deglib::distances::Metric::FP32_L2);
    deglib::graph::SizeBoundedGraph graph(5, 4, space);

    // Place vertices at distinct 4D positions
    graph.addVertex(kExternalLabels[0], make_float_bytes(make_vec_4d(0.0f, 0.0f, 0.0f, 0.0f)).get());
    graph.addVertex(kExternalLabels[1], make_float_bytes(make_vec_4d(1.0f, 0.0f, 0.0f, 0.0f)).get());
    graph.addVertex(kExternalLabels[2], make_float_bytes(make_vec_4d(2.0f, 0.0f, 0.0f, 0.0f)).get());
    graph.addVertex(kExternalLabels[3], make_float_bytes(make_vec_4d(3.0f, 0.0f, 0.0f, 0.0f)).get());
    graph.addVertex(kExternalLabels[4], make_float_bytes(make_vec_4d(4.0f, 0.0f, 0.0f, 0.0f)).get());

    // Fully connect: each vertex connects to all others (neighbors must be sorted ascending)
    // Internal index 0 connects to 0(self), 1, 2, 3
    set_edges(graph, 0, {0, 1, 2, 3}, {0.0f, 1.0f, 2.0f, 3.0f});
    // Internal index 1 connects to 0, 1(self), 2, 3
    set_edges(graph, 1, {0, 1, 2, 3}, {1.0f, 0.0f, 1.0f, 2.0f});
    // Internal index 2 connects to 0, 1, 2(self), 3
    set_edges(graph, 2, {0, 1, 2, 3}, {2.0f, 1.0f, 0.0f, 1.0f});
    // Internal index 3 connects to 0, 1, 2, 3(self)
    set_edges(graph, 3, {0, 1, 2, 3}, {3.0f, 2.0f, 1.0f, 0.0f});
    // Internal index 4 has self-loop only (not connected to others)
    set_edges(graph, 4, {4, 4, 4, 4}, {0.0f, 0.0f, 0.0f, 0.0f});

    return graph;
}

// Build a chain 1005 - 9999 - 42 - 707 so that hasPath has to traverse multiple hops.
deglib::graph::SizeBoundedGraph build_chain_graph() {
    deglib::distances::FloatSpace space(4, deglib::distances::Metric::FP32_L2);
    deglib::graph::SizeBoundedGraph graph(4, 4, space);

    graph.addVertex(kExternalLabels[0], make_float_bytes(make_vec_4d(0.0f, 0.0f, 0.0f, 0.0f)).get());
    graph.addVertex(kExternalLabels[1], make_float_bytes(make_vec_4d(1.0f, 0.0f, 0.0f, 0.0f)).get());
    graph.addVertex(kExternalLabels[2], make_float_bytes(make_vec_4d(2.0f, 0.0f, 0.0f, 0.0f)).get());
    graph.addVertex(kExternalLabels[3], make_float_bytes(make_vec_4d(3.0f, 0.0f, 0.0f, 0.0f)).get());

    set_edges(graph, 0, {0, 0, 0, 1}, {0.0f, 0.0f, 0.0f, 1.0f});
    set_edges(graph, 1, {0, 1, 1, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
    set_edges(graph, 2, {1, 2, 2, 3}, {1.0f, 0.0f, 0.0f, 1.0f});
    set_edges(graph, 3, {2, 3, 3, 3}, {1.0f, 0.0f, 0.0f, 0.0f});

    return graph;
}

}  // anonymous namespace

// ===========================================================================
//  DynamicExplorationGraph: search() returns external labels
// ===========================================================================

TEST(DEGSearchReturnsExternalLabels, SearchReturnsExternalLabels) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    // Query near vertex 0 (external label 1005, position 0.0)
    std::vector<float> query = {0.1f, 0.0f, 0.0f, 0.0f};
    auto results = deg.search(std::span<const float>(query), 3, 0.0f);

    ASSERT_GT(results.size(), 0u);

    // Every identifier in the result must be an external label, not an internal index
    std::unordered_set<uint32_t> valid_labels(kExternalLabels.begin(), kExternalLabels.end());
    std::unordered_set<uint32_t> internal_indices(kInternalIndices.begin(), kInternalIndices.end());

    EXPECT_GT(results.graph_distance_count, 0u);
    EXPECT_GT(results.graph_hop_count, 0u);
    EXPECT_EQ(results.rerank_distance_count, 0u);

    for (uint32_t id : results.indices) {
        // Must be a valid external label
        EXPECT_TRUE(valid_labels.contains(id)) << "Result identifier " << id << " is not a valid external label";
        // Must NOT be an internal index (0..4)
        EXPECT_FALSE(internal_indices.contains(id)) << "Result identifier " << id << " is an internal index, not an external label";
    }
}

TEST(DEGSearchReturnsExternalLabels, SearchFindsCorrectExternalLabel) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    // Query exactly at vertex 0's position (external label 1005)
    std::vector<float> query = {0.0f, 0.0f, 0.0f, 0.0f};
    auto results = deg.search(std::span<const float>(query), 1, 0.0f);

    ASSERT_GE(results.size(), 1u);
    // The nearest neighbor should be vertex 0 with external label 1005
    EXPECT_EQ(results.indices[0], kExternalLabels[0]);
    EXPECT_EQ(results.indices[0], 1005u);
    EXPECT_FLOAT_EQ(results.distances[0], 0.0f);
}

// ===========================================================================
//  DynamicExplorationGraph: explore() accepts external label, returns external labels
// ===========================================================================

TEST(DEGExploreReturnsExternalLabels, ExploreAcceptsExternalLabelAndReturnsExternalLabels) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    // Explore starting from external label 1005 (internal index 0)
    auto results = deg.explore(kExternalLabels[0], 3, 0, 0.0f, /*include_entry=*/true, nullptr);

    ASSERT_GT(results.size(), 0u);

    std::unordered_set<uint32_t> valid_labels(kExternalLabels.begin(), kExternalLabels.end());
    std::unordered_set<uint32_t> internal_indices(kInternalIndices.begin(), kInternalIndices.end());

    for (uint32_t id : results.indices) {
        EXPECT_TRUE(valid_labels.contains(id)) << "Result identifier " << id << " is not a valid external label";
        EXPECT_FALSE(internal_indices.contains(id)) << "Result identifier " << id << " is an internal index, not an external label";
    }
}

TEST(DEGExploreReturnsExternalLabels, ExploreFromDifferentExternalLabel) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    // Explore from external label 9999 (internal index 1, position 1.0)
    auto results = deg.explore(kExternalLabels[1], 2, 0, 0.0f, /*include_entry=*/false, nullptr);

    ASSERT_GT(results.size(), 0u);

    std::unordered_set<uint32_t> valid_labels(kExternalLabels.begin(), kExternalLabels.end());
    std::unordered_set<uint32_t> internal_indices(kInternalIndices.begin(), kInternalIndices.end());

    for (uint32_t id : results.indices) {
        EXPECT_TRUE(valid_labels.contains(id)) << "Result identifier " << id << " is not a valid external label";
        EXPECT_FALSE(internal_indices.contains(id)) << "Result identifier " << id << " is an internal index, not an external label";
    }
}

TEST(DEGExploreReturnsExternalLabels, ExploreIncludeEntryReturnsExternalLabel) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    // When include_entry=true, the entry vertex's external label must appear in results
    auto results = deg.explore(kExternalLabels[2], 4, 0, 0.0f, /*include_entry=*/true, nullptr);

    ASSERT_GT(results.size(), 0u);

    bool found_entry = false;
    for (uint32_t id : results.indices) {
        if (id == kExternalLabels[2]) {
            found_entry = true;
        }
    }
    EXPECT_TRUE(found_entry) << "Entry vertex external label " << kExternalLabels[2] << " should be in results when include_entry=true";
}

// ===========================================================================
//  DynamicExplorationGraph: getNeighbors() accepts external label, returns external labels
// ===========================================================================

TEST(DEGGetNeighborsReturnsExternalLabels, GetNeighborsAcceptsExternalLabel) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    // Get neighbors of vertex with external label 1005 (internal index 0)
    // Internal index 0 has neighbors {0, 1, 2, 3} → external labels {1005, 9999, 42, 707}
    auto neighbors = deg.getNeighbors(kExternalLabels[0]);

    ASSERT_EQ(neighbors.size(), 4u);

    std::unordered_set<uint32_t> valid_labels(kExternalLabels.begin(), kExternalLabels.end());
    std::unordered_set<uint32_t> internal_indices(kInternalIndices.begin(), kInternalIndices.end());

    for (uint32_t n : neighbors) {
        EXPECT_TRUE(valid_labels.contains(n)) << "Neighbor " << n << " is not a valid external label";
        EXPECT_FALSE(internal_indices.contains(n)) << "Neighbor " << n << " is an internal index, not an external label";
    }
}

TEST(DEGGetNeighborsReturnsExternalLabels, GetNeighborsReturnsCorrectExternalLabels) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    // Vertex 0 (external label 1005) has internal neighbors {0, 1, 2, 3}
    // which map to external labels {1005, 9999, 42, 707}
    auto neighbors = deg.getNeighbors(kExternalLabels[0]);

    ASSERT_EQ(neighbors.size(), 4u);

    std::unordered_set<uint32_t> expected = {1005, 9999, 42, 707};
    std::unordered_set<uint32_t> actual(neighbors.begin(), neighbors.end());

    EXPECT_EQ(actual, expected);
}

TEST(DEGGetNeighborsReturnsExternalLabels, GetNeighborsFromDifferentVertex) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    // Vertex 1 (external label 9999) has internal neighbors {0, 1, 2, 3}
    // which map to external labels {1005, 9999, 42, 707}
    auto neighbors = deg.getNeighbors(kExternalLabels[1]);

    ASSERT_EQ(neighbors.size(), 4u);

    std::unordered_set<uint32_t> valid_labels(kExternalLabels.begin(), kExternalLabels.end());
    for (uint32_t n : neighbors) {
        EXPECT_TRUE(valid_labels.contains(n)) << "Neighbor " << n << " is not a valid external label";
    }
}

// ===========================================================================
//  DynamicExplorationGraph: hasPath() accepts external labels, returns external labels
// ===========================================================================

TEST(DEGHasPathReturnsExternalLabels, HasPathReturnsExternalLabels) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    // 9999 (internal 1) is adjacent to the entry vertex 1005 (internal 0)
    auto path = deg.hasPath({kExternalLabels[0]}, kExternalLabels[1], 0.0f, 5);

    ASSERT_EQ(path.size(), 2u);
    // Ordered from the target back to the entry, carrying external labels
    EXPECT_EQ(path[0].getIdentifier(), kExternalLabels[1]);
    EXPECT_EQ(path[1].getIdentifier(), kExternalLabels[0]);
    EXPECT_FLOAT_EQ(path[0].getDistance(), 0.0f);
    EXPECT_GT(path[1].getDistance(), 0.0f);
}

TEST(DEGHasPathReturnsExternalLabels, HasPathMapsEveryVertexOfAMultiHopPath) {
    auto graph = build_chain_graph();
    deglib::DynamicExplorationGraph deg(graph);

    // Greedy descent along the chain: 1005 -> 9999 -> 42 -> 707
    auto path = deg.hasPath({kExternalLabels[0]}, kExternalLabels[3], 0.0f, 1);

    ASSERT_EQ(path.size(), 4u);
    EXPECT_EQ(path[0].getIdentifier(), kExternalLabels[3]);
    EXPECT_EQ(path[1].getIdentifier(), kExternalLabels[2]);
    EXPECT_EQ(path[2].getIdentifier(), kExternalLabels[1]);
    EXPECT_EQ(path[3].getIdentifier(), kExternalLabels[0]);
}

TEST(DEGHasPathReturnsExternalLabels, HasPathEmptyForUnreachableTarget) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    // 12345 (internal 4) only holds self-loops and is unreachable
    auto path = deg.hasPath({kExternalLabels[0]}, kExternalLabels[4], 0.0f, 5);
    EXPECT_TRUE(path.empty());
}

TEST(DEGHasPathReturnsExternalLabels, HasPathWithReadOnlyGraphBackend) {
    auto size_bounded = build_test_graph();
    auto readonly = deglib::graph::ReadOnlyGraph::from_graph(size_bounded);
    deglib::DynamicExplorationGraph deg(readonly);

    auto path = deg.hasPath({kExternalLabels[0]}, kExternalLabels[2], 0.0f, 5);

    ASSERT_EQ(path.size(), 2u);
    EXPECT_EQ(path.front().getIdentifier(), kExternalLabels[2]);
    EXPECT_EQ(path.back().getIdentifier(), kExternalLabels[0]);
}

// ===========================================================================
//  DynamicExplorationGraph: hasVertex() uses external labels
// ===========================================================================

TEST(DEGHasVertexUsesExternalLabels, HasVertexTrueForValidExternalLabels) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    for (uint32_t label : kExternalLabels) {
        EXPECT_TRUE(deg.hasVertex(label)) << "hasVertex(" << label << ") should return true for valid external label";
    }
}

TEST(DEGHasVertexUsesExternalLabels, HasVertexFalseForInvalidExternalLabels) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    // Labels that are not in the graph
    EXPECT_FALSE(deg.hasVertex(0u));
    EXPECT_FALSE(deg.hasVertex(1u));
    EXPECT_FALSE(deg.hasVertex(999u));
    EXPECT_FALSE(deg.hasVertex(12346u));
}

TEST(DEGHasVertexUsesExternalLabels, HasVertexFalseForInternalIndices) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    // Internal indices 0..4 should NOT be valid external labels
    for (uint32_t idx : kInternalIndices) {
        EXPECT_FALSE(deg.hasVertex(idx)) << "hasVertex(" << idx << ") should return false — " << idx << " is an internal index, not an external label";
    }
}

// ===========================================================================
//  DynamicExplorationGraph: search() with ReadOnlyGraph backend
// ===========================================================================

TEST(DEGSearchReturnsExternalLabels, SearchWithReadOnlyGraphBackend) {
    auto size_bounded = build_test_graph();
    auto readonly = deglib::graph::ReadOnlyGraph::from_graph(size_bounded);
    deglib::DynamicExplorationGraph deg(readonly);

    // Query near vertex 0 (external label 1005)
    std::vector<float> query = {0.1f, 0.0f, 0.0f, 0.0f};
    auto results = deg.search(std::span<const float>(query), 3, 0.0f);

    ASSERT_GT(results.size(), 0u);

    std::unordered_set<uint32_t> valid_labels(kExternalLabels.begin(), kExternalLabels.end());
    std::unordered_set<uint32_t> internal_indices(kInternalIndices.begin(), kInternalIndices.end());

    for (uint32_t id : results.indices) {
        EXPECT_TRUE(valid_labels.contains(id)) << "Result identifier " << id << " is not a valid external label";
        EXPECT_FALSE(internal_indices.contains(id)) << "Result identifier " << id << " is an internal index, not an external label";
    }
}

TEST(DEGExploreReturnsExternalLabels, ExploreWithReadOnlyGraphBackend) {
    auto size_bounded = build_test_graph();
    auto readonly = deglib::graph::ReadOnlyGraph::from_graph(size_bounded);
    deglib::DynamicExplorationGraph deg(readonly);

    // Explore from external label 42 (internal index 2)
    auto results = deg.explore(kExternalLabels[2], 3, 0, 0.0f, /*include_entry=*/true, nullptr);

    ASSERT_GT(results.size(), 0u);

    std::unordered_set<uint32_t> valid_labels(kExternalLabels.begin(), kExternalLabels.end());
    std::unordered_set<uint32_t> internal_indices(kInternalIndices.begin(), kInternalIndices.end());

    for (uint32_t id : results.indices) {
        EXPECT_TRUE(valid_labels.contains(id)) << "Result identifier " << id << " is not a valid external label";
        EXPECT_FALSE(internal_indices.contains(id)) << "Result identifier " << id << " is an internal index, not an external label";
    }
}

// ===========================================================================
//  DynamicExplorationGraph: create_empty and create_random_graph
// ===========================================================================

TEST(DynamicExplorationGraphCreateEmpty, CreatesEmptyGraph) {
    deglib::distances::FloatSpace space(4, deglib::distances::Metric::FP32_L2);
    auto graph = deglib::create_empty(100, 4, space);

    EXPECT_EQ(graph.size(), 0u);
    EXPECT_EQ(graph.getEdgesPerVertex(), 4u);
    EXPECT_EQ(graph.getFeatureSpace().dim(), 4u);
    EXPECT_EQ(graph.getFeatureSpace().metric(), deglib::distances::Metric::FP32_L2);
    EXPECT_TRUE(graph.isMutable());
}

TEST(DynamicExplorationGraphCreateEmpty, CreatesEmptyGraphUint8) {
    deglib::distances::FloatSpace space(128, deglib::distances::Metric::Uint8_L2);
    auto graph = deglib::create_empty(50, 6, space);

    EXPECT_EQ(graph.size(), 0u);
    EXPECT_EQ(graph.getEdgesPerVertex(), 6u);
    EXPECT_EQ(graph.getFeatureSpace().metric(), deglib::distances::Metric::Uint8_L2);
    EXPECT_TRUE(graph.isMutable());
}

TEST(DynamicExplorationGraphCreateRandomGraph, CreatesValidGraph) {
    const uint32_t vertex_count = 50;
    const uint8_t edges_per_vertex = 8;
    const uint32_t dim = 4;

    deglib::distances::FloatSpace space(dim, deglib::distances::Metric::FP32_L2);

    auto feature_bytes = std::make_unique<std::byte[]>(size_t(vertex_count) * dim * sizeof(float));
    float* feature_floats = reinterpret_cast<float*>(feature_bytes.get());
    for (uint32_t i = 0; i < vertex_count; i++) {
        for (uint32_t d = 0; d < dim; d++) {
            feature_floats[i * dim + d] = static_cast<float>(i + d);
        }
    }

    auto graph = deglib::create_random_graph(feature_bytes.get(), vertex_count, edges_per_vertex, space, 7);

    EXPECT_EQ(graph.size(), vertex_count);
    EXPECT_EQ(graph.getEdgesPerVertex(), edges_per_vertex);
    EXPECT_TRUE(graph.isMutable());

    EXPECT_TRUE(deglib::analysis::check_graph_regularity(graph.internal(), vertex_count, true));
    EXPECT_TRUE(deglib::analysis::check_graph_connectivity(graph.internal()));
    EXPECT_TRUE(deglib::analysis::check_graph_weights(static_cast<const deglib::graph::MutableGraph&>(graph.internal())));
}

TEST(DynamicExplorationGraphCreateRandomGraph, SearchReturnsExternalLabels) {
    const uint32_t vertex_count = 30;
    const uint8_t edges_per_vertex = 4;
    const uint32_t dim = 4;

    deglib::distances::FloatSpace space(dim, deglib::distances::Metric::FP32_L2);

    auto feature_bytes = std::make_unique<std::byte[]>(size_t(vertex_count) * dim * sizeof(float));
    float* feature_floats = reinterpret_cast<float*>(feature_bytes.get());
    for (uint32_t i = 0; i < vertex_count; i++) {
        for (uint32_t d = 0; d < dim; d++) {
            feature_floats[i * dim + d] = static_cast<float>(i * 10 + d);
        }
    }

    auto graph = deglib::create_random_graph(feature_bytes.get(), vertex_count, edges_per_vertex, space, 7);

    // Search returns external labels
    std::vector<float> query = {0.0f, 0.0f, 0.0f, 0.0f};
    auto results = graph.search(std::span<const float>(query), 5, 0.0f);

    ASSERT_GT(results.size(), 0u);

    // External labels are 0..vertex_count-1 (same as internal indices in this test)
    std::unordered_set<uint32_t> valid_labels;
    for (uint32_t i = 0; i < vertex_count; i++) {
        valid_labels.insert(i);
    }

    for (uint32_t id : results.indices) {
        EXPECT_TRUE(valid_labels.contains(id)) << "Result identifier " << id << " is not a valid external label";
    }
}

TEST(DynamicExplorationGraphCreateRandomGraph, DeterministicWithSameSeed) {
    const uint32_t vertex_count = 20;
    const uint8_t edges_per_vertex = 4;
    const uint32_t dim = 4;

    deglib::distances::FloatSpace space(dim, deglib::distances::Metric::FP32_L2);

    auto feature_bytes = std::make_unique<std::byte[]>(size_t(vertex_count) * dim * sizeof(float));
    float* feature_floats = reinterpret_cast<float*>(feature_bytes.get());
    for (uint32_t i = 0; i < vertex_count; i++) {
        for (uint32_t d = 0; d < dim; d++) {
            feature_floats[i * dim + d] = static_cast<float>(i + d);
        }
    }

    auto graph1 = deglib::create_random_graph(feature_bytes.get(), vertex_count, edges_per_vertex, space, 123);
    auto graph2 = deglib::create_random_graph(feature_bytes.get(), vertex_count, edges_per_vertex, space, 123);

    EXPECT_EQ(graph1.size(), graph2.size());

    for (uint32_t i = 0; i < vertex_count; i++) {
        const auto* n1 = graph1.internal().getNeighborIndices(i);
        const auto* n2 = graph2.internal().getNeighborIndices(i);
        const auto* w1 = static_cast<const deglib::graph::MutableGraph&>(graph1.internal()).getNeighborWeights(i);
        const auto* w2 = static_cast<const deglib::graph::MutableGraph&>(graph2.internal()).getNeighborWeights(i);
        for (uint8_t e = 0; e < edges_per_vertex; e++) {
            EXPECT_EQ(n1[e], n2[e]) << "Neighbor mismatch at vertex " << i << " edge " << e;
            EXPECT_NEAR(w1[e], w2[e], 1e-6f) << "Weight mismatch at vertex " << i << " edge " << e;
        }
    }
}

TEST(DynamicExplorationGraphCreateRandomGraph, UInt8Metric) {
    const uint32_t vertex_count = 30;
    const uint8_t edges_per_vertex = 6;
    const uint32_t dim = 8;

    deglib::distances::FloatSpace space(dim, deglib::distances::Metric::Uint8_L2);

    auto feature_bytes = std::make_unique<std::byte[]>(size_t(vertex_count) * dim);
    uint8_t* feature_uint8 = reinterpret_cast<uint8_t*>(feature_bytes.get());
    for (uint32_t i = 0; i < vertex_count; i++) {
        for (uint32_t d = 0; d < dim; d++) {
            feature_uint8[i * dim + d] = static_cast<uint8_t>((i + d) % 256);
        }
    }

    auto graph = deglib::create_random_graph(feature_bytes.get(), vertex_count, edges_per_vertex, space, 7);

    EXPECT_EQ(graph.size(), vertex_count);
    EXPECT_EQ(graph.getFeatureSpace().metric(), deglib::distances::Metric::Uint8_L2);
    EXPECT_TRUE(deglib::analysis::check_graph_regularity(graph.internal(), vertex_count, true));
    EXPECT_TRUE(deglib::analysis::check_graph_connectivity(graph.internal()));
    EXPECT_TRUE(deglib::analysis::check_graph_weights(static_cast<const deglib::graph::MutableGraph&>(graph.internal())));
}

// ===========================================================================
//  DynamicExplorationGraph: from_graph and to_mutable
// ===========================================================================

TEST(DynamicExplorationGraphFromGraph, FromGraphCreatesMutableGraph) {
    const uint32_t vertex_count = 30;
    const uint8_t edges_per_vertex = 8;
    const uint32_t dim = 4;

    deglib::distances::FloatSpace space(dim, deglib::distances::Metric::FP32_L2);

    auto feature_bytes = std::make_unique<std::byte[]>(size_t(vertex_count) * dim * sizeof(float));
    float* feature_floats = reinterpret_cast<float*>(feature_bytes.get());
    for (uint32_t i = 0; i < vertex_count; i++) {
        for (uint32_t d = 0; d < dim; d++) {
            feature_floats[i * dim + d] = static_cast<float>(i + d);
        }
    }

    auto source_graph = deglib::create_random_graph(feature_bytes.get(), vertex_count, edges_per_vertex, space, 7);

    // Convert to ReadOnlyGraph first
    auto readonly = source_graph.to_readonly();
    EXPECT_FALSE(readonly.isMutable());

    // Now create a mutable graph from the readonly graph
    auto mutable_graph = readonly.to_mutable();

    EXPECT_TRUE(mutable_graph.isMutable());
    EXPECT_EQ(mutable_graph.size(), vertex_count);
    EXPECT_EQ(mutable_graph.getEdgesPerVertex(), edges_per_vertex);

    // Verify graph regularity and weights
    EXPECT_TRUE(deglib::analysis::check_graph_regularity(mutable_graph.internal(), vertex_count, true));
    EXPECT_TRUE(deglib::analysis::check_graph_weights(static_cast<const deglib::graph::MutableGraph&>(mutable_graph.internal())));
}

TEST(DynamicExplorationGraphFromGraph, ToReadOnlyCustomFeatures) {
    const uint32_t vertex_count = 20;
    const uint8_t edges_per_vertex = 4;
    const uint32_t dim = 4;

    deglib::distances::FloatSpace space_f32(dim, deglib::distances::Metric::FP32_L2);
    deglib::distances::FloatSpace space_f16(dim, deglib::distances::Metric::FP16_L2);

    auto feature_bytes = std::make_unique<std::byte[]>(size_t(vertex_count) * dim * sizeof(float));
    float* feature_floats = reinterpret_cast<float*>(feature_bytes.get());
    for (uint32_t i = 0; i < vertex_count * dim; i++) {
        feature_floats[i] = static_cast<float>(i);
    }

    auto source_graph = deglib::create_random_graph(feature_bytes.get(), vertex_count, edges_per_vertex, space_f32, 7);

    std::vector<uint16_t> fp16_data(size_t(vertex_count) * dim);
    deglib::distances::fp16::floats_to_fp16(feature_floats, fp16_data.data(), vertex_count * dim);

    auto readonly_f16 = source_graph.to_readonly().with_features(space_f16, fp16_data.data());
    EXPECT_FALSE(readonly_f16.isMutable());
    EXPECT_EQ(readonly_f16.size(), vertex_count);
    EXPECT_EQ(readonly_f16.getEdgesPerVertex(), edges_per_vertex);
    EXPECT_EQ(readonly_f16.getFeatureSpace().metric(), deglib::distances::Metric::FP16_L2);
}

TEST(DynamicExplorationGraphFromGraph, FromGraphStaticFactory) {
    const uint32_t vertex_count = 20;
    const uint8_t edges_per_vertex = 4;
    const uint32_t dim = 4;

    deglib::distances::FloatSpace space(dim, deglib::distances::Metric::FP32_L2);

    auto feature_bytes = std::make_unique<std::byte[]>(size_t(vertex_count) * dim * sizeof(float));
    float* feature_floats = reinterpret_cast<float*>(feature_bytes.get());
    for (uint32_t i = 0; i < vertex_count; i++) {
        for (uint32_t d = 0; d < dim; d++) {
            feature_floats[i * dim + d] = static_cast<float>(i + d);
        }
    }

    auto source_graph = deglib::create_random_graph(feature_bytes.get(), vertex_count, edges_per_vertex, space, 7);

    // Use to_mutable to create a mutable copy from the source graph
    auto mutable_graph = source_graph.to_mutable();

    EXPECT_TRUE(mutable_graph.isMutable());
    EXPECT_EQ(mutable_graph.size(), vertex_count);
    EXPECT_EQ(mutable_graph.getEdgesPerVertex(), edges_per_vertex);

    // Verify topology matches
    for (uint32_t i = 0; i < vertex_count; i++) {
        const auto* src_neighbors = source_graph.internal().getNeighborIndices(i);
        const auto* copy_neighbors = mutable_graph.internal().getNeighborIndices(i);
        for (uint8_t e = 0; e < edges_per_vertex; e++) {
            EXPECT_EQ(src_neighbors[e], copy_neighbors[e]) << "Neighbor index mismatch at vertex " << i << " edge " << e;
        }
    }
}

TEST(DynamicExplorationGraphFromGraph, ToMutableSearchWorks) {
    const uint32_t vertex_count = 50;
    const uint8_t edges_per_vertex = 8;
    const uint32_t dim = 4;

    deglib::distances::FloatSpace space(dim, deglib::distances::Metric::FP32_L2);

    auto feature_bytes = std::make_unique<std::byte[]>(size_t(vertex_count) * dim * sizeof(float));
    float* feature_floats = reinterpret_cast<float*>(feature_bytes.get());
    for (uint32_t i = 0; i < vertex_count; i++) {
        for (uint32_t d = 0; d < dim; d++) {
            feature_floats[i * dim + d] = static_cast<float>(i + d);
        }
    }

    auto source_graph = deglib::create_random_graph(feature_bytes.get(), vertex_count, edges_per_vertex, space, 7);

    // Convert to readonly, then back to mutable
    auto readonly = source_graph.to_readonly();
    auto mutable_graph = readonly.to_mutable();

    // Search on both should return the same results
    std::vector<float> query = {0.0f, 0.0f, 0.0f, 0.0f};
    auto readonly_results = readonly.search(std::span<const float>(query), 5, 0.0f);
    auto mutable_results = mutable_graph.search(std::span<const float>(query), 5, 0.0f);

    ASSERT_EQ(readonly_results.size(), mutable_results.size());

    // Compare results
    for (size_t i = 0; i < readonly_results.size(); ++i) {
        EXPECT_EQ(readonly_results.indices[i], mutable_results.indices[i]);
        EXPECT_NEAR(readonly_results.distances[i], mutable_results.distances[i], 1e-5f);
    }
}

TEST(DynamicExplorationGraphFromGraph, ToMutableWithCustomFeatures) {
    const uint32_t vertex_count = 20;
    const uint8_t edges_per_vertex = 4;
    const uint32_t dim = 4;

    deglib::distances::FloatSpace space(dim, deglib::distances::Metric::FP32_L2);

    auto feature_bytes = std::make_unique<std::byte[]>(size_t(vertex_count) * dim * sizeof(float));
    float* feature_floats = reinterpret_cast<float*>(feature_bytes.get());
    for (uint32_t i = 0; i < vertex_count; i++) {
        for (uint32_t d = 0; d < dim; d++) {
            feature_floats[i * dim + d] = static_cast<float>(i + d);
        }
    }

    auto source_graph = deglib::create_random_graph(feature_bytes.get(), vertex_count, edges_per_vertex, space, 7);

    // Create scaled custom features
    auto custom_feature_bytes = std::make_unique<std::byte[]>(size_t(vertex_count) * dim * sizeof(float));
    float* custom_floats = reinterpret_cast<float*>(custom_feature_bytes.get());
    for (uint32_t i = 0; i < vertex_count; i++) {
        for (uint32_t d = 0; d < dim; d++) {
            custom_floats[i * dim + d] = static_cast<float>(i + d) * 2.0f;
        }
    }

    // Replace features on mutable graph (preserves mutable backend)
    auto mutable_graph = source_graph.with_features(space, custom_feature_bytes.get());

    EXPECT_TRUE(mutable_graph.isMutable());
    EXPECT_EQ(mutable_graph.size(), vertex_count);

    // Verify topology matches
    for (uint32_t i = 0; i < vertex_count; i++) {
        const auto* src_neighbors = source_graph.internal().getNeighborIndices(i);
        const auto* copy_neighbors = mutable_graph.internal().getNeighborIndices(i);
        for (uint8_t e = 0; e < edges_per_vertex; e++) {
            EXPECT_EQ(src_neighbors[e], copy_neighbors[e]) << "Neighbor index mismatch at vertex " << i << " edge " << e;
        }
    }

    // Verify weights are recalculated with custom features
    const auto dist_func = space.get_dist_func();
    const auto dist_func_param = space.get_dist_func_param();
    for (uint32_t i = 0; i < vertex_count; i++) {
        const auto* src_neighbors = source_graph.internal().getNeighborIndices(i);
        const auto* copy_weights = static_cast<const deglib::graph::MutableGraph&>(mutable_graph.internal()).getNeighborWeights(i);
        for (uint8_t e = 0; e < edges_per_vertex; e++) {
            const auto neighbor_idx = src_neighbors[e];
            const auto expected_weight = dist_func(
                custom_feature_bytes.get() + size_t(i) * dim * sizeof(float), custom_feature_bytes.get() + size_t(neighbor_idx) * dim * sizeof(float),
                dist_func_param
            );
            EXPECT_NEAR(copy_weights[e], expected_weight, 1e-4f) << "Weight mismatch at vertex " << i << " edge " << e;
        }
    }
}

TEST(DynamicExplorationGraphFromGraph, ToMutableWithNewMaxSize) {
    const uint32_t vertex_count = 10;
    const uint8_t edges_per_vertex = 4;
    const uint32_t dim = 4;

    deglib::distances::FloatSpace space(dim, deglib::distances::Metric::FP32_L2);

    auto feature_bytes = std::make_unique<std::byte[]>(size_t(vertex_count) * dim * sizeof(float));
    float* feature_floats = reinterpret_cast<float*>(feature_bytes.get());
    for (uint32_t i = 0; i < vertex_count; i++) {
        for (uint32_t d = 0; d < dim; d++) {
            feature_floats[i * dim + d] = static_cast<float>(i + d);
        }
    }

    auto source_graph = deglib::create_random_graph(feature_bytes.get(), vertex_count, edges_per_vertex, space, 7);

    // Convert to mutable with larger capacity using the direct to_mutable(new_max_size) overload
    const uint32_t new_capacity = 50;
    auto mutable_graph = source_graph.to_mutable(new_capacity);

    EXPECT_TRUE(mutable_graph.isMutable());
    EXPECT_EQ(mutable_graph.size(), vertex_count);

    // Should be able to add vertices
    auto new_feature = make_float_bytes(make_vec_4d(100.0f, 0.0f, 0.0f, 0.0f));
    static_cast<deglib::graph::MutableGraph&>(mutable_graph.internal()).addVertex(9999, new_feature.get());
    EXPECT_EQ(mutable_graph.size(), vertex_count + 1);
    EXPECT_TRUE(mutable_graph.hasVertex(9999));
}

// ===========================================================================
//  deglib Top-Level Load Functions
// ===========================================================================

TEST(DeglibLoadFunctions, LoadReadOnlyDynamicAndMutable) {
    const uint32_t vertex_count = 20;
    const uint8_t edges_per_vertex = 4;
    const uint32_t dim = 4;

    deglib::distances::FloatSpace space(dim, deglib::distances::Metric::FP32_L2);

    auto feature_bytes = std::make_unique<std::byte[]>(size_t(vertex_count) * dim * sizeof(float));
    float* feature_floats = reinterpret_cast<float*>(feature_bytes.get());
    for (uint32_t i = 0; i < vertex_count; i++) {
        for (uint32_t d = 0; d < dim; d++) {
            feature_floats[i * dim + d] = static_cast<float>(i + d);
        }
    }

    auto source = deglib::create_random_graph(feature_bytes.get(), vertex_count, edges_per_vertex, space, 42);

    const auto temp_path = std::filesystem::temp_directory_path() / "test_deglib_load_functions.deg";
    source.saveGraph(temp_path.string().c_str());

    // 1. load_readonly_graph
    auto ro_graph = deglib::load_readonly_graph(temp_path.string().c_str());
    EXPECT_EQ(ro_graph.size(), vertex_count);
    EXPECT_FALSE(ro_graph.isMutable());

    // 2. load_dynamic_graph
    auto dyn_graph = deglib::load_dynamic_graph(temp_path.string().c_str(), 16);
    EXPECT_EQ(dyn_graph.size(), vertex_count);
    EXPECT_TRUE(dyn_graph.isMutable());

    // 3. load_mutable_graph
    auto mut_graph = deglib::load_mutable_graph(temp_path.string().c_str(), 50);
    EXPECT_EQ(mut_graph.size(), vertex_count);
    EXPECT_TRUE(mut_graph.isMutable());

    std::filesystem::remove(temp_path);
}

// ===========================================================================
//  DynamicExplorationGraph Batch Functions
// ===========================================================================

TEST(DEGBatchFunctions, SearchBatchFlatBuffer) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    // 2 queries: one at vertex 0 (label 1005), one at vertex 1 (label 9999)
    std::vector<float> queries = {0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
    const size_t count = 2;
    const uint32_t k = 3;

    std::vector<uint32_t> out_indices(count * k, 0);
    std::vector<float> out_distances(count * k, 0.0f);

    deg.search_batch<float>(
        std::span<const float>(queries), count, k, std::span<uint32_t>(out_indices), std::span<float>(out_distances),
        /*eps=*/0.0f, nullptr, 0, /*threads=*/2, /*unsorted=*/false
    );

    // Query 0 closest should be 1005
    EXPECT_EQ(out_indices[0], 1005u);
    EXPECT_NEAR(out_distances[0], 0.0f, 1e-5f);

    // Query 1 closest should be 9999
    EXPECT_EQ(out_indices[k], 9999u);
    EXPECT_NEAR(out_distances[k], 0.0f, 1e-5f);
}

TEST(DEGBatchFunctions, SearchBatchEfFlatAndContainer) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    std::vector<float> queries = {0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
    const size_t count = 2;
    const uint32_t k = 2;
    const uint32_t ef = 10;

    // Container overload
    auto container_res = deg.search_batch_ef<float>(
        std::span<const float>(queries), count, k, ef,
        /*include_entry=*/true, nullptr, 0, /*threads=*/2
    );
    ASSERT_EQ(container_res.size(), count);
    EXPECT_TRUE(container_res.has_distances());
    EXPECT_GT(container_res.graph_distance_count, 0u);
    EXPECT_GT(container_res.graph_hop_count, 0u);
    EXPECT_EQ(container_res.rerank_distance_count, 0u);
    EXPECT_EQ(container_res.get_indices(0)[0], 1005u);
    EXPECT_EQ(container_res.get_indices(1)[0], 9999u);

    // Flat buffer overload
    std::vector<uint32_t> out_indices(count * k, 0);
    std::vector<float> out_distances(count * k, 0.0f);
    deg.search_batch_ef<float>(
        std::span<const float>(queries), count, k, ef, std::span<uint32_t>(out_indices), std::span<float>(out_distances),
        /*include_entry=*/true, nullptr, 0, /*threads=*/2
    );
    EXPECT_EQ(out_indices[0], 1005u);
    EXPECT_EQ(out_indices[k], 9999u);
}

TEST(DEGBatchFunctions, ExploreEfSingle) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    auto res = deg.explore_ef(1005u, 3, /*ef=*/10, 0, /*include_entry=*/true);
    ASSERT_GE(res.size(), 1u);
    EXPECT_EQ(res.indices[0], 1005u);
    EXPECT_NEAR(res.distances[0], 0.0f, 1e-5f);
    EXPECT_GT(res.graph_distance_count, 0u);
    EXPECT_GT(res.graph_hop_count, 0u);
    EXPECT_EQ(res.rerank_distance_count, 0u);
}

TEST(DEGBatchFunctions, ExploreBatchFlatAndContainer) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    std::vector<uint32_t> entry_labels = {1005u, 9999u};
    const uint32_t k = 3;

    // 1. eps exploration with explore_batch
    auto res_eps = deg.explore_batch(
        std::span<const uint32_t>(entry_labels), k,
        /*max_distance_computation_count=*/50, /*eps=*/0.0f,
        /*include_entry=*/true, nullptr, /*threads=*/2, /*return_distances=*/true
    );
    ASSERT_EQ(res_eps.indices.size(), entry_labels.size() * k);
    EXPECT_TRUE(res_eps.has_distances());
    EXPECT_GT(res_eps.graph_distance_count, 0u);
    EXPECT_GT(res_eps.graph_hop_count, 0u);
    EXPECT_EQ(res_eps.rerank_distance_count, 0u);
    EXPECT_EQ(res_eps.get_indices(0)[0], 1005u);
    EXPECT_EQ(res_eps.get_indices(1)[0], 9999u);

    // 2. return_distances=false omits distances while preserving telemetry
    auto res_nodist = deg.explore_batch(
        std::span<const uint32_t>(entry_labels), k,
        /*max_distance_computation_count=*/50, /*eps=*/0.0f,
        /*include_entry=*/true, nullptr, /*threads=*/2, /*return_distances=*/false
    );
    EXPECT_FALSE(res_nodist.has_distances());
    EXPECT_TRUE(res_nodist.distances.empty());
    EXPECT_GT(res_nodist.graph_distance_count, 0u);
    EXPECT_GT(res_nodist.graph_hop_count, 0u);

    // 3. Multi-hop exploration on a larger graph exercises actual distance computations and hops
    const uint32_t vertex_count = 30;
    const uint32_t dim = 4;
    const uint8_t edges = 4;
    std::vector<float> feats(vertex_count * dim);
    for (uint32_t i = 0; i < vertex_count; ++i) {
        feats[i * dim + 0] = static_cast<float>(i);
        feats[i * dim + 1] = static_cast<float>(i % 5);
        feats[i * dim + 2] = static_cast<float>(i % 7);
        feats[i * dim + 3] = 0.0f;
    }
    deglib::distances::FloatSpace fs(dim, deglib::distances::Metric::FP32_L2);
    auto multi_hop_deg = deglib::create_random_graph(std::as_bytes(std::span(feats)).data(), vertex_count, edges, fs, 13);
    auto mh_single = multi_hop_deg.explore_ef(0u, 10, /*ef=*/16, /*max_distance_computation_count=*/0, /*include_entry=*/true);
    EXPECT_GT(mh_single.graph_distance_count, 0u);
    EXPECT_GT(mh_single.graph_hop_count, 1u);
    auto mh_batch = multi_hop_deg.explore_batch(std::vector<uint32_t>{0u, 5u}, 10, /*max_distance_computation_count=*/0, /*eps=*/0.2f);
    EXPECT_GT(mh_batch.graph_distance_count, 0u);
    EXPECT_GT(mh_batch.graph_hop_count, 2u);

    // 2. ef exploration with explore_batch_ef
    std::vector<uint32_t> out_indices_ef(entry_labels.size() * k, 0);
    std::vector<float> out_dists_ef(entry_labels.size() * k, 0.0f);
    deg.explore_batch_ef(
        std::span<const uint32_t>(entry_labels), k, /*ef=*/10, std::span<uint32_t>(out_indices_ef), std::span<float>(out_dists_ef),
        /*max_distance_computation_count=*/50,
        /*include_entry=*/true, nullptr, /*threads=*/2
    );
    EXPECT_EQ(out_indices_ef[0], 1005u);
    EXPECT_EQ(out_indices_ef[k], 9999u);
}

TEST(DEGBatchFunctions, GetNeighborsBatchFlatAndContainer) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    std::vector<uint32_t> labels = {1005u, 9999u};
    const uint8_t edges = deg.getEdgesPerVertex();

    // Container overload
    auto all_neighbors = deg.getNeighbors(std::span<const uint32_t>(labels), /*threads=*/2);
    ASSERT_EQ(all_neighbors.size(), labels.size() * edges);

    std::unordered_set<uint32_t> expected = {1005, 9999, 42, 707};
    std::unordered_set<uint32_t> actual0(all_neighbors.begin(), all_neighbors.begin() + edges);
    EXPECT_EQ(actual0, expected);

    // Flat buffer overload
    std::vector<uint32_t> flat_out(labels.size() * edges, 0);
    deg.getNeighbors(std::span<const uint32_t>(labels), std::span<uint32_t>(flat_out), /*threads=*/2);
    std::unordered_set<uint32_t> actual_flat(flat_out.begin(), flat_out.begin() + edges);
    EXPECT_EQ(actual_flat, expected);
}

// ===========================================================================
//  SearchWorkspace / InternalGraph: initial radius & negative-distance sign handling
// ===========================================================================

namespace {

struct TestNode1D {
    float x;
    std::array<uint32_t, 2> neighbors;
    std::array<float, 2> weights;
};

deglib::graph::SizeBoundedGraph build_1d_test_graph(deglib::distances::Metric metric, std::initializer_list<TestNode1D> nodes) {
    deglib::distances::FloatSpace space(4, metric);
    deglib::graph::SizeBoundedGraph graph(static_cast<uint32_t>(nodes.size()), 2, space);

    uint32_t idx = 0;
    for (const auto& node : nodes) {
        graph.addVertex(idx++, make_float_bytes(make_vec_4d(node.x, 0.0f, 0.0f, 0.0f)).get());
    }
    idx = 0;
    for (const auto& node : nodes) {
        graph.changeEdges(idx++, node.neighbors.data(), node.weights.data());
    }
    return graph;
}

}  // namespace

TEST(SearchRadiusAndSignHandling, SearchManyEntryVerticesSmallKInitializesRadius) {
    auto graph = build_1d_test_graph(
        deglib::distances::Metric::FP32_L2, {
                                                {1.0f, {0, 3}, {0.0f, 1.0f}},
                                                {5.0f, {1, 4}, {0.0f, 25.0f}},
                                                {6.0f, {2, 2}, {0.0f, 0.0f}},
                                                {2.0f, {3, 4}, {0.0f, 4.0f}},
                                                {0.0f, {4, 4}, {0.0f, 0.0f}},
                                            }
    );

    const std::vector<float> query = {0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<uint32_t> entries = {2, 1, 0};

    deglib::graph::SearchWorkspace ws;
    graph.search(ws, std::span<const float>(query), std::span<const uint32_t>(entries), /*k=*/1, /*eps=*/0.0f);

    // Entry seeding caps results to k=1 (keeping vertex 0 with dist=1.0), so neighbor 3 (dist=4.0) is rejected on hop 1
    // and entry vertex 1 (dist=25.0) is never expanded.
    ASSERT_EQ(ws.results.size(), 1u);
    EXPECT_EQ(ws.results.top().getIdentifier(), 0u);
    EXPECT_NEAR(ws.results.top().getDistance(), 1.0f, 1e-5f);
    EXPECT_EQ(ws.graph_hop_count, 1u);
    EXPECT_EQ(ws.graph_distance_count, 4u);
}

TEST(SearchRadiusAndSignHandling, SearchNegativeDistancesWithManyEntriesAndSmallK) {
    // Unnormalized vectors with FP32_InnerProduct produce negative distances (1 - dot(q, x)).
    auto graph = build_1d_test_graph(
        deglib::distances::Metric::FP32_InnerProduct, {
                                                          {3.0f, {0, 3}, {0.0f, 1.0f}},
                                                          {2.5f, {1, 1}, {0.0f, 0.0f}},
                                                          {1.0f, {2, 2}, {0.0f, 0.0f}},
                                                          {2.8f, {3, 4}, {0.0f, 1.0f}},
                                                          {5.0f, {4, 4}, {0.0f, 0.0f}},
                                                      }
    );

    // For query (2,0,0,0): entry 0=-5.0, entry 1=-4.0, entry 2=-1.0, bridge 3=-4.6, target 4=-9.0.
    const std::vector<float> query = {2.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<uint32_t> entries = {2, 1, 0};

    // With eps=0.2 and initial radius=-5.0, exploration_radius must be -5.0 * (1 - 0.2) = -4.0 (allowing bridge -4.6 -> target -9.0).
    deglib::graph::SearchWorkspace ws;
    graph.search(ws, std::span<const float>(query), std::span<const uint32_t>(entries), /*k=*/1, /*eps=*/0.2f);
    ASSERT_EQ(ws.results.size(), 1u);
    EXPECT_EQ(ws.results.top().getIdentifier(), 4u);
    EXPECT_NEAR(ws.results.top().getDistance(), -9.0f, 1e-5f);
    EXPECT_GE(ws.graph_hop_count, 2u);

    // With eps=0.0, exploration_radius is -5.0 so bridge (-4.6 > -5.0) is rejected and search stops at entry 0.
    deglib::graph::SearchWorkspace ws_strict;
    graph.search(ws_strict, std::span<const float>(query), std::span<const uint32_t>(entries), /*k=*/1, /*eps=*/0.0f);
    ASSERT_EQ(ws_strict.results.size(), 1u);
    EXPECT_EQ(ws_strict.results.top().getIdentifier(), 0u);
    EXPECT_NEAR(ws_strict.results.top().getDistance(), -5.0f, 1e-5f);
    EXPECT_EQ(ws_strict.graph_hop_count, 1u);
}

TEST(SearchRadiusAndSignHandling, HasPathManyEntryVerticesSmallKCapsResultsAndRadius) {
    auto graph = build_1d_test_graph(
        deglib::distances::Metric::FP32_L2, {
                                                {1.0f, {0, 0}, {0.0f, 0.0f}},
                                                {10.0f, {1, 2}, {0.0f, 25.0f}},
                                                {5.0f, {2, 3}, {0.0f, 25.0f}},
                                                {0.0f, {3, 3}, {0.0f, 0.0f}},
                                            }
    );

    // For k=1 and eps=0.0, entry 0 (dist=1.0) evicts entry 1 (dist=100.0) so initial radius=1.0 stops before expanding entry 1.
    auto no_path = graph.hasPath({0, 1}, /*to_vertex=*/3, /*eps=*/0.0f, /*k=*/1);
    EXPECT_TRUE(no_path.empty());

    // For k=2 and eps=0.0, both entries stay in results (radius=100.0), so entry 1 expands through 2 to reach 3.
    auto path = graph.hasPath({0, 1}, /*to_vertex=*/3, /*eps=*/0.0f, /*k=*/2);
    ASSERT_EQ(path.size(), 3u);
    EXPECT_EQ(path[0].getIdentifier(), 3u);
    EXPECT_EQ(path[1].getIdentifier(), 2u);
    EXPECT_EQ(path[2].getIdentifier(), 1u);
}

TEST(SearchRadiusAndSignHandling, HasPathNegativeDistancesSignHandling) {
    auto graph = build_1d_test_graph(
        deglib::distances::Metric::FP32_InnerProduct, {
                                                          {3.0f, {0, 2}, {0.0f, 1.0f}},
                                                          {1.0f, {1, 1}, {0.0f, 0.0f}},
                                                          {2.8f, {2, 3}, {0.0f, 1.0f}},
                                                          {2.0f, {3, 3}, {0.0f, 0.0f}},
                                                      }
    );

    // Target 3 is (2,0,0,0): entry 0=-5.0, entry 1=-1.0, bridge 2=-4.6.
    // With k=1 and eps=0.2, radius=-5.0 < 0 sets exploration_radius=-5.0 * (1 - 0.2) = -4.0, allowing bridge 2 (-4.6).
    auto path = graph.hasPath({0, 1}, /*to_vertex=*/3, /*eps=*/0.2f, /*k=*/1);
    ASSERT_EQ(path.size(), 3u);
    EXPECT_EQ(path[0].getIdentifier(), 3u);
    EXPECT_EQ(path[1].getIdentifier(), 2u);
    EXPECT_EQ(path[2].getIdentifier(), 0u);

    // With k=1 and eps=0.0, exploration_radius=-5.0 rejects bridge 2 (-4.6 > -5.0).
    auto strict_path = graph.hasPath({0, 1}, /*to_vertex=*/3, /*eps=*/0.0f, /*k=*/1);
    EXPECT_TRUE(strict_path.empty());
}

TEST(DynamicExplorationGraphTransformTest, SameDataTypeMetricRetagPreservesFeaturesAndUpdatesSpace) {
    auto sbg = deglib::graph::SizeBoundedGraph::create_empty(4, 2, deglib::distances::FloatSpace(2, deglib::distances::Metric::FP32_L2));
    const float v0[2] = {1.0f, 0.0f};
    const float v1[2] = {2.0f, 0.0f};
    const float v2[2] = {0.0f, 1.0f};
    const float v3[2] = {0.5f, 0.5f};
    sbg.addVertex(0, reinterpret_cast<const std::byte*>(v0));
    sbg.addVertex(1, reinterpret_cast<const std::byte*>(v1));
    sbg.addVertex(2, reinterpret_cast<const std::byte*>(v2));
    sbg.addVertex(3, reinterpret_cast<const std::byte*>(v3));
    sbg.changeEdge(0, 0, 1, 1.0f);
    sbg.changeEdge(0, 1, 2, 2.0f);
    sbg.changeEdge(1, 0, 0, 1.0f);
    sbg.changeEdge(1, 1, 3, 2.5f);
    sbg.changeEdge(2, 0, 0, 2.0f);
    sbg.changeEdge(2, 1, 3, 0.5f);
    sbg.changeEdge(3, 0, 1, 2.5f);
    sbg.changeEdge(3, 1, 2, 0.5f);

    deglib::DynamicExplorationGraph base(std::make_unique<deglib::graph::SizeBoundedGraph>(std::move(sbg)));
    const deglib::distances::FloatSpace ip_space(2, deglib::distances::Metric::FP32_InnerProduct);

    auto ro_ip = base.to_readonly().with_metric(ip_space);
    EXPECT_FALSE(ro_ip.isMutable());
    EXPECT_EQ(ro_ip.getFeatureSpace().metric(), deglib::distances::Metric::FP32_InnerProduct);
    EXPECT_EQ(std::memcmp(ro_ip.internal().getFeatureVector(1), v1, sizeof(v1)), 0);

    auto mut_ip = base.with_metric(ip_space, /*num_threads=*/2);
    EXPECT_TRUE(mut_ip.isMutable());
    EXPECT_EQ(mut_ip.getFeatureSpace().metric(), deglib::distances::Metric::FP32_InnerProduct);
    EXPECT_EQ(std::memcmp(mut_ip.internal().getFeatureVector(1), v1, sizeof(v1)), 0);
}

TEST(DynamicExplorationGraphReorderTest, PreservesBackendTopologyWeightsEntryVerticesAndSearch) {
    const uint32_t n = 40;
    const uint32_t dim = 8;
    const uint8_t k = 6;
    deglib::distances::FloatSpace space(dim, deglib::distances::Metric::FP32_L2);

    std::vector<float> feats(size_t(n) * dim);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t d = 0; d < dim; ++d) {
            feats[i * dim + d] = static_cast<float>((i * 7 + d * 3) % 29) * 0.25f;
        }
    }

    auto base_sbg = deglib::create_random_graph(std::as_bytes(std::span(feats)).data(), n, k, space, 17);
    base_sbg.setEntryVertexIndices({0u, 5u, 19u});

    // Reverse + rotate permutation of external labels 0..n-1
    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; ++i) {
        order[i] = (n - 1 - i + 7) % n;
    }
    std::vector<uint32_t> inv_order(n);
    for (uint32_t new_idx = 0; new_idx < n; ++new_idx) {
        inv_order[order[new_idx]] = new_idx;
    }

    auto check_reordered = [&](const deglib::DynamicExplorationGraph& src, bool expect_mutable) {
        auto reordered = src.reorder(order);
        EXPECT_EQ(reordered.isMutable(), expect_mutable);
        EXPECT_EQ(reordered.size(), n);
        EXPECT_EQ(reordered.getExternalLabels(), order);
        EXPECT_EQ(reordered.getPo(), src.getPo());
        EXPECT_EQ(reordered.getPl(), src.getPl());
        EXPECT_EQ(reordered.getNl(), src.getNl());

        // Entry vertices remapped from {0, 5, 19} -> {inv_order[0], inv_order[5], inv_order[19]}
        const std::vector<uint32_t> expected_entries = {inv_order[0], inv_order[5], inv_order[19]};
        EXPECT_EQ(reordered.getEntryVertexIndices(), expected_entries);

        // Internal neighbor lists sorted ascending and topology + weights preserved
        for (uint32_t new_idx = 0; new_idx < n; ++new_idx) {
            const uint32_t label = order[new_idx];
            const uint32_t* nbrs = reordered.internal().getNeighborIndices(new_idx);
            EXPECT_TRUE(std::is_sorted(nbrs, nbrs + k));

            auto src_ext = src.getNeighbors(label);
            auto new_ext = reordered.getNeighbors(label);
            std::sort(src_ext.begin(), src_ext.end());
            std::sort(new_ext.begin(), new_ext.end());
            EXPECT_EQ(new_ext, src_ext);

            if (expect_mutable) {
                const auto& mut_src = static_cast<const deglib::graph::MutableGraph&>(src.internal());
                const auto& mut_new = static_cast<const deglib::graph::MutableGraph&>(reordered.internal());
                const uint32_t old_idx = src.internal().getInternalIndex(label);
                const uint32_t* old_nbrs = mut_src.getNeighborIndices(old_idx);
                const float* old_weights = mut_src.getNeighborWeights(old_idx);
                const float* new_weights = mut_new.getNeighborWeights(new_idx);
                std::unordered_map<uint32_t, float> expected_w;
                for (uint8_t j = 0; j < k; ++j) {
                    expected_w[inv_order[old_nbrs[j]]] = old_weights[j];
                }
                for (uint8_t j = 0; j < k; ++j) {
                    EXPECT_FLOAT_EQ(new_weights[j], expected_w.at(nbrs[j]));
                }
            }
        }

        // Search results match original graph (exact distances, hops, and returned label set)
        std::span<const float> query(feats.data() + size_t(11) * dim, dim);
        auto res_orig = src.search(query, /*k=*/5, /*eps=*/0.1f);
        auto res_reord = reordered.search(query, /*k=*/5, /*eps=*/0.1f);
        EXPECT_EQ(res_reord.distances, res_orig.distances);
        std::vector<uint32_t> orig_sorted = res_orig.indices;
        std::vector<uint32_t> reord_sorted = res_reord.indices;
        std::sort(orig_sorted.begin(), orig_sorted.end());
        std::sort(reord_sorted.begin(), reord_sorted.end());
        EXPECT_EQ(reord_sorted, orig_sorted);
        EXPECT_EQ(res_reord.graph_distance_count, res_orig.graph_distance_count);
        EXPECT_EQ(res_reord.graph_hop_count, res_orig.graph_hop_count);
    };

    check_reordered(base_sbg, /*expect_mutable=*/true);
    check_reordered(base_sbg.to_readonly(), /*expect_mutable=*/false);
    check_reordered(base_sbg.to_dynamic(16), /*expect_mutable=*/true);
}

TEST(DynamicExplorationGraphReorderTest, NonContiguousLabelsAndValidationErrors) {
    auto graph = build_test_graph();
    deglib::DynamicExplorationGraph deg(graph);

    auto orig_labels = deg.getExternalLabels();
    ASSERT_GE(orig_labels.size(), 4u);
    std::vector<uint32_t> order(orig_labels.rbegin(), orig_labels.rend());

    auto reordered = deg.reorder(order);
    EXPECT_EQ(reordered.getExternalLabels(), order);
    // Default entry vertex was internal index 0, which is now at the last internal index
    EXPECT_EQ(reordered.getEntryVertexIndices(), (std::vector<uint32_t>{static_cast<uint32_t>(order.size() - 1)}));

    // Wrong length
    std::vector<uint32_t> too_short(order.begin(), order.begin() + 2);
    EXPECT_THROW(deg.reorder(too_short), std::invalid_argument);
    // Unknown label
    std::vector<uint32_t> bad_label = order;
    bad_label.back() = 123456u;
    EXPECT_THROW(deg.reorder(bad_label), std::invalid_argument);
    // Duplicate label
    std::vector<uint32_t> dup_label = order;
    dup_label.back() = dup_label.front();
    EXPECT_THROW(deg.reorder(dup_label), std::invalid_argument);
}
