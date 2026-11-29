#include <deglib/builder.h>
#include <deglib/deglib.h>
#include <deglib/graph.h>
#include <deglib/transformation.h>
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

using namespace deglib;
using namespace deglib::transformation;

TEST(GraphSerializationTest, BuildWithPipelineSaveAndLoadSearch) {
    const uint32_t dim = 32;
    const uint32_t count = 50;
    const uint8_t edges_per_vertex = 4;
    std::mt19937 rnd(42);

    // 1. Zufällige Float-Vektoren erzeugen
    std::vector<float> data(count * dim);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (auto& v : data) v = dist(rnd);

    // 2. Quantizer trainieren (z. B. Scalar UINT8)
    auto squ8 = std::make_shared<ScalarQuantizerUint8>(dim);
    squ8->fit(std::span<const float>(data));

    std::vector<std::shared_ptr<FeatureTransformation>> transformations = {squ8};

    // 3. Float-Daten durch die Ingestion-Pipeline transformieren
    const size_t out_bytes = get_output_byte_size(transformations);
    std::vector<std::byte> quantized_data(count * out_bytes);
    apply_on_database(transformations, std::span<const float>(data), std::span<std::byte>(quantized_data));

    // 4. Graph deterministisch und wohlgeformt mit create_random_graph erstellen
    const auto feature_space = deglib::distances::FloatSpace(dim, deglib::distances::Metric::Uint8_L2);
    auto deg = deglib::create_random_graph(quantized_data.data(), count, edges_per_vertex, feature_space, 42, transformations);

    EXPECT_TRUE(deg.hasTransformations());
    EXPECT_EQ(get_output_byte_size(deg.getTransformations()), dim * sizeof(int8_t));
    EXPECT_EQ(deg.size(), count);

    // 5. Query-Suche vor dem Speichern durchführen
    std::span<const float> q0(data.data(), dim);
    auto res_before = deg.search(q0, 5, 0.1f);
    EXPECT_FALSE(res_before.empty());

    std::vector<float> batch_queries(data.begin(), data.begin() + 3 * dim);
    auto batch_results_before = deg.search_batch(std::span<const float>(batch_queries), 3, 5, 0.1f);
    EXPECT_EQ(batch_results_before.size(), 3u);

    // 6. Graph in Datei speichern (.deg v2 Container)
    const std::string test_file = "test_graph_container_pipeline.deg";
    deg.saveGraph(test_file);
    EXPECT_TRUE(std::filesystem::exists(test_file));

    // InternalGraph (ReadOnlyGraph) kann die Datei direkt laden, ignoriert den DEGX-Trailer
    auto ro_graph = deglib::graph::ReadOnlyGraph::loadGraph(test_file.c_str());
    EXPECT_EQ(ro_graph.size(), count);

    // 7. Graph aus Container-Datei neu laden
    auto deg_loaded = DynamicExplorationGraph::load_readonly(test_file);
    EXPECT_EQ(deg_loaded.size(), count);
    EXPECT_TRUE(deg_loaded.hasTransformations());
    EXPECT_EQ(deg_loaded.getInputDim(), dim);
    EXPECT_EQ(get_output_byte_size(deg_loaded.getTransformations()), dim * sizeof(int8_t));

    // 8. Suche nach dem Laden: Ergebnisse müssen exakt mit vor dem Speichern übereinstimmen
    auto res_after = deg_loaded.search(q0, 5, 0.1f);
    EXPECT_EQ(res_before.size(), res_after.size());

    // Ergebnisse sind bereits aufsteigend sortiert
    for (size_t i = 0; i < res_before.size(); ++i) {
        EXPECT_EQ(res_before.indices[i], res_after.indices[i]);
        EXPECT_FLOAT_EQ(res_before.distances[i], res_after.distances[i]);
    }

    // 9. Batch-Suche nach dem Laden vergleichen
    auto batch_results_after = deg_loaded.search_batch(std::span<const float>(batch_queries), 3, 5, 0.1f);
    EXPECT_EQ(batch_results_after.size(), 3u);
    for (size_t q = 0; q < 3; ++q) {
        auto q_before_idx = batch_results_before.get_indices(q);
        auto q_after_idx = batch_results_after.get_indices(q);
        auto q_before_dist = batch_results_before.get_distances(q);
        auto q_after_dist = batch_results_after.get_distances(q);
        EXPECT_EQ(q_before_idx.size(), q_after_idx.size());
        for (size_t i = 0; i < q_before_idx.size(); ++i) {
            EXPECT_EQ(q_before_idx[i], q_after_idx[i]);
            if (q_before_idx[i] != UINT32_MAX) {
                EXPECT_FLOAT_EQ(q_before_dist[i], q_after_dist[i]);
            }
        }
    }

    // Cleanup
    std::filesystem::remove(test_file);
}

TEST(GraphSerializationTest, BuildWithEvpPipelineSaveAndLoad) {
    const uint32_t dim = 64;
    const uint32_t count = 30;
    const uint8_t edges_per_vertex = 4;
    const uint32_t non_zeros = 16;
    std::mt19937 rnd(123);

    std::vector<float> data(count * dim);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : data) v = dist(rnd);

    auto evp = std::make_shared<EvpQuantizer>(dim, non_zeros);
    evp->fit(std::span<const float>(data));

    std::vector<std::shared_ptr<FeatureTransformation>> transformations = {evp};

    const size_t out_bytes = get_output_byte_size(transformations);
    std::vector<std::byte> quantized_data(count * out_bytes);
    apply_on_database(transformations, std::span<const float>(data), std::span<std::byte>(quantized_data));

    const auto feature_space = deglib::distances::FloatSpace(dim, deglib::distances::Metric::EVP_InnerProduct);
    auto deg = deglib::create_random_graph(quantized_data.data(), count, edges_per_vertex, feature_space, 123, transformations);
    EXPECT_EQ(deg.size(), count);

    std::span<const float> q0(data.data(), dim);
    auto res_before = deg.search(q0, 3, 0.1f);
    EXPECT_FALSE(res_before.empty());

    const std::string test_file = "test_graph_evp_container.deg";
    deg.saveGraph(test_file);
    EXPECT_TRUE(std::filesystem::exists(test_file));
    auto ro_graph = deglib::graph::ReadOnlyGraph::loadGraph(test_file.c_str());
    EXPECT_EQ(ro_graph.size(), count);

    auto deg_loaded = DynamicExplorationGraph::load_readonly(test_file);
    EXPECT_TRUE(deg_loaded.hasTransformations());
    EXPECT_EQ(get_output_byte_size(deg_loaded.getTransformations()), 2 * (dim / 8));

    auto res_after = deg_loaded.search(q0, 3, 0.1f);
    EXPECT_EQ(res_before.size(), res_after.size());

    for (size_t i = 0; i < res_before.size(); ++i) {
        EXPECT_EQ(res_before.indices[i], res_after.indices[i]);
        EXPECT_FLOAT_EQ(res_before.distances[i], res_after.distances[i]);
    }

    std::filesystem::remove(test_file);
}
