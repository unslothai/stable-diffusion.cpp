// Wan reads square brackets and the word BREAK as text, (word:1.2) stays a weight. The other T5 models keep their syntax.
// Exit code 0: passed.
#include "conditioning/conditioner.hpp"

#include <cstdio>

int main() {
    ggml_backend_load_all();
    auto backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    int failed   = 0;
    for (bool wan : {true, false}) {
        T5CLIPEmbedder embedder(backend, {}, wan, 0, wan);
        embedder.t5 = std::make_shared<T5Runner>(backend, String2TensorStorage{}, "", wan);
        struct Piece {
            std::string text;
            float weight;
        };
        struct Case {
            std::string prompt;
            std::vector<Piece> wan, other;
        };
        const std::vector<Case> cases = {
            {"[Camera: pan left] a red fox",
             {{"[Camera: pan left] a red fox", 1.f}},
             {{"Camera: pan left", 1 / 1.1f}, {" a red fox", 1.f}}},
            {"The sign reads COFFEE BREAK in red",
             {{"The sign reads COFFEE BREAK in red", 1.f}},
             {{"The sign reads COFFEE ", 1.f}, {"BREAK", -1.f}, {" in red", 1.f}}},
            {"a (red:1.2) fox [0-2s]",
             {{"a ", 1.f}, {"red", 1.2f}, {" fox [0-2s]", 1.f}},
             {{"a ", 1.f}, {"red", 1.2f}, {" fox ", 1.f}, {"0-2s", 1 / 1.1f}}},
            {"a ([red]) fox",
             {{"a ", 1.f}, {"[red]", 1.1f}, {" fox", 1.f}},
             {{"a red fox", 1.f}}},
            {"a list ] and [ alone",
             {{"a list ] and [ alone", 1.f}},
             {{"a list ] and ", 1.f}, {" alone", 1 / 1.1f}}},
            {"\\[text\\] and \\(text\\)",
             {{"[text] and (text)", 1.f}},
             {{"[text] and (text)", 1.f}}},
            {"a plain prompt, 4k",
             {{"a plain prompt, 4k", 1.f}},
             {{"a plain prompt, 4k", 1.f}}},
        };
        for (size_t i = 0; i < cases.size(); ++i) {
            std::vector<int> want;
            std::vector<float> want_weights;
            for (const auto& piece : wan ? cases[i].wan : cases[i].other) {
                std::vector<int> ids;
                embedder.t5_tokenizer.encode(piece.text, ids);
                want.insert(want.end(), ids.begin(), ids.end());
                want_weights.insert(want_weights.end(), ids.size(), piece.weight);
            }
            auto [ids, weights, mask] = embedder.tokenize(cases[i].prompt);
            // The end token closes every prompt.
            bool good = ids.size() == want.size() + 1;
            for (size_t k = 0; good && k < want.size(); ++k) {
                good = ids[k] == want[k] && std::abs(weights[k] - want_weights[k]) < 1e-6f;
            }
            failed += !good;
            std::printf("RESULT %s prompt %zu %s\n", wan ? "wan" : "other", i + 1, good ? "PASS" : "FAIL");
        }
    }
    std::printf("%d failed\n", failed);
    return failed != 0;
}
