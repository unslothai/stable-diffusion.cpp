// MiniMax-H3 marks spoken lines as <d>[English] ...</d>, one token per mark. The expected ids are transformers' with the
// model's own tokenizer files. No model file, no GPU.
#include <cstdio>
#include <memory>
#include <string>
#include <vector>
#include "conditioning/conditioner.hpp"

static int check(const char* name, SDVersion version, const std::string& prompt, const std::vector<int>& want) {
    LLMEmbedder embedder(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), {}, version, "", false, nullptr, TokenizerConfig{});
    const auto got = std::get<0>(embedder.tokenize(prompt, {0, 0}));
    printf("RESULT %s %s\n  got ", name, got == want ? "PASS" : "FAIL");
    for (int id : got) {
        printf(" %d", id);
    }
    printf("\n");
    return got != want;
}

int main(int argc, char** argv) {
    if (argc > 1) {
        ggml_backend_load_all_from_path(argv[1]);
    } else {
        ggml_backend_load_all();
    }
    const std::string line = "The courier (S1) says softly: <d>[English] The gate is open.</d>";
    const std::vector<int> marked{785, 74517, 320, 50, 16, 8, 2727, 56050, 25, 220, 151669, 58, 22574, 60, 576, 18126, 374, 1787, 13, 151670};
    int failures = 0;
    failures += check("spoken line", VERSION_MINIMAX_H3, line, marked);
    failures += check("spoken line, image model", VERSION_MINIMAX_H3_IMAGE, line, marked);
    failures += check("no space before the mark", VERSION_MINIMAX_H3, "a<d>b</d> c", {64, 151669, 65, 151670, 272});
    failures += check("other marks", VERSION_MINIMAX_H3, "<|cutoff|><|lyrics_start|><|lyrics_end|><|caption_start|><|caption_end|>", {151671, 151672, 151673, 151674, 151675});
    // Other models keep reading the same characters as plain text.
    failures += check("another model", VERSION_Z_IMAGE, "a<d>b</d> c", {64, 90707, 51407, 522, 67, 29, 272});
    return failures != 0;
}
