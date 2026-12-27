// White space in a prompt is one space for T5 and UMT5. The numbers come from FLUX.1-schnell/tokenizer_2 and
// Wan2.2-TI2V-5B/tokenizer in Python (Wan's pipeline folds white space before its tokenizer). Exit code 0: passed.
#include "tokenizers/t5_unigram_tokenizer.h"

#include <cstdio>
#include <string>
#include <vector>

int main() {
    struct Case {
        std::string prompt;
        std::vector<int> t5, umt5;
    };
    const std::vector<Case> cases = {
        {"a red fox in snow,\nsoft light",
         {3, 9, 1131, 3, 20400, 16, 2983, 6, 1835, 659, 1},
         {289, 4062, 273, 56209, 301, 45540, 275, 15147, 8403, 1}},
        {"tab\there",
         {3808, 270, 1},
         {13022, 3127, 1}},
        {"one\r\ntwo",
         {80, 192, 1},
         {1249, 2816, 1}},
        {"para one.\n\npara two.",
         {3856, 80, 5, 3856, 192, 5, 1},
         {376, 1249, 274, 376, 2816, 274, 1}},
        {"A  double   spaced\nprompt with\ttabs",
         {71, 1486, 628, 26, 9005, 28, 3808, 7, 1},
         {320, 10343, 10828, 355, 57599, 543, 13022, 281, 1}},
        {"ends with a break\n",
         {5542, 28, 3, 9, 1733, 1},
         {99925, 543, 289, 18527, 1}},
        {"a photo of a cat, 4k",
         {3, 9, 1202, 13, 3, 9, 1712, 6, 314, 157, 1},
         {289, 7821, 329, 289, 6283, 275, 273, 285, 380, 1}},
        {"a fox\xC2\xA0\xE2\x80\xAF\xE3\x80\x80in snow",
         {3, 9, 3, 20400, 16, 2983, 1},
         {289, 273, 56209, 301, 45540, 1}},
        {"one" + std::string(1000000, '\n') + "two",  // no recursion per character
         {80, 192, 1},
         {1249, 2816, 1}},
    };
    int failed = 0;
    for (bool is_umt5 : {false, true}) {
        T5UniGramTokenizer tokenizer(is_umt5);
        for (size_t i = 0; i < cases.size(); ++i) {
            std::vector<int> tokens;
            tokenizer.tokenize(cases[i].prompt, tokens, nullptr, true);
            const bool ok = tokens == (is_umt5 ? cases[i].umt5 : cases[i].t5);
            failed += !ok;
            std::printf("RESULT %s prompt %zu %s\n", is_umt5 ? "umt5" : "t5", i + 1, ok ? "PASS" : "FAIL");
        }
    }
    std::printf("%d failed\n", failed);
    return failed != 0;
}
