#ifndef __SD_TOKENIZERS_QWEN2_TOKENIZER_H__
#define __SD_TOKENIZERS_QWEN2_TOKENIZER_H__

#include <string>
#include <vector>

#include "bpe_tokenizer.h"

class Qwen2Tokenizer : public BPETokenizer {
protected:
    void load_from_merges(const std::string& merges_utf8_str);
    Qwen2Tokenizer(const std::string& merges_utf8_str,
                   const std::vector<std::string>& special_tokens_override);

public:
    explicit Qwen2Tokenizer(const std::string& merges_utf8_str = "");
};

// Qwen's tokenizer with the seven tokens that MiniMax-H3 adds: spoken lines are written as <d>[English] ...</d>.
class MiniMaxH3Tokenizer : public Qwen2Tokenizer {
public:
    explicit MiniMaxH3Tokenizer(const std::string& merges_utf8_str = "");
};

#endif  // __SD_TOKENIZERS_QWEN2_TOKENIZER_H__
