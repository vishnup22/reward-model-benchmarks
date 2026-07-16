#include "tokenization/wordpiece_tokenizer.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace rlhfast {

namespace {

// minimal UTF-8 <-> codepoint helpers

std::vector<uint32_t> Utf8Decode(const std::string& text) {
    std::vector<uint32_t> codepoints;
    codepoints.reserve(text.size());
    std::size_t i = 0;
    while (i < text.size()) {
        const unsigned char byte0 = static_cast<unsigned char>(text[i]);
        uint32_t cp = 0;
        std::size_t extra = 0;
        if ((byte0 & 0x80U) == 0x00U) {
            cp = byte0;
            extra = 0;
        } else if ((byte0 & 0xE0U) == 0xC0U) {
            cp = byte0 & 0x1FU;
            extra = 1;
        } else if ((byte0 & 0xF0U) == 0xE0U) {
            cp = byte0 & 0x0FU;
            extra = 2;
        } else if ((byte0 & 0xF8U) == 0xF0U) {
            cp = byte0 & 0x07U;
            extra = 3;
        } else {
            // invalid leading byte; skip it as a single opaque codepoint
            codepoints.push_back(byte0);
            ++i;
            continue;
        }
        if (i + extra >= text.size()) {
            codepoints.push_back(byte0);
            ++i;
            continue;
        }
        bool valid = true;
        uint32_t value = cp;
        for (std::size_t k = 1; k <= extra; ++k) {
            const unsigned char cont = static_cast<unsigned char>(text[i + k]);
            if ((cont & 0xC0U) != 0x80U) {
                valid = false;
                break;
            }
            value = (value << 6U) | (cont & 0x3FU);
        }
        if (!valid) {
            codepoints.push_back(byte0);
            ++i;
            continue;
        }
        codepoints.push_back(value);
        i += extra + 1;
    }
    return codepoints;
}

std::string Utf8Encode(const std::vector<uint32_t>& codepoints, std::size_t start, std::size_t end) {
    std::string out;
    for (std::size_t i = start; i < end; ++i) {
        const uint32_t cp = codepoints[i];
        if (cp <= 0x7FU) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFU) {
            out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else if (cp <= 0xFFFFU) {
            out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else {
            out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
    }
    return out;
}

// character classification (see wordpiece_tokenizer.h for documented scope)

bool IsWhitespace(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r') {
        return true;
    }
    // common Unicode space separators beyond ASCII; not an exhaustive Zs category check.
    return cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

bool IsControl(uint32_t cp) {
    if (cp == '\t' || cp == '\n' || cp == '\r') {
        return false;
    }
    return cp < 0x20 || (cp >= 0x7F && cp <= 0x9F);
}

bool IsPunctuation(uint32_t cp) {
    // exact ASCII punctuation ranges BERT's BasicTokenizer uses.
    if ((cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96) || (cp >= 123 && cp <= 126)) {
        return true;
    }
    // common non-ASCII punctuation seen in web-scraped chat text (smart quotes, dashes,
    // ellipsis, bullet) -- not an exhaustive Unicode "P*" category check.
    switch (cp) {
        case 0x2013:  // en dash
        case 0x2014:  // em dash
        case 0x2018:  // left single quote
        case 0x2019:  // right single quote
        case 0x201C:  // left double quote
        case 0x201D:  // right double quote
        case 0x2022:  // bullet
        case 0x2026:  // ellipsis
            return true;
        default:
            return false;
    }
}

// Maps a lowercase-and-accent-stripped ASCII letter for common Latin-1 Supplement /
// Latin Extended-A accented characters. Returns 0 if cp isn't in this table (caller
// falls back to leaving cp unchanged). Documented scope limitation, not full Unicode
// NFD decomposition -- see wordpiece_tokenizer.h.
uint32_t StripAccentAscii(uint32_t cp) {
    switch (cp) {
        case 0x00C0: case 0x00C1: case 0x00C2: case 0x00C3: case 0x00C4: case 0x00C5:
        case 0x00E0: case 0x00E1: case 0x00E2: case 0x00E3: case 0x00E4: case 0x00E5:
            return 'a';
        case 0x00C7: case 0x00E7:
            return 'c';
        case 0x00C8: case 0x00C9: case 0x00CA: case 0x00CB:
        case 0x00E8: case 0x00E9: case 0x00EA: case 0x00EB:
            return 'e';
        case 0x00CC: case 0x00CD: case 0x00CE: case 0x00CF:
        case 0x00EC: case 0x00ED: case 0x00EE: case 0x00EF:
            return 'i';
        case 0x00D1: case 0x00F1:
            return 'n';
        case 0x00D2: case 0x00D3: case 0x00D4: case 0x00D5: case 0x00D6: case 0x00D8:
        case 0x00F2: case 0x00F3: case 0x00F4: case 0x00F5: case 0x00F6: case 0x00F8:
            return 'o';
        case 0x00D9: case 0x00DA: case 0x00DB: case 0x00DC:
        case 0x00F9: case 0x00FA: case 0x00FB: case 0x00FC:
            return 'u';
        case 0x00DD: case 0x00FD: case 0x00FF:
            return 'y';
        default:
            return 0;
    }
}

uint32_t LowerAscii(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') {
        return cp - 'A' + 'a';
    }
    return cp;
}

std::vector<std::string> BasicTokenize(const std::string& text, bool do_lower_case) {
    const auto raw = Utf8Decode(text);

    // 1. clean: drop nulls/control chars (keep \t\n\r as whitespace), normalize
    //    whitespace runs to single spaces.
    std::vector<uint32_t> cleaned;
    cleaned.reserve(raw.size());
    for (uint32_t cp : raw) {
        if (cp == 0 || cp == 0xFFFD || IsControl(cp)) {
            continue;
        }
        cleaned.push_back(IsWhitespace(cp) ? static_cast<uint32_t>(' ') : cp);
    }

    // 2. whitespace-split into words.
    std::vector<std::vector<uint32_t>> words;
    std::vector<uint32_t> current;
    for (uint32_t cp : cleaned) {
        if (cp == ' ') {
            if (!current.empty()) {
                words.push_back(std::move(current));
                current.clear();
            }
        } else {
            current.push_back(cp);
        }
    }
    if (!current.empty()) {
        words.push_back(std::move(current));
    }

    // 3. per word: optionally lowercase + strip accents, then split on punctuation
    //    (each punctuation codepoint becomes its own token).
    std::vector<std::string> tokens;
    for (auto& word : words) {
        if (do_lower_case) {
            for (auto& cp : word) {
                cp = LowerAscii(cp);
                const uint32_t stripped = StripAccentAscii(cp);
                if (stripped != 0) {
                    cp = stripped;
                }
            }
        }

        std::vector<uint32_t> piece;
        for (uint32_t cp : word) {
            if (IsPunctuation(cp)) {
                if (!piece.empty()) {
                    tokens.push_back(Utf8Encode(piece, 0, piece.size()));
                    piece.clear();
                }
                tokens.push_back(Utf8Encode({cp}, 0, 1));
            } else {
                piece.push_back(cp);
            }
        }
        if (!piece.empty()) {
            tokens.push_back(Utf8Encode(piece, 0, piece.size()));
        }
    }
    return tokens;
}

}  // namespace

struct WordPieceTokenizer::Impl {
    std::unordered_map<std::string, int32_t> vocab;

    explicit Impl(const std::string& vocab_path) {
        std::ifstream file(vocab_path, std::ios::binary);
        if (!file) {
            throw std::runtime_error("WordPieceTokenizer failed to open vocab file: " + vocab_path);
        }
        std::string line;
        int32_t id = 0;
        while (std::getline(file, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            vocab.emplace(line, id);
            ++id;
        }
        if (vocab.empty()) {
            throw std::runtime_error("WordPieceTokenizer: vocab file is empty: " + vocab_path);
        }
    }

    // greedy longest-match-first WordPiece splitting of a single basic-tokenized word.
    void WordPieceSplit(const std::string& word, int32_t unk_id, std::size_t max_input_chars_per_word,
                        std::vector<int32_t>* out_ids) const {
        const auto chars = Utf8Decode(word);
        if (chars.size() > max_input_chars_per_word) {
            out_ids->push_back(unk_id);
            return;
        }

        std::vector<int32_t> sub_ids;
        std::size_t start = 0;
        bool is_bad = false;
        while (start < chars.size()) {
            std::size_t end = chars.size();
            int32_t matched_id = -1;
            while (start < end) {
                std::string substr = Utf8Encode(chars, start, end);
                if (start > 0) {
                    substr = "##" + substr;
                }
                const auto it = vocab.find(substr);
                if (it != vocab.end()) {
                    matched_id = it->second;
                    break;
                }
                --end;
            }
            if (matched_id < 0) {
                is_bad = true;
                break;
            }
            sub_ids.push_back(matched_id);
            start = end;
        }

        if (is_bad) {
            out_ids->push_back(unk_id);
        } else {
            out_ids->insert(out_ids->end(), sub_ids.begin(), sub_ids.end());
        }
    }
};

WordPieceTokenizer::WordPieceTokenizer(WordPieceTokenizerConfig config) : config_(std::move(config)) {
    if (config_.vocab_path.empty()) {
        throw std::invalid_argument("WordPieceTokenizer requires a non-empty vocab_path");
    }
    impl_ = std::make_unique<Impl>(config_.vocab_path);
}

WordPieceTokenizer::~WordPieceTokenizer() = default;

TokenizedInput WordPieceTokenizer::Tokenize(const RewardRequest& request) const {
    auto encode_segment = [&](const std::string& text, std::vector<int32_t>* out_ids) {
        for (const auto& basic_token : BasicTokenize(text, config_.do_lower_case)) {
            impl_->WordPieceSplit(basic_token, config_.unk_id, config_.max_input_chars_per_word, out_ids);
        }
    };

    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> response_ids;
    encode_segment(request.prompt, &prompt_ids);
    encode_segment(request.response, &response_ids);

    // pair encoding needs 3 special tokens: [CLS] ... [SEP] ... [SEP].
    constexpr std::size_t kNumSpecialTokens = 3;
    if (config_.max_length > 0) {
        while (prompt_ids.size() + response_ids.size() + kNumSpecialTokens > config_.max_length) {
            if (prompt_ids.size() > response_ids.size()) {
                prompt_ids.pop_back();
            } else if (!response_ids.empty()) {
                response_ids.pop_back();
            } else {
                break;  // both empty, nothing left to trim
            }
        }
    }

    TokenizedInput input;
    input.input_ids.reserve(prompt_ids.size() + response_ids.size() + 3);
    input.input_ids.push_back(config_.cls_id);
    for (int32_t id : prompt_ids) {
        input.input_ids.push_back(id);
    }
    input.input_ids.push_back(config_.sep_id);
    const std::size_t segment_a_len = input.input_ids.size();
    for (int32_t id : response_ids) {
        input.input_ids.push_back(id);
    }
    input.input_ids.push_back(config_.sep_id);

    input.attention_mask.assign(input.input_ids.size(), 1);
    input.token_type_ids.assign(input.input_ids.size(), 0);
    std::fill(input.token_type_ids.begin() + static_cast<long>(segment_a_len), input.token_type_ids.end(), 1);
    input.input_ids_i64.assign(input.input_ids.begin(), input.input_ids.end());
    input.attention_mask_i64.assign(input.attention_mask.begin(), input.attention_mask.end());
    input.token_type_ids_i64.assign(input.token_type_ids.begin(), input.token_type_ids.end());
    return input;
}

}  // namespace rlhfast
