#include "llama-vocab-api.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <cctype>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using std::int32_t;
using std::uint32_t;
using std::uint64_t;

static constexpr char GGUF_MAGIC[4] = {'G', 'G', 'U', 'F'};

enum gguf_type {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
};

struct token_entry {
    std::string text;
    float score = 0.0f;
    llama_token_attr attr = LLAMA_TOKEN_ATTR_NORMAL;
};

struct vocab_data {
    std::string model;
    std::string pre_tokenizer;
    std::string type_name;
    std::vector<token_entry> tokens;
    std::array<llama_token, LLAMA_VOCAB_SPECIAL_COUNT> special_tokens;
    std::array<bool, LLAMA_VOCAB_FLAG_COUNT> flags;
    bool has_tokenizer = false;
    std::string last_error;

    vocab_data() {
        special_tokens.fill(LLAMA_TOKEN_NULL);
        flags.fill(false);
    }
};

class gguf_reader {
public:
    bool open(const char * path) {
        file.open(path, std::ios::binary);
        return file.is_open();
    }

    bool ok() const {
        return file.good();
    }

    template<typename T>
    bool read_le(T & out) {
        file.read(reinterpret_cast<char*>(&out), sizeof(T));
        return file.good();
    }

    bool read_string(std::string & out) {
        uint64_t len = 0;
        if (!read_le(len)) {
            return false;
        }
        if (len > (1ull << 31)) {
            return false;
        }
        out.resize(static_cast<size_t>(len));
        if (len > 0) {
            file.read(out.data(), static_cast<std::streamsize>(len));
        }
        return file.good();
    }

    bool skip(size_t n) {
        file.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        return file.good();
    }

    std::ifstream file;
};

static size_t gguf_type_size(uint32_t type) {
    switch (type) {
        case GGUF_TYPE_UINT8:   return 1;
        case GGUF_TYPE_INT8:    return 1;
        case GGUF_TYPE_UINT16:  return 2;
        case GGUF_TYPE_INT16:   return 2;
        case GGUF_TYPE_UINT32:  return 4;
        case GGUF_TYPE_INT32:   return 4;
        case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_BOOL:    return 1;
        case GGUF_TYPE_UINT64:  return 8;
        case GGUF_TYPE_INT64:   return 8;
        case GGUF_TYPE_FLOAT64: return 8;
        default:                return 0;
    }
}

static llama_token_attr convert_attr(int value) {
    switch (value) {
        case LLAMA_TOKEN_TYPE_UNKNOWN:      return LLAMA_TOKEN_ATTR_UNKNOWN;
        case LLAMA_TOKEN_TYPE_UNUSED:       return LLAMA_TOKEN_ATTR_UNUSED;
        case LLAMA_TOKEN_TYPE_CONTROL:      return LLAMA_TOKEN_ATTR_CONTROL;
        case LLAMA_TOKEN_TYPE_USER_DEFINED: return LLAMA_TOKEN_ATTR_USER_DEFINED;
        case LLAMA_TOKEN_TYPE_BYTE:         return LLAMA_TOKEN_ATTR_BYTE;
        default:                            return LLAMA_TOKEN_ATTR_NORMAL;
    }
}

static std::string describe_type(const std::string & model) {
    if (model == "llama") {
        return "SPM";
    }
    if (model == "gpt2" || model == "rwkv") {
        return "BPE";
    }
    if (model.empty()) {
        return "unknown";
    }
    return model;
}

static void set_error(vocab_data & data, const std::string & msg) {
    data.last_error = msg;
}

static bool load_from_json(vocab_data & data, const char * path) {
    std::ifstream in(path);
    if (!in) {
        set_error(data, std::string("failed to open json '") + path + "'");
        return false;
    }

    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (content.empty()) {
        set_error(data, "empty json file");
        return false;
    }

    // very small hand-written parser: expect { "token": id, ... }
    std::unordered_map<std::string, uint32_t> mapping;
    size_t pos = 0;
    auto skip_ws = [&]() {
        while (pos < content.size() && isspace(static_cast<unsigned char>(content[pos]))) {
            ++pos;
        }
    };

    skip_ws();
    if (pos >= content.size() || content[pos] != '{') {
        set_error(data, "invalid json format");
        return false;
    }
    ++pos;

    while (true) {
        skip_ws();
        if (pos < content.size() && content[pos] == '}') {
            ++pos;
            break;
        }
        if (pos >= content.size() || content[pos] != '"') {
            set_error(data, "invalid json key");
            return false;
        }
        ++pos;
        size_t start = pos;
        while (pos < content.size() && content[pos] != '"') {
            if (content[pos] == '\\' && pos + 1 < content.size()) {
                pos += 2;
            } else {
                ++pos;
            }
        }
        if (pos >= content.size()) {
            set_error(data, "unterminated json string");
            return false;
        }
        std::string key = content.substr(start, pos - start);
        ++pos;
        skip_ws();
        if (pos >= content.size() || content[pos] != ':') {
            set_error(data, "expected ':' after key");
            return false;
        }
        ++pos;
        skip_ws();
        size_t num_start = pos;
        while (pos < content.size() && (isdigit(static_cast<unsigned char>(content[pos])) || content[pos] == '-')) {
            ++pos;
        }
        if (num_start == pos) {
            set_error(data, "expected integer value");
            return false;
        }
        uint32_t value = static_cast<uint32_t>(std::stoul(content.substr(num_start, pos - num_start)));
        mapping[key] = value;
        skip_ws();
        if (pos < content.size() && content[pos] == ',') {
            ++pos;
            continue;
        } else if (pos < content.size() && content[pos] == '}') {
            ++pos;
            break;
        } else if (pos >= content.size()) {
            set_error(data, "unexpected end of json");
            return false;
        }
    }

    if (mapping.empty()) {
        set_error(data, "json vocabulary is empty");
        return false;
    }

    size_t max_id = 0;
    for (const auto & kv : mapping) {
        max_id = std::max(max_id, static_cast<size_t>(kv.second));
    }

    data.tokens.clear();
    data.tokens.resize(max_id + 1);

    for (const auto & kv : mapping) {
        if (kv.second >= data.tokens.size()) {
            continue;
        }
        data.tokens[kv.second].text = kv.first;
    }

    data.model.clear();
    data.pre_tokenizer.clear();
    data.type_name = "json";
    data.has_tokenizer = false;

    if (data.special_tokens[LLAMA_VOCAB_SPECIAL_LINEFEED] == LLAMA_TOKEN_NULL) {
        auto it = mapping.find("\n");
        if (it != mapping.end()) {
            data.special_tokens[LLAMA_VOCAB_SPECIAL_LINEFEED] = static_cast<llama_token>(it->second);
        }
    }

    return true;
}

static bool load_from_gguf(vocab_data & data, const char * path) {
    gguf_reader reader;
    if (!reader.open(path)) {
        set_error(data, std::string("failed to open gguf '") + path + "'");
        return false;
    }

    char magic[4];
    reader.file.read(magic, 4);
    if (!reader.file || std::memcmp(magic, GGUF_MAGIC, 4) != 0) {
        set_error(data, "invalid gguf magic");
        return false;
    }

    uint32_t version = 0;
    if (!reader.read_le(version)) {
        set_error(data, "failed to read gguf version");
        return false;
    }
    if (version < 2) {
        set_error(data, "unsupported gguf version");
        return false;
    }

    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    if (!reader.read_le(tensor_count) || !reader.read_le(kv_count)) {
        set_error(data, "failed to read gguf header");
        return false;
    }

    std::vector<std::string> tokens;
    std::vector<float> scores;
    std::vector<int32_t> token_types;

    auto skip_array_payload = [&](uint32_t subtype, uint64_t count) {
        if (subtype == GGUF_TYPE_STRING) {
            for (uint64_t i = 0; i < count; ++i) {
                std::string tmp;
                if (!reader.read_string(tmp)) {
                    return false;
                }
            }
            return true;
        }
        size_t elem = gguf_type_size(subtype);
        if (elem == 0) {
            return false;
        }
        return reader.skip(static_cast<size_t>(elem * count));
    };

    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        if (!reader.read_string(key)) {
            set_error(data, "failed to read gguf key");
            return false;
        }

        uint32_t value_type = 0;
        if (!reader.read_le(value_type)) {
            set_error(data, "failed to read gguf value type");
            return false;
        }

        if (value_type == GGUF_TYPE_ARRAY) {
            uint32_t subtype = 0;
            uint64_t count = 0;
            if (!reader.read_le(subtype) || !reader.read_le(count)) {
                set_error(data, "failed to read gguf array header");
                return false;
            }

            if (key == "tokenizer.ggml.tokens" && subtype == GGUF_TYPE_STRING) {
                tokens.clear();
                tokens.reserve(static_cast<size_t>(count));
                for (uint64_t j = 0; j < count; ++j) {
                    std::string tok;
                    if (!reader.read_string(tok)) {
                        set_error(data, "failed to read token text");
                        return false;
                    }
                    tokens.push_back(std::move(tok));
                }
            } else if (key == "tokenizer.ggml.scores" && subtype == GGUF_TYPE_FLOAT32) {
                scores.resize(static_cast<size_t>(count));
                for (uint64_t j = 0; j < count; ++j) {
                    if (!reader.read_le(scores[j])) {
                        set_error(data, "failed to read token score");
                        return false;
                    }
                }
            } else if (key == "tokenizer.ggml.token_type" && (subtype == GGUF_TYPE_INT32 || subtype == GGUF_TYPE_UINT32)) {
                token_types.resize(static_cast<size_t>(count));
                for (uint64_t j = 0; j < count; ++j) {
                    int32_t val = 0;
                    if (!reader.read_le(val)) {
                        set_error(data, "failed to read token type");
                        return false;
                    }
                    token_types[j] = val;
                }
            } else {
                if (!skip_array_payload(subtype, count)) {
                    set_error(data, "failed to skip gguf array payload");
                    return false;
                }
            }
        } else if (value_type == GGUF_TYPE_STRING) {
            std::string value;
            if (!reader.read_string(value)) {
                set_error(data, "failed to read gguf string value");
                return false;
            }
            if (key == "tokenizer.ggml.model") {
                data.model = std::move(value);
            } else if (key == "tokenizer.ggml.pre") {
                data.pre_tokenizer = std::move(value);
            }
        } else if (value_type == GGUF_TYPE_UINT32) {
            uint32_t value = 0;
            if (!reader.read_le(value)) {
                set_error(data, "failed to read gguf uint32");
                return false;
            }
            if (key == "tokenizer.ggml.bos_token_id") {
                data.special_tokens[LLAMA_VOCAB_SPECIAL_BOS] = static_cast<llama_token>(value);
            } else if (key == "tokenizer.ggml.eos_token_id") {
                data.special_tokens[LLAMA_VOCAB_SPECIAL_EOS] = static_cast<llama_token>(value);
            } else if (key == "tokenizer.ggml.eot_token_id") {
                data.special_tokens[LLAMA_VOCAB_SPECIAL_EOT] = static_cast<llama_token>(value);
            } else if (key == "tokenizer.ggml.eom_token_id") {
                data.special_tokens[LLAMA_VOCAB_SPECIAL_EOM] = static_cast<llama_token>(value);
            } else if (key == "tokenizer.ggml.unknown_token_id") {
                data.special_tokens[LLAMA_VOCAB_SPECIAL_UNK] = static_cast<llama_token>(value);
            } else if (key == "tokenizer.ggml.seperator_token_id") {
                data.special_tokens[LLAMA_VOCAB_SPECIAL_SEP] = static_cast<llama_token>(value);
            } else if (key == "tokenizer.ggml.padding_token_id") {
                data.special_tokens[LLAMA_VOCAB_SPECIAL_PAD] = static_cast<llama_token>(value);
            } else if (key == "tokenizer.ggml.mask_token_id") {
                data.special_tokens[LLAMA_VOCAB_SPECIAL_MASK] = static_cast<llama_token>(value);
            } else if (key == "tokenizer.ggml.fim_pre_token_id") {
                data.special_tokens[LLAMA_VOCAB_SPECIAL_FIM_PRE] = static_cast<llama_token>(value);
            } else if (key == "tokenizer.ggml.fim_suf_token_id") {
                data.special_tokens[LLAMA_VOCAB_SPECIAL_FIM_SUF] = static_cast<llama_token>(value);
            } else if (key == "tokenizer.ggml.fim_mid_token_id") {
                data.special_tokens[LLAMA_VOCAB_SPECIAL_FIM_MID] = static_cast<llama_token>(value);
            } else if (key == "tokenizer.ggml.fim_pad_token_id") {
                data.special_tokens[LLAMA_VOCAB_SPECIAL_FIM_PAD] = static_cast<llama_token>(value);
            } else if (key == "tokenizer.ggml.fim_rep_token_id") {
                data.special_tokens[LLAMA_VOCAB_SPECIAL_FIM_REP] = static_cast<llama_token>(value);
            } else if (key == "tokenizer.ggml.fim_sep_token_id") {
                data.special_tokens[LLAMA_VOCAB_SPECIAL_FIM_SEP] = static_cast<llama_token>(value);
            }
        } else if (value_type == GGUF_TYPE_BOOL) {
            int8_t raw = 0;
            if (!reader.read_le(raw)) {
                set_error(data, "failed to read gguf bool");
                return false;
            }
            bool value = raw != 0;
            if (key == "tokenizer.ggml.add_space_prefix") {
                data.flags[LLAMA_VOCAB_FLAG_ADD_SPACE_PREFIX] = value;
            } else if (key == "tokenizer.ggml.add_bos_token") {
                data.flags[LLAMA_VOCAB_FLAG_ADD_BOS] = value;
            } else if (key == "tokenizer.ggml.add_eos_token") {
                data.flags[LLAMA_VOCAB_FLAG_ADD_EOS] = value;
            } else if (key == "tokenizer.ggml.add_sep_token") {
                data.flags[LLAMA_VOCAB_FLAG_ADD_SEP] = value;
            } else if (key == "tokenizer.ggml.ignore_merges") {
                data.flags[LLAMA_VOCAB_FLAG_IGNORE_MERGES] = value;
            } else if (key == "tokenizer.ggml.clean_spaces") {
                data.flags[LLAMA_VOCAB_FLAG_CLEAN_SPACES] = value;
            } else if (key == "tokenizer.ggml.remove_extra_whitespaces") {
                data.flags[LLAMA_VOCAB_FLAG_REMOVE_EXTRA_WHITESPACES] = value;
            } else if (key == "tokenizer.ggml.escape_whitespaces") {
                data.flags[LLAMA_VOCAB_FLAG_ESCAPE_WHITESPACES] = value;
            } else if (key == "tokenizer.ggml.treat_whitespace_as_suffix") {
                data.flags[LLAMA_VOCAB_FLAG_TREAT_WHITESPACE_AS_SUFFIX] = value;
            }
        } else {
            size_t size = gguf_type_size(value_type);
            if (size == 0) {
                set_error(data, "unsupported gguf value type");
                return false;
            }
            if (!reader.skip(size)) {
                set_error(data, "failed to skip gguf value");
                return false;
            }
        }
    }

    if (tokens.empty()) {
        set_error(data, "gguf vocabulary has no tokens");
        return false;
    }

    data.tokens.clear();
    data.tokens.resize(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        data.tokens[i].text = std::move(tokens[i]);
    }

    if (scores.size() == data.tokens.size()) {
        for (size_t i = 0; i < scores.size(); ++i) {
            data.tokens[i].score = scores[i];
        }
    }

    if (token_types.size() == data.tokens.size()) {
        for (size_t i = 0; i < token_types.size(); ++i) {
            data.tokens[i].attr = convert_attr(token_types[i]);
        }
    }

    if (data.special_tokens[LLAMA_VOCAB_SPECIAL_LINEFEED] == LLAMA_TOKEN_NULL) {
        for (size_t i = 0; i < data.tokens.size(); ++i) {
            if (data.tokens[i].text == "\n") {
                data.special_tokens[LLAMA_VOCAB_SPECIAL_LINEFEED] = static_cast<llama_token>(i);
                break;
            }
        }
    }

    data.type_name = describe_type(data.model);
    data.has_tokenizer = false;
    return true;
}

static bool load_file(vocab_data & data, const char * path) {
    const std::string fname(path);
    auto ends_with_ci = [](const std::string & value, const char * suffix) {
        const size_t len = std::strlen(suffix);
        if (value.size() < len) {
            return false;
        }
        for (size_t i = 0; i < len; ++i) {
            char vc = static_cast<char>(std::tolower(static_cast<unsigned char>(value[value.size() - 1 - i])));
            char sc = static_cast<char>(std::tolower(static_cast<unsigned char>(suffix[len - 1 - i])));
            if (vc != sc) {
                return false;
            }
        }
        return true;
    };

    if (ends_with_ci(fname, ".json")) {
        if (load_from_json(data, path)) {
            return true;
        }
        return load_from_gguf(data, path);
    }

    if (load_from_gguf(data, path)) {
        return true;
    }
    return load_from_json(data, path);
}

} // namespace

struct llama_vocab_context {
    vocab_data data;
};

extern "C" {

LLAMA_API struct llama_vocab_context * llama_vocab_context_create(void) {
    try {
        return new llama_vocab_context();
    } catch (...) {
        return nullptr;
    }
}

LLAMA_API void llama_vocab_context_destroy(struct llama_vocab_context * ctx) {
    delete ctx;
}

LLAMA_API bool llama_vocab_context_load(struct llama_vocab_context * ctx, const char * path) {
    if (ctx == nullptr || path == nullptr) {
        return false;
    }
    ctx->data = vocab_data();
    if (!load_file(ctx->data, path)) {
        if (ctx->data.last_error.empty()) {
            set_error(ctx->data, "failed to load vocabulary");
        }
        return false;
    }
    return true;
}

LLAMA_API bool llama_vocab_context_load_gguf(struct llama_vocab_context * ctx, const char * path) {
    if (ctx == nullptr || path == nullptr) {
        return false;
    }
    ctx->data = vocab_data();
    if (!load_from_gguf(ctx->data, path)) {
        if (ctx->data.last_error.empty()) {
            set_error(ctx->data, "failed to load gguf vocabulary");
        }
        return false;
    }
    return true;
}

LLAMA_API bool llama_vocab_context_load_json(struct llama_vocab_context * ctx, const char * path) {
    if (ctx == nullptr || path == nullptr) {
        return false;
    }
    ctx->data = vocab_data();
    if (!load_from_json(ctx->data, path)) {
        if (ctx->data.last_error.empty()) {
            set_error(ctx->data, "failed to load json vocabulary");
        }
        return false;
    }
    return true;
}

LLAMA_API const char * llama_vocab_context_last_error(const struct llama_vocab_context * ctx) {
    if (ctx == nullptr) {
        return "invalid context";
    }
    return ctx->data.last_error.c_str();
}

LLAMA_API int32_t llama_vocab_context_n_tokens(const struct llama_vocab_context * ctx) {
    if (ctx == nullptr) {
        return 0;
    }
    return static_cast<int32_t>(ctx->data.tokens.size());
}

LLAMA_API const char * llama_vocab_context_token_text(const struct llama_vocab_context * ctx, llama_token token) {
    if (ctx == nullptr || token < 0 || static_cast<size_t>(token) >= ctx->data.tokens.size()) {
        return nullptr;
    }
    return ctx->data.tokens[static_cast<size_t>(token)].text.c_str();
}

LLAMA_API float llama_vocab_context_token_score(const struct llama_vocab_context * ctx, llama_token token) {
    if (ctx == nullptr || token < 0 || static_cast<size_t>(token) >= ctx->data.tokens.size()) {
        return 0.0f;
    }
    return ctx->data.tokens[static_cast<size_t>(token)].score;
}

LLAMA_API llama_token_attr llama_vocab_context_token_attr(const struct llama_vocab_context * ctx, llama_token token) {
    if (ctx == nullptr || token < 0 || static_cast<size_t>(token) >= ctx->data.tokens.size()) {
        return LLAMA_TOKEN_ATTR_UNDEFINED;
    }
    return ctx->data.tokens[static_cast<size_t>(token)].attr;
}

LLAMA_API const char * llama_vocab_context_model(const struct llama_vocab_context * ctx) {
    if (ctx == nullptr) {
        return "";
    }
    return ctx->data.model.c_str();
}

LLAMA_API const char * llama_vocab_context_pre_tokenizer(const struct llama_vocab_context * ctx) {
    if (ctx == nullptr) {
        return "";
    }
    return ctx->data.pre_tokenizer.c_str();
}

LLAMA_API const char * llama_vocab_context_type_name(const struct llama_vocab_context * ctx) {
    if (ctx == nullptr) {
        return "";
    }
    return ctx->data.type_name.c_str();
}

LLAMA_API llama_token llama_vocab_context_special_token(const struct llama_vocab_context * ctx, enum llama_vocab_special kind) {
    if (ctx == nullptr || kind < 0 || kind >= LLAMA_VOCAB_SPECIAL_COUNT) {
        return LLAMA_TOKEN_NULL;
    }
    return ctx->data.special_tokens[static_cast<size_t>(kind)];
}

LLAMA_API bool llama_vocab_context_flag(const struct llama_vocab_context * ctx, enum llama_vocab_flag flag) {
    if (ctx == nullptr || flag < 0 || flag >= LLAMA_VOCAB_FLAG_COUNT) {
        return false;
    }
    return ctx->data.flags[static_cast<size_t>(flag)];
}

LLAMA_API bool llama_vocab_context_has_tokenizer(const struct llama_vocab_context * ctx) {
    if (ctx == nullptr) {
        return false;
    }
    return ctx->data.has_tokenizer;
}

} // extern "C"
