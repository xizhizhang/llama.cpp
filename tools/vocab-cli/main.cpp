#include "llama-vocab-api.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

std::string utf32_to_utf8(uint32_t cp) {
    std::string out;
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6)  & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6)  & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return out;
}

uint32_t utf8_next(const std::string & text, size_t & index) {
    if (index >= text.size()) {
        return 0xFFFDu;
    }

    auto unsafe_return = [&](size_t advance) {
        index = std::min(index + advance, text.size());
        return 0xFFFDu;
    };

    unsigned char c0 = static_cast<unsigned char>(text[index++]);
    if ((c0 & 0x80u) == 0) {
        return c0;
    }
    if ((c0 & 0xE0u) == 0xC0u) {
        if (index >= text.size()) {
            return unsafe_return(0);
        }
        unsigned char c1 = static_cast<unsigned char>(text[index++]);
        if ((c1 & 0xC0u) != 0x80u) {
            return unsafe_return(0);
        }
        uint32_t cp = ((c0 & 0x1Fu) << 6) | (c1 & 0x3Fu);
        if (cp < 0x80u) {
            return 0xFFFDu;
        }
        return cp;
    }
    if ((c0 & 0xF0u) == 0xE0u) {
        if (index + 1 > text.size()) {
            return unsafe_return(text.size() - index);
        }
        unsigned char c1 = static_cast<unsigned char>(text[index++]);
        unsigned char c2 = static_cast<unsigned char>(text[index++]);
        if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) {
            return 0xFFFDu;
        }
        uint32_t cp = ((c0 & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu);
        if (cp < 0x800u) {
            return 0xFFFDu;
        }
        return cp;
    }
    if ((c0 & 0xF8u) == 0xF0u) {
        if (index + 2 > text.size()) {
            return unsafe_return(text.size() - index);
        }
        unsigned char c1 = static_cast<unsigned char>(text[index++]);
        unsigned char c2 = static_cast<unsigned char>(text[index++]);
        unsigned char c3 = static_cast<unsigned char>(text[index++]);
        if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u) {
            return 0xFFFDu;
        }
        uint32_t cp = ((c0 & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) | ((c2 & 0x3Fu) << 6) | (c3 & 0x3Fu);
        if (cp < 0x10000u || cp > 0x10FFFFu) {
            return 0xFFFDu;
        }
        return cp;
    }
    return 0xFFFDu;
}

std::vector<std::string> build_byte_encoder() {
    std::vector<uint32_t> bs;
    for (uint32_t b = 33; b <= 126; ++b) {
        bs.push_back(b);
    }
    for (uint32_t b = 161; b <= 172; ++b) {
        bs.push_back(b);
    }
    for (uint32_t b = 174; b <= 255; ++b) {
        bs.push_back(b);
    }

    std::vector<uint32_t> cs = bs;
    std::unordered_set<uint32_t> used(bs.begin(), bs.end());
    uint32_t n = 0;
    for (uint32_t b = 0; b < 256; ++b) {
        if (used.find(b) == used.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            used.insert(b);
            ++n;
        }
    }

    std::vector<std::string> encoder(256);
    for (size_t i = 0; i < bs.size(); ++i) {
        const uint32_t byte_val = bs[i];
        if (byte_val < encoder.size()) {
            encoder[byte_val] = utf32_to_utf8(cs[i]);
        }
    }
    return encoder;
}

std::unordered_map<std::string, uint8_t> build_byte_decoder(const std::vector<std::string> & encoder) {
    std::unordered_map<std::string, uint8_t> decoder;
    for (uint32_t i = 0; i < encoder.size(); ++i) {
        decoder.emplace(encoder[i], static_cast<uint8_t>(i));
    }
    return decoder;
}

std::string encode_bytes(const std::vector<std::string> & encoder, const std::string & input) {
    std::string encoded;
    encoded.reserve(input.size() * 2);
    for (unsigned char ch : input) {
        encoded += encoder[ch];
    }
    return encoded;
}

bool ends_with_ci(const std::string & value, const std::string & suffix) {
    if (suffix.size() > value.size()) {
        return false;
    }
    auto vit = value.end();
    auto sit = suffix.end();
    for (size_t i = 0; i < suffix.size(); ++i) {
        --vit;
        --sit;
        if (std::tolower(static_cast<unsigned char>(*vit)) !=
            std::tolower(static_cast<unsigned char>(*sit))) {
            return false;
        }
    }
    return true;
}

bool supports_tokenizer(const llama_vocab_context * ctx) {
    if (llama_vocab_context_has_tokenizer(ctx)) {
        return true;
    }
    return llama_vocab_context_n_tokens(ctx) > 0;
}

void print_usage(const char * prog) {
    std::cerr << "Usage: " << prog << " <vocab.gguf> <command> [options]\n";
    std::cerr << "Commands:\n";
    std::cerr << "  info                         Show tokenizer metadata\n";
    std::cerr << "  list [--limit N] [--offset N] [--scores] [--no-attrs] [--all]\n";
    std::cerr << "                               List tokens (default limit 50)\n";
    std::cerr << "  tokenize [--add-special] [--parse-special] [--stdin] [-- text...]\n";
    std::cerr << "                               Tokenize text\n";
    std::cerr << "  detokenize [--special] <id ...>\n";
    std::cerr << "                               Detokenize integer token IDs\n";
    std::cerr << "  piece <id>                   Show token text for an ID\n";
    std::cerr << "  find <substring>             Search tokens containing substring\n";
}

std::string escape_text(const std::string & text) {
    std::ostringstream oss;
    oss << std::hex << std::uppercase;
    for (unsigned char ch : text) {
        switch (ch) {
            case '\\': oss << "\\\\"; break;
            case '"': oss << "\\\""; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            case '\f': oss << "\\f"; break;
            case '\b': oss << "\\b"; break;
            default:
                if (std::isprint(ch)) {
                    oss << static_cast<char>(ch);
                } else {
                    oss << "\\x" << std::setw(2) << std::setfill('0')
                        << static_cast<int>(ch);
                    oss << std::setfill(' ');
                }
                break;
        }
    }
    return oss.str();
}

std::string attr_to_string(llama_token_attr attr) {
    if (attr == LLAMA_TOKEN_ATTR_UNDEFINED) {
        return "-";
    }

    struct flag_desc { llama_token_attr flag; const char * name; };
    static const flag_desc desc[] = {
        { LLAMA_TOKEN_ATTR_CONTROL,      "CTRL" },
        { LLAMA_TOKEN_ATTR_USER_DEFINED, "USER" },
        { LLAMA_TOKEN_ATTR_UNKNOWN,      "UNK" },
        { LLAMA_TOKEN_ATTR_UNUSED,       "UNUSED" },
        { LLAMA_TOKEN_ATTR_BYTE,         "BYTE" },
        { LLAMA_TOKEN_ATTR_NORMAL,       "NORM" },
        { LLAMA_TOKEN_ATTR_NORMALIZED,   "NORMED" },
        { LLAMA_TOKEN_ATTR_LSTRIP,       "LSTRIP" },
        { LLAMA_TOKEN_ATTR_RSTRIP,       "RSTRIP" },
        { LLAMA_TOKEN_ATTR_SINGLE_WORD,  "WORD" },
    };

    std::string out;
    for (const auto & item : desc) {
        if ((attr & item.flag) != 0) {
            if (!out.empty()) {
                out += '|';
            }
            out += item.name;
        }
    }
    return out.empty() ? "-" : out;
}

void print_special(const llama_vocab_context * ctx,
                   const char * label,
                   enum llama_vocab_special kind) {
    llama_token id = llama_vocab_context_special_token(ctx, kind);
    if (id == LLAMA_TOKEN_NULL) {
        return;
    }
    const char * text = llama_vocab_context_token_text(ctx, id);
    std::cout << "  " << std::left << std::setw(16) << label
              << " id=" << std::setw(6) << std::right << id
              << " text=\"" << escape_text(text ? text : "") << "\"" << std::endl;
}

void command_info(const llama_vocab_context * ctx) {
    const char * model = llama_vocab_context_model(ctx);
    const char * pre   = llama_vocab_context_pre_tokenizer(ctx);
    const char * type  = llama_vocab_context_type_name(ctx);

    std::cout << "Tokenizer model : " << (model && *model ? model : "-") << std::endl;
    std::cout << "Pre-tokenizer   : " << (pre && *pre ? pre : "-") << std::endl;
    std::cout << "Vocab type      : " << (type && *type ? type : "-") << std::endl;
    std::cout << "Token count     : " << llama_vocab_context_n_tokens(ctx) << std::endl;
    std::cout << "Add BOS/EOS/SEP : "
              << (llama_vocab_context_flag(ctx, LLAMA_VOCAB_FLAG_ADD_BOS) ? "yes" : "no") << '/'
              << (llama_vocab_context_flag(ctx, LLAMA_VOCAB_FLAG_ADD_EOS) ? "yes" : "no") << '/'
              << (llama_vocab_context_flag(ctx, LLAMA_VOCAB_FLAG_ADD_SEP) ? "yes" : "no") << std::endl;
    std::cout << "Space prefix    : " << (llama_vocab_context_flag(ctx, LLAMA_VOCAB_FLAG_ADD_SPACE_PREFIX) ? "yes" : "no") << std::endl;
    std::cout << "Clean spaces    : " << (llama_vocab_context_flag(ctx, LLAMA_VOCAB_FLAG_CLEAN_SPACES) ? "yes" : "no") << std::endl;

    std::cout << "Special tokens:\n";
    print_special(ctx, "BOS", LLAMA_VOCAB_SPECIAL_BOS);
    print_special(ctx, "EOS", LLAMA_VOCAB_SPECIAL_EOS);
    print_special(ctx, "EOT", LLAMA_VOCAB_SPECIAL_EOT);
    print_special(ctx, "EOM", LLAMA_VOCAB_SPECIAL_EOM);
    print_special(ctx, "UNK", LLAMA_VOCAB_SPECIAL_UNK);
    print_special(ctx, "SEP", LLAMA_VOCAB_SPECIAL_SEP);
    print_special(ctx, "PAD", LLAMA_VOCAB_SPECIAL_PAD);
    print_special(ctx, "MASK", LLAMA_VOCAB_SPECIAL_MASK);
    print_special(ctx, "FIM_PRE", LLAMA_VOCAB_SPECIAL_FIM_PRE);
    print_special(ctx, "FIM_MID", LLAMA_VOCAB_SPECIAL_FIM_MID);
    print_special(ctx, "FIM_SUF", LLAMA_VOCAB_SPECIAL_FIM_SUF);
    print_special(ctx, "FIM_PAD", LLAMA_VOCAB_SPECIAL_FIM_PAD);
    print_special(ctx, "FIM_REP", LLAMA_VOCAB_SPECIAL_FIM_REP);
    print_special(ctx, "FIM_SEP", LLAMA_VOCAB_SPECIAL_FIM_SEP);
    print_special(ctx, "LF", LLAMA_VOCAB_SPECIAL_LINEFEED);

    std::cout << "Tokenizer ready : " << (supports_tokenizer(ctx) ? "yes" : "no") << std::endl;
}

void command_list(const llama_vocab_context * ctx, const std::vector<std::string> & args) {
    size_t limit = 50;
    size_t offset = 0;
    bool show_scores = false;
    bool show_attrs = true;
    bool list_all = false;

    for (size_t i = 0; i < args.size(); ++i) {
        const std::string & arg = args[i];
        if (arg == "--limit" && i + 1 < args.size()) {
            limit = static_cast<size_t>(std::stoul(args[++i]));
        } else if (arg == "--offset" && i + 1 < args.size()) {
            offset = static_cast<size_t>(std::stoul(args[++i]));
        } else if (arg == "--scores") {
            show_scores = true;
        } else if (arg == "--no-attrs") {
            show_attrs = false;
        } else if (arg == "--all") {
            list_all = true;
        } else {
            throw std::runtime_error("unknown option for list: " + arg);
        }
    }

    const size_t total = llama_vocab_context_n_tokens(ctx);
    if (offset >= total) {
        std::cout << "offset beyond vocab size" << std::endl;
        return;
    }

    if (list_all) {
        limit = total - offset;
    }

    const size_t end = std::min(total, offset + limit);

    std::cout << std::left;
    std::cout << std::setw(8) << "ID";
    if (show_scores) {
        std::cout << std::setw(12) << "Score";
    }
    if (show_attrs) {
        std::cout << std::setw(16) << "Attr";
    }
    std::cout << "Text" << std::endl;

    for (size_t id = offset; id < end; ++id) {
        const char * text = llama_vocab_context_token_text(ctx, static_cast<llama_token>(id));
        if (text == nullptr || text[0] == '\0') {
            continue;
        }
        std::cout << std::setw(8) << id;
        if (show_scores) {
            const float score = llama_vocab_context_token_score(ctx, static_cast<llama_token>(id));
            std::cout << std::setw(12) << std::fixed << std::setprecision(6) << score;
        }
        if (show_attrs) {
            const auto attr = llama_vocab_context_token_attr(ctx, static_cast<llama_token>(id));
            std::cout << std::setw(16) << attr_to_string(attr);
        }
        std::cout << escape_text(text) << std::endl;
    }
    std::cout << std::defaultfloat;
}

std::vector<llama_token> parse_token_ids(const std::vector<std::string> & args) {
    std::vector<llama_token> ids;
    for (const std::string & arg : args) {
        if (arg.empty()) {
            continue;
        }
        size_t start = 0;
        while (start < arg.size()) {
            size_t next = arg.find(',', start);
            const std::string token = arg.substr(start, next == std::string::npos ? std::string::npos : next - start);
            if (!token.empty()) {
                ids.push_back(static_cast<llama_token>(std::stol(token)));
            }
            if (next == std::string::npos) {
                break;
            }
            start = next + 1;
        }
    }
    return ids;
}

bool attr_has_flag(llama_token_attr attr, llama_token_attr flag) {
    return (attr & flag) != 0;
}

bool parse_byte_token_text(const std::string & text, unsigned char & value) {
    if (text.size() != 6) {
        return false;
    }
    if (text[0] != '<' || text[1] != '0' || text[2] != 'x' || text[5] != '>') {
        return false;
    }
    char * end = nullptr;
    const unsigned long parsed = std::strtoul(text.c_str() + 3, &end, 16);
    if (end != text.c_str() + 5 || parsed > 0xFFUL) {
        return false;
    }
    value = static_cast<unsigned char>(parsed);
    return true;
}

class token_trie {
public:
    token_trie() {
        nodes.emplace_back();
    }

    void insert(const std::string & text, llama_token id) {
        if (text.empty()) {
            return;
        }
        size_t node_index = 0;
        for (unsigned char ch : text) {
            auto & node = nodes[node_index];
            auto it = node.children.find(ch);
            if (it == node.children.end()) {
                const size_t new_index = nodes.size();
                node.children.emplace(ch, new_index);
                nodes.emplace_back();
                node_index = new_index;
            } else {
                node_index = it->second;
            }
        }
        if (nodes[node_index].token_id == LLAMA_TOKEN_NULL) {
            nodes[node_index].token_id = id;
        }
    }

    bool longest_match(const std::string & text, size_t start, llama_token & id, size_t & length) const {
        id = LLAMA_TOKEN_NULL;
        length = 0;

        size_t node_index = 0;
        for (size_t offset = 0; start + offset < text.size(); ++offset) {
            const unsigned char ch = static_cast<unsigned char>(text[start + offset]);
            const auto & node = nodes[node_index];
            const auto it = node.children.find(ch);
            if (it == node.children.end()) {
                break;
            }
            node_index = it->second;
            if (nodes[node_index].token_id != LLAMA_TOKEN_NULL) {
                id = nodes[node_index].token_id;
                length = offset + 1;
            }
        }
        return length > 0;
    }

private:
    struct trie_node {
        llama_token token_id = LLAMA_TOKEN_NULL;
        std::unordered_map<unsigned char, size_t> children;
    };

    std::vector<trie_node> nodes;
};

struct tokenizer_tables {
    token_trie general;
    token_trie special;
    std::unordered_map<uint8_t, llama_token> byte_to_token;
    std::unordered_map<llama_token, uint8_t> token_to_byte;
    std::vector<std::string> byte_encoder;
    std::unordered_map<std::string, uint8_t> byte_decoder;
    size_t max_byte_seq_len = 1;
};

tokenizer_tables build_tokenizer_tables(const llama_vocab_context * ctx) {
    tokenizer_tables tables;
    tables.byte_encoder = build_byte_encoder();
    tables.byte_decoder = build_byte_decoder(tables.byte_encoder);
    for (const auto & seq : tables.byte_encoder) {
        if (seq.size() > tables.max_byte_seq_len) {
            tables.max_byte_seq_len = seq.size();
        }
    }
    const int32_t total = llama_vocab_context_n_tokens(ctx);
    for (int32_t i = 0; i < total; ++i) {
        const llama_token id = static_cast<llama_token>(i);
        const char * text_ptr = llama_vocab_context_token_text(ctx, id);
        if (text_ptr == nullptr) {
            continue;
        }
        const std::string piece(text_ptr);
        if (piece.empty()) {
            continue;
        }
        const llama_token_attr attr = llama_vocab_context_token_attr(ctx, id);

        if (attr_has_flag(attr, LLAMA_TOKEN_ATTR_BYTE)) {
            unsigned char value = 0;
            if (parse_byte_token_text(piece, value)) {
                tables.byte_to_token[value] = id;
                tables.token_to_byte[id] = value;
            }
            continue;
        }

        const auto decoder_it = tables.byte_decoder.find(piece);
        if (decoder_it != tables.byte_decoder.end()) {
            tables.byte_to_token.emplace(decoder_it->second, id);
            tables.token_to_byte.emplace(id, decoder_it->second);
        }

        if (attr_has_flag(attr, LLAMA_TOKEN_ATTR_CONTROL)) {
            tables.special.insert(piece, id);
            continue;
        }

        if (attr_has_flag(attr, LLAMA_TOKEN_ATTR_UNUSED)) {
            continue;
        }

        tables.general.insert(piece, id);
    }

    return tables;
}

std::string join_with_space(const std::vector<std::string> & parts) {
    if (parts.empty()) {
        return std::string();
    }
    std::ostringstream oss;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) {
            oss << ' ';
        }
        oss << parts[i];
    }
    return oss.str();
}

bool decode_next_byte(const tokenizer_tables & tables,
                      const std::string & encoded,
                      size_t start,
                      uint8_t & value,
                      size_t & consumed) {
    const size_t max_len = tables.max_byte_seq_len;
    for (size_t len = 1; len <= max_len && start + len <= encoded.size(); ++len) {
        const std::string key(encoded.data() + start, len);
        auto it = tables.byte_decoder.find(key);
        if (it != tables.byte_decoder.end()) {
            value = it->second;
            consumed = len;
            return true;
        }
    }
    return false;
}

std::string decode_piece_to_text(const tokenizer_tables & tables, const std::string & piece) {
    std::string decoded;
    decoded.reserve(piece.size());
    size_t pos = 0;
    while (pos < piece.size()) {
        uint8_t byte_value = 0;
        size_t consumed = 0;
        if (decode_next_byte(tables, piece, pos, byte_value, consumed)) {
            decoded.push_back(static_cast<char>(byte_value));
            pos += consumed;
        } else {
            decoded.push_back(piece[pos]);
            ++pos;
        }
    }
    return decoded;
}

std::vector<llama_token> tokenize_text(const tokenizer_tables & tables,
                                       const std::string & text,
                                       bool parse_special) {
    const std::string encoded = encode_bytes(tables.byte_encoder, text);
    std::vector<llama_token> tokens;
    size_t pos = 0;
    while (pos < encoded.size()) {
        llama_token token_id = LLAMA_TOKEN_NULL;
        size_t length = 0;

        if (parse_special) {
            tables.special.longest_match(encoded, pos, token_id, length);
        }

        if (length == 0) {
            tables.general.longest_match(encoded, pos, token_id, length);
        }

        if (length == 0) {
            uint8_t byte_value = 0;
            size_t consumed = 0;
            if (!decode_next_byte(tables, encoded, pos, byte_value, consumed)) {
                unsigned char raw = static_cast<unsigned char>(encoded[pos]);
                std::ostringstream oss;
                oss << "unable to decode byte sequence starting with 0x"
                    << std::uppercase << std::hex << std::setw(2) << std::setfill('0')
                    << static_cast<int>(raw);
                throw std::runtime_error(oss.str());
            }
            const auto it = tables.byte_to_token.find(byte_value);
            if (it == tables.byte_to_token.end()) {
                std::ostringstream oss;
                oss << "unable to map byte 0x"
                    << std::uppercase << std::hex << std::setw(2) << std::setfill('0')
                    << static_cast<int>(byte_value);
                throw std::runtime_error(oss.str());
            }
            tokens.push_back(it->second);
            pos += consumed;
        } else {
            tokens.push_back(token_id);
            pos += length;
        }
    }
    return tokens;
}

void command_tokenize(const llama_vocab_context * ctx, const std::vector<std::string> & args) {
    if (ctx == nullptr) {
        throw std::runtime_error("invalid context");
    }

    bool add_special = false;
    bool parse_special = false;
    bool read_stdin = false;

    std::vector<std::string> text_parts;
    bool after_dash_dash = false;
    for (const std::string & arg : args) {
        if (!after_dash_dash && arg == "--add-special") {
            add_special = true;
            continue;
        }
        if (!after_dash_dash && arg == "--parse-special") {
            parse_special = true;
            continue;
        }
        if (!after_dash_dash && arg == "--stdin") {
            read_stdin = true;
            continue;
        }
        if (!after_dash_dash && arg == "--") {
            after_dash_dash = true;
            continue;
        }
        text_parts.push_back(arg);
        after_dash_dash = true;
    }

    std::string input;
    if (read_stdin) {
        input.assign(std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>());
        if (!text_parts.empty()) {
            if (!input.empty() && input.back() != '\n') {
                input.push_back('\n');
            }
            input += join_with_space(text_parts);
        }
    } else {
        input = join_with_space(text_parts);
    }

    if (input.empty()) {
        throw std::runtime_error("tokenize command requires input text");
    }

    const tokenizer_tables tables = build_tokenizer_tables(ctx);
    std::vector<llama_token> tokens = tokenize_text(tables, input, parse_special);

    if (add_special) {
        const llama_token bos = llama_vocab_context_special_token(ctx, LLAMA_VOCAB_SPECIAL_BOS);
        if (bos != LLAMA_TOKEN_NULL) {
            tokens.insert(tokens.begin(), bos);
        }
        const llama_token eos = llama_vocab_context_special_token(ctx, LLAMA_VOCAB_SPECIAL_EOS);
        if (eos != LLAMA_TOKEN_NULL) {
            tokens.push_back(eos);
        }
    }

    std::cout << "Tokens (" << tokens.size() << "):" << std::endl;
    for (size_t i = 0; i < tokens.size(); ++i) {
        const llama_token id = tokens[i];
        const char * text_ptr = llama_vocab_context_token_text(ctx, id);
        std::cout << "  " << std::setw(4) << i << " : "
                  << std::setw(8) << id << " -> \""
                  << escape_text(text_ptr ? text_ptr : "") << "\"" << std::endl;
    }

    std::cout << "IDs: ";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i > 0) {
            std::cout << ' ';
        }
        std::cout << tokens[i];
    }
    std::cout << std::endl;
}

void command_detokenize(const llama_vocab_context * ctx, const std::vector<std::string> & args) {
    if (ctx == nullptr) {
        throw std::runtime_error("invalid context");
    }

    bool include_special = false;
    std::vector<std::string> id_parts;
    bool after_dash_dash = false;
    for (const std::string & arg : args) {
        if (!after_dash_dash && arg == "--special") {
            include_special = true;
            continue;
        }
        if (!after_dash_dash && arg == "--") {
            after_dash_dash = true;
            continue;
        }
        id_parts.push_back(arg);
        after_dash_dash = true;
    }

    if (id_parts.empty()) {
        throw std::runtime_error("detokenize command requires token IDs");
    }

    const std::vector<llama_token> ids = parse_token_ids(id_parts);
    if (ids.empty()) {
        std::cout << "Text: \"\"" << std::endl;
        return;
    }

    const tokenizer_tables tables = build_tokenizer_tables(ctx);

    std::string output;
    output.reserve(ids.size() * 4);

    for (llama_token id : ids) {
        const char * text_ptr = llama_vocab_context_token_text(ctx, id);
        if (text_ptr == nullptr) {
            continue;
        }
        const llama_token_attr attr = llama_vocab_context_token_attr(ctx, id);
        if (!include_special && attr_has_flag(attr, LLAMA_TOKEN_ATTR_CONTROL)) {
            continue;
        }
        const auto byte_it = tables.token_to_byte.find(id);
        if (byte_it != tables.token_to_byte.end()) {
            output.push_back(static_cast<char>(byte_it->second));
            continue;
        }

        output += decode_piece_to_text(tables, std::string(text_ptr));
    }

    std::cout << "Text: \"" << escape_text(output) << "\"" << std::endl;
}

void command_piece(const llama_vocab_context * ctx, const std::vector<std::string> & args) {
    if (args.empty()) {
        throw std::runtime_error("piece command requires an ID");
    }
    const llama_token id = static_cast<llama_token>(std::stol(args[0]));
    const char * text = llama_vocab_context_token_text(ctx, id);
    const float score = llama_vocab_context_token_score(ctx, id);
    const auto attr = llama_vocab_context_token_attr(ctx, id);
    std::cout << "ID    : " << id << std::endl;
    std::cout << "Score : " << score << std::endl;
    std::cout << "Attr  : " << attr_to_string(attr) << std::endl;
    std::cout << "Text  : \"" << escape_text(text ? text : "") << "\"" << std::endl;
}

void command_find(const llama_vocab_context * ctx, const std::vector<std::string> & args) {
    if (args.empty()) {
        throw std::runtime_error("find command requires a search string");
    }

    std::string needle;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i > 0) {
            needle += ' ';
        }
        needle += args[i];
    }

    std::vector<size_t> matches;
    const size_t total = llama_vocab_context_n_tokens(ctx);
    for (size_t id = 0; id < total; ++id) {
        const char * text = llama_vocab_context_token_text(ctx, static_cast<llama_token>(id));
        if (!text) {
            continue;
        }
        if (std::string(text).find(needle) != std::string::npos) {
            matches.push_back(id);
            if (matches.size() >= 50) {
                break;
            }
        }
    }

    if (matches.empty()) {
        std::cout << "no matches" << std::endl;
        return;
    }

    for (size_t id : matches) {
        const char * text = llama_vocab_context_token_text(ctx, static_cast<llama_token>(id));
        std::cout << std::setw(6) << id << " : \"" << escape_text(text ? text : "") << "\"" << std::endl;
    }
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        print_usage(argv[0]);
        return 1;
    }

    const std::string vocab_path = argv[1];
    const std::string command = argv[2];

    std::vector<std::string> cmd_args;
    for (int i = 3; i < argc; ++i) {
        cmd_args.emplace_back(argv[i]);
    }

    llama_vocab_context * ctx = llama_vocab_context_create();
    if (!ctx) {
        std::cerr << "error: failed to allocate context" << std::endl;
        return 1;
    }

    int exit_code = 0;

    try {
        if (!llama_vocab_context_load(ctx, vocab_path.c_str())) {
            throw std::runtime_error(llama_vocab_context_last_error(ctx));
        }

        if (command == "info") {
            command_info(ctx);
        } else if (command == "list") {
            command_list(ctx, cmd_args);
        } else if (command == "tokenize") {
            command_tokenize(ctx, cmd_args);
        } else if (command == "detokenize") {
            command_detokenize(ctx, cmd_args);
        } else if (command == "piece") {
            command_piece(ctx, cmd_args);
        } else if (command == "find") {
            command_find(ctx, cmd_args);
        } else {
            print_usage(argv[0]);
            exit_code = 1;
        }
    } catch (const std::exception & e) {
        std::cerr << "error: " << e.what() << std::endl;
        exit_code = 1;
    }

    llama_vocab_context_destroy(ctx);
    return exit_code;
}
