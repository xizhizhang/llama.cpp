#include "llama-vocab.h"
#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

bool ends_with_ci(const std::string & value, const std::string & suffix) {
    if (suffix.size() > value.size()) {
        return false;
    }
    auto vit = value.end();
    auto sit = suffix.end();
    for (size_t i = 0; i < suffix.size(); ++i) {
        --vit;
        --sit;
        const unsigned char vc = static_cast<unsigned char>(*vit);
        const unsigned char sc = static_cast<unsigned char>(*sit);
        if (std::tolower(vc) != std::tolower(sc)) {
            return false;
        }
    }
    return true;
}

bool supports_tokenizer(const llama_vocab & vocab) {
    return vocab.has_tokenizer();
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
                    oss << "\\x" << std::setw(2) << std::setfill('0') << static_cast<int>(ch);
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

void print_special(const char * label, llama_token id, const llama_vocab & vocab) {
    if (id == LLAMA_TOKEN_NULL) {
        return;
    }
    const auto & data = vocab.get_token_data(id);
    std::cout << "  " << std::left << std::setw(16) << label
              << " id=" << std::setw(6) << std::right << id
              << " text=\"" << escape_text(data.text) << "\"" << std::endl;
}

void command_info(const llama_vocab & vocab) {
    std::cout << "Tokenizer model : " << vocab.get_tokenizer_model() << std::endl;
    std::cout << "Pre-tokenizer   : " << (vocab.get_tokenizer_pre().empty() ? "-" : vocab.get_tokenizer_pre()) << std::endl;
    std::cout << "Vocab type      : " << vocab.type_name() << std::endl;
    std::cout << "Token count     : " << vocab.n_tokens() << std::endl;
    std::cout << "Add BOS/EOS/SEP : "
              << (vocab.get_add_bos() ? "yes" : "no") << '/'
              << (vocab.get_add_eos() ? "yes" : "no") << '/'
              << (vocab.get_add_sep() ? "yes" : "no") << std::endl;
    std::cout << "Space prefix    : " << (vocab.get_add_space_prefix() ? "yes" : "no") << std::endl;
    std::cout << "Clean spaces    : " << (vocab.get_clean_spaces() ? "yes" : "no") << std::endl;

    std::cout << "Special tokens:\n";
    print_special("BOS", vocab.token_bos(), vocab);
    print_special("EOS", vocab.token_eos(), vocab);
    print_special("EOT", vocab.token_eot(), vocab);
    print_special("EOM", vocab.token_eom(), vocab);
    print_special("UNK", vocab.token_unk(), vocab);
    print_special("SEP", vocab.token_sep(), vocab);
    print_special("PAD", vocab.token_pad(), vocab);
    print_special("MASK", vocab.token_mask(), vocab);
    print_special("FIM_PRE", vocab.token_fim_pre(), vocab);
    print_special("FIM_MID", vocab.token_fim_mid(), vocab);
    print_special("FIM_SUF", vocab.token_fim_suf(), vocab);
    print_special("FIM_PAD", vocab.token_fim_pad(), vocab);
    print_special("FIM_REP", vocab.token_fim_rep(), vocab);
    print_special("FIM_SEP", vocab.token_fim_sep(), vocab);
    print_special("LF", vocab.token_nl(), vocab);

    std::cout << "Tokenizer ready : " << (supports_tokenizer(vocab) ? "yes" : "no") << std::endl;
}

void command_list(const llama_vocab & vocab, const std::vector<std::string> & args) {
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

    const size_t total = vocab.n_tokens();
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
        const auto & data = vocab.get_token_data((llama_token) id);
        if (data.text.empty()) {
            continue;
        }
        std::cout << std::setw(8) << id;
        if (show_scores) {
            std::cout << std::setw(12) << std::fixed << std::setprecision(6) << data.score;
        }
        if (show_attrs) {
            std::cout << std::setw(16) << attr_to_string(data.attr);
        }
        std::cout << escape_text(data.text) << std::endl;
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

std::string read_stdin_all() {
    std::ostringstream oss;
    oss << std::cin.rdbuf();
    return oss.str();
}

void command_tokenize(llama_vocab & vocab, const std::vector<std::string> & args) {
    if (!supports_tokenizer(vocab)) {
        throw std::runtime_error("tokenize command requires tokenizer metadata which is unavailable for this vocabulary");
    }
    bool add_special = false;
    bool parse_special = false;
    bool use_stdin = false;
    std::vector<std::string> text_parts;

    for (size_t i = 0; i < args.size(); ++i) {
        const std::string & arg = args[i];
        if (arg == "--add-special") {
            add_special = true;
        } else if (arg == "--parse-special") {
            parse_special = true;
        } else if (arg == "--no-parse-special") {
            parse_special = false;
        } else if (arg == "--stdin") {
            use_stdin = true;
        } else if (arg == "--") {
            for (size_t j = i + 1; j < args.size(); ++j) {
                text_parts.push_back(args[j]);
            }
            break;
        } else {
            text_parts.push_back(arg);
        }
    }

    std::string text = use_stdin ? read_stdin_all() : std::string();
    if (!use_stdin) {
        for (size_t i = 0; i < text_parts.size(); ++i) {
            if (i > 0) {
                text += ' ';
            }
            text += text_parts[i];
        }
    }

    if (text.empty()) {
        throw std::runtime_error("tokenize command requires text input");
    }

    const std::vector<llama_token> tokens = vocab.tokenize(text, add_special, parse_special);

    std::cout << "IDs:";
    for (llama_token id : tokens) {
        std::cout << ' ' << id;
    }
    std::cout << std::endl;

    std::cout << "Pieces:" << std::endl;
    for (size_t i = 0; i < tokens.size(); ++i) {
        const auto piece = vocab.token_to_piece(tokens[i]);
        std::cout << "  " << std::setw(6) << tokens[i] << " : \"" << escape_text(piece) << "\"" << std::endl;
    }
}

void command_detokenize(llama_vocab & vocab, const std::vector<std::string> & args) {
    if (!supports_tokenizer(vocab)) {
        throw std::runtime_error("detokenize command requires tokenizer metadata which is unavailable for this vocabulary");
    }
    bool special = false;
    std::vector<std::string> id_args;

    for (const std::string & arg : args) {
        if (arg == "--special") {
            special = true;
        } else if (arg == "--") {
            // ignore separator, remaining args already collected
        } else {
            id_args.push_back(arg);
        }
    }

    if (id_args.empty()) {
        throw std::runtime_error("detokenize command requires token IDs");
    }

    const std::vector<llama_token> ids = parse_token_ids(id_args);
    if (ids.empty()) {
        throw std::runtime_error("no valid token IDs provided");
    }

    const std::string text = vocab.detokenize(ids, special);
    std::cout << text << std::endl;
}

void command_piece(const llama_vocab & vocab, const std::vector<std::string> & args) {
    if (args.empty()) {
        throw std::runtime_error("piece command requires an ID");
    }
    const llama_token id = static_cast<llama_token>(std::stol(args[0]));
    const auto & data = vocab.get_token_data(id);
    std::cout << "ID    : " << id << std::endl;
    std::cout << "Score : " << data.score << std::endl;
    std::cout << "Attr  : " << attr_to_string(data.attr) << std::endl;
    std::cout << "Text  : \"" << escape_text(data.text) << "\"" << std::endl;
}

void command_find(const llama_vocab & vocab, const std::vector<std::string> & args) {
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
    const size_t total = vocab.n_tokens();
    for (size_t id = 0; id < total; ++id) {
        const auto & data = vocab.get_token_data((llama_token) id);
        if (data.text.find(needle) != std::string::npos) {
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
        const auto & data = vocab.get_token_data((llama_token) id);
        std::cout << std::setw(6) << id << " : \"" << escape_text(data.text) << "\"" << std::endl;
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

    try {
        llama_vocab vocab;

        std::string last_error;
        auto attempt = [&](auto && fn) {
            try {
                fn();
                return true;
            } catch (const std::exception & e) {
                last_error = e.what();
                return false;
            }
        };

        bool loaded = false;
        if (ends_with_ci(vocab_path, ".json")) {
            loaded = attempt([&]() { vocab.load_from_json(vocab_path); });
            if (!loaded) {
                loaded = attempt([&]() { vocab.load_from_gguf(vocab_path); });
            }
        } else {
            loaded = attempt([&]() { vocab.load_from_gguf(vocab_path); });
            if (!loaded) {
                loaded = attempt([&]() { vocab.load_from_json(vocab_path); });
            }
        }

        if (!loaded) {
            throw std::runtime_error(last_error.empty() ? "failed to load vocabulary" : last_error);
        }

        if (command == "info") {
            command_info(vocab);
        } else if (command == "list") {
            command_list(vocab, cmd_args);
        } else if (command == "tokenize") {
            command_tokenize(vocab, cmd_args);
        } else if (command == "detokenize") {
            command_detokenize(vocab, cmd_args);
        } else if (command == "piece") {
            command_piece(vocab, cmd_args);
        } else if (command == "find") {
            command_find(vocab, cmd_args);
        } else {
            print_usage(argv[0]);
            return 1;
        }
    } catch (const std::exception & e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
