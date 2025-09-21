#include "llama-vocab-api.h"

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
        if (std::tolower(static_cast<unsigned char>(*vit)) !=
            std::tolower(static_cast<unsigned char>(*sit))) {
            return false;
        }
    }
    return true;
}

bool supports_tokenizer(const llama_vocab_context * ctx) {
    return llama_vocab_context_has_tokenizer(ctx);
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

void command_tokenize(const llama_vocab_context * ctx, const std::vector<std::string> & args) {
    (void) ctx;
    (void) args;
    throw std::runtime_error("tokenize command is not supported in this build");
}

void command_detokenize(const llama_vocab_context * ctx, const std::vector<std::string> & args) {
    (void) ctx;
    (void) args;
    throw std::runtime_error("detokenize command is not supported in this build");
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

