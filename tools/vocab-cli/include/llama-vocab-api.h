#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

struct llama_vocab_context;

enum llama_vocab_special {
    LLAMA_VOCAB_SPECIAL_BOS = 0,
    LLAMA_VOCAB_SPECIAL_EOS,
    LLAMA_VOCAB_SPECIAL_EOT,
    LLAMA_VOCAB_SPECIAL_EOM,
    LLAMA_VOCAB_SPECIAL_UNK,
    LLAMA_VOCAB_SPECIAL_SEP,
    LLAMA_VOCAB_SPECIAL_PAD,
    LLAMA_VOCAB_SPECIAL_MASK,
    LLAMA_VOCAB_SPECIAL_FIM_PRE,
    LLAMA_VOCAB_SPECIAL_FIM_SUF,
    LLAMA_VOCAB_SPECIAL_FIM_MID,
    LLAMA_VOCAB_SPECIAL_FIM_PAD,
    LLAMA_VOCAB_SPECIAL_FIM_REP,
    LLAMA_VOCAB_SPECIAL_FIM_SEP,
    LLAMA_VOCAB_SPECIAL_LINEFEED,
    LLAMA_VOCAB_SPECIAL_COUNT
};

enum llama_vocab_flag {
    LLAMA_VOCAB_FLAG_ADD_SPACE_PREFIX = 0,
    LLAMA_VOCAB_FLAG_ADD_BOS,
    LLAMA_VOCAB_FLAG_ADD_EOS,
    LLAMA_VOCAB_FLAG_ADD_SEP,
    LLAMA_VOCAB_FLAG_IGNORE_MERGES,
    LLAMA_VOCAB_FLAG_CLEAN_SPACES,
    LLAMA_VOCAB_FLAG_REMOVE_EXTRA_WHITESPACES,
    LLAMA_VOCAB_FLAG_ESCAPE_WHITESPACES,
    LLAMA_VOCAB_FLAG_TREAT_WHITESPACE_AS_SUFFIX,
    LLAMA_VOCAB_FLAG_COUNT
};

LLAMA_API struct llama_vocab_context * llama_vocab_context_create(void);
LLAMA_API void llama_vocab_context_destroy(struct llama_vocab_context * ctx);

LLAMA_API bool llama_vocab_context_load(struct llama_vocab_context * ctx, const char * path);
LLAMA_API bool llama_vocab_context_load_gguf(struct llama_vocab_context * ctx, const char * path);
LLAMA_API bool llama_vocab_context_load_json(struct llama_vocab_context * ctx, const char * path);

LLAMA_API const char * llama_vocab_context_last_error(const struct llama_vocab_context * ctx);

LLAMA_API int32_t llama_vocab_context_n_tokens(const struct llama_vocab_context * ctx);
LLAMA_API const char * llama_vocab_context_token_text(const struct llama_vocab_context * ctx, llama_token token);
LLAMA_API float llama_vocab_context_token_score(const struct llama_vocab_context * ctx, llama_token token);
LLAMA_API llama_token_attr llama_vocab_context_token_attr(const struct llama_vocab_context * ctx, llama_token token);

LLAMA_API const char * llama_vocab_context_model(const struct llama_vocab_context * ctx);
LLAMA_API const char * llama_vocab_context_pre_tokenizer(const struct llama_vocab_context * ctx);
LLAMA_API const char * llama_vocab_context_type_name(const struct llama_vocab_context * ctx);

LLAMA_API llama_token llama_vocab_context_special_token(const struct llama_vocab_context * ctx, enum llama_vocab_special kind);
LLAMA_API bool llama_vocab_context_flag(const struct llama_vocab_context * ctx, enum llama_vocab_flag flag);

LLAMA_API bool llama_vocab_context_has_tokenizer(const struct llama_vocab_context * ctx);

#ifdef __cplusplus
}
#endif
