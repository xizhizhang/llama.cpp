#pragma once

#include <stdbool.h>
#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

struct llama_vocab_context;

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
LLAMA_API bool llama_vocab_context_has_tokenizer(const struct llama_vocab_context * ctx);

#ifdef __cplusplus
}
#endif
