# llama-vocab-cli

`llama-vocab-cli` 是一个用于检视和调试 `llama.cpp` 词表（vocab）的命令行工具。它可以直接读取 GGUF 模型中的词表，也支持简单的 JSON 词表文件，便于快速了解 token 信息。

## 编译

在项目根目录执行：

```bash
cmake -S . -B build
cmake --build build --target llama-vocab-cli
```

构建成功后，可执行文件位于 `build/bin/llama-vocab-cli`。

## 基本用法

```
llama-vocab-cli <vocab-file> <command> [options]
```

`<vocab-file>` 可以是：

- GGUF 模型文件（例如 `models/ggml-vocab-llama-spm.gguf`）
- 仅包含 token->id 的 JSON 文件（例如 `tests/data/vocab-cli.json`）

常用命令：

- `info`：显示词表元信息、特殊 token 等。
- `list`：列出词表内容，支持分页、显示得分、属性等信息。
- `piece <id>`：查看指定 token 的文本。
- `find <substring>`：根据子串搜索 token。
- `tokenize ...` / `detokenize ...`：在词表包含完整分词元数据时，可进行分词/反分词。

### 示例

```bash
# 查看 GGUF 词表元信息
./build/bin/llama-vocab-cli models/ggml-vocab-llama-spm.gguf info

# 列出前 10 个 token
./build/bin/llama-vocab-cli models/ggml-vocab-llama-spm.gguf list --limit 10

# 使用 JSON 词表列出 token
./build/bin/llama-vocab-cli tests/data/vocab-cli.json list

# 查看某个 token 的原文
./build/bin/llama-vocab-cli models/ggml-vocab-llama-spm.gguf piece 123

# 查找包含 "chat" 的 token
./build/bin/llama-vocab-cli models/ggml-vocab-llama-spm.gguf find chat
```

## 注意事项

- 当词表缺少分词元数据（例如纯 JSON 词表）时，`tokenize`/`detokenize` 命令会提示无法执行。
- 如果给定的文件既不是 GGUF 也不是 JSON，程序会在两种加载方式之间尝试，并给出错误信息。

## 与其他程序联动

如果希望在其他项目中复用词表功能，可以链接 `llama-vocab-core` 静态库，并包含头文件 `llama-vocab-api.h`。该 API 提供一组 C 语言接口，便于在任意程序中加载词表并查看 token 信息。

### 构建静态库

执行 `cmake --build build --target llama-vocab-core` 后，会生成 `build/src/libllama-vocab-core.a`。同时，需要链接 `libggml` 以及 pthread 等依赖（与 `llama.cpp` 主库一致）。

### 典型集成步骤

1. 在源码中包含头文件：

    ```c
    #include "llama-vocab-api.h"
    ```

2. 创建上下文并加载词表：

    ```c
    struct llama_vocab_context * ctx = llama_vocab_context_create();
    if (!ctx) {
        /* 处理内存不足 */
    }

    if (!llama_vocab_context_load(ctx, "models/ggml-vocab-llama-spm.gguf")) {
        fprintf(stderr, "load failed: %s\n", llama_vocab_context_last_error(ctx));
        llama_vocab_context_destroy(ctx);
        return 1;
    }
    ```

3. 查询词表信息：

    ```c
    const int32_t n_tokens = llama_vocab_context_n_tokens(ctx);
    for (int32_t i = 0; i < n_tokens && i < 5; ++i) {
        const char * text = llama_vocab_context_token_text(ctx, i);
        float score = llama_vocab_context_token_score(ctx, i);
        printf("%d -> %s (%.3f)\n", i, text ? text : "<null>", score);
    }

    const bool has_tokenizer = llama_vocab_context_has_tokenizer(ctx);
    printf("has tokenizer: %s\n", has_tokenizer ? "yes" : "no");
    ```

4. 释放资源：

    ```c
    llama_vocab_context_destroy(ctx);
    ```

### 编译示例

假设源文件为 `example.c`，可执行文件输出到 `./example`：

```bash
cc example.c \
   -Iinclude \
   build/src/libllama-vocab-core.a \
   build/bin/libggml.a \
   -pthread -ldl -o example
```

根据平台环境，还需要链接 `-lm`、`-lc++` 等依赖，请参照项目主 README 中关于 ggml/llama 的链接说明。

欢迎根据需求扩展更多命令或输出格式。
