# llama-vocab-cli

`llama-vocab-cli` 是一个用于检视和调试 `llama.cpp` 词表（vocab）的命令行工具。它可以直接读取 GGUF 模型中的词表，也支持简单的 JSON 词表文件，便于快速了解 token 信息。该目录内已经内置词表解析实现，无需依赖项目其他模块。

## 目录结构

- `main.cpp`：命令行入口，实现参数解析与命令调度。
- `src/llama-vocab-core.cpp`：独立拷贝的词表加载与查询逻辑。
- `include/llama-vocab-api.h` / `include/llama.h`：供 CLI 使用的最小化 C 接口定义。

这些文件相互独立，可直接复制到其他项目中使用，避免与 `llama.cpp` 主工程的耦合。

## 编译

在项目根目录执行：

```bash
cmake -S . -B build
cmake --build build --target llama-vocab-cli
```

构建成功后，可执行文件位于 `build/bin/llama-vocab-cli`。

### 交叉编译

`llama-vocab-cli` 只依赖 C++17 标准库，跨平台构建主要取决于交叉工具链配置。常见方式：

  ```bash
  cmake -S . -B build-riscv64 \
        -DCMAKE_C_COMPILER=riscv64-unknown-linux-gnu-gcc \
        -DCMAKE_CXX_COMPILER=riscv64-unknown-linux-gnu-g++ \
        -DCMAKE_SYSTEM_NAME=Linux
  cmake --build build-riscv64 --target llama-vocab-cli
  ```

  若需要自定义 sysroot，可附带 `-DCMAKE_SYSROOT=/opt/riscv/sysroot`。

如需将产物安装到特定根目录，可额外设置 `CMAKE_INSTALL_PREFIX`，然后执行 `cmake --build <build-dir> --target install`。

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
- `tokenize [--add-special] [--parse-special] [--stdin] [-- text...]`：对给定文本执行最长匹配切分，并输出 token ID。
- `detokenize [--special] <id ...>`：将 token ID 序列还原成字符串，默认忽略控制类特殊 token，传入 `--special` 则原样保留。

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

# 对文本进行分词
./build/bin/llama-vocab-cli models/ggml-vocab-llama-spm.gguf tokenize "Hello world"

# 将 token ID 序列还原为文本
./build/bin/llama-vocab-cli models/ggml-vocab-llama-spm.gguf detokenize 10994 35 11526
```

## 注意事项

- 若词表缺少对应的字节 token，部分字符（例如空格或非 ASCII 字符）可能无法被切分，此时会提示缺失字节。
- 分词实现采用本地最长匹配策略，可能与模型实际分词略有差异，可用于快速检视 token 与文本的对应关系。
- 如果给定的文件既不是 GGUF 也不是 JSON，程序会在两种加载方式之间尝试，并给出错误信息。
- 由于词表实现已本地化，后续若同步 `llama.cpp` 主仓库的词表逻辑，请记得比较差异并手动更新 `tools/vocab-cli/src` 与 `include` 中的拷贝。

欢迎根据需求扩展更多命令或输出格式。
