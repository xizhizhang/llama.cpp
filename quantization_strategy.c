
#include <stdio.h>
#include <string.h>
#include <stdbool.h>

// Represents the overall quantization level of a GGUF file.
// We are only interested in the mixed-precision K-quants here.
typedef enum {
    MOSTLY_Q4_K_M,
    MOSTLY_Q5_K_M,
    MOSTLY_IQ2_M,
    MOSTLY_IQ3_M,
} LlamaFileType;

// Represents the actual quantization type applied to a tensor.
typedef enum {
    // K-quants
    Q4_K,
    Q5_K,
    Q6_K,
    // IQ quants
    IQ2_S,
    IQ3_S,
    IQ4_NL,
    // Error/Unknown type
    UNKNOWN_TYPE
} GGMLQuantizationType;

// Helper function to convert a GGMLQuantizationType enum to a human-readable string.
const char* ggml_quant_type_to_string(GGMLQuantizationType qtype) {
    switch (qtype) {
        case Q4_K:    return "Q4_K";
        case Q5_K:    return "Q5_K";
        case Q6_K:    return "Q6_K";
        case IQ2_S:   return "IQ2_S";
        case IQ3_S:   return "IQ3_S";
        case IQ4_NL:  return "IQ4_NL";
        default:      return "UNKNOWN";
    }
}

// Helper function to convert a LlamaFileType enum to a human-readable string.
const char* llama_file_type_to_string(LlamaFileType ftype) {
    switch (ftype) {
        case MOSTLY_Q4_K_M: return "MOSTLY_Q4_K_M";
        case MOSTLY_Q5_K_M: return "MOSTLY_Q5_K_M";
        case MOSTLY_IQ2_M:  return "MOSTLY_IQ2_M";
        case MOSTLY_IQ3_M:  return "MOSTLY_IQ3_M";
        default:            return "UNKNOWN";
    }
}

/**
 * @brief Determines the specific quantization type for a tensor based on its name and the overall file strategy.
 *
 * This function encapsulates the mixed-precision logic from llama.cpp's conversion scripts.
 * It checks the tensor name for specific substrings to decide whether to use a higher or lower
 * precision quantization type within the chosen mixed-precision scheme.
 *
 * @param tensor_name The name of the tensor (e.g., "blk.15.ffn_down.weight").
 * @param ftype The overall quantization strategy for the file (e.g., MOSTLY_Q4_K_M).
 * @return The specific GGMLQuantizationType to be used for this tensor.
 */
GGMLQuantizationType get_quantization_type(const char *tensor_name, LlamaFileType ftype) {
    switch (ftype) {
        case MOSTLY_Q4_K_M:
            // For Q4_K_M, tensors considered "less important" are quantized with Q4_K.
            // These are typically the value projection in attention and parts of the feed-forward network.
            // All other tensors get the higher-precision Q6_K.
            if (strstr(tensor_name, "ffn_down") != NULL ||
                strstr(tensor_name, "ffn_gate") != NULL ||
                strstr(tensor_name, "attn_v")   != NULL) {
                return Q4_K;
            } else {
                return Q6_K;
            }

        case MOSTLY_Q5_K_M:
            // The logic is identical to Q4_K_M, but the lower-precision type is Q5_K.
            if (strstr(tensor_name, "ffn_down") != NULL ||
                strstr(tensor_name, "ffn_gate") != NULL ||
                strstr(tensor_name, "attn_v")   != NULL) {
                return Q5_K;
            } else {
                return Q6_K;
            }

        case MOSTLY_IQ2_M:
            // For IQ2_M, the logic is slightly different.
            // Only attn_v and ffn_down are quantized with the lower-precision IQ2_S.
            if (strstr(tensor_name, "attn_v")   != NULL ||
                strstr(tensor_name, "ffn_down") != NULL) {
                return IQ2_S;
            } else {
                return IQ3_S;
            }

        case MOSTLY_IQ3_M:
            // For IQ3_M, the logic is the same as IQ2_M, but with different types.
            if (strstr(tensor_name, "attn_v")   != NULL ||
                strstr(tensor_name, "ffn_down") != NULL) {
                return IQ3_S;
            } else {
                return IQ4_NL;
            }

        default:
            return UNKNOWN_TYPE;
    }
}

// Main function to demonstrate and test the quantization strategy logic.
int main() {
    // A list of typical tensor names found in transformer models.
    const char* tensor_names[] = {
        "token_embd.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",      // Should be lower precision
        "blk.0.attn_output.weight",
        "blk.15.ffn_norm.weight",
        "blk.15.ffn_gate.weight",   // Should be lower precision for K_M
        "blk.15.ffn_up.weight",
        "blk.31.ffn_down.weight",   // Should be lower precision
        "output_norm.weight",
        "output.weight"
    };
    int num_tensors = sizeof(tensor_names) / sizeof(tensor_names[0]);

    // A list of the mixed-precision strategies we want to test.
    LlamaFileType strategies[] = {
        MOSTLY_Q4_K_M,
        MOSTLY_Q5_K_M,
        MOSTLY_IQ2_M,
        MOSTLY_IQ3_M
    };
    int num_strategies = sizeof(strategies) / sizeof(strategies[0]);

    printf("--- Testing llama.cpp Mixed-Precision Quantization Logic ---

");

    // Iterate over each strategy and apply it to all sample tensor names.
    for (int i = 0; i < num_strategies; i++) {
        LlamaFileType current_strategy = strategies[i];
        printf("Testing Strategy: %s
", llama_file_type_to_string(current_strategy));
        printf("--------------------------------------------------------
");

        for (int j = 0; j < num_tensors; j++) {
            const char* current_tensor = tensor_names[j];
            GGMLQuantizationType q_type = get_quantization_type(current_tensor, current_strategy);
            printf("Tensor: %-32s -> Quant Type: %s
", current_tensor, ggml_quant_type_to_string(q_type));
        }
        printf("
");
    }

    return 0;
}
