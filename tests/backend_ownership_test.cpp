// A CPU backend owns one scratch buffer that every graph computed on it uses. The transformer (main thread) and the
// decoder (decode thread) compute at the same time in the async streaming path, so two components must never share
// a CPU backend. GPU backends may still be shared. This test needs no model files.
#include "gguf_loader.h"

#include <iostream>
#include <string>

int main() {
    std::string error;
    ggml_backend_t a = qwen3_tts::init_preferred_backend("backend_ownership_test_a", &error);
    ggml_backend_t b = qwen3_tts::init_preferred_backend("backend_ownership_test_b", &error);
    if (!a || !b) {
        std::cerr << "backend init failed: " << error << "\n";
        return 1;
    }

    const bool is_cpu = ggml_backend_dev_type(ggml_backend_get_device(a)) == GGML_BACKEND_DEVICE_TYPE_CPU;
    int rc = 0;
    if (is_cpu && a == b) {
        std::cerr << "FAIL: two components share one CPU backend (and one scratch buffer)\n";
        rc = 1;
    }

    qwen3_tts::release_preferred_backend(a);
    qwen3_tts::release_preferred_backend(b);
    if (rc == 0) {
        std::cout << "ok (" << (is_cpu ? "cpu: separate backends" : "gpu: shared backend allowed") << ")\n";
    }
    return rc;
}
