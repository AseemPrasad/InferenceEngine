#!/usr/bin/env python3
"""
amalgamate.py - Generate single-file distributions for InferenceEngine.

Combines all headers into `dist/ie.h` and all C implementations into `dist/ie.c`,
producing a zero-dependency, drop-in pair of files like SQLite or stb libraries.
Namespaces static helpers per file to prevent collisions when merged into a single translation unit.
"""

import os
import re

HEADERS = [
    "include/ie_timer.h",
    "include/cpu_features.h",
    "include/thread_pool.h",
    "include/tensor.h",
    "include/quantization.h",
    "include/matmul.h",
    "include/layer.h",
    "include/model.h",
    "include/inference.h",
    "include/tiny_model.h"
]

SOURCES = [
    ("src/ie_simd.c", "simd"),
    ("src/ie_cpu.c", "cpu"),
    ("src/cpu_features.c", "feat"),
    ("src/thread_pool.c", "pool"),
    ("src/tensor.c", "tensor"),
    ("src/quantize.c", "quant"),
    ("src/matmul_scalar.c", "m_scalar"),
    ("src/matmul_int8_scalar.c", "m_i8"),
    ("src/matmul_blocked.c", "m_blk"),
    ("src/matmul_avx2.c", "m_avx2"),
    ("src/matmul_neon.c", "m_neon"),
    ("src/matmul_multithreaded.c", "m_th"),
    ("src/model.c", "model"),
    ("src/inference.c", "inf"),
    ("models/tiny_model.c", "tiny")
]

# Static helper functions that appear across multiple files
COLLISION_SYMBOLS = [
    "round_away", "requant_int8", "is_plain_positive", "tile_end",
    "aligned_scratch", "dup_str", "I8_WARN", "MODEL_WARN"
]

def bundle(check_only=False):
    os.makedirs("dist", exist_ok=True)
    
    # 1. Prepare header text
    header_lines = []
    for h in HEADERS:
        if not os.path.exists(h):
            continue
        header_lines.append(f"\n/* --- Begin {h} --- */\n")
        with open(h, "r", encoding="utf-8") as f:
            for line in f:
                if re.match(r'^\s*#\s*include\s*["<](tensor|quantization|matmul|layer|model|inference|cpu_features|thread_pool|ie_timer|tiny_model)\.h[">]', line):
                    continue
                header_lines.append(line)
        header_lines.append(f"\n/* --- End {h} --- */\n")
    header_content = "".join(header_lines)

    # 2. Prepare implementation text
    impl_lines = []
    for s, prefix in SOURCES:
        if not os.path.exists(s):
            continue
        impl_lines.append(f"\n/* --- Begin {s} --- */\n")
        with open(s, "r", encoding="utf-8") as f:
            content = f.read()
            # Strip local header includes
            content = re.sub(r'^\s*#\s*include\s*["<](tensor|quantization|matmul|layer|model|inference|cpu_features|thread_pool|ie_timer|tiny_model)\.h[">]', '', content, flags=re.MULTILINE)
            # Namespace collision static helpers
            for sym in COLLISION_SYMBOLS:
                content = re.sub(r'\b' + sym + r'\b', f"{prefix}_{sym}", content)
            impl_lines.append(content)
        impl_lines.append(f"\n/* --- End {s} --- */\n")
    impl_content = "".join(impl_lines)

    # 3. Generate content for dist/ie.h
    new_header = (
        "/*\n * InferenceEngine - Single-Header Distribution (ie.h)\n"
        " * Zero-dependency, bit-exact INT8 inference and GEMM engine in C99.\n"
        " *\n"
        " * USAGE:\n"
        " *   In exactly ONE C or C++ source file, define IE_IMPLEMENTATION before including:\n"
        " *      #define IE_IMPLEMENTATION\n"
        " *      #include \"ie.h\"\n"
        " *   In all other files, simply include:\n"
        " *      #include \"ie.h\"\n"
        " */\n\n"
        "#ifndef IE_AMALGAMATED_H\n#define IE_AMALGAMATED_H\n\n"
        + header_content +
        "\n#endif /* IE_AMALGAMATED_H */\n\n"
        "#ifdef IE_IMPLEMENTATION\n"
        "#ifndef IE_AMALGAMATED_C\n"
        "#define IE_AMALGAMATED_C\n\n"
        + impl_content +
        "\n#endif /* IE_AMALGAMATED_C */\n"
        "#endif /* IE_IMPLEMENTATION */\n"
    )

    # 4. Generate content for dist/ie.c
    new_c = (
        "/*\n * InferenceEngine Single-Source Translation Unit (ie.c)\n"
        " * Compiles the implementation when not using #define IE_IMPLEMENTATION.\n */\n\n"
        "#define IE_IMPLEMENTATION\n"
        '#include "ie.h"\n'
    )

    if check_only:
        h_match = False
        c_match = False
        if os.path.exists("dist/ie.h"):
            with open("dist/ie.h", "r", encoding="utf-8") as f:
                h_match = (f.read() == new_header)
        if os.path.exists("dist/ie.c"):
            with open("dist/ie.c", "r", encoding="utf-8") as f:
                c_match = (f.read() == new_c)

        if h_match and c_match:
            print("[amalgamate] Verification PASSED: dist/ie.h and dist/ie.c are perfectly in sync.")
            return True
        else:
            print("[amalgamate] ERROR: Amalgamation drift detected! dist/ is out of date with src/ and include/.")
            print("[amalgamate] Run 'python tools/amalgamate.py' to regenerate distribution files.")
            return False

    with open("dist/ie.h", "w", encoding="utf-8") as out:
        out.write(new_header)
    print("[amalgamate] Generated STB-style dist/ie.h")

    with open("dist/ie.c", "w", encoding="utf-8") as out:
        out.write(new_c)
    print("[amalgamate] Generated dist/ie.c")
    return True

if __name__ == "__main__":
    import sys
    check_mode = ("--check" in sys.argv)
    success = bundle(check_only=check_mode)
    if check_mode and not success:
        sys.exit(1)
