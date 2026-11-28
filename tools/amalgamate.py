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

def bundle():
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

    # 3. Write true STB-style single header dist/ie.h
    with open("dist/ie.h", "w", encoding="utf-8") as out:
        out.write("/*\n * InferenceEngine - Single-Header Distribution (ie.h)\n")
        out.write(" * Zero-dependency, bit-exact INT8 inference and GEMM engine in C99.\n")
        out.write(" *\n")
        out.write(" * USAGE:\n")
        out.write(" *   In exactly ONE C or C++ source file, define IE_IMPLEMENTATION before including:\n")
        out.write(" *      #define IE_IMPLEMENTATION\n")
        out.write(" *      #include \"ie.h\"\n")
        out.write(" *   In all other files, simply include:\n")
        out.write(" *      #include \"ie.h\"\n")
        out.write(" */\n\n")
        out.write("#ifndef IE_AMALGAMATED_H\n#define IE_AMALGAMATED_H\n\n")
        out.write(header_content)
        out.write("\n#endif /* IE_AMALGAMATED_H */\n\n")
        out.write("#ifdef IE_IMPLEMENTATION\n")
        out.write("#ifndef IE_AMALGAMATED_C\n")
        out.write("#define IE_AMALGAMATED_C\n\n")
        out.write(impl_content)
        out.write("\n#endif /* IE_AMALGAMATED_C */\n")
        out.write("#endif /* IE_IMPLEMENTATION */\n")
    print("[amalgamate] Generated STB-style dist/ie.h")

    # 4. Write traditional dist/ie.c for multi-file workflows
    with open("dist/ie.c", "w", encoding="utf-8") as out:
        out.write("/*\n * InferenceEngine Single-Source Translation Unit (ie.c)\n")
        out.write(" * Compiles the implementation when not using #define IE_IMPLEMENTATION.\n */\n\n")
        out.write("#define IE_IMPLEMENTATION\n")
        out.write('#include "ie.h"\n')
    print("[amalgamate] Generated dist/ie.c")

if __name__ == "__main__":
    bundle()
