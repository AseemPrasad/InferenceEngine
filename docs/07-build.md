# 07 — Build System & Toolchains

## 1. Two Official Consumption Workflows

InferenceEngine supports two first-class consumption workflows depending on the user's project setup:

### Workflow 1: The "Drop-In" Single-File Distribution (Recommended for Simplicity)
No build system configuration required. Simply copy the amalgamated pair from `dist/`:
- `dist/ie.h`
- `dist/ie.c`

Compile with any standard C99 compiler:
```bash
# GCC or Clang
gcc -O3 main.c ie.c -lpthread -o my_app

# MSVC (Windows)
cl.exe /O2 main.c ie.c
```

To regenerate the amalgamated files from the modular sources:
```bash
python tools/amalgamate.py
```

---

### Workflow 2: Modular CMake Build (For Development & Benchmarking)
For contributors developing the engine or running full test and benchmark suites:

```bash
# Configure release build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DIE_ENABLE_TESTS=ON

# Compile all targets
cmake --build build -j

# Run the test suite
ctest --test-dir build --output-on-failure
```

---

## 2. CMake Options Reference

| Option | Default | Description |
| :--- | :--- | :--- |
| `CMAKE_BUILD_TYPE` | `Release` | Build mode (`Release`, `Debug`, `RelWithDebInfo`). |
| `IE_ENABLE_AVX2` | `ON` | Compiles x86 AVX2 SIMD source (`src/matmul_avx2.c`) with `-mavx2`. |
| `IE_ENABLE_TESTS` | `ON` | Registers the CTest test suite. |
| `IE_WERROR` | `ON` | Treats compiler warnings as fatal errors (`-Werror` or `/WX`). |
| `IE_ENABLE_ASAN` | `OFF` | Enables AddressSanitizer and UndefinedBehaviorSanitizer (GCC/Clang). |

---

## 3. Strict Compiler Warning Policy

InferenceEngine enforces a **zero-warnings policy**:
- **GCC / Clang**: `-Wall -Wextra -Wpedantic -Werror`
- **MSVC**: `/W4 /WX`
- Strict ANSI C99 compliance (`-std=c99`, extensions disabled).
