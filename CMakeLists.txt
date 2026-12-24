cmake_minimum_required(VERSION 3.20)

set(CORROSION_VERBOSE_OUTPUT ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Propagate arch to rust build for CI
set(Rust_CARGO_TARGET "")
if("${OS_NAME}" STREQUAL "linux")
    if ("${OS_ARCH}" STREQUAL "arm64")
        set(Rust_CARGO_TARGET "aarch64-unknown-linux-gnu")
    elseif("${CMAKE_CXX_COMPILER}" MATCHES "aarch64")
        set(Rust_CARGO_TARGET "aarch64-unknown-linux-gnu")
    else()
        # musl: take it from the CI's DUCKDB_PLATFORM (e.g. linux_amd64_musl), or
        # detect a musl libc for local builds. Don't infer it from the installed
        # rustup targets: rust-toolchain.toml installs the musl target everywhere.
        if(DEFINED ENV{DUCKDB_PLATFORM})
            string(FIND "$ENV{DUCKDB_PLATFORM}" "musl" MUSL_TARGET_FOUND)
        elseif(EXISTS "/lib/ld-musl-x86_64.so.1")
            set(MUSL_TARGET_FOUND 0)
        else()
            set(MUSL_TARGET_FOUND -1)
        endif()
        if(NOT MUSL_TARGET_FOUND EQUAL -1)
            set(Rust_CARGO_TARGET "x86_64-unknown-linux-musl")
        else()
            set(Rust_CARGO_TARGET "x86_64-unknown-linux-gnu")
        endif()
    endif()
elseif("${OS_NAME}" STREQUAL "osx")
    if ("${OSX_BUILD_ARCH}" STREQUAL "arm64")
        set(Rust_CARGO_TARGET "aarch64-apple-darwin")
    elseif ("${OSX_BUILD_ARCH}" STREQUAL "x86_64")
        set(Rust_CARGO_TARGET "x86_64-apple-darwin")
    elseif ("${OS_ARCH}" STREQUAL "arm64")
        set(Rust_CARGO_TARGET "aarch64-apple-darwin")
    endif()
elseif(WIN32)
    if (MINGW AND "${OS_ARCH}" STREQUAL "arm64")
        set(Rust_CARGO_TARGET "aarch64-pc-windows-gnu")
    elseif (MINGW AND "${OS_ARCH}" STREQUAL "amd64")
        set(Rust_CARGO_TARGET "x86_64-pc-windows-gnu")
    elseif (MSVC AND "${OS_ARCH}" STREQUAL "arm64")
        set(Rust_CARGO_TARGET "aarch64-pc-windows-msvc")
    elseif (MSVC AND "${OS_ARCH}" STREQUAL "amd64")
        set(Rust_CARGO_TARGET "x86_64-pc-windows-msvc")
    endif()
endif()

# WASM only when actually building with Emscripten (the target merely being
# installed in rustup must not switch native builds to wasm).
if (EMSCRIPTEN)
    set(Rust_CARGO_TARGET "wasm32-unknown-emscripten")
endif()

message(STATUS "Rust_CARGO_TARGET: ${Rust_CARGO_TARGET}")
message(STATUS "OS_NAME: ${OS_NAME}")
message(STATUS "OS_ARCH: ${OS_ARCH}")

# WASM builds use a pinned Rust toolchain, installed here with rustup: the
# wasm jobs of extension-ci-tools (and so of the community-extensions CI)
# bring their own rustc, which for v1.5.6 is 1.86, older than the 1.88 the
# PerpetualBooster kinds need (#84). As in anofox-forecast. Configure with
# -DANOFOX_WASM_RUST_TOOLCHAIN= to use the default toolchain.
set(ANOFOX_WASM_RUST_TOOLCHAIN "1.96.0" CACHE STRING
    "Rust toolchain for WASM builds (empty: the default toolchain)")
if(EMSCRIPTEN AND NOT "${ANOFOX_WASM_RUST_TOOLCHAIN}" STREQUAL "")
    find_program(ANOFOX_RUSTUP rustup HINTS "$ENV{CARGO_HOME}/bin" "$ENV{HOME}/.cargo/bin")
    if(NOT ANOFOX_RUSTUP)
        message(FATAL_ERROR "rustup not found: it installs Rust ${ANOFOX_WASM_RUST_TOOLCHAIN} for the WASM build "
                            "(or configure with -DANOFOX_WASM_RUST_TOOLCHAIN= for the default toolchain)")
    endif()
    # A no-op when the toolchain and target are installed already.
    execute_process(
        COMMAND "${ANOFOX_RUSTUP}" toolchain install "${ANOFOX_WASM_RUST_TOOLCHAIN}"
                --profile minimal --target wasm32-unknown-emscripten
        RESULT_VARIABLE ANOFOX_RUSTUP_RESULT
        OUTPUT_VARIABLE ANOFOX_RUSTUP_OUTPUT
        ERROR_VARIABLE ANOFOX_RUSTUP_OUTPUT)
    if(NOT ANOFOX_RUSTUP_RESULT EQUAL 0)
        message(FATAL_ERROR "Could not install Rust ${ANOFOX_WASM_RUST_TOOLCHAIN} for the WASM build:\n${ANOFOX_RUSTUP_OUTPUT}")
    endif()
    set(Rust_TOOLCHAIN "${ANOFOX_WASM_RUST_TOOLCHAIN}" CACHE STRING "Rust toolchain used by Corrosion" FORCE)
    message(STATUS "WASM build: Rust ${ANOFOX_WASM_RUST_TOOLCHAIN}")
endif()

# Fetch Corrosion for Rust integration
# Disable vcpkg for Corrosion's internal CMake to avoid toolchain conflicts
include(FetchContent)

FetchContent_Declare(
    Corrosion
    GIT_REPOSITORY https://github.com/corrosion-rs/corrosion.git
    GIT_TAG v0.5.2
)
# Set any global configuration variables such as `Rust_TOOLCHAIN` before this line!
FetchContent_MakeAvailable(Corrosion)

# Import the Rust FFI crate
corrosion_import_crate(
    MANIFEST_PATH "${CMAKE_CURRENT_SOURCE_DIR}/crates/anofox-ml-ffi/Cargo.toml"
    CRATES "anofox_ml_ffi"
)

# A DuckDB-Wasm extension is a side module, so everything linked into it must
# be position independent: the C code the Rust crates compile with `cc`
# (zstd) included (wasm-ld: "relocation R_WASM_MEMORY_ADDR_SLEB cannot be
# used against symbol ...; recompile with -fPIC").
if(EMSCRIPTEN)
    corrosion_add_target_rustflags(anofox_ml_ffi -Crelocation-model=pic)
    corrosion_set_env_vars(anofox_ml_ffi "CFLAGS_wasm32_unknown_emscripten=-fPIC"
                                          "CXXFLAGS_wasm32_unknown_emscripten=-fPIC")
endif()

# Set extension name here
set(TARGET_NAME anofox_ml)
set(EXTENSION_NAME ${TARGET_NAME}_extension)
set(LOADABLE_EXTENSION_NAME ${TARGET_NAME}_loadable_extension)

project(${TARGET_NAME})

# --- Telemetry (disabled on MinGW and WASM) ---
# MinGW: vcpkg cannot build OpenSSL there.
# WASM: the telemetry load event is a raw HTTPS request, which DuckDB-Wasm
# has no socket layer for (as in anofox-statistics).
if(NOT MINGW AND NOT EMSCRIPTEN)
    find_package(OpenSSL REQUIRED)

    add_library(posthog_telemetry_obj OBJECT
        ${CMAKE_CURRENT_SOURCE_DIR}/posthog-telemetry/src/telemetry.cpp
    )

    target_include_directories(posthog_telemetry_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/posthog-telemetry/include
        ${CMAKE_CURRENT_SOURCE_DIR}/duckdb/src/include
        ${CMAKE_CURRENT_SOURCE_DIR}/duckdb/third_party
        ${CMAKE_CURRENT_SOURCE_DIR}/duckdb/third_party/httplib
        ${OPENSSL_INCLUDE_DIR}
    )

    target_compile_features(posthog_telemetry_obj PUBLIC cxx_std_17)
    target_compile_definitions(posthog_telemetry_obj PRIVATE ANOFOX_TELEMETRY_ENABLED)
    set(ANOFOX_TELEMETRY_ENABLED ON)
else()
    message(STATUS "Telemetry disabled (MinGW or WASM)")
    set(ANOFOX_TELEMETRY_ENABLED OFF)
endif()

include_directories(src/include)

# Extension source files
set(EXTENSION_SOURCES
    src/anofox_ml_extension.cpp
    src/functions/ml_functions.cpp
    src/functions/ml_metrics.cpp
    src/functions/ml_cv.cpp
    src/functions/ml_macros.cpp
    src/functions/ml_text.cpp
    src/functions/ml_stats.cpp
    src/functions/ml_impute.cpp
)

# Build static extension
build_static_extension(${TARGET_NAME} ${EXTENSION_SOURCES})

# Build loadable extension
build_loadable_extension(${TARGET_NAME} " " ${EXTENSION_SOURCES})

# posthog-telemetry reads the machine id from the IORegistry on macOS, which
# needs IOKit and CoreFoundation linked explicitly.
# DuckDB 2.0's httplib loads the system certificates through the Security
# framework (SecTrustSettingsCopyCertificates).
if(APPLE AND ANOFOX_TELEMETRY_ENABLED)
    target_link_libraries(${EXTENSION_NAME} "-framework IOKit" "-framework CoreFoundation" "-framework Security")
    target_link_libraries(${LOADABLE_EXTENSION_NAME} "-framework IOKit" "-framework CoreFoundation" "-framework Security")
endif()

# Make the Rust staticlib's hand-written asm kernels local symbols (#68).
#
# private-gemm-x86 (faer's GEMM backend) emits its kernels with global_asm! as
# default-visibility global symbols (gemm_v0_*) that tail-jump to each other
# with a private register convention (live state in scratch registers such as
# r10/r11 across the jumps).
# When the static extension is linked into a shared libduckdb.so, those
# symbols are exported and preemptible, so the linker routes the jumps through
# the PLT. The first jump then goes through the dynamic loader's lazy-binding
# resolver, which only preserves the SysV argument registers, and the kernels
# continue with clobbered registers (LD_BIND_NOW=1 avoids the crash): wrong results or a segfault in
# private_gemm_x86::pack_lhs (#68; upstream sarah-quinones/gemm-x64-v2#4).
# Executables and the loadable extension (-Wl,--exclude-libs,ALL) bind the
# symbols locally and are not affected.
# Localizing the symbols in a copy of the archive makes the jumps direct
# wherever the library ends up. pulp's libpulp_v* asm symbols get the same
# treatment. All of these are defined and referenced in the single LTO object
# of the staticlib, so making them local cannot break cross-object references.
set(ANOFOX_ML_FFI_LIB anofox_ml_ffi-static)
if(UNIX AND NOT APPLE AND NOT EMSCRIPTEN AND CMAKE_OBJCOPY)
    set(ANOFOX_ML_FFI_LOCAL_ARCHIVE "${CMAKE_CURRENT_BINARY_DIR}/libanofox_ml_ffi_local.a")
    add_custom_command(
        OUTPUT "${ANOFOX_ML_FFI_LOCAL_ARCHIVE}"
        COMMAND "${CMAKE_OBJCOPY}" --wildcard
                "--localize-symbol=gemm_v[0-9]*_*"
                "--localize-symbol=libpulp_v[0-9]*_*"
                "$<TARGET_FILE:anofox_ml_ffi-static>" "${ANOFOX_ML_FFI_LOCAL_ARCHIVE}"
        DEPENDS "$<TARGET_FILE:anofox_ml_ffi-static>"
        COMMENT "Localizing asm kernel symbols in libanofox_ml_ffi.a"
        VERBATIM
    )
    add_custom_target(anofox_ml_ffi_localize DEPENDS "${ANOFOX_ML_FFI_LOCAL_ARCHIVE}")
    add_dependencies(anofox_ml_ffi_localize cargo-build_anofox_ml_ffi)

    add_library(anofox_ml_ffi_local STATIC IMPORTED GLOBAL)
    set_target_properties(anofox_ml_ffi_local PROPERTIES
        IMPORTED_LOCATION "${ANOFOX_ML_FFI_LOCAL_ARCHIVE}"
        INTERFACE_LINK_LIBRARIES "$<TARGET_PROPERTY:anofox_ml_ffi-static,INTERFACE_LINK_LIBRARIES>"
    )
    add_dependencies(anofox_ml_ffi_local anofox_ml_ffi_localize)
    set(ANOFOX_ML_FFI_LIB anofox_ml_ffi_local)
endif()

# Link to Rust library
target_link_libraries(${EXTENSION_NAME} ${ANOFOX_ML_FFI_LIB})
target_link_libraries(${LOADABLE_EXTENSION_NAME} ${ANOFOX_ML_FFI_LIB})

# Telemetry header is always needed (provides no-op stubs when telemetry is disabled)
target_include_directories(${EXTENSION_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/posthog-telemetry/include)
target_include_directories(${LOADABLE_EXTENSION_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/posthog-telemetry/include)

# Add telemetry objects and OpenSSL linking (when available)
if(ANOFOX_TELEMETRY_ENABLED)
    target_sources(${EXTENSION_NAME} PRIVATE $<TARGET_OBJECTS:posthog_telemetry_obj>)
    target_sources(${LOADABLE_EXTENSION_NAME} PRIVATE $<TARGET_OBJECTS:posthog_telemetry_obj>)

    target_link_libraries(${EXTENSION_NAME} OpenSSL::SSL OpenSSL::Crypto)
    target_link_libraries(${LOADABLE_EXTENSION_NAME} OpenSSL::SSL OpenSSL::Crypto)

    target_compile_definitions(${EXTENSION_NAME} PRIVATE ANOFOX_TELEMETRY_ENABLED)
    target_compile_definitions(${LOADABLE_EXTENSION_NAME} PRIVATE ANOFOX_TELEMETRY_ENABLED)
endif()

# Link Windows system libraries
if(WIN32)
    # bcrypt: required by Rust's getrandom crate
    target_link_libraries(${EXTENSION_NAME} bcrypt)
    target_link_libraries(${LOADABLE_EXTENSION_NAME} bcrypt)
    if(ANOFOX_TELEMETRY_ENABLED)
        # iphlpapi: required by telemetry GetAdaptersInfo
        target_link_libraries(${EXTENSION_NAME} iphlpapi)
        target_link_libraries(${LOADABLE_EXTENSION_NAME} iphlpapi)
    endif()
endif()

# Install
install(
    TARGETS ${EXTENSION_NAME}
    EXPORT "${DUCKDB_EXPORT_SET}"
    LIBRARY DESTINATION "${INSTALL_LIB_DIR}"
    ARCHIVE DESTINATION "${INSTALL_LIB_DIR}"
)
