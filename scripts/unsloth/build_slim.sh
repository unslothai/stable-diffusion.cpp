#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright 2026-present the Unsloth AI Inc. team.

# libggml and libggml-base are built only to link against; only the ggml-cpu files ship.
set -euo pipefail
SRC="${1:?source}"; GGML="$(cd "${2:?llama.cpp source}/ggml" && pwd)"; mkdir -p "${3:?build folder}"; OUT="$(cd "$3" && pwd)"
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release)
# From ggml-patches/0014, absent from llama.cpp's header: direct CPU convolution is 3x faster than im2col.
flags=-DGGML_CPU_CONV_DIRECT_ROW_RUNS
if [ "${OS:-}" = Windows_NT ]; then
  GGML="$(cygpath -m "$GGML")"; OUT="$(cygpath -m "$OUT")"
  # With a dash: Git Bash rewrites /bigobj into a path.
  flags+=" -bigobj"
else
  # DT_RPATH, not RUNPATH, so this libggml wins over the folders Studio adds to the loader path.
  common+=(-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN')
  for kind in EXE SHARED MODULE; do common+=("-DCMAKE_${kind}_LINKER_FLAGS=-Wl,--disable-new-dtags,-s"); done
fi
if command -v ccache >/dev/null; then for l in C CXX CUDA; do common+=("-DCMAKE_${l}_COMPILER_LAUNCHER=ccache"); done; fi

# llama.cpp's ggml does not configure alone; arm64's SME variants need GCC 14.
printf 'cmake_minimum_required(VERSION 3.18)\nproject(ggml-only C CXX)\nadd_subdirectory("%s" ggml)\n' "$GGML" > "$OUT/CMakeLists.txt"
CC="${GGML_CC:-${CC:-}}" CXX="${GGML_CXX:-${CXX:-}}" cmake -S "$OUT" -B "$OUT/ggml" "${common[@]}" \
  -DCMAKE_INSTALL_PREFIX="$OUT/prefix" -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF \
  -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_LLAMAFILE=ON
cmake --build "$OUT/ggml" --target install

cmake -S "$SRC" -B "$OUT/sd" "${common[@]}" "-DCMAKE_CXX_FLAGS=$flags" \
  -DSD_USE_SYSTEM_GGML=ON -Dggml_DIR="$OUT/prefix/lib/cmake/ggml" -DSD_GGML_SOURCE_DIR="$GGML" \
  -DSD_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS:?}" -DSD_BUILD_SHARED_LIBS=ON \
  -DSD_SERVER_BUILD_FRONTEND=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF -DGIT_EXE= \
  -DSDCPP_BUILD_VERSION="${VERSION:?}" -DSDCPP_BUILD_COMMIT="${COMMIT:?}"
# A multi-arch nvcc file takes about 3 GB, the hosted runners have 16.
cmake --build "$OUT/sd" -j "${JOBS:-3}" --target sd-cli sd-server

mkdir -p "$OUT/bin"
shopt -s nullglob
cp "$OUT"/sd/bin/{sd-cli,sd-server}* "$OUT"/sd/bin/*stable-diffusion.{so,dll} "$OUT"/prefix/bin/*ggml-cpu*.{so,dll} "$OUT/bin/"
if [ "${OS:-}" = Windows_NT ]; then
  # vcomp140 for ggml-cpu*.dll: copied from the folder Microsoft allows to redistribute.
  cp "$(cygpath -u "${VCToolsRedistDir:?}")"/x64/Microsoft.VC*.OpenMP/vcomp140.dll "$OUT/bin/"
fi
ls -la "$OUT/bin"
