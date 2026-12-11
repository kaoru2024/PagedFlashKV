// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — canonical on-disk store layout.
//
// One store directory contains exactly two files: the pre-filled block file and
// its manifest. Every tool, test fixture and benchmark resolves these names
// through this header so an ingest from one binary is always readable by the
// other, and so every component can name a layout instead of describing one.
#pragma once

#include <filesystem>

#include "pfkv/types.hpp"

namespace pfkv {

inline constexpr const char* kStoreDataFile = "blocks.dat";
inline constexpr const char* kStoreManifestFile = "manifest.bin";

struct StorePaths {
  std::filesystem::path dir;
  std::filesystem::path data; // <dir>/blocks.dat
  std::filesystem::path manifest; // <dir>/manifest.bin
};

inline StorePaths store_paths(const std::filesystem::path& dir) {
  return StorePaths{dir, dir / kStoreDataFile, dir / kStoreManifestFile};
}

} // namespace pfkv
