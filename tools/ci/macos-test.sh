#!/bin/sh
# Every test on a Mac, on its GPU: what CI runs before a release. Needs Rust
# and ffmpeg; fetches Slang once (its place: ULTRAFAST_SLANG_DIR, if set).
#   tools/ci/macos-test.sh [cargo test arguments]
#   tools/ci/macos-test.sh -p ultrafast-render --test canvas
set -eu
cd "$(dirname "$0")/../.."
# Release speed without the release build's thin LTO and debug info, which cost
# most of the build time for every test binary and change no results.
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_DEBUG=0
if [ -z "${ULTRAFAST_SLANG_DIR:-}" ]; then
  version=$(sed -n 's/^pub const SLANG_VERSION: &str = "\(.*\)";$/\1/p' crates/ultrafast-shaderc/src/lib.rs)
  ULTRAFAST_SLANG_DIR=${TMPDIR:-/tmp}/slang-$version
  if [ ! -d "$ULTRAFAST_SLANG_DIR/lib" ]; then
    mkdir -p "$ULTRAFAST_SLANG_DIR"
    curl -fsSL --retry 3 "https://github.com/shader-slang/slang/releases/download/v$version/slang-$version-macos-aarch64.tar.gz" |
      tar -xz -C "$ULTRAFAST_SLANG_DIR"
  fi
fi
export ULTRAFAST_SLANG_DIR SLANG_DIR="$ULTRAFAST_SLANG_DIR"
sh examples/assets/make_test_video.sh
[ $# != 0 ] || set -- --workspace --no-fail-fast
cargo test --release "$@"
