#!/bin/sh
# The macOS release archive, built and tried: the release's `macos` job.
#   packaging/macos/build.sh [out-dir]     (default: $MAC_OUT, else dist)
set -eu
cd "$(dirname "$0")/../.."
OUT=${1:-${MAC_OUT:-dist}}
# Without debug info (the workspace profile keeps line tables for local profiling).
export CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_STRIP=debuginfo
cargo build --release --locked -p ultrafast
# It uses nothing that only this Mac has.
for b in ultrafast uf; do
  if otool -L "target/release/$b" | tail -n +2 | grep -vE '^\s+(/usr/lib/|/System/Library/)'; then
    echo "target/release/$b loads a library that isn't macOS's own" >&2; exit 1
  fi
done
packaging/dist.sh aarch64-apple-darwin target/release "$OUT"
x=$(mktemp -d)
trap 'rm -rf "$x"' EXIT
tar -xzf "$OUT"/ultrafast-*-aarch64-apple-darwin.tar.gz -C "$x"
ULTRAFAST_SLANG_FETCH=0 packaging/smoke.sh "$x"/ultrafast-*/uf
