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
  ULTRAFAST_SLANG_DIR=${MAC_KEEP:-${TMPDIR:-/tmp}}/slang-$version
  if [ ! -e "$ULTRAFAST_SLANG_DIR/whole" ]; then
    rm -rf "$ULTRAFAST_SLANG_DIR"
    mkdir -p "$ULTRAFAST_SLANG_DIR"
    curl -fsSL --retry 3 -o "$ULTRAFAST_SLANG_DIR/slang.tar.gz" \
      "https://github.com/shader-slang/slang/releases/download/v$version/slang-$version-macos-aarch64.tar.gz"
    tar -xzf "$ULTRAFAST_SLANG_DIR/slang.tar.gz" -C "$ULTRAFAST_SLANG_DIR"
    rm "$ULTRAFAST_SLANG_DIR/slang.tar.gz"
    touch "$ULTRAFAST_SLANG_DIR/whole"
  fi
fi
export ULTRAFAST_SLANG_DIR SLANG_DIR="$ULTRAFAST_SLANG_DIR"
sh examples/assets/make_test_video.sh
if [ $# != 0 ]; then
  exec cargo test --release "$@"
fi

# Everything, one test program after another. The project's Mac may stop this
# at any moment for a build that goes first and start it again on the same files
# (.github/actions/mac-mini): MAC_KEEP then says how each program ended that ran
# to its end, and the rest go on from there. A failure stays one.
cargo test --release --workspace --no-run
ends=${MAC_KEEP:-}
[ -n "$ends" ] || { ends=$(mktemp -d); trap 'rm -rf "$ends"' EXIT; }
touch "$ends/passed" "$ends/failed"
programs=$(cargo metadata --no-deps --format-version 1 | python3 -c '
import json, sys
names = {t["name"] for p in json.load(sys.stdin)["packages"] for t in p["targets"] if "test" in t["kind"]}
assert len(names) > 50, names
print(*(f"--test={n}" for n in sorted(names)))')
for p in --lib --bins --doc $programs; do
  if grep -qxe "$p" "$ends/passed"; then
    echo "== $p: passed before the stop"
  elif grep -qxe "$p" "$ends/failed"; then
    echo "== $p: FAILED before the stop"
  elif cargo test --release --workspace --no-fail-fast "$p"; then
    echo "$p" >> "$ends/passed"
  else
    # (Ended by the stop, or slowed by the build that asked for it? Then this
    # is gone too before it can say so.)
    [ -z "${MAC_KEEP:-}" ] || sleep 8
    echo "$p" >> "$ends/failed"
  fi
done
echo "$(wc -l < "$ends/passed" | tr -d ' ') test programs passed, $(wc -l < "$ends/failed" | tr -d ' ') failed"
sed 's/^/FAILED: /' "$ends/failed"
[ ! -s "$ends/failed" ]
