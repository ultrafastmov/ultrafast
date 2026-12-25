#!/bin/sh
# The formula exactly as it will be published, pointed at the macOS archive
# just built, installed with brew, tested and audited: the release's
# `homebrew-macos` job. It installs into the `brew` on PATH: use one that may
# be thrown away.
#   packaging/macos/homebrew-check.sh [dir with the archive]     (default: $MAC_IN)
set -eu
cd "$(dirname "$0")/../.."
IN=$(cd "${1:-${MAC_IN:?the folder with the archive}}" && pwd)
dist=$(mktemp -d)
trap 'rm -rf "$dist"' EXIT
cp "$IN"/ultrafast-*-aarch64-apple-darwin.tar.gz* "$dist"
# The formula names the Linux archive too. It isn't here (its own job checks
# it) and nothing on a Mac reads it, so its sum is made up.
for f in "$dist"/*.tar.gz.sha256; do
  linux=$(basename "$f" | sed s/aarch64-apple-darwin/x86_64-unknown-linux-gnu/)
  printf '%064d  %s\n' 0 "${linux%.sha256}" > "$dist/$linux"
done
brew tap-new --no-git ultrafastmov/tap
packaging/homebrew/formula.sh "$dist" "file://$dist" > "$(brew --repository)/Library/Taps/ultrafastmov/homebrew-tap/Formula/ultrafast.rb"
brew install ultrafastmov/tap/ultrafast
brew test ultrafastmov/tap/ultrafast
brew audit --strict ultrafastmov/tap/ultrafast
[ "$(command -v uf)" = "$(brew --prefix)/bin/uf" ]
uf --version
ULTRAFAST_SLANG_FETCH=0 packaging/smoke.sh "$(brew --prefix)/bin/uf"
