#!/bin/sh
# Test the iOS app's plain Swift on the Mac: no Xcode project or simulator.
# Run from anywhere.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
xcrun --sdk macosx swiftc -O -parse-as-library \
	"$here/ios/StripCuts.swift" "$here/tests/strip_cuts.swift" -o "$out/strip_cuts"
"$out/strip_cuts"
