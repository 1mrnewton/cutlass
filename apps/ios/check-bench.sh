#!/bin/sh
# Check that a built Release app holds none of the test code that Debug
# builds are launched into with `-cutlass...` arguments. `-cutlassStayAwake`
# is the one argument a Release build takes.
#
#   apps/ios/check-bench.sh <path to ios.app>
set -eu

app=${1:?usage: $0 <path to ios.app>}
words=$(mktemp)
trap 'rm -f "$words"' EXIT
strings -a "$app/ios" >"$words"
grep -qx -e '-cutlassStayAwake' "$words" || { echo "-cutlassStayAwake is not in $app/ios, so its words cannot be read" >&2; exit 2; }
found=$(grep -E '^-cutlass[A-Za-z]+$' "$words" | grep -vx -e '-cutlassStayAwake' | sort -u || true)
[ -z "$found" ] || { echo "test code in $app takes:" $found; exit 1; }
echo "ok: no test code"
