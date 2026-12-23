#!/bin/sh
# Name the calls in the Rust panics of an Android release's log.
#
# A release's library has no names in it, so the app's log (Logs/cutlass.log,
# shared from Settings) gives a panic's calls as addresses, after the address
# of one function, cutlass_logger::panic_mark. A call is as far from that
# function in every run, and in the copy of the library that kept its names.
#
#   apps/android/panic-names.sh cutlass.log libcutlass_ffi_bindings.so.sym
#
# The second file is the library with its names, for the processor the log
# came from: in the release's bundle (Cutlass.aab) under
# BUNDLE-METADATA/com.android.tools.build.debugsymbols/<abi>/, or the one
# build-rust.sh left in target/<triple>/release/.
#
# Needs an NDK, for llvm-nm and llvm-symbolizer: ANDROID_NDK_HOME, else the
# newest under the SDK, as build-rust.sh and Gradle choose it.
set -eu

if [ $# -ne 2 ]; then
	echo "usage: $0 <cutlass.log> <library with its names>" >&2
	exit 2
fi
log=$1
names=$2

ndk=${ANDROID_NDK_HOME:-}
if [ -z "$ndk" ]; then
	sdk=${ANDROID_HOME:-$HOME/Library/Android/sdk}
	ndk=$(ls -d "$sdk"/ndk/*/ 2>/dev/null | sort -t/ -k1,1 -V | tail -1)
fi
tools=$(ls -d "${ndk%/}"/toolchains/llvm/prebuilt/*/bin 2>/dev/null | head -1)
if [ -z "$tools" ]; then
	echo "no NDK found: set ANDROID_NDK_HOME" >&2
	exit 1
fi

mark=$("$tools/llvm-nm" --defined-only "$names" | awk '/cutlass_logger.*panic_mark/ { print $1; exit }')
if [ -z "$mark" ]; then
	echo "$names has no names in it (no cutlass_logger::panic_mark)" >&2
	exit 1
fi

# A record is one line of the log, its line ends written as \n.
grep ' panic ' "$log" | while IFS= read -r record; do
	at=
	printf '%s\n' "$record" | awk '{ gsub(/\\n/, "\n"); print }' | while IFS= read -r line; do
		case "$line" in
		*"cutlass_logger::panic_mark at 0x"*)
			at=${line##* at }
			printf '%s\n' "$line"
			;;
		*": "*"0x"*" - <unknown>")
			address=${line#*0x}
			address=0x${address%% *}
			if [ -n "$at" ]; then
				# One back: a call's address is where it returns to, which
				# for a call that never returns is the next function.
				inside=$(printf '0x%x' $((address - at + 0x$mark - 1)))
				name=$("$tools/llvm-symbolizer" --obj="$names" -f -C -p "$inside" | head -1)
				# With names but no line table, the place is ?? or line 0.
				case "$name" in
				*" at ??:"* | *":0:0") name=${name% at *} ;;
				esac
				case "$name" in
				"??"*) printf '%s\n' "$line" ;;
				*) printf '%s\n' "${line% - <unknown>} - $name" ;;
				esac
			else
				printf '%s\n' "$line"
			fi
			;;
		*) printf '%s\n' "$line" ;;
		esac
	done
	echo
done
