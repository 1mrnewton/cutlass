#!/bin/sh
# CI's device tests, on the device that is up: all of them, then the calls,
# callbacks, edits, playback and exports once more on code R8 has shrunk by
# the release's rules.
set -eu

cd "$(dirname "$0")"
./gradlew --no-daemon connectedDebugAndroidTest
package=com.scytheralpha.cutlass_android
./gradlew --no-daemon -Pshrunk connectedBenchmarkAndroidTest \
	"-Pandroid.testInstrumentationRunnerArguments.class=$package.RustBridgeTest,$package.EditorFlowTest,$package.ClipEditsTest,$package.PlaybackTest,$package.GesturesTest"
