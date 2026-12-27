#!/bin/sh
# Run a command with a fresh Android emulator of its own up, and take the
# emulator down after.
#
#   apps/android/on-emulator.sh 35 ./gradlew connectedDebugAndroidTest
#
# The number is the Android API level; the command runs in apps/android. For
# a computer a person works on, as CI's own Mac is: the virtual device is
# made in a temporary folder and nothing in the SDK is changed. Gradle runs
# device tests on every device it finds, and they replace the Cutlass
# installed there, so ANDROID_SERIAL names this emulator alone: a phone
# plugged in meanwhile is left as it is.
#
# Needs ANDROID_HOME, with the emulator and the system image installed.
set -eu

api=$1
shift
here=$(cd "$(dirname "$0")" && pwd)
: "${ANDROID_HOME:?set it to the Android SDK}"
adb=$ANDROID_HOME/platform-tools/adb
case "$(uname -m)" in
arm64 | aarch64) abi=arm64-v8a ;;
*) abi=x86_64 ;;
esac
image="system-images;android-$api;google_apis;$abi"
if [ ! -d "$ANDROID_HOME/system-images/android-$api/google_apis/$abi" ]; then
	echo "the emulator's image is missing; install it with: sdkmanager '$image'" >&2
	exit 1
fi

# A port no other emulator has: each takes an even one and the next.
port=5590
while "$adb" devices | grep -q "^emulator-${port}[[:space:]]" || nc -z 127.0.0.1 "$port" 2>/dev/null; do
	port=$((port + 2))
	if [ "$port" -gt 5680 ]; then
		echo "no port is free for an emulator" >&2
		exit 1
	fi
done

home=$(mktemp -d)
pid=
finish() {
	# Only while our own is up: once it has gone, its port may be another's.
	if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
		"$adb" -s "emulator-$port" emu kill >/dev/null 2>&1 || true
		for _ in 1 2 3 4 5 6 7 8 9 10; do
			kill -0 "$pid" 2>/dev/null || break
			sleep 1
		done
		kill -9 "$pid" 2>/dev/null || true
	fi
	rm -rf "$home"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP

ANDROID_AVD_HOME=$home
ANDROID_SERIAL=emulator-$port
export ANDROID_AVD_HOME ANDROID_SERIAL
echo no | "$ANDROID_HOME/cmdline-tools/latest/bin/avdmanager" --silent create avd --name tests --package "$image" >/dev/null
"$ANDROID_HOME/emulator/emulator" -avd tests -port "$port" -no-window -no-audio -no-boot-anim -no-snapshot \
	-gpu swiftshader_indirect -camera-back none -cores 4 -memory 4096 >"$home/log" 2>&1 &
pid=$!

tries=0
until [ "$("$adb" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = 1 ]; do
	tries=$((tries + 1))
	if [ "$tries" -gt 300 ] || ! kill -0 "$pid" 2>/dev/null; then
		echo "the emulator did not start:" >&2
		tail -20 "$home/log" >&2
		exit 1
	fi
	sleep 1
done
"$adb" shell input keyevent 82
for scale in window_animation_scale transition_animation_scale animator_duration_scale; do
	"$adb" shell settings put global "$scale" 0.0
done

cd "$here"
"$@"
