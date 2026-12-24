#!/bin/sh
# Check that a built app's privacy manifest names every kind of system call
# Apple asks a reason for that its programs make. App Store Connect refuses
# an upload that leaves one out.
#
#   apps/ios/check-privacy.sh <path to ios.app>
#
# The calls are those Apple lists under NSPrivacyAccessedAPIType, looked for
# among the symbols each program imports and the names it asks objects for.
# https://developer.apple.com/documentation/bundleresources/app-privacy-configuration/nsprivacyaccessedapitypes/nsprivacyaccessedapitype
set -eu

app=${1:?usage: $0 <path to ios.app>}
manifest=$app/PrivacyInfo.xcprivacy
missing=0

uses=$(mktemp)
trap 'rm -f "$uses"' EXIT
for program in "$app/ios" "$app"/*.dylib "$app"/Frameworks/*.dylib "$app"/Frameworks/*.framework/*; do
	if [ -f "$program" ] && file -b "$program" | grep -q Mach-O; then
		nm -u "$program" >>"$uses"
		# Method names, which are not imported as symbols.
		otool -v -s __TEXT __objc_methname "$program" | sed 's/^[0-9a-f]* *//' >>"$uses"
	fi
done
[ -s "$uses" ] || { echo "no program found in $app" >&2; exit 2; }

# kind <category> <extended pattern of its calls>
kind() {
	found=$(grep -xE "$2" "$uses" | sort -u | tr '\n' ' ')
	[ -n "$found" ] || return 0
	if plutil -p "$manifest" 2>/dev/null | grep -q "\"NSPrivacyAccessedAPICategory$1\""; then
		echo "ok: $1 is declared, used by $found"
	else
		echo "NOT declared: $1, used by $found"
		missing=1
	fi
}

kind FileTimestamp '_(f|l)?stat(\$INODE64)?|_fstatat|_f?getattrlist(at|bulk)?|_NSFile(Creation|Modification)Date|_NSURL(ContentModification|Creation)DateKey|fileModificationDate|fileCreationDate'
kind SystemBootTime '_mach_absolute_time|systemUptime'
kind DiskSpace '_f?statv?fs|_NSFileSystem(Free)?Size|_NSURLVolume(Available|Total)Capacity.*'
kind ActiveKeyboards 'activeInputModes'
kind UserDefaults '_OBJC_CLASS_\$_NSUserDefaults|.*NSUserDefaults.*'

exit $missing
