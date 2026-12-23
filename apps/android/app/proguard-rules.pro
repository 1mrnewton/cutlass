# Rules for the release build, whose unused code R8 leaves out and whose names it shortens.
# A missing rule shows only there, so the device tests run on that code too: see `shrunk` in
# build.gradle.kts.

# JNA's own native library finds JNA's classes, fields and methods by name.
-keep class com.sun.jna.** { *; }
# Its desktop half, which Android has no windows for.
-dontwarn java.awt.**

# uniffi's bindings meet JNA by reflection. A Structure is laid out from its fields, in the order its
# annotation names, and made by its constructor. A Callback is called by its method's name. The native
# methods of the bindings and of PreviewWindow are bound by name; Android's own rules keep those.
-keep class * extends com.sun.jna.Structure { *; }
-keep class * implements com.sun.jna.Callback { *; }
-keepattributes RuntimeVisibleAnnotations,AnnotationDefault,Signature,InnerClasses,EnclosingMethod

# AIBench looks for this one by name, in a library built with the test levels.
-keepclassmembers class uniffi.cutlass_ffi_bindings.Editor { *** testDenoiseAsAComputer(...); }
