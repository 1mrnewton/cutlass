# Only for the device tests on shrunk code (`-Pshrunk`), never in an app that ships: what the tests
# call must be there under its own name. What the bindings hand to JNA is left to proguard-rules.pro,
# so a rule missing there still fails the tests.
-keep class com.scytheralpha.cutlass_android.** { *; }
-keep class !uniffi.cutlass_ffi_bindings.Uniffi*,!uniffi.cutlass_ffi_bindings.RustBuffer*,!uniffi.cutlass_ffi_bindings.ForeignBytes*,!uniffi.cutlass_ffi_bindings.IntegrityChecking*,uniffi.** { *; }
-keep class androidx.** { *; }
-keep class kotlin.** { *; }
-keep class kotlinx.** { *; }
-dontwarn **
