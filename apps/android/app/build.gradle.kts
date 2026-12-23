import java.util.Properties

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
}

// The app carries the workspace version, so the APK of a release says the
// same as its tag, a pre-release such as 0.8.0-rc.1 included. The version
// code grows with major.minor.patch: 0.8.0 is 8000, 1.2.3 is 1002003, so
// each release is above the last in the store's order. A pre-release has
// its release's code; it is a trial of the pipeline and never goes to Play.
val workspaceVersionParts: MatchResult = run {
    val cargo = rootProject.file("../../Cargo.toml").readText()
    Regex("""(?m)^version = "([0-9]+)\.([0-9]+)\.([0-9]+)(-[0-9A-Za-z.-]+)?"""").find(cargo)
        ?: error("the workspace Cargo.toml names no version")
}
val workspaceVersion: String = workspaceVersionParts.value.substringAfter('"').removeSuffix("\"")
val workspaceVersionCode: Int = workspaceVersionParts.groupValues.subList(1, 4).map(String::toInt)
    .let { (major, minor, patch) -> major * 1_000_000 + minor * 1_000 + patch }

// The NDK whose tools strip the libraries: the one build-rust.sh builds with,
// which is ANDROID_NDK_HOME, else the newest installed. Left alone, Gradle
// looks for the one version it was made with, and without it packs the Rust
// library with all its symbols, 16 MB a processor, and only a warning.
val ndkFolder: File? = System.getenv("ANDROID_NDK_HOME")?.let(::File)?.takeIf(File::isDirectory)
    ?: androidComponents.sdkComponents.sdkDirectory.get().dir("ndk").asFile
        .listFiles { folder -> folder.resolve("source.properties").isFile }
        ?.maxWithOrNull { a, b ->
            fun parts(folder: File) = folder.name.split('.', '-').map { it.toIntOrNull() ?: 0 }
            parts(a).zip(parts(b)) { x, y -> x.compareTo(y) }.firstOrNull { it != 0 } ?: 0
        }

// `./gradlew -Pshrunk connectedBenchmarkAndroidTest` runs the device tests on
// code R8 has shrunk by the release's rules, as a class or name it should have
// left alone is missed only there.
val shrunk: Boolean = providers.gradleProperty("shrunk").isPresent

android {
    if (shrunk) testBuildType = "benchmark"
    ndkFolder?.let { folder ->
        ndkPath = folder.path
        // Gradle leaves out a folder of any version but the one named here.
        ndkVersion = Properties().apply { folder.resolve("source.properties").inputStream().use(::load) }
            .getProperty("Pkg.Revision")
    }
    namespace = "com.scytheralpha.cutlass_android"
    compileSdk {
        version = release(37)
    }

    defaultConfig {
        applicationId = "com.scytheralpha.cutlassapp"
        minSdk = 28
        targetSdk = 36
        versionCode = workspaceVersionCode
        versionName = workspaceVersion

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        // Only the processors build-rust.sh builds for. JNA and Compose bring
        // 32-bit libraries too, and with those in the bundle Play offers the
        // app to 32-bit phones, where it has no Rust library to load.
        ndk { abiFilters += listOf("arm64-v8a", "x86_64") }
    }

    // The upload key, from the variables the release workflow sets from the
    // repository's secrets. Without them the release build is unsigned and
    // cannot be installed; the debug build keeps its own key either way.
    signingConfigs {
        val keystore = System.getenv("CUTLASS_ANDROID_KEYSTORE")
        if (!keystore.isNullOrEmpty()) {
            create("release") {
                storeFile = file(keystore)
                storePassword = System.getenv("CUTLASS_ANDROID_KEYSTORE_PASSWORD")
                keyAlias = System.getenv("CUTLASS_ANDROID_KEY_ALIAS")
                keyPassword = System.getenv("CUTLASS_ANDROID_KEY_PASSWORD")
            }
        }
    }

    buildTypes {
        // Every build is the one app, com.scytheralpha.cutlassapp: a phone
        // holds one Cutlass at a time, and a build signed with another key
        // replaces the one there only after it is uninstalled.
        debug {
            buildConfigField("boolean", "BENCH", "true")
        }
        release {
            signingConfig = signingConfigs.findByName("release")
            // The names taken out of the library go in the bundle beside it,
            // for Play to read crash reports with; phones do not get them.
            ndk { debugSymbolLevel = "SYMBOL_TABLE" }
            // R8 leaves out the code nothing calls, most of Compose and Material,
            // which is 20 MB on the phone. The resources stay whole: HugeIcon
            // finds icons by name, which the shrinker cannot see.
            isMinifyEnabled = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            buildConfigField("boolean", "BENCH", "false")
        }
        // For speed numbers: release code (not debuggable, so the runtime
        // compiles it as it does for users), the debug key, and the bench
        // mode (Bench.kt) on.
        create("benchmark") {
            initWith(getByName("release"))
            signingConfig = signingConfigs.getByName("debug")
            isDebuggable = false
            matchingFallbacks += listOf("release")
            buildConfigField("boolean", "BENCH", "true")
            if (shrunk) {
                proguardFiles("proguard-tests.pro")
                testProguardFiles("proguard-tests.pro")
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    buildFeatures {
        compose = true
        // BuildConfig.DEBUG turns on the debug build's watch on Rust calls made on the main thread.
        buildConfig = true
    }
    // The device tests read the engine's small test pictures.
    sourceSets.getByName("androidTest").assets.srcDir("../../../crates/engine/fixtures")
}

// The debug build keeps the names in the Rust library: the app's own log
// (Logs/cutlass.log) names the calls that led to a Rust panic from them. A
// release has them taken out; its log gives addresses, which
// panic-names.sh turns into names with the symbols kept in the bundle.
androidComponents {
    onVariants(selector().withBuildType("debug")) { variant ->
        variant.packaging.jniLibs.keepDebugSymbols.add("**/libcutlass_ffi_bindings.so")
    }
}

dependencies {
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.graphics)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    // The uniffi bindings call the Rust library through JNA.
    implementation(libs.jna) { artifact { type = "aar" } }
    implementation(libs.kotlinx.coroutines.android)
    testImplementation(libs.junit)
    androidTestImplementation(platform(libs.androidx.compose.bom))
    androidTestImplementation(libs.androidx.compose.ui.test.junit4)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(libs.androidx.junit)
    debugImplementation(libs.androidx.compose.ui.test.manifest)
    debugImplementation(libs.androidx.compose.ui.tooling)
    if (shrunk) "benchmarkImplementation"(libs.androidx.compose.ui.test.manifest)
}
// The Rust library is built by apps/android/build-rust.sh, as the iOS app's
// is by apps/ios/build-rust.sh. Without it the app would crash at launch.
val rustLibrary = layout.projectDirectory.file("src/main/jniLibs/arm64-v8a/libcutlass_ffi_bindings.so")
val checkRustLibrary by tasks.registering {
    val library = rustLibrary.asFile
    doLast {
        check(library.isFile) { "Run apps/android/build-rust.sh first: ${library.path} is missing" }
    }
}
tasks.named("preBuild") { dependsOn(checkRustLibrary) }
