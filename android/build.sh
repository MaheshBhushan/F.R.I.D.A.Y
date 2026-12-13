#!/usr/bin/env bash
# Build the FRIDAY Android app without Gradle: aapt2 -> javac -> d8 -> zipalign -> apksigner.
# Needs a JDK and an SDK with platforms;android-35 and build-tools;35.0.0.
# Output: android/build/friday.apk
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
dev=${ANDROID_DEV:-$HOME/.local/share/android-dev}
sdk=${ANDROID_HOME:-$dev/sdk}
bt=$sdk/build-tools/35.0.0
platform=$sdk/platforms/android-35/android.jar
export JAVA_HOME=${JAVA_HOME:-$dev/jdk}
export PATH=$JAVA_HOME/bin:$PATH
keystore=${FRIDAY_KEYSTORE:-$dev/friday-debug.keystore}
repo=$(cd "$here/.." && pwd)

# ONNX Runtime runs the wake word models; only the arm64 library ships.
ort_version=1.32.0
ort=$dev/ort/onnxruntime-android-$ort_version
if [ ! -d "$ort" ]; then
    mkdir -p "$ort"
    curl -fsSL -o "$ort.aar" \
        "https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/$ort_version/onnxruntime-android-$ort_version.aar"
    unzip -q "$ort.aar" classes.jar 'jni/arm64-v8a/*' -d "$ort"
    rm "$ort.aar"
fi

# Wake models: FRIDAY's own plus openWakeWord's shared feature models, the
# same files the laptop loads.
oww=$(ls -d "$repo"/.venv/lib/python3*/site-packages/openwakeword/resources/models | head -1)

out=$here/build
rm -rf "$out"
mkdir -p "$out/gen" "$out/classes" "$out/dex" "$out/assets/wake"
cp "$repo/src/friday/models/friday.onnx" "$repo/src/friday/models/hey_friday.onnx" \
    "$oww/melspectrogram.onnx" "$oww/embedding_model.onnx" "$oww/silero_vad.onnx" "$out/assets/wake/"

"$bt/aapt2" compile --dir "$here/res" -o "$out/res.zip"
"$bt/aapt2" link -I "$platform" --manifest "$here/AndroidManifest.xml" \
    --min-sdk-version 30 --target-sdk-version 35 \
    --version-code "$(git -C "$here" rev-list --count HEAD)" --version-name 0.1.0 \
    --java "$out/gen" -A "$out/assets" -o "$out/unsigned.apk" "$out/res.zip"

# Java 8 bytecode against android.jar; d8 desugars the lambdas.
find "$here/src" "$out/gen" -name '*.java' -printf '"%p"\n' > "$out/sources.txt"
javac -source 8 -target 8 -Xlint:-options -encoding UTF-8 \
    -bootclasspath "$platform" -classpath "$bt/core-lambda-stubs.jar:$ort/classes.jar" \
    -d "$out/classes" @"$out/sources.txt"
jar cf "$out/classes.jar" -C "$out/classes" .
"$bt/d8" --release --min-api 30 --lib "$platform" --output "$out/dex" "$out/classes.jar" "$ort/classes.jar"

python3 - "$out/unsigned.apk" "$out/dex" "$ort/jni" <<'PY'
import pathlib, sys, zipfile
apk, dex, jni = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
with zipfile.ZipFile(apk, "a", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(dex.glob("classes*.dex")):
        z.write(f, f.name)
    for so in sorted(jni.rglob("*.so")):
        z.write(so, f"lib/{so.relative_to(jni)}")
PY

"$bt/zipalign" -f -p 4 "$out/unsigned.apk" "$out/aligned.apk"
if [ ! -f "$keystore" ]; then
    keytool -genkeypair -keystore "$keystore" -storepass android -keypass android \
        -alias friday -keyalg RSA -keysize 2048 -validity 10000 \
        -dname "CN=FRIDAY debug" >/dev/null
fi
"$bt/apksigner" sign --ks "$keystore" --ks-pass pass:android --ks-key-alias friday \
    --out "$out/friday.apk" "$out/aligned.apk"
echo "$out/friday.apk"
