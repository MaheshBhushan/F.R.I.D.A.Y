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

out=$here/build
rm -rf "$out"
mkdir -p "$out/gen" "$out/classes" "$out/dex"

"$bt/aapt2" compile --dir "$here/res" -o "$out/res.zip"
"$bt/aapt2" link -I "$platform" --manifest "$here/AndroidManifest.xml" \
    --min-sdk-version 30 --target-sdk-version 35 \
    --version-code "$(git -C "$here" rev-list --count HEAD)" --version-name 0.1.0 \
    --java "$out/gen" -o "$out/unsigned.apk" "$out/res.zip"

# Java 8 bytecode against android.jar; d8 desugars the lambdas.
find "$here/src" "$out/gen" -name '*.java' -printf '"%p"\n' > "$out/sources.txt"
javac -source 8 -target 8 -Xlint:-options -encoding UTF-8 \
    -bootclasspath "$platform" -classpath "$bt/core-lambda-stubs.jar" \
    -d "$out/classes" @"$out/sources.txt"
jar cf "$out/classes.jar" -C "$out/classes" .
"$bt/d8" --release --min-api 30 --lib "$platform" --output "$out/dex" "$out/classes.jar"

python3 - "$out/unsigned.apk" "$out/dex/classes.dex" <<'PY'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1], "a", zipfile.ZIP_DEFLATED) as apk:
    apk.write(sys.argv[2], "classes.dex")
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
