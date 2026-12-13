#!/bin/sh
set -eu
: "${MOON_HOME:=$HOME/.moon}"
: "${PYTHON_INCLUDE:=/usr/include/python3.12}"
: "${PYTHON_MULTIARCH:=/usr/include}"
: "${CC:=cc}"
out="${1:?usage: build.sh NEW_EXTENSION_PATH}"
test ! -e "$out"
src="$(cd "$(dirname "$0")" && pwd)"
workspace="$(mktemp -d)"
trap 'find "$workspace" -depth -delete' EXIT
MOONBIT_NEW_NATIVE=0 moon -C "$src" build --release --target native --deny-warn --target-dir "$workspace"
"$CC" -shared -O2 -fPIC -fvisibility=hidden -Wall -Werror -I"$PYTHON_INCLUDE" -I"$PYTHON_MULTIARCH" \
    -c "$src/python.c" -o "$workspace/bridge.o"
"$CC" -shared -O2 -fPIC -fvisibility=hidden -I"$MOON_HOME/include" \
    "$workspace/native/release/build/glm_observer.c" \
    "$MOON_HOME/lib/runtime/runtime.c" "$MOON_HOME/lib/runtime/utf.c" \
    "$MOON_HOME/lib/runtime/backtrace.c" "$MOON_HOME/lib/runtime/env.c" "$workspace/bridge.o" -lm -Wl,--version-script="$src/export.map" -o "$out"
