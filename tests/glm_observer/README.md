# Offline reference observers

This isolated MoonBit module instruments installed GLM reference runners.
It belongs only in disposable diagnostic images. Remove the overlays and
extension before measuring ordinary inference or serving requests.

## Prepare the extension

Use the approved Linux build host, a fresh destination and Linux headers
and compiler for the reference image's architecture. The extension targets
glibc with mallinfo2, GIL-enabled CPython 3.10 or later and the stable CPython
ABI. The Spark images require AArch64. Point CC, PYTHON_INCLUDE and
PYTHON_MULTIARCH at an appropriate toolchain when cross-compiling. Use a
trusted build matching the runtime and record its digest with the run.

```sh
export LUNAFLUX_GLM_OBSERVER="$PWD/_lunaflux_observer.abi3.so"
tests/glm_observer/build.sh "$LUNAFLUX_GLM_OBSERVER"
sha256sum "$LUNAFLUX_GLM_OBSERVER"
```

The build links MoonBit's generated C, runtime, and the CPython bridge.
Only the module initializer is visible outside the shared library. The
standalone MoonBit test host traps requests for CPython operations. Check
real callback behavior by loading the extension in the reference process.

## Prepare local overlays

Run each example with its own fresh output directory. These forms use the
supplied files and do no remote staging. The source must match the pinned
version's expected seams.

```sh
moon run scripts/prepare-glm-dummy-profile-observer.mbtx -- NEW_DIR MODEL_RUNNER --local
moon run scripts/prepare-glm-warmup-observer.mbtx -- NEW_DIR CUDAGRAPH_UTILS --local
moon run scripts/prepare-glm-loader-observer.mbtx -- NEW_DIR --local WEIGHT_UTILS
moon run scripts/prepare-glm-owned-reader.mbtx -- NEW_DIR WEIGHT_UTILS --mapped --local
```

Optional diagnostic switches remain `--release-unused`, `--release` and
`--mapped` respectively for dummy profiling, warmup and the reader. Put
the option before `--local`. Omitting `--local` retains the original
two-host staging workflow and its directory restrictions. The loader then
reads the pinned reference from the remote image. Staging requires an
AArch64 ELF shared library. Each output contains the extension alongside
the rewritten module and the untouched original. Keep only the rewritten
module and extension on the diagnostic image's import path. Mount the
extension read-only as
`/usr/local/lib/python3.12/dist-packages/_lunaflux_observer.abi3.so`.
The CPU reader fixture loads it from the mounted run-result directory.
The matched trace tool mounts it for the logical-work markers.

## Scope and checks

The extension reads the upstream allocator, native heap statistics and
Linux procfs. It keeps the 4,096-event limit and separate low-memory
thresholds of 19,922,944 KiB for dummy profiling and 19,398,656 KiB for
warmup. The loader tracks weak references and retains the original clone.
The independent reader checks file bounds, handles short reads and uses
per-tensor storage or private file maps. Python generator suspension and
file lifetime remain in the installed upstream frames. Those frames call
MoonBit for measurement, policy, validation, serialization and cleanup.
PyTorch, vLLM or SGLang, and safetensors remain independent dependencies
of their respective reference probes.

Run the module checks and the standalone preparation tests on Linux.

```sh
moon -C tests/glm_observer check --target native --deny-warn
moon -C tests/glm_observer test --target native --deny-warn
for script in scripts/prepare-glm-*observer.mbtx scripts/prepare-glm-owned-reader.mbtx
do
  moon test "$script" --target native --deny-warn
done
```

The reader fixture exercises multi-file iteration, zero-sized tensors,
five dtypes, post-iteration retention, and mutation isolation. Its existing
launcher stages to a remote reference image. Only run it during authorized
diagnostic campaigns. CPU fixture results establish neither GPU throughput
nor full-scale memory headroom.
