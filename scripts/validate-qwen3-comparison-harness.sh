#!/bin/sh
set -eu
LC_ALL=C
export LC_ALL

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
cd "$repo_root"
package=benchmarks/qwen3_comparison

fail() {
  printf 'Qwen3 comparison harness validation failed: %s\n' "$1" >&2
  exit 1
}

sh -n scripts/start-qwen3-llama-cpp-benchmark-server.sh
sh -n scripts/start-qwen3-lunaflux-token-id-bridge.sh
sh -n scripts/start-qwen3-lunaflux-benchmark-server.sh
bash -n scripts/run-qwen3-bf16-c32-benchmark-preparation.sh
moon check --target native --deny-warn "$package"
moon test --target native --deny-warn "$package"
moon build --release --target native --deny-warn "$package"
verifier="$repo_root/_build/native/release/build/$package/qwen3_comparison.exe"
[ -x "$verifier" ] || fail "missing native comparison verifier"
for command in inventory admission declaration workload review stream corpus quick; do
  if "$verifier" "$command" >/dev/null 2>&1; then
    fail "missing arguments accepted for $command"
  fi
done
if "$verifier" campaign >/dev/null 2>&1; then
  fail "closed comparison campaign unexpectedly runnable"
fi
for launcher in scripts/start-qwen3-llama-cpp-benchmark-server.sh \
  scripts/start-qwen3-lunaflux-benchmark-server.sh \
  scripts/run-qwen3-bf16-c32-benchmark-preparation.sh; do
  grep -Fq "qwen3_comparison.exe" "$launcher" || fail "native admission missing in $launcher"
done

for anchor in \
  'native runtime executable' \
  'native supervisor executable' \
  'token-ID bridge executable' \
  "grep -Fxc 'readiness: true'" \
  'runtime_origin=tcp://' \
  'drain_trigger'; do
  grep -Fq "$anchor" scripts/start-qwen3-lunaflux-benchmark-server.sh ||
    fail "combined LunaFlux lifecycle anchor is absent: $anchor"
done
if grep -Fq 'runtime_origin=luna+tcp://' \
  scripts/start-qwen3-lunaflux-benchmark-server.sh; then
  fail 'combined LunaFlux lifecycle expects a non-canonical native origin'
fi
readiness_line=$(grep -n -F 'println(readiness_line)' \
  cmd/lunaflux/native_run.mbt | cut -d: -f1)
flush_line=$(grep -n -F 'if !flush_native_stdout_after_readiness_publication()' \
  cmd/lunaflux/native_run.mbt | cut -d: -f1)
case "$readiness_line" in
  ''|*[!0-9]*) fail 'native readiness publication placement is absent' ;;
esac
case "$flush_line" in
  ''|*[!0-9]*) fail 'native readiness flush placement is absent' ;;
esac
[ "$flush_line" -eq $((readiness_line + 1)) ] ||
  fail 'native readiness stdout is not flushed immediately after publication'
grep -Fq 'return fflush(stdout) == 0 ? 0 : 1;' \
  cmd/lunaflux/native_stdout.c ||
  fail 'native readiness flush does not report stdout failure'
physical_campaign=scripts/run-qwen3-bf16-v12-serving-physical-campaign.sh
grep -Fq '[[ $runtime_origin == tcp://127.0.0.1:* ]]' "$physical_campaign" ||
  fail 'physical campaign does not admit the canonical native origin'
fixture_cli=tests/qwen3_bf16_serving_supervisor/fixture-cli.sh
grep -Fq 'runtime_origin=tcp://127.0.0.1:19001' "$fixture_cli" ||
  fail 'supervisor fixture does not publish the canonical native origin'
grep -Fq 'startup_measurement_readiness: true' "$fixture_cli" ||
  fail 'supervisor fixture does not cover startup measurement readiness'
for canonical_consumer in "$physical_campaign" "$fixture_cli" \
  benchmarks/qwen3_comparison/campaign.mbt; do
  if grep -Fq 'luna+tcp://' "$canonical_consumer"; then
    fail "non-canonical native origin remains: $canonical_consumer"
  fi
done
if grep -Fq 'python3' scripts/start-qwen3-lunaflux-token-id-bridge.sh; then
  fail 'production token-ID bridge launcher acquired a Python dependency'
fi
grep -Fq 'verify-qwen3-authenticated-capacity.sh' \
  scripts/start-qwen3-lunaflux-benchmark-server.sh ||
  fail 'combined LunaFlux lifecycle does not verify exact c32 authority'

for retired in \
  scripts/start-qwen3-vllm-benchmark-server.sh \
  scripts/start-qwen3-sglang-benchmark-server.sh \
  scripts/benchmark-spark-reference.mbtx; do
  [ ! -e "$retired" ] || fail "external runtime launcher must stay retired: $retired"
done
for anchor in '--cont-batching' '--flash-attn on' '--cache-type-k bf16' \
  '--cache-type-v bf16' '--parallel 32' '--cache-reuse 0'; do
  grep -Fq -- "$anchor" scripts/start-qwen3-llama-cpp-benchmark-server.sh ||
    fail "llama.cpp launcher is missing fixed policy: $anchor"
done
grep -Fq 'Qwen3-0.6B-BF16.gguf' scripts/start-qwen3-llama-cpp-benchmark-server.sh ||
  fail 'llama.cpp launcher does not bind the Qwen BF16 artifact'
if grep -rFq --exclude-dir=results 'whole-device-with-all-persistent-servers-resident' "$package"; then
  fail 'benchmark still contaminates measurements with three resident servers'
fi

if grep -rnEi --exclude-dir=results 'model_type.*llama|Llama-[0-9]' "$package" \
  scripts/start-qwen3-llama-cpp-benchmark-server.sh; then
  fail 'Qwen-only benchmark contains Llama-family model configuration'
fi
if grep -rn --include="*.mbt" --include="moon.pkg" "qwen3_comparison" engine model ops runtime release cmd; then
  fail 'external benchmark leaked into the production request path'
fi

printf '%s\n' 'Qwen3 offline harness validation passed. Physical comparison remains blocked.'
