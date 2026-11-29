#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

log_root=target/cm-mixed-test-logs
status_file=target/cm-mixed-test.txt
MKTEMP=${MKTEMP:-mktemp}
mkdir -p "$log_root" target || { printf 'FAIL setup: mkdir %s\n' "$log_root" >&2; exit 1; }
run_log_dir=$("$MKTEMP" -d "$log_root/run.XXXXXX") || { printf 'FAIL setup: mktemp run dir\n' >&2; exit 1; }
: >"$status_file" || { printf 'FAIL setup: write %s\n' "$status_file" >&2; exit 1; }
index=0
failures=0

record() {
    printf '%s\n' "$*" >>"$status_file" || exit 1
    printf '%s\n' "$*" >>"$run_log_dir/status.txt" || exit 1
}

record 'START role=test-writer scope=column-major-mixed-tests-only formal-red=CM_FFT_MIXED_CONTRACT'
record 'ACTUAL_BASE e868657743e278197bbe8216fb9e256d37767786 HEAD-matched no-drift'
record 'MATRIX contract,mixed-oracles,timing,collections,native-safety,FFTW-matrix ranks=1,4,6; consumer=Rust-v8-synthetic-only; Julia-v8-producer and pencil-io workspace baseline remain final gates'

executed_tests() {
    awk '
        /test result:/ {
            passed = failed = 0
            for (i = 1; i <= NF; i++) {
                if ($i == "passed;") passed = $(i - 1)
                if ($i == "failed;") failed = $(i - 1)
            }
            total = passed + failed
        }
        END { print total + 0 }
    ' "$1"
}

valid_test_count() {
    awk '
        /test result:/ {
            summaries++
            if ($0 !~ /^test result: ok\./) invalid = 1
            passed = failed = 0
            for (i = 1; i <= NF; i++) {
                if ($i == "passed;") passed = $(i - 1)
                if ($i == "failed;") failed = $(i - 1)
            }
            count = passed + failed
            if (count == 0) invalid = 1
            total += count
        }
        END {
            if (summaries != 1 || invalid || total == 0) exit 1
            print total
        }
    ' "$1"
}

rank_stdout_file() {
    find "$1" -maxdepth 1 -type f -name "rank.$2.stdout" -print -quit
}

rank_stdout_count() {
    find "$1" -maxdepth 1 -type f -name 'rank.*.stdout' -print | awk 'END { print NR + 0 }'
}

validate_rank_logs() {
    local launcher_status=$1 ranks=$2 ranked_dir=$3 rank rank_log rank_count total=0
    RANK_EXECUTED_TESTS=0
    RANK_LOG_FAILURE=
    if ((launcher_status != 0)); then RANK_LOG_FAILURE="launcher exit=$launcher_status"; return 1; fi
    if [[ ! $ranks =~ ^[1-9][0-9]*$ ]]; then RANK_LOG_FAILURE="invalid ranks=$ranks"; return 1; fi
    if [[ $(rank_stdout_count "$ranked_dir") -ne $ranks ]]; then
        RANK_LOG_FAILURE="stdout rank files=$(rank_stdout_count "$ranked_dir") expected=$ranks"; return 1
    fi
    for ((rank=0; rank<ranks; rank++)); do
        rank_log=$(rank_stdout_file "$ranked_dir" "$rank")
        rank_count=$(find "$ranked_dir" -maxdepth 1 -type f -name "rank.$rank.stdout" -print | awk 'END { print NR + 0 }')
        if [[ -z $rank_log ]] || ((rank_count != 1)) || ! rank_count=$(valid_test_count "$rank_log"); then
            RANK_LOG_FAILURE="rank=$rank missing/duplicate/failed/zero-test stdout"; return 1
        fi
        total=$((total + rank_count))
    done
    RANK_EXECUTED_TESTS=$total
}

validate_case_marker() {
    local ranked_dir=$1 ranks=$2 marker_prefix=$3 rank rank_log marker count
    RANK_LOG_FAILURE=
    for ((rank=0; rank<ranks; rank++)); do
        rank_log=$(rank_stdout_file "$ranked_dir" "$rank")
        marker="$marker_prefix rank=$rank size=$ranks"
        count=$(grep -Fxc "$marker" "$rank_log" || true)
        if [[ $count != 1 ]]; then RANK_LOG_FAILURE="rank=$rank marker count=$count expected=1: $marker"; return 1; fi
    done
}

check_rank_validator() {
    local fixture rank failed=0
    fixture=$("$MKTEMP" -d "$run_log_dir/rank-check.XXXXXX") || return 1
    for rank in 0 1; do
        printf 'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n' >"$fixture/rank.$rank.stdout"
        printf 'CM_FFT_MIXED_CASE=fixture rank=%s size=2\n' "$rank" >>"$fixture/rank.$rank.stdout"
    done
    validate_rank_logs 0 2 "$fixture" || failed=1
    validate_case_marker "$fixture" 2 CM_FFT_MIXED_CASE=fixture || failed=1
    cp "$fixture/rank.0.stdout" "$fixture/rank.0.duplicate.stdout"
    validate_rank_logs 0 2 "$fixture" && failed=1
    rm "$fixture/rank.0.duplicate.stdout"
    rm "$fixture/rank.1.stdout"
    validate_rank_logs 0 2 "$fixture" && failed=1
    printf 'test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n' >"$fixture/rank.1.stdout"
    validate_rank_logs 0 2 "$fixture" && failed=1
    printf 'test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n' >"$fixture/rank.1.stdout"
    validate_rank_logs 0 2 "$fixture" && failed=1
    validate_rank_logs 1 2 "$fixture" && failed=1
    printf 'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n' >"$fixture/rank.1.stdout"
    validate_rank_logs 0 2 "$fixture" || failed=1
    validate_case_marker "$fixture" 2 CM_FFT_MIXED_CASE=fixture && failed=1
    printf 'CM_FFT_MIXED_CASE=fixture rank=1 size=2\nCM_FFT_MIXED_CASE=fixture rank=1 size=2\n' >>"$fixture/rank.1.stdout"
    validate_case_marker "$fixture" 2 CM_FFT_MIXED_CASE=fixture && failed=1
    rm -rf "$fixture"
    ((failed == 0)) && printf 'PASS rank-validator selfcheck: launcher/rank/summary/marker failures rejected\n'
    return "$failed"
}

setup_failure() {
    failures=$((failures + 1))
    record "SETUP_FAILURE $*"
    printf 'FAIL setup: %s\n' "$*" >&2
}

run_mpi() {
    local label=$1 ranks=$2 marker=$3
    shift 3
    index=$((index + 1))
    local logfile="$run_log_dir/$(printf '%03d' "$index")-$label.log"
    local ranked_dir output_prefix status count
    if ! ranked_dir=$("$MKTEMP" -d "$run_log_dir/$(printf '%03d' "$index")-$label.ranks.XXXXXX"); then
        setup_failure "label=$label mktemp ranked directory"
        record "RESULT label=$label exit=setup executed_tests=0"
        return 1
    fi
    output_prefix="$ranked_dir/openmpi"
    local -a command=(timeout --kill-after=5s 240s mpiexec --oversubscribe \
        --output-filename "$output_prefix" -n "$ranks" bash -c \
        'ranked_dir=$1; shift; exec >"$ranked_dir/rank.${OMPI_COMM_WORLD_RANK}.stdout" 2>&1; exec "$@"' \
        bash "$ranked_dir" "$@")
    record "COMMAND label=$label: $(printf '%q ' "${command[@]}")"
    "${command[@]}" >"$logfile" 2>&1
    status=$?
    if [[ ! -f $logfile ]]; then setup_failure "label=$label launcher log missing"; return 1; fi
    if validate_rank_logs "$status" "$ranks" "$ranked_dir" && \
        { [[ -z $marker ]] || validate_case_marker "$ranked_dir" "$ranks" "$marker"; }; then
        count=$RANK_EXECUTED_TESTS
        record "RESULT label=$label exit=$status executed_tests=$count log=$logfile rank_logs=$ranked_dir"
        printf 'PASS %s ranks=%s executed_tests=%s\n' "$label" "$ranks" "$count"
        return 0
    fi
    failures=$((failures + 1))
    record "RESULT label=$label exit=$status executed_tests=0 reason=$RANK_LOG_FAILURE log=$logfile rank_logs=$ranked_dir"
    printf 'FAIL %s exit=%s reason=%s log=%s\n' "$label" "$status" "$RANK_LOG_FAILURE" "$logfile"
    grep -a -n -A2 -B1 -E 'CM_FFT_MIXED_CONTRACT|CM_FFT_MIXED_CASE|error:|test result: FAILED|panicked at|MPI_ABORT|timed out' "$logfile" | head -n 16 || true
    return 1
}

run_single() {
    local label=$1; shift
    index=$((index + 1))
    local logfile="$run_log_dir/$(printf '%03d' "$index")-$label.log" status count
    record "COMMAND label=$label: $(printf '%q ' "$@")"
    "$@" >"$logfile" 2>&1; status=$?
    count=$(executed_tests "$logfile")
    record "RESULT label=$label exit=$status executed_tests=$count log=$logfile"
    if ((status != 0 || count == 0)); then
        failures=$((failures + 1)); printf 'FAIL %s exit=%s tests=%s log=%s\n' "$label" "$status" "$count" "$logfile"
        grep -a -n -A2 -B1 -E 'error:|test result: FAILED|panicked at' "$logfile" | head -n 12 || true
        return 1
    fi
    printf 'PASS %s executed_tests=%s\n' "$label" "$count"
}

check_setup_failure_closed() {
    local probe="$run_log_dir/setup-selfcheck.log" status failed=0
    if (
        failures=0; MKTEMP=/bin/false
        run_mpi setup_probe 1 '' true; status=$?
        ((status != 0 && failures == 1)) || exit 1
        grep -Fq 'SETUP_FAILURE label=setup_probe mktemp ranked directory' "$status_file" || exit 1
    ) >"$probe" 2>&1; then
        printf 'PASS setup selfcheck: mktemp failure is fail-closed\n'
    else
        printf 'FAIL setup selfcheck: failed mktemp was accepted\n'; failed=1
    fi
    if ((failed == 0)); then return 0; fi
    return 1
}

if ! check_rank_validator || ! check_setup_failure_closed; then
    record 'RESULT driver-selfchecks exit=1'
    exit 1
fi
record 'RESULT driver-selfchecks exit=0 missing/duplicate/failed/zero-test-rank=reject mktemp-failure=reject'

# The formal red is a one-rank public-API assertion. Compile/setup errors are
# INVALID_RED, never accepted as evidence for the graph contract.
index=$((index + 1))
initial_log="$run_log_dir/$(printf '%03d' "$index")-contract-initial-n1.log"
if ! initial_dir=$("$MKTEMP" -d "$run_log_dir/$(printf '%03d' "$index")-contract-initial.ranks.XXXXXX"); then
    setup_failure 'label=contract-initial-n1 mktemp ranked directory'; exit 1
fi
initial_command=(timeout --kill-after=5s 240s mpiexec --oversubscribe \
    --output-filename "$initial_dir/openmpi" -n 1 bash -c \
    'ranked_dir=$1; shift; exec >"$ranked_dir/rank.${OMPI_COMM_WORLD_RANK}.stdout" 2>&1; exec "$@"' \
    bash "$initial_dir" cargo test -p pencil-fft --all-features --test column_major_mixed_contract \
    --locked --offline cm_fft_mixed_contract -- --exact --nocapture --test-threads=1)
record "COMMAND label=contract-initial-n1: $(printf '%q ' "${initial_command[@]}")"
"${initial_command[@]}" >"$initial_log" 2>&1
initial_status=$?
initial_rank_log=$(rank_stdout_file "$initial_dir" 0)
initial_count=0
[[ -n $initial_rank_log ]] && initial_count=$(executed_tests "$initial_rank_log")
record "RESULT label=contract-initial-n1 exit=$initial_status executed_tests=$initial_count rank_log=${initial_rank_log:-missing} log=$initial_log"
if ((initial_status != 0)) && ((initial_count == 1)) && [[ -n $initial_rank_log ]] && \
    grep -Fq 'CM_FFT_MIXED_CONTRACT:' "$initial_rank_log" && \
    grep -Fq 'test result: FAILED. 0 passed; 1 failed;' "$initial_rank_log" && \
    ! grep -Eq '(error\[E[0-9]+\]:|could not compile|unresolved import|no method named)' "$initial_rank_log"; then
    record "EXPECTED_RED assertion=CM_FFT_MIXED_CONTRACT_RFFT_axis0_complex_suffix exit=$initial_status rank_log=$initial_rank_log"
    record 'CHANGED_TESTS mixed_contract,distributed_mixed,mixed_timing_overlap,mixed_endpoint_policy,fftw_reference-v8+consumer,owned-extra-reuse,forward-initial-rfft-callback,protected-C2C-and-real-FFT-suite-copies'
    record 'REMAINING primary-FFT-array-adapter verification, full workspace-lib IO baseline, and Julia-v8 producer/consumer oracle remain unresolved final gates'
    record "END exit=$initial_status formal-red=CM_FFT_MIXED_CONTRACT logs=$run_log_dir"
    printf 'EXPECTED RED: CM_FFT_MIXED_CONTRACT; exit=%s rank-log=%s\n' "$initial_status" "$initial_rank_log"
    grep -a -n -A3 -B1 'CM_FFT_MIXED_CONTRACT:' "$initial_rank_log" | head -n 12
    exit 1
fi
if ((initial_status != 0 || initial_count != 1)) || \
    ! validate_rank_logs "$initial_status" 1 "$initial_dir" || \
    ! validate_case_marker "$initial_dir" 1 CM_FFT_MIXED_CASE=contract_rfft_axis0; then
    record "INVALID_RED exit=$initial_status executed_tests=$initial_count reason=${RANK_LOG_FAILURE:-unexpected-test-result}"
    printf 'INVALID RED: test did not reach a single expected contract assertion; exit=%s tests=%s\n' "$initial_status" "$initial_count"
    tail -n 25 "$initial_log"
    exit 1
fi
record 'RESULT label=contract-initial-n1 exit=0 executed_tests=1'
printf 'PASS contract-initial-n1 executed_tests=1\n'

for ranks in 4 6; do
    run_mpi "contract-n$ranks" "$ranks" CM_FFT_MIXED_CASE=contract_rfft_axis0 \
        cargo test -p pencil-fft --all-features --test column_major_mixed_contract --locked --offline \
        cm_fft_mixed_contract -- --exact --nocapture --test-threads=1 || true
done
for ranks in 1 4 6; do
    run_mpi "mixed-oracles-n$ranks" "$ranks" CM_FFT_MIXED_CASE=independent_oracles_and_preflight \
        cargo test -p pencil-fft --all-features --test distributed_mixed --locked --offline \
        mixed_tensor_oracles_and_collective_failures -- --exact --nocapture --test-threads=1 || true
    run_mpi "mixed-timing-n$ranks" "$ranks" CM_FFT_MIXED_CASE=timing_active_length \
        cargo test -p pencil-fft --all-features --test mixed_timing_overlap --locked --offline \
        mixed_timing_overlap_mpi_1_4_6 -- --exact --nocapture --test-threads=1 || true
    run_mpi "mixed-collections-n$ranks" "$ranks" CM_FFT_REAL_CASE=collections_mixed_peer_preflight_families \
        cargo test -p pencil-fft --all-features --test collections --locked --offline \
        collections_one_mpi_binary -- --exact --nocapture --test-threads=1 || true
    for name in \
        distributed::mixed::reverse_overlap_tests::native_workspace_capacity_contract \
        distributed::mixed::reverse_overlap_tests::native_endpoint_policy_contract \
        distributed::mixed::reverse_overlap_tests::endpoint_reductions_are_chunked \
        distributed::mixed::reverse_overlap_tests::reverse_local_routes_run_callbacks_and_independent_spectrum; do
        run_mpi "${name##*::}-n$ranks" "$ranks" '' \
            cargo test -p pencil-fft --all-features --lib --locked --offline "$name" \
            -- --exact --ignored --nocapture --test-threads=1 || true
    done
    run_mpi "fftw-native-matrix-n$ranks" "$ranks" '' \
        cargo test -p pencil-fft --all-features --test fftw_distributed --locked --offline \
        fftw_distributed_native_matrix -- --exact --ignored --nocapture --test-threads=1 || true
    run_mpi "fftw-wisdom-all-six-n$ranks" "$ranks" '' \
        cargo test -p pencil-fft --all-features --test fftw_distributed --locked --offline \
        fftw_distributed_wisdom_only_all_six -- --exact --ignored --nocapture --test-threads=1 || true
done
run_single rust-v8-synthetic-parser cargo test -p pencil-fft --all-features --test fftw_reference \
    --locked --offline parser_and_offset_self_check -- --exact --nocapture --test-threads=1 || true
for ranks in 1 4 6; do
    run_mpi "rust-v8-synthetic-consumer-n$ranks" "$ranks" \
        PENCIL_FFTW_SYNTHETIC_CONSUMER_RAN \
        cargo test -p pencil-fft --all-features --test fftw_reference --locked --offline \
        synthetic_v8_non_mixed_consumer -- --exact --ignored --nocapture --test-threads=1 || true
done

# Run fail-stop child tests from outside MPI and require the documented exit 86.
index=$((index + 1))
failstop_build="$run_log_dir/$(printf '%03d' "$index")-collections-failstop-build.log"
record 'COMMAND label=collections-failstop-build: cargo test -p pencil-fft --all-features --lib --locked --offline --no-run --message-format=json'
cargo test -p pencil-fft --all-features --lib --locked --offline --no-run --message-format=json >"$failstop_build" 2>&1
build_status=$?
binary=$(python3 -c '
import json, sys
for line in open(sys.argv[1], encoding="utf-8"):
    try: item = json.loads(line)
    except json.JSONDecodeError: continue
    if item.get("reason") == "compiler-artifact" and item.get("target", {}).get("name") == "pencil_fft" and item.get("profile", {}).get("test"):
        print(item.get("executable") or ""); break
' "$failstop_build")
if ((build_status != 0)) || [[ -z $binary || ! -x $binary ]]; then
    failures=$((failures + 1)); record "RESULT label=collections-failstop-build exit=$build_status binary=${binary:-missing}"
else
    index=$((index + 1)); failstop_log="$run_log_dir/$(printf '%03d' "$index")-collections-failstop.log"
    record "COMMAND label=collections-failstop-driver: bash crates/pencil-fft/tests/collections_panic.sh $binary $run_log_dir/collection-panic"
    bash crates/pencil-fft/tests/collections_panic.sh "$binary" "$run_log_dir/collection-panic" >"$failstop_log" 2>&1
    status=$?
    record "RESULT label=collections-failstop-driver exit=$status ranks=1,4,6 expected-child-exit=86 log=$failstop_log"
    if ((status != 0)) || [[ $(grep -c '^PASS ranks=' "$failstop_log" || true) -ne 3 ]]; then
        failures=$((failures + 1)); printf 'FAIL collections-failstop exit=%s log=%s\n' "$status" "$failstop_log"
    else
        printf 'PASS collections-failstop ranks=1,4,6 expected-child-exit=86\n'
    fi
fi

record "SUMMARY jobs=$index failures=$failures"
record "END exit=$((failures != 0)) mixed-runtime-ranks=1,4,6 native-ranks=1,4,6 producer=blocked-v8 IO=outside-scope"
if ((failures != 0)); then
    printf 'FAIL %s mixed test/driver jobs; logs=%s\n' "$failures" "$run_log_dir"
    exit 1
fi
printf 'All Mixed column-major test matrices passed; logs=%s\n' "$run_log_dir"
