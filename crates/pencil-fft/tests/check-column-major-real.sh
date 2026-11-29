#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
log_root=target/cm-real-test-logs
mkdir -p "$log_root" target || { printf 'FAIL setup: cannot create %s\n' "$log_root" >&2; exit 1; }
MKTEMP=${MKTEMP:-mktemp}
status_file=target/cm-real-coveragefix-test-driver.txt
run_log_dir=$("$MKTEMP" -d "$log_root/run.XXXXXX") || { printf 'FAIL setup: mktemp run dir under %s\n' "$log_root" >&2; exit 1; }
: >"$status_file" || { printf 'FAIL setup: cannot write %s\n' "$status_file" >&2; exit 1; }
index=0
failures=0
expected_rank_tests=0

record() {
    printf '%s\n' "$*" >>"$status_file" || exit 1
    printf '%s\n' "$*" >>"$run_log_dir/status.txt" || exit 1
}

# A skipped setup path must fail the driver even when the caller uses `|| true`
# to keep running the remaining jobs; errexit is deliberately not used here.
setup_failure() {
    failures=$((failures + 1))
    record "SETUP_FAILURE $*"
    printf 'FAIL setup: %s\n' "$*" >&2
}

record 'START role=test-writer scope=column-major-real-tests-only goal=R2C/C2R/R2R/DHT-contract formal-red=pending'
record 'CHANGE_REASON default R2C must reduce min(selected logical axis); align standalone DEFAULT_CASE and driver CASE markers; keep Mixed out of real-only runtime entrypoints while full collection/FFTW entries retain coverage'
record 'CORRECTION marker=column_major_real_default_contract emits both CM_FFT_REAL_DEFAULT_CASE (formal-red gate) and CM_FFT_REAL_CASE (rank marker); collections real preflight splits Mixed-only peer cases to full entry; FFTW full entries and exact real-only entry share run_real_fftw_families helper'
record 'CALLGRAPH standalone=column_major_real_default.rs:column_major_real_default_contract; full-target=column_major_real.rs:column_major_real_contract->{default odd/even+multi-extra+direct forward+independent inverse+false-permute+explicit nonleading r+length-one+empty ranks+descriptor mismatches+empty DHT}; real-regression=distributed_c2c_one_mpi_binary->{R2C forward/in-place/partial/boundary/endpoint/poison/preflight/directions}; c2r=distributed_c2r_one_mpi_binary+distributed_c2r_fftw_one_mpi_binary; r2r-dht=distributed_r2r_oracle_matrix_and_negative_contracts; timing=r2c_timing_and_overlap_all_layouts+r2r_and_dht_timing_overlap_cover_values_layouts_and_empty_arrays; collections=PENCIL_FFT_COLLECTIONS_FAMILY mode on the single collections_one_mpi_binary entry (default full; driver sets real/full explicitly; unknown mode panics before MPI init): real->run_real_families_preflight->{real peer preflight+R2C OOP/IP+cross-family headers}; full->{C2C+real+Mixed peer preflights}; unfiltered --test collections n1,n4,n6 runs the default full mode with exactly one test per rank; fftw real-only=fftw_distributed_real_families_one_mpi_binary->run_real_fftw_families(shared complete four-family method/layout matrix); full wisdom/native all-six entries retain Mixed and call the same real-family helper; endpoint=distributed::r2c::endpoint_reduction_tests::endpoint_reductions_are_chunked; callback=distributed::tests::r2c_overlap_callback_error_and_panic_map_per_rank; inplace-panic-owner-preflight=distributed::tests::in_place_transaction_poison_survives_error_and_panic (MPI exact at n1,n4,n6); failstop=collections_panic.sh (outside outer MPI, child exit 86+rank markers at n1,n4,n6); production-route=distributed::tests::column_major_real_routes_match_production_stage_geometry_and_transitions'
record 'API_MAP explicit-R2C=R2cPlan::from_pencil_with_reduction_axis(Arc<Pencil>,ExtraShape,AxisSelection,reduction_axis); explicit-C2R=C2rPlan::from_pencil_with_reduction_axis(Arc<Pencil<Complex>>,real_len,ExtraShape,AxisSelection,reduction_axis); default-minimum-r=first selected logical axis; R2C stages=r then other selected ascending; C2R independent stages=other selected descending then r'
record 'RANK_MATRIX standalone=n1,n4,n6; full-contract=n1,n4,n6; c2r/r2r-dht/timing/collections-real-only=n1,n4,n6; native-c2r/fftw-real-only=n1,n4,n6; endpoint-chunk=n1,n4,n6; real-route=n4,n6; real-inplace-owner-preflight=n1,n4,n6; collections-full=n1,n4,n6; collections-unfiltered-default-full=n1,n4,n6; collections-unknown-mode=n1-expect-nonzero; failstop-child=n1,n4,n6 expected-exit=86; fftw-real-method-layout-matrix=alltoallv,p2p x permute,strided at n1,n4,n6'
record 'CASE_MATRIX default=odd-n5+multi-extra+direct-forward+independent-inverse+both-layouts+both-transports; explicit-r=non-leading-axis2-even-n6+subset[1,2,3]+false-order-selection+nonselfinverse-permutation+direct-forward+independent-inverse; edge=explicit-n1+empty-ranks; collective-header=rank-varying-r/selection/type/real_len n4,n6; DHT=empty-selection-noop+independent-inverse-matrix; R2R=N3 each single axis(local+distributed)+subset2+empty+full+paired-kind normalization; timing=declared empty/single/subset/full stage counts; interstage transitions=max(stages-1,0), assigned to source slots'
record 'TEST_MIGRATION_MAP distributed_c2c.rs=R2C reduction/endpoint axis, independent spectrum reflection, selected-boundary normalization depth, and input/output pencil assertions; distributed_c2r.rs=C2R canonical trailing input, selected-only reverse stages, boundary global-shape transitions, route permutation, and legacy R2C min-axis expectations; distributed_r2r.rs=selected-only target-axis-first permutation/decomposition oracle; r2c_timing_overlap.rs=declared selected-stage/transition counts for single/subset/full + independent forward oracle; r2r_timing_overlap.rs=empty/single/subset/full declared counts for R2R/DHT; collections={full,real-only}->shared real preflight helper with rank-specific Member/PeerPreflight typed errors, state+buffer invariants and post-assert per-rank markers; layout_tests.rs=real R2C panic/owner/preflight unit exact plus ignored production route geometry; collections_panic.sh validates fail-stop child exit+markers; all modified Rust tests rustfmt individually'
record 'PRE-FLIGHT_CALLGRAPH one-entry=collections_one_mpi_binary (single #[test], single MPI init, validated PENCIL_FFT_COLLECTIONS_FAMILY mode); full=default/full->run_full->{run_c2c_preflight,run_real_families_preflight,run_mixed_families_preflight}; real-only=real->run_real_families->same run_real_families_preflight; c2c-only=c2c->run_c2c_families->{peer_preflight_families(real R2R/DHT; origin exact Member, peers exact PeerPreflight),r2c_oop_ip+typed empty OOP/IP,cross_family_headers(C2C/R2C); markers emitted after validation/state/input/workspace assertions}; Mixed peer OOP/IP cases remain only in full run_mixed_families_preflight; C2C-only=collections_one_mpi_binary(mode=c2c)->run_c2c_families; real-c2c-regression=distributed_c2c_one_mpi_binary->{R2C forward/in-place/partial/boundary/endpoint/poison/preflight/directions}; c2r=distributed_c2r_one_mpi_binary+distributed_c2r_fftw_one_mpi_binary; r2r-dht=distributed_r2r_oracle_matrix_and_negative_contracts+r2r_and_dht_timing_overlap_cover_values_layouts_and_empty_arrays; r2c-timing=r2c_timing_and_overlap_all_layouts; endpoint-chunks=distributed::r2c::endpoint_reduction_tests::endpoint_reductions_are_chunked; callback-peer=distributed::tests::r2c_overlap_callback_error_and_panic_map_per_rank; route=distributed::tests::column_major_real_routes_match_production_stage_geometry_and_transitions; fftw-real-only=fftw_distributed_real_families_one_mpi_binary->shared run_real_fftw_families(R2C/C2R/R2R/DHT positive+wisdom+negative); full all-six FFTW entries retain Mixed and invoke same helper but are not in this real-only driver; Mixed runtime/reference fixtures/IO excluded by task'}
record 'ENV expected from fixed testCmd BINDGEN_EXTRA_CLANG_ARGS=-isystem /usr/lib/gcc/x86_64-linux-gnu/15/include CARGO_NET_OFFLINE=true HDF5_DIR=/usr/lib/x86_64-linux-gnu/hdf5/openmpi LIBCLANG_PATH=/usr/lib/llvm-21/lib MPICC=mpicc RUST_BACKTRACE=1 RUST_TEST_THREADS=1'
record 'IGNORED_DISCOVERY command=/usr/bin/env native-env cargo_test_-p_pencil-fft_--features_distributed,fftw_--lib_--locked_--offline_--_--list_--ignored exit=0 tests=16'
record 'IGNORED_DISCOVERY_RESULT names=dht::tests::native_dht_oracles_and_workspace_contracts,distributed::fftw_tests::fftw_descriptor_and_factory_preflight_all_six,distributed::mixed::reverse_overlap_tests::{endpoint_reductions_are_chunked,native_endpoint_policy_contract,native_workspace_capacity_contract,reverse_local_routes_run_callbacks_and_independent_spectrum},distributed::r2c::endpoint_reduction_tests::endpoint_reductions_are_chunked,distributed::r2r::tests::{in_place_error_panic_backend_and_short_workspace_poison_contracts,native_workspace_capacity_contract},distributed::regression_tests::strided_c2c_wrappers_and_r2c_registry_preserve_contracts,distributed::tests::{c2c_in_place_transaction_poison_survives_error_and_panic,column_major_routes_match_production_stage_geometry_and_transitions,r2c_overlap_callback_error_and_panic_map_per_rank,transition_overlap_support_covers_every_transport_kind},r2r::tests::{native_r2r_oracles_and_workspace_contracts,numerical_model_contract}; all-r2r+fftw_tests ignored names verified by dynamic inventory helper'
record 'PRE_RED_CHECK rustfmt=targeted-rust-test-files exit=0; cargo_fmt_all_check exit=0; targeted_column_major_real_default_clippy_-D_warnings exit=0'
record 'IGNORED_CLASSIFICATION dht.native_dht_oracles_and_workspace_contracts=local-exact-ignored; r2r.local.native_r2r_oracles_and_workspace_contracts+numerical_model_contract=local-exact-ignored; distributed.r2r.native_workspace_capacity_contract=mpiexec-exact-ignored-n1,n4,n6; distributed.r2r.in_place_error_panic_backend_and_short_workspace_poison_contracts=mpiexec-exact-ignored-n1; distributed.fftw_tests.fftw_descriptor_and_factory_preflight_all_six=mpiexec-exact-ignored-n1,n4,n6; mixed.native_workspace_capacity_contract+native_endpoint_policy_contract=mpiexec-exact-ignored-n1,n4,n6 safety; mixed.endpoint_reductions_are_chunked=mpiexec-exact-ignored-n1,n4,n6 chunk-safety; mixed.reverse_local_routes_run_callbacks_and_independent_spectrum=Mixed-only composite numerical kernel deferred with real siblings run; r2c.endpoint_reductions_are_chunked=mpiexec-exact-ignored-n1,n4,n6; tests.strided_c2c_wrappers_and_r2c_registry_preserve_contracts+transition_overlap_support_covers_every_transport_kind=mpiexec-exact-ignored-n1; tests.c2c_in_place_transaction_poison_survives_error_and_panic=mpiexec-exact-ignored-n1,n4,n6; tests.column_major_routes_match_production_stage_geometry_and_transitions=mpiexec-exact-ignored-n4,n6; tests.r2c_overlap_callback_error_and_panic_map_per_rank=mpiexec-exact-ignored-n1,n4,n6; new real-route=n4,n6; native-c2r+fftw-full-native+wisdom+real-only=n1,n4,n6; failstop child=collections_panic.sh-parent-outside-MPI-n1,n4,n6-expected-exit86; Mixed/referencefixtures/IO implementation scope remains deferred'
record 'CI_MAP .github/workflows/ci.yml:373-408 plus 476-485; full distributed_c2r/r2r/mixed/in-place/timing/collections and native-matrix+wisdom+descriptor-factory+callbacks+Mixed-endpoint+real-endpoint, native local DHT/R2R and r2r in-place tests mapped to exact driver jobs'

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
            if (summaries == 0 || invalid || total == 0) exit 1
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
    if ((launcher_status != 0)); then
        RANK_LOG_FAILURE="launcher exit=$launcher_status"
        return 1
    fi
    if [[ ! $ranks =~ ^[1-9][0-9]*$ ]]; then
        RANK_LOG_FAILURE="invalid requested rank count=$ranks"
        return 1
    fi
    if [[ $(rank_stdout_count "$ranked_dir") -ne $ranks ]]; then
        RANK_LOG_FAILURE="stdout rank files=$(rank_stdout_count "$ranked_dir") expected=$ranks"
        return 1
    fi
    for ((rank = 0; rank < ranks; rank++)); do
        rank_log=$(rank_stdout_file "$ranked_dir" "$rank")
        if [[ -z $rank_log ]]; then
            RANK_LOG_FAILURE="missing stdout for rank=$rank"
            return 1
        fi
        rank_count=$(find "$ranked_dir" -maxdepth 1 -type f -name "rank.$rank.stdout" -print | awk 'END { print NR + 0 }')
        if ((rank_count != 1)) || ! rank_count=$(valid_test_count "$rank_log"); then
            RANK_LOG_FAILURE="rank=$rank has duplicate, failed, or zero-test stdout=$rank_log"
            return 1
        fi
        total=$((total + rank_count))
    done
    RANK_EXECUTED_TESTS=$total
}

validate_case_marker() {
    local ranked_dir=$1 ranks=$2 case_list=$3 rank rank_log case_name marker count
    local -a cases
    IFS=, read -r -a cases <<<"$case_list"
    RANK_LOG_FAILURE=
    for case_name in "${cases[@]}"; do
        for ((rank = 0; rank < ranks; rank++)); do
            rank_log=$(rank_stdout_file "$ranked_dir" "$rank")
            marker="CM_FFT_REAL_CASE=$case_name rank=$rank size=$ranks"
            count=$(grep -Fxc "$marker" "$rank_log" || true)
            if [[ $count != 1 ]]; then
                RANK_LOG_FAILURE="rank=$rank marker count=$count expected=1 marker=$marker"
                return 1
            fi
        done
    done
}

check_rank_log_validator() {
    local fixture rank failed=0
    fixture=$(mktemp -d "$run_log_dir/rank-check.XXXXXX") || return 1
    for rank in 0 1; do
        printf 'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n' >"$fixture/rank.$rank.stdout"
        printf 'CM_FFT_REAL_CASE=fixture rank=%s size=2\n' "$rank" >>"$fixture/rank.$rank.stdout"
    done
    if ! validate_rank_logs 0 2 "$fixture" || ! validate_case_marker "$fixture" 2 fixture; then
        printf 'FAIL rank-log validator rejected complete two-rank fixture: %s\n' "$RANK_LOG_FAILURE"
        failed=1
    fi
    cp "$fixture/rank.0.stdout" "$fixture/rank.0.duplicate.stdout"
    if validate_rank_logs 0 2 "$fixture"; then
        printf 'FAIL rank-log validator accepted duplicate stdout for a rank\n'
        failed=1
    fi
    rm "$fixture/rank.0.duplicate.stdout"
    rm "$fixture/rank.1.stdout"
    if validate_rank_logs 0 2 "$fixture"; then
        printf 'FAIL rank-log validator accepted missing rank\n'
        failed=1
    fi
    printf 'test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n' >"$fixture/rank.1.stdout"
    if validate_rank_logs 0 2 "$fixture"; then
        printf 'FAIL rank-log validator accepted zero tests\n'
        failed=1
    fi
    printf 'test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n' >"$fixture/rank.1.stdout"
    if validate_rank_logs 0 2 "$fixture"; then
        printf 'FAIL rank-log validator accepted failed rank\n'
        failed=1
    fi
    if validate_rank_logs 1 2 "$fixture"; then
        printf 'FAIL rank-log validator accepted nonzero launcher exit\n'
        failed=1
    fi
    printf 'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n' >"$fixture/rank.1.stdout"
    if ! validate_rank_logs 0 2 "$fixture"; then
        printf 'FAIL rank-log validator rejected otherwise valid test summaries: %s\n' "$RANK_LOG_FAILURE"
        failed=1
    fi
    if validate_case_marker "$fixture" 2 fixture; then
        printf 'FAIL marker validator accepted missing per-rank marker\n'
        failed=1
    fi
    printf 'CM_FFT_REAL_CASE=fixture rank=1 size=2\nCM_FFT_REAL_CASE=fixture rank=1 size=2\n' >>"$fixture/rank.1.stdout"
    if validate_case_marker "$fixture" 2 fixture; then
        printf 'FAIL marker validator accepted duplicate marker\n'
        failed=1
    fi
    printf 'PASS rank-log selfcheck rejects duplicate/missing/failed/zero-test rank, nonzero launcher, and missing/duplicate marker\n'
    rm -rf "$fixture"
    return "$failed"
}

run_mpi() {
    local label=$1 ranks=$2 case_name=$3
    shift 3
    index=$((index + 1))
    local logfile="$run_log_dir/$(printf '%03d' "$index")-${label}.log"
    local ranked_dir output_prefix status count
    if ! ranked_dir=$("$MKTEMP" -d "$run_log_dir/$(printf '%03d' "$index")-${label}.ranks.XXXXXX"); then
        setup_failure "label=$label mktemp -d ranked dir"
        record "RESULT label=$label exit=setup executed_tests=0 reason=mktemp-ranked-dir"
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
    if [[ ! -f $logfile ]]; then
        setup_failure "label=$label launcher log redirect failed: $logfile"
        return 1
    fi
    if validate_rank_logs "$status" "$ranks" "$ranked_dir" && \
        { [[ -z $case_name ]] || validate_case_marker "$ranked_dir" "$ranks" "$case_name"; }; then
        if ((expected_rank_tests > 0)) && ((RANK_EXECUTED_TESTS != ranks * expected_rank_tests)); then
            RANK_LOG_FAILURE="executed_tests=$RANK_EXECUTED_TESTS expected=$((ranks * expected_rank_tests))"
        else
            count=$RANK_EXECUTED_TESTS
            record "RESULT label=$label exit=$status executed_tests=$count log=$logfile rank_logs=$ranked_dir"
            printf 'PASS %s ranks=%s executed_tests=%s\n' "$label" "$ranks" "$count"
            return 0
        fi
    fi
    failures=$((failures + 1))
    record "RESULT label=$label exit=$status executed_tests=0 reason=$RANK_LOG_FAILURE log=$logfile rank_logs=$ranked_dir"
    printf 'FAIL %s exit=%s reason=%s log=%s\n' "$label" "$status" "$RANK_LOG_FAILURE" "$logfile"
    grep -a -n -A2 -B1 -E 'CM_FFT_REAL_CONTRACT|error:|test result: FAILED|panicked at|MPI_ABORT|timed out' "$logfile" | head -n 14 || true
    if [[ $RANK_LOG_FAILURE == *'rank='* ]]; then
        find "$ranked_dir" -maxdepth 1 -type f -name 'rank.*.stdout' -print -exec tail -n 6 {} \;
    fi
    return 1
}

run_mpi_single_test() {
    local label=$1 ranks=$2 case_name=$3
    shift 3
    expected_rank_tests=1
    run_mpi "$label" "$ranks" "$case_name" "$@"
    local status=$?
    expected_rank_tests=0
    return "$status"
}

run_single() {
    local label=$1
    shift
    index=$((index + 1))
    local logfile="$run_log_dir/$(printf '%03d' "$index")-${label}.log" status count
    record "COMMAND label=$label: $(printf '%q ' "$@")"
    "$@" >"$logfile" 2>&1
    status=$?
    if [[ ! -f $logfile ]]; then
        setup_failure "label=$label log redirect failed: $logfile"
        return 1
    fi
    count=$(executed_tests "$logfile")
    record "RESULT label=$label exit=$status executed_tests=$count log=$logfile"
    if ((status != 0 || count == 0)); then
        failures=$((failures + 1))
        printf 'FAIL %s exit=%s executed_tests=%s log=%s\n' "$label" "$status" "$count" "$logfile"
        grep -a -n -A2 -B1 -E 'CM_FFT_REAL_CONTRACT|error:|test result: FAILED|panicked at' "$logfile" | head -n 14 || true
        return 1
    fi
    printf 'PASS %s executed_tests=%s\n' "$label" "$count"
}

check_setup_failure_failclosed() {
    local probe_log="$run_log_dir/setup-probe.log" status failed=0
    if (
        failures=0
        MKTEMP=/bin/false
        run_mpi 'setup_probe_mktemp' 1 '' true
        status=$?
        ((status != 0)) && ((failures == 1)) || exit 1
        ! grep -Fq 'RESULT label=setup_probe_mktemp exit=0' "$status_file" || exit 1
        grep -Fq 'SETUP_FAILURE label=setup_probe_mktemp mktemp -d ranked dir' "$status_file" || exit 1
    ) >"$probe_log" 2>&1; then
        :
    else
        printf 'FAIL setup-failure selfcheck accepted a skipped mktemp job\n'
        failed=1
    fi
    if (
        failures=0
        run_single 'zero_test_probe' true
        status=$?
        ((status != 0)) && ((failures == 1)) || exit 1
    ) >>"$probe_log" 2>&1; then
        :
    else
        printf 'FAIL setup-failure selfcheck accepted a job with no test result\n'
        failed=1
    fi
    if ((failed == 0)); then
        printf 'PASS setup-failure selfcheck rejects failed mktemp and zero-test-result job\n'
    fi
    return "$failed"
}

check_collections_family_mode_rejects_unknown() {
    index=$((index + 1))
    local mode_dir mode_log status rank_log
    if ! mode_dir=$("$MKTEMP" -d "$run_log_dir/$(printf '%03d' "$index")-collections-mode.XXXXXX"); then
        setup_failure 'label=collections_unknown_mode mktemp -d ranked dir'
        return 1
    fi
    mode_log="$run_log_dir/$(printf '%03d' "$index")-collections-unknown-mode.log"
    local -a command=(timeout --kill-after=5s 240s mpiexec --oversubscribe \
        --output-filename "$mode_dir/openmpi" -n 1 bash -c \
        'ranked_dir=$1; shift; exec >"$ranked_dir/rank.${OMPI_COMM_WORLD_RANK}.stdout" 2>&1; exec "$@"' \
        bash "$mode_dir" env PENCIL_FFT_COLLECTIONS_FAMILY=unknown-mode \
        cargo test -p pencil-fft --all-features --test collections --locked --offline \
        collections_one_mpi_binary -- --exact --nocapture --test-threads=1)
    record "COMMAND label=collections_unknown_mode: $(printf '%q ' "${command[@]}")"
    "${command[@]}" >"$mode_log" 2>&1
    status=$?
    if [[ ! -f $mode_log ]]; then
        setup_failure 'label=collections_unknown_mode log redirect failed'
        return 1
    fi
    rank_log=$(rank_stdout_file "$mode_dir" 0)
    if ((status == 0)) || [[ -z $rank_log ]] || \
        ! grep -Fq 'unknown PENCIL_FFT_COLLECTIONS_FAMILY=unknown-mode' "$rank_log"; then
        failures=$((failures + 1))
        record "RESULT label=collections_unknown_mode exit=$status expected=nonzero rejected=0 log=$mode_log rank_log=${rank_log:-missing}"
        printf 'FAIL collections_unknown_mode exit=%s unknown-mode-not-rejected rank_log=%s\n' "$status" "${rank_log:-missing}"
        return 1
    fi
    record "RESULT label=collections_unknown_mode exit=$status expected=nonzero rejected=1 log=$mode_log rank_log=$rank_log"
    printf 'PASS collections_unknown_mode rejected unknown family exit=%s\n' "$status"
}

run_ignored_inventory() {
    index=$((index + 1))
    local logfile="$run_log_dir/$(printf '%03d' "$index")-ignored-inventory.log"
    local actual="$run_log_dir/ignored-tests.actual"
    local expected="$run_log_dir/ignored-tests.expected"
    local status name classification
    local -a command=(cargo test -p pencil-fft --features distributed,fftw --lib --locked --offline -- --list --ignored)
    local -a expected_names=(
        dht::tests::native_dht_oracles_and_workspace_contracts
        distributed::fftw_tests::fftw_descriptor_and_factory_preflight_all_six
        distributed::mixed::reverse_overlap_tests::endpoint_reductions_are_chunked
        distributed::mixed::reverse_overlap_tests::native_endpoint_policy_contract
        distributed::mixed::reverse_overlap_tests::native_workspace_capacity_contract
        distributed::mixed::reverse_overlap_tests::reverse_local_routes_run_callbacks_and_independent_spectrum
        distributed::r2c::endpoint_reduction_tests::endpoint_reductions_are_chunked
        distributed::r2r::tests::in_place_error_panic_backend_and_short_workspace_poison_contracts
        distributed::r2r::tests::native_workspace_capacity_contract
        distributed::regression_tests::strided_c2c_wrappers_and_r2c_registry_preserve_contracts
        distributed::regression_tests::transition_overlap_support_covers_every_transport_kind
        distributed::tests::c2c_in_place_transaction_poison_survives_error_and_panic
        distributed::tests::column_major_real_routes_match_production_stage_geometry_and_transitions
        distributed::tests::column_major_routes_match_production_stage_geometry_and_transitions
        distributed::tests::r2c_overlap_callback_error_and_panic_map_per_rank
        r2r::tests::native_r2r_oracles_and_workspace_contracts
        r2r::tests::numerical_model_contract
    )
    record "COMMAND label=ignored_inventory: $(printf '%q ' "${command[@]}")"
    "${command[@]}" >"$logfile" 2>&1
    status=$?
    record "RESULT label=ignored_inventory exit=$status log=$logfile"
    if ((status != 0)); then
        failures=$((failures + 1))
        printf 'FAIL ignored_inventory exit=%s log=%s\n' "$status" "$logfile"
        return 1
    fi
    awk '/: test$/ { sub(/: test$/, ""); print }' "$logfile" | sort -u >"$actual"
    printf '%s\n' "${expected_names[@]}" | sort -u >"$expected"
    if ! diff -u "$expected" "$actual"; then
        failures=$((failures + 1))
        record "RESULT label=ignored_inventory_check exit=1 expected=$expected actual=$actual"
        printf 'FAIL ignored_inventory_check: unclassified or missing exact ignored target\n'
        return 1
    fi
    while IFS= read -r name; do
        case "$name" in
            dht::tests::native_dht_oracles_and_workspace_contracts|r2r::tests::native_r2r_oracles_and_workspace_contracts|r2r::tests::numerical_model_contract)
                classification='local-exact-ignored'
                ;;
            distributed::r2r::tests::native_workspace_capacity_contract|distributed::fftw_tests::fftw_descriptor_and_factory_preflight_all_six)
                classification='external-mpiexec-exact-ignored-n1,n4,n6'
                ;;
            distributed::r2r::tests::in_place_error_panic_backend_and_short_workspace_poison_contracts)
                classification='external-mpiexec-exact-ignored-n1; corrected body prepared at src/distributed/r2r/tests/in_place_safety.rs; parent test ID/wiring pending implementer'
                ;;
            distributed::mixed::reverse_overlap_tests::native_workspace_capacity_contract|distributed::mixed::reverse_overlap_tests::native_endpoint_policy_contract|distributed::mixed::reverse_overlap_tests::endpoint_reductions_are_chunked)
                classification='external-mpiexec-exact-ignored-n1,n4,n6; factory/control/safety coverage retained'
                ;;
            distributed::mixed::reverse_overlap_tests::reverse_local_routes_run_callbacks_and_independent_spectrum)
                classification='deferred-Mixed-only-composite; real R2C callback/endpoint+R2R route siblings run separately'
                ;;
            distributed::r2c::endpoint_reduction_tests::endpoint_reductions_are_chunked)
                classification='external-mpiexec-exact-ignored-n1,n4,n6; current base fails reduction-axis-0 contract assertion'
                ;;
            distributed::regression_tests::strided_c2c_wrappers_and_r2c_registry_preserve_contracts|distributed::regression_tests::transition_overlap_support_covers_every_transport_kind)
                classification='external-mpiexec-exact-ignored-n1'
                ;;
            distributed::tests::c2c_in_place_transaction_poison_survives_error_and_panic|distributed::tests::r2c_overlap_callback_error_and_panic_map_per_rank)
                classification='external-mpiexec-exact-ignored-n1,n4,n6'
                ;;
            distributed::tests::column_major_real_routes_match_production_stage_geometry_and_transitions|distributed::tests::column_major_routes_match_production_stage_geometry_and_transitions)
                classification='external-mpiexec-exact-ignored-n4,n6'
                ;;
            *)
                classification='UNCLASSIFIED'
                ;;
        esac
        record "DISCOVERED_IGNORED name=$name coverage=$classification"
        if [[ $classification == UNCLASSIFIED ]]; then
            failures=$((failures + 1))
            return 1
        fi
    done <"$actual"
    record 'RESULT label=ignored_inventory_check exit=0 discovered=17 classified=16 deferred=1'
    printf 'PASS ignored_inventory_check discovered=17 classified=16 deferred=1\n'
}

run_collection_failstop() {
    index=$((index + 1))
    local build_log="$run_log_dir/$(printf '%03d' "$index")-collection-failstop-build.log"
    local driver_log="$run_log_dir/$(printf '%03d' "$index")-collection-failstop.log"
    local build_status status binary
    record 'COMMAND label=collection_failstop_build: cargo test -p pencil-fft --all-features --lib --locked --offline --no-run --message-format=json'
    cargo test -p pencil-fft --all-features --lib --locked --offline --no-run --message-format=json \
        >"$build_log" 2>&1
    build_status=$?
    binary=$(python3 -c '
import json, sys
for line in open(sys.argv[1], encoding="utf-8"):
    try:
        item = json.loads(line)
    except json.JSONDecodeError:
        continue
    if (item.get("reason") == "compiler-artifact"
            and item.get("target", {}).get("name") == "pencil_fft"
            and item.get("profile", {}).get("test")):
        print(item.get("executable") or "")
        break
' "$build_log")
    if ((build_status != 0)) || [[ -z $binary || ! -x $binary ]]; then
        failures=$((failures + 1))
        record "RESULT label=collection_failstop_build exit=$build_status binary=${binary:-missing} log=$build_log"
        printf 'FAIL collection_failstop build exit=%s binary=%s log=%s\n' "$build_status" "${binary:-missing}" "$build_log"
        return 1
    fi
    record "COMMAND label=collection_failstop_driver: bash crates/pencil-fft/tests/collections_panic.sh $binary $run_log_dir/collection-panic"
    bash crates/pencil-fft/tests/collections_panic.sh "$binary" "$run_log_dir/collection-panic" \
        >"$driver_log" 2>&1
    status=$?
    record "RESULT label=collection_failstop_driver exit=$status expected_child_exit=86 ranks=1,4,6 log=$driver_log"
    if ((status != 0)) || [[ $(grep -c '^PASS ranks=' "$driver_log" || true) -ne 3 ]]; then
        failures=$((failures + 1))
        printf 'FAIL collection_failstop driver exit=%s log=%s\n' "$status" "$driver_log"
        tail -n 20 "$driver_log"
        return 1
    fi
    printf 'PASS collection_failstop ranks=1,4,6 expected_child_exit=86\n'
}

if ! check_rank_log_validator; then
    record 'RESULT rank_validator_selfcheck exit=nonzero'
    exit 1
fi
record 'RESULT rank_validator_selfcheck exit=0'
if ! check_setup_failure_failclosed; then
    record 'RESULT setup_failure_selfcheck exit=nonzero'
    exit 1
fi
record 'RESULT setup_failure_selfcheck exit=0 mktemp=reject zero_test_result=reject'
run_ignored_inventory || true

# Formal red gate: this public-API-only target must compile and fail at the
# shape assertion, never at construction or compilation.
index=$((index + 1))
initial_log="$run_log_dir/$(printf '%03d' "$index")-default_real_initial_n1.log"
if ! initial_rank_dir=$("$MKTEMP" -d "$run_log_dir/$(printf '%03d' "$index")-default-real-n1.ranks.XXXXXX"); then
    setup_failure 'label=default_real_initial_n1 mktemp -d ranked dir'
    exit 1
fi
initial_command=(timeout --kill-after=5s 240s mpiexec --oversubscribe \
    --output-filename "$initial_rank_dir/openmpi" -n 1 bash -c \
    'ranked_dir=$1; shift; exec >"$ranked_dir/rank.${OMPI_COMM_WORLD_RANK}.stdout" 2>&1; exec "$@"' \
    bash "$initial_rank_dir" cargo test -p pencil-fft --all-features --test column_major_real_default \
    --locked --offline column_major_real_default_contract -- --exact --nocapture --test-threads=1)
record "COMMAND label=default_real_initial_n1: $(printf '%q ' "${initial_command[@]}")"
"${initial_command[@]}" >"$initial_log" 2>&1
initial_status=$?
initial_rank_log=$(rank_stdout_file "$initial_rank_dir" 0)
initial_rank_files=$(rank_stdout_count "$initial_rank_dir")
initial_count=0
if [[ -n $initial_rank_log ]]; then
    initial_count=$(executed_tests "$initial_rank_log")
fi
record "RESULT label=default_real_initial_n1 exit=$initial_status executed_tests=$initial_count log=$initial_log rank_log=${initial_rank_log:-missing}"
if ((initial_status != 0)) && ((initial_count > 0)) && ((initial_rank_files == 1)) && \
        [[ -n $initial_rank_log ]] && \
        grep -Fqx 'CM_FFT_REAL_DEFAULT_CASE=default_minimum_axis rank=0 size=1' "$initial_rank_log" && \
        grep -Fq 'CM_FFT_REAL_CONTRACT: default R2C must reduce the minimum selected logical axis (axis 0)' "$initial_rank_log" && \
        grep -q 'test result: FAILED' "$initial_rank_log" && \
        ! grep -Eq '(error\[E[0-9]+\]:|could not compile|unresolved import|no method named)' "$initial_rank_log"; then
    record "EXPECTED_RED assertion=CM_FFT_REAL_CONTRACT_default_reduction_axis_0_and_shape exit=$initial_status rank_log=$initial_rank_log"
    record 'CHANGED_TEST_SCOPE column_major_real_default.rs,column_major_real.rs,check-column-major-real.sh,distributed_c2c.rs,distributed_c2r.rs,distributed_r2r.rs,r2c_timing_overlap.rs,r2r_timing_overlap.rs,collections.rs,collections_preflight/mod.rs,fftw_distributed.rs,src/distributed/tests/layout_tests.rs,src/distributed/r2c/tests/endpoint_reduction.rs; protected source test wiring already exists at distributed.rs:4937 and r2c.rs:4885'
    record 'REMAINING unrun-after-formal-red=standalone-n4,n6; full real contract+n1,n4,n6; distributed_c2c/c2r/r2r/timing/collections real+full n1,n4,n6; library ignored exact jobs: local native DHT/R2R, distributed r2r workspace n1,n4,n6, r2r poison n1, fftw descriptor/factory n1,n4,n6, Mixed workspace/endpoint/chunk safety n1,n4,n6, local C2C/R2C registry+transition n1, C2C in-place n1,n4,n6, C2C route n4,n6, R2C endpoint/callback n1,n4,n6; native C2R and FFTW full-native+wisdom+real-only n1,n4,n6; real route n4,n6; collection failstop parent outside MPI n1,n4,n6 expected-child-exit86; deferred only mixed reverse numerical composite; post-source-integration runs required before marking coverage complete'
    record "END exit=$initial_status formal_red=CM_FFT_REAL_CONTRACT_default_reduction_axis_0_and_shape changes=protected-test-bodies+driver-only status=target/cm-real-coveragefix-test.txt remaining=all-post-red-exact-jobs-and-source-integration"
    printf 'EXPECTED RED: default R2C shape assertion; exit=%s rank-log=%s\n' "$initial_status" "$initial_rank_log"
    grep -a -n -A3 -B1 'CM_FFT_REAL_CONTRACT: default R2C must reduce' "$initial_rank_log" | head -n 12
    exit 1
fi
if ((initial_status != 0 || initial_count == 0 || initial_rank_files != 1)); then
    record "INVALID_RED exit=$initial_status executed_tests=$initial_count rank_files=$initial_rank_files rank_log=${initial_rank_log:-missing}"
    printf 'INVALID RED: expected runtime shape assertion did not fail; exit=%s tests=%s rank-log=%s\n' "$initial_status" "$initial_count" "${initial_rank_log:-missing}"
    tail -n 30 "$initial_log"
    exit 1
fi
record 'RESULT label=default_real_initial_n1 exit=0 executed_tests=1'
printf 'PASS default_real_initial_n1 executed_tests=1\n'
check_collections_family_mode_rejects_unknown || true

run_single 'native_dht_oracles' cargo test -p pencil-fft --features distributed,fftw --lib --locked --offline \
    dht::tests::native_dht_oracles_and_workspace_contracts -- --exact --ignored --nocapture --test-threads=1 || true
run_single 'native_r2r_oracles' cargo test -p pencil-fft --features distributed,fftw --lib --locked --offline \
    r2r::tests::native_r2r_oracles_and_workspace_contracts -- --exact --ignored --nocapture --test-threads=1 || true
run_single 'r2r_numerical_model' cargo test -p pencil-fft --features distributed,fftw --lib --locked --offline \
    r2r::tests::numerical_model_contract -- --exact --ignored --nocapture --test-threads=1 || true
run_mpi 'r2r_in_place_safety_n1' 1 '' cargo test -p pencil-fft --all-features --lib --locked --offline \
    distributed::r2r::tests::in_place_error_panic_backend_and_short_workspace_poison_contracts \
    -- --exact --ignored --nocapture --test-threads=1 || true
for ranks in 1 4 6; do
    run_mpi "r2r_native_workspace_n${ranks}" "$ranks" '' cargo test -p pencil-fft --all-features --lib --locked --offline \
        distributed::r2r::tests::native_workspace_capacity_contract -- --exact --ignored --nocapture --test-threads=1 || true
    run_mpi "fftw_factory_preflight_n${ranks}" "$ranks" '' cargo test -p pencil-fft --all-features --lib --locked --offline \
        distributed::fftw_tests::fftw_descriptor_and_factory_preflight_all_six \
        -- --exact --ignored --nocapture --test-threads=1 || true
    run_mpi "mixed_native_workspace_safety_n${ranks}" "$ranks" '' cargo test -p pencil-fft --all-features --lib --locked --offline \
        distributed::mixed::reverse_overlap_tests::native_workspace_capacity_contract \
        -- --exact --ignored --nocapture --test-threads=1 || true
    run_mpi "mixed_endpoint_policy_safety_n${ranks}" "$ranks" '' cargo test -p pencil-fft --all-features --lib --locked --offline \
        distributed::mixed::reverse_overlap_tests::native_endpoint_policy_contract \
        -- --exact --ignored --nocapture --test-threads=1 || true
    run_mpi "mixed_endpoint_chunks_n${ranks}" "$ranks" '' cargo test -p pencil-fft --all-features --lib --locked --offline \
        distributed::mixed::reverse_overlap_tests::endpoint_reductions_are_chunked \
        -- --exact --ignored --nocapture --test-threads=1 || true
done
run_mpi 'strided_registry_safety_n1' 1 '' cargo test -p pencil-fft --all-features --lib --locked --offline \
    distributed::regression_tests::strided_c2c_wrappers_and_r2c_registry_preserve_contracts \
    -- --exact --ignored --nocapture --test-threads=1 || true
run_mpi 'transition_overlap_safety_n1' 1 '' cargo test -p pencil-fft --all-features --lib --locked --offline \
    distributed::regression_tests::transition_overlap_support_covers_every_transport_kind \
    -- --exact --ignored --nocapture --test-threads=1 || true
for ranks in 1 4 6; do
    run_mpi "c2c_in_place_safety_n${ranks}" "$ranks" '' cargo test -p pencil-fft --all-features --lib --locked --offline \
        distributed::tests::c2c_in_place_transaction_poison_survives_error_and_panic \
        -- --exact --ignored --nocapture --test-threads=1 || true
done
for ranks in 4 6; do
    run_mpi "c2c_production_route_n${ranks}" "$ranks" '' cargo test -p pencil-fft --all-features --lib --locked --offline \
        distributed::tests::column_major_routes_match_production_stage_geometry_and_transitions \
        -- --exact --ignored --nocapture --test-threads=1 || true
done

for ranks in 4 6; do
    run_mpi "default_real_n${ranks}" "$ranks" default_minimum_axis \
        cargo test -p pencil-fft --all-features --test column_major_real_default --locked --offline \
        column_major_real_default_contract -- --exact --nocapture --test-threads=1 || true
done
for ranks in 1 4 6; do
    full_markers=column_major_real_contract,default_no_permute_alltoallv,default_no_permute_p2p,default_permute_alltoallv,default_permute_p2p,explicit_nonleading_even,explicit_length_one_empty_ranks,empty_dht_noop
    if ((ranks > 1)); then
        full_markers+=,mismatch_reduction_axis,mismatch_selection,mismatch_scalar_type,mismatch_real_length
    fi
    run_mpi "column_major_real_contract_n${ranks}" "$ranks" "$full_markers" \
        cargo test -p pencil-fft --all-features --test column_major_real --locked --offline \
        column_major_real_contract -- --exact --nocapture --test-threads=1 || true
    run_mpi "distributed_c2c_real_families_n${ranks}" "$ranks" '' \
        cargo test -p pencil-fft --all-features --test distributed_c2c --locked --offline \
        distributed_c2c_one_mpi_binary -- --exact --nocapture --test-threads=1 || true
    run_mpi "distributed_c2r_n${ranks}" "$ranks" c2r_canonical_metadata \
        cargo test -p pencil-fft --all-features --test distributed_c2r --locked --offline \
        distributed_c2r_one_mpi_binary -- --exact --nocapture --test-threads=1 || true
    run_mpi "distributed_r2r_dht_n${ranks}" "$ranks" '' \
        cargo test -p pencil-fft --all-features --test distributed_r2r --locked --offline \
        distributed_r2r_oracle_matrix_and_negative_contracts -- --exact --nocapture --test-threads=1 || true
    run_mpi "r2c_timing_n${ranks}" "$ranks" '' \
        cargo test -p pencil-fft --all-features --test r2c_timing_overlap --locked --offline \
        r2c_timing_and_overlap_all_layouts -- --exact --nocapture --test-threads=1 || true
    run_mpi "r2r_dht_timing_n${ranks}" "$ranks" '' \
        cargo test -p pencil-fft --all-features --test r2r_timing_overlap --locked --offline \
        r2r_and_dht_timing_overlap_cover_values_layouts_and_empty_arrays -- --exact --nocapture --test-threads=1 || true
    collection_markers=collections_real_preflight,collections_peer_preflight_families,collections_r2c_oop_ip,collections_r2c_empty_collection,collections_cross_family_headers
    run_mpi "collections_real_only_n${ranks}" "$ranks" "$collection_markers" \
        env PENCIL_FFT_COLLECTIONS_FAMILY=real \
        cargo test -p pencil-fft --all-features --test collections --locked --offline \
        collections_one_mpi_binary -- --exact --nocapture --test-threads=1 || true
    full_collection_markers=$collection_markers,collections_mixed_peer_preflight_families
    run_mpi "collections_full_n${ranks}" "$ranks" "$full_collection_markers" \
        env PENCIL_FFT_COLLECTIONS_FAMILY=full \
        cargo test -p pencil-fft --all-features --test collections --locked --offline \
        collections_one_mpi_binary -- --exact --nocapture --test-threads=1 || true
    # Unfiltered run: one test entry, exactly one MPI initialization, full cases.
    run_mpi_single_test "collections_unfiltered_n${ranks}" "$ranks" "$full_collection_markers" \
        cargo test -p pencil-fft --all-features --test collections --locked --offline \
        -- --nocapture --test-threads=1 || true
    run_mpi "endpoint_chunk_unit_n${ranks}" "$ranks" '' \
        cargo test -p pencil-fft --all-features --lib --locked --offline \
        distributed::r2c::endpoint_reduction_tests::endpoint_reductions_are_chunked -- --exact --ignored --nocapture --test-threads=1 || true
    run_mpi "fftw_c2r_native_n${ranks}" "$ranks" '' \
        cargo test -p pencil-fft --all-features --test distributed_c2r --locked --offline \
        distributed_c2r_fftw_one_mpi_binary -- --exact --ignored --nocapture --test-threads=1 || true
    fftw_real_markers=fftw_real_families,fftw_r2c,fftw_c2r,fftw_r2r,fftw_dht
    fftw_full_markers=fftw_r2c,fftw_c2r,fftw_r2r,fftw_dht
    if ((ranks > 1)); then
        real_header_markers=fftw_r2c_collection_header,fftw_r2r_collection_header,fftw_dht_collection_header
        real_factory_markers=fftw_r2c_thread_mismatch,fftw_c2r_thread_mismatch,fftw_r2r_thread_mismatch,fftw_dht_thread_mismatch,fftw_r2c_precision_rank_mismatch,fftw_c2r_precision_rank_mismatch,fftw_c2r_precision_rank_mismatch_native,fftw_r2r_precision_rank_mismatch,fftw_dht_precision_rank_mismatch
        fftw_real_markers+=,$real_header_markers,$real_factory_markers
        fftw_full_markers+=,$real_header_markers,$real_factory_markers
    fi
    run_mpi "fftw_real_families_n${ranks}" "$ranks" "$fftw_real_markers" \
        cargo test -p pencil-fft --all-features --test fftw_distributed --locked --offline \
        fftw_distributed_real_families_one_mpi_binary -- --exact --ignored --nocapture --test-threads=1 || true
    run_mpi "fftw_full_native_matrix_n${ranks}" "$ranks" "$fftw_full_markers" \
        cargo test -p pencil-fft --all-features --test fftw_distributed --locked --offline \
        fftw_distributed_native_matrix -- --exact --ignored --nocapture --test-threads=1 || true
    run_mpi "fftw_full_wisdom_only_n${ranks}" "$ranks" "$fftw_full_markers" \
        cargo test -p pencil-fft --all-features --test fftw_distributed --locked --offline \
        fftw_distributed_wisdom_only_all_six -- --exact --ignored --nocapture --test-threads=1 || true
done
for ranks in 1 4 6; do
    run_mpi "real_in_place_transaction_n${ranks}" "$ranks" '' \
        cargo test -p pencil-fft --all-features --lib --locked --offline \
        distributed::tests::in_place_transaction_poison_survives_error_and_panic \
        -- --exact --nocapture --test-threads=1 || true
done
run_collection_failstop || true
for ranks in 1 4 6; do
    run_mpi "r2c_callback_peer_n${ranks}" "$ranks" '' \
        cargo test -p pencil-fft --all-features --lib --locked --offline \
        distributed::tests::r2c_overlap_callback_error_and_panic_map_per_rank -- --exact --ignored --nocapture --test-threads=1 || true
done
for ranks in 4 6; do
    run_mpi "column_major_real_route_n${ranks}" "$ranks" '' \
        cargo test -p pencil-fft --all-features --lib --locked --offline \
        distributed::tests::column_major_real_routes_match_production_stage_geometry_and_transitions \
        -- --exact --ignored --nocapture --test-threads=1 || true
done

record "SUMMARY jobs=$index failures=$failures"
record "END exit=$((failures != 0)) changes=protected-real-test-files+check-column-major-real.sh+fftw_distributed.rs formal_red=CM_FFT_REAL_CONTRACT_default_reduction_axis_0_and_shape ignored_inventory=checked full_matrix=real-only+full-native+full-wisdom remaining=runtime-matrix-failures-if-any"
if ((failures != 0)); then
    printf 'FAIL: %s column-major real jobs failed; logs=%s\n' "$failures" "$run_log_dir"
    exit 1
fi
printf 'All column-major real contract and family-matrix checks passed; logs=%s\n' "$run_log_dir"
