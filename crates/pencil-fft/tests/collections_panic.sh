#!/usr/bin/env bash
# Fresh MPI jobs only: never continue ordinary tests after MPI_Abort.
# Usage: bash crates/pencil-fft/tests/collections_panic.sh /absolute/path/to/pencil_fft-unit-binary [log-dir]
set -euo pipefail
binary=${1:?supply the distributed pencil-fft unit-test executable}
log_dir=${2:-${TMPDIR:-target}/pencil-collections-panic-logs}
[[ -x "$binary" ]] || { echo "missing test executable: $binary" >&2; exit 1; }
mkdir -p "$log_dir"
for mode in c2c r2r dht; do
    for ranks in 1 4 6; do
        log="$log_dir/panic-$mode-$ranks.log"
        status=0
        PENCIL_COLLECTION_PANIC_SUBPROCESS=$mode timeout --kill-after=5s 60s \
            "${MPIEXEC:-mpiexec}" --oversubscribe -n "$ranks" "$binary" \
            --exact distributed::unified::collections::panic_regression --ignored \
            --nocapture --test-threads=1 >"$log" 2>&1 || status=$?
        # OpenMPI propagates the explicit error code. Reject timeouts, test-filter
        # mistakes, launch/build failures, and unrelated nonzero exits.
        if [[ $status -ne 86 ]] ||
            ! grep -q 'COLLECTION_RANK_ASYMMETRIC_PANIC' "$log" ||
            ! grep -q 'COLLECTION_MEMBER_PANIC_ABORT index=0' "$log" ||
            ! grep -q 'MPI_ABORT' "$log"; then
            echo "FAIL mode=$mode ranks=$ranks status=$status log=$log" >&2
            # Leave the reason in the job output: the runner's stdout/stderr is all
            # that survives, and "which marker is missing" cannot be read from the
            # exit status alone (#253).
            for marker in COLLECTION_RANK_ASYMMETRIC_PANIC \
                'COLLECTION_MEMBER_PANIC_ABORT index=0' MPI_ABORT; do
                grep -Fq "$marker" "$log" || echo "MISSING marker: $marker" >&2
            done
            echo "----- $log (tail -n 200) -----" >&2
            tail -n 200 "$log" >&2
            echo "----- end $log -----" >&2
            exit 1
        fi
        echo "PASS mode=$mode ranks=$ranks expected_abort_status=$status log=$log"
    done
done
