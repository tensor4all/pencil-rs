#!/usr/bin/env bash
set -euo pipefail

dry_run=0
[[ "${1:-}" == "--dry-run" ]] && { dry_run=1; shift; }
req_group=${1:?usage: mpi-matrix.sh [--dry-run] <group>}
manifest=${MPI_MATRIX_TSV:-$(dirname "$0")/../ci/mpi-matrix.tsv}
log=$(mktemp)
trap 'rm -f "$log"' EXIT

run_one() {
  if ! "$@" </dev/null >"$log" 2>&1; then
    cat "$log"
    return 1
  fi
  cat "$log"
  # libtest writes "test result: ", "ok" and the counts separately, so other
  # ranks can split the line. The counts arrive whole: match only them.
  grep -Eq '[.] 1 passed; 0 failed; 0 ignored; 0 measured; [0-9]+ filtered out' "$log"
}

run_named() {
  local marker=$1; shift
  run_one "$@" || return 1
  grep -Fq "$marker" "$log"
}

matched=0
while IFS=$'\t' read -u 3 -r group mode tmo ranks pkg feats targets filters flags extra; do
  [[ -z "$group" || "$group" == \#* || "$group" != "$req_group" ]] && continue
  [[ -n "${flags:-}" && -z "${extra:-}" ]] || { echo "malformed row for $group" >&2; exit 1; }
  matched=1
  case "$tmo" in
    -) tmo_cmd=() ;;
    fg:*) tmo_cmd=(timeout --foreground "${tmo#fg:}") ;;
    ka:*) tmo_cmd=(timeout --kill-after=5s "${tmo#ka:}") ;;
    *) echo "bad timeout: $tmo" >&2; exit 1 ;;
  esac
  case "$feats" in
    no-default+system) feat_args=(--no-default-features --features system) ;;
    system|system,fftw|system,parallel-hdf5|system,hdf5,parallel-hdf5) feat_args=(--features "$feats") ;;
    *) echo "bad features: $feats" >&2; exit 1 ;;
  esac
  flag_args=()
  if [[ "$flags" != "-" ]]; then
    IFS=, read -ra raw_flags <<<"$flags"
    for f in "${raw_flags[@]}"; do
      [[ "$f" == "exact" || "$f" == "ignored" ]] || { echo "bad flag: $f" >&2; exit 1; }
      flag_args+=("--$f")
    done
  fi
  IFS=, read -ra rank_specs <<<"$ranks"
  IFS=, read -ra target_list <<<"$targets"
  IFS=, read -ra filter_list <<<"$filters"
  for rspec in "${rank_specs[@]}"; do
    IFS='*' read -r n rep <<<"$rspec"
    rep=${rep:-1}
    [[ "$n" == "-" ]] && mpi_cmd=() || mpi_cmd=(mpiexec --oversubscribe -n "$n")
    if [[ "$group" == rust-hybrid ]]; then
      mpi_cmd+=(--bind-to none)
    fi
    for target in "${target_list[@]}"; do
      [[ "$target" == "lib" ]] && tgt_args=(--lib) || tgt_args=(--test "$target")
      for flt in "${filter_list[@]}"; do
        flt_args=()
        [[ "$flt" != "-" ]] && flt_args=("$flt")
        cmd=("${tmo_cmd[@]}" "${mpi_cmd[@]}" cargo test -p "$pkg" "${feat_args[@]}" "${tgt_args[@]}" --profile ci --locked "${flt_args[@]}" -- "${flag_args[@]}" --nocapture --test-threads=1)
        marker="-"
        [[ "$mode" == "named" ]] && marker="NAMED_MPI_PASSED ranks=$n"
        for ((i = 0; i < rep; i++)); do
          if ((dry_run)); then
            printf '%s\t%s\t%s\t%s\t%s\n' "$mode" "$tmo" "$n" "$marker" "${cmd[*]}"
            continue
          fi
          case "$mode" in
            plain) [[ "$n" != "-" ]] && echo "== $target: $n ranks =="; "${cmd[@]}" </dev/null ;;
            one) run_one "${cmd[@]}" ;;
            named) run_named "$marker" "${cmd[@]}" ;;
            *) echo "bad mode: $mode" >&2; exit 1 ;;
          esac
        done
      done
    done
  done
done 3<"$manifest"
[[ "$matched" == "1" ]] || { echo "unknown group: $req_group" >&2; exit 1; }
