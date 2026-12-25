#!/usr/bin/env bash
set -euo pipefail

action=${1:?usage: toolchain.sh <install|record|check-hdf5|check-msrv> [job]}
job=${2:-}

apt_install() { sudo apt-get update && sudo apt-get install --yes "$@"; }
check_parallel_hdf5() {
  pkg-config --exists hdf5-openmpi
  pkg-config --exists hdf5
  pkg-config --modversion hdf5-openmpi
}
record_mpi_hdf5() {
  ompi_info --version | sed -n 1p
  dpkg-query -W openmpi-bin libopenmpi-dev
  dpkg-query -W libhdf5-openmpi-dev
}

case "$action:$job" in
  install:serial-hdf5)
    apt_install libhdf5-dev pkg-config
    pkg-config --modversion hdf5-serial
    rustup component add clippy
    ;;
  install:downstream-communicator) apt_install libopenmpi-dev openmpi-bin libclang-dev ;;
  install:rust)
    apt_install libopenmpi-dev openmpi-bin libhdf5-openmpi-dev libfftw3-double3 libfftw3-single3 pkg-config libclang-dev
    rustup component add rustfmt clippy
    ;;
  check-hdf5:) check_parallel_hdf5 ;;
  install:msrv)
    apt_install libopenmpi-dev openmpi-bin libhdf5-openmpi-dev pkg-config libclang-dev
    check_parallel_hdf5
    rustup toolchain install 1.96.0 --profile minimal
    ;;
  install:mpi-io-openmpi4) apt_install libopenmpi-dev openmpi-bin libclang-dev pkg-config ;;
  record:*)
    . /etc/os-release; echo "$PRETTY_NAME"
    echo "image: ${ImageOS:-unknown} ${ImageVersion:-unknown}"
    git rev-parse HEAD
    rustc -Vv
    cargo -V
    case "$job" in
      local-fft) ;;
      serial-hdf5) dpkg-query -W libhdf5-dev ;;
      rust) record_mpi_hdf5 ;;
      msrv) rustc +1.96.0 -V; record_mpi_hdf5 ;;
      mpi-io-openmpi4)
        ompi_info --version | sed -n 1p
        dpkg-query -W openmpi-bin libopenmpi-dev
        ompi_info | grep -E 'MCA (io|fcoll|fbtl|fs):'
        stat -f -c %T "$RUNNER_TEMP"
        df -T "$RUNNER_TEMP"
        mpi_version=$(ompi_info --parsable |
          awk -F: '$1 == "ompi" && $2 == "version" && $3 == "full" {v = $4} END {print v}')
        echo "detected Open MPI $mpi_version"
        [[ "$mpi_version" == 4.1.* ]] || { echo "this job verifies Open MPI 4.1.x; found '$mpi_version'" >&2; exit 1; }
        echo "TMPDIR=$RUNNER_TEMP" >> "$GITHUB_ENV"
        ;;
      *) echo "unknown record job: $job" >&2; exit 1 ;;
    esac
    ;;
  check-msrv:)
    cargo +1.96.0 check --workspace --features system --all-targets --locked
    cargo +1.96.0 check -p pencil-io --features system,hdf5,parallel-hdf5 --all-targets --locked
    cargo +1.96.0 check -p pencil-fft --features system --all-targets --locked
    cargo +1.96.0 check -p pencil-fft --features fftw --all-targets --locked
    cargo +1.96.0 check -p pencil-fft --features system,fftw --all-targets --locked
    ;;
  *) echo "unknown toolchain command: $action $job" >&2; exit 1 ;;
esac
