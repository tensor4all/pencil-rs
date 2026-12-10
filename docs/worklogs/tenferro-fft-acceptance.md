# A4: tenferro-fft の受入検証（#233、進行中）

`tools/tenferro-check` は独立した Cargo workspace で、ルートの依存グラフには加えない。最初の評価対象は `tenferro-rs` の `7dda5ce75f6db16535470b4d9257fa7ee669485b`（#3022 を含む #3026 のマージ）とする。公開版の検証結果ではない。

## 借用バッファ上の複素 FFT

最小構成の直列 CPU エンジンで、列優先 `[2, 4]` の軸 1 に沿った長さ 4 のインパルス応答を検査する。2 本の列には別々の複素振幅を与え、`forward`、`backward`、`inverse` の各入力を独立に初期化した。出力は DFT の解析値と比較し、ビュー前後の番兵も確認する。往復だけでは相殺され得る符号と正規化の違いを判別するためである。

```sh
cargo +1.96.0 test --manifest-path tools/tenferro-check/Cargo.toml --profile ci --locked --test borrowed_c2c
```

`Complex32` と `Complex64` の両方で合格した。

## 参照値との比較

`tools/fftw-reference` の固定環境（Julia 1.12.6、FFTW.jl 1.10.0、参照側 FFTW 3.3.11）で 9 ソースのハッシュを検証して `generate.jl` を実行した。96 ファイルのうち、恒等変換と混合経路を除いた 64 ファイルを読んだ。許容差と成分単位の比較式は `crates/pencil-fft/tests/fftw_reference.rs` の `tolerance` と `compare` に合わせた。正変換の出力を逆変換の入力に使い回していない。

| エンジン | C2C 8 件、実数 Fourier 24 件 | R2R/DHT 32 件 |
|---|---|---|
| 最小構成、直列 CPU | 参照値に一致 | 参照値に一致 |
| FFTW 3.3.10、プランの要求スレッド数 1 および 2 | 両設定で一致 | 両設定で `Unsupported`。数値合格ではない |

実数の縮約軸は format 8 の最小選択軸を tenferro の軸リストの末尾に移す。逆方向には偶奇にかかわらず元の実数長を指定する。単独 `C2rPlan::inverse` 相当の R2C では、縮約後の長さでなく選択した実数軸長の積でスケールする。

参照値 `FIXTURES` は pencil-rs のルートで次のように生成する。`tools/fftw-reference/check.sh` と同じく Julia 1.12.6 で固定パッケージのソースを検証し、`Manifest.toml` が変わらないことを確かめてから `generate.jl` を実行する。`check.sh` は一時ディレクトリに生成して終了時に消すため、残す先を `FIXTURES`（新規ディレクトリ）で指定する。

```sh
# pencil-rs のルートで実行。FIXTURES はチェックアウトの外の、まだ存在しない絶対パス。
set -euo pipefail
P=tools/fftw-reference
W=$(mktemp -d)
export JULIA_DEPOT_PATH="$W/depot" JULIA_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1 \
  JULIA_PKG_PRECOMPILE_AUTO=0 JULIA_LOAD_PATH="@:@stdlib"
J=(julia --compiled-modules=no --startup-file=no --history-file=no --project="$W")
cp "$P/Project.toml" "$P/Manifest.toml" "$W/"
mkdir "$FIXTURES"
"${J[@]}" -L "$P/verify_sources.jl" \
  -e 'verify_sources(; preflight=true); Pkg.instantiate(; allow_build=false, allow_autoprecomp=false); verify_sources()'
cmp "$W/Manifest.toml" "$P/Manifest.toml"
"${J[@]}" -L "$P/verify_sources.jl" -e 'verify_sources(); include(popfirst!(ARGS))' "$P/generate.jl" "$FIXTURES"
rm -rf "$W"
```

2026-12-10 にこの手順を `014bba4` で実行し、固定 9 パッケージのソース検証を通って 96 個の参照値を生成した（約 2 分 40 秒）。続けて下の 3 つの `reference` 実行がすべて `PASS` だった。最小構成は実数 24・C2C 8・R2R/DHT 32 の各参照値に一致し、`fftw` の 1・2 スレッドは実数 24・C2C 8 が一致、R2R/DHT 32 は想定どおり `Unsupported` だった。

以下は独立ハーネスのディレクトリで実行する。

```sh
set -e
cargo +1.96.0 run --profile ci --locked --example reference -- "$FIXTURES"
for n in 1 2; do
  cargo +1.96.0 run --profile ci --locked --features fftw --example reference -- "$FIXTURES" "$n"
done
cargo +1.96.0 test --profile ci --locked --test endpoint
cargo +1.96.0 run --profile ci --locked --example allocations
cargo +1.96.0 run --release --locked --example allocations
```

## 端点とメモリ

長さ 1、3、4 の raw `irfft_into` は DC と偶数長 Nyquist の虚部を捨て、奇数長の最終ビンは捨てない。従って、ローカルの厳密なゼロ検査を置き換えるものではない。分散経路では横方向の逆変換後、C2R の直前に既存のバッチ別・平面別の有限性とノルムの検査を残す。比較対象である既存実装では `endpoint_validation_is_atomic_and_direction_aware` が両精度で合格し、`distributed_c2r_one_mpi_binary` が 1、4、6 ランクで合格した。新しい分散ラッパーの検証結果ではない。

`cargo +1.96.0 test --locked --features t0-comparison --test endpoint_pipeline` を独立ハーネスで `--profile ci` と `--release` のそれぞれで実行し、5 テストが両方で合格した。固定版 tenferro の直列 CPU、`Complex64`、列優先 `[半スペクトル長, 横方向長, バッチ数]` で、次の境界を検証した。

- ローカルの厳密な虚部ゼロ検査を全バッチに先行させる。長さ 1・3・4 で、独立ハーネスと T0 の公開 `LocalR2cPlan::inverse` の結果、拒否するバッチ・ビン、出力を照合した。
- 分散の順序を **全平面を一つのプロセスに置いたモデル** で検査した。横方向の長さ 4 に tenferro の `ifft_into` を適用した後、バッチごと・DC/Nyquist 平面ごとに有限性と絶対または相対ノルム条件を評価した。許容された虚部は作業領域だけでゼロにし、最後に `irfft_into` が出力へ書く。横方向周波数の共役対は逆変換前には非実だが正しく通る。逆変換後の微小ノイズも通る。正規化あり・なしの絶対閾値、奇数長の非拘束最終ビンは解析値で確認した。
- 後続バッチの過大虚部、無限大、NaN は出力の番兵を一要素も変えず拒否した。他バッチ・別平面に大きな実部を置いてもエラーは隠れず、元の複素入力はビット単位で不変だった。

このモデルは pencil の非公開 `validate_boundary` を直接呼ばず、ランク間の MAX/SUM、全ランクの事前合意、分割・転置は行わない。既存の MPI テストとこのモデルが個別に通ったことは、tenferro を実際に組み込んだ複数ランクでの原子性の証明ではない。E0 では既存の collective 検査を残した実経路で失敗時の出力保存を検証する。

直列 CPU の `f64` で、独立した新規エンジンの `rfft_into` と `irfft_into` を各方向で 2 回呼んだ。長さ 1 では、どちらも 2 回目に Rust ヒープ要求 1 回（8 バイト）が残った。同じ向きの長さ 4 の呼び出しで先に内部バッファを準備すると、長さ 1 の 2 回目の要求はゼロになった。さらに各方向を独立した新規エンジンで、内部バッファ上の長さ 4 → 長さ 1 の順で準備してから別の利用者バッファに交換した。長さ 1 の初回・2 回目のどちらも要求は 0 回だった。これは E0 の初期化に使える条件であり、MPI を含めた E0 の実測ではない。

`allocations` は操作ごとに新しい実行器とエンジンを作り、初回と 2 回目の Rust ヒープ要求（回数、最大単発バイト数）と、その後の実行器キャッシュの保持量（`cache_stats().retained_bytes`）を出す。2026-12-10 に `--release` で実行した値を示す（`--profile ci` との一致は下記）。

| 操作 | 格子 | 初回（回数, 最大バイト） | 2 回目 | 実行器の保持量（バイト） |
|---|---|---|---|---:|
| `fft_into`（軸 1） | `32^3` | 21, 512 | 0, 0 | 552 |
| `fftn_into` | `32^3` | 33, 524288 | 0, 0 | 1050024 |
| `fftn_in_place` | `32^3` | 10, 512 | 0, 0 | 40 |
| `ifftn_in_place` | `32^3` | 10, 512 | 0, 0 | 40 |
| `r2r_into` | `32^3` | 28, 1280 | 0, 0 | 552 |
| `dht_into` | `32^3` | 27, 512 | 0, 0 | 552 |
| `fft_into`（軸 1） | `64^3` | 21, 2048 | 0, 0 | 552 |
| `fftn_into` | `64^3` | 33, 4194304 | 0, 0 | 8390056 |
| `fftn_in_place` | `64^3` | 10, 2048 | 0, 0 | 40 |
| `ifftn_in_place` | `64^3` | 10, 2048 | 0, 0 | 40 |
| `r2r_into` | `64^3` | 28, 2560 | 0, 0 | 552 |
| `dht_into` | `64^3` | 27, 1024 | 0, 0 | 552 |
| `rfft_into` | `n=32` | 29, 368 | 0, 0 | — |
| `irfft_into` | `n=32` | 30, 368 | 0, 0 | — |
| `rfft_into` | `n=1`、準備なし | 27, 368 | 1, 8 | — |
| `irfft_into` | `n=1`、準備なし | 28, 368 | 1, 8 | — |

保持量は `Schedule.intermediates` 単独の値ではなく、実行器キャッシュ全体の値である。tenferro はその内訳を公開していないので、`Schedule.intermediates` の保持量は直接は測っていない。推定では、多軸の `fftn_into` が格子のおよそ 2 倍（`32^3` で 1048576 バイト + 1448）を保持し、単軸と in-place は格子に比例する保持がない（`32^3`、`64^3` とも 40 または 552 バイト）。実数の `rfft_into` と `irfft_into` の行は、エンジンのバッファプール（`buffer_pool_stats`）だけを出し、実行器の保持量は出していない。

`Complex64` の `32x32x32` 格子（524288 バイト）では、初回の最大単発要求は `fftn_into` が 524288 バイト、`fftn_in_place` と `ifftn_in_place` が各 512 バイトだった。実行器全体が報告した保持量は順に 1050024、40、40 バイトであり、個別バッファの内訳やコピー回数は測っていない。これらの経路と単軸 `fft_into`、`r2r_into`、`dht_into` は 2 回目に Rust ヒープを要求しなかった。論理 9 軸から空間軸 1 を選んで 3 軸に畳んだ借用ビューの構築も要求ゼロだった。アロケータは FFTW 内の native malloc を数えない。

同じプローブを release と ci の両プロファイルで実行し、全出力が一致した。`64^3` では `fftn_into` の初回最大要求が 4194304 バイト、実行器の保持量が 8390056 バイトだった。`fftn_in_place` と `ifftn_in_place` は初回最大 2048 バイト、保持量各 40 バイトで、`32^3`、`64^3` ともに反復時の要求は 0 回だった。D1 の候補はこの in-place 経路。保持量はピークではなく、T0 比のピークメモリ合格を意味しない。

## ローカル速度比較（独立診断）

`paired_c2c` は T0 の `LocalC2cNdPlan`（`26c11b0`）と固定版 tenferro の借用ビュー経路を同一 release バイナリにリンクし、別プロセスで実行する。比較用の `pencil-fft` 依存は `t0-comparison` を指定したときだけ解決グラフに入る。入力は `pbench` の `eval_c2c_nd_inplace` と同じ列優先 `[n,n,n,1]`、軸 `[0,1,2]`、batch 1。双方で非対称モード `[1,2,3]` の直接 DFT と全要素の復元を検査してから、初期入力を戻して正変換・正規化済み逆変換を 250 ms 以上反復し、7 対を個別に計時する。プラン構築、検査、出力は計時外で、借用ビューの構築は tenferro 側の呼び出しコストに含む。

```sh
# tools/tenferro-check から実行。PBENCH は d82ec20 の pencil-benchmark checkout。
set -e
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
cargo +1.96.0 build --release --locked --features t0-comparison --example paired_c2c
taskset -c 0-15 python3 paired-c2c.py "$CARGO_TARGET_DIR/release/examples/paired_c2c" \
  "$PBENCH/benchmarks/scripts/pinned.sh" "$OUT"
```

`OUT` は新規ディレクトリを指定する。CPU 16、turbo 無効、各プロセス前後の busy 上限 5% で 6 組を計測し、組ごとに T0 と tenferro の順番を交代する。各 arm は `/proc/self/status` の CPU 許可リストを `.affinity` に書く。出力先には比較用バイナリ・lockfile・guard の SHA-256 とハーネスの HEAD も記録する。これは公式ランチャーのビルド証明ではない。各プロセスと guard を合わせて 120 秒で打ち切る。途中の guard 失敗やノイズ超過を除外して比較しない。これは 4 セルのみの診断であり、`pencil-benchmark` の全 suite や正式な 1.05 倍ゲートの PASS 判定には使えない。

2026-12-09 10:37 UTC の試行は CPU 16 の開始前 idle 判定（exit 75）で停止した。有効な時間サンプルは 0、比率は未確定。別の動作検査では両実装の f32/f64、`32^3`/`64^3` の 4 セルずつで DFT・復元検査と 7 行の出力を確認したが、この時間を代用しない。

11:07 UTC の別枠では `3cc4cfa` の両 arm が全セルを完走した。ホストは `shimanto`、CPU 16、turbo 無効。全 12 プロセスで affinity は `16`、guard は実行前後とも idle。各 7 サンプルを 6 組記録した[全時系列（ns）](tenferro-fft-paired-c2c-20261209.csv)を残す。

| 格子 | 精度 | T0 の pooled median (ms) | tenferro の pooled median (ms) | tenferro/T0（診断値） |
|---|---|---:|---:|---:|
| `32^3` | f32 | 0.882533 | 0.866058 | 0.9813 |
| `32^3` | f64 | 1.030718 | 0.939890 | 0.9119 |
| `64^3` | f32 | 6.956289 | 6.557669 | 0.9427 |
| `64^3` | f64 | 8.727982 | 8.361885 | 0.9581 |

**判定は比較全体で `INCONCLUSIVE`**。`32^3` f64 の tenferro のセット中央値は順に 926701、1022998、938256、930766、946720、940404 ns で、半範囲 / 中央値が 0.051258（上限 0.05）。他のセルが範囲内でも速度回帰の有無は結論しない。この揺れの原因は未特定。閾値変更・個別セットの再計測はしていない。ELF SHA-256 は `0d46edbc85b27b93ba96fff93476ec7505d4d52bd6f00e5c2984d99a73249aa1`、lockfile は `2a1bead2c08e89cdf6bffe11557ee90fa029712ad9ad4a1ec062cd6752253327`。guard checkout は `f02c747`、`pinned.sh` と `idle_cpus.py` は `d82ec20` と同一だった。

2026-12-10 06:46 UTC に、同じ手順と同じ判定基準で 6 組を計測し直した。上の判定不能の結果は差し替えずに残す。ハーネスは `014bba4`（`3cc4cfa` からの差分は `tests/endpoint_pipeline.rs` のみで、`paired_c2c` は同一）、ホスト `shimanto`、CPU 16、turbo 無効。計測前に、利用者のプロセスで CPU 許可リストが `0-31` のもの（他の pi セッション、agentmemory など）を `0-15` に移し、ノード 1（CPU 16–31）を空けた。全 12 プロセスで affinity は `16`、guard は実行前後とも idle。[全時系列（ns）](tenferro-fft-paired-c2c-20261210.csv)を、12/09 と同じく実行順（偶数組は T0 が先、奇数組は tenferro が先）で残す。

| 格子 | 精度 | T0 の pooled median (ms) | tenferro の pooled median (ms) | tenferro/T0（診断値） | 組内の最大半 IQR / 中央値 | 組間の最大半範囲 / 中央値 |
|---|---|---:|---:|---:|---:|---:|
| `32^3` | f32 | 0.872154 | 0.864072 | 0.9907 | 0.0023 | 0.0100 |
| `32^3` | f64 | 1.029624 | 0.946107 | 0.9189 | 0.0011 | 0.0249 |
| `64^3` | f32 | 6.712441 | 6.614636 | 0.9854 | 0.0011 | 0.0371 |
| `64^3` | f64 | 8.748723 | 8.377524 | 0.9576 | 0.0008 | 0.0077 |

組内・組間のばらつきは全セル・両 arm で上限 0.05 以内で、`paired-c2c.py` の出力は `Diagnostic complete (not a campaign gate verdict)`。全 4 セルで tenferro の pooled median が T0 以下だった。前回の比との差は、`32^3` f32 が 0.0094、f64 が 0.0070、`64^3` f64 が 0.0005 で、`64^3` f32 だけが 0.0427（0.9427 → 0.9854）と大きい。後者の原因は調べていない。ELF SHA-256 は `ae9cef6a93a699f6e5b2c042a243076dc54b0d69a4053ec6fd3452b98b7e0b8a` で、前回と異なる（`paired_c2c` のソースと lockfile `2a1bead2…` は同一、再ビルドの結果がビット単位で一致しない理由は未調査）。これも 4 セルの診断で、`pencil-benchmark` の全 suite に対する 1.05 倍ゲートの PASS ではない。

## スレッドと依存

同じ release バイナリの `tenferro` arm を `taskset -c 0 strace -f -qq -e trace=clone,clone3 -o threads.log .../paired_c2c tenferro` で別途実行し、全 4 セルを完走して `threads.log` は 0 行だった。この直列 CPU 経路は子スレッドを生成していない。これは FFTW の要求スレッド数や利用率の測定ではない。

単独ハーネスで `cargo +1.96.0 tree --locked --edges normal --prefix none --format '{p}'` の重複を除き、ハーネス自身を含めて最小構成 97、`--features full` で 99、`--features fftw` で 98 パッケージ。最小構成への追加は `full` が `strided-nn` と `tenferro-cpu-fused`、`fftw` が `libloading`。速度比較用の `t0-comparison` はこれらの構成で無効。

## 残件

対 T0 の時間比較は、4 セルの診断として 2026-12-10 の再計測でばらつき上限内に収まり、tenferro は全セルで T0 以下だった。`pencil-benchmark` の正式な候補比較は、D1 以降の候補をビルドできる E0 で行う。移行後の分散経路、FFTW の R2R/DHT 対応後の数値比較、公開版に対する MSRV 再検証は未完了。上の数値照合やヒープ計測をこれらの合格とはしない。
