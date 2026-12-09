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

以下は独立ハーネスのディレクトリで実行する。`FIXTURES` は `tools/fftw-reference/check.sh` と同じソース検証を経て `generate.jl` が生成したディレクトリを指す。

```sh
set -e
cargo +1.96.0 run --profile ci --locked --example reference -- "$FIXTURES"
for n in 1 2; do
  cargo +1.96.0 run --profile ci --locked --features fftw --example reference -- "$FIXTURES" "$n"
done
cargo +1.96.0 test --profile ci --locked --test endpoint
cargo +1.96.0 run --profile ci --locked --example allocations
```

## 端点とメモリ

長さ 1、3、4 の raw `irfft_into` は DC と偶数長 Nyquist の虚部を捨て、奇数長の最終ビンは捨てない。従って、ローカルの厳密なゼロ検査を置き換えるものではない。分散経路では横方向の逆変換後、C2R の直前に既存のバッチ別・平面別の有限性とノルムの検査を残す。比較対象である既存実装では `endpoint_validation_is_atomic_and_direction_aware` が両精度で合格し、`distributed_c2r_one_mpi_binary` が 1、4、6 ランクで合格した。新しい分散ラッパーの検証結果ではない。

直列 CPU の `f64` で、独立した新規エンジンの `rfft_into` と `irfft_into` を各方向で 2 回呼んだ。長さ 1 では、どちらも 2 回目に Rust ヒープ要求 1 回（8 バイト）が残った。同じ向きの長さ 4 の呼び出しで先に内部バッファを準備すると、長さ 1 の 2 回目の要求はゼロになった。E0 では、利用者データに触れずに内部バッファを準備し、最初の利用者呼び出しを別に検査する必要がある。

`Complex64` の `32x32x32` 格子（524288 バイト）では、初回の最大単発要求は `fftn_into` が 524288 バイト、`fftn_in_place` と `ifftn_in_place` が各 512 バイトだった。実行器全体が報告した保持量は順に 1050024、40、40 バイトであり、個別バッファの内訳やコピー回数は測っていない。これらの経路と単軸 `fft_into`、`r2r_into`、`dht_into` は 2 回目に Rust ヒープを要求しなかった。論理 9 軸から空間軸 1 を選んで 3 軸に畳んだ借用ビューの構築も要求ゼロだった。アロケータは FFTW 内の native malloc を数えない。

## 残件

T0 と対にした実行時間、移行後の分散経路、FFTW の R2R/DHT 対応後の数値比較、公開版に対する MSRV 再検証は未完了。上の数値照合やヒープ計測をこれらの合格とはしない。
