# 列優先 (column-major) 配列レイアウト移行

## 決定したレイアウト

- logical は `[spatial..., extra...]`、物理バッファは
  `[permuted spatial..., extra...]` の column-major prefix strides（先頭軸が最速）。
- 物理 permutation `p[j]` はメモリ位置 `j` にある logical 軸を表し、storage order
  だけを決める。MPI の所有権は分解 `d[k]` が決め、rank / process grid / floor 分割の
  規則は移行前から変えない。
- extra 軸は spatial permutation と MPI 分割の外側（末尾）に置き、spatial grid ごとに
  batch を繰り返す。境界の互換 layer や row-major compatibility mode は置かず、
  byte 列を共有する保存データの後方互換も約束しない。
- 既定の分解は spatial 末尾 `M` 軸のまま。real family は選択軸の最小を既定の
  reduction 軸とし、R2C は reduction 軸を先頭に他を ascending、独立 C2R は他を
  descending に回して reduction 軸を最後に処理する。明示 `r` (real length) は
  `from_pencil_with_reduction_axis` で選べる。
- mixed は canonical input を共有する。`MixedC2cPlan` は nonidentity 軸だけを
  ascending に実行し、全 `None` は no-op。`MixedR2cPlan` は明示 `Rfft` 1 本を
  必ず最初に実行し、残りの nonidentity 軸を ascending に続ける。実入力の初期
  redistribution は route の一部で、逆実行では C2R 後にこれを戻す。固定の
  reversal はなく、`output_pencil()` の実際の permutation/decomposition が
  物理結果の権威。

## 理由

- PencilArrays.jl / PencilFFTs.jl 由来の参照実装と同じく spatial 軸を先頭に置くと、
  transpose の endpoint と strided line kernel の記述が一通りで済む。
- row-major のまま batch を先頭に置くと、spatial transpose ごとに batch stride を
  再計算する必要があり、既存の `local_grid` の「spatial grid を batch ごとに反復する」
  契約ともずれる。
- ストレージ順 (`p`) と所有権 (`d`) を分離したので、permutation を変えても通信の
  endpoint と rank 分割は変わらない。互換 layer を残さない判断は、二重の stride 管理を
  避けて契約を一意にするため。

## 重要な代案

- row-major 互換モードを残す案: stride/permutation の二重管理が必要で、公開契約が
  曖昧になるため却下。
- extra 軸を先頭に維持する案: batch ごとの transpose endpoint 記述が複雑化するため
  却下。
- reduction 軸を最小に固定する案: 明示 `r` と選択の自由度を失うため却下。R2C の
  `r`-first + ascending と独立 C2R の descending + `r`-last を承認仕様として残す。

## 検証と未完了

この節は初期移行時点の検証・未完了記録。後続の独立受入と現在の限定scopeは
[v4 recovery の後続検証記録](column-major-v4-recovery.md#later-independently-accepted-verification)
を参照。後続PASSで当時の失敗・未完了を遡及的に成功へ書き換えない。

- 1/4/6 rank の real contract (R2C/C2R/R2R/DHT)、27 C2C jobs、filter なしの
  collections を green で確認した。数値は独立 DFT・再構成・timing overlap を含み、
  tolerance と期待値は変更していない。
- 再現手順は [README の Verification](../../README.md#verification) を参照。native
  検証では system include、`LIBCLANG_PATH`、HDF5/OpenMPI を環境変数で指定する。
- mixed の 1/4/6 rank 行列（contract、独立 oracle、timing/overlap、collections、
  endpoint/workspace/callback safety、native FFTW/wisdom）も green で確認した。
  endpoint の `D`/`P` は実際の complex suffix から再導出し、RFFT・identity・
  初期 real redistribution を除外する。tolerance と期待値は変更していない。
- stage timing は `TransformTiming` の slot 規則（stage `i`→`i+1` の transition は
  slot `i`）に従い、`MixedC2cPlan` と `MixedR2cPlan` は初期 transition を slot 0 に
  計上する。k stage の mixed R2C report は `transition_calls` 合計 k（初期 real
  redistribution 1 + inter-stage k-1）、FFT は k 回、全 `None` の C2C は 0 slot・
  0 call。homogeneous R2C/C2R/R2R/DHT の境界 redistribution 除外は変えない。
- 未計測・未保証: 独立 Julia reference fixture の producer 側 v8 完了と全 corpus、
  `pencil-io` の workspace-lib と全 MPI matrix、性能ベンチマーク（allocation と
  stage timing 以外）。移行は段階的で、これらは combined candidate の follow-up
  とする。
