# 計算速度

[English](performance.md) | 日本語

`fit()` の実行時間を CPU、GPU、TPU で測った結果と、GPU や TPU で動かすときの設定をまとめる。
R `mirt` やほかの IRT ライブラリとの比較は[ほかのライブラリとの比較](comparison.ja.md#性能)にある。

## まとめ

- ノート PC の CPU では、一般的な一次元モデル（回答者 20,000 人・40 項目まで）の推定は、コンパイル後で
  0.02–0.3 秒である。Python のプロセスで最初の呼び出しには、コンパイルの約 1–2.5 秒が加わる。
- CPU では、SQUAREM（`BAEM(squarem=True)`）はどのケースでも通常の EM と同じかそれより速く、200 群では
  6.7 倍速い。
- GPU が効くのは、EM の 1 反復の計算が多いときである。同じマシンの CPU と比べて、NVIDIA T4、L4、A100 は、
  大きい標本、多次元モデル、多群を 2.5–17 倍速く推定し、回答者 1,000–20,000 人の一次元モデルは 0.6–2.2
  倍の速さだった。コンパイルを含む最初の呼び出しは GPU のほうが遅く、TPU ではとても遅い（6.5–12 分）。
- CPU と GPU の推定値は丸めの違いを除いて同じである（対数尤度の差は 1 つの例外を除いて $10^{-7}$ 以内。
  [GPU](#gpu) を参照）。

## 測り方

- 推定は `BAEM(tol=1e-4)`、$[-6, 6]$ 上の等間隔の 61 点の求積（一次元のとき）、float64 で行う。データは
  固定したシードで生成する。
- **cold**：新しい Python プロセスで最初の `fit()`。JAX/XLA のコンパイルを含む。
- **warm**：同じプロセスでさらに 3 回呼んだ `fit()` の中央値。どの時間も、結果を NumPy に戻し終えた
  ところで止める。
- ベンチマークは [flexpyirt-tutorials](https://github.com/takuizum/flexpyirt-tutorials/blob/main/README.ja.md#ベンチマーク) リポジトリのノートブックに
  ある。Google Colab で開けばそのマシンで測れ、手元でも走らせられる。このページのもとになった計測結果は、
  同じリポジトリの [`benchmarks/results`](https://github.com/takuizum/flexpyirt-tutorials/tree/main/benchmarks/results) フォルダにある（ノートブックに
  置き換える前のスクリプトで測った）。

## CPU

Apple M3（8 コア、16 GiB）、macOS、Python 3.12、JAX 0.12.1、2026-12-12 に計測
（[レポート全体](https://github.com/takuizum/flexpyirt-tutorials/blob/main/benchmarks/results/2026-12-12-apple-m3.md)）。

### 一次元モデル

| モデル（回答者 × 項目） | 通常の EM、warm（秒） | SQUAREM、warm（秒） | SQUAREM と Oakes の標準誤差、warm（秒） | SQUAREM、cold（秒） |
|---|---:|---:|---:|---:|
| 2PL（1,000 × 20） | 0.019 | 0.016 | 0.020 | 1.17 |
| 2PL（5,000 × 40） | 0.080 | 0.065 | 0.073 | 1.30 |
| 2PL（20,000 × 40） | 0.254 | 0.178 | 0.256 | 1.54 |
| GRM、4 カテゴリ（2,000 × 20） | 0.068 | 0.050 | 0.057 | 1.77 |
| 3PL（5,000 × 30） | 0.170 | 0.087 | 0.103 | 2.40 |
| 2 群の 2PL（2 × 3,000 × 30） | 0.193 | 0.102 | 0.121 | 1.92 |

### 大きいモデルと多次元モデル

多次元モデルは既定の直積の求積を使う。2 因子では 1 次元あたり 31 点（961 点）、3 因子では 15 点
（3,375 点）である
（[レポート全体](https://github.com/takuizum/flexpyirt-tutorials/blob/main/benchmarks/results/2026-12-12-apple-m3-scaling.md)）。

| モデル（回答者 × 項目） | 通常の EM、warm（秒） | SQUAREM、warm（秒） | SQUAREM と Oakes の標準誤差、warm（秒） | SQUAREM、cold（秒） |
|---|---:|---:|---:|---:|
| 2PL（100,000 × 50） | 2.57 | 2.05 | 2.45 | 3.44 |
| 2 因子の 2PL（10,000 × 30） | 1.05 | 1.05 | 1.46 | 3.54 |
| 3 因子の 2PL（10,000 × 30） | 3.85 | 2.93 | 3.09 | 5.91 |

### 多群

20 項目すべてが群間で等しい 2PL。1 群 200 人で、最初の群以外は平均と分散を自由にする。推定値のみ
（[レポート全体](https://github.com/takuizum/flexpyirt-tutorials/blob/main/benchmarks/results/2026-12-12-apple-m3-many-groups.md)）。

| 群の数 | 通常の EM、warm（秒） | SQUAREM、warm（秒） | SQUAREM、cold（秒） |
|---:|---:|---:|---:|
| 10 | 0.47 | 0.16 | 2.47 |
| 50 | 5.32 | 1.44 | 3.67 |
| 200 | 41.87 | 6.29 | 9.21 |

### 多くのモデルをまとめて推定する

同じ形のモデルを何度も推定する処理がある。尤度比による DIF の検定は項目ごとにモデルを推定し直し、
`fit(n_starts=...)` は初期値ごとにモデルを推定する。flexpyirt はこれらを 1 つのコンパイル済みの計算で
まとめて推定する
（[計測結果](https://github.com/takuizum/flexpyirt-tutorials/blob/main/benchmarks/results/2026-12-12-apple-m3-batched.json)）。

| 処理 | warm（秒） | cold（秒） |
|---|---:|---:|
| 30 項目すべての尤度比による DIF の検定（2 群の 2PL、2 × 2,000 人）：30 回の再推定 | 1.33 | 2.62 |
| 潜在分布が 2 成分の正規混合の 2PL（2,000 × 20）の 16 本の初期値を 1 本ずつ | 1.15 | 2.94 |
| 同じ 16 本の初期値をまとめて（既定） | 0.74 | 3.02 |

## GPU

Google Colab の 3 台のマシンで 2026-12-12 と 2026-12-13 に `jax[cuda12]` 0.12.1 を使って計測し、それぞれ
同じマシンの CPU と比べた。

- **NVIDIA T4**（16 GB）、vCPU 2 個（Intel Xeon 2.0 GHz）
  （[比較表](https://github.com/takuizum/flexpyirt-tutorials/tree/main/benchmarks/results/colab/2026-12-12-tesla-t4)）。
- **NVIDIA L4**（24 GB）、vCPU 12 個（Intel Xeon 2.2 GHz）
  （[比較表](https://github.com/takuizum/flexpyirt-tutorials/tree/main/benchmarks/results/colab/2026-12-12-nvidia-l4)）。
- **NVIDIA A100**（40 GB）、CPU は L4 のマシンと同じ
  （[比較表](https://github.com/takuizum/flexpyirt-tutorials/tree/main/benchmarks/results/colab/2026-12-13-nvidia-a100)）。

T4 と L4 の float64 の速さは float32 のごく一部しかなく、A100 は float32 の半分の速さで float64 を計算する。
表は標準誤差なしの SQUAREM で、各 GPU での warm の時間と速さの比を示す。速さの比は同じマシンの CPU の時間を
GPU の時間で割ったもので、1 より大きければ GPU のほうが速い（CPU の時間は比較表にある）。通常の EM や Oakes
の標準誤差を付けた推定でも、比は同じくらいである。

| モデル（回答者 × 項目） | T4（秒） | 速さの比 | L4（秒） | 速さの比 | A100（秒） | 速さの比 |
|---|---:|---:|---:|---:|---:|---:|
| 2PL（1,000 × 20） | 0.091 | 0.64 | 0.065 | 0.93 | 0.070 | 0.87 |
| 2PL（5,000 × 40） | 0.182 | 1.11 | 0.120 | 1.43 | 0.122 | 1.46 |
| 2PL（20,000 × 40） | 0.266 | 2.18 | 0.216 | 1.86 | 0.213 | 1.94 |
| GRM、4 カテゴリ（2,000 × 20） | 0.132 | 1.20 | 0.092 | 1.55 | 0.099 | 1.46 |
| 3PL（5,000 × 30） | 0.197 | 1.86 | 0.135 | 1.56 | 0.137 | 1.55 |
| 2 群の 2PL（2 × 3,000 × 30） | 0.224 | 1.34 | 0.164 | 1.38 | 0.174 | 1.36 |
| 2PL（100,000 × 50） | 1.22 | 3.86 | 1.02 | 2.74 | 0.96 | 2.97 |
| 2 因子の 2PL（10,000 × 30） | 0.29 | 7.66 | 0.23 | 4.01 | 0.15 | 6.01 |
| 3 因子の 2PL（10,000 × 30） | 0.63 | 12.33 | 0.42 | 7.93 | 0.20 | 17.18 |
| 10 群（10 × 200 × 20） | 0.195 | 1.12 | 0.139 | 1.32 | 0.152 | 1.21 |
| 50 群（50 × 200 × 20） | 0.71 | 3.17 | 0.46 | 2.51 | 0.37 | 3.20 |
| 200 群（200 × 200 × 20） | 4.22 | 5.84 | 1.88 | 5.44 | 1.14 | 9.25 |

多くのモデルをまとめて推定する処理（上の CPU の節と同じ処理）。warm の時間（秒）：

| 処理 | T4 のマシンの CPU | T4 | L4 のマシンの CPU | L4 | A100 のマシンの CPU | A100 |
|---|---:|---:|---:|---:|---:|---:|
| 30 項目すべての尤度比による DIF の検定：30 回の再推定 | 5.05 | 4.05 | 4.01 | 3.06 | 4.13 | 2.93 |
| 16 本の初期値を 1 本ずつ | 3.07 | 2.78 | 2.26 | 2.37 | 2.29 | 2.40 |
| 16 本の初期値をまとめて（既定） | 2.48 | 1.74 | 2.28 | 1.32 | 2.30 | 1.32 |

- **GPU が効く場面**：EM の 1 反復の計算が多いほど、GPU の効果は大きい。小さい一次元モデルは CPU と
  同じくらいかそれより遅く、大きい標本、多次元モデル、多群では 2.5–17 倍速い。多くのモデルをまとめて推定
  すると、CPU より GPU のほうが速くなる幅が大きい。
- **重い推定では float64 の速さが効く**：L4 と A100 のマシンは CPU が同じで、回答者 20,000 人までは 2 つの
  GPU はほぼ同じ速さである。3 因子のモデルと 200 群では、A100 は L4 の 1.6–2.1 倍速い（CPU の 17 倍と 9 倍）。
- **最初の呼び出しは GPU のほうが遅い**：GPU 向けのコンパイルは時間がかかる。L4 では、一次元モデルと
  多次元モデルの cold の推定に、標準誤差なしで 6–13 秒、Oakes の標準誤差つきで 14–28 秒かかった。同じ
  マシンの CPU ではそれぞれ 2.4–9 秒と 3.7–11 秒である。A100 では 5.7–11 秒と 11–20 秒だった。T4 では、
  遅い CPU と同じくらいか短かった。
- **推定値は同じ**：どの推定も CPU と GPU で反復回数が同じで、対数尤度の差は最大 $10^{-7}$ だった。
  例外が 1 つある。200 群の SQUAREM は CPU では 118 回、GPU では 108–113 回で止まり、対数尤度の差は最大
  $1.3 \times 10^{-3}$（相対では $3 \times 10^{-9}$）だった。どれも収束している。GPU では和を取る順序が
  違って丸めが変わるので、SQUAREM のステップがわずかに変わり、停止規則が別の反復で満たされる。同じ理由で、
  GPU では同じ推定を繰り返しても、結果の最後の桁が変わることがある。
- **メモリ**：GPU メモリの使用量のピークは約 100–730 MiB だった。
- **float32 ウォームアップ**：`BAEM(warmup_dtype="float32")` は、どの GPU でもこれらの推定を一貫して
  速くはしなかった（速くなるものも遅くなるものもあった）。cold の時間はほぼ倍になった（モデルを 2 つの
  精度でコンパイルするため）。

## TPU

Google Colab の TPU v5e（2026-12-12）、`jax[tpu]` 0.12.1、標準誤差なしの単発の推定。TPU は float64 の
演算を持たない。計測が途中で切れたため、同じマシンの CPU との比較と大きいモデルはない
（[ログ](https://github.com/takuizum/flexpyirt-tutorials/tree/main/benchmarks/results/colab/2026-12-12-tpu-v5e-partial)）。

| モデル（回答者 × 項目） | 通常の EM、warm（秒） | SQUAREM、warm（秒） | SQUAREM、cold（秒） |
|---|---:|---:|---:|
| 2PL（1,000 × 20） | 0.099 | 0.073 | 579 |
| 2PL（5,000 × 40） | 0.247 | 0.175 | 536 |
| 2PL（20,000 × 40） | 0.459 | 0.303 | 538 |
| GRM、4 カテゴリ（2,000 × 20） | 0.152 | 0.113 | 628 |
| 3PL（5,000 × 30） | 0.336 | 0.204 | 714 |

- コンパイルの後は、上の GPU と同じくらいか少し遅い速さで推定し、反復回数と対数尤度は CPU と同じだった。
- コンパイルに 1 件あたり 6.5–12 分かかり（通常の EM では 6.5–8.5 分）、コンパイル中の Python のプロセスは
  ホストのメモリを 18–24 GB 使った。float64 では、同じプロセスで同じコンパイル済みのモデルを何度も使う
  のでなければ、推定そのものよりコンパイルのほうが長い。

H100 はまだ測っていない。

## GPU や TPU で動かす

`fit()` にデバイスを選ぶ引数はない。flexpyirt は JAX が既定で使うデバイスで計算し、対応する JAX を
入れていれば GPU や TPU になる。

1. 今のバージョンのまま、アクセラレータ用の JAX を入れる。NVIDIA の GPU なら `jax[cuda12]`（CUDA 13
   のドライバでも動く）、TPU なら `jax[tpu]` である。
   [JAX のインストール手順](https://docs.jax.dev/en/latest/installation.html)を参照。
2. 精度を選び（下の例は float64。float32 にするなら `jax_enable_x64` を有効にしない）、JAX が使うデバイスを確かめる。

```python
import jax

jax.config.update("jax_enable_x64", True)
print(jax.default_backend())  # "gpu" or "tpu" when the accelerator is used, "cpu" otherwise
```

- Python を起動する前に環境変数 `JAX_PLATFORMS=cuda`（または `tpu`）を設定すると、アクセラレータが
  見つからないときに CPU に切り替わらずエラーになる。`JAX_PLATFORMS=cpu` なら CPU で計算する。
- JAX は起動時に GPU メモリの 75% を確保する。ほかのプロセスと GPU を共有するときは
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` を設定する。
- flexpyirt は `jax_enable_x64` が有効なら float64、無効なら float32 で計算する（[準備](guide.ja.md#1-準備)）。
  このページの時間は float64 のものである。一般向けやワークステーション向けの GPU の多くは、float64 を float32
  の 1/32 から 1/64 の速さで計算する。A100 や H100 などデータセンター向けの GPU は半分の速さである。
  TPU は float64 の演算を持たないので、float64 は遅くなると考えてよい。GPU や TPU で float64 のまま最初に推定すると、
  float32 を勧める `PrecisionWarning` が出る。float32 のとき、flexpyirt は行列の積を float32 の最高精度で計算し、
  一部の GPU と TPU で JAX が既定で使う TF32 や bfloat16 は使わない。
- 使うデバイスは 1 つだけである。GPU が複数あるマシンでは、最初の GPU で推定する。

### Google Colab で動かす

GPU を持っていなくても、Colab の GPU なら flexpyirt をすぐに GPU で試せる。

1. GPU のランタイムを選ぶ（「ランタイム」→「ランタイムのタイプを変更」）。無料プランの GPU は T4 で、
   L4 と A100 は有料プランのコンピューティングユニットを使う。
2. flexpyirt をインストールし、上の方法でデバイスを確かめる。GPU のランタイムで
   `jax.default_backend()` が `"cpu"` を表示するなら、入っている JAX は CPU 版である。同じバージョンの
   CUDA 版を入れて、ランタイムを再起動する。

```python
import jax

%pip install -q "jax[cuda12]=={jax.__version__}"
```

CUDA のライブラリは数百 MB あるので、インストールに数分かかる。

同じランタイムは、[Colab CLI](https://pypi.org/project/google-colab-cli/) を使ってターミナルからも借りられる。
ノートブックをランタイムで実行し、実行済みのノートブックを受け取れる。

```bash
uv tool install google-colab-cli
colab new -s gpu-run --gpu L4          # signs in with a Google account the first time
colab exec -s gpu-run -f notebook.ipynb --timeout 0
colab stop -s gpu-run
```

- `--timeout` は出力がないまま待つ時間の上限である（既定は 30 秒）。`0` にすると上限がなくなる。時間の
  かかる推定ではこの指定が要る。
- 終わったらセッションを止める。動いているセッションはコンピューティングユニットを使い続ける。残りは
  `colab usage` で確かめられる。

Colab で GPU と CPU を比べるときの注意:

- 最初の推定にはコンパイルが含まれ、GPU ではコンパイルに時間がかかる。デバイスの速さを見るには 2 回目
  以降の推定を比べ、対話的に 1 回だけ推定するときの時間を見るには最初の推定を比べる。
- Colab の VM の CPU は小さい（T4 の VM は 2 vCPU）。その CPU に対する速度比は、自分のマシンに対する
  速度比ではない。
- Colab の VM は共有されていて、時間のばらつきが手元のマシンより大きい。差から結論を出す前に、同じ
  セッションでもう一度測る。
- JAX は起動時に GPU メモリの大半を確保するので、`nvidia-smi` の表示は推定に必要なメモリを表さない。
  推定のあとに `jax.devices()[0].memory_stats()["peak_bytes_in_use"]` を読む。

ノートブック
[GPU と同じマシンの CPU の比較](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/perf_gpu.ja.ipynb)
はこの手順をまとめたものである。GPU のランタイムで開くと、必要なものをインストールし、同じモデルを両方の
デバイスで推定して、時間と速度比を表示する。
