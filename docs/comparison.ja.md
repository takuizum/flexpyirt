# ほかのライブラリとの比較

[English](comparison.md) | 日本語

flexpyirt とほかの IRT ライブラリを、機能と速度で比べる。

## 機能

各ライブラリ自身のドキュメントに書かれている内容（2026-11-25 時点。R
[mirt](https://cran.r-project.org/package=mirt) 1.48、PyPI の
[mirt](https://pypi.org/project/mirt/) 1.2.0・[IRTorch](https://pypi.org/project/irtorch/) 0.5.6・
[py-irt](https://pypi.org/project/py-irt/) 0.8.3・[girth](https://pypi.org/project/girth/) 0.8.0）。
「—」はドキュメントに記載がないことを示し、できないとは限らない。誤りがあれば
[GitHub Issues](https://github.com/takuizum/flexpyirt/issues) で知らせてほしい。

| | flexpyirt | R mirt | mirt（Python） | IRTorch | py-irt | girth |
|---|---|---|---|---|---|---|
| 推定法 | MML、Bock–Aitkin EM（SQUAREM、Anderson 加速）、多次元モデルの MH-RM と SOMALA（ミニバッチ） | EM、MH-RM、MCEM / QMCEM、SEM | EM（SQUAREM）、MH-RM、MCEM / QMCEM、Gibbs、GVEM（Rust コア） | 勾配法による MML・JML、（変分）オートエンコーダ | 変分推論（Pyro） | MML、JML、条件付き最尤 |
| 項目モデル | Rasch、2PL、3PL、4PL、GRM、GPCM、PCM、名義 | これらとほか多数 | これらとほか（5PL、評定尺度、nested logit、GGUM、CDM） | 1〜3PL、GRM、GPCM、名義、nested logit、スプライン・ニューラルネットのモデル | 1PL、2PL、4PL | Rasch、1〜3PL、GRM、PCM、GGUM |
| 多母集団、DIF | ✓ | ✓ | ✓ | — | — | — |
| 固定項目パラメタ推定（FIPC） | ✓ | ✓ | ✓ | — | — | — |
| 特性曲線法リンキング | ✓ Haebara・Stocking–Lord、SE つき、多次元も | —（別パッケージ） | Stocking–Lord | アンカー項目によるリンキング（スプライン、ニューラルネット） | — | — |
| 潜在分布: ヒストグラム / Davidian / 混合正規 | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | — | — | — | — |
| 多次元 | 探索的・確認的（準モンテカルロ求積で 9 因子まで）、双因子、two-tier | 探索的・確認的、双因子、two-tier | 探索的・確認的、双因子 | 複数の潜在変数 | — | 多次元 2PL・GRM |
| 適合度: $M_2$ / S-X2 / 局所依存 | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | ✓ / ✓ / ✓ | — / — / Q3 | — | — |
| 項目パラメタの標準誤差 | Oakes、Hessian（自動微分で厳密）、サンドイッチ、クロス積、Louis（MH-RM・SOMALA）、ブートストラップ | Oakes・Louis・サンドイッチなど多数 | Louis / Oakes、サンドイッチ、クロス積、ブートストラップ | — | — | ブートストラップ |
| スコアリング | EAP、MAP、ML、WLE、plausible values、合計得点 EAP | 同じものとさらに多数 | EAP、MAP、ML、WLE、plausible values | ML、EAP、MAP、ニューラルネット | — | ML、MAP、EAP |
| GPU | ✓（JAX） | — | ✓（PyTorch、任意） | ✓（PyTorch） | — | — |
| R mirt との数値照合 | ✓（[精度と検証](accuracy.ja.md)） | （参照元） | — | — | — | — |
| ライセンス | MIT | GPL (≥ 3) | MIT | MIT | MIT | MIT |

MCEM による推定と認知診断モデルは、flexpyirt では当面の対象外である。
flexpyirt が対応している機能の詳細と、まだ対応していないものは[機能一覧](features.ja.md)にある。

## 性能

### ほかのライブラリとの推定時間の比較

すべてのパッケージで同じ模擬データを `TOL = 1e-4`、61 点の求積で推定し、標準誤差は計算しない。時間は初回の呼び出しの後に
繰り返し測った中央値である（[結果と設定](https://github.com/takuizum/flexpyirt-tutorials/blob/main/benchmarks/results/2026-12-12-apple-m3-libraries.md)、Apple M3、8 コア）。実行時間と、全スレッドの CPU 時間の合計の 2 つを示す。
CPU 時間で比べると、複数のコアを使うパッケージの有利がなくなる。

![flexpyirt、R mirt、TAM、ltm、Python の mirt、IRTorch の推定時間](images/benchmarks/libraries.png)

実行時間 / CPU 時間（秒）。「—」はそのモデルがないもの。「*」は収束しなかったか、対数尤度が flexpyirt より 0.5 以上低いところで
止まったもの。

| ケース | flexpyirt | flexpyirt (SQUAREM) | mirt (Python) | IRTorch | R mirt | TAM | ltm |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2PL (1000 × 20) | 0.017 / 0.021 | 0.015 / 0.018 | 0.006 / 0.038 | 1.6 / 5.8 | 0.065 / 0.064 | 0.033 / 0.034 | 0.88 / 0.88 |
| 2PL (5000 × 40) | 0.071 / 0.12 | 0.055 / 0.089 | 0.050 / 0.36 | 19 / 75 * | 0.48 / 0.48 | 0.50 / 0.50 | 13 / 13 |
| 2PL (20000 × 40) | 0.22 / 0.42 | 0.15 / 0.27 | 0.34 / 2.5 | 74 / 284 * | 1.1 / 1.1 | 1.8 / 1.8 | 63 / 61 |
| GRM K=4 (2000 × 20) | 0.055 / 0.081 | 0.041 / 0.057 | 0.094 / 0.13 | 1.2 / 3.9 * | 0.21 / 0.21 | — | 5.6 / 5.5 |
| 3PL (5000 × 30) | 0.11 / 0.19 | 0.068 / 0.11 | 0.10 / 0.57 | 2.2 / 7.5 * | 1.2 / 1.2 | 34 / 34 * | 13 / 13 |
| 2 群 2PL (2×3000 × 30) | 0.14 / 0.34 | 0.065 / 0.14 | 0.30 / 1.1 | — | 1.1 / 1.1 | 2.3 / 2.3 | — |

- **CPU 時間**：すべてのケースで flexpyirt が最も短い。
- **mirt（Python）**：Rust で書かれた中核が複数のコアで動き、実行時間では最も近い。最も小さい 2PL では flexpyirt より速く、
  5000 人の 2PL ではほぼ同じである。より大きい 2PL、GRM、3PL、2 群モデルでは SQUAREM を使った flexpyirt のほうが速い。
  CPU 時間は flexpyirt（SQUAREM）の 2〜9 倍である。
- **R mirt と TAM**：1 コアで動く。実行時間は SQUAREM を使った flexpyirt の 4〜18 倍（R mirt）、2〜35 倍（TAM）である。
  TAM の 3PL は 2000 回の反復で収束しなかった。
- **ltm**：同じ推定値に達するが、60〜420 倍の時間がかかる。
- **IRTorch**：収束の許容誤差を持たない勾配法で尤度を最大化し、対数尤度の最大値より 0.2〜7 低いところで止まった。

パッケージによって選べる設定が違う。mirt（Python）、ltm、IRTorch は `[-6, 6]` の等間隔の点ではなく Gauss–Hermite の点を使う。
IRTorch は GRM と 3PL では Gauss–Hermite の点で発散するため、準モンテカルロ積分で推定した。各パッケージの設定は結果のページにある。

### 初回の呼び出しと標準誤差

flexpyirt はモデルの形ごとに、最初の呼び出しで JAX/XLA によるコンパイルをする。これに約 1〜2.5 秒かかる。標準誤差を求めない 1 回限りの
推定では R `mirt` のほうが速い。コンパイルの後は、標準誤差を求める場合も含めて、テストしたすべてのケースで flexpyirt のほうが速い
（[Apple M5 での R mirt との比較](https://github.com/takuizum/flexpyirt-tutorials/blob/main/benchmarks/results/2026-11-21-apple-m5.md)、`mirt` の `0.12×–0.60×` の時間）。

CPU と GPU での実行時間や、大きいモデル・多次元モデルの実行時間は[計算速度](performance.ja.md)にある。
