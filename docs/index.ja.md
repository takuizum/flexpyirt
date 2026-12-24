# flexpyirt

[English](index.md) | 日本語

flexpyirt は、項目反応理論（IRT）のモデルを Python で推定するライブラリである。JAX 上の周辺最尤推定
（Bock–Aitkin EM アルゴリズム）で 1 次元・多次元のモデルを推定し、推定のあとに続く作業（スコアリング、
適合度、DIF、リンキングと等化、図）までを扱う。

- **R `mirt` と照合済み**: 対応済みの機能はすべて、mirt またはほかの独立な R の実装と数値照合している
  （パラメタ・対数尤度・標準誤差がおおむね 1e-8 で一致。[精度と検証](accuracy.ja.md)）。
- **厳密な微分**: 勾配・Hessian・標準誤差は数値近似ではなく JAX の自動微分で計算する。推定は JAX で
  コンパイルされ、GPU でも動く。
- **DataFrame で使える**: 反応データは pandas（または polars）の DataFrame で渡し、項目パラメタと
  スコアも DataFrame で返る。

> 開発中（0.x）。公開 API は 1.0.0 まで変わることがある。

## インストール

Python 3.12 以上。

```bash
pip install "flexpyirt[plot]"  # または uv add "flexpyirt[plot]"
```

`plot` をつけると、下の図を描くための matplotlib も入る。`pip install flexpyirt` なら matplotlib なしで
入る。polars の DataFrame を使う場合は `flexpyirt[polars]`。GPU を使う場合は、先に CUDA 版の `jax` を入れる
（[JAX のインストール手順](https://docs.jax.dev/en/latest/installation.html)）。

## 基本的な使い方

データは、1 行が回答者、1 列が項目の DataFrame である（2 値項目は 0/1、多値項目は `0..K-1`、欠測は NaN）。
下の例はそのようなデータをシミュレーションで作るので、そのまま動く。自分のデータを使うときは
`spec = ...` の行から始めればよい。

```python
import jax
import numpy as np
import pandas as pd

from flexpyirt import Model, TwoPL, fit

jax.config.update("jax_enable_x64", True)  # 64 ビット浮動小数点（この行がなければ 32 ビット）

# 2PL の反応データをシミュレーションする（回答者 1000 人、10 項目）
rng = np.random.default_rng(1)
n_persons, n_items = 1000, 10
a = rng.lognormal(0.0, 0.3, n_items)  # 識別力
d = rng.normal(0.0, 1.0, n_items)  # 切片
theta = rng.normal(0.0, 1.0, n_persons)
p = 1.0 / (1.0 + np.exp(-(np.outer(theta, a) + d)))
df = pd.DataFrame(
    (rng.random(p.shape) < p).astype(int),
    columns=[f"q{j:02d}" for j in range(1, n_items + 1)],
)

spec = Model.uniform(TwoPL(), items=df.columns)  # 全項目に同じ項目モデル
res = fit(spec, df)
print(res)
```

```text
FitResult(loglik=-6268.2427, n_params=20, n_obs=1000, converged in 16 iterations, se=oakes)
```

flexpyirt は JAX が動いている精度で計算する。上の例のはじめのように `jax_enable_x64` を有効にすれば 64 ビット
浮動小数点、無効（JAX の既定）なら 32 ビット。JAX の設定はユーザーのものなので、ライブラリからは変えない。
R mirt との照合は 64 ビットで行っている。32 ビットはよくあるモデルで収束の許容誤差程度まで一致し、多くの GPU や
TPU でずっと速い。

**項目パラメタ**は `res.items` に標準誤差つきで入っている。

```python
print(res.items.head().round(3))  # 1 行が 1 項目
```

```text
  item model      a      d   a_se   d_se      b   b_se
0  q01   2PL  1.035  0.016  0.112  0.077 -0.016  0.075
1  q02   2PL  1.527  0.441  0.153  0.093 -0.289  0.061
2  q03   2PL  1.179 -0.905  0.125  0.091  0.767  0.089
3  q04   2PL  0.695 -0.276  0.093  0.071  0.397  0.111
4  q05   2PL  1.518 -0.560  0.151  0.094  0.369  0.063
```

パラメタは傾き・切片形式 $P(y=1\mid\theta)=\sigma(a\theta+d)$ で、表には困難度 $b=-d/a$ も載る。
モデルの当てはまりは `res.loglik`、`res.aic`、`res.bic` にあり、`print(res.summary())` で全体を表示できる。

**能力値**は `res.score()` で推定する。

```python
scores = res.score(df)  # 回答者ごとの EAP 推定値と標準誤差
print(scores.head().round(3))
```

```text
   theta     se
0 -0.128  0.508
1 -0.076  0.506
2  1.825  0.634
3  0.838  0.527
4 -1.597  0.655
```

ほかの項目モデルも同じように使える。`TwoPL()` を `Rasch()`、`ThreePL()`、`GRM(n_categories)` などに
置き換えればよい。項目形式の混在、多母集団、固定項目パラメタ推定、多次元モデルなどは
[ユーザーガイド](guide.ja.md)で続きを説明している。

## 推定結果の可視化

`flexpyirt.plotting` は、推定結果からよく使う図を描く。関数は matplotlib のオブジェクトを返すので、
`fig_curves.savefig("item_curves.png")` で保存するか、ノートブックで表示する。

```python
from flexpyirt.plotting import plot_information, plot_item_curves, plot_parameter_ellipses

# 観測比率つきの項目特性曲線
fig_curves = plot_item_curves(res, ["q01", "q02", "q03"], data=df)

# テスト情報量と theta の標準誤差
ax_information = plot_information(res, standard_error=True)

# d と a の推定値と、共分散行列から描く 1σ・2σ の同時楕円
ax_ellipses = plot_parameter_ellipses(res)
```

![3 項目の項目特性曲線と観測比率](images/readme/item_curves.png)

![テスト情報量と標準誤差](images/readme/information.png)

![d と a の推定値と同時標本楕円](images/readme/parameter_ellipses.png)

点は、能力値の推定値の順に回答者を 5 グループに分けたときの、各グループの正答率である（各項目のグループは、その項目を除いた推定値から決める）。テスト特性曲線、
Wright マップ、DIF を見るための群ごとの曲線も同じように描ける（ユーザーガイドの
[図](guide.ja.md#図)）。楕円は、各項目の切片と傾きが合わせてどれだけ精度よく推定されたか、
その推定値がどれだけ相関しているかを表す（ユーザーガイドの[標準誤差](guide.ja.md#6-標準誤差)）。

## できること

| 分野 | 使えるもの |
|---|---|
| 項目モデル | Rasch、2PL、3PL、4PL、段階反応、（一般化）部分採点、名義反応。ユーザー定義のモデル |
| モデルの構造 | アンカー項目でつなぐ多母集団、固定項目パラメタ推定（FIPC）、等値制約、確認的（2〜3 因子は直積求積格子、準モンテカルロ求積で 9 因子まで）・探索的（回転つき）・双因子・two-tier モデル、潜在回帰、項目デザイン（LLTM）、射影 IRT |
| 推定 | Bock–Aitkin EM による周辺最尤推定（加速も可）、事前分布（MAP）、欠測、標本ウェイト。多次元モデルの Metropolis–Hastings Robbins–Monro（MH-RM）推定とミニバッチの確率的最適化（SOMALA）。標準誤差は Oakes の恒等式・Hessian・サンドイッチ推定量。ブートストラップ、Wald 検定、プロファイル尤度の区間、スコア検定 |
| 潜在分布 | 正規、経験ヒストグラム、Davidian 曲線、混合正規 |
| スコアリング | EAP、MAP、ML、WLE、plausible values、合計得点 EAP |
| 適合度 | S-X2、infit / outfit、受検者適合度、$M_2$、局所依存 |
| DIF | 尤度比検定・Wald 検定（アンカーの純化、効果量つき）。Mantel–Haenszel 法、ロジスティック回帰 |
| リンキングと等化 | 標準誤差つきの Haebara・Stocking–Lord・精度加重リンキング、共通項目のスクリーニング、IRT 真値等化・観測得点等化、素点-尺度得点変換表 |
| 情報量と図 | 項目・テスト情報量、信頼性、分類の正確さ。項目特性曲線、情報量の曲線、Wright マップ、パラメタの楕円 |
| モデルを使わない分析 | ポリコリック相関、次元数、DETECT、DIMTEST、古典的項目分析（対になるパッケージ [flexpyctt](https://pypi.org/project/flexpyctt/) が提供する。flexpyirt と一緒に入る） |

詳しい内容、制限、まだ対応していないものは **[機能一覧](features.ja.md)** にある。
R mirt やほかの Python ライブラリとの機能の比較表と、mirt との実行時間の比較は
**[ほかのライブラリとの比較](comparison.ja.md)** にある。

[flexpyequate](https://pypi.org/project/flexpyequate/) は、得点分布の等化（線形等化、等パーセンタイル等化、
カーネル等化）を行う別のパッケージで、flexpyirt をインストールしても入らない。

## 次に読むもの

- [ユーザーガイド](guide.ja.md): モデルの指定、多母集団、FIPC、スコアリング、項目適合度、DIF、
  リンキング、推定オプション。
- [機能一覧](features.ja.md): flexpyirt でできることを分野ごとにまとめた表と、まだ対応していないもの。
- [ほかのライブラリとの比較](comparison.ja.md): R mirt やほかの Python ライブラリとの機能の比較と、
  mirt との実行時間の比較。
- [理論](theory.ja.md): flexpyirt の背後にあるモデルとアルゴリズムの要点（IRT モデル、周辺尤度、EM
  アルゴリズム、識別性、標準誤差、スコアリング、適合度、リンキング）。
- [API リファレンス](reference.ja.md): 公開クラス・関数の一覧。
- [精度と検証](accuracy.ja.md): R mirt との照合方法、許容誤差、mirt との既知の違い。
- ソースコード・Issue・リリース: [GitHub](https://github.com/takuizum/flexpyirt)。
