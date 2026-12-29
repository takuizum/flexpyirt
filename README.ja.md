# flexpyirt

[![PyPI](https://img.shields.io/pypi/v/flexpyirt)](https://pypi.org/project/flexpyirt/)
[![Python](https://img.shields.io/pypi/pyversions/flexpyirt)](https://pypi.org/project/flexpyirt/)
[![CI](https://github.com/takuizum/flexpyirt/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/takuizum/flexpyirt/actions/workflows/ci.yml)
[![Docs](https://github.com/takuizum/flexpyirt/actions/workflows/docs.yml/badge.svg?branch=main)](https://takuizum.github.io/flexpyirt/ja/)
[![License](https://img.shields.io/pypi/l/flexpyirt)](https://github.com/takuizum/flexpyirt/blob/main/LICENSE)

[English](https://github.com/takuizum/flexpyirt/blob/main/README.md) | 日本語

flexpyirt は、項目反応理論（IRT）の Python ライブラリである。項目の較正、受検者の得点化、そして実施回をまたぐ
尺度の維持までを扱う。モデルは周辺最尤推定（Bock–Aitkin EM アルゴリズム）で推定する。

- **速い**: モデルを JAX でコンパイルして推定する。[ベンチマーク](https://takuizum.github.io/flexpyirt/ja/comparison/#性能)では、コンパイル後の 1 次元モデルの
  推定は、既定の設定で R `mirt` の約 4〜11 倍速かった。自動微分によって、推定と標準誤差の計算に厳密な導関数を使う。
  [自分で書いた項目モデル](https://takuizum.github.io/flexpyirt/ja/guide/#20-ユーザー定義の項目モデル)でも同じである。
- **テスト運用に必要な機能が揃う**: 得点化、適合度、DIF、固定項目パラメタ推定、リンキング、等化、素点-尺度得点の
  変換表を、同じ推定結果から続けて行える。パッケージの間でパラメタを移し替えなくてよい。
- **Python の作業になじむ**: 反応データは pandas（または polars）の DataFrame で渡し、項目パラメタと得点も
  DataFrame で返る。同じコードが GPU でも動き、大標本、多因子、多数の群で効果が大きい
  （[実行時間](https://takuizum.github.io/flexpyirt/ja/performance/#gpu)）。

結果は検証している。対応済みの機能はすべて、R `mirt` またはほかの独立な R の実装と数値照合している
（[精度と検証](https://takuizum.github.io/flexpyirt/ja/accuracy/)）。

> 開発中（0.x）。公開 API は 1.0.0 まで変わることがある。

**ドキュメント: <https://takuizum.github.io/flexpyirt/ja/>**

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
[ユーザーガイド](https://takuizum.github.io/flexpyirt/ja/guide/)で続きを説明している。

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

![3 項目の項目特性曲線と観測比率](https://raw.githubusercontent.com/takuizum/flexpyirt/main/docs/images/readme/item_curves.png)

![テスト情報量と標準誤差](https://raw.githubusercontent.com/takuizum/flexpyirt/main/docs/images/readme/information.png)

![d と a の推定値と同時標本楕円](https://raw.githubusercontent.com/takuizum/flexpyirt/main/docs/images/readme/parameter_ellipses.png)

点は、能力値の推定値の順に回答者を 5 グループに分けたときの、各グループの正答率である（各項目のグループは、その項目を除いた推定値から決める）。テスト特性曲線、
Wright マップ、DIF を見るための群ごとの曲線も同じように描ける（ユーザーガイドの
[図](https://takuizum.github.io/flexpyirt/ja/guide/#図)）。楕円は、各項目の切片と傾きが合わせてどれだけ精度よく推定されたか、
その推定値がどれだけ相関しているかを表す（ユーザーガイドの[標準誤差](https://takuizum.github.io/flexpyirt/ja/guide/#6-標準誤差)）。

## できること

| | 使えるもの | ガイド |
|---|---|---|
| **モデル** | Rasch、2PL、3PL、4PL、段階反応、（一般化）部分採点、名義反応、ユーザー定義の項目モデルと、1 つのテストでの混在。多母集団、潜在回帰。9 因子までの確認的・探索的モデル、双因子モデル、two-tier モデル | [項目モデル](https://takuizum.github.io/flexpyirt/ja/guide/#項目モデル)、[多母集団](https://takuizum.github.io/flexpyirt/ja/guide/#9-多母集団)、[多次元モデル](https://takuizum.github.io/flexpyirt/ja/guide/#14-確認的多次元モデル) |
| **コピュラモデル** | テストレット内の項目に残る依存を表すテストレットのコピュラ（Frank、Cook–Johnson、境界混合、Gumbel–Hougaard）。項目を 1 つまたは 2 つの因子に結ぶ因子コピュラ（正規、$t$、Frank、Gumbel、生存 Gumbel のリンク） | [テストレットのコピュラ](https://takuizum.github.io/flexpyirt/ja/guide/#テストレットのコピュラ)、[因子コピュラ](https://takuizum.github.io/flexpyirt/ja/guide/#因子コピュラ) |
| **得点化の方法** | EAP、MAP、ML、WLE、plausible values、合計得点による EAP。テスト情報量、信頼性、分類の正確さ | [スコアリング](https://takuizum.github.io/flexpyirt/ja/guide/#7-スコアリング)、[情報量](https://takuizum.github.io/flexpyirt/ja/guide/#情報関数期待得点信頼性)、[分割点](https://takuizum.github.io/flexpyirt/ja/guide/#分類の正確さと一貫性) |
| **リンキングの方法** | 標準誤差つきの Haebara・Stocking–Lord・精度加重リンキング、ロバストなリンキング、固定項目パラメタ推定（FIPC）、共通項目のドリフトの点検。真値等化・観測得点等化、素点-尺度得点の変換表 | [リンキング](https://takuizum.github.io/flexpyirt/ja/guide/#15-尺度リンキング)、[FIPC](https://takuizum.github.io/flexpyirt/ja/guide/#10-固定項目パラメタ推定fipc)、[等化](https://takuizum.github.io/flexpyirt/ja/guide/#等化と素点-尺度得点変換表) |
| **モデルの適合度** | 項目適合度（S-X2、infit / outfit）、受検者適合度、限定情報の適合度（$M_2$）、局所依存。AIC・BIC・尤度比検定によるモデルの比較 | [項目適合度](https://takuizum.github.io/flexpyirt/ja/guide/#項目適合度s-x2)、[受検者適合度](https://takuizum.github.io/flexpyirt/ja/guide/#受験者適合度と-infit--outfit)、[$M_2$](https://takuizum.github.io/flexpyirt/ja/guide/#限定情報の適合度m2)、[モデルの比較](https://takuizum.github.io/flexpyirt/ja/guide/#モデルの比較aicbic尤度比検定) |
| **DIF** | 尤度比検定・Wald 検定（アンカーの純化、効果量つき）。Mantel–Haenszel 法、ロジスティック回帰 | [モデルによる DIF](https://takuizum.github.io/flexpyirt/ja/guide/#特異項目機能dif)、[観測得点による DIF](https://takuizum.github.io/flexpyirt/ja/guide/#観測得点による-difmantelhaenszelロジスティック回帰) |
| **そのほかの分析** | 次元数、古典的項目分析、標本ウェイト、反応データのシミュレーション、図 | [次元数](https://takuizum.github.io/flexpyirt/ja/guide/#17-次元数)、[古典的項目分析](https://takuizum.github.io/flexpyirt/ja/guide/#21-古典的項目分析)、[図](https://takuizum.github.io/flexpyirt/ja/guide/#図) |

推定法（EM と、多次元モデルの MH-RM・SOMALA）や、まだ対応していないものも含めた詳しい内容は[機能一覧](https://takuizum.github.io/flexpyirt/ja/features/)にある。R `mirt` やほかの Python
ライブラリとの違いは[比較のページ](https://takuizum.github.io/flexpyirt/ja/comparison/)にまとめている。

JAX を使わない関連パッケージが 2 つある。[flexpyctt](https://pypi.org/project/flexpyctt/) は推定済みのモデルが要らない
分析を行い、flexpyirt と一緒に入る。[flexpyequate](https://pypi.org/project/flexpyequate/) は得点分布の等化を行い、
別にインストールする。

## ドキュメント

- [ユーザーガイド](https://takuizum.github.io/flexpyirt/ja/guide/) — モデルの指定、多母集団、FIPC、スコアリング、適合度、DIF、リンキング、
  推定オプション
- [チュートリアルとケーススタディ](https://github.com/takuizum/flexpyirt-tutorials) — 分析の目的ごとのノートブック（テスト開発、モデル選択から、
  得点化、DIF、リンキング、テストの組み立てまで）。Google Colab ですぐに動かせる
- [機能一覧](https://takuizum.github.io/flexpyirt/ja/features/) — flexpyirt でできることを分野ごとに
- [ほかのライブラリとの比較](https://takuizum.github.io/flexpyirt/ja/comparison/) — 機能と速度
- [理論](https://takuizum.github.io/flexpyirt/ja/theory/) — モデル、推定アルゴリズム、標準誤差、スコアリング、適合度、リンキングの要点
- [API リファレンス](https://takuizum.github.io/flexpyirt/ja/reference/) — 公開クラス・関数の一覧と引数
- [精度と検証](https://takuizum.github.io/flexpyirt/ja/accuracy/) — R mirt との照合方法、許容誤差、mirt との既知の違い
- [mirt ユーザーのために](https://takuizum.github.io/flexpyirt/ja/mirt-users/) — mirt の関数・引数と、flexpyirt で対応するもの

すべての文書に英語版がある（サイトの言語切り替えから開ける）。

## 引用

研究で flexpyirt を使ったときは、使った版とともに引用してほしい。APA 形式と BibTeX は
[flexpyirt の引用](https://takuizum.github.io/flexpyirt/ja/citation/)にある。

## フィードバック

不具合の報告や質問は [GitHub Issues](https://github.com/takuizum/flexpyirt/issues) へ。

## ライセンス

MIT
