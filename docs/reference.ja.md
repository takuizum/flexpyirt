# API リファレンス

[English](reference.md) | 日本語

flexpyirt の公開 API（`from flexpyirt import ...` で使えるもの）と、対になるパッケージ flexpyctt の公開 API の一覧。
使い方の流れは[ユーザーガイド](guide.ja.md)、数式とアルゴリズムは [理論](theory.ja.md) を参照。
各関数の docstring にも同じ内容と対応する式・出典がある（`help(flexpyirt.fit)` など）。

**flexpyctt** は、推定済みのモデルを使わない道具をまとめたパッケージである。[相関](#相関)、[次元数](#次元数)のうち
モデルを使わないもの、[古典的項目分析](#古典的項目分析)、[観測得点による DIF](#観測得点による特異項目機能dif) が入る（どちらのパッケージのものかは各項目に書く）。依存は NumPy、SciPy、pandas だけなので、
JAX なしでインストールでき（`pip install flexpyctt`）、64 ビットの設定も要らない。flexpyirt をインストールすると
一緒に入る。関数は `from flexpyctt import ...` で使う。flexpyirt も同じ名前で再公開しているが、`polychoric` だけは
別で、`flexpyirt.polychoric` は同じ推定量の JAX による実装である。乱数を使う関数は、flexpyctt では `rng`（整数の
シードまたは `numpy.random.Generator`）、flexpyirt では JAX の PRNG `key` を受け取る。

公開関数の引数は、最初の 1〜2 個を除いてキーワード専用（`*` の後ろ）。

ほとんどの項目の最後に**例**がある。[例で使うデータ](#例で使うデータ)のコードを先に実行すれば、そのまま実行できる。

- 推定: [`fit`](#fit), [`FitResult`](#fitresult), [`enable_compilation_cache`](#enable_compilation_cache)
- 推算値: [`pool_plausible_values`](#pool_plausible_values), [`PooledEstimate`](#pooledestimate)
- DIF: [`dif_screen`](#dif_screen), [`DIFScreenResult`](#difscreenresult), [`dif_effect_sizes`](#dif_effect_sizes)（と [`FitResult.dif`](#fitresultdif)）
- 尺度リンキング: [`link`](#link), [`LinkResult`](#linkresult), [`link_chain`](#link_chain), [`link_multiple`](#link_multiple), [`MultipleLinkResult`](#multiplelinkresult), [`screen_common_items`](#screen_common_items), [`CommonItemScreeningResult`](#commonitemscreeningresult), [`stack_screening_tables`](#stack_screening_tables)
- 探索的因子分析: [`Model.with_exploratory_factors`](#modelwith_exploratory_factors), [`FitResult.loadings`](#fitresultloadings), [`FitResult.rotate`](#fitresultrotate), [`Loadings`](#loadings), [`rotate`](#rotate), [`Rotation`](#rotation)
- 相関（flexpyctt）: [`polychoric`](#polychoric), [`PolychoricResult`](#polychoricresult)
- 次元数（`model_parallel_analysis` と `dimensionality` 以外は flexpyctt）: [`parallel_analysis`](#parallel_analysis), [`velicer_map`](#velicer_map), [`empirical_kaiser`](#empirical_kaiser), [`efa`](#efa), [`hull`](#hull), [`comparison_data`](#comparison_data), [`model_parallel_analysis`](#model_parallel_analysis), [`detect`](#detect), [`exploratory_detect`](#exploratory_detect), [`dimtest`](#dimtest), [`dimensionality`](#dimensionality) とその結果
- 古典的項目分析（flexpyctt）: [`score_responses`](#score_responses), [`item_analysis`](#item_analysis), [`coefficient_alpha`](#coefficient_alpha), [`coefficient_omega`](#coefficient_omega), [`distractor_analysis`](#distractor_analysis) とその結果
- 観測得点による DIF（flexpyctt）: [`mantel_haenszel`](#mantel_haenszel), [`mantel`](#mantel), [`generalized_mantel_haenszel`](#generalized_mantel_haenszel), [`logistic_dif`](#logistic_dif), [`DIFResult`](#difresult)
- 情報関数と信頼性: [`item_information`](#item_information), [`test_information`](#test_information), [`information_matrix`](#information_matrix), [`expected_score`](#expected_score), [`reliability`](#reliability)
- 合計得点: [`summed_score_table`](#summed_score_table), [`summed_score_distribution`](#summed_score_distribution)
- 図: [`item_probabilities`](#item_probabilities), [`empirical_item_curve`](#empirical_item_curve), [`wright_map_table`](#wright_map_table), [`WrightMapTable`](#wrightmaptable), [`item_parameter_covariance`](#item_parameter_covariance), [`latent_density`](#latent_density), [`expected_score_difference`](#expected_score_difference), [`flexpyirt.plotting`](#flexpyirtplotting)
- IRT 等化: [`irt_equate`](#irt_equate), [`IRTEquatingResult`](#irtequatingresult), [`score_distribution`](#score_distribution), [`scale_table`](#scale_table)
- モデル比較とシミュレーション: [`compare_fits`](#compare_fits), [`simulate_responses`](#simulate_responses), [`SimulatedData`](#simulateddata)
- 分類: [`classification_accuracy`](#classification_accuracy), [`ClassificationResult`](#classificationresult)
- モデル: [`Model`](#model)
- 項目モデル: [`TwoPL`](#twopl), [`Rasch`](#rasch), [`ThreePL`](#threepl), [`FourPL`](#fourpl), [`GRM`](#grm), [`GPCM`](#gpcm), [`PCM`](#pcm), [`Nominal`](#nominal), [`FactorCopula`](#factorcopula)、[ユーザー定義の項目モデル](#ユーザー定義の項目モデル)
- 事前分布: [`NormalPrior`](#normalprior), [`LogNormalPrior`](#lognormalprior), [`BetaPrior`](#betaprior), [`LogitNormalPrior`](#logitnormalprior), [`InverseWishartPrior`](#inversewishartprior)
- 潜在分布: [`Normal`](#normal), [`EmpiricalHistogram`](#empiricalhistogram), [`DavidianCurve`](#davidiancurve), [`NormalMixture`](#normalmixture)
- テストレットのコピュラ（`flexpyirt.copulas`）: [`Model.with_copula`](#modelwith_copula), [`Frank`](#frank), [`CookJohnson`](#cookjohnson), [`BoundaryMixture`](#boundarymixture), [`GumbelHougaard`](#gumbelhougaard), [`Copula`](#copula)
- 設定: [`BAEM`](#baem), [`MHRM`](#mhrm), [`SOMALA`](#somala), [`Quadrature`](#quadrature)
- 例外と警告: [`flexpyirt.errors`](#flexpyirterrors)

---

## 例で使うデータ

このページの例は、`import flexpyirt as fp` と、ここで作るデータと推定結果を使う。先にこのブロックを実行すれば、
どの例もそのまま実行できる。出力は載せていない（例は計算した結果を `print` する）。

| 名前 | 内容 |
|---|---|
| `data`、`res` | 2 値項目 10 個（`q1`…`q10`）に 1000 人が回答したデータと、その 2PL の推定結果（モデルは `spec`）。`bank` はデータを生成した項目パラメータ |
| `ratings`、`res_grm` | 4 カテゴリの項目 6 個（`r1`…`r6`）に 1000 人が回答したデータと、その段階反応モデルの推定結果 |
| `data_mg`、`group`、`res_mg` | 同じ 10 項目に 600 人ずつの 2 群（`"ref"`、`"focal"`）が回答したデータ（`q3` は focal 群にとって難しい）と、全項目を群間で等値にした推定結果（`mg_spec` は等値制約を付ける前のモデル） |
| `data_2d`、`res_2d` | 2 因子（`q1`…`q5` と `q6`…`q10`）の 10 項目に 1000 人が回答したデータと、確認的モデル（`two_factor`）の推定結果 |
| `theta` | $-3$ から $3$ までの 7 点 |

同じ節の前の例で作った名前を使う例もある（たとえば [IRT 等化](#irt-等化)の `linked`）。

```python
import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import pandas as pd

import flexpyirt as fp

items = [f"q{j}" for j in range(1, 11)]
bank = pd.DataFrame(
    {"item": items, "a": np.linspace(0.8, 1.7, 10), "d": np.linspace(-1.5, 1.5, 10)}
)
spec = fp.Model.uniform(fp.TwoPL(), items=items)
data = fp.simulate_responses(spec, parameters=bank, n_obs=1000, key=jax.random.key(0)).responses
res = fp.fit(spec, data)

rating_items = [f"r{j}" for j in range(1, 7)]
rating_bank = pd.DataFrame(
    {
        "item": rating_items,
        "a": np.linspace(1.0, 1.8, 6),
        "d1": np.linspace(1.0, 2.0, 6),
        "d2": np.linspace(-0.5, 0.5, 6),
        "d3": np.linspace(-2.0, -1.0, 6),
    }
)
rating_spec = fp.Model.uniform(fp.GRM(n_categories=4), items=rating_items)
ratings = fp.simulate_responses(
    rating_spec, parameters=rating_bank, n_obs=1000, key=jax.random.key(1)
).responses
res_grm = fp.fit(rating_spec, ratings)

focal_bank = bank.assign(d=bank["d"] - 0.8 * (bank["item"] == "q3"))
focal_spec = spec.with_latent(fp.Normal(mean=-0.4, var=1.2))
data_mg = pd.concat(
    [
        fp.simulate_responses(spec, parameters=bank, n_obs=600, key=jax.random.key(2)).responses,
        fp.simulate_responses(
            focal_spec, parameters=focal_bank, n_obs=600, key=jax.random.key(3)
        ).responses,
    ],
    ignore_index=True,
)
group = np.repeat(["ref", "focal"], 600)
mg_spec = spec.with_groups(ref=fp.Normal.standard(), focal=fp.Normal.free())
res_mg = fp.fit(mg_spec.equal_across_groups(items=None), data_mg, group=group)

two_factor = spec.with_factors({"verbal": items[:5], "math": items[5:]})
two_factor_bank = pd.DataFrame(
    {
        "item": items,
        "a1": [1.2] * 5 + [0.0] * 5,
        "a2": [0.0] * 5 + [1.2] * 5,
        "d": bank["d"],
    }
)
data_2d = fp.simulate_responses(
    two_factor, parameters=two_factor_bank, n_obs=1000, key=jax.random.key(4)
).responses
res_2d = fp.fit(two_factor, data_2d)

theta = np.linspace(-3, 3, 7)
```

---

## 推定

### `fit`

```text
fit(spec, data, *, group=None, table=None, item_names=None, method=None,
    quadrature=None, se="oakes", weights=None, cluster=None, covariates=None,
    n_starts=1, start_scale=0.5, key=None, progress=True, verbose=False,
    track=None) -> FitResult
```

Bock–Aitkin EM による周辺最尤推定（事前分布を付けた場合は Bayes modal / MAP 推定。Bock & Aitkin, 1981）。

| 引数 | 型 | 説明 |
|---|---|---|
| `spec` | `Model` | モデルの指定 |
| `data` | DataFrame / polars DataFrame / 2 次元配列 | 行が回答者・列が項目。値は `0..K-1`、欠測は NaN・`None`・`pd.NA`。数値の文字列は数値として読み、それ以外のセルは `SpecificationError`。列はモデルの項目とちょうど一致すること |
| `group` | 配列（長さ = 行数）, 任意 | 多母集団モデルの群ラベル。`Model.with_groups()` で宣言した群名。文字列にして照合するので、整数の `1` は群 `"1"` になる。文字列にすると同じになる異なるラベル（`1` と `"1"`）と欠測のラベルは `SpecificationError`（`group` を取るほかの関数でも同じ） |
| `table` | DataFrame, 任意 | `Model.parameter_table()` を編集した表。指定すると `spec` の固定・等値・事前分布・初期値より優先 |
| `item_names` | list[str], 任意 | `data` が配列のときの列名 |
| `method` | `BAEM` / `MHRM` / `SOMALA`, 任意 | EM の設定（既定 `BAEM()`）、または Metropolis–Hastings Robbins–Monro 推定の [`MHRM`](#mhrm)、MALA とミニバッチによる確率的最適化の [`SOMALA`](#somala)（どちらも `key` が必要。このとき `quadrature` は結果の求積で、その `loglik`・採点・その他の機能に使う。`se` は `"louis"` か `None` で、既定の `"oakes"` は `"louis"` と読む） |
| `quadrature` | `Quadrature`, 任意 | 求積格子（既定: 1 因子は 61 点、2 因子は各軸 31 点、3 因子は各軸 15 点、いずれも $[-6, 6]$） |
| `se` | `"oakes"` / `"hessian"` / `"sandwich"` / `"crossprod"` / `"louis"` / `None` | 標準誤差の計算方法（`"louis"` は `method=MHRM()` か `method=SOMALA()` のときだけ。推定値でのサンプラーのモンテカルロ平均による Louis の恒等式）: 観測情報行列の逆行列（`"oakes"`・`"hessian"`）、パターンごとのスコアのクロス積の逆行列（`"crossprod"`。mirt の `SE.type = "crossprod"`）、ロバストなサンドイッチ共分散（`"sandwich"`。mirt の `SE.type = "sandwich"`）。どれも MAP 時は事前分布の Hessian を含む。`weights` があるとき、`"sandwich"` は標本設計に基づく共分散 $H^{-1}(\sum_i w_i^2 s_i s_i^\top)H^{-1}$、`"crossprod"` は（mirt と同じく）$\sum_i w_i s_i s_i^\top$ を使う。`"sandwich"`・`"crossprod"` は `DavidianCurve`・`NormalMixture`、双因子・two-tier モデルでは `SpecificationError`。`None` なら計算しない |
| `weights` | 配列（長さ = 行数）, 任意 | 標本ウェイト。有限で非負の数（mirt の `survey.weights`）。推定値は $\sum_i w_i\log L_i$ を最大化する。ウェイトは与えられたまま使う（再スケールしない）。ウェイト 0 の行は無視する。整数ウェイトは行の繰り返しと同じ。このとき `se="oakes"` / `"hessian"` / `"crossprod"` は重み付き情報行列の逆行列を推定し、度数ウェイトでのみ正しく、標本ウェイトでは正しくない（`FlexpyirtWarning` で知らせる）。`se="sandwich"` を使う |
| `cluster` | 配列（長さ = 行数）, 任意 | 各行のクラスタのラベル（学校など）。ハッシュ可能な値なら何でもよいが、1 つの型に揃える（`1` に `"1"` や `1.0` が混ざる場合と、欠測のラベルは `SpecificationError`）。クラスタロバストなサンドイッチに使う（`se="sandwich"` のときだけ。それ以外は `SpecificationError`）。重み付きスコアをクラスタ内で合計し、中央の行列を $\frac{G}{G-1}\sum_c u_c u_c^\top$ とする。クラスタは 2 つ以上必要 |
| `covariates` | DataFrame / 2 次元配列, 任意 | [`Model.with_latent_regression`](#modelwith_latent_regression) で宣言した潜在回帰の、受験者の共変量。宣言した列を持つ DataFrame か、その順に列を並べた `(N, C)` 配列。数値で有限。潜在回帰のモデルでは必須で、それ以外ではエラー。`se` はどれも使える（`weights`・`cluster` つきの `"sandwich"` も） |
| `n_starts` | int, 既定 1 | 初期値の数。初期値 1 は通常の初期値で、初期値 $2..M$ は各自由パラメタに制約のない尺度（境界がなければそのまま、境界が 1 つならその距離の $\log$、2 つの境界の間なら $\operatorname{logit}$）で $N(0, s^2)$ のノイズを加える。すべての初期値をまとめて推定し、収束した初期値のうち（どれも収束しなければ全初期値のうち）対数事後が最も高いものを結果とする（丸め誤差の範囲の同点は番号の小さい初期値）。`FitResult.starts` に一覧がある |
| `start_scale` | float, 既定 0.5 | 初期値の摂動の標準偏差 $s$ |
| `key` | JAX の PRNG キー, 任意 | 初期値の摂動のキー（例: `jax.random.key(0)`）。`n_starts > 1` のとき、および `method=MHRM()`・`method=SOMALA()` のサンプラーに必須（推定はキーを与えれば決定的） |
| `progress` | bool, 既定 `True` | 推定中に EM の反復回数、対数尤度、パラメータの最大変化量を標準エラー出力の 1 行に上書きしながら表示し、終わると要約行を、標準誤差の計算中はその旨を表示する（`n_starts > 1` のときはすべての初期値をまとめて 1 行）。推定値は変わらない。`FitResult.dif()`、`dif_screen()`、`model_parallel_analysis()`、`dimensionality()` も同じ引数を取り、実行中の再推定・ラウンド・反復を表示する |
| `verbose` | bool か int, 既定 `False` | 推定の内部状態を標準の `logging` のロガー `"flexpyirt"` に報告する（[詳細な報告](guide.ja.md#詳細な報告)）。`1`（または `True`）: 段階ごとに 1 行を `INFO` で（データとモデルの大きさ、各 EM 実行の収束・反復数・対数尤度・最後の変化量・時間、初期値、ウォームアップ、標準誤差、`MHRM` と `SOMALA` の段階）。`2`: さらに反復ごとに 1 行を `DEBUG` で（EM の反復と対数尤度の増分・最大変化量、MH-RM のサイクル、SOMALA のエポック）。ハンドラを設定していなければ標準エラー出力に出る。`progress` とは独立で、推定値は変わらない |
| `track` | `"params"` / `None`, 既定 `None` | `"params"` は、EM の反復・MH-RM のサイクル・SOMALA のエポックごとの自由パラメタを `FitResult.trace` に残す。どのパラメタがまだ動いているかを調べるのに使う。`BAEM` では自由パラメタを `max_iter` 行分保持するメモリが要り（256 MiB を超えると `SpecificationError`）、`EmpiricalHistogram`、`n_starts > 1`、適応的 QMC、項目デザインでは使えない。推定値は変わらない |

**戻り値**: [`FitResult`](#fitresult)

**例外**: `SpecificationError`（仕様やデータの誤り）、`IdentificationError`（識別不能）。いずれも推定を始める前に出る。

**精度**: JAX の `jax_enable_x64` が有効なら `float64`、無効（JAX の既定）なら `float32` で計算する。flexpyirt は
この設定を変えない。R mirt との照合は `float64` で行っており、`float32` の推定はよくあるモデルで `tol` 程度で一致する。
32 ビットモードではプロセスごとに 1 回、GPU・TPU 上の `float64` の推定でも 1 回、
[`PrecisionWarning`](#precisionwarning) が出る。ほかの関数も同じように計算する。

**警告**: `ConvergenceWarning`（`max_iter` に到達、または SQUAREM が通常 EM へ頻繁に退避。`MHRM`・`SOMALA` では `max_cycles`・`max_epochs` に到達）、`HeywoodWarning`（自由な漸近線が境界から `1e-4` 以内、自由な傾きが $|a| > 20$、または `NormalMixture` の成分の退化）、[`FixedLatentWarning`](#fixedlatentwarning)（項目パラメタを固定しているのに、基準群の潜在分布の平均か分散が固定のまま）、`FlexpyirtWarning`（情報行列が正定値でない、アンカーが 1 パラメタだけ、`table` の固定行が自由な行の `free_id` を持つ、`weights` と `se="oakes"` / `"hessian"` / `"crossprod"` の併用）。

**例**

```python
res_sandwich = fp.fit(spec, data, method=fp.BAEM(tol=1e-5), se="sandwich")
print(res_sandwich.converged, res_sandwich.n_iter, round(res_sandwich.loglik, 2))
print(res_sandwich.items[["item", "a", "a_se", "d", "d_se", "b"]].round(3))

res_array = fp.fit(spec, data.to_numpy(), item_names=items, se=None)
```

### `FitResult`

`fit()` の戻り値。変更不可。

| 属性 | 型 | 説明 |
|---|---|---|
| `items` | DataFrame | 1 項目 1 行（多母集団では `group` 列つきで群 × 項目）。`model`、内部パラメタ（`a` または `a1`…`aD`、`d` / `d1`…、`g`, `u`）、`<param>_se`、および 1 次元モデルでは表示用の `b` / `bk`（$-d/a$、GRM は $-d_k/a$、GPCM/PCM は $-(d_k-d_{k-1})/a$、$d_0=0$）とデルタ法による `b_se` / `bk_se`（`vcov` と JAX 自動微分から計算。`se=None` または閾値に入るパラメタがすべて固定なら NaN） |
| `latent` | DataFrame | 1 群 1 行。1 因子では `group`, `mean`, `var`, `mean_se`, `var_se`、2–3 因子では `group`, `mean_1`…`mean_D`, `var_1`…`var_D`, `cor_12`… とその `_se` 列（固定値の SE は NaN）。`EmpiricalHistogram` では各ヒストグラムの `group`, `mean`, `var`, `sd`, `skewness`, `kurtosis`（超過尖度）。`NormalMixture` では `mean`, `var`、素の形状 `rmean_c`, `rvar_c`, `logit_c` とその SE、続いて標準化した成分 `pi_c`, `mean_c`, `var_c`（$c = 1..k$）とデルタ法の `_se` 列 |
| `latent_weights` | DataFrame / None | `EmpiricalHistogram` のみ: `group`, `node`, `weight`（群 × 求積節点ごとに 1 行）。`Normal` では None |
| `parameters` | DataFrame | 検証済みの ParameterTable に `estimate`（推定値。固定なら固定値）と `se` を足したもの |
| `loglik` | float | 推定値での周辺対数尤度（尤度のみ、事前分布は含めない） |
| `log_posterior` | float | 推定値での対数事後確率（$\ell(\hat\eta) + \log\pi(\hat\eta)$）。事前分布なしでは `loglik` と同値 |
| `aic`, `bic` | float | $-2\ell + 2k$、$-2\ell + k\log N$（$k$ = `n_params`, $N$ = `n_obs`。`weights` を付けた推定ではウェイトの和）。事前分布が有効なときは `FlexpyirtWarning` を出す |
| `sabic`, `hq` | float | 標本サイズ調整 BIC $-2\ell + k\log\{(N+2)/24\}$ と Hannan–Quinn 規準 $-2\ell + 2k\log\log N$。$k$ と $N$ は `bic` と同じ（[`compare_fits`](#compare_fits) の列と同じ値）。事前分布が有効なときは `FlexpyirtWarning` を出す |
| `n_params` | int | 自由パラメタ数（等値制約は 1 つと数える） |
| `n_obs` | int | 回答者数（`weights` を付けた推定ではウェイトが正の行の数） |
| `converged` | bool | 収束基準を満たしたか |
| `n_iter` | int | 採択された EM（または SQUAREM・Anderson 加速）の反復回数 |
| `n_em_evaluations` | int | EM 写像（E-step + M-step）の総評価回数。通常 EM では `n_iter` と同値、SQUAREM では採択 1 回あたり 2 または 3、Anderson 加速では反復 1 回あたり 1 |
| `n_safeguards` | int | SQUAREM の単調性・実行可能性の安全装置が介入した反復数、または Anderson 加速がやり直した回数（通常 EM では 0） |
| `dtype` | str | 推定の浮動小数点の精度: `"float64"`（JAX の `jax_enable_x64` が有効）または `"float32"` |
| `n_warmup_iter` | int | `BAEM(warmup_dtype="float32")` の `float32` ウォームアップの反復回数（ウォームアップなしでは 0）。`n_iter`・`n_em_evaluations`・`history` には数えない |
| `history` | DataFrame | `iter`, `loglik`, `log_posterior`（その反復に入るときの値。反復ごとに単調非減少）, `max_change`, `em_evaluations`（累積 EM 写像評価回数）, `safeguard`（SQUAREM の安全装置が発動したか、Anderson 加速がやり直したか） |
| `trace` | DataFrame / None | 反復ごとの自由パラメタ（`fit(track="params")` のとき。それ以外は `None`）: `iter` と、自由パラメタごとに 1 列。列名は `item:param`（重なるときは `group:item:param`）で、`history` の 1 行に 1 行が対応する。SOMALA の行は各エポックの反復値で、平均した推定値ではない。MH-RM・SOMALA の探索的モデルでは、符号の反転と回転の前の値。`to_json` には保存しない |
| `starts` | DataFrame / None | 複数の初期値の推定（`fit(n_starts > 1)`）: `start`, `loglik`, `log_posterior`, `converged`, `n_iter`, `best`（この結果の初期値）。初期値が 1 つなら `None`。`to_json` には保存しない |
| `vcov` | ndarray / None | 自由パラメタの共分散行列（`free_id` 順）。`se=None` なら None |
| `se_method` | str / None | `"oakes"` / `"hessian"` / `"sandwich"` / `"crossprod"` / `"louis"` / None |
| `copulas` | DataFrame / None | テストレットの copula をもつモデル（`Model.with_copula`）: テストレットごと（多母集団では群ごと、`group` 列つき）に 1 行。`testlet`, `copula`, `items`、依存パラメタ `delta` と `delta_se`、`kendall_tau` と `kendall_tau_se`（デルタ法。連続な周辺分布をもつ 2 変量 copula の Kendall の $\tau$ であり、離散的な回答のものではない）。それ以外は `None` |

`weights` を付けて推定した結果は、`summary()` にウェイトの和を表示する。その `item_fit()`、`m2()`、
`local_dependence()`、`jsi()`、`dif()` は `SpecificationError` を出す（これらの統計量はウェイトなしのデータに
対して定義されている）。`model_parallel_analysis()` も同じ。`score()` はふだんどおり使える。
`reliability(res, data)`、`classification_accuracy(res, data=...)`、`empirical_item_curve()`、
`wright_map_table()` は `data` の各行を 1 人分としてそのまま集計する。推定に使ったウェイトは反映されない。

**例**

```python
print(res)
print(res.items.round(3).head())
print(res.latent)
print(res.parameters.head())
print(res.loglik, res.aic, res.bic, res.n_params, res.n_obs)
print(res.history.tail(3))
print(res.vcov.shape, res.se_method)
```

#### `FitResult.log_posterior`

```text
res.log_posterior -> float
```

自然尺度で評価した自由パラメタ全体の対数事後確率 $\ell(\hat\eta) + \sum_i \log\pi_i(\hat\eta_i)$
（`free_id` ごとに 1 回計上、固定パラメタの事前分布は無視）。事前分布がないときは `res.loglik` と同値。

**例**

```python
res_map = fp.fit(spec.prior(param="a", dist=fp.LogNormalPrior(0.0, 0.5)), data, se=None)
print(res_map.loglik, res_map.log_posterior)
print(res.loglik == res.log_posterior)
```

#### `FitResult.person_loglik`

```text
person_loglik(data, *, group=None, covariates=None, item_names=None) -> ndarray
```

推定値での、回答者ごとの対数周辺尤度

$$
\ell_i=\log\sum_q w_{g(i)q}\prod_j P_j(y_{ij}\mid\theta_q)
$$

を、推定に使った求積で計算する。潜在特性は、回答者が属する群の潜在分布で積分消去する。`EmpiricalHistogram` では
推定した重みを使い、潜在回帰では回答者ごとの正規事前分布（平均 $\mu_g+\mathbf x_i^\top\boldsymbol\beta$）を使う。
欠測した回答は積から除く。

| 引数 | 型 | 説明 |
|---|---|---|
| `data` | DataFrame / 配列 | 回答データ。形式は `fit()` と同じ。推定結果は推定に使ったデータを持たないので、もう一度渡す。別の回答者を渡してもよい |
| `group` | array-like | 各行の群。多母集団モデルでは必須 |
| `covariates` | DataFrame / 配列 | 各行の共変量。潜在回帰モデルでは必須 |
| `item_names` | list of str | `data` に列名がないときの列名 |

**戻り値**: 長さ `n_rows` の `ndarray`。`data` の行の順。

- 推定に使ったデータを渡すと、値の和は `loglik` になる。`weights` を付けた推定では、ベクトルには重みを掛けず、
  `loglik` は $\sum_i w_i\ell_i$ になる。
- すべて欠測の行は 0 になる。
- 別の回答者を渡すと、推定済みモデルの下での対数予測密度になる。
- MAP 推定では、MAP 推定値での尤度（事前分布は含めない）になる。
- `MHRM`・`SOMALA` の推定結果では、結果が持つ求積で計算する。`loglik="quadrature"` で推定していれば、和は
  `loglik` になる。
- **例外**: `Quadrature.adaptive_qmc()` による推定結果では `SpecificationError`（未対応）。

新しい回答者への予測のよさを評価する指標には、回答者ごとの $\theta_i$ を与えた尤度ではなく、この値を使う。
$\theta_i$ を与えた条件付き尤度は、同じ回答者の新しい回答への予測を評価するもので、実効パラメタ数が回答者数とともに
増える（Merkle, Furr & Rabe-Hesketh, 2019; Luo et al., 2026）。`aic`・`bic`・`sabic`・`hq` と `compare_fits()` は、
どれも周辺尤度に基づく。

**例**

```python
person = res.person_loglik(data)
print(person.shape, np.isclose(person.sum(), res.loglik))
print(res.sabic, res.hq)
```

#### `FitResult.item_design`

項目デザイン（`Model.with_item_design`）の係数: DataFrame `feature`、`estimate`、`se`。ほかのモデルでは `None`。

#### `FitResult.summary`

```text
summary(*, digits=4, rotation=None) -> str
```

モデルと推定種別（`MMLE` / `MAP`）、回答者数・項目数・自由パラメタ数、群情報、収束状況と反復回数・EM 写像評価回数
（SQUAREM の安全装置が働いた場合や Anderson 加速がやり直した場合はその回数）、SE 計算方法、求積格子、周辺対数尤度・対数事後確率・AIC・BIC
（事前分布が有効な場合は実行時警告を出さずに本文に注意文を記載）、潜在分布表、および標準誤差つきの項目パラメタ表
（デルタ法 `b_se` / `bk_se` を含む）を読みやすいテキスト形式で返す。探索的因子分析の fit では、末尾に
回転後の標準化負荷量・共通性・因子相関を載せる。`rotation`（既定は mirt の `summary()` と同じ `"oblimin"`、
`"none"` で回転なしの負荷量）で回転を選ぶ（回転前の探索的 fit にだけ指定できる）。`digits` が非負整数でない場合、
または探索的でない fit に `rotation` を指定した場合は `SpecificationError` を送出する。

Jupyter ノートブックでは `FitResult._repr_html_()` が同じ内容を外部リソースなしの素の HTML/CSS
（項目名・群名は HTML エスケープ済み）で描画する。`repr(res)` は短い 1 行要約のまま保つ。

**例**

```python
print(res.summary(digits=3))
```

#### `FitResult.score`

```text
score(data, *, method="EAP", group=None, item_names=None, key=None, n_draws=5,
      covariates=None, multimodal=False,
      progress=True) -> DataFrame
```

推定済みモデルで回答者を採点する（[ユーザーガイド 7 節](guide.ja.md#7-スコアリング)）。`"EAPsum"` 以外の手法では
欠測反応を尤度（WLE では $I(\theta)$ も）から除く。

| 引数 | 型 | 説明 |
|---|---|---|
| `data` | DataFrame / polars DataFrame / 2 次元配列 | 推定と同じ項目の反応データ（推定に使ったものでなくてよい） |
| `method` | `"EAP"` / `"MAP"` / `"ML"` / `"WLE"` / `"PV"` / `"EAPsum"` | 採点手法（既定 `"EAP"`）: EAP（推定時の求積格子上の事後平均・事後 SD; Bock & Mislevy, 1982）、MAP（連続正規事前分布 $N(\mu_g,\sigma_g^2)$ による事後最頻値と観測曲率 SE）、ML（最尤推定と観測情報量 SE。有限最大値のないパターンは $-\infty$/$+\infty$・SE NaN、全欠測は NaN）、WLE（Warm, 1989; Firth, 1993: $\partial\log L/\partial\theta + I'(\theta)/(2I(\theta))=0$ を解く。極端パターンでも有限、全欠測は NaN、SE は WLE 目的関数の観測曲率）、PV（501 点格子上の区分線形逆 CDF 補間による回答者ごと独立な `n_draws` 個の事後標本; Mislevy, 1991）、EAPsum（合計得点を与えたときの事後平均と事後 SD。回答者の群の [`summed_score_table`](#summed_score_table) を引く。欠測が 1 つでもある行は NaN。1 次元で潜在分布が `Normal` のモデルのみ） |
| `group` | 配列（任意） | 多母集団モデルでは必須。行ごとの群ラベル |
| `item_names` | list[str]（任意） | `data` が配列のときの列名 |
| `key` | `jax.Array`（任意） | 明示的な JAX PRNG キー（`jax.random.key()` または `jax.random.PRNGKey()`）。`method="PV"` では必須、他の手法では `None` |
| `n_draws` | int | `method="PV"` で回答者ごとに抽出する plausible values の個数（既定 `5`、1 以上の整数） |
| `covariates` | DataFrame / 2 次元配列, 任意 | 潜在回帰のモデルでの各回答者の共変量（そのモデルでは必須）。`"EAP"`、`"MAP"`、`"PV"` は各回答者の事前分布 $N(\mu+\mathbf x_i^\top\boldsymbol\beta,\sigma^2)$ を使うので、推算値は共変量で条件付けられる。`"EAPsum"` は使えない |
| `multimodal` | bool | `"MAP"`、`"ML"`、`"WLE"` だけ（既定 `False`）。既定では、各回答者の目的関数を EAP 推定値から始める安全策つき Newton 法で最大化する（mirt の `fscores()` と同じ）。3PL / 4PL の項目、テストレット、独自の項目があると（`"WLE"` ではどの項目でも）目的関数は局所最大を複数持ちうるので、この探索は EAP から行き着く局所最大を返す。`True` にすると、$[-20,20]$ の格子の最も高い点（1 次元）または最もよい求積点（多次元）からも探索し、高いほうの最大を返す。遅くなる。2PL、段階反応、部分得点、名義反応のモデルの `"MAP"` と `"ML"` はどちらでも同じ |
| `progress` | bool | 実行中の段階（回答の符号化、続いて異なる反応パターンでの推定）を標準エラー出力に表示し、終わると要約行を表示する（既定 `True`）。得点は変わらない |

**戻り値**: 回答者 1 行ずつの `DataFrame`（`data` が DataFrame ならその index を引き継ぐ）。1 次元モデルでは
`"EAP"`, `"MAP"`, `"ML"`, `"WLE"`, `"EAPsum"` が `theta`, `se` 列、`"PV"` が `pv1`…`pv{n_draws}` 列。多次元モデルでは
宣言した因子順に `theta_<factor>`, `se_<factor>` 列（`"PV"` は `pv<m>_<factor>`）。

**例外**: 不正な `method`、`EmpiricalHistogram`・`DavidianCurve`・`NormalMixture` で `method="MAP"` を指定した場合、`"PV"` で
`key` が未指定・不正、決定的手法に `key` を渡した場合、`"MAP"`・`"ML"`・`"WLE"` 以外で `multimodal=True` を指定した場合、`n_draws` が正の整数でない場合、または多次元モデルか `Normal` 以外の
潜在分布で `method="EAPsum"` を指定した場合に `SpecificationError`。

**例**

```python
print(res.score(data).head())
print(res.score(data, method="WLE").head())
print(res.score(data, method="PV", key=jax.random.key(3), n_draws=3).head())

new_respondents = pd.DataFrame([[1, 1, 1, 0, 1, 0, 0, np.nan, 0, 0]], columns=items)
print(res.score(new_respondents, method="MAP"))
```

#### `FitResult.item_fit`

```text
item_fit(data, *, statistics=("s_x2",), method="EAP", min_cell=1.0, group=None,
         item_names=None, covariates=None, progress=True) -> DataFrame
```

項目適合度。Orlando–Thissen の S-X2（既定）と infit / outfit（[ガイド 5 節](guide.ja.md#項目適合度s-x2)）。

**S-X2**（`"s_x2"`）。各項目について、合計得点
$1,\dots,S-1$ ごとの各カテゴリの観測度数とモデルによる期待度数を比べる。期待度数は、その項目を除いた
Lord–Wingersky 漸化式と、推定時の求積格子上の推定済み潜在分布の重みで計算する。度数の少ないセルは mirt の
`itemfit()` と同じ方法でまとめ（`min_cell` は mirt の `mincell`）、$df_j$ = 残ったセル数 − 行数 − その項目の自由パラメタ数 −
潜在分布の自由パラメタ数（mirt の約束）。確認的多次元モデル（`with_factors()`、単一群）では、推定時の直積格子の
すべてのノードで再帰を回して多変量正規の重みで積分し、自由な因子間相関を潜在分布のパラメタとして数える。
`DavidianCurve`・`NormalMixture` の潜在分布では各群の推定した密度を重みに使い、自由な形のパラメタも潜在分布の
パラメタとして数える。`EmpiricalHistogram` は `SpecificationError`。

**infit / outfit**（`"infit"`・`"outfit"`）: 各受験者を `method` で推定し、項目 $j$ に回答した $N_j$ 人にわたって
$\mathrm{outfit}_j=\frac1{N_j}\sum_i r_{ij}^2/W_{ij}$、$\mathrm{infit}_j=\sum_i r_{ij}^2/\sum_i W_{ij}$ とし、
Wright & Masters (1982) の Wilson–Hilferty 変換の $z$ 値も返す。$r_{ij}$ は $\hat\theta_i$ での項目得点
$0,\dots,K_j-1$ の残差、$W_{ij}$ はその条件付き分散（[`FitResult.person_fit`](#fitresultperson_fit)）。
1 次元モデルのみ。欠測は飛ばす。mirt と同じく全項目モデルで計算する（Rasch 系以外では記述的な指標）。

| 引数 | 説明 |
|---|---|
| `data` | 推定した項目への反応（通常は推定に使ったデータ）。S-X2 は欠測のないデータが必要 |
| `statistics` | `"s_x2"`・`"infit"`・`"outfit"` のいずれか（既定 `("s_x2",)`） |
| `method` | infit / outfit の能力推定法: `"EAP"`（既定）・`"MAP"`・`"ML"`・`"WLE"`。推定値が無限大の受験者は除く |
| `min_cell` | S-X2 のセルをまとめる前のセルあたり最小期待度数（既定 `1.0`） |
| `group` | 群ラベル（多母集団モデルでは必須。群ごとに計算する） |
| `item_names` | `data` が配列のときの列名 |
| `covariates` | 潜在回帰の推定では必須: `data` の各行の共変量（`fit()` と同じ）。モデルが含意する表はこの受験者たちの事前分布についての和 |
| `progress` | 計算中の統計量と項目を標準エラー出力に表示し、終わると要約行を表示する（既定 `True`）。表は変わらない |

**戻り値**: `item` 列に続けて、S-X2 なら `s_x2`, `df`, `rmsea`（$\sqrt{\max(0, X^2/df-1)/(N-1)}$）, `p`、infit なら
`infit`, `z_infit`、outfit なら `outfit`, `z_outfit` 列の `DataFrame`。S-X2 の表をまとめた結果 `df <= 0` になる項目は
`df = 0` で統計量は NaN。多母集団モデルでは先頭に `group` 列がつく（群と項目ごとに 1 行）。

**例外**: 不明または空の `statistics`。S-X2 では双因子・two-tier・多母集団の多次元・`EmpiricalHistogram` のモデル、
欠測を含むデータ、（群内で）観測されないカテゴリがある項目、正でない
`min_cell`。infit / outfit では多次元モデルとそれ以外の `method`。いずれも `SpecificationError`。

**例**

```python
print(res.item_fit(data).round(3))
print(res.item_fit(data, statistics=("infit", "outfit"), method="WLE").round(3))
```

#### `FitResult.person_fit`

```text
person_fit(data, *, method="EAP", group=None, item_names=None,
           statistics=("lz", "infit", "outfit"), covariates=None, progress=True) -> DataFrame
```

各受験者の能力推定値での受験者適合度（[ガイド 5 節](guide.ja.md#受験者適合度と-infit--outfit)）。
回答した項目を $A$、$P_{jk}=P_{jk}(\hat\theta)$ として:

- `"lz"`: $l_z=(l_0-\mathrm E\,l_0)/\sqrt{\mathrm{Var}\,l_0}$、$l_0=\sum_{j\in A}\log P_{jy_j}$、
  $\mathrm E\,l_0=\sum_j\sum_kP_{jk}\log P_{jk}$（Drasgow, Levine & Williams, 1985。mirt の `Zh`）。
- `"lz_star"`: $l_z^*=(l_0-\mathrm E\,l_0+c\,r_0(\hat\theta))/\tau$（Snijders, 2001; Sinharay, 2016）。
  $c=\sum_j\sum_kP'_{jk}\log P_{jk}/\sum_jI_j$、$\tau^2=\mathrm{Var}\,l_0-2c\sum_j\sum_kP'_{jk}\log
  P_{jk}+c^2\sum_jI_j$、推定法の項 $r_0$ は ML で 0、MAP で $-(\theta-\mu_g)/\sigma_g^2$、WLE で $I'/(2I)$。EAP では定義しない。
- `"infit"` / `"outfit"`: 回答した $n$ 項目にわたる $\sum_j r_j^2/\sum_j W_j$ と $\frac1n\sum_j r_j^2/W_j$。
  `z_infit` / `z_outfit` $=(\mathrm{MS}^{1/3}-1)(3/q)+q/3$（Wright & Masters, 1982）。

| 引数 | 説明 |
|---|---|
| `data` | 推定した項目への反応（NaN は欠測） |
| `method` | `score()` と同じ能力推定法: `"EAP"`（既定）・`"MAP"`・`"ML"`・`"WLE"` |
| `group` | 群ラベル（多母集団モデルでは必須） |
| `item_names` | `data` が配列のときの列名 |
| `statistics` | `"lz"`・`"lz_star"`・`"infit"`・`"outfit"` のいずれか（既定 `("lz", "infit", "outfit")`） |
| `covariates` | 潜在回帰の推定では必須: `data` の各行の共変量。EAP と MAP は各受験者の事前分布を使う |
| `progress` | 実行中の段階（推定、統計量）を標準エラー出力に表示し、終わると要約行を表示する（既定 `True`）。表は変わらない |

**戻り値**: 受験者 1 人 1 行の `DataFrame`（`data` が DataFrame ならインデックスを引き継ぐ）。`theta` に続けて、要求した
統計量の `lz`・`lz_star`・`infit`・`z_infit`・`outfit`・`z_outfit` と `n_items`（回答した項目数）。推定値が有限でない行
（全欠測、全項目が最低・最高カテゴリのパターンの ML）は統計量が NaN。

**例外**: 不明または空の `statistics`、多次元モデル、EAP・MAP・ML・WLE 以外の `method`（またはそのモデルで `score()` が
受け付けないもの）、`method="EAP"` での `"lz_star"` の場合に `SpecificationError`。

**例**

```python
print(res.person_fit(data).head().round(3))
print(res.person_fit(data, method="WLE", statistics=("lz_star",)).head().round(3))
```

#### `FitResult.m2`

```text
m2(data, *, group=None, item_names=None, ci=0.90, covariates=None, progress=True) -> DataFrame
```

Maydeu-Olivares & Joe (2005, 2006) による限定情報の適合度統計量 $M_2$ / $M_2^*$
（[ガイド 5 節](guide.ja.md#限定情報の適合度m2)）。$J$ 個の項目得点平均と $\binom{J}{2}$ 個の交差積から計算する
（mirt の既定 `M2(type = "M2*")` に対応。2 値項目では厳密に $M_2$）。ヤコビ行列
$\Delta_2 = \partial\pi_2/\partial\eta^\top$ は JAX 自動微分により、すべての自由な項目・潜在分布パラメタを含む
（共有パラメタは 1 回）。確認的多次元モデル（`with_factors()`）では推定時の直積格子の上で積分し、$\Delta_2$ は自由な
因子間相関ごとに 1 列を持つ（mirt 1.48.5 以前の `M2()` は潜在分布の列を入れないので、値がわずかに大きい）。多母集団モデルでは
$G$ 群の周辺を並べ（共分散はブロック対角、$\Delta_2$ の群 $g$ の行を $\sqrt{N_g/N}$ 倍する）、$df = G(J+\binom J2) - k$。
欠測があるときは各周辺をその項目に答えた回答者の平均とし、共分散は欠測が完全にランダムなときのこれらの平均の厳密な共分散を
使う。MAP 推定は MAP 推定値で計算し、自由パラメタはすべて $k$ に数える（mirt と同じ。
[ガイド 5 節](guide.ja.md#限定情報の適合度m2)）。

| 引数 | 説明 |
|---|---|
| `data` | 推定した項目への反応（通常は推定に使ったデータ）。欠測は NaN |
| `group` | 行ごとの群ラベル（多母集団モデルでは必須） |
| `item_names` | `data` が配列のときの列名 |
| `ci` | RMSEA 信頼区間の信頼水準（`(0, 1)` の開区間、既定 `0.90`） |
| `progress` | 実行中の段階を標準エラー出力に表示し、終わると要約行を表示する（既定 `True`）。結果は変わらない |
| `covariates` | 潜在回帰の推定では必須（欠測なしのデータのみ）: `data` の各行の共変量。モデルの周辺は受験者の事前分布の平均、$\Delta$ は係数も含み、$\Gamma$ は受験者それぞれの共分散の平均 |

**戻り値**: 1 行の `DataFrame`。列は `m2`, `df`（$J + \binom{J}{2} - k$）, `p`, `rmsea`,
`rmsea_<lo>`, `rmsea_<hi>`（`ci` に従う。例: `0.90` で `rmsea_5`, `rmsea_95`）, `srmsr`
（多母集団モデルでは群ごとの `srmsr_<群>` 列）, `tli`, `cfi`。`df <= 0` または $\Delta_2$ がランク落ちしているとき（1 次・2 次モーメントから局所識別できないとき）は
`FlexpyirtWarning` を出し、`m2`・`p`・RMSEA・信頼区間・`tli`・`cfi` を `NaN` とする（`df` と `srmsr` は有限のまま）。
多値モデルでは `tli` と `cfi` を `NaN` とする（独立帰無モデルは 2 値項目でのみ定義されるため）。2 値モデルで帰無モデルの $M_2$ が当てはめモデルの $M_2$
以下のときは `FlexpyirtWarning` を出し `tli`・`cfi` を `NaN` とする。

**例外**: 双因子・two-tier・`EmpiricalHistogram`・`NormalMixture` のモデル、
多母集団の `DavidianCurve` モデル、ウェイト付きの推定、不正な `ci` や群ラベル、項目数が 2 未満または群の回答者数が 2 未満、
（ある群で）誰も答えていない項目または項目のペアがあるとき `SpecificationError`。

**例**

```python
print(res.m2(data).round(4))
```

#### `FitResult.local_dependence`

```text
local_dependence(data, *, group=None, item_names=None, covariates=None)
    -> LocalDependenceResult
```

すべての項目ペアの局所依存の統計量を求める
（[ガイド 18 節](guide.ja.md#18-局所依存と次元性のレポート)）。Yen (1984) の Q3（EAP の $\hat\theta$ による残差
$x_{ij} - E(X_j \mid \hat\theta_i)$ の相関）、Q3\* $=$ Q3 $-$ Q3 の平均（Christensen, Makransky & Horton, 2017）、
推定した格子でモデルが含意する分割表と比べる Chen & Thissen (1997) の LD $X^2$ / $G^2$（$df = (K_i-1)(K_j-1)$、
$p$ 値、符号付きの Cramér の $V$）。mirt の `residuals(type = "Q3" / "LD" / "LDG2")` と同じ。欠測はペアごとに扱う。
両方に回答した人が 1 人もいないペア（`n = 0`。冊子デザインなど）の統計量は NaN で、Q3 の平均は Q3 が求まるペアでとる。

期待度数の表と EAP には、推定した格子の上の推定した潜在分布を使う。`Normal`、`EmpiricalHistogram`、
`DavidianCurve`、`NormalMixture` と、2〜3 因子のモデルでは直積格子の上の多変量正規分布（EAP はベクトル）。
多母集団モデルでは `group` が必要で、すべての統計量を群ごとに、その群の受験者・項目パラメタ・潜在分布で求める。潜在回帰の推定では
`covariates=`（`data` の各行の共変量）を渡す。EAP は各受験者の事前分布を使い、期待される表は受験者それぞれの期待される表の和。

双因子・two-tier モデル（`with_bifactor()`、`with_two_tier()`）では、期待度数表を完全な直積格子ではなく縮約した
格子の上で求める。同じ特殊因子内のペアは主因子とその特殊因子について和をとり、それ以外のペアは各項目の特殊因子を
先に積分してから主因子について和をとる。Q3 は全因子の EAP を使う。結果は、同じ格子での `bfactor()` の適合に対する
mirt の `residuals()`（直積格子を作る）と一致する。同じ特殊因子内のペアは、その因子を超える依存について検定される。

mirt の既定との違いが 2 つある。`dentype = "EH"` / `"Davidian-k"` の推定では、mirt は
`residuals(m, type = "LD", use_dentype_estimate = TRUE)` や
`residuals(m, type = "Q3", Theta = fscores(m, use_dentype_estimate = TRUE))` と呼ばないかぎり標準正規の
事前分布を使う。また、mirt の Q3 は `fscores()` 独自の格子（1 / 2 / 3 因子で各次元 121 / 61 / 31 点）で
スコアを求めるが、flexpyirt は推定した格子を使う。

| 引数 | 型 | 既定値 | 説明 |
|---|---|---|---|
| `data` | DataFrame または配列 | | 推定した項目への回答。欠測は NaN |
| `group` | 配列 | `None` | 群のラベル（多母集団モデルでは必須） |
| `item_names` | list of str | `None` | `data` が配列のときの列名 |
| `covariates` | DataFrame または配列 | `None` | 潜在回帰の fit では必須: `data` の各行の共変量 |

**戻り値**: [`LocalDependenceResult`](#localdependenceresult)

**例外**: 不正なデータや群のラベルは `SpecificationError`。

**例**

```python
dependence = res.local_dependence(data)
print(dependence.pairs.sort_values("q3", ascending=False).head().round(3))
print(dependence.q3.round(2))
print(dependence.max_q3_star)
```

#### `FitResult.bootstrap`

```text
bootstrap(data, *, n_replicates=200, key, kind="parametric", group=None, item_names=None,
          statistic=None, level=0.95, batch_size=None, weights=None, cluster=None,
          progress=True, verbose=False) -> BootstrapResult
```

推定に使ったデータと同じようにして作った `n_replicates` 組のデータで、バッチ推定によりまとめてモデルを推定し直す
（[ガイド 6 節](guide.ja.md#ブートストラップ)）。`"parametric"` は推定したモデルから `data` の群の大きさと欠測で反応を
生成し、`"nonparametric"` は各群の中で受験者を復元抽出する（Efron & Tibshirani, 1993）。各反復は推定結果のパラメタ表と
EM の設定を使い、推定値から始める。[`MHRM`](#mhrm) と [`SOMALA`](#somala) の推定結果では、各反復を同じ推定法で、`key` から
分けたキーで 1 つずつ推定し直す。その対数尤度は `statistic` があるときだけ評価する。

| 引数 | 型 | 説明 |
|---|---|---|
| `data` | DataFrame / 配列 | 推定に使ったデータ（同じ行） |
| `n_replicates` | int | 反復の数 $B\ge2$（既定 200） |
| `key` | JAX の PRNG キー | 必須。同じキーなら同じ反復 |
| `kind` | `"parametric"` / `"nonparametric"` | 反復の作り方（既定 `"parametric"`） |
| `group`, `item_names` | | `fit()` と同じ |
| `statistic` | 呼び出し可能, 任意 | `statistic(fit, data) -> float または配列`。元の推定結果とデータ、各反復（標準誤差なしの `FitResult` と反復の反応の DataFrame）で評価する |
| `level` | float | `BootstrapResult.parameters` のパーセンタイル区間の水準（既定 0.95） |
| `batch_size` | int, 任意 | GPU / TPU で 1 チャンクにまとめて推定するモデルの数 |
| `weights` | 配列, 任意 | 推定に使った標本ウェイト（ウェイト付きの推定結果では必須）。`"nonparametric"` のみ。反復はデザインベースのリスケーリング・ブートストラップ：各群（クラスタが群をまたぐときは 1 層）で $n$ 個のクラスタ（または回答者）から $n-1$ 個を復元抽出し、ウェイトに $\frac{n}{n-1}$ と選ばれた回数を掛ける（Rao, Wu & Yue, 1992） |
| `cluster` | 配列, 任意 | 各行のクラスタ（`fit()` と同じ）。回答者の代わりにクラスタを再標本化する。`"nonparametric"` のみ |
| `progress` | 実行中の段階（データの作成、推定、`statistic`）と反復の数を標準エラー出力に表示し、終わると要約行を表示する（既定 `True`）。結果は変わらない |
| `verbose` | ロガー `"flexpyirt"` に報告する（既定 `False`）。`1` は種類、まとめて推定するか、収束数、時間。`2` はさらに複製ごとの収束・反復数・対数尤度。複製の推定自体は何も報告しない。結果は変わらない |

**戻り値**: [`BootstrapResult`](#bootstrapresult)

**例外**: `SpecificationError`（不正な引数、行数の違うデータ、推定結果のものと違うウェイトやクラスタ、ウェイトやクラスタのある
`"parametric"`、双因子 / two-tier モデル）。
**警告**: 収束しなかった、または推定できなかった（あるカテゴリがまったく出ない）反復があるとき `FlexpyirtWarning`。
それらは除く。

**例**

```python
boot = res.bootstrap(data, n_replicates=20, key=jax.random.key(4))
print(boot.n_converged, boot.kind)
print(boot.parameters.head().round(3))
print(boot.interval(level=0.90).head().round(3))
```

#### `BootstrapResult`

| 属性・メソッド | 説明 |
|---|---|
| `kind` | `"parametric"` / `"nonparametric"` |
| `replicates` | 反復ごとに 1 行、自由パラメタごとに 1 列の DataFrame（`item.param`、`latent.param`。多母集団では群が先頭）。除いた反復は NaN の行 |
| `converged` | 反復ごとの bool の配列 |
| `parameters` | DataFrame: `parameter`、`estimate`、`se`（推定結果のもの）、`boot_mean`、`boot_se`（収束した反復の標準偏差）、`bias`、`lower`、`upper`（`level` のパーセンタイル区間） |
| `level` | `parameters` の区間の水準 |
| `statistics`, `observed` | 各反復（形 `(B, ...)`）と推定結果の統計量。`statistic` がなければ `None` |
| `n_replicates`, `n_converged` | 作った反復と使った反復の数 |
| `interval(level=0.95)` | DataFrame `parameter`、`lower`、`upper`: パーセンタイル区間 |
| `p_value(alternative="greater")` | 統計量が有限の反復についての $(1+\#\{T^*_b\ge T\})/(1+B)$（Davison & Hinkley, 1997）。`"less"` は $T^*_b\le T$ を数え、`"two_sided"` は小さい方の 2 倍（1 が上限） |
| `summary(*, digits=4)` | テキストの要約（Jupyter では HTML） |

#### `FitResult.free_parameter_names`

推定の順（`vcov` の行）の自由パラメタの名前: `item.param`（潜在分布は `latent.param`）。多母集団では群が先頭
（`group.item.param`）。複数の行が共有するパラメタは最初の行の名前で呼び、`wald()` と `profile_ci()` はどの行の名前も
受け付ける。

**例**

```python
print(res.free_parameter_names[:4])
```

#### `FitResult.wald`

```text
wald(hypothesis, *, rhs=None) -> DataFrame
```

$H_0: g(\boldsymbol\eta)=\mathbf c$ の Wald 検定:
$W=(g(\hat{\boldsymbol\eta})-\mathbf c)^\top(\mathbf G\mathbf V\mathbf G^\top)^{-1}(g(\hat{\boldsymbol\eta})-\mathbf c)\sim\chi^2_r$
（Wald, 1943。mirt の `wald()`）。`hypothesis` はマッピング `{名前: 係数}`（1 つの線形結合）、そのリスト（行をまとめて検定）、
`free_parameter_names` の順の `(r, n_free)` 行列 $\mathbf L$、または名前から JAX のスカラーへのマッピングを受け取る
呼び出し可能 `g(params)`（非線形。$\mathbf G$ は自動微分、デルタ法）。`rhs` は $\mathbf c$（既定 0）。戻り値は 1 行の
`W`、`df`、`p`。`vcov` がない、未知の名前、形の正しくない仮説、一次従属な行、有限でない値では `SpecificationError`。

**例**

```python
print(res.wald({"q1.a": 1, "q2.a": -1}))
print(res.wald([{"q1.a": 1, "q2.a": -1}, {"q1.a": 1, "q3.a": -1}]))
print(res.wald(lambda p: p["q1.a"] / p["q2.a"], rhs=1.0))
```

#### `FitResult.profile_ci`

```text
profile_ci(data, *, params=None, level=0.95, group=None, item_names=None, weights=None,
           cluster=None) -> DataFrame
```

プロファイル尤度による信頼区間 $\{v: 2[\ell(\hat{\boldsymbol\eta})-\ell_p(v)]\le\chi^2_{1,\text{level}}\}$（事前分布があれば
対数事後。Venzon & Moolgavkar, 1988。mirt の `PLCI.mirt`）。各端点は推定値から離れて最初に切断点を越える点で、パラメタを
固定した推定し直し（EM の許容誤差 1e-9）と Brent 法で求める。パラメタの境界に達する端点は境界
（`lower_at_bound` / `upper_at_bound`）。パラメタを固定した推定し直しが最大値をはっきり上回るとき（ほかの局所最大か、
極端な値での数値の問題）、その端点は `ConvergenceWarning` とともに NaN。わずかな超過（境界上の最大値の手前で EM が
止まった）なら最大値を移して探索し直す。`data` は推定に使ったデータ。`params` の既定はすべての自由パラメタ。戻り値は
`parameter`、`estimate`、`lower`、`upper`、`lower_at_bound`、`upper_at_bound`。`EmpiricalHistogram` では使えない。
標本ウェイトのある推定結果では同じ `weights=`（と `cluster=`）を渡す。ウェイト付きの対数擬似尤度をプロファイルし、
閾値に各パラメタのデザイン効果 $\delta_k=[\mathbf H_w^{-1}\mathbf B_w\mathbf H_w^{-1}]_{kk}/[\mathbf H_w^{-1}]_{kk}$
（`se="sandwich"` の分散をウェイト付き情報量の逆で割ったもの。Rao & Scott, 1984）を掛ける。$\delta_k$ は
`design_effect` の列で返す。

**例**

```python
print(res.profile_ci(data, params=["q1.a", "q1.d"]).round(3))
```

#### `FitResult.lagrange`

```text
lagrange(data, free, *, group=None, item_names=None, p_adjust="none", weights=None,
         cluster=None) -> DataFrame
```

制約を外すことの Lagrange 乗数（スコア）検定（Rao, 1948; Glas, 1998。mirt の `lagrange()`）。`free` は検定の並び:
パラメタの名前（`item.param`、`latent.param`。多母集団では群が先頭の `group.item.param`）か、まとめて解放する名前の
リスト。固定のパラメタは自由にし、ほかと値を共有するパラメタ（群間や項目間の等値）には自分だけの値を与える。制約した
モデルの推定値で、解放したモデルのスコア $\mathbf s$ と観測（Oakes）情報量 $\mathbf I$ により
$LM=\mathbf s^\top\mathbf I^{-1}\mathbf s\sim\chi^2_{df}$（$df$ は解放した数。事前分布があれば対数事後）。`data` は推定に使った
データ。`p_adjust` は検定についての `"none"`、`"holm"`、`"BH"`。戻り値は検定ごとに 1 行: `parameters`、`X2`、`df`、`p`、
`p_adjusted`（解放したモデルが識別できなければ `X2` は NaN）。未知の名前、すでに単独で自由なパラメタ、同じパラメタを
2 回挙げた検定、推定に使ったものでないデータ・ウェイト・クラスタ、`EmpiricalHistogram` の潜在分布では
`SpecificationError`。標本ウェイトのある推定結果では同じ `weights=`（と `cluster=`）を渡す。統計量は一般化スコア統計量
$\mathbf s^\top\mathbf I^{-1}\mathbf C^\top(\mathbf C\mathbf V\mathbf C^\top)^{-1}\mathbf C\mathbf I^{-1}\mathbf s$
（$\mathbf V$ はデザインベース（`se="sandwich"`）の共分散、$\mathbf C$ は解放した制約。Boos, 1992; Rao, Scott &
Skinner, 1998）。

**例**

```python
print(res_mg.lagrange(data_mg, ["focal.q1.d", "focal.q3.d"], group=group, p_adjust="holm"))
print(res_mg.lagrange(data_mg, [["focal.q3.a", "focal.q3.d"]], group=group))
```

#### `FitResult.jsi`

```text
jsi(data, *, item_names=None, method="refit", newton_steps=1, tol=1e-8, max_iter=100,
    covariates=None, progress=True) -> JSIResult
```

単一群・1 次元・`Normal` 潜在分布で項目が 3 つ以上のモデルについて、Edwards, Houts & Cai (2018) のジャックナイフ
傾き指標を求める（[ガイド 18 節](guide.ja.md#18-局所依存と次元性のレポート)）。各項目 $j$ について項目 $j$ を除いて
モデルを推定し直し（その反応を欠測として扱うので、潜在分布・制約・事前分布は指定どおり残る）、他のすべての項目
$i$ について

$$\mathrm{JSI}_{ji} = \frac{\hat a_i - \hat a_i^{(-j)}}{\mathrm{SE}(\hat a_i^{(-j)})}$$

を求める。自由な傾きを持たない項目は NaN。`data` は推定に使ったデータ。

| 引数 | 意味 |
|---|---|
| `method` | `"refit"`（既定）: 全項目モデルの推定値から、最大のステップが `tol` 未満になるまで Newton–Raphson で推定し直し、SE も推定し直したモデルから求める。mirt の `residuals(type = "JSI")` と同じ。`"newton"`: Newton 法を `newton_steps` ステップだけ行う（Taylor 近似）。`"one_step"`: 全項目モデルの共分散行列で 1 ステップ進め、分母にも全項目モデルの SE を使う。全体で E ステップ $J$ 回分ほど |
| `newton_steps` | `"newton"` のステップ数 |
| `tol`, `max_iter` | `"refit"` の収束条件 |
| `covariates` | 潜在回帰の推定では必須: `data` の各行の共変量。再推定も回帰を保つ |
| `progress` | 除く項目を標準エラー出力に表示し、終わると要約行を表示する（既定 `True`）。結果は変わらない |

近似は 15 項目程度から推定し直した値と 0.02 程度で一致する。10 項目未満では 1 項目を除いたときの推定値の変化が
大きすぎるので、警告（`FlexpyirtWarning`）を出す。

**戻り値**: [`JSIResult`](#jsiresult)

JSI は単一群・1 次元のモデルについてのみ定義されている。多次元・多母集団への拡張は研究されておらず、参照となる実装も
ないので、ほかのモデルには使えない。

**例外**: 多母集団・多次元（双因子・two-tier を含む）・`Normal` 以外の潜在分布のモデル、項目が 3 つ未満、不正な指定、`se="oakes"` / `se="hessian"` 以外の推定結果での `"one_step"` は
`SpecificationError`。

**警告**: 推定し直しが収束しなければ `ConvergenceWarning`。

**例**

```python
jackknife = res.jsi(data)
print(jackknife.matrix.round(2))
print(jackknife.pairs.head().round(2))
```

#### `FitResult.dif`

```text
dif(data=None, *, group=None, items, params=None, scheme="add", test="likelihood_ratio",
    p_adjust="holm", item_names=None, progress=True) -> DataFrame
```

多母集団モデルの群間の尤度比検定または Wald 検定による DIF（[ガイド 9 節](guide.ja.md#特異項目機能dif)）。mirt の
`DIF()` に相当。`test="likelihood_ratio"` では、項目ごとに、その項目の `params` を群間で等値にして（`scheme="add"`）
または群ごとに自由にして（`scheme="drop"`）モデルを推定し直し（同じ `BAEM` 設定と求積、この推定値から開始）、
$X^2 = 2(\ell_{\text{free}} - \ell_{\text{constrained}})$、$df = |k_{\text{base}} - k_{\text{new}}|$ を求める。
`test="wald"`（`scheme="add"` のみ）では推定し直さず、項目のパラメタの群間の差 $\mathbf L\boldsymbol\eta$ をこの推定の
`vcov` で検定する: $W=(\mathbf L\boldsymbol\eta)^\top(\mathbf L\mathbf V\mathbf L^\top)^{-1}\mathbf L\boldsymbol\eta$、
$df$ = $\mathbf L$ の行数（mirt の `DIF(Wald = TRUE)`）。

| 引数 | 説明 |
|---|---|
| `data`, `group` | この結果を推定したときの反応と群ラベル（尤度比検定で必要） |
| `items` | 検定する項目（尤度比検定では項目ごとに 1 回推定し直す） |
| `params` | 検定する内部パラメタ（既定: 各項目の全パラメタ） |
| `scheme` | `"add"`（制約する。推定済みモデルが基準）または `"drop"`（自由にする） |
| `test` | `"likelihood_ratio"`（既定）または `"wald"`（`fit(..., se=...)` が必要。flexpyirt の自然なパラメタで検定するので、3PL/4PL の `g` / `u` は mirt のロジット尺度の検定と異なる） |
| `p_adjust` | `adj_p` の補正。`"holm"`（既定、mirt と同じ）、`"BH"`（Benjamini–Hochberg）、`"none"` |
| `item_names` | `data` が配列のときの列名 |
| `progress` | どの再推定を実行中かを標準エラー出力に表示する（尤度比検定。既定 `True`） |

**戻り値**: `DataFrame`。尤度比: `item`, `converged`, `aic`, `sabic`, `hq`, `bic`（項目を自由にしたモデル − 制約した
モデル。負なら DIF を支持）, `x2`, `df`, `p`, `adj_p`。Wald: `item`, `x2`（統計量 $W$）, `df`, `p`, `adj_p`。

**例外**: 単一群のモデル、事前分布つきの MAP 推定、未知の項目やパラメタ、検定するものがない項目（`"add"` で
すでに等値、`"drop"` ですでに自由）、`vcov` のない推定や `scheme="drop"` での Wald 検定、`data` / `group` のない
尤度比検定では `SpecificationError`。推定し直すモデルが識別できない（例: 唯一のアンカーを自由にする）と
`IdentificationError`。

全項目をアンカーの純化つきでスクリーニングするには [`dif_screen`](#dif_screen)、効果量は
[`dif_effect_sizes`](#dif_effect_sizes)。

**例**

```python
print(res_mg.dif(data_mg, group=group, items=["q1", "q3"], scheme="drop").round(3))

res_partial = fp.fit(mg_spec.equal_across_groups(items=items[3:]), data_mg, group=group)
print(res_partial.dif(items=["q1", "q3"], test="wald").round(3))
```

#### `FitResult.to_json`

```text
to_json(path=None, *, indent=2) -> str
```

推定結果を厳格な RFC 8259 JSON 文字列に直列化し、`path`（`str` または `os.PathLike`）が指定されたときは
UTF-8 ファイルにも書き出す。`pickle` を使わないバージョン付き JSON 形式で、最上位に
`"format": "flexpyirt.FitResult"`、`"schema_version": 22`（version 1–21 のファイルも読める）、`"flexpyirt_version"` を記録する。多次元の結果は因子構造を、項目デザインのある結果はデザインも保存する。有限な
float64 値は `repr` 厳密な JSON 数値として、非有限値（`NaN`, `+inf`, `-inf`）は浮動小数点型フィールドに
`"NaN"`, `"Infinity"`, `"-Infinity"` として明示的に符号化するため、すべての属性がビット単位で正確に往復する。

| 引数 | 型 | 説明 |
|---|---|---|
| `path` | `str` / `os.PathLike`（任意） | UTF-8 JSON を書き出すファイルパス（省略可） |
| `indent` | `int` / `None` | `json.dumps` に渡すインデント幅（既定 `2`、`None` で整形なしのコンパクト出力） |

**戻り値**: `str`（直列化された JSON 文字列）。

**例外**: `indent` が不正、または未登録のモデル・事前分布型が含まれる場合に `SpecificationError`（ユーザー定義の項目モデルは先に [`register_item_model`](#flexpyirtitemsregister_item_model) で登録する）。

**例**

```python
import tempfile
from pathlib import Path

path = Path(tempfile.mkdtemp()) / "fit.json"
text = res.to_json(path)
print(text[:80])
print(path.read_text(encoding="utf-8") == text)
```

#### `FitResult.from_json`

```text
FitResult.from_json(source) -> FitResult
```

ファイルパス（`str` または `os.PathLike`）または JSON 文字列から再推定なしで `FitResult` を復元する。項目モデル・
潜在分布・事前分布・求積格子・推定設定は明示的な名前レジストリで復元する（`eval` や `pickle` は一切使わない）。
復元した結果はすべての属性・`items`・`latent`・`summary()`・`_repr_html_()`・`aic`/`bic`・`score()` で完全に
同一の結果を返す。使う時点で JAX が動いている精度で計算する。推定の精度は `dtype` に残る。

| 引数 | 型 | 説明 |
|---|---|---|
| `source` | `str` / `os.PathLike` | `to_json()` で書き出した JSON ファイルパス、または JSON 文字列 |

**戻り値**: `FitResult`

**例外**: 不正・非厳格な JSON（生の `NaN`/`Infinity`
リテラルなど）、未知の `format` タグ・スキーマ版・登録名（このセッションで登録していないユーザー定義の項目モデルを含む）、
または内部整合性違反なら `SpecificationError`。存在しない
ファイルパスなら `FileNotFoundError`。

**例**

```python
loaded = fp.FitResult.from_json(res.to_json())
print(loaded.loglik == res.loglik)
print(loaded.score(data).equals(res.score(data)))
```

---

### `enable_compilation_cache`

```text
enable_compilation_cache(path=None, *, min_compile_time=0.0) -> pathlib.Path
```

このプロセスで JAX の永続コンパイルキャッシュを有効にする（明示的に呼んだときだけ。flexpyirt の import は JAX の
設定を変えない）。コンパイルした推定のプログラムを `path` に書き、あとのプロセスが同じ `path` でこの関数を呼んで
同じ形のモデル（項目の種類、項目数・群の数・求積点の数、パディング後の反応パターン数）を推定すると、コンパイルせずに
読み込む。結果は同じである。プロセス全体の JAX の設定 `jax_compilation_cache_dir` と
`jax_persistent_cache_min_compile_time_secs` を変えるので、最初の推定の前に 1 回呼ぶ。キャッシュのディレクトリに書き込める人は
このプロセスに任意のコードを実行させられるので、信頼できない人と共有しないこと。

| 引数 | 型 | 説明 |
|---|---|---|
| `path` | `str` / `os.PathLike` / `None` | キャッシュのディレクトリ（なければ作る）。既定は OS のユーザーキャッシュのディレクトリの下の `flexpyirt/jax`（Linux は `$XDG_CACHE_HOME` か `~/.cache`、macOS は `~/Library/Caches`、Windows は `%LOCALAPPDATA%`） |
| `min_compile_time` | `float` | コンパイルにこの秒数以上かかったプログラムだけを書く（既定 `0.0`。JAX 自身の既定の 1 秒では flexpyirt のプログラムの多くが書かれない） |

**戻り値**: `pathlib.Path`。使っているキャッシュのディレクトリ。

**例外**: `min_compile_time` が負なら `SpecificationError`。

---

## モデル

### `Model`

モデルの指定を表す変更不可能なオブジェクト。メソッドはすべて新しい `Model` を返す。

#### `Model.uniform`

```text
Model.uniform(item_model, *, items) -> Model
```

`items`（項目名の列）のすべてに同じ項目モデルを使う。例: `Model.uniform(TwoPL(), items=df.columns)`。

**例**

```python
print(fp.Model.uniform(fp.TwoPL(), items=data.columns).item_names)
```

#### `Model.from_items`

```text
Model.from_items(items) -> Model
```

`{項目名: 項目モデル}` の辞書から作る（順序は辞書の順）。項目ごとに違うモデルを混ぜられる。

**例**

```python
mixed = fp.Model.from_items({"x1": fp.TwoPL(), "x2": fp.Rasch(), "s1": fp.GRM(n_categories=4)})
print(mixed.item_names)
```

#### `Model.fix`

```text
model.fix(*, item, **values) -> Model
```

項目 `item` のパラメタを内部パラメタ（傾き・切片形式）の値で固定する。多母集団では全群で固定。
例: `model.fix(item="q01", a=1.2, d=0.3)`。存在しない項目・パラメタは `SpecificationError`。

**例**

```python
res_fixed = fp.fit(spec.fix(item="q1", a=1.0, d=-1.5), data, se=None)
print(res_fixed.items[["item", "a", "d"]].head(3))
print(res_fixed.n_params)
```

#### `Model.fix_from`

```text
model.fix_from(bank, *, items=None, parameterization="slope_intercept") -> Model
```

項目バンクの値で項目パラメタを固定する（FIPC）。潜在分布を推定するには `.with_latent(Normal.free())` を併用する。併用しないと `fit()` は
[`FixedLatentWarning`](#fixedlatentwarning) を出す。
バンクは 1 項目につき 1 行。固定する項目に複数の行があると（多母集団の推定結果の `items` 表など。1 つの群の行だけを
渡す）`SpecificationError` を出す。

| 引数 | 説明 |
|---|---|
| `bank` | `item` 列と、パラメタの列を持つ DataFrame。`"slope_intercept"` なら `a`, `d`（GRM/GPCM/PCM は `d1`, `d2`, …）、`"irt"` なら `a`, `b`（GRM/GPCM/PCM は `b1`, …）。Rasch・PCM 項目は `a` 列がなくてよい。漸近線 `g`（3PL/4PL）・`u`（4PL）はどちらのパラメタ化でもそのまま渡す（3PL 項目では `u` 列を省略できる） |
| `items` | 固定する項目（名前のリストか `str -> bool` の関数）。既定はバンクにあってモデルにもある項目すべて |
| `parameterization` | `"slope_intercept"` または `"irt"`（$d = -ab$、GPCM/PCM は $d_k = -a\sum_{c=1}^{k} b_c$ に変換） |

**例**

```python
fipc = spec.fix_from(bank, items=items[:5]).with_latent(fp.Normal.free())
res_fipc = fp.fit(fipc, data)
print(res_fipc.latent.round(3))

bank_irt = pd.DataFrame({"item": items, "a": bank["a"], "b": -bank["d"] / bank["a"]})
print(spec.fix_from(bank_irt, parameterization="irt").parameter_table(data).head())
```

#### `Model.with_factors`

```text
model.with_factors(factors, *, correlated=True) -> Model
```

2〜9 因子の確認的因子負荷パターンを宣言する（[ガイド 14 節](guide.ja.md#14-確認的多次元モデル)）。
2〜3 因子は直積格子、4〜6 因子は `Quadrature.qmc()`（6 因子は 16,384 点以上）、9 因子までは `Quadrature.adaptive_qmc()` を使う。
`factors` は因子名（順序つき、2〜9 因子）から各因子に負荷する項目（項目名の列または `str -> bool` 関数）への
辞書。交差負荷を許し、各因子は 1 項目以上を持ち、すべてのモデル項目が 1 因子以上に負荷する必要がある。負荷しない因子の
傾きは `0` に固定され、項目パラメタ名は `a1`…`aD`, `d`（または `d1`…）になる。潜在分布は多変量正規分布（平均 `0` 固定、
分散 `1` 固定。全項目が `Rasch` / `PCM` の場合は分散も自由）で、`correlated=True` のとき既定で因子間相関を自由推定
（mirt の `COV = F1*F2` 相当）、`correlated=False` で `0` に固定する。`with_groups()`（順序は問わない）と
組み合わせると、各群の `Normal` がすべての因子に適用される（[ガイド 14 節](guide.ja.md#14-確認的多次元モデル)）。多次元モデルでの
`with_latent()` と `EmpiricalHistogram` は未対応（`SpecificationError`）。

**例**

```python
two_factor = spec.with_factors({"verbal": items[:5], "math": items[5:]})
res_2d = fp.fit(two_factor, data_2d)
print(res_2d.items[["item", "a1", "a2", "d"]].round(3))
print(res_2d.latent.round(3))
print(res_2d.score(data_2d).head().round(3))
```

#### `Model.with_bifactor`

```text
model.with_bifactor(*, specific, general="general") -> Model
```

双因子モデルを宣言する（[ガイド 14 節](guide.ja.md#双因子モデル)）。全項目が負荷する一般因子（名前は `general`）と、
`specific`（因子名から項目への辞書、順序つき）の特殊因子からなる。各項目が負荷する特殊因子は高々 1 つで、どこにも
挙げない項目は一般因子のみに負荷し、各特殊因子は 2 項目以上が必要。項目パラメタは `a1`（一般因子）、`a2`…`aD`
（特殊因子。他の特殊因子への傾きは `0` に固定）、`d`（または `d1`…）で、mirt の `bfactor()` と一致する。因子は直交し、
潜在パラメタの行は `mean_1`…`mean_D`（`0` 固定）と `var_1`…`var_D`（`1` 固定）。E ステップは Gibbons–Hedeker の
次元縮約（特殊因子ごとに 2 次元格子 1 つ。既定は $[-6, 6]$ 上の 31 点）。群、`with_latent()`、`with_factors()` との
併用、Rasch / PCM 項目、編集したテーブルでの潜在パラメタの自由推定は `SpecificationError`。スコアリングは `"EAP"` のみ。

**例**

```python
bifactor_items = [f"b{j}" for j in range(1, 10)]
bifactor = fp.Model.uniform(fp.TwoPL(), items=bifactor_items).with_bifactor(
    specific={"s1": bifactor_items[:3], "s2": bifactor_items[3:6], "s3": bifactor_items[6:]}
)
bifactor_bank = pd.DataFrame(
    {
        "item": bifactor_items,
        "a1": [1.4, 1.2, 1.5, 1.1, 1.3, 1.6, 1.0, 1.2, 1.4],
        "a2": [0.9, 1.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "a3": [0.0, 0.0, 0.0, 1.1, 0.7, 0.9, 0.0, 0.0, 0.0],
        "a4": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 1.0, 0.9],
        "d": np.linspace(-1.0, 1.0, 9),
    }
)
data_bf = fp.simulate_responses(
    bifactor, parameters=bifactor_bank, n_obs=1500, key=jax.random.key(6)
).responses
res_bf = fp.fit(
    bifactor,
    data_bf,
    method=fp.BAEM(squarem=True),
    quadrature=fp.Quadrature.equispaced(21),
    se=None,
)
print(res_bf.items[["item", "a1", "a2", "a3", "a4", "d"]].round(3))
print(res_bf.score(data_bf.iloc[:3]).round(3))
```

#### `Model.with_two_tier`

```text
model.with_two_tier(*, primary, specific, correlated=True) -> Model
```

two-tier モデルを宣言する（[ガイド 14 節](guide.ja.md#two-tier-モデル)）。`primary` の主因子と `specific` の特殊因子
（どちらも因子名から項目への辞書、順序つき。主因子は 1〜2 個）からなる。各項目は主因子の少なくとも 1 つに負荷し、
特殊因子には高々 1 つに負荷する。各特殊因子は 2 項目以上が必要。項目パラメタは `a1`…`aP`（主因子）、`a(P+1)`…`aD`
（特殊因子。負荷しない因子への傾きは `0` に固定）、`d`（または `d1`…）で、mirt の `bfactor(data, model, model2 = )` と
一致する。潜在パラメタの行は `mean_1`…`mean_D`（`0` 固定）、`var_1`…`var_D`（`1` 固定）と、主因子が 2 つのときの
`cor_12`（`correlated=True` なら自由）。特殊因子は他のすべての因子と直交する。E ステップは、主因子の直積格子と
特殊因子 1 つずつについて積分する（既定は、主因子 2 つで $[-6, 6]$ 上の次元あたり 15 点、1 つで 31 点）。主因子が
3 つ以上、主因子に負荷しない項目、群、`with_latent()`、`with_factors()` / `with_bifactor()` との併用、Rasch / PCM 項目、
編集したテーブルでの潜在平均・分散の自由推定は `SpecificationError`。スコアリングは `"EAP"` のみ。

**例**

```python
two_tier = spec.with_two_tier(
    primary={"verbal": items[:6], "math": items[4:]},
    specific={"passage_1": items[:2], "passage_2": items[8:]},
)
print(two_tier.factor_names, two_tier.n_factors, two_tier.quadrature_dimension)
```

#### `Model.with_latent`

```text
model.with_latent(dist) -> Model
```

単一群モデルの潜在分布を `Normal`・`EmpiricalHistogram`・`DavidianCurve`・`NormalMixture`（1 次元モデルのみ）で指定する。多母集団モデルでは使えない（`with_groups()` で指定する）。

**例**

```python
res_free = fp.fit(spec.fix_from(bank).with_latent(fp.Normal.free()), data)
print(res_free.latent.round(3))
```

#### `Model.with_latent_regression`

```text
model.with_latent_regression(covariates) -> Model
```

潜在特性を受験者の共変量に回帰させる: $\theta_i\sim N(\mu+\mathbf x_i^\top\boldsymbol\beta,\sigma^2)$
（Mislevy, 1985。mirt の `covdata =` / `formula =`）。`covariates` は共変量名を順に並べたもの。共変量ごとに
パラメタ表に自由な行 `beta_<名前>` が、`FitResult.latent` に列が加わる。潜在分布の `mean`（切片）と `var`
（残差分散）は既定のまま。値は `fit(..., covariates=)` と `FitResult.score(..., covariates=)` に渡す。与えたまま
使う（中心化も式の展開もしない）。すべての群が `Normal` の潜在分布で、格子が直積の、1 次元モデルと確認的な 2〜3 因子の
モデルのみ（[ガイド 8 節](guide.ja.md#潜在回帰背景変数)）。因子があると共変量ごとに因子 `m` の行 `beta_<名前>_<m>` が加わり、
`mean_m`・`var_m`・`cor_ij` が切片と残差の共分散になる。ある因子から共変量を外すには、その行を 0 に固定する。
`with_groups()` と組み合わせると、各群の `mean` と `var` がその群の切片と残差分散（群の `Normal` で決まる）になり、
`beta_<名前>` の行はどの群でも同じ `free_id` を持つので係数は共有される。群ごとの係数にするには、パラメタ表でその群の
`beta_<名前>` 行に別の `free_id`（または `-1`）を入れる。推算値の分析の統合は
[`pool_plausible_values`](#pool_plausible_values)。

**例外**: `SpecificationError`（共変量がない・重複している、多次元、`Normal` 以外の潜在分布）。定数の共変量や、
自由な切片と係数が共線のとき（たとえば群の平均が自由なのに、どの群の中でも定数の共変量）は `fit()` が
`IdentificationError` を出す。

**例**

```python
rng = np.random.default_rng(0)
covariates = pd.DataFrame({"ses": rng.normal(size=1000), "girl": rng.integers(0, 2, 1000)})
regression = spec.with_latent_regression(["ses", "girl"])
data_lr = fp.simulate_responses(
    spec,
    parameters=bank,
    theta=0.5 * covariates["ses"] + 0.2 * covariates["girl"] + rng.normal(size=1000),
    key=jax.random.key(7),
).responses
res_lr = fp.fit(regression, data_lr, covariates=covariates)
print(res_lr.latent.round(3))
print(res_lr.score(data_lr, covariates=covariates).head().round(3))
```

#### `Model.with_item_design`

```text
model.with_item_design(design, *, param=None) -> Model
```

`design` にある項目パラメタを $\mathbf q^\top\boldsymbol\beta$ で表す（LLTM: Fischer, 1973。2PL の形: Embretson, 1999。
LPCM: Fischer & Ponocny, 1994）。`design` は特徴を列とする DataFrame（有限。切片には 1 の列を加える）。索引が項目なら
どの行もパラメタ `param`（既定は `"d"`: Rasch / 2PL / 3PL / 4PL の切片。`"a"` なら 2PL の傾き）。2 段の
`(item, param)` の索引なら行ごとにパラメタを名指す（PCM / GPCM / GRM 項目の `d1`、`d2` や、`a` と `d` の両方など。
このとき `param` は省略する）。`design` にないパラメタは自分の値を持つ。係数は
`FitResult.item_design`（`feature`、`estimate`、`se`）に返り、構造化したパラメタは `parameters` に派生値（`free` は偽）として
デルタ法の SE つきで現れ、`vcov` はほかの自由パラメタだけを含む。多母集団では係数は群に共通なので、構造化したパラメタは群の間で等しく、
群の尺度をつなぐ。多因子・bifactor・two-tier のモデルにも使える。`fit()` はそのままの EM と SQUAREM、
すべての `se`（`weights=` と `cluster=` ではデザインに基づくサンドイッチ）、`n_starts` に対応し、`to_json()` はデザインとその係数を保存する。
**例外**: `SpecificationError`（未知の項目、パラメタがない、同じ行が 2 度、潜在回帰との併用）。`fit()` では `IdentificationError`（列について最大階数で
ないデザイン、固定・共有・群で異なる・事前分布つきの構造化パラメタ）。

**例**

```python
design = pd.DataFrame(
    {"intercept": 1.0, "steps": np.arange(10.0), "negation": [0.0, 1.0] * 5}, index=items
)
lltm = fp.Model.uniform(fp.Rasch(), items=items).with_item_design(design)
res_lltm = fp.fit(lltm, data)
print(res_lltm.item_design.round(3))
```

#### `Model.with_copula`

```text
model.with_copula(*, testlets, copula=None) -> Model
```

テストレット内の残差依存を加える（[ガイド 22 節](guide.ja.md#テストレットのコピュラ)）。$\theta$ を与えたときのテストレットの
項目の同時分布を、累積カテゴリ確率のコピュラにする（Braeken, Tuerlinckx & De Boeck, 2007）。項目反応関数は変わらない。
テストレットごとに、パラメタ表の潜在分布の行（`item` が `__latent__`）に `delta_<testlet>` が加わり、推定値は
`FitResult.copulas` に入る。`with_groups()` と組み合わせると群ごとに行ができる。同じ `free_id` を与えると、群やテストレットの間で
依存が等しくなる。

| 引数 | 型 | 説明 |
|---|---|---|
| `testlets` | マッピング | テストレット名 → 項目（項目名の iterable または `str -> bool` の関数）。それぞれ 2 項目以上で、項目が属するテストレットは 1 つまで。すべてのテストレットを 1 回の呼び出しで宣言する |
| `copula` | [コピュラ](#テストレットのコピュラ) / マッピング、省略可 | 全テストレットに共通のコピュラ族、またはすべてのテストレット名を挙げたマッピング。既定は `Frank()` |

すべての潜在分布、多母集団、`equal_across_items()`、多次元モデルと組み合わせられる。双因子・two-tier モデルでは、
1 つのテストレットの項目が負荷する特殊因子は合わせて 1 つまで。テストレットのある多次元モデルでは、`item_fit()`・`m2()`・
`local_dependence()` は `SpecificationError`。`project()` と、`data` を渡した `dif_effect_sizes()` も同じ。推定には Bock–Aitkin EM（`BAEM`）を使う。`MHRM` と `SOMALA` は
テストレットのコピュラに対応しておらず、`fit()` が `SpecificationError` を出す。

**例外**: `SpecificationError`（2 回目の呼び出し、未知または重複した項目、2 項目未満、2 つのテストレットに属する項目、
1 つのテストレットの同時反応が 4096 を超える、3 カテゴリ以上の `Nominal` 項目、2 つの特殊因子にまたがるテストレット、
潜在回帰・項目デザイン・探索的モデルとの併用）。1 つのテストレットに全項目を入れると `IdentificationError`。

**例**

```python
from flexpyirt.copulas import BoundaryMixture, Frank

testlets = {"passage_1": items[:3], "passage_2": items[6:8]}
testlet_spec = spec.with_copula(testlets=testlets, copula=Frank())
data_testlet = fp.simulate_responses(
    testlet_spec,
    parameters=bank,
    dependence={"passage_1": 4.0, "passage_2": 2.0},
    n_obs=1000,
    key=jax.random.key(20),
).responses
res_testlet = fp.fit(testlet_spec, data_testlet)
print(res_testlet.copulas.round(3))

mixed_families = spec.with_copula(
    testlets=testlets, copula={"passage_1": Frank(), "passage_2": BoundaryMixture()}
)
print(mixed_families.copulas)
```

#### `Model.with_groups`

```text
model.with_groups(groups=None, /, **latents) -> Model
```

多母集団モデルにする。キーワード引数の順で群を定義し、**最初の群が参照群**。2 群以上が必要。
例: `model.with_groups(ref=Normal.standard(), focal=Normal.free())`。群は位置引数のマッピング 1 つでも渡せる
（挿入順。キーは `str` に変換し、`1` と `"1"` のように同じ文字列になるキーがあれば `SpecificationError`）。群が多いときや識別子でないラベルに使う:
`model.with_groups({"ref": Normal.standard()} | {s: Normal.free() for s in schools})`。マッピングと
キーワードの両方を渡すと `SpecificationError`。全群が同じ潜在分布の族（`Normal`・`EmpiricalHistogram`・同じ `degree` の
`DavidianCurve`・同じ `n_components` の `NormalMixture`）を使う。
群が 2 つ以上のとき E-step は各群のパターンのブロック上で回るので、計算量は受験者数 × 群数ではなく受験者数に比例する。

**例**

```python
two_groups = spec.with_groups(ref=fp.Normal.standard(), focal=fp.Normal.free())
print(two_groups.is_multigroup, two_groups.resolved_groups())
res_groups = fp.fit(two_groups.equal_across_groups(items=None), data_mg, group=group)
print(res_groups.latent.round(3))

schools = ["school_1", "school_2", "school_3"]
many_groups = spec.with_groups(
    {"reference": fp.Normal.standard()} | {s: fp.Normal.free() for s in schools}
)
```

#### `Model.equal_across_groups`

```text
model.equal_across_groups(*, items, params=None) -> Model
```

`items` のパラメタを群間で等しくする（アンカー項目）。`params` を省略すると全パラメタ、
`params=["a"]` のように指定するとそのパラメタだけ。`items` は名前のリストか `str -> bool` の関数、
`None` なら全項目。何度でも重ねて呼べる。

**例**

```python
anchored = mg_spec.equal_across_groups(items=items[5:])
slopes_equal = mg_spec.equal_across_groups(items=None, params=["a"])
res_anchored = fp.fit(anchored, data_mg, group=group, se=None)
print(res_anchored.latent.round(3))
```

#### `Model.equal_across_items`

```text
model.equal_across_items(*, items, params) -> Model
```

`params`（例: `["a"]`, `["a1"]`, `["d"]`, `["d1", "d2"]`）の各パラメタを、選んだ `items`（2 項目以上）で共通の
1 つのパラメタにする（mirt の `CONSTRAIN` と同じく群ごと）。`equal_across_groups` と組み合わせると群間でも共有され、
重なる等値制約はまとめられる。固定パラメタには影響しない。共有パラメタの既定の初期値は各項目の初期値の平均。
編集した表で該当行に同じ `free_id` を与えるのと同じ。

**例**

```python
common_slope = spec.equal_across_items(items=items, params=["a"])
res_common = fp.fit(common_slope, data, se=None)
print(res_common.items[["item", "a", "d"]].round(3).head(3))
print(res_common.n_params)
```

#### `Model.prior`

```text
model.prior(*, param, dist, items=None) -> Model
```

選択した項目の内部パラメタ `param` に事前分布 `dist`（`NormalPrior`, `LogNormalPrior`, `BetaPrior`, `LogitNormalPrior`）を全群共通で付ける
（MAP 推定、[ガイド 11 節](guide.ja.md#11-事前分布と-map-推定)）。事前分布はヤコビアンなしの自然尺度で評価される。
固定パラメタの事前分布は無視され、群間で共有されるパラメタ（同じ `free_id`）は 1 回だけ数えられる。潜在分布パラメタ
（`"mean"`, `"var"`, `"phi_*"`, `"rmean_*"`, `"rvar_*"`, `"logit_*"` など）への指定は `SpecificationError`。群の平均と分散には
[`Model.latent_prior`](#modellatent_prior) を使う。

| 引数 | 説明 |
|---|---|
| `param` | 内部項目パラメタ名（`"a"`, `"d"`, `"g"`, `"u"`, `"d1"`, …） |
| `dist` | `NormalPrior`, `LogNormalPrior`, `BetaPrior`, `LogitNormalPrior` のいずれか |
| `items` | 項目名のリスト、`str -> bool` の関数、または全項目を表す `None` |

**例**

```python
with_priors = spec.prior(param="a", dist=fp.LogNormalPrior(0.0, 0.5)).prior(
    param="d", dist=fp.NormalPrior(0.0, 2.0), items=["q1", "q10"]
)
print(with_priors.parameter_table(data)[["item", "param", "prior"]].head(4))
```

#### `Model.latent_prior`

```text
model.latent_prior(*, mean=None, covariance=None, groups=None) -> Model
```

群の潜在分布の平均と分散に、互いに独立な事前分布を付ける（MAP 推定、[ガイド 11 節](guide.ja.md#11-事前分布と-map-推定)）:
$\mu_g \sim N(m, s^2)$、$\sigma_g^2 \sim \mathcal{IW}(\nu_0, \Lambda_0)$。`mean` と `covariance` の少なくとも一方が要る。推定しない
パラメタの事前分布は無視される。群が共有するパラメタ（パラメタ表の同じ `free_id`）には、どの群にも同じ事前分布が要り、
1 回だけ数えられる。繰り返し呼ぶと、後の呼び出しが、指定した側だけを置き換える。使えないモデルでは
`SpecificationError`。

| 引数 | 説明 |
|---|---|
| `mean` | `NormalPrior`（すべての因子に共通）、または因子名から `NormalPrior` への辞書 |
| `covariance` | `InverseWishartPrior`。1 次元のモデルだけ |
| `groups` | 群の名前のリスト（既定は全群） |

**例**

```python
with_latent_priors = mg_spec.equal_across_groups(items=None).latent_prior(
    mean=fp.NormalPrior(0.0, 1.0),
    covariance=fp.InverseWishartPrior.from_mode(1.0, weight=5.0),
    groups=["focal"],
)
print(fp.fit(with_latent_priors, data_mg, group=group).latent)
```

#### `Model.parameter_table`

```text
model.parameter_table(data, *, group=None, item_names=None) -> DataFrame
```

`data` に対する既定の ParameterTable を返す。列は `group`, `item`, `model`, `param`, `value`, `free`,
`lower`, `upper`, `prior`, `free_id`。編集して `fit(..., table=...)` に渡す（[ガイド 12 節](guide.ja.md#12-parametertable-を編集する)）。

**例**

```python
table = spec.parameter_table(data)
print(table.head())

rows = (table["item"] == "q1") & (table["param"] == "a")
table.loc[rows, ["value", "free"]] = [1.0, False]
res_table = fp.fit(spec, data, table=table, se=None)
print(res_table.items[["item", "a"]].head(2))
```

#### その他の属性

| 属性・メソッド | 説明 |
|---|---|
| `item_names` | 項目名のタプル |
| `is_multigroup` | `with_groups()` で群を宣言したか |
| `is_multidimensional` | `with_factors()`・`with_bifactor()`・`with_two_tier()` のいずれかで因子を宣言したか |
| `n_factors` | 潜在因子数（`1`〜`9`。双因子モデルでは `1 + S`、two-tier モデルでは `P + S`） |
| `bifactor` | `with_bifactor()` で宣言したか |
| `n_primary_factors` | `with_two_tier()` で宣言したモデルの先頭の主因子数（それ以外は `0`） |
| `quadrature_dimension` | E ステップが積分する格子の次元（双因子モデルでは `2`、two-tier モデルでは `P + 1`） |
| `latent_parameter_names()` | 各群の Normal 潜在パラメタ名 |
| `factor_names` | 因子名のタプル（1 次元モデルでは空タプル） |
| `resolved_latent()` | 単一群モデルの潜在分布（既定則を適用したもの） |
| `resolved_groups()` | `(群名, 潜在分布)` のタプル。単一群なら `(("all", ...),)` |
| `n_primary` | 双因子（1）または two-tier モデルの主因子数。それ以外は `0` |
| `is_reduced` | E ステップが次元縮約を使うか（双因子または two-tier モデル） |
| `is_empirical_histogram`, `is_davidian`, `is_mixture` | 潜在分布が `EmpiricalHistogram`・`DavidianCurve`・`NormalMixture` か。`davidian_degree` と `mixture_components` は次数・成分数（それ以外は `0`） |
| `has_latent_regression`, `has_item_design`, `has_copulas` | 潜在回帰・項目デザイン・テストレットのコピュラがあるか |
| `regression_parameter_names()` | 潜在回帰の係数名（`beta_<name>`、因子ごとなら `beta_<name>_<m>`） |
| `design_params` | 項目デザインが与える項目パラメタ（初出順） |
| `anchor_items` | 探索的モデルのアンカー項目（それ以外は空） |
| `items`, `fixed`, `latent`, `groups`, `equal`, `equal_items`, `priors`, `factors`, `correlated_factors`, `bifactor`, `n_primary_factors`, `latent_regression`, `item_design`, `design_features`, `copulas`, `exploratory`, `latent_priors` | 指定の中身（dataclass のフィールド。通常は直接使わない） |

---

## 項目モデル

### `TwoPL`

```text
TwoPL()
```

2 パラメタロジスティックモデル $P(y=1\mid\theta)=\sigma(a\theta+d)$（Birnbaum, 1968）。内部パラメタ `a`, `d`。
表示用に $b=-d/a$。mirt の `itemtype = "2PL"` と同じ。

**例**

```python
print(fp.fit(fp.Model.uniform(fp.TwoPL(), items=items), data).items.round(3).head(3))
```

### `Rasch`

```text
Rasch()
```

Rasch モデル $P(y=1\mid\theta)=\sigma(\theta+d)$（Rasch, 1960）。`a` は 1 に固定、`d` を推定。全項目が Rasch の
単一群モデルでは、既定で潜在分布の分散を推定する（mirt の `itemtype = "Rasch"` と同じ）。

**例**

```python
res_rasch = fp.fit(fp.Model.uniform(fp.Rasch(), items=items), data)
print(res_rasch.items[["item", "a", "d", "d_se", "b"]].round(3).head(3))
print(res_rasch.latent.round(3))
```

### `ThreePL`

```text
ThreePL()
```

3 パラメタロジスティックモデル $P(y=1\mid\theta)=g+(1-g)\sigma(a\theta+d)$（Birnbaum, 1968）。
内部パラメタは `a`, `d`, `g`（自由、自然尺度で $0 < g < 1$）と `u`（1 に固定）、表示用に $b=-d/a$。
mirt の `itemtype = "3PL"` と同じモデル・パラメタ名（mirt は `g` を logit 尺度で推定するが、flexpyirt は
自然尺度で推定する）。`FourPL` と `FourPLKernel` を共有する。`g = 0` に固定すると `TwoPL` と厳密に一致する。

**例**

```python
three_pl = fp.Model.uniform(fp.ThreePL(), items=items).prior(param="g", dist=fp.BetaPrior(5, 17))
res_3pl = fp.fit(three_pl, data, se=None)
print(res_3pl.items[["item", "a", "d", "g", "b"]].round(3).head(3))
```

### `FourPL`

```text
FourPL()
```

4 パラメタロジスティックモデル $P(y=1\mid\theta)=g+(u-g)\sigma(a\theta+d)$（Barton & Lord, 1981）。
内部パラメタ `a`, `d`, `g`, `u` をすべて自由推定（自然尺度で $0 < g < u < 1$）、表示用に $b=-d/a$。
mirt の `itemtype = "4PL"` と同じ。`ThreePL` と `FourPLKernel` を共有する。

**例**

```python
four_pl = fp.Model.uniform(fp.FourPL(), items=items)
print(four_pl.parameter_table(data).head(4))
```

### `GRM`

```text
GRM(n_categories)
```

段階反応モデル（Samejima, 1969）。カテゴリは `0..n_categories-1`。
$P(y\ge k\mid\theta)=\sigma(a\theta+d_k)$、$d_1>\dots>d_{K-1}$。内部パラメタ `a`, `d1`…`d{K-1}`、
表示用に $b_k=-d_k/a$。mirt の `itemtype = "graded"` と同じ。`n_categories` が同じ GRM 項目はまとめて推定される。

**例**

```python
print(res_grm.items[["item", "a", "d1", "d2", "d3", "b1", "b2", "b3"]].round(3))
```

### `GPCM`

```text
GPCM(n_categories)
```

一般化部分採点モデル（Muraki, 1992）。カテゴリは `0..n_categories-1`（`n_categories >= 2`）。
$P(y=k\mid\theta)=\exp(k\,a\theta+d_k)/\sum_{c=0}^{K-1}\exp(c\,a\theta+d_c)$（$d_0=0$ 固定）。
内部パラメタ `a`, `d1`…`d{K-1}`（順序制約なし）、表示用にステップ困難度 $b_k=-(d_k-d_{k-1})/a$（$d_0=0$）。
mirt の `itemtype = "gpcm"` と同じ。`n_categories = 2` では `TwoPL` と一致する。`n_categories` が同じ `PCM` と
`GPCMKernel` を共有する。

**例**

```python
res_gpcm = fp.fit(fp.Model.uniform(fp.GPCM(n_categories=4), items=rating_items), ratings)
print(res_gpcm.items[["item", "a", "d1", "d2", "d3", "b1", "b2", "b3"]].round(3))
```

### `PCM`

```text
PCM(n_categories)
```

部分採点モデル（Masters, 1982）。カテゴリは `0..n_categories-1`（`n_categories >= 2`）。`a = 1` に固定した GPCM で、
$P(y=k\mid\theta)=\exp(k\theta+d_k)/\sum_{c=0}^{K-1}\exp(c\theta+d_c)$（$d_0=0$ 固定）。
表示用にステップ困難度 $b_k=-(d_k-d_{k-1})$。全項目が `Rasch` または `PCM` の単一群モデルでは、既定で
潜在分布の分散を推定する（多値データに対する mirt の `itemtype = "Rasch"` と同じ）。`n_categories = 2` では
`Rasch` と一致する。`n_categories` が同じ `GPCM` と `GPCMKernel` を共有する。

**例**

```python
res_pcm = fp.fit(fp.Model.uniform(fp.PCM(n_categories=4), items=rating_items), ratings)
print(res_pcm.items[["item", "d1", "d2", "d3", "b1", "b2", "b3"]].round(3))
print(res_pcm.latent.round(3))
```

### `Nominal`

```text
Nominal(n_categories)
```

Thissen, Cai & Bock (2010) の全体傾き × 採点関数パラメタ化による名義反応モデル（Bock, 1972）。カテゴリは
`0..n_categories-1`（`n_categories >= 2`）。
$P(y=k\mid\theta)=\exp(a\,\mathrm{ak}_k\,\theta+d_k)/\sum_{c=0}^{K-1}\exp(a\,\mathrm{ak}_c\,\theta+d_c)$
（$\mathrm{ak}_0=0$、$\mathrm{ak}_{K-1}=K-1$、$d_0=0$ 固定）。内部パラメタは `a`（多次元モデルでは
`a1`…`aD`）、`ak1`…`ak{K-2}`、`d1`…`d{K-1}`（すべて自由推定・順序制約なし、表示用の `b` / `bk` 列はなし）。
mirt の `itemtype = "nominal"` と同じ。$\mathrm{ak}_k=k$ に固定すると `GPCM(n_categories)` と厳密に一致する
（`n_categories = 2` では自由な `ak` パラメタがなく、`Nominal(2)` は `GPCM(2)` / `TwoPL` と一致する）。
`NominalKernel(n_categories)` を用いる。

**例**

```python
res_nominal = fp.fit(fp.Model.uniform(fp.Nominal(n_categories=4), items=rating_items), ratings)
print(res_nominal.items[["item", "a", "ak1", "ak2", "d1", "d2", "d3"]].round(3))
```

### `FactorCopula`

```text
FactorCopula(n_categories, link="normal", nu=5.0)
```

順序のあるカテゴリ `0..n_categories-1` の因子コピュラ項目モデル（Nikoloulopoulos & Joe, 2015;
[ガイド 22 節](guide.ja.md#因子コピュラ)）。`flexpyirt.factor_copula` から import する。$\theta\sim N(0,1)$ として
$P(y\le k\mid\theta)=C_{1|2}(\Phi(\tau_{k+1})\mid\Phi(\theta);\delta)$。$C_{1|2}$ は 2 変量コピュラ `link` の条件付き分布である。
パラメタは `delta` と `tau1` < … < `tau{K-1}`（周辺の累積割合の正規分位点）。表示用の `b` / `bk` 列はない。

| 引数 | 型 | 説明 |
|---|---|---|
| `n_categories` | int | カテゴリ数（2 以上） |
| `link` | `LinkCopula` | `"normal"`（正規累積の段階反応モデル。既定）、`"t"`、`"frank"`、`"gumbel"`、`"survival_gumbel"`。`delta` は、`"normal"` と `"t"` では $\pm0.999$ の範囲の相関、`"frank"` では $[0.0001, 50]$、Gumbel の 2 つでは $[1, 50]$（1 は独立） |
| `nu` | float | `"t"` リンクの自由度（正の値。推定しない） |

`flexpyirt.factor_copula.LinkCopula` は `link` の型（5 つの名前の `Literal`）。
2 因子にするには、`Model.with_factors()` に `correlated=False` を渡し、全項目を両方の因子に負荷させる。依存パラメタは `a1` と
`a2` になる（Krupskii & Joe, 2013）。尤度には極大が複数ありうるので、いくつかの初期値を試す。`link()` はこの項目モデルを
受け付けない。多母集団・適合度・情報関数は、この項目モデルでは検証していない。

**例外**: カテゴリが 2 未満、未知の `link`、正の有限値でない `nu` は `SpecificationError`。3 因子以上も、モデルを作るときに
`SpecificationError`。

**例**

```python
from flexpyirt.factor_copula import FactorCopula

gumbel_spec = fp.Model.uniform(FactorCopula(4, link="gumbel"), items=rating_items)
res_gumbel = fp.fit(gumbel_spec, ratings)
print(res_gumbel.items[["item", "delta", "delta_se", "tau1", "tau2", "tau3"]].round(3))

two_factor_copula = gumbel_spec.with_factors(
    {"first": rating_items, "second": rating_items}, correlated=False
)
print(two_factor_copula.parameter_table(ratings).head(5))
```

#### `flexpyirt.factor_copula.FactorCopulaKernel`

```text
FactorCopulaKernel(n_categories, link="normal", n_factors=1, nu=5.0)
```

`FactorCopula` の反応関数（`FactorCopula(...).kernel`）。1 因子または 2 因子の [`ItemKernel`](#ユーザー定義の項目モデル) である。
`log_prob(theta, params)` は `(Q, n_categories)` の対数確率を返す。閾値が昇順でなければ NaN になる。直接使うことは少ない。

### ユーザー定義の項目モデル

組み込みにない項目モデルは、`flexpyirt.items` の 2 つのプロトコルに沿って書けば、上のクラスと同じように `Model`
で使える（実例は[ユーザーガイド](guide.ja.md#20-ユーザー定義の項目モデル)）。カーネルが等しい項目はまとめて推定する。

**`flexpyirt.items.ItemKernel`**（反応関数。ハッシュ可能で値で比較できること。frozen dataclass にする）

| メンバ | 必須 | 説明 |
|---|---|---|
| `n_factors` | はい | 潜在因子の数 $D$ |
| `with_factors(n_factors)` | はい | `n_factors` 因子用のカーネルのコピー |
| `param_names` | はい | パラメタ名（順序つき）。先頭の $D$ 個が傾き |
| `n_categories` | はい | カテゴリ数 $K \ge 2$（反応は `0..K-1` で符号化） |
| `slope_params` | はい | 傾き。`param_names[:n_factors]` |
| `intercept_params` | はい | 位置を担うパラメタ（識別チェックが使う。空でもよい） |
| `log_prob(theta, params)` | はい | 形 `(Q, D)` の節点 `theta` とパラメタベクトル `params` での `(Q, K)` の対数確率。`jax.numpy` で書き、2 回微分できること。パラメタの定義域外では NaN |
| `irt_names`、`irt_dependency_indices`、`irt_thresholds(params)` | いいえ | `FitResult.items` にデルタ法 SE 付きで加える表示用閾値。その名前、それぞれが依存するパラメタの添字、値 |
| `rotational_indeterminacy` | いいえ | 既定は `True`。傾きが線形の負荷行列の要素でないときは `False` にする。すべての項目がそうである多次元モデルでは、`fit()` は回転の識別性の検査を省く |

**`flexpyirt.items.ItemModel`**（仕様。frozen dataclass にする）

| メンバ | 説明 |
|---|---|
| `name` | クラス属性。`model` 列と JSON での名前（組み込みの名前は使えない） |
| `kernel` | `n_factors == 1` のカーネル |
| `default_free()` | 各パラメタを既定で推定するか |
| `start_values(item, rest)` | 1 項目の観測された反応とその残余得点からの初期値 |
| `bounds()` | パラメタの上下限の `(lower, upper)` タプル |
| `factor_slope_start(item, rest, n_loaded)` | 省略可。多因子のモデルで、`n_loaded` 個の因子に負荷する項目の自由な傾きの初期値。ないときは 0.25 から 3 のロジスティックの傾きを使う。傾きの尺度が違うときに定義する |

`default_free()`・`start_values()`・`bounds()` は 1 次元の `param_names` に従い、$D$ 因子のモデルでは傾きの要素を
すべての傾きに使う。`Model` は作るときにこれらの規則をチェックする（`SpecificationError`）。`log_prob` を評価する
機能はすべてユーザー定義モデルで使える: 推定、標準誤差、スコアリング、項目適合度、M2、局所依存、DIF、情報量、
合計得点、多母集団、事前分布、多次元モデル。ML と WLE のスコアリングは、傾きが正のとき高いカテゴリほど $\theta$
が高いことを仮定する。使えないもの: `link()`、`link_multiple()` と `Model.fix_from(..., parameterization="irt")`
（`SpecificationError`）、および `Rasch` / `PCM` だけのモデルが既定で得る潜在分散の推定
（`Model.with_latent(Normal(free_var=True))` を使う）。

**例: ロジスティック正指数モデル。** Samejima（2000）のモデルは 2PL の曲線をべき乗する。
$P(y=1\mid\theta)=\sigma(a\theta+d)^{\xi}$（$\xi>0$）で、曲線が非対称になる（$\xi=1$ は 2PL）。
ミックスイン `ThreeParameterKernel` には、この節の 3 つのカーネルに共通する部分をまとめてある。$\xi$ は項目ごとには
推定が不安定なので、例では `equal_across_items()` で全項目に共通の $\xi$ を 1 つ推定する。

```python
from dataclasses import dataclass, replace
from typing import ClassVar

import jax.numpy as jnp


class ThreeParameterKernel:
    """Shared by the kernels below: the slopes, the intercept ``d`` and one more parameter."""

    extra: ClassVar[str]

    def with_factors(self, n_factors):
        return replace(self, n_factors=n_factors)

    @property
    def param_names(self):
        if self.n_factors == 1:
            return ("a", "d", self.extra)
        return (*(f"a{m}" for m in range(1, self.n_factors + 1)), "d", self.extra)

    @property
    def slope_params(self):
        return self.param_names[: self.n_factors]

    @property
    def intercept_params(self):
        return ("d",)

    def linear_predictor(self, theta, params):
        return theta @ params[: self.n_factors] + params[self.n_factors]


@dataclass(frozen=True)
class PositiveExponentKernel(ThreeParameterKernel):
    n_factors: int = 1
    n_categories: ClassVar[int] = 2
    extra: ClassVar[str] = "xi"

    def log_prob(self, theta, params):
        log_p = params[-1] * jax.nn.log_sigmoid(self.linear_predictor(theta, params))
        return jnp.stack([jnp.log(-jnp.expm1(log_p)), log_p], axis=-1)


@dataclass(frozen=True)
class PositiveExponent:
    name: ClassVar[str] = "LPE"

    @property
    def kernel(self):
        return PositiveExponentKernel()

    def default_free(self):
        return (True, True, True)

    def start_values(self, item, rest):
        p = np.clip(item.mean(), 0.01, 0.99)
        return np.array([1.0, np.log(p / (1.0 - p)), 1.0])

    def bounds(self):
        return (-np.inf, -np.inf, 0.05), (np.inf, np.inf, 20.0)


lpe_spec = fp.Model.uniform(PositiveExponent(), items=items)
lpe_bank = bank.assign(xi=0.4)
data_lpe = fp.simulate_responses(
    lpe_spec, parameters=lpe_bank, n_obs=3000, key=jax.random.key(18)
).responses

res_lpe = fp.fit(lpe_spec.equal_across_items(items=items, params=["xi"]), data_lpe)
print(res_lpe.items[["item", "a", "d", "xi", "xi_se"]].round(3))
res_2pl = fp.fit(fp.Model.uniform(fp.TwoPL(), items=items), data_lpe)
print(fp.compare_fits(res_2pl, res_lpe, names=["2PL", "LPE"]))
print(res_lpe.score(data_lpe).head().round(3))
```

**例: 連続反応モデル。** カーネルが返すのは $K$ 個のカテゴリの確率なので、連続得点 $x\in(0,1)$（割合やスライダーの位置）は
$K$ 個の区間に記録してから推定する。カテゴリ $k$ は $k/K\le x<(k+1)/K$。下の 2 つのモデルは、$K$ がいくつでも
1 項目あたり 3 パラメタで済む。

Samejima（1973）の連続反応モデルは、Wang & Zeng（1998）のパラメタ化で
$P(X\ge x\mid\theta)=\Phi\bigl(a(\theta-b)-\tfrac a\alpha\operatorname{logit}x\bigr)$ と書ける。区間の確率はこの関数の
両端での差なので、記録した区間の尤度は厳密である。カーネルのパラメタは $a$、$d=-ab$、$s=a/\alpha$。

```python
from jax.scipy.stats import norm


@dataclass(frozen=True)
class ContinuousResponseKernel(ThreeParameterKernel):
    n_categories: int
    n_factors: int = 1
    extra: ClassVar[str] = "s"

    def log_prob(self, theta, params):
        z = self.linear_predictor(theta, params)[:, None]
        cuts = jnp.arange(1, self.n_categories) / self.n_categories
        at_least = norm.cdf(z - params[-1] * jnp.log(cuts / (1 - cuts)))
        upper = jnp.concatenate([jnp.ones_like(z), at_least], axis=1)
        lower = jnp.concatenate([at_least, jnp.zeros_like(z)], axis=1)
        return jnp.log(jnp.clip(upper - lower, 1e-300))


@dataclass(frozen=True)
class ContinuousResponse:
    n_categories: int
    name: ClassVar[str] = "CRM"

    @property
    def kernel(self):
        return ContinuousResponseKernel(self.n_categories)

    def default_free(self):
        return (True, True, True)

    def start_values(self, item, rest):
        z = np.log((item + 0.5) / (self.n_categories - item - 0.5))
        s = np.sqrt(2.0) / max(np.std(z), 0.1)
        return np.array([1.0, s * np.mean(z), s])

    def bounds(self):
        return (-np.inf, -np.inf, 1e-3), (np.inf, np.inf, np.inf)


rng = np.random.default_rng(2)
n_intervals = 20
sliders = [f"v{j}" for j in range(1, 7)]
ability = rng.normal(size=1000)
a_true, b_true, alpha_true = np.linspace(1.0, 2.0, 6), np.linspace(-1.0, 1.0, 6), 1.2
z = alpha_true * (ability[:, None] - b_true + rng.normal(size=(1000, 6)) / a_true)
proportions = pd.DataFrame(1 / (1 + np.exp(-z)), columns=sliders)
intervals = np.floor(proportions * n_intervals).clip(upper=n_intervals - 1)

res_crm = fp.fit(fp.Model.uniform(ContinuousResponse(n_intervals), items=sliders), intervals)
crm = res_crm.items
crm_irt = pd.DataFrame({"a": crm["a"], "b": -crm["d"] / crm["a"], "alpha": crm["a"] / crm["s"]})
print(crm_irt.round(3))
print(np.corrcoef(res_crm.score(intervals)["theta"], ability)[0, 1])
```

ベータ反応モデル（Noel & Dauvier, 2007）は $X\mid\theta\sim\mathrm{Beta}(m,n)$、
$m=\exp\{(a\theta+d+\tau)/2\}$、$n=\exp\{(-(a\theta+d)+\tau)/2\}$ とする（元のモデルは $a=1$。$\delta=-d/a$ が位置、
$\tau$ が散らばり）。下のカーネルは、区間の確率を区間の中点でのベータ密度に比例させる。これは近似で、$K$ が大きいほど
良くなる。

```python
@dataclass(frozen=True)
class BetaResponseKernel(ThreeParameterKernel):
    n_categories: int
    n_factors: int = 1
    extra: ClassVar[str] = "tau"

    def log_prob(self, theta, params):
        z = self.linear_predictor(theta, params)[:, None]
        m, n = jnp.exp((z + params[-1]) / 2), jnp.exp((-z + params[-1]) / 2)
        x = (jnp.arange(self.n_categories) + 0.5) / self.n_categories
        return jax.nn.log_softmax((m - 1) * jnp.log(x) + (n - 1) * jnp.log1p(-x), axis=1)


@dataclass(frozen=True)
class BetaResponse:
    n_categories: int
    name: ClassVar[str] = "BRM"

    @property
    def kernel(self):
        return BetaResponseKernel(self.n_categories)

    def default_free(self):
        return (True, True, True)

    def start_values(self, item, rest):
        x = (item + 0.5) / self.n_categories
        return np.array([1.0, np.mean(np.log(x / (1 - x))), 1.0])

    def bounds(self):
        return (-np.inf, -np.inf, -np.inf), (np.inf, np.inf, np.inf)


delta_true, tau_true = np.linspace(-1.0, 1.0, 6), np.linspace(0.5, 2.0, 6)
eta = ability[:, None] - delta_true
beta_scores = pd.DataFrame(
    rng.beta(np.exp((eta + tau_true) / 2), np.exp((-eta + tau_true) / 2)), columns=sliders
)
beta_intervals = np.floor(beta_scores * n_intervals).clip(upper=n_intervals - 1)

res_brm = fp.fit(fp.Model.uniform(BetaResponse(n_intervals), items=sliders), beta_intervals)
brm = res_brm.items
print(pd.DataFrame({"a": brm["a"], "delta": -brm["d"] / brm["a"], "tau": brm["tau"]}).round(3))
print(fp.test_information(res_brm, theta).round(3))
```

#### `flexpyirt.items.register_item_model`

```text
register_item_model(cls, *, to_dict=None, from_dict=None) -> cls
```

ユーザー定義の項目モデルのクラスを登録し、それを使った推定結果を `FitResult.to_json()` で保存し
`FitResult.from_json()` で読めるようにする。モデルは `{"type": cls.name, **to_dict(model)}` として保存し、
`from_dict(fields)` で復元する。既定では、フィールドが `bool`・`int`・有限の `float`・`str` の dataclass であること。
登録は Python セッションの間だけ有効なので、新しいセッションでは読む前に登録し直す。クラスデコレータとしても使える。

| 引数 | 型 | 説明 |
|---|---|---|
| `cls` | type | 項目モデルのクラス。`cls.name` が JSON での型名 |
| `to_dict` | callable、任意 | `model -> dict`（JSON の値、`"type"` を除く） |
| `from_dict` | callable、任意 | `dict -> model`。`to_dict` の逆（両方を渡すか、どちらも渡さない） |

**戻り値**: `cls`。

**例外**: `cls.name` がないか組み込みの名前のとき、同じ名前で別のクラスが登録済みのとき、`to_dict` / `from_dict`
の片方だけを渡したとき、dataclass でないクラスに既定の符号化を使ったときに `SpecificationError`。登録しないと
`to_json()` が `SpecificationError` を出す。

**例**

```python
from flexpyirt.items import register_item_model

register_item_model(BetaResponse)
restored = fp.FitResult.from_json(res_brm.to_json())
print(restored.items.equals(res_brm.items))
```

---

## 事前分布

ヤコビアンなしの自然尺度での事前分布の不変データクラス（mirt と同じ）。はじめの 4 つは項目パラメタ用、`InverseWishartPrior` は潜在分布の分散用。いずれもハイパーパラメタを検証し
（不正なら `SpecificationError`）、`support` と `log_pdf(x) -> Array` を持つ。

### `NormalPrior`

```text
NormalPrior(mean, sd)
```

$(-\infty, \infty)$ 上の正規事前分布:
$\log\pi(x) = -\tfrac{1}{2}\log(2\pi) - \log\sigma - \frac{(x-\mu)^2}{2\sigma^2}$
（Mislevy, 1986、mirt の `norm`）。有限な `mean` と正の有限な `sd` が必要。潜在分布 `Normal` と名前が衝突しないよう
`NormalPrior` としている。

**例**

```python
normal_prior = spec.prior(param="d", dist=fp.NormalPrior(0.0, 2.0))
```

### `LogNormalPrior`

```text
LogNormalPrior(mean_log, sd_log)
```

$(0, \infty)$ 上の対数正規事前分布（$\log X \sim N(\mu, s^2)$）:
$\log\pi(x) = -\log x - \log s - \tfrac{1}{2}\log(2\pi) - \frac{(\log x - \mu)^2}{2s^2}$
（$x \le 0$ で $-\infty$。Mislevy, 1986、mirt の `lnorm`）。有限な `mean_log` と正の有限な `sd_log` が必要。
傾き `a` によく使う。

**例**

```python
res_lognormal = fp.fit(spec.prior(param="a", dist=fp.LogNormalPrior(0.0, 0.5)), data, se=None)
print(res_lognormal.items[["item", "a"]].round(3).head(3))
```

### `BetaPrior`

```text
BetaPrior(a, b)
```

$(0, 1)$ 上のベータ事前分布:
$\log\pi(x) = (a - 1)\log x + (b - 1)\log(1 - x) - \log B(a, b)$
（$(0, 1)$ の外で $-\infty$。Swaminathan & Gifford, 1986、mirt の `expbeta` の自然尺度対数事前目的関数と一致、
logit ヤコビアンなし）。正の有限な `a`, `b` が必要。3PL / 4PL の漸近線 `g`, `u` によく使う。

**例**

```python
beta_prior = fp.Model.uniform(fp.ThreePL(), items=items).prior(param="g", dist=fp.BetaPrior(5, 17))
```

### `LogitNormalPrior`

```text
LogitNormalPrior(mean_logit, sd_logit, *, mode_scale="natural")
```

$(0, 1)$ 上のロジット正規事前分布（$\operatorname{logit} X \sim N(\mu, s^2)$; Aitchison & Shen, 1980）:
$\log\pi(x) = -\log x - \log(1 - x) - \log s - \tfrac{1}{2}\log(2\pi) - \frac{(\operatorname{logit} x - \mu)^2}{2s^2}$
（$(0, 1)$ の外では $-\infty$）。$-\log x - \log(1 - x)$ の項は $X$ 自体の密度の一部。有限の `mean_logit` と正の有限な
`sd_logit` が必要。3PL / 4PL の漸近線によく使う: `LogitNormalPrior(-1.0986, 0.5)` は `g` の中心を $1/4$ に置く。
flexMIRT の `Guessing : Normal(mean, sd)` と mirt の `PRIOR = (..., g, norm, mean, sd)` は同じ分布だが、事後分布を
$\operatorname{logit} g$ について（この項なしで）最大化するので、推定値は少し違う（[ガイド 11 節](guide.ja.md#11-事前分布と-map-推定)）。

| 引数 | 説明 |
|---|---|
| `mean_logit`, `sd_logit` | $\operatorname{logit} X$ の平均と標準偏差 |
| `mode_scale` | `"natural"`（既定）: 上の密度で、自然尺度の事後モード。`"logit"`: ヤコビアンなしの項 $\log\phi(\operatorname{logit} x; \mu, s)$ で、flexMIRT と mirt の logit 尺度の事後モード・対数事後・（デルタ法の）SE を与える |

**例**

```python
logit_prior = fp.Model.uniform(fp.ThreePL(), items=items).prior(
    param="g", dist=fp.LogitNormalPrior(-1.4, 0.5)
)
```

### `InverseWishartPrior`

```text
InverseWishartPrior(df, scale)
InverseWishartPrior.from_mode(covariance, *, weight)
```

群の潜在分布の分散 $x = \sigma^2$ への事前分布で、[`Model.latent_prior`](#modellatent_prior) の `covariance` に渡す。1 次元の逆
ウィシャート分布は逆ガンマ分布 $\mathcal{IG}(\nu_0/2, \Lambda_0/2)$ で、$\log\pi(x) = -\tfrac{\nu_0 + 2}{2}\log x - \tfrac{\Lambda_0}{2x} + c$
（$x \le 0$ では $-\infty$）、モードは $\Lambda_0/(\nu_0 + 2)$。`from_mode` はモード $V$ と、何人分の情報かを表す重み $w$ から
$\nu_0 = w - 2$、$\Lambda_0 = wV$ とする。

| 引数 | 説明 |
|---|---|
| `df`, `scale` | $\nu_0 > 0$ と $\Lambda_0 > 0$ |
| `covariance`, `weight` | `from_mode` の分散のモード $V > 0$ と重み $w > 2$ |

**例**

```python
print(fp.InverseWishartPrior.from_mode(1.0, weight=5.0))  # df=3.0, scale=5.0
```

---

## 潜在分布

### `Normal`

```text
Normal(mean=0.0, var=1.0, free_mean=False, free_var=False)
Normal.standard()
Normal.free(*, mean=0.0, var=1.0)
```

正規分布 $N(\mu,\sigma^2)$。求積格子の上で密度を正規化した重みを使う。`mean` と `var` は固定値、
または推定するときの初期値。

| 生成 | 意味 |
|---|---|
| `Normal.standard()` | $N(0,1)$、何も推定しない |
| `Normal(free_var=True)` | 平均 0 固定、分散を推定 |
| `Normal.free()` | 平均・分散を推定 |

`var` は正、`mean` は有限でなければ `SpecificationError`。推定した `var` は格子で切る前の正規分布の
パラメタ（[ガイド 13 節](guide.ja.md#13-求積格子の選び方)）。

**例**

```python
print(fp.Normal.standard())
print(fp.Normal.free())
print(fp.Normal(mean=0.0, var=1.0, free_var=True))
```

### `EmpiricalHistogram`

```text
EmpiricalHistogram(*, min_weight=1e-10)
```

経験ヒストグラム（Woods, 2007）。求積節点上の自由な重み $w_q \ge$ `min_weight`（和は 1）を毎 EM 反復で推定する
（[ガイド 8 節](guide.ja.md#8-潜在分布と識別性)）。固定項目が尺度を決めない限り（FIPC 以外）、参照群のヒストグラムを
平均 0・分散 1 に制約する（Rasch / PCM は平均のみ）。多母集団では全群が EH でなければならない。重みは `n_params` に
パラメタとして数える（標準化する参照群は $Q-3$、Rasch / PCM は $Q-2$、FIPC と各焦点群は $Q-1$）。標準誤差は推定した
ヒストグラムを固定した条件付きのもの。1 次元モデルのみ。

| 引数 | 説明 |
|---|---|
| `min_weight` | 各節点の重みの下限。$(0, 1)$ の範囲で、使う格子について $1/Q$ 未満 |

**例外**: `min_weight` が不正、群間で `EmpiricalHistogram` と `Normal` を混在させた、または多次元モデルの場合に
`SpecificationError`。切片を固定していて非ゼロの傾きを固定していない場合（分散のみの制約は未対応）は `IdentificationError`。

**例**

```python
res_eh = fp.fit(spec.with_latent(fp.EmpiricalHistogram()), data, se=None)
print(res_eh.latent.round(3))
print(res_eh.latent_weights.head())
```

### `DavidianCurve`

```text
DavidianCurve(degree, *, mean=0.0, var=1.0, free_mean=False, free_var=False)
DavidianCurve.free(degree, *, mean=0.0, var=1.0)
```

次数 `degree`（`1..10`）の半ノンパラメトリック Davidian 曲線潜在密度（Zhang & Davidian, 2001; Woods & Lin, 2009;
[ガイド 8 節](guide.ja.md#davidian-曲線)）。正規化確率論的 Hermite 多項式と $k$ 個の角度パラメタ `phi_1`…`phi_k`
による単位球面係数で $h_k(z;\boldsymbol\phi) = P_k(z;\boldsymbol\phi)^2\varphi(z)$ を構成し
（$\boldsymbol\phi = \mathbf 0$ で非特異に $N(\mu,\sigma^2)$ を再現）、$h_k$ の厳密な連続モーメントで解析的に標準化することで
任意の $\boldsymbol\phi$ について連続平均・分散が `mean`・`var` に一致する。求積重みは格子上で正規化するため EM は
単調（非減少）で、自由な項目パラメタ・潜在パラメタすべてに対して厳密な Oakes / Hessian 標準誤差が得られる。1 次元モデルで、
1 群でも多群でもよい（全群が同じ `degree` の `DavidianCurve` で、群ごとに形を持つ）。
Fisher 情報行列は $\boldsymbol\phi = \mathbf 0$ で `phi_1`・`phi_2` 方向（`degree=1` では `phi_1`）に特異なため、正規に近い
特性では角度の標準誤差が信頼できず、`Normal` に対する尤度比検定は標準的でなく（AIC / BIC を使う）、局所最大が複数ありうる
（[ガイド 8 節](guide.ja.md#davidian-曲線)）。

| 引数 | 説明 |
|---|---|
| `degree` | 整数の多項式次数 $k \in \{1,\dots,10\}$（角度パラメタ `phi_1`…`phi_k` の個数） |
| `mean`, `var` | 連続平均と正の分散の値（自由推定時は初期値） |
| `free_mean`, `free_var` | `mean`・`var` を推定するか（識別性の規則は `Normal` と同じ） |

**例外**: `degree`・`mean`・`var`・フラグが不正、`Model.with_factors()` と組み合わせた場合、または `Model.with_groups()` で
別の族・次数と混ぜた場合に `SpecificationError`。`free_mean`・`free_var` に必要な固定切片・固定傾きがない場合は
`IdentificationError`。

**例**

```python
res_dc = fp.fit(spec.with_latent(fp.DavidianCurve(2)), data, se=None)
print(res_dc.latent.round(3))
```

### `NormalMixture`

```text
NormalMixture(n_components, *, mean=0.0, var=1.0, free_mean=False, free_var=False,
              means=None, variances=None, weights=None)
NormalMixture.free(n_components, *, mean=0.0, var=1.0, means=None, variances=None, weights=None)
```

成分数 $k$ = `n_components`（`2..10`）の有限混合正規潜在密度で、項目パラメタは共通の 1 組（Mislevy, 1984;
[ガイド 8 節](guide.ja.md#混合正規)）。形状は mirt の `dentype = "mixture-k"` のクラスのパラメタ化に従い、素の成分 1 が
$N(0,1)$、成分 $c \ge 2$ は素の平均 `rmean_c`・素の分散 `rvar_c`・ロジット `logit_c` $=\log(\pi_c/\pi_1)$ を持つ。
混合を厳密なモーメントで解析的に標準化し、任意の形状で連続平均・分散が `mean`・`var` に一致する。各成分を格子上で
正規化してから混合する。`FitResult.latent` は標準化した成分 `pi_c`・`mean_c`・`var_c` とデルタ法の SE を返す。
Oakes / Hessian 標準誤差は項目パラメタと潜在分布パラメタの両方を含む。1 次元モデルで、1 群でも多群でもよい（全群が同じ
`n_components` の `NormalMixture` で、群ごとに形を持つ）。等間隔格子と Gauss–Hermite 格子に対応する。
成分は交換可能（ラベルスイッチング）で、尤度に局所最大が複数ありうるので、いくつかの初期形状から推定し直して `loglik` が
最も高いものを採る。`score(method="MAP")`・`m2()` は `SpecificationError`。`item_fit()` は各群の推定した混合で積分する。

| 引数 | 説明 |
|---|---|
| `n_components` | 整数の成分数 $k \in \{2,\dots,10\}$ |
| `mean`, `var` | 混合の連続平均と正の分散の値（自由推定時は初期値） |
| `free_mean`, `free_var` | `mean`・`var` を推定するか（識別性の規則は `Normal` と同じ） |
| `means`, `variances`, `weights` | 長さ $k$ の初期形状（成分の平均、正の分散、和が 1 の正の重み）。任意のアフィン尺度でよい。既定は `(0, 1.5, -1.5, 3, -3, ...)`、すべて `1`、`1/k` |

**例外**: `n_components`・`mean`・`var`・フラグ・初期形状が不正、`Model.with_factors()` と組み合わせた場合、または
`Model.with_groups()` で別の族・成分数と混ぜた場合に `SpecificationError`。`free_mean`・`free_var` に必要な固定切片・固定傾きがない場合は
`IdentificationError`。

**例**

```python
mixture = fp.NormalMixture(2, means=[-1.0, 1.0], variances=[0.5, 0.5], weights=[0.4, 0.6])
data_mix = fp.simulate_responses(
    spec.with_latent(mixture), parameters=bank, n_obs=2000, key=jax.random.key(8)
).responses
res_mix = fp.fit(spec.with_latent(fp.NormalMixture(2)), data_mix, se=None)
print(res_mix.latent.filter(regex="^(pi|mean|var)_").round(3))
```

---

## テストレットのコピュラ

[`Model.with_copula`](#modelwith_copula) に渡すコピュラ族。モジュール `flexpyirt.copulas` にある
（`from flexpyirt.copulas import Frank`）。どれも引数のない frozen dataclass で、依存パラメタ $\delta$ をテストレットごとに 1 つ
もつ。引数 $u_j$ は $m$ 個の項目の累積カテゴリ確率である。式とその使い方は[理論 21 節](theory.ja.md#21-コピュラモデル)にある。

### `Frank`

```text
Frank()
```

$C(u;\delta)=-\frac1\delta\log\Big(1+\frac{\prod_j(e^{-\delta u_j}-1)}{(e^{-\delta}-1)^{m-1}}\Big)$（Frank, 1979）。対称。$\delta\to0$ で独立。sirt の `"frank"`。`name` は `frank`、範囲は $[0.0001, 50]$、初期値は 1.0、Kendall の $\tau$ は $1-\frac4\delta\{1-D_1(\delta)\}$。$D_1$ は Debye 関数。

### `CookJohnson`

```text
CookJohnson()
```

$C(u;\delta)=\big(\sum_ju_j^{-\delta}-m+1\big)^{-1/\delta}$（Cook & Johnson, 1981）。Clayton コピュラ。累積確率が小さい側で依存が強い。$\delta\to0$ で独立。sirt の `"cook.johnson"`。`name` は `cook_johnson`、範囲は $[0.0001, 25]$、初期値は 0.5、Kendall の $\tau$ は $\delta/(\delta+2)$。

### `BoundaryMixture`

```text
BoundaryMixture()
```

$C(u;\delta)=(1-\delta)\prod_ju_j+\delta\min_ju_j$（Braeken, 2011）。独立（$\delta=0$）と完全な正の依存（$\delta=1$）の混合。sirt の `"bound.mixt"`。`name` は `boundary_mixture`、範囲は $[0, 1]$、初期値は 0.3、Kendall の $\tau$ は $\delta(\delta+2)/3$。

### `GumbelHougaard`

```text
GumbelHougaard()
```

$C(u;\delta)=\exp\{-(\sum_j(-\log u_j)^\delta)^{1/\delta}\}$（Nelsen, 2006）。累積確率が 1 に近い側で依存が強い。$\delta=1$ で独立。sirt にはない。`name` は `gumbel_hougaard`、範囲は $[1, 50]$、初期値は 1.5、Kendall の $\tau$ は $1-1/\delta$。

### `Copula`

コピュラ族が満たすプロトコル。

| メンバー | 説明 |
|---|---|
| `name` | `copula` 列、パラメタ表、JSON での名前 |
| `lower`, `upper`, `start` | `delta` の既定の下限・上限と初期値 |
| `cdf(u, delta)` | 形 `(..., m)` の `u` に対するコピュラ $C(u_1,\dots,u_m;\delta)$ |
| `kendall_tau(delta)` | 連続な周辺分布をもつ 2 変量コピュラの Kendall の $\tau$ |

`COPULA_FAMILIES` は 4 つの族を `name` で引く辞書。`MIN_ARGUMENT`（`1e-10`）は `cdf` が使う引数の最小値で、これより小さい引数は
この値に置き換える。

**例**

```python
from flexpyirt.copulas import COPULA_FAMILIES

u = jax.numpy.array([0.3, 0.6])
for name, family in COPULA_FAMILIES.items():
    print(name, float(family.cdf(u, family.start)), float(family.kendall_tau(family.start)))
```

---

## 推算値（plausible values）

### `pool_plausible_values`

```text
pool_plausible_values(estimates, variances, *, df_complete=None, names=None) -> PooledEstimate
```

$M$ 組の推算値（または多重代入）で繰り返した分析を Rubin の規則で統合する（Rubin, 1987）:
$\bar Q=\frac1M\sum_m\hat Q_m$、$\bar U=\frac1M\sum_mU_m$、
$B=\frac1{M-1}\sum_m(\hat Q_m-\bar Q)(\hat Q_m-\bar Q)^\top$、全分散 $T=\bar U+(1+1/M)B$。参照分布は $t_\nu$ で、
$\nu=(M-1)/\lambda^2$、$\lambda=(1+1/M)B_{kk}/T_{kk}$。`df_complete` を渡すと Barnard と Rubin (1999) の小標本の
自由度。R の `mitools::MIcombine()` と `mice::pool.scalar()` と同じ結果。

| 引数 | 型 | 説明 |
|---|---|---|
| `estimates` | 配列 `(M,)` / `(M, K)`、DataFrame、Series のリスト | データセットごとに 1 行、量ごとに 1 列（DataFrame の列名や Series のラベルが名前になる） |
| `variances` | 配列 `(M,)` / `(M, K)` / `(M, K, K)` | 推定値の標本分散（SE の 2 乗）、または共分散行列 |
| `df_complete` | float、省略可 | 完全なデータでの分析の自由度（回帰なら $n-k$ など）。`None` は無限大（Rubin の大標本の規則） |
| `names` | str の列、省略可 | 量の名前（既定: DataFrame の列名、なければ `q1`…`qK`） |

**戻り値**: [`PooledEstimate`](#pooledestimate)

**例外**: `SpecificationError`（データセットが 2 つ未満、形が合わない、有限でない値、負の分散、対称でない共分散行列、
`df_complete <= 0`）。

**例**

```python
draws = res_lr.score(data_lr, method="PV", key=jax.random.key(9), n_draws=5, covariates=covariates)
girls = (covariates["girl"] == 1).to_numpy()
means = [draws.loc[girls, column].mean() for column in draws]
sampling_variances = [draws.loc[girls, column].var() / girls.sum() for column in draws]
pooled = fp.pool_plausible_values(means, sampling_variances, names=["mean_girls"])
print(pooled.summary())
print(pooled.estimate, pooled.se)
```

### `PooledEstimate`

| 属性 | 型 | 説明 |
|---|---|---|
| `names` | str のタプル | $K$ 個の量の名前 |
| `n_imputations` | int | $M$ |
| `estimate` | ndarray `(K,)` | $\bar Q$ |
| `within`, `between`, `total` | ndarray `(K, K)` | $\bar U$、$B$、$T$ |
| `se` | ndarray `(K,)` | $\sqrt{T_{kk}}$ |
| `df` | ndarray `(K,)` | 自由度 $\nu$（`df_complete` なしで $B_{kk}=0$ なら `inf`） |
| `relative_increase` | ndarray `(K,)` | 分散の相対増加 $r=(1+1/M)B_{kk}/\bar U_{kk}$ |
| `fraction_missing` | ndarray `(K,)` | 欠測情報の割合 $(r+2/(\nu+3))/(r+1)$ |

`summary(*, level=0.95)` は量を行にした DataFrame を返す。列は `estimate`、`se`、`df`、`t`、`p_value`（両側）、
`ci_lower`、`ci_upper`、`within`、`between`、`relative_increase`、`fraction_missing`。

## 特異項目機能（DIF）

1 次元の多母集団モデルが対象（[ガイド 9 節](guide.ja.md#特異項目機能dif)）。符号は焦点群 − 参照群。
検定はすべて全群にわたる総括検定。

### `dif_screen`

```text
dif_screen(spec, data, *, group, items=None, anchor_items=None, strategy="all_others",
           test="likelihood_ratio", params=None, p_adjust="BH", alpha=0.05, max_iter=10,
           method=None, quadrature=None, se=None, item_names=None,
           progress=True) -> DIFScreenResult
```

全項目の DIF をスクリーニングし、アンカーを純化する。モデルは `spec` から作る（`spec` の `equal_across_groups()` は
置き換える）。検定しない項目と `params` 以外のパラメタは群間で等値、検定する項目の `params` は手順に応じて等値か自由。
自由な検定項目の集合を $F$ とすると、項目 $i$ は $F\cup\{i\}$ と $F\setminus\{i\}$ の比較（尤度比、または
$F\cup\{i\}$ の推定の Wald 統計量）で検定する。各ラウンドで全検定項目の最新の $p$ を補正し、補正後 $p<$ `alpha`
を検出とする。

| `strategy` | 手順 | mirt の `DIF(scheme = )` |
|---|---|---|
| `"all_others"` | 全検定項目を制約して 1 ラウンド。各項目を他の全項目をアンカーとして検定する | 完全不変モデルからの `"drop"` |
| `"sequential_free"` | 1 ラウンド目は `"all_others"` と同じ。以後、検出された項目を自由にして他の項目を検定し直し、検出結果が変わらなくなるまで繰り返す | `"drop_sequential"` |
| `"sequential_constrain"` | アンカー（`anchor_items` が必要）から、検定項目をすべて自由にして始める。以後、検出されなかった項目を制約し、検出された項目を検定し直し、検出結果が変わらなくなるまで繰り返す | `"add_sequential"` |

| 引数 | 説明 |
|---|---|
| `spec` | 1 次元の多母集団 `Model`（焦点群の潜在分布は通常 `Normal.free()`）。事前分布と `equal_across_items()` は不可 |
| `data`, `group` | 反応と群ラベル |
| `items` | 検定する項目（既定: `anchor_items` 以外の全項目） |
| `anchor_items` | 常に群間で等値で、検定しない項目（どちらの引数にもない項目もアンカー） |
| `strategy` | 上の表を参照 |
| `test` | `"likelihood_ratio"`（検定ごとに 2 回の推定、キャッシュする）または `"wald"`（検定ごとに標準誤差つきの推定 1 回。`"sequential_constrain"` ではラウンドごとに 1 回） |
| `params` | 検定する内部パラメタ（既定: 全部）。項目が持たない名前はその項目では無視する |
| `p_adjust` | 検定項目にわたる補正。`"BH"`（既定）、`"holm"`、`"none"` |
| `alpha` | 補正後 $p<$ `alpha` で検出（mirt の数値の `seq_stat`） |
| `max_iter` | 逐次戦略の最大ラウンド数（mirt の `max_run` − 1） |
| `method`, `quadrature` | すべての推定の設定 |
| `se` | 最終モデル（と Wald 検定の推定）の標準誤差（`None` なら `"oakes"`） |
| `item_names` | `data` が配列のときの列名 |
| `progress` | 実行中のラウンドと推定を標準エラー出力に表示する（既定 `True`） |

**戻り値**: [`DIFScreenResult`](#difscreenresult)。

**例外**: 単一群や多次元のモデル、事前分布、項目間の等値制約、未知の項目や重なる項目、`params` を
1 つも持たない項目、`"sequential_constrain"` でアンカーがない、不正なオプションでは `SpecificationError`。手順の途中の
モデルが識別できない（例: 全項目が検出された）と `IdentificationError`。

**警告**: 逐次戦略が `max_iter` ラウンドで同じ検出結果を繰り返さなかったら `ConvergenceWarning`。

**例**

```python
screen = fp.dif_screen(mg_spec, data_mg, group=group, strategy="sequential_free")
print(screen.table.round(3))
print(screen.flagged_items, screen.anchor_items)
```

### `DIFScreenResult`

`dif_screen()` が返す frozen dataclass。

| 属性 | 型 | 説明 |
|---|---|---|
| `table` | DataFrame | 検定項目ごとに 1 行: `item`, `x2`, `df`, `p`, `adj_p`, `flagged`, `converged`。`"all_others"` では唯一のラウンドの検定。逐次戦略では最終的なアンカーに対する各項目の検定（その項目を自由にしたモデルと制約したモデルの比較、他の項目は最終モデルのとおり。検出された項目は mirt の最終出力と同じ）。`adj_p` は表にわたって補正する。`flagged` は手順の判定 |
| `flagged_items`, `anchor_items` | list[str] | 検出された項目と、それ以外の全項目（最終モデルで群間で等値） |
| `history` | DataFrame | ラウンドと検定項目ごとに 1 行: `round`, `item`, `retested`, `x2`, `df`, `p`, `adj_p`, `flagged`（検定し直さなかった項目は最新の統計量のまま） |
| `fit` | `FitResult` | 最終モデル。検出された項目の検定したパラメタを群間で自由にしたもの |
| `strategy`, `test` | str | 使ったオプション |
| `n_rounds`, `converged` | int, bool | 検定のラウンド数と、検出結果が繰り返したか |

### `dif_effect_sizes`

```text
dif_effect_sizes(result, *, data=None, group=None, focal=None, items=None, density="focal",
                 item_names=None) -> DataFrame
```

推定した 1 次元の多母集団モデル（`FitResult` か、`fit` を使う `DIFScreenResult`）の効果量を、各焦点群と参照群
（第 1 群）の間で求める。$D_j(\theta)=E_{fj}(\theta)-E_{rj}(\theta)$ を期待項目得点の差、$w_q$ を推定時の格子上の焦点群
（または参照群）の推定潜在分布の重みとすると:

| 列 | 定義 | mirt |
|---|---|---|
| `signed_difference` | $\sum_qw_qD_j(\theta_q)$（Chalmers, 2018） | `DRF(DIF = TRUE, best_fitting = TRUE)` の `sDIF` |
| `unsigned_difference` | $\sum_qw_q\lvert D_j(\theta_q)\rvert$ | `uDIF` |
| `expected_score_standardized_difference`（`data` あり） | 焦点群の回答者の EAP での $E_{fj}(\hat\theta_i)$ と $E_{rj}(\hat\theta_i)$ の Cohen の $d$（Meade, 2010） | `empirical_ES()` の `ESSD` |
| `rmsd_reference`, `rmsd_focal`（`data` あり） | 群のデータの事後期待項目得点 $\hat E_{gj}$ による $\big(\sum_qw_{gq}(\hat E_{gj}(\theta_q)-E_{gj}(\theta_q))^2\big)^{1/2}$（期待得点の RMSD; Köhler, Robitzsch & Hartig, 2020） | `RMSD_DIF(probfun = FALSE)` |

RMSD は各群のパラメタがその群に合うかを測るので、群間で等値なパラメタの項目（不変モデル）に使う。項目の行の後に、
焦点群ごとに `level="test"`、`item="test"` の行があり、`items` にわたって合計した期待得点を使う: 符号つき・符号なしの
DTF（`DRF(DIF = FALSE)`）と期待テスト得点の標準化差（`ETSSD`。RMSD は NaN）。

| 引数 | 説明 |
|---|---|
| `result` | `FitResult` または `DIFScreenResult` |
| `data`, `group` | 推定に使った反応と群ラベル（データに基づく列が加わる） |
| `focal` | 焦点群（既定: 第 1 群以外の全群） |
| `items` | 項目（既定: 全項目）。テストの行はこれらにわたって合計する |
| `density` | `"focal"`（既定）または `"reference"`: 差を重み付ける潜在分布 |
| `item_names` | `data` が配列のときの列名 |

**戻り値**: `group`（焦点群）, `level`（`"item"` / `"test"`）, `item`, `signed_difference`, `unsigned_difference`、
`data` を渡すと `expected_score_standardized_difference`, `rmsd_reference`, `rmsd_focal` 列の `DataFrame`。

**例外**: 単一群や多次元の推定、（`data` を渡したときの）ウェイトつき推定とテストレットのコピュラのあるモデル、未知の群や項目、参照群を
焦点群に指定、`group` のない `data` では `SpecificationError`。

**例**

```python
print(fp.dif_effect_sizes(screen, data=data_mg, group=group).round(3))
```

## 射影 IRT

### `project`

```text
project(result, data, *, method="MML", factor=None, item_names=None, weights=None,
        se="oakes") -> FitResult
```

多次元モデルを 1 つの因子に射影する（[ガイド](guide.ja.md#射影-irt)）。各項目の反応関数から他の因子を積分で消し、
$\bar P_j(y\mid\theta_f)=\int P_j(y\mid\theta_f,\boldsymbol\theta_{-f})\,g(\boldsymbol\theta_{-f}\mid\theta_f)\,d\boldsymbol\theta_{-f}$
（Ip, 2010）、それを同じ型の 1 次元の項目で近似する。双因子 2PL と GRM で mirt の `pirt()` と照合済み（すべての方法の推定値と標準誤差）。3PL・4PL 項目の漸近線 `g`・`u` は親モデルの値に固定して引き継ぐ。

| 引数 | 型 | 説明 |
|---|---|---|
| `result` | `FitResult` | 傾きが自由な項目（Rasch・PCM 以外）と `Normal` 潜在分布をもつ 1 群の多次元モデル。双因子、2 層、確認的（`with_factors()`）。閉じた式は 2PL・3PL・4PL・GRM のみ、`"MML"` は GPCM・名義・ユーザー定義項目も可 |
| `data` | DataFrame / array-like | `result` を推定したときの反応 |
| `method` | `"MML"` / `"logistic_kernel"` / `"normal_ogive"` | `"MML"`（既定。Chalmers, Falk & Reise, 2026。mirt `estimator = "MML"`）: 親モデルの期待度数表を他の因子について合計し、各項目をその表に 1 回当てはめる。`"logistic_kernel"`（Ip, 2010。mirt `"LKA"`）と `"normal_ogive"`（Stucky, Thissen & Edelen, 2013。mirt `"FA"`）: 閉じた式 $a^*=s\,\mathbf a^\top\boldsymbol\Phi_{\cdot f}$、$d^*_k=s\,d_k$、$s=(1+c^2v)^{-1/2}$（$c=16\sqrt3/(15\pi)$ または $1/1.702$、$v$ は $\theta_f$ を与えたときの他の因子の部分の分散） |
| `factor` | str, 任意 | 射影先の因子（mirt `project`）。既定は最初の因子（双因子モデルの一般因子）。双因子・2 層モデルでは主因子、確認的モデルでは任意の因子。平均 0、分散 1 であること |
| `item_names` | list[str], 任意 | `data` が配列のときの列名 |
| `weights` | array-like, 任意 | 親モデルの推定に使った標本ウェイト（ウェイト付きの親では必須、そうでなければ指定不可。親のものと一致すること）。ウェイト付き E ステップから周辺表を作るので、`"MML"` は重み付き目的関数を最大化し（標準誤差は度数ウェイトで有効。`fit()` と同じく `FlexpyirtWarning` で知らせる）、`loglik` も重み付きになる |
| `se` | `"oakes"` / `"complete"` / `"hessian"` / `None` | `"MML"`: Oakes の恒等式（交差項は射影モデルから。既定、mirt の `pirt()` の既定）、期待度数表を固定した情報量（`"complete"`）、射影モデルの観測情報量（`"hessian"`、mirt `"Richardson"`）の逆行列。閉じた式: `None` 以外は親モデルの共分散からのデルタ法（親に共分散がなければなし）。`None` で計算しない |

**戻り値**: 親モデルの 1 次元グリッド上で $N(0,1)$ の 1 次元 [`FitResult`](#fitresult)。得点推定、情報量、図、JSON に使える。
すべてのパラメタは（親で固定されていても）既定の 1 次元モデルと同じ自由・固定になる。
`loglik` は射影モデルでの `data` の周辺対数尤度（最大化した値ではない）。`se_method` は `"projection_oakes"`、
`"projection_complete"`、`"projection_hessian"`、`"projection_delta"` のいずれかで、標準誤差を計算しないとき
（`se=None`、または親モデルに共分散行列がない閉じた式）は `None`。`n_iter` は 0、`history` は空。事前分布は捨てる。

**例外**: `SpecificationError`（1 次元、多群、`Normal` 以外の親モデル。テストレットのコピュラのある親モデル。回転した探索的モデル。親のものと一致しない `weights`。
特殊因子や存在しない因子。平均 0・分散 1 でない射影先。傾きが固定の項目。閉じた式での 2PL・3PL・4PL・GRM 以外の項目モデル。不明な `method` や `se`）。

**警告**: `"MML"` のニュートン反復が収束しなければ `ConvergenceWarning`。

**例**

```python
projected = fp.project(res_bf, data_bf)
print(projected.items[["item", "a", "d"]].round(3))
print(projected.score(data_bf).head().round(3))
```

## 尺度リンキング

### `link`

```text
link(source, target, *, items=None, method="stocking_lord", symmetric=False,
     transformation="diagonal", nodes=None, weights=None, source_group=None,
     target_group=None, tol=1e-10, max_iter=200, loss="squared", power=1.0,
     smoothing=1e-3, huber_scale=0.03, item_weights=None) -> LinkResult
```

別々に推定した `source`（新フォーム）尺度を、共通項目を通じて `target`（基準フォーム）尺度へ結ぶ
線形変換 $\theta^* = A\theta + B$（$A > 0$）の係数 $(A, B)$ を推定する（[ガイド 15 節](guide.ja.md#15-尺度リンキング)、
[理論](theory.ja.md)）。2PL・3PL・4PL・GRM・GPCM・名義反応モデルと 2PL + GPCM 混在・2PL + 名義混在の共通項目について
R の独立な実装と照合済みで、Rasch・PCM は同じカーネルを共有し単体テストでのみ確認している。因子数 $D > 1$ が同じ
確認的モデル（`Model.with_factors`。因子は位置で対応させる）は
$\boldsymbol\theta^* = \mathbf A\boldsymbol\theta + \boldsymbol\beta$ で結び、同じ目的関数を直積格子の上で使う
（2 因子・3 因子の 2PL と 2 因子の GRM について R と照合済み）。Newton 最適化と Ogasawara (2001) のデルタ法
標準誤差の微分は JAX の自動微分で計算する。SE は独立な推定を仮定し（1 つの多母集団推定を `source` と `target` の
両方に使うときは同時共分散を使う）、求積重みを固定し、収束しないときは報告しない。回転した探索的モデルの推定結果
（[`FitResult.rotate`](#fitresultrotate)）は `vcov` に傾きを含まないので、このときも SE は報告しない（NaN）。
SE が要るときは回転前の推定結果をリンクする。

| 引数 | 型 | 説明 |
|---|---|---|
| `source` | `FitResult` | 新フォーム側の推定結果 |
| `target` | `FitResult` | 基準フォーム側の推定結果（因子数は `source` と同じ） |
| `items` | iterable[str] / Mapping[str, str], 任意 | 共通項目（既定 `None`: 名前が一致する全項目）。項目名が異なるときは `{source_item: target_item}` の辞書。共通ペアは同じ項目カーネル・カテゴリ数でなければならない |
| `method` | `"stocking_lord"` / `"haebara"` / `"precision_weighted"` | 目的関数: Stocking & Lord (1983) の TCC 二乗差（既定）または Haebara (1980) のカテゴリ曲線二乗差（多値拡張: Kim & Lee, 2006）。`"precision_weighted"`（van der Linden & Barrett, 2016; Barrett & van der Linden, 2019）は曲線を比べない。共通項目ごとに $u_j=a_j^{\text{src}}/a_j^{\text{tgt}}$ と $v_j=b_j^{\text{tgt}}-u_jb_j^{\text{src}}$ を求め、$1/\mathrm{SE}^2$（推定結果の `vcov` にデルタ法を適用）を重みにして平均する。段階反応・一般化部分採点の項目はカテゴリ境界・ステップごとに $v_{jk}$ を 1 つ与え、項目内では一般化最小 2 乗（$\hat\Sigma_j^{-1}\mathbf 1$）で合わせる。使えるのは 2 値・段階反応（GRM）・一般化部分採点（GPCM・PCM）の共通項目、1 因子、標準誤差のある推定結果で、`symmetric`・`nodes`・`weights`・`tol`・`max_iter` は使わない。SE は重みを固定し、共通項目の推定値の共分散をすべて使って求める |
| `symmetric` | bool | `True` で逆方向の二乗差を加えた対称版（Kim & Lee, 2006）。既定 `False` |
| `transformation` | `"diagonal"` / `"orthogonal"` / `"oblique"` | 因子数 $D > 1$ のときの $\mathbf A$ の族（1 因子では効果がない）。`"diagonal"`（既定）は $\operatorname{diag}(A_m)$、$A_m > 0$ で、同じ確認的構造で推定した 2 つの結果のあいだの変換。`"orthogonal"` は拡大と回転の積 $k\,\mathbf R$（Li & Lissitz, 2000）。`"oblique"` は $\det\mathbf A > 0$ の任意の行列（Oshima, Davey & Lee, 2000）。鏡映は含まない |
| `nodes` | 配列, 任意 | 求積節点 $\theta_q$。1 次元、または因子数 $D > 1$ では形状 `(Q, D)`（既定: `target` 群の推定格子、`symmetric=True` の逆方向は `source` 群の格子） |
| `weights` | 1 次元配列, 任意 | 非負の重み（和が 1 になるよう正規化。既定: 推定済み潜在分布の重み、`nodes` のみ指定時は一様重み） |
| `source_group`, `target_group` | str, 任意 | 多母集団 `FitResult` から結ぶ群を選ぶための群名 |
| `tol` | float | $\|\nabla F(A, B)\|_\infty$ の収束許容誤差（既定 `1e-10`） |
| `max_iter` | int | Newton 最大反復回数（既定 `200`。ロバストな損失では段階ごと） |
| `loss` | `"squared"` / `"power"` / `"pseudo_huber"` | Haebara 規準の、各カテゴリ曲線の差 $d$ にかける損失（[ロバストな Haebara リンキング](guide.ja.md#ロバストな-haebara-リンキング)）。`"squared"`（既定）は $d^2$、`"power"` は $(d^2+\varepsilon)^{p/2}$、`"pseudo_huber"` は $2\delta^2(\sqrt{1+(d/\delta)^2}-1)$。ロバストな損失は `method="haebara"` のときだけ |
| `power` | float | `loss="power"` の $p\in(0,2]$（既定 `1.0`） |
| `smoothing` | float | `loss="power"` の $\varepsilon>0$（既定 `1e-3`） |
| `huber_scale` | float | `loss="pseudo_huber"` の $\delta>0$（既定 `0.03`） |
| `item_weights` | Mapping[str, float], 任意 | Haebara の目的関数での共通項目（`source` の項目名）の重み $\omega_j\ge0$。どの `loss`、どの因子数でも使える。書かなかった項目の重みは 1 で、重み 0 の項目は除かれる。`method="haebara"` が要る。重み全体を定数倍すると `criterion` は変わるがリンクは変わらない（`tol` と `grad_norm` は、目的関数をいちばん大きい重みで割ったものについての値）。標準誤差では重みを既知の数として扱う |

**戻り値**: [`LinkResult`](#linkresult)

**例外**: `SpecificationError`（`FitResult` 以外、因子数の不一致、双因子・two-tier の結果、ユーザー定義の項目モデル、群指定のない
多母集団結果、共通項目なし、共通項目でのカーネル・カテゴリ数不一致、不正な引数・格子・重み、`"haebara"` 以外の方法での `item_weights`、共通項目でない項目・負の値・すべて 0 の `item_weights`。`"precision_weighted"` では
ほかに、名義反応などの対応しない共通項目、`vcov` のない推定結果、両方の推定で傾きを固定した共通項目と推定した共通項目の混在、$A\le0$）。

**警告**: `grad_norm <= tol` に達する前に `max_iter` に到達したとき `ConvergenceWarning`。回転した推定結果のために
標準誤差を報告しないときと、推定が発散して共通項目の共分散行列が使えないとき `FlexpyirtWarning`。後者の警告は項目名を
挙げる。係数と標準誤差は計算したまま返すが、標準誤差は信用できない
（[発散した共通項目](guide.ja.md#発散した共通項目)）。推定結果の共分散行列全体が有限でないときと、収束しても標準誤差を
計算できないときと、$A$ の標準誤差が $A$ を超えるとき（1 因子）も `FlexpyirtWarning`。収束しないときは、推定で傾きが
決まっていない共通項目の名前も `FlexpyirtWarning` で挙げる（1 因子）。

**例**

```python
form_x = fp.fit(spec, data_mg[group == "ref"])
form_y = fp.fit(spec, data_mg[group == "focal"])

linked = fp.link(form_y, form_x)
print(linked.summary())
print(linked.A, linked.B, linked.A_se, linked.B_se)
print(linked.items.round(3).head())
print(linked.transform_theta(np.array([-1.0, 0.0, 1.0])))
```

### `LinkResult`

`link()`、`link_chain()`、`LinkResult.inverse()`、および `link_multiple()`（`MultipleLinkResult.links`）の戻り値。変更不可。

| 属性・メソッド | 型 | 説明 |
|---|---|---|
| `A`, `B` | float / ndarray | 線形リンキング係数（$\theta^* = A\theta + B$, $A > 0$）。因子数 $D > 1$ では `(D, D)` 行列 $\mathbf A$ と `(D,)` ベクトル $\boldsymbol\beta$ |
| `A_se`, `B_se` | float / ndarray | 陰関数定理によるデルタ法標準誤差（Ogasawara, 2001）。計算できない場合は NaN。形は `A`・`B` と同じ（対角の $\mathbf A$ の構造的な 0 では 0） |
| `vcov` | ndarray / None | `(A, B)` の漸近共分散行列 `(2, 2)`。因子数 $D > 1$ では `(A.ravel(), B)` の `(D*D + D, D*D + D)` 共分散行列で、階数は高々変換の自由パラメタ数。自由な共通項目がある側で `se=None`、全共通パラメタが固定、回転した探索的モデルの推定結果、リンクが収束していない、または $H_{cc}$ が正定値でない場合は `None` |
| `criterion` | float | `(A, B)` での最小化された目的関数値（`"precision_weighted"` と `link_multiple()` のモーメント法では NaN） |
| `method` | `"stocking_lord"` / `"haebara"` / `"precision_weighted"` / `"mean_mean"` / `"mean_geometric_mean"` / `"likelihood"` / `"independent_likelihood"` / `"joint_haebara"` | 使用した方法（後の 5 つは `link_multiple()` だけ） |
| `symmetric` | bool | 対称版かどうか |
| `transformation` | `"diagonal"` / `"orthogonal"` / `"oblique"` | $\mathbf A$ の族（1 因子では常に `"diagonal"`） |
| `converged` | bool | `grad_norm <= tol` を満たしたか |
| `n_iter` | int | 実行した Newton 反復回数 |
| `grad_norm` | float | `(A, B)` での $\|\nabla F(A, B)\|_\infty$ |
| `loss` | `"squared"` / `"power"` / `"pseudo_huber"` | Haebara 規準の損失（`"haebara"` と、`link_multiple()` の `"joint_haebara"`。ほかの方法では `"squared"`） |
| `loss_parameters` | dict | `{"power": p, "smoothing": eps}` または `{"huber_scale": delta}`。`"squared"` では空 |
| `item_weights` | dict | 共通項目ごとの重み（指定しなかったときは空で、どれも 1） |
| `common_items` | tuple[str, ...] | 共通項目として使用した `source` 側の項目名（`inverse()` の後は空） |
| `item_constants` | DataFrame / None | `method="precision_weighted"` のときだけ。位置の推定値ごとに 1 行（2 値の項目は 1 行、段階反応・GPCM の項目はカテゴリ境界・ステップごとに 1 行）で、`item`・`location`（$k$）、項目の定数 `u` と位置の `v`、その標準誤差 `u_se`・`v_se`、精度による重みの割合 `u_weight`・`v_weight`。`v_weight` は行について、`u_weight` は項目について和が 1（`u` の列は項目の行で繰り返される）。相関の強い項目の中では `v_weight` が負になりうる。ほかの方法と `inverse()` のあとは `None` |
| `items` | DataFrame | `source` の全項目を基準尺度へ変換した表（`item`, `model`, `common`、内部の傾き–切片パラメタと表示用 IRT 閾値 `b` / `bk`）。そのまま `Model.fix_from()` に渡せる |
| `transform_theta(theta)` | scalar / ndarray / Series / DataFrame | 能力値を $\theta^* = A\theta + B$ で変換（採点 DataFrame の `theta` と全 `pv1..` 列。`se` は $A\,\mathrm{se}$ でリンキング誤差を含まない）。因子数 $D > 1$ では `theta_<因子>`・`pv<m>_<因子>` 列、または最後の軸の長さが $D$ の配列。`se_<因子>` は対角の $\mathbf A$ では定数倍、それ以外では NaN |
| `inverse()` | `LinkResult` | ちょうど逆のリンク（目標の尺度から元の尺度へ）: $(1/A,\,-B/A)$。標準誤差は同じ微分からデルタ法で求める。`items` は目標の項目を元の尺度に変換したもの。$D > 1$ 因子では $(\mathbf A^{-1},\,-\mathbf A^{-1}\boldsymbol\beta)$。`link(target, source)` と違い、目的関数を最小化し直さない |
| `summary(*, digits=4)` | str | 読みやすいテキスト要約（Jupyter では `_repr_html_()` で HTML 表示） |

### `link_chain`

```text
link_chain(links) -> LinkResult
```

連続するリンク $\theta_{k+1}=A_k\theta_k+B_k$（それぞれ `link(fit_k, fit_{k+1})` の結果で、あるリンクの目標の
推定結果と群が次のリンクの元になる）を、最初のフォームから最後のフォームへの 1 つのリンクにまとめる:
$A=\prod_kA_k$、$B=A_K(\cdots(A_2B_1+B_2)\cdots)+B_K$（Kolen & Brennan, 2014, §6.4）。標準誤差はすべてのフォームの
項目パラメタについてのデルタ法による。途中のフォームは 2 つのリンクに入り、その共分散行列がリンク間の相関を生む
（Battauz, 2013。`equateIRT::chainec()` と同じ）。結果は `irt_equate()` や `transform_theta()` に使える
`LinkResult` で、`criterion` は NaN、`converged` はすべてのリンクが収束したときだけ真、`n_iter` はリンクの合計、`grad_norm` は最大、`method`・`symmetric`・`loss`・`item_weights`・`common_items` は最初のリンクのもの、`items` は最初のフォームの
項目を最後のフォームの尺度に変換したもの。equateIRT の `chainec()` と照合済み。確認的多次元モデルのリンク（因子数がすべて
同じもの）は $\mathbf A=\mathbf A_K\cdots\mathbf A_1$、$\boldsymbol\beta=\mathbf A_K(\cdots(\mathbf A_2\boldsymbol\beta_1+
\boldsymbol\beta_2)\cdots)+\boldsymbol\beta_K$ とまとめる。連鎖の `transformation` は、リンクが共通ならそれ、そうでなければ
`"oblique"`。その標準誤差は計算全体の数値微分で確かめてある（比べられる R の実装はない）。

**例外**: `SpecificationError`（リンクが 2 つ未満、`link()` の結果でないリンク、因子数の違うリンク、つながらないリンク）。

**例**

```python
chain = fp.link_chain([fp.link(form_y, form_x), fp.link(form_x, res)])
print(chain.A, chain.B)
```

### `link_multiple`

```text
link_multiple(results, *, base=0, method="haebara", transformation="diagonal", items=None,
              groups=None, nodes=None, weights=None, tol=1e-10, max_iter=200,
              loss="squared", power=1.0, smoothing=1e-3, huber_scale=0.03,
              item_weights=None) -> MultipleLinkResult
```

別々に推定した複数のフォームを、基準フォームの尺度に同時にリンクする: 全フォームの係数 $(A_t,B_t)$
（$\theta_{\text{base}}=A_t\theta_t+B_t$）を、すべての共通項目から同時に推定する（多重等化係数; Haberman, 2009; Battauz,
2017）。項目は名前で対応づけ、2 つ以上のフォームにある項目が共通項目。つながっていればどんなリンク計画でもよく、循環も
含む。

| `method` | 係数 |
|---|---|
| `"haebara"`（既定）、`"stocking_lord"` | 各フォームの共通項目パラメタを基準尺度に移して平均した合成パラメタ $a_j^*=\operatorname{mean}_t(a_{jt}/A_t)$、$b_j^*=\operatorname{mean}_t(A_tb_{jt}+B_t)$ を作り、各フォームの項目反応曲線（Haebara）または共通項目のテスト特性曲線（Stocking–Lord）を、そのフォームの尺度上で合成パラメタのものと比べ、フォームについての和を最小化する |
| `"mean_geometric_mean"` | $\log a_{jt}=\log\alpha_j+\log A_t$ の最小二乗（Haberman, 2009）、続いて $A_tb_{jt}=b_j-B_t$ の最小二乗 |
| `"mean_mean"` | 各項目と各フォームについての和が合うように $a_{jt}=\alpha_jA_t$ を当てはめ（Battauz, 2017）、$B_t$ は上と同じ |
| `"likelihood"`、`"independent_likelihood"` | 推定値を精度で重み付けする（Battauz, 2017）。共通項目の推定値 $\hat\gamma=(\hat a_{jt},\hat b_{jt})$（$b_{jt}=-d_{jt}/a_{jt}$）が、$a_{jt}=A_t\alpha_j$、$b_{jt}=(\beta_j-B_t)/A_t$ のまわりに、推定値の共分散行列 $\mathbf V$（各推定結果の `vcov` から求める）で正規分布すると考える。基準尺度上の項目パラメタ $(\alpha_j,\beta_j)$ は一般化最小二乗で消去し、残差の $\mathbf r^\top\mathbf W\mathbf r$ を最小にする係数を求める。`"likelihood"` は $\mathbf W=\mathbf V^{-1}$（プロファイル尤度。同じフォームの推定値どうしの相関も考慮する）。`"independent_likelihood"` は分散だけを使う（$\mathbf W=\operatorname{diag}(\mathbf V)^{-1}$） |
| `"joint_haebara"` | 基準尺度上の共通項目パラメタ $(a_j,d_j)$ を、平均で作らずに係数と同時に推定する（Robitzsch, 2020）。各フォームの項目反応曲線を、そのフォームの尺度上で $(a_jA_t,\,d_j+a_jB_t)$ の曲線と比べる。ロバストな `loss` を使えるのはこの方法だけ |

| 引数 | 型 | 説明 |
|---|---|---|
| `results` | `FitResult` のリストまたは辞書 | 各フォームの推定結果（因子数はすべて同じ）。リストなら `form1`、`form2`、… と名づけ、辞書ならそのキー |
| `base` | int / str | 基準フォーム（$A=1$、$B=0$）: 位置または名前（既定 0） |
| `transformation` | `"diagonal"` / `"orthogonal"` / `"oblique"` | $D>1$ 因子での $\mathbf A_t$ の族（`link()` と同じ）。1 因子では効果なし |
| `items` | str のリスト | 使う共通項目（それぞれ 2 つ以上のフォームにある）。既定は 2 つ以上のフォームにある全項目 |
| `groups` | str / None のリスト | 多母集団の推定結果での各フォームの群 |
| `nodes`, `weights` | 配列 | 目的関数の方法での、各フォーム自身の尺度上の求積（全フォームで共通。$D>1$ 因子では形 `(Q, D)`。重みの既定は一様）。既定は各フォームの推定した潜在分布 |
| `tol`, `max_iter` | float, int | $\|\nabla F\|_\infty$ についての Newton の許容値と反復の上限（尤度に基づく方法では、目的関数をいちばん大きい重みで割ったものについての許容値。ロバストな損失では段階ごと） |
| `loss`, `power`, `smoothing`, `huber_scale` | | `"joint_haebara"` の曲線の差の損失。[`link()`](#link) と同じ。ほかの方法は `"squared"` だけ |
| `item_weights` | Mapping, 任意 | `"joint_haebara"` での共通項目の重み。全フォーム共通の `{item: weight}` か、`{form: {item: weight}}`。書かなかったものの重みは 1。どの共通項目も 2 つ以上のフォームで正の重みが要る。sirt は項目の重みを、それを含むフォームについての和が 1 になるよう直すが、ここでは与えたまま使う |

共通項目は 2 値（2PL、Rasch、3PL、4PL。漸近線はフォームごとのものを使う）。ほかの項目はどの組み込みモデルでもよい。
標準誤差は全フォームの項目パラメタについてのデルタ法（Ogasawara, 2001）で、各推定結果の `vcov` と組み合わせる。
`equateMultiple::multiec()` と照合済み。

**尤度に基づく方法。** はじめの 4 つの方法は、どの共通項目にも同じ重みを与え、共分散行列は標準誤差にしか使わない。
`"likelihood"` と `"independent_likelihood"` は係数の推定にも共分散行列を使うので、パラメタの推定精度が低い項目ほど
係数への影響が小さくなる。どのフォームにも `vcov` が要り（標準誤差つきで推定する）、どの共通項目も傾きと切片が自由で
なければならない。したがって傾きを固定した Rasch 項目は受け付けない。`"likelihood"` はさらに、共通項目パラメタの共分散行列が
正定値であることが要る（共通項目の間に等値制約があると満たさない。そのときは `"independent_likelihood"` を使う）。
3PL・4PL の漸近線は積分して消す。`nodes` / `weights` は受け付けない。`criterion` は最小化した重み付き残差平方和。
標準誤差は重み行列を固定して求める。共通項目のパラメタがどのフォームでも同じなら 1 次まで正しい
（`equateMultiple::multiec()` の `obsinf = FALSE` と同じで、どちらの方法もこれと照合済み）。小標本では、equateMultiple の
既定（観測情報量の逆行列）と数 % 違うことがある。

**自由な項目パラメタ。** `"haebara"` は各フォームをフォームについての平均と比べるので、1 つのフォームでドリフトした項目は、
平均そのものを動かす。`"joint_haebara"` とロバストな損失（`"power"` か `"pseudo_huber"`）では、そうした項目がそのフォームで
共通のパラメタと食い違ってよく、係数をあまり動かさない。`loss="squared"` では 2 つの方法の係数は近いが、等しくはない。
どのフォームのどの項目も 1 回数える。`sirt::linking.haebara()` と照合済み。標準誤差は、共通項目パラメタを推定することも
含む。`power` が 1 より小さいと目的関数は凸でなく、結果は二乗の解から到達した最小である。

**多次元のフォーム。** $D>1$ 因子の確認的モデル（因子は位置で対応づける）は、`"haebara"` または `"stocking_lord"` で
$\boldsymbol\theta_{\text{base}}=\mathbf A_t\boldsymbol\theta_t+\boldsymbol\beta_t$ とリンクする。合成パラメタの傾きは
$\mathbf A_t^{-\top}\mathbf a_{jt}$ の平均、位置は各項目の超平面 $\mathbf a_{jt}^\top\boldsymbol\theta+d_{jt}=0$ の原点に
いちばん近い点を基準尺度に移した平均で、1 因子では上の方法になる。比べられる参照実装はない: 1 因子への帰着
（equateMultiple の結果）、既知の変換の正確な復元、基準フォームの選び方についての不変性、標準誤差の数値微分で確かめてある。

**例外**: `SpecificationError`（フォームが 2 つ未満、因子数の違うフォーム、双因子・二層モデル、ユーザー定義の項目モデル、$D>1$ 因子での
`"haebara"`・`"stocking_lord"` 以外の方法、`nodes` なしの `weights`、未知の基準・方法・変換・群、2 値でない
共通項目や 2 つのフォームで項目モデルの違う共通項目、共通項目でつながっていないフォーム。尤度に基づく方法では、
`vcov` のないフォーム、傾きか切片を固定した共通項目、正定値でない共分散行列。`"joint_haebara"` 以外の方法でのロバストな損失や `item_weights`。未知のフォームや項目を指す、負の値を含む、正の重みを持つフォームが 2 つ未満の項目を残す、またはフォームのつながりを切る `item_weights`）。

**警告**: 目的関数の方法か尤度に基づく方法が収束しないと `ConvergenceWarning`。回転した探索的モデルのフォームがあるとき
（[`link`](#link) と同じ）と、`"joint_haebara"` が狭義の最小でない点で止まったときは、標準誤差が NaN になり、
`FlexpyirtWarning`。[`link`](#link) と同じく、共通項目の共分散行列が使えないとき、標準誤差を計算できないとき、$A$ の標準誤差が $A$ を超えるときも
`FlexpyirtWarning`（項目を精度で重み付けする、尤度に基づく方法を除く）。`"mean_mean"` と `"mean_geometric_mean"` では、
共通項目の傾きが発散して係数そのものが誤りになるときも出す。

**例**

```python
multiple = fp.link_multiple({"x": form_x, "y": form_y, "pooled": res}, base="x")
print(multiple.constants.round(3))
print(multiple.between("y", "pooled").A)
```

### `MultipleLinkResult`

`link_multiple()` の戻り値。変更不可。

| 属性・メソッド | 型 | 説明 |
|---|---|---|
| `forms`, `base` | tuple[str, ...], str | フォームの名前と基準フォーム |
| `method` | str | 使った方法 |
| `links` | dict[str, `LinkResult`] | 基準以外の各フォームから基準フォームの尺度へのリンク。`irt_equate()`、`inverse()`、`link_chain()` に使え、標準誤差は全フォームのパラメタを含む |
| `constants` | DataFrame | `form`、`A`、`A_se`、`B`、`B_se`（基準フォームは 1、0、SE 0）。$D>1$ 因子では `form`、`constant`（`A[i,j]`、`B[i]`）、`estimate`、`se` |
| `vcov` | ndarray / None | 基準以外のフォームの $A$、続いて $B$ の共分散（$D>1$ 因子では、基準以外の各フォームの `(A.ravel(), B)` を順に並べたもの）。標準誤差がなければ `None` |
| `transformation` | str | $\mathbf A_t$ の族（1 因子では `"diagonal"`） |
| `criterion`, `converged`, `n_iter`, `grad_norm` | | `LinkResult` と同じ（積率の方法では NaN、`True`、0、NaN） |
| `common_items` | tuple[str, ...] | リンクに使った項目 |
| `loss`, `loss_parameters` | str, dict | `"joint_haebara"` の損失とそのパラメタ。`LinkResult` と同じ |
| `item_weights` | dict | フォームごとの共通項目の重み `{form: {item: weight}}`（指定しなかったときは空） |
| `between(source, target)` | `LinkResult` | あるフォームから別のフォームの尺度へのリンク。`links` から組み立て、両者の相関を保つ |
| `summary(*, digits=4)` | str | 読みやすいテキスト要約 |

### `screen_common_items`

```text
screen_common_items(source, target, *, items=None, method="stocking_lord", symmetric=False,
                    loss="squared", power=1.0, smoothing=1e-3, huber_scale=0.03,
                    statistic="robust_z", threshold=None, purify=True, removal="largest",
                    min_items=2, max_iter=10, source_group=None,
                    target_group=None, progress=True) -> CommonItemScreeningResult
```

1 次元リンキングの共通項目に項目パラメータドリフトがないかを点検し、動いた項目を外してリンクし直す
（[ガイド 15 節](guide.ja.md#共通項目の点検)）。各段階で現在のアンカー集合について [`link`](#link) でリンクし、`source` の項目を
変換して（$a^* = a/A$、位置 $b^* = A\,b + B$）、共通項目ごとに傾きの対数比と位置の差の頑健 z（すべての共通項目にわたる
$(x - \mathrm{median}) / (0.74\,\mathrm{IQR})$、Huynh & Meyer, 2010）、変位 $|b^* - b^{\mathrm{tgt}}|$、`target` の推定済み格子上の
期待項目得点曲線の RMSD を計算する。位置は 2 値項目では困難度、GRM・GPCM・PCM の項目では表示用閾値の平均、名義項目では
$-d_{K-1}/((K-1)a)$。統計量が `threshold` を超える項目にフラグを立て、`purify=True` なら外してリンキングをやり直す
（Candell & Drasgow, 1988）。mirt の推定結果に対する素の R の再計算と照合済み（2PL、2PL + GRM + GPCM 混在）。

| 引数 | 型 | 説明 |
|---|---|---|
| `source`, `target` | `FitResult` | `source`（新）と `target`（基準）の尺度の 1 次元の推定結果 |
| `items` | iterable[str] / Mapping[str, str]、省略可 | 共通項目。`link()` と同じ |
| `method`, `symmetric` | | リンキングの方法。`link()` に渡す。`"stocking_lord"`（既定）、`"haebara"`、`"precision_weighted"`（標準誤差のある推定が要る。`symmetric` は使えない） |
| `loss`, `power`, `smoothing`, `huber_scale` | | 各段階のリンクの損失。[`link()`](#link) に渡す。ロバストな損失には `method="haebara"` が要る |
| `statistic` | `"robust_z"` / `"displacement"` / `"rmsd"` | 点検の統計量: $\max(\lvert z_a\rvert, \lvert z_b\rvert)$（既定）、$\lvert b^* - b^{\mathrm{tgt}}\rvert$、期待得点の RMSD |
| `threshold` | float、省略可 | 統計量がこれを超えるとフラグ（既定 1.645、0.3、0.1） |
| `purify` | bool | フラグの立った項目を外してリンクし直す（既定 `True`）。`False` は報告のみ |
| `removal` | `"largest"` / `"all"` | 各段階で統計量が最大のフラグ項目を外す（既定。同値なら項目順で先）か、フラグ項目をすべて外す |
| `min_items` | int | 除外の後に残すアンカー集合の最小の大きさ（既定 2） |
| `max_iter` | int | 除外の段階数の上限（既定 10） |
| `source_group`, `target_group` | str、省略可 | 多群の推定結果のときの群名 |
| `progress` | bool | 除外の段階と残った項目数を標準エラー出力に表示し、終わると要約行を表示する（既定 `True`）。結果は変わらない |

**戻り値**: [`CommonItemScreeningResult`](#commonitemscreeningresult)

**例外**: `SpecificationError`（`FitResult` でない・多次元の入力、不正なオプション、`link()` が拒否するもの）。

**警告**: フラグの立った項目を残したままループが止まったとき（`max_iter` を使い切った、または除外すると `min_items` を下回る）に
`ScreeningWarning`。`link()` からの `FlexpyirtWarning` と `ConvergenceWarning` は、該当する段階の番号を付けて 1 回ずつ出す
（段階 0 は全共通項目でのリンク）。

**例**

```python
screened = fp.screen_common_items(form_y, form_x)
print(screened.table.round(3))
print(screened.kept_items, screened.removed_items)
print(screened.link.A, screened.link.B)
```

### `CommonItemScreeningResult`

`screen_common_items()` が返す。変更不可。

| 属性・メソッド | 型 | 説明 |
|---|---|---|
| `table` | DataFrame | 最終のリンキングの下での共通項目ごとの行: `item`、`target_item`、`model`、`a_source`、`b_source`（変換後）、`a_target`、`b_target`、`log_ratio_a`、`difference_b`（$b^* - b^{\mathrm{tgt}}$）、`displacement`、`robust_z_a`、`robust_z_b`、`rmsd`、`statistic`、`flagged`、`kept`、`iteration_removed`（欠測可の整数） |
| `link` | `LinkResult` | 残した項目でのリンキング |
| `initial_link` | `LinkResult` | すべての共通項目でのリンキング |
| `kept_items`, `removed_items` | tuple[str, ...] | 残した項目と、外した順の除外項目（`source` の名前） |
| `flagged_items` | tuple[str, ...] | 最終のリンキングの下でフラグの立った項目 |
| `history` | DataFrame | 段階ごとの行: `iteration`、`n_items`、`A`、`B`、`criterion`、`converged`、`removed` |
| `statistic`, `threshold`, `removal`, `purify` | | 使ったオプション |
| `summary(*, digits=4)` | str | 読みやすいテキストの要約（Jupyter では `_repr_html_()` で HTML 表示） |

### `stack_screening_tables`

```text
stack_screening_tables(results) -> DataFrame
```

1 つの基準フォームに対して点検した複数の実施回の `table` を、`{実施回: CommonItemScreeningResult}` の対応から積む。先頭に
`administration`、`model` の後に最終の係数 `A`、`B` を置く。空の対応や点検の結果でない値には `SpecificationError`。

**例**

```python
reverse = fp.screen_common_items(form_x, form_y)
print(fp.stack_screening_tables({"y_to_x": screened, "x_to_y": reverse}))
```

## 探索的因子分析と回転

探索的な多次元モデルは [`Model.with_exploratory_factors`](#modelwith_exploratory_factors) と [`fit`](#fit) で
推定し、負荷量はあとで回転する。

#### `Model.with_exploratory_factors`

```text
model.with_exploratory_factors(n_factors, *, anchors=None) -> Model
```

全項目が全因子（`F1`…`FD`、2〜9 因子）に負荷し、潜在分布は $N(\mathbf 0,\mathbf I)$。回転は $D(D-1)/2$ 個の傾きを
階段形に 0 に固定して識別する（アンカー $i$ は $m>i$ で $a_{im}=0$）。既定のアンカーは最後の項目、その 1 つ前の項目、
…（mirt の `mirt(data, D)` と同じ）。`anchors` でほかの項目を指定できる。項目は `TwoPL`、`ThreePL`、`FourPL`、`GRM`、`GPCM`、`Nominal`。初期値は
ポリコリック相関と回転前の EFA から作る。推定後、各因子の傾きの和が正になるよう鏡映する。2〜3 因子は直積格子、
4〜6 因子は `Quadrature.qmc()`（6 因子は 16,384 点以上）、9 因子までは `Quadrature.adaptive_qmc()`（パターンごとの準モンテカルロ点）を使う。

**例**

```python
exploratory = spec.with_exploratory_factors(2)
res_efa = fp.fit(exploratory, data_2d, se=None)
print(res_efa.items[["item", "a1", "a2"]].round(3))
```

#### `FitResult.loadings`

```text
result.loadings(*, rotation="oblimin", se=False, **options) -> Loadings
```

探索的モデルの標準化負荷量 $\boldsymbol\lambda_j=(\mathbf a_j/1.702)/\sqrt{1+\lVert\mathbf a_j/1.702\rVert^2}$ を
[`rotate`](#rotate) で回転したもの（`rotation="none"` で回転前。mirt の `summary(fit, rotate = )`）。mirt と同じく、$K>2$ カテゴリの GPCM と名義反応の
項目の傾きには先に $\sqrt{(K-1)\,1.702}$ を、名義反応ではさらに $\max_k\mathrm{ak}_k/(K-1)$（最大の得点係数）をかける。`se=True` で
パターン負荷量と因子間相関のデルタ法の標準誤差を加える。`options` は `rotate` に渡す。

**例**

```python
oblimin = res_efa.loadings()
print(oblimin.pattern.round(2))
print(oblimin.phi.round(2))
print(res_efa.loadings(rotation="varimax").pattern.round(2))
```

#### `FitResult.rotate`

```text
result.rotate(rotation="oblimin", *, se=True, **options) -> FitResult
```

回転後の傾き $\mathbf A^*$ と因子間相関 $\boldsymbol\Phi$ を持つ同じモデル（パラメタ表では固定し、デルタ法の SE を
付ける）。得点やほかのメソッドは回転後の因子についてのものになる（mirt の `coef(fit, rotate = )`、
`fscores(fit, rotate = )`）。`item_fit()` と `m2()` は回転によらず、回転前の推定結果と
同じ値を返す。`bootstrap()`、`profile_ci()`、`lagrange()`、`project()`、`to_json()` はエラーになる。
`vcov` に残るのは切片だけなので、`link()` と `link_multiple()` は標準誤差を報告しない。

**例**

```python
res_rotated = res_efa.rotate("oblimin", se=False)
print(res_rotated.items[["item", "a1", "a2"]].round(3))
print(res_rotated.latent.round(3))
```

### `Loadings`

フィールドは `pattern`、`structure`、`phi`、`communality`、`ss_loadings`、`rotation`（`Rotation` または `None`）、
`pattern_se` と `phi_se`（`se=True` のとき）。

### `rotate`

```text
rotate(loadings, *, method="oblimin", oblique=None, gamma=0.0, delta=0.01, kappa=4.0,
       target=None, normalize=False, n_starts=1, key=None, tol=1e-8, max_iter=10_000,
       verbose=False) -> Rotation
```

任意の負荷量行列（項目 × 因子）を、GPArotation と同じ基準による勾配射影法で回転する: `"varimax"`、`"quartimax"`
（直交）、`"oblimin"`（`gamma`）、`"quartimin"`、`"geomin"`（`delta`。既定は斜交、`oblique=False` で直交）、
`"target"`（`target` の NaN は指定なし）、`"promax"`（`kappa`）。`normalize=True` で Kaiser の行の正規化。
`n_starts > 1` では `key` からランダムな直交行列の始点を試し、基準値が最小のものを採る。各列は絶対値最大の負荷量が
正になるよう鏡映する。`verbose=1` は基準値、収束、異なる局所解の数をロガー `"flexpyirt"` に報告し、`verbose=2` は
さらに始点ごとに報告する（`FitResult.rotate(..., verbose=...)` も渡す）。

**例**

```python
unrotated = res_efa.loadings(rotation="none").pattern
rotation = fp.rotate(unrotated, method="geomin", n_starts=10, key=jax.random.key(11))
print(rotation.loadings.round(2))
print(rotation.phi.round(2), rotation.converged)
```

### `Rotation`

フィールドは `loadings`、`phi`、`rotation_matrix`（直交なら $\boldsymbol\Lambda^*=\boldsymbol\Lambda\mathbf T$、
斜交なら $\boldsymbol\Lambda\mathbf T^{-\top}$）、`method`、`oblique`、`criterion`、`converged`、`n_iter`、
`n_local_minima` と、プロパティ `structure`。

## 相関

パッケージ: flexpyctt（`from flexpyctt import polychoric`）。

### `polychoric`

```text
polychoric(data, *, smooth=True, zero_cell_correction=0.5, tol=1e-10,
           max_iter=100) -> PolychoricResult
```

順序反応のポリコリック相関行列（2 値項目ではテトラコリック相関）を two-step の最尤法で求める
（[ガイド 16 節](guide.ja.md#16-ポリコリック相関)）。各項目の閾値を周辺比率から求め、そのうえで各ペアの相関を、離散化した
2 変量正規分布のもとでのペアの分割表の尤度を最大にする値とする（Olsson, 1979）。2 変量正規分布の確率は Owen (1956) の
$T$ 関数で計算する。順序変数に対する lavaan の `lavCor` と一致する。

`flexpyirt.polychoric` は引数と結果が同じで、同じ推定量を JAX で計算する（2 変量正規分布の確率は Genz, 2004 の方法）。
JAX の 64 ビットが無効なときは `float32` で計算する。`float64` では 2 つは $10^{-9}$ 程度で一致する。

| 引数 | 型 | 説明 |
|---|---|---|
| `data` | DataFrame / 2 次元配列 | 1 行が 1 回答者、1 列が 1 項目。順序のあるカテゴリの符号（任意の数値で、昇順がカテゴリの順序）、欠測は NaN。各項目に観測されたカテゴリが 2 つ以上必要。観測されない符号はカテゴリとみなさない |
| `smooth` | bool | 正定値でない行列を平滑化する（psych の `cor.smooth` と同じ規則）。`NotPositiveDefiniteWarning` を出す（既定 `True`） |
| `zero_cell_correction` | float | 空のセルがちょうど 1 つの 2 x 2 表で、空のセルを含む対角にこの値を足し、もう一方の対角から引く（周辺は変わらない。lavaan の既定の規則）。補正しないと推定値は $\pm 1$ になる。`0` で無効（既定 `0.5`） |
| `tol` | float | 1 観測あたりの勾配に対する収束判定（既定 `1e-10`） |
| `max_iter` | int | ペアごとの Newton 反復の上限（既定 `100`） |

欠測は利用可能なケースで扱う。閾値は項目への観測された回答をすべて使い、ペアの分割表は両方に回答した回答者を使う。

**戻り値**: [`PolychoricResult`](#polychoricresult)

**例外**: `SpecificationError`（数値でないデータ、項目が 2 つ未満、観測された
カテゴリが 1 つだけの項目、両方に回答した回答者がいないペア、またはその回答者の中で一方の項目が一定）。

**警告**: `HeywoodWarning`（ペアの尤度が $|\rho| \to 1$ で最大）、`ConvergenceWarning`（収束しないペアがある）、
`NotPositiveDefiniteWarning`（行列を平滑化した）。

**例**

```python
correlations = fp.polychoric(ratings)
print(correlations.correlation.round(2))
print(correlations.thresholds)
```

### `PolychoricResult`

`polychoric()` の戻り値。変更不可。

| 属性 | 型 | 説明 |
|---|---|---|
| `correlation` | DataFrame | 項目 x 項目の相関行列（`smooth=True` で必要なときは平滑化後） |
| `unsmoothed_correlation` | DataFrame | 平滑化前のペアごとの推定値 |
| `thresholds` | dict[str, ndarray] | 項目ごとに、観測された $K$ カテゴリの $K - 1$ 個の閾値 $\tau_k = \Phi^{-1}(P(Y \le k))$ |
| `categories` | dict[str, ndarray] | 項目ごとに、観測された回答の値（昇順） |
| `n_obs` | DataFrame | 両方の回答が観測された回答者数（対角は項目への回答数） |
| `converged`, `at_boundary`, `zero_cell_corrected` | DataFrame (bool) | ペアごとに、収束したか、$\lvert\rho\rvert \to 1$ で最大か（推定値は $\pm\tanh 8$）、`zero_cell_correction` を適用したか |
| `smoothed` | bool | 平滑化で行列が変わったか |
| `min_eigenvalue` | float | `unsmoothed_correlation` の最小固有値 |

## 次元数

いずれも「次元はいくつか」を診断として答える。1 つの手法だけを信頼せず、いくつかを組み合わせて判断する
（[ガイド 17 節](guide.ja.md#17-次元数)）。

パッケージ: flexpyctt。ただし [`model_parallel_analysis`](#model_parallel_analysis)、
[`dimensionality`](#dimensionality)、`LocalDependenceResult`、`JSIResult` は推定済みのモデルを使うので flexpyirt のもの。

### `parallel_analysis`

```text
parallel_analysis(data, *, rng, correlation="polychoric", eigen_type="pca",
                  reference="permutation", n_replications=100, quantile=0.95,
                  zero_cell_correction=0.5) -> ParallelAnalysisResult
```

Horn (1965) の平行分析。観測された相関行列の固有値のうち、共通因子をもたない参照データの固有値の `quantile`
（Glorfeld, 1995）を上回るものを先頭から数える。

| 引数 | 型 | 説明 |
|---|---|---|
| `data` | DataFrame / 2 次元配列 | 回答者 x 項目（順序のある符号。`correlation="pearson"` なら連続量でもよい）。欠測は NaN |
| `rng` | int / `numpy.random.Generator` | 参照データのシードまたは生成器（例 `rng=0`） |
| `correlation` | `"polychoric"` / `"pearson"` | データと並べ替えの反復で使う相関（正定値でなければどちらも平滑化） |
| `eigen_type` | `"pca"` / `"smc"` | 相関行列の固有値、または対角を重相関係数の 2 乗にした縮約行列の固有値 |
| `reference` | `"permutation"` / `"normal"` | 項目ごとに独立に並べ替える（周辺分布を保つ。Garrido, Abad & Ponsoda, 2013）、または同じ大きさの独立な正規データ（Pearson） |
| `n_replications` | int | 参照データの数（既定 `100`） |
| `quantile` | float / None | 参照固有値の (0, 1) の分位点（既定 `0.95`）。`None` で平均 |
| `zero_cell_correction` | float | `polychoric()` に渡す |

**戻り値**: [`ParallelAnalysisResult`](#parallelanalysisresult)

**例外**: `SpecificationError`（不正な指定やデータ、項目が 3 つ未満）。

**警告**: 並べ替えの反復を飛ばしたとき（欠測のため、並べ替えたペアに使える回答がない）に `FlexpyirtWarning`。

**例**

```python
parallel = fp.parallel_analysis(data_2d, rng=0, n_replications=20)
print(parallel.n_factors)
print(parallel.observed[:3].round(2), parallel.reference[:3].round(2))
```

### `ParallelAnalysisResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `n_factors` | int | `reference` を上回る観測固有値の数（先頭から） |
| `observed` | ndarray | 観測固有値（降順） |
| `reference`, `reference_mean` | ndarray | 位置ごとの参照の分位点（または平均）と平均 |
| `replications` | ndarray | `(n_replications - n_skipped, p)` の参照固有値 |
| `correlation` | DataFrame | 観測された相関行列 |
| `eigen_type`, `reference_kind`, `correlation_kind`, `quantile`, `n_skipped` | | 使った設定と飛ばした反復の数 |

### `velicer_map`

```text
velicer_map(correlation, *, power=4) -> MAPResult
```

Velicer の最小平均偏相関（MAP）検定。最初の $m$ 個の主成分を偏相関で除いたあと、非対角の偏相関の `power` 乗の
平均を $m = 0, \dots, p - 1$ で最小にする。`power=2` は元の検定（Velicer, 1976）、`power=4` は改訂版（Velicer, Eaton &
Fava, 2000）。`correlation` は行列（DataFrame / 配列）または `PolychoricResult`。

**例**

```python
print(fp.velicer_map(fp.polychoric(data_2d).correlation).n_factors)
```

### `MAPResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `n_factors` | int | 最小にする $m$ |
| `statistic` | ndarray | $m = 0, \dots, p - 1$ の平均偏相関の統計量（偏分散が 0 になって以降は NaN） |
| `power` | int | 2 または 4 |

### `empirical_kaiser`

```text
empirical_kaiser(correlation, *, n_obs=None) -> EmpiricalKaiserResult
```

経験的カイザー基準（Braeken & van Assen, 2017）。$j$ 番目の固有値を
$\max\{(1+\sqrt{p/n})^2 (p-\sum_{i<j}\lambda_i)/(p-j+1),\ 1\}$ と比べる。`correlation` が `PolychoricResult` でなければ
`n_obs` が必要（`PolychoricResult` ならペアごとの $n$ の最小値を使う）。

**例**

```python
print(fp.empirical_kaiser(fp.polychoric(data_2d).correlation, n_obs=1000).n_factors)
```

### `EmpiricalKaiserResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `n_factors` | int | 参照値を上回る固有値の数（先頭から） |
| `eigenvalues`, `reference` | ndarray | 固有値と参照値 |
| `n_obs` | int | 使った標本サイズ |

### `efa`

```text
efa(correlation, *, n_factors, method="uls", n_obs=None) -> EFAResult
```

相関行列（DataFrame、配列、`PolychoricResult`）の回転しない探索的因子分析。ULS（minres。Harman & Jones, 1966）または
ML（Jöreskog, 1967）で、独自性を $1 - \mathrm{SMC}$ から $[0.005, \max(1, \mathrm{SMC})]$ の範囲で最小化する。psych の
`fa(rotate = "none")`、EFAtools の `EFA(rotation = "none")` と同じ。`n_obs`（`PolychoricResult` ならペアごとの $n$ の
最小値が既定）を与えると、適合度に Bartlett の補正をした $\chi^2$、その $p$ 値、CFI、RMSEA が加わる。CAF と $df$ は
常に報告する。独自性が境界に達すると `HeywoodWarning`、最適化が途中で止まると `ConvergenceWarning` を出す。

**例**

```python
factors = fp.efa(fp.polychoric(data_2d).correlation, n_factors=2)
print(factors.loadings.round(2))
print(factors.uniquenesses.round(2))
```

### `EFAResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `loadings` | DataFrame | 回転しない負荷量（列の和が非負になるよう符号をそろえる） |
| `uniquenesses`, `communalities` | Series | $\psi_i$ と $h_i^2$ |
| `fit` | dict | `caf`、`df`、`n_obs` があれば `chi2`、`p`、`cfi`、`rmsea` |
| `method`, `converged`, `heywood`, `objective` | | 推定法と診断 |

### `hull`

```text
hull(correlation, *, n_obs=None, max_factors=None, rng=None, method="uls",
     fit_index="caf", n_replications=1000) -> HullResult
```

Hull 法（Lorenzo-Seva, Timmerman & Kiers, 2011）。EFAtools の `HULL()` と同じ。$k = 0, \dots, J$ 因子の解を適合度
（CAF、CFI、$1-$RMSEA）と自由度で並べ、上側の凸包の上で scree 比
$st_k = \frac{(f_k - f_{k-1})/(df_k - df_{k-1})}{(f_{k+1} - f_k)/(df_{k+1} - df_k)}$ を最大にする $k$ を選ぶ。既定の $J$ は
平行分析の結果に 1 を足したもの（`rng` と `n_obs` が要る）で、自由度が正になる範囲に抑える。変数は 6 つ以上。

**例**

```python
hull_result = fp.hull(fp.polychoric(data_2d).correlation, n_obs=1000, rng=0, fit_index="cfi")
print(hull_result.n_factors)
print(hull_result.table.round(3))
```

### `HullResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `n_factors` | int | 選ばれた因子数 |
| `table` | DataFrame | $k$ ごとの `n_factors`、`fit`、`df`、`st`、`on_hull`、`heywood`、`converged` |
| `fit_index`, `method`, `max_factors` | | 使った設定 |

### `comparison_data`

```text
comparison_data(data, *, rng, max_factors=None, n_population=10000, n_samples=500,
                alpha=0.30, max_iter=50) -> ComparisonDataResult
```

比較データ法（Ruscio & Roche, 2012）。EFAtools の `CD()` と同じ。$k = 1, 2, \dots$ について、観測された Pearson 相関と
各変数の分布を再現する $k$ 個の共通因子をもつ母集団を生成し（Ruscio & Kaczetow, 2008）、データと同じ大きさの標本を
引いて、その固有値と観測固有値の RMSE を記録する。片側の Mann–Whitney 検定が `alpha` で RMSE を下げると言う限り
因子を加える。欠測のない数値データ。

**例**

```python
comparison = fp.comparison_data(data_2d, rng=0, max_factors=3, n_population=2000, n_samples=50)
print(comparison.n_factors, comparison.p_values)
```

### `ComparisonDataResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `n_factors` | int | 提案される因子数 |
| `rmse` | DataFrame | 標本（行）と試した $k$（列）ごとの固有値の RMSE |
| `p_values` | Series | $k$ と $k - 1$ を比べる順位和の $p$（$k \ge 2$） |
| `population_rmse` | Series | 各母集団が観測相関をどれだけ再現するか |
| `max_factors` | int | 試せた最大の $k$ |

### `model_parallel_analysis`

```text
model_parallel_analysis(fit, data, *, key, n_replications=100, eigen_type="max",
                        zero_cell_correction=0.5, item_names=None,
                        progress=True) -> ModelParallelAnalysisResult
```

Drasgow & Lissak (1983) の修正平行分析。観測されたポリコリック（テトラコリック）相関行列の第 2 固有値を、`fit` から
シミュレーションしたデータ（大きさと欠測は同じ、$\theta \sim N(\hat\mu, \hat\sigma^2)$）での分布と比べる。
$p = (1 + \#\{T_b \ge T\})/(B + 1)$。`eigen_type="max"` は ltm の `unidimTest` と同じく対角に非対角の最大の相関を
置く。`"smc"` と `"pca"` も使える。`fit` は単一群・1 次元・`Normal` 潜在分布のモデルであること。

**例**

```python
model_parallel = fp.model_parallel_analysis(res, data, key=jax.random.key(12), n_replications=20)
print(model_parallel.statistic, model_parallel.p_value)
```

### `ModelParallelAnalysisResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `statistic` | float | 観測された第 2 固有値 |
| `p_value` | float | Monte Carlo の $p$ 値 |
| `observed` | ndarray | 観測固有値 |
| `replications` | ndarray | シミュレーションしたデータの `(B, p)` の固有値 |
| `eigen_type`, `n_skipped` | | 使った設定と飛ばしたシミュレーションの数 |

### `LocalDependenceResult`

`FitResult.local_dependence()` の戻り値。

| 属性 | 型 | 説明 |
|---|---|---|
| `pairs` | DataFrame | ペアごとに 1 行: `item_i`, `item_j`, `n`, `q3`, `q3_star`, `x2`, `g2`, `df`, `p_x2`, `p_g2`, `cramer_v`。多母集団モデルでは先頭に `group` 列が付き、群とペアごとに 1 行 |
| `q3` | DataFrame | 項目 x 項目の Q3 行列。多母集団モデルでは群ごとの行列を `(group, item)` の行インデックスで並べる |
| `q3_mean` | float または Series | 非対角の Q3 の平均。多母集団モデルでは群をインデックスにした Series（各群の Q3\* はその群の平均を使う） |
| `max_q3_star` | float | 最大の Q3\*（全群で） |

### `JSIResult`

`FitResult.jsi()` の戻り値。

| 属性 | 型 | 説明 |
|---|---|---|
| `matrix` | DataFrame | 除いた項目（行）x 項目（列）の $\mathrm{JSI}_{ji}$。対角は NaN |
| `pairs` | DataFrame | ペア $i<j$ ごとに 1 行: `item_i`, `item_j`, `jsi_ij`（$j$ を除いたときの項目 $i$ の傾き）, `jsi_ji`, `folded`（両者の和。mirt の `fold = TRUE`） |
| `method` | str | 使った方法 |
| `converged` | Series | 除いた項目ごとに、推定し直しが収束したか |

### `detect`

```text
detect(data, clusters) -> DetectResult
```

与えた項目の分割に対する確認的 DETECT（Zhang & Stout, 1999）。各ペアの条件付き共分散は、総得点で条件付けた共分散と
残りの得点で条件付けた共分散の平均。DETECT $= 100 \times$ $\delta_{ij}\,\mathrm{ccov}_{ij}$ の平均（同じクラスタなら
$\delta = 1$、異なれば $-1$）で、ASSI と RATIO（Zhang, 2007）も求める。`data` は欠測のない数値の項目得点。
`clusters` は項目 → ラベルの対応、または列の順のラベル。よく使われる読み方（Jang & Roussos, 2007; Zhang, 2007）は、
DETECT $< 0.2$ で本質的に一次元、$0.2$〜$0.4$ で弱い、$0.4$〜$1$ で中程度、$> 1$ で強い多次元性。ASSI $> 0.25$ または
RATIO $> 0.36$ でその分割について一次元性からの本質的なずれ。

**例**

```python
clusters = {item: "verbal" if item in items[:5] else "math" for item in items}
confirmatory = fp.detect(data_2d, clusters)
print(confirmatory.indices.round(3))
```

### `DetectResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `indices` | DataFrame | 行 `DETECT`, `ASSI`, `RATIO`, `MADCOV100`, `MCOV100`、列 `unweighted`, `weighted` |
| `detect`, `assi`, `ratio` | float | 重みなしの指標 |
| `conditional_covariance` | DataFrame | 項目 x 項目の条件付き共分散 |
| `clusters` | Series | 使った分割 |
| `n_obs` | int | 回答者数 |

### `exploratory_detect`

```text
exploratory_detect(data, *, max_clusters=4, rng=None,
                   estimation_rows=None) -> ExploratoryDetectResult
```

行を推定用と検証用の半分に分け（`rng` で無作為に、または `estimation_rows` で指定）、推定用の半分で
$\max(\mathrm{ccov}) - \mathrm{ccov}$ に Ward 法を当てて項目をクラスタに分け、$2, \dots,$ `max_clusters` 個への各分割の
DETECT・ASSI・RATIO を両方の半分で報告する。

**例**

```python
explored = fp.exploratory_detect(data_2d, max_clusters=3, rng=0)
print(explored.n_clusters, explored.clusters)
print(explored.table.round(3))
```

### `ExploratoryDetectResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `table` | DataFrame | クラスタ数ごとの `cluster_sizes` と、推定用・検証用の半分での `DETECT` / `ASSI` / `RATIO` |
| `clusters` | dict[int, Series] | クラスタ数ごとの分割 |
| `n_clusters` | int | 推定用の半分での DETECT が最大のクラスタ数 |
| `estimation_rows`, `validation_rows` | ndarray | 2 つの半分の行位置 |

### `dimtest`

```text
dimtest(data, *, rng, assessment_items=None, training_fraction=1/3, n_bootstrap=100,
        min_group=20, max_assessment_size=None) -> DimtestResult
```

欠測のない 2 値データに対する DIMTEST（Stout, 1987; Nandakumar & Stout, 1993; Stout, Froelich & Gao, 2001）。項目を
検定用の部分テスト（AT）と分割用の部分テスト（PT）に分ける。本質的に一次元なら、PT の得点が同じ回答者の中での AT の
項目の共分散は 0 に近い。その標準化した和 $T_L$ を、カーネル平滑化した項目反応関数から生成した 1 次元データでの平均で
補正し、$T = (T_L - \bar T_G)/\sqrt{1 + 1/B}$、$p = 1 - \Phi(T)$ とする。`assessment_items` を与えなければ、回答者の
無作為な `training_fraction` で条件付き共分散（DETECT）により AT を選び、残りで検定する。検定は保守的である
（シミュレーションで第 1 種の誤りは名目水準を下回る）。小さい $p$ は第 2 の次元の強い証拠だが、大きい $p$ は一次元性の
弱い証拠にとどまる。

**例**

```python
unidimensionality = fp.dimtest(data_2d, rng=0)
print(unidimensionality.statistic, unidimensionality.p_value)
print(unidimensionality.assessment_items)
```

### `DimtestResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `statistic`, `p_value` | float | $T$ と $1 - \Phi(T)$ |
| `t_l`, `t_g` | float, ndarray | $T_L$ とブートストラップの $T_L$ |
| `assessment_items`, `partitioning_items` | list[str] | AT と PT |
| `n_groups` | int | 使った PT の得点の群の数 |
| `training_rows`, `test_rows` | ndarray | AT を選ぶ行と検定する行 |

### `dimensionality`

```text
dimensionality(data, *, key, fit=None, n_replications=100, zero_cell_correction=0.5,
               alpha=0.05, q3_star_threshold=0.2, rmsea_threshold=0.05,
               detect_threshold=0.2, max_clusters=4, item_names=None,
               progress=True) -> DimensionalityResult
```

いくつかの診断を実行して並べ、2 つの合意を別々に示す（単独で信頼できる手法はない。Auerswald & Moshagen, 2019）。

- **次元はいくつか**: `parallel_analysis()`（ポリコリック、PCA、並べ替え、95%）、`velicer_map()`（改訂版）、
  `empirical_kaiser()`、項目が 6 つ以上なら `hull()`（CAF、ULS）、欠測がなければ `comparison_data()`。合意は最頻値（同数ならすべて）と中央値、および一致した手法の数。
- **本質的一次元性は認められるか**: 欠測のないデータで `exploratory_detect()`（選んだ分割の検証用の半分での
  DETECT $<$ `detect_threshold`）、欠測のない 2 値データで `dimtest()`（$p \ge$ `alpha`）、`fit` を与えればさらに `model_parallel_analysis()`（$p \ge$ `alpha`）、最大の
  Q3\* $<$ `q3_star_threshold`（0.2 はよく使われる目安で、臨界値はテストと標本による）、`FitResult.m2()` の
  RMSEA $\le$ `rmsea_threshold`（近似的な適合。多母集団の `fit` では使えず、その旨を示す）。合意は支持する手法の数（使えた
  手法のうち）。手法に重みは付けない。

**例**

```python
report = fp.dimensionality(data, key=jax.random.key(13), fit=res, n_replications=20)
print(report.summary())
print(report.number_of_dimensions)
```

### `DimensionalityResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `number_of_dimensions` | DataFrame | `method`, `n_factors`, `detail`, `source` |
| `unidimensionality` | DataFrame | `method`, `statistic`, `threshold`, `supports_unidimensionality`（使えないときは `None`）, `detail`, `source` |
| `n_factors_mode`, `n_factors_median`, `n_agreeing` | tuple[int, ...], float, int | 次元数についての合意 |
| `n_supporting`, `n_unidimensionality_methods` | int | 本質的一次元性についての合意 |
| `results` | dict | 個々の結果 |
| `summary()` | str | テキストのレポート（`str(result)` も同じ） |

---

## 古典的項目分析

パッケージ: flexpyctt（`from flexpyctt import item_analysis, ...`）。モデルを使わない項目統計量、信頼性係数、
選択肢の分析（[ガイド 21 節](guide.ja.md#21-古典的項目分析)）。欠測は NaN。

### `score_responses`

```text
score_responses(data, *, key, missing="incorrect") -> DataFrame
```

正答キーで生の回答を採点する。その項目の正答選択肢を選んでいれば 1、そうでなければ 0
（psych の `score.multiple.choice(score = FALSE)`）。

| 引数 | 型 | 説明 |
|---|---|---|
| `data` | DataFrame / 2 次元配列 | 1 行が 1 回答者、1 列が 1 項目。選んだ選択肢（数値でも文字列でもよい）。NaN / None は欠測 |
| `key` | mapping / Series / sequence | 項目ごとの正答選択肢（項目名で、または列の順に）。`==` で比べるので、データと同じコードと型で書く |
| `missing` | `"incorrect"` / `"keep"` | 無回答を 0 点にする（結果は整数）か NaN のまま残す（結果は浮動小数点）（既定 `"incorrect"`） |

**例外**: `SpecificationError`（キーの項目がデータの項目と一致しない、キーに欠測がある）。**警告**:
`FlexpycttWarning`（誰も選んでいない正答選択肢がある。キーのコードが違うことが多い）。

**例**

```python
rng = np.random.default_rng(1)
answer_key = {"m1": "A", "m2": "C", "m3": "B", "m4": "D"}
ability = rng.normal(size=300)
chosen = {
    item: np.where(
        rng.random(300) < 1 / (1 + np.exp(-ability)), correct, rng.choice(list("ABCD"), 300)
    )
    for item, correct in answer_key.items()
}
raw = pd.DataFrame(chosen)
scored = fp.score_responses(raw, key=answer_key)
print(scored.head())
```

### `item_analysis`

```text
item_analysis(data, *, correlation="pearson", missing="pairwise") -> DataFrame
```

項目ごとに 1 行: `item`、`n`（観測された得点の数）、`n_categories`（観測された得点の種類数）、`mean`、`sd`
（分母 $n-1$）、`difficulty`（平均を観測された最大得点で割ったもの。最上位のカテゴリに誰も届かない項目では、
小さい最大値で割ることになる。0 / 1 項目では正答率）、`item_total`、
`item_rest`（合計得点との相関と、その項目を除いた合計との相関）、`alpha_if_deleted`（2 項目では NaN）。

| 引数 | 型 | 説明 |
|---|---|---|
| `data` | DataFrame / 2 次元配列 | 項目得点（0 / 1 または順序カテゴリの得点。0 以上）。2 項目以上 |
| `correlation` | `"pearson"` / `"polyserial"` | Pearson 相関（0 / 1 項目では点双列相関）か多分系列相関（0 / 1 項目では双列相関）。多分系列相関は 2 段階推定量 $r\,\sigma_j/\sum_k\phi(\tau_{jk})$（Olsson, Drasgow & Dorans, 1982）で、polycor の `polyserial(ML = FALSE)` と同じ（既定 `"pearson"`） |
| `missing` | `"pairwise"` / `"listwise"` | ペアワイズの共分散と各項目の観測された得点を使うか、欠測のない行だけを使うか（既定 `"pairwise"`） |

相関は項目の共分散行列 $C$ から $c_j/\sqrt{C_{jj}\,\mathbf 1^\top C\mathbf 1}$ と、項目 $j$ を除いた対応する式で
計算する。欠測がなければ合計得点・残りの合計との Pearson 相関に等しい。欠測があるとき、psych の `alpha()` は
`r.drop` は同じ値を返すが、`raw.r` は回答者ごとの観測された得点の和との相関になる。

**例外**: `SpecificationError`（数値でない・負の得点、一定の項目、両方に答えた回答者が 2 人未満の項目の組）。
**警告**: `HeywoodWarning`（多分系列相関の推定値が $[-1, 1]$ の外に出た。$\pm1$ にする）。

**例**

```python
print(fp.item_analysis(data).round(3))
```

### `coefficient_alpha`

```text
coefficient_alpha(data, *, missing="pairwise", confidence_level=0.95) -> AlphaResult
```

α 係数（Cronbach, 1951。0 / 1 項目では KR-20）
$\alpha=\frac{k}{k-1}\bigl(1-\operatorname{tr}C/\mathbf 1^\top C\mathbf 1\bigr)$、相関行列から求める標準化 α、
Feldt の信頼区間 $\bigl[1-(1-\alpha)F_{1-\gamma/2},\,1-(1-\alpha)F_{\gamma/2}\bigr]$（$F$ は自由度
$(n-1,(n-1)(k-1))$ の分位点。Feldt, Woodruff & Salih, 1987）。psych の `alpha()` と一致する。`missing` は
`item_analysis()` と同じ。`"pairwise"` では Feldt の $n$ は 1 つ以上回答した回答者の数。

**例**

```python
alpha = fp.coefficient_alpha(data)
print(alpha.alpha, alpha.confidence_interval)
print(alpha.if_deleted.round(3))
```

### `AlphaResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `alpha`, `standardized_alpha` | float | α と標準化 α |
| `confidence_interval`, `confidence_level` | tuple, float | Feldt の（下限, 上限）とその信頼水準 |
| `n_items`, `n_obs` | int | 使った項目数と回答者数（回答が 1 つもない行は除く。psych はすべての行を数える） |
| `if_deleted` | DataFrame | 項目ごとに、その項目を除いた `alpha` と `standardized_alpha`（2 項目では NaN） |

### `coefficient_omega`

```text
coefficient_omega(data, *, correlation="pearson") -> OmegaResult
```

1 因子モデルの ω total。項目の相関行列 $R$ に ULS（minres）で当てはめた負荷量 $\lambda_j$ から
$s_j=\operatorname{sign}(\lambda_j)$ として $\omega_t=1-\sum_j(1-\lambda_j^2)/\mathbf s^\top R\mathbf s$
（McDonald, 1999; Revelle & Zinbarg, 2009）を求める。既定の `flip = TRUE` での psych の
`omega(nfactors = 1)$omega.tot` と同じ。つまり負の負荷量の項目は反転する（`FlexpycttWarning` を出し、
`reversed_items` に挙げる）。採点したままの合計の ω が欲しいときは、先にその項目を逆転採点するか除く。`correlation` は `"pearson"`（ペアワイズ）か
`"polychoric"`（既定の設定の [`polychoric`](#polychoric)）。正定値でない行列は平滑化し、
`NotPositiveDefiniteWarning` を出す。3 項目以上。階層 ω は提供しない。

**例**

```python
omega = fp.coefficient_omega(ratings, correlation="polychoric")
print(omega.omega)
print(omega.loadings.round(3))
```

### `OmegaResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `omega` | float | $\omega_t$ |
| `loadings`, `uniquenesses` | Series | 1 因子の負荷量（和が非負になる向き）と $1-\lambda_j^2$ |
| `correlation` | DataFrame | 因子を当てはめた相関行列（採点したままの項目） |
| `reversed_items` | tuple of str | 負の負荷量を持ち、`omega` の計算前に反転した項目 |

### `distractor_analysis`

```text
distractor_analysis(data, *, key, n_groups=3) -> DataFrame
```

多肢選択の回答の選択肢分析。`key` で採点し（無回答は 0 点）、合計得点 $T$ を求める。項目と選択肢（観測された
選択肢と正答）の組ごとに 1 行: `item`、`option`、`is_key`、`n`、`proportion`（その項目に答えた人のうちの割合）、
`point_biserial`（その選択肢を選んだかどうかと残りの合計 $T - x_j$ との点双列相関）、`mean_score`（選んだ人の
$T$ の平均）、`proportion_group_1` … `proportion_group_<n_groups>`（得点の低い群から高い群へ、各群で選んだ割合）。
群は $T$ の分位点で、R の `cut(T, quantile(T, 0:G / G), include.lowest = TRUE)` と同じく区切る（同点は同じ群に
入る）。分位点が重なると `SpecificationError`（群の数を減らす）。

**例**

```python
print(fp.distractor_analysis(raw, key=answer_key).round(3))
```
## 観測得点による特異項目機能（DIF）

パッケージ: flexpyctt（`from flexpyctt import mantel_haenszel, ...`）。IRT モデルを使わない DIF の検出で、回答者を
観測得点でそろえ（マッチング）、マッチング得点の値ごとに群を比べる。推定済みの多母集団モデルによる DIF の検定は
[`FitResult.dif`](#fitresult) を参照。

4 つの関数に共通の引数:

| 引数 | 既定値 | 説明 |
|---|---|---|
| `data` | | 回答者 x 項目（DataFrame または配列）。検定する項目とマッチングに使う項目に欠測があってはならない（先にその行を除く） |
| `group` | | 各回答者の群のラベル |
| `focal` | | 焦点群のラベル（`generalized_mantel_haenszel` ではラベルのリスト）。それ以外の回答者はすべて参照群 |
| `items` | `None` | 検定する項目（既定ではすべて） |
| `anchor_items` | `None` | 合計をマッチング得点にする項目（既定ではすべて）。検定する項目は常にそれ自身のマッチング得点に含まれる |
| `matching` | `None` | 合計得点の代わりに使う外部のマッチング変数（回答者ごとに 1 つ）。`anchor_items`・`purify` とは併用できない |
| `purify` | `False` | 純化: ある段階で検出された項目を次の段階のマッチング得点から外し、検出される項目の組が繰り返すか `max_iter` に達するまで続ける |
| `max_iter` | `10` | 純化の反復の上限 |
| `p_adjust` | `"none"` | `"holm"` または `"BH"`: 最終的な p 値を検定した項目にわたって補正する。純化には補正前の p 値を使う |
| `alpha` | `0.05` | `flagged`、純化、ETS 分類の有意水準 |

マッチング得点の異なる値はそれぞれ 1 つの層になる（得点をまとめることはしない）。

### `mantel_haenszel`

```text
mantel_haenszel(data, *, group, focal, items=None, anchor_items=None, matching=None,
                purify=False, max_iter=10, p_adjust="none", alpha=0.05,
                continuity_correction=True, classification="ets") -> DIFResult
```

0 / 1 項目・2 群の Mantel–Haenszel 検定（Holland & Thayer, 1988）。マッチング得点 $k$ で正答・誤答した参照群の
人数を $A_k, B_k$、焦点群の人数を $C_k, D_k$、$k$ の人数を $T_k$ として

$$\chi^2_{MH}=\frac{\big(\lvert\sum_kA_k-\sum_kE(A_k)\rvert-\tfrac12\big)^2}{\sum_k\operatorname{Var}(A_k)},\qquad
\hat\alpha_{MH}=\frac{\sum_kA_kD_k/T_k}{\sum_kB_kC_k/T_k},\qquad \Delta_{MH}=-2.35\ln\hat\alpha_{MH}.$$

$\hat\alpha_{MH}>1$（$\Delta_{MH}<0$）は項目が参照群に有利であることを表す。$\ln\hat\alpha_{MH}$ の標準誤差は
Phillips & Holland (1987) による。`continuity_correction=False` で $\tfrac12$ を引かない。ETS 分類
（`classification="ets"`）: $\lvert\Delta_{MH}\rvert<1$ または $\chi^2_{MH}$ が有意でなければ（`adj_p` で判定するので、
B と C の項目は必ず `flagged`）**A**、$\lvert\Delta_{MH}\rvert\ge1.5$ かつ片側検定で 1 より有意に大きければ
（$(\lvert\Delta_{MH}\rvert-1)/SE>z_{1-\alpha}$。`alpha=0.05` で 1.645）**C**、
それ以外は **B**。`classification="effect_size"` は閾値 1 と 1.5 だけを使う（difR が表示する分類）。

`table` の列: `item`, `chi2`, `odds_ratio`, `log_odds_ratio`, `log_odds_ratio_se`, `delta`, `delta_se`,
`ets_class`, `p`, `adj_p`, `flagged`。

**例**

```python
mh = fp.mantel_haenszel(data_mg, group=group, focal="focal", purify=True)
print(mh.table.round(3))
print(mh.flagged_items)
```

### `mantel`

```text
mantel(data, *, group, focal, items=None, anchor_items=None, matching=None, purify=False,
       max_iter=10, p_adjust="none", alpha=0.05) -> DIFResult
```

順序のある多値項目・2 群の Mantel (1963) の検定。焦点群の項目得点の和を、マッチング得点を与えたときの期待値と
比べる（$df=1$。0 / 1 項目では連続修正なしの $\chi^2_{MH}$ に等しい）。効果量は Liu & Agresti (1996) の累積共通
オッズ比で、$\hat\alpha_{MH}$ と同じ向き（1 より大きいと参照群に有利。0 / 1 項目では $\hat\alpha_{MH}$ に等しい）に
し、その対数の Liu & Agresti (1996) の式 (3) による標準誤差をつける。層が少数で大きくても、（合計得点でマッチング
したときのように）小さな層が多数あっても妥当な推定量である。

`table` の列: `item`, `chi2`, `df`, `cumulative_odds_ratio`, `log_cumulative_odds_ratio`,
`log_cumulative_odds_ratio_se`, `p`, `adj_p`, `flagged`。

**例**

```python
ratings_group = np.repeat(["ref", "focal"], 500)
print(fp.mantel(ratings, group=ratings_group, focal="focal").table.round(3))
```

### `generalized_mantel_haenszel`

```text
generalized_mantel_haenszel(data, *, group, focal, items=None, anchor_items=None,
                            matching=None, purify=False, max_iter=10, p_adjust="none",
                            alpha=0.05) -> DIFResult
```

複数の焦点群（`focal` はリスト）や順序のないカテゴリのための一般化 Mantel–Haenszel 検定（Somes, 1986;
Penfield, 2001）。各層の群 x カテゴリの表を周辺度数を与えたときの期待値と比べ、$G$ 群・観測された $C$ カテゴリ
で $df=(G-1)(C-1)$。焦点群が 1 つで 0 / 1 項目なら連続修正なしの $\chi^2_{MH}$ に等しい。

`table` の列: `item`, `chi2`, `df`, `p`, `adj_p`, `flagged`。

**例**

```python
three_groups = np.repeat(["ref", "focal_1", "focal_2"], [400, 300, 300])
generalized = fp.generalized_mantel_haenszel(
    ratings, group=three_groups, focal=["focal_1", "focal_2"]
)
print(generalized.table.round(3))
```

### `logistic_dif`

```text
logistic_dif(data, *, group, focal, items=None, anchor_items=None, matching=None,
             purify=False, max_iter=10, p_adjust="none", alpha=0.05, kind="both",
             test="likelihood_ratio") -> DIFResult
```

0 / 1 項目・2 群のロジスティック回帰による DIF（Swaminathan & Rogers, 1990）。マッチング得点を $S$、焦点群の
指示変数を $G$ として、モデル $\operatorname{logit}P(x=1)=\beta_0+\beta_1S$ $(M_0)$、$+\beta_2G$ $(M_1)$、
$+\beta_3SG$ $(M_2)$ を最尤法で推定する。`kind="both"` は $M_0$ と $M_2$（$df=2$）、`"uniform"` は $M_0$ と
$M_1$、`"non_uniform"` は $M_1$ と $M_2$（$df=1$）を比べる。`test` は `"likelihood_ratio"` または `"wald"`
（大きいほうのモデルで加えた係数の Wald 検定）。効果量は Nagelkerke の $R^2$ の差（Zumbo, 1999）で、
$\Delta R^2$ だけによる Zumbo & Thomas（区切り 0.13、0.26）と Jodoin & Gierl（0.035、0.07）の A / B / C 分類を
つける。外部の `matching` は連続変数でもよい。

`table` の列: `item`, `chi2`, `df`, `delta_r2`, `zumbo_thomas_class`, `jodoin_gierl_class`,
`group_coefficient`, `group_coefficient_se`, `interaction_coefficient`, `interaction_coefficient_se`
（大きいほうのモデルの $G$ と $SG$ の係数。その項がなければ NaN）, `p`, `adj_p`, `flagged`。回帰が収束しない
とき（分離など）は `ConvergenceWarning` を出す。

**例**

```python
logistic = fp.logistic_dif(data_mg, group=group, focal="focal", kind="uniform")
print(logistic.table.round(3))
```

### `DIFResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `table` | DataFrame | 検定した項目ごとに 1 行（列は上の各関数を参照）。`flagged` は `adj_p < alpha` |
| `flagged_items` | list[str] | `table` で検出された項目 |
| `anchor_items` | list[str] | 最後の段階でマッチング得点を作った項目（`matching` を使ったときは空） |
| `n_iter`, `converged` | int, bool | 純化の反復回数と、検出された項目の組が繰り返したか（しなければ `ConvergenceWarning`） |
| `flag_history` | DataFrame | 各段階で検出された項目（補正前の $p<$ `alpha`）。0 行目が最初の検定 |
| `method` | str | `"mantel_haenszel"`, `"mantel"`, `"generalized_mantel_haenszel"`, `"logistic"` |

---

## 情報関数と信頼性

推定済みのモデルに対する関数（[ガイド 5 節](guide.ja.md#情報関数期待得点信頼性)）。情報関数と `expected_score` は
1 次元・確認的多次元・双因子・two-tier モデルに使える（[ガイド 14 節](guide.ja.md#多次元モデルの情報量)）。
`reliability` と合計得点の関数は、多次元モデル・潜在回帰・`Normal` 以外の潜在分布では `SpecificationError`。
テストレットのコピュラ（`Model.with_copula`）があるモデルでは、検査情報量はテストレットの各項目を同時反応の情報量で置き換えるので、
項目の情報量はその項目の反応だけの情報量になり、項目の列の和は検査情報量に一致しない。

因子が $D$ 個のモデルでは、`theta` は形 `(T, D)` の配列、列がちょうど因子名である DataFrame（順序は任意）、
または 1 点を表す長さ $D$ の 1 次元配列。結果は、水準名が因子名の `MultiIndex` をインデックスにする。1 次元
モデルでは `theta` は数値か 1 次元配列で、インデックスの名前は `theta`。

### `item_information`

```text
item_information(res, theta, *, direction=None, group=None) -> DataFrame
```

潜在特性の値 `theta` での各項目の Fisher 情報量
$I_j(\theta)=\sum_kP_{jk}(\theta)\,(\partial\log P_{jk}(\theta)/\partial\theta)^2$（Birnbaum, 1968;
Samejima, 1969）。どの項目モデルでも自動微分で計算する。mirt の `iteminfo()` が返す値と同じ。多次元モデルでは、
単位ベクトル $\mathbf u$ = `direction` / ‖`direction`‖ の方向の情報量
$\mathbf u^\top\mathbf I_j(\boldsymbol\theta)\mathbf u$（$\mathbf I_j$ は [`information_matrix`](#information_matrix)
の項目情報行列。Reckase & McKinley, 1991）。mirt の `iteminfo(..., degrees = )` は
`direction=np.cos(np.radians(degrees))` にあたる（$\sum_m\cos^2\alpha_m=1$ のとき。mirt は方向を正規化しない）。

| 引数 | 型 | 説明 |
|---|---|---|
| `res` | `FitResult` | 推定済みのモデル |
| `theta` | float / 配列 / DataFrame | 潜在特性の値（有限。上を参照） |
| `direction` | 長さ $D$ の 1 次元配列（任意） | 潜在空間の方向。長さ 1 に正規化する。多次元モデルでは必須、1 次元モデルでは指定できない |
| `group` | str（任意） | 群名。多母集団モデルでは必須 |

**戻り値**: `theta` の点ごとに 1 行、項目ごとに 1 列の `DataFrame`。

**例**

```python
print(fp.item_information(res, theta).round(3))
```

### `test_information`

```text
test_information(res, theta, *, direction=None, group=None) -> DataFrame
```

テスト情報量 $I(\theta)=\sum_jI_j(\theta)$ と条件付き標準誤差 $1/\sqrt{I(\theta)}$（mirt の `testinfo()`）。
多次元モデルでは、方向別のテスト情報量 $\mathbf u^\top\mathbf I(\boldsymbol\theta)\mathbf u$（mirt の
`testinfo(..., degrees = )`）と、合成値 $\mathbf u^\top\boldsymbol\theta$ の推定値の標準誤差
$\sqrt{\mathbf u^\top\mathbf I(\boldsymbol\theta)^{-1}\mathbf u}$（1 次元では $1/\sqrt{I(\theta)}$ に等しい）。
mirt の `plot(type = "SE")` が描く $1/\sqrt{\mathbf u^\top\mathbf I\mathbf u}$（`1 / np.sqrt(information)`）ではない。
引数は [`item_information`](#item_information) と同じ。

**戻り値**: [`item_information`](#item_information) と同じインデックスで、列 `information` と `se` をもつ
`DataFrame`（情報量が 0 か情報行列が特異な点では `se` は無限大）。

**例**

```python
print(fp.test_information(res, theta).round(3))
print(fp.test_information(res_mg, theta, group="focal").round(3))
```

### `information_matrix`

```text
information_matrix(res, theta, *, item=None, group=None) -> ndarray
```

`theta` の各点での 1 項目の Fisher 情報行列
$\mathbf I_j(\boldsymbol\theta)=\sum_kP_{jk}\,\nabla_{\boldsymbol\theta}\log P_{jk}\,\nabla_{\boldsymbol\theta}\log P_{jk}^\top$、
またはテスト情報行列 $\sum_j\mathbf I_j$（Reckase, 2009）。自動微分で計算する。mirt の
`iteminfo(..., multidim_matrix = TRUE)`（テストは項目についての和）にあたる。

| 引数 | 型 | 説明 |
|---|---|---|
| `res` | `FitResult` | 推定済みのモデル |
| `theta` | float / 配列 / DataFrame | 潜在特性の値（有限。上を参照） |
| `item` | str（任意） | 項目名。省略するとテスト情報行列 |
| `group` | str（任意） | 群名。多母集団モデルでは必須 |

**戻り値**: 形 `(T, D, D)` の配列。点ごとに対称な半正定値行列が 1 つで、行と列はモデルの因子の順
（1 次元モデルでは `(T, 1, 1)`）。

**例**

```python
grid = np.array([[-1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
print(fp.information_matrix(res_2d, grid).shape)
print(fp.information_matrix(res_2d, grid, item="q1")[0].round(3))
```

### `expected_score`

```text
expected_score(res, theta, *, group=None) -> DataFrame
```

項目の期待得点 $E_j(\theta)=\sum_kk\,P_{jk}(\theta)$ とテスト特性曲線 $T(\theta)=\sum_jE_j(\theta)$。
カテゴリの得点はデータと同じ $0,\dots,K_j-1$（mirt の `expected.item()` と `expected.test()`）。多次元モデルでは
$\theta$ はベクトル。引数 `res`・`theta`・`group` は [`item_information`](#item_information) と同じ。

**戻り値**: [`item_information`](#item_information) と同じインデックスで、項目ごとの列と列 `total` をもつ
`DataFrame`。`total` という名前の項目があると `SpecificationError`。

**例**

```python
print(fp.expected_score(res, theta).round(3))
```

### `reliability`

```text
reliability(res, data=None, *, group=None, item_names=None) -> DataFrame
```

周辺信頼性と、`data` を渡した場合は EAP 得点の経験的信頼性。

- **周辺信頼性**: 潜在分布 $N(\mu,\sigma^2)$、テスト情報量 $I(\theta)$ に対して
  $\bar\rho=\int\frac{\sigma^2I(\theta)}{\sigma^2I(\theta)+1}\,\phi(\theta;\mu,\sigma^2)\,d\theta$
  （Green et al., 1984; Thissen & Wainer, 2001）。$N(0,1)$ では mirt の `marginal_rxx()` と一致し、潜在尺度を
  線形変換しても変わらない。積分は、推定に使った求積によらず、$\mu\pm8\sigma$ 上の等間隔 801 点で評価する。
- **経験的信頼性**: `data` の受検者の EAP 得点と標準誤差（`score(data, method="EAP")`）から
  $\hat\rho=s^2_{\hat\theta}/(s^2_{\hat\theta}+\overline{\mathrm{SE}^2})$。$s^2_{\hat\theta}$ は標本分散
  （分母 $N-1$）。mirt の `empirical_rxx()` と同じ。欠測のある行も採点して含める。

| 引数 | 型 | 説明 |
|---|---|---|
| `res` | `FitResult` | 潜在分布が `Normal` の、推定済みの 1 次元モデル |
| `data` | DataFrame / 2 次元配列（任意） | 推定と同じ項目の反応データ。渡すと経験的信頼性が加わる |
| `group` | 配列（任意） | `data` の行ごとの群ラベル（多母集団モデルで `data` を渡すときは必須） |
| `item_names` | list[str]（任意） | `data` が配列のときの列名 |

**戻り値**: 群ごとに 1 行の `DataFrame`（多母集団モデルでは先頭に `group` 列）。列は `marginal` と、`data` を
渡した場合は `empirical`（`data` の中の受検者が 2 人未満の群は NaN）。

**例外**: 多次元モデル、潜在回帰、潜在分布が `EmpiricalHistogram`・`DavidianCurve`・`NormalMixture` の場合、`data` なしで
`group` / `item_names` を渡した場合は `SpecificationError`。

**例**

```python
print(fp.reliability(res).round(3))
print(fp.reliability(res, data).round(3))
```

---

## 合計得点

### `summed_score_table`

```text
summed_score_table(res) -> DataFrame
```

推定済みモデルの合計得点 EAP の表（Thissen, Pommerich, Billeaud & Williams, 1995。
[ガイド 7 節](guide.ja.md#合計得点による-eap)）。合計得点 $s$ ごとに、推定に使った求積節点 $\theta_q$ と潜在重み
$w_q$、[`summed_score_distribution`](#summed_score_distribution) で求めた得点の確率 $L(s\mid\theta_q)$ から、
$P(s)=\sum_qL(s\mid\theta_q)w_q$、事後平均 $\sum_q\theta_qL(s\mid\theta_q)w_q/P(s)$、事後標準偏差を求める。
mirt の `fscores(method = "EAPsum", full.scores = FALSE)` の表と同じで、その `expected` 列は $N\,P(s)$。

**戻り値**: 合計得点 $0,\dots,\sum_j(K_j-1)$ ごとに 1 行の `DataFrame`（多母集団モデルでは群と得点ごとに 1 行で、
先頭に `group` 列）。列は `score`、`theta`、`se`、`probability`。

**例外**: 多次元モデル、潜在回帰、潜在分布が `EmpiricalHistogram`・`DavidianCurve`・`NormalMixture` の場合は
`SpecificationError`。

**例**

```python
print(fp.summed_score_table(res).round(3))
```

### `summed_score_distribution`

```text
summed_score_distribution(probs, *, method="recursion", log=False) -> Array
```

独立な項目得点の合計得点の分布（[ガイド 5 節](guide.ja.md#合計得点の分布)）。`probs` の形は `(..., J, K)` で、
`J` 項目のカテゴリ確率（各行の和は 1。カテゴリ数が `K` より少ない項目は 0 で埋める）。たとえば、ある $\theta$ での
IRT モデルのカテゴリ確率。先頭の軸はバッチ軸。結果の形は `(..., J * (K - 1) + 1)` で、合計得点 $0, \dots, J(K-1)$ の
確率が入る。2 値項目なら Poisson 二項分布になる。`jax.jit`・`jax.vmap` の中で使え、微分もできる。値の検査はしない。

| `method` | 内容 | 精度 |
|---|---|---|
| `"recursion"`（既定） | Lord–Wingersky 再帰 | 厳密。裾も含めて、どの確率も相対誤差が小さい |
| `"fft"` | 特性関数の離散フーリエ変換 | 絶対誤差が約 `1e-16` の範囲で厳密。約 `1e-15` より小さい確率は信頼できない |
| `"normal"` | 連続修正つきの正規近似 | 2 値項目のみ。和がちょうど 1 になるとは限らない |
| `"refined_normal"` | 歪度を補正した正規近似 | 2 値項目のみ。和がちょうど 1 になるとは限らない |
| `"poisson"` | Poisson 近似 | 2 値項目のみ。すべての確率が小さいときに使える |

`log=True` は対数確率を返す。`"recursion"` では再帰そのものを対数空間で行い、0 にアンダーフローするはずの裾の確率も
保つ（そのぶん遅い）。他の方法では結果の対数をとる。形が合わない、`method` が未知、`K != 2` で近似を指定した、の
いずれかで `SpecificationError`。

**例**

```python
p_correct = 1 / (1 + np.exp(-(np.outer(theta, bank["a"]) + bank["d"].to_numpy())))
probs = np.stack([1 - p_correct, p_correct], axis=-1)
distribution = fp.summed_score_distribution(probs)
print(probs.shape, distribution.shape)
print(np.asarray(distribution).round(3))
```

## IRT 等化

### `irt_equate`

```text
irt_equate(new, old, *, method="true_score", new_items=None, old_items=None, link=None,
           new_group=None, old_group=None, population="new", synthetic_weight=None,
           se=False) -> IRTEquatingResult
```

2 つのフォームが同じ $\theta$ 尺度に乗ったあと、新フォームのすべての合計得点 $x=0,\dots,X$ を旧フォームの合計得点の
尺度に等化する（[ガイド 15 節](guide.ja.md#等化と素点-尺度得点変換表)）。共通尺度は旧フォームの尺度で、`link=` が
あれば新フォームの項目は $(\theta-B)/A$ で評価する。全項目モデル、単一群・多母集団。多次元モデルは
`method="observed_score"` のみ。

- `"true_score"`（Lord, 1980; Kolen & Brennan, 2014, §6.5）: テスト特性曲線
  $\tau(\theta)=\sum_j\sum_kk\,P_{jk}(\theta)$ について $\tau_X(\theta_x)=x$ を安全化 Newton 法で解き、
  $e_Y(x)=\tau_Y(\theta_x)$。下側漸近線の和以下の得点は $(0,0)$ と $(\tau_X^{\mathrm{lo}},\tau_Y^{\mathrm{lo}})$ の間、
  上側漸近線の和以上の得点は $(\tau_X^{\mathrm{hi}},\tau_Y^{\mathrm{hi}})$ と両フォームの最高点の間の線形補間で等化し、
  その `theta` は $-\infty$ / $+\infty$。
- `"observed_score"`（Lord & Wingersky, 1984; Kolen & Brennan, 2014, §6.6）: 合成母集団
  $w_1\cdot\text{new}+(1-w_1)\cdot\text{old}$ での両フォームのモデル上の合計得点分布（各推定潜在分布上の
  Lord–Wingersky 再帰）を、Kolen & Brennan（2014, 2 章）の等パーセンタイル法で等化する。

equateIRT・SNSequate（2 値の 3PL / 2PL）と、mirt と equate パッケージから組み立てた参照（GRM・GPCM・3PL・2PL）で
照合済み。

因子が $D>1$ のとき、`"observed_score"` は各母集団の $D$ 次元の求積格子の上で和をとり、多次元の `link`
$\boldsymbol\theta_Y=\mathbf A\boldsymbol\theta_X+\boldsymbol\beta$ は新しい母集団を
$\mathbf A\boldsymbol\theta_q+\boldsymbol\beta$ に移す。2 つの推定結果の因子数は同じでなければならず、`link` がなければ因子名も
順序まで同じでなければならない。`"true_score"` は使えない。$\tau_X(\boldsymbol\theta)=x$ を満たす $\boldsymbol\theta$ が曲線や
曲面をなし、等化得点が 1 つに決まらないからである。双因子・two-tier モデルには対応していない。比較できるほかの実装は
見当たらないので、全反応パターンの総当たり、1 次元の計算、数値微分で確かめている。

`se=True` で表に `equated_se` が加わる。両フォームの項目パラメタと、`link=` があればリンク係数とそれが依存する共通項目の
パラメタ（`link()`・`link_chain()`・`link_multiple()` から）についての、デルタ法による標準誤差（Ogasawara, 2001, 2003）。各推定結果の
`vcov` を使う。両側（またはリンク）に同じ `FitResult` があればその相関を保ち、異なる推定結果は独立な推定として扱い、
母集団の求積の重みは固定する。equateIRT の `score(se = TRUE)`（真値・観測得点、直接リンクと連鎖リンク）と照合済み。

| 引数 | 型 | 説明 |
|---|---|---|
| `new` | `FitResult` | 新フォーム $X$ を含む推定結果（`"true_score"` では 1 次元） |
| `old` | `FitResult` | 旧フォーム $Y$ を含む推定結果（`new` と同じでもよい）。因子数は `new` と同じ |
| `method` | `"true_score"` / `"observed_score"` | 等化の方法（既定 `"true_score"`） |
| `new_items`, `old_items` | list[str]（任意） | 各フォームの項目（既定は推定結果の全項目） |
| `link` | `LinkResult`（任意） | `link(new, old)`: `new` の尺度を `old` の尺度へ写す（因子数は推定結果と同じ。群は `new_group` / `old_group` と一致すること） |
| `new_group`, `old_group` | str（任意） | 各フォームのパラメタと母集団の群。多母集団では必須 |
| `population` | `"new"` / `"old"` / `"synthetic"` | 観測得点等化の母集団: $w_1=1$、$w_1=0$、$w_1=$ `synthetic_weight`（既定 `"new"`。観測得点等化のみ） |
| `synthetic_weight` | float（任意） | 新フォームの母集団の重み $w_1\in[0,1]$。`population="synthetic"` では必須、それ以外では指定不可 |
| `se` | bool | 列 `equated_se` を加える（既定 `False`）。推定結果の `vcov` と、`link=` があれば標準誤差のある推定結果から `link()`・`link_chain()`・`link_multiple()` で求めたリンク（`inverse()` の後も可）が要る。なければ `SpecificationError`。回転した探索的モデルの推定結果では使えない。分布は回転前と同じなので、回転前の推定結果を使う |

**戻り値**: [`IRTEquatingResult`](#irtequatingresult)

**例外**: `SpecificationError`（未知・重複した項目、群の指定漏れ・未知の群、
因子数の違う推定結果、双因子・two-tier モデル、これらの群の間の同じ因子の `LinkResult` でないか新フォームの項目を
含まない `link`、不正な `population` / `synthetic_weight`、観測得点の方法で潜在回帰の推定結果、真値の方法で多次元の推定結果または減少するテスト特性曲線）、`ConvergenceWarning`（真値の解法が収束しない）。

**例**

```python
equated = fp.irt_equate(form_y, form_x, link=linked)
print(equated.table.round(3))
observed = fp.irt_equate(form_y, form_x, link=linked, method="observed_score")
print(observed.table.round(3).head())
```

### `IRTEquatingResult`

| 属性 | 説明 |
|---|---|
| `table` | `DataFrame`: `score`（新フォーム、$0..X$）、`equated`（旧フォームの合計得点の尺度）、真値の方法では `theta`（旧フォームの尺度。漸近線の外では $\pm\infty$）、`se=True` なら `equated_se` |
| `method` | `"true_score"` / `"observed_score"` |
| `new_items`, `old_items` | 2 つのフォームの項目 |
| `new_range`, `old_range` | 2 つのテスト特性曲線の下側・上側漸近値 $(\tau^{\mathrm{lo}},\tau^{\mathrm{hi}})$（多次元モデルでは NaN） |
| `population`, `synthetic_weight` | 観測得点等化の母集団と $w_1$（真値の方法では `None`） |
| `new_distribution`, `old_distribution` | `DataFrame`（`score`, `probability`）: 合成母集団でのモデル上の分布（観測得点等化のみ。それ以外は `None`） |

メソッド: `summary(*, digits=4)`、`str()`、Jupyter での HTML 表示。

### `score_distribution`

```text
score_distribution(res, *, items=None, group=None) -> DataFrame
```

フォームのモデル上の合計得点分布 $f(x)=\sum_qL(x\mid\theta_q)w_q$（項目の Lord–Wingersky 尤度を群の推定潜在分布で
積分したもの。潜在分布の種類は問わない）。`Normal` の推定結果の全項目なら
[`summed_score_table`](#summed_score_table) の `probability` 列と一致する。列は `score`, `probability`。
多母集団では `group` が必須。多次元の推定結果では $D$ 次元の求積格子の上で積分する。双因子・two-tier・潜在回帰の推定結果には
対応していない（`SpecificationError`）。

**例**

```python
print(fp.score_distribution(res).round(4))
```

### `scale_table`

```text
scale_table(res, *, slope, intercept, method="true_score", items=None, group=None,
            lowest=None, highest=None, n_digits=0, link=None, se=False) -> DataFrame
```

素点-尺度得点変換表: フォームの各合計得点 $x$ に $\theta(x)$ とその標準誤差、尺度得点
$\min\{\max\{\text{slope}\cdot\theta+\text{intercept},\text{lowest}\},\text{highest}\}$ を与える。

| `method` | $\theta(x)$ | 標準誤差 |
|---|---|---|
| `"true_score"`（既定） | フォームのテスト特性曲線で $\tau(\theta)=x$ を解く。下側・上側漸近値以下・以上では $-\infty$ / $+\infty$ | フォームの項目のテスト情報量による $I(\theta)^{-1/2}$（$\theta$ が無限大のところは NaN） |
| `"EAPsum"` | 群の推定潜在分布の下での合計得点 EAP | 事後標準偏差 |

`slope` は正。指定のない側の境界は適用しない（無限大の $\theta$ は無限大の尺度得点になる）。列は `score`, `theta`,
`theta_se`, `scale_score`, `scale_score_se`（$\text{slope}\cdot$`theta_se`。切らない）, `scale_score_rounded`（NumPy の
`round` で `n_digits` 桁。偶数丸め）。多次元モデル、潜在回帰モデル、未知の項目・群、正でない `slope`、`lowest >= highest`、負の
`n_digits`、真値の方法で減少するテスト特性曲線のいずれかで `SpecificationError`。

`link=`（元が `res` の `LinkResult`）があると、$\theta$ はリンクの目標の尺度上になり、新フォームの得点を基準フォームの
尺度で報告できる。`se=True` で `theta_conversion_se` と `scale_score_conversion_se`（$\text{slope}\cdot$
`theta_conversion_se`）が加わる。変換そのものの、`res` と（リンクがあれば）リンクを求めたすべての推定結果の項目パラメタの
推定によるデルタ法の標準誤差。`theta_se` / `scale_score_se`（受検者の測定誤差）とは別の誤差なので、別に出す。
$\theta$ が無限大のところは NaN。`res.vcov` と、リンクがあれば標準誤差のある推定結果から求めたリンクが要る。

**例**

```python
print(fp.scale_table(res, slope=10.0, intercept=50.0, lowest=20.0, highest=80.0))
```

---

## モデル比較とシミュレーション

### `compare_fits`

```text
compare_fits(*results, names=None) -> DataFrame
```

同じデータへの 2 つ以上の当てはめを、最も制約の強いモデルから弱いモデルの順に並べ、情報量規準と尤度比検定を
まとめる（[ガイド 5 節](guide.ja.md#モデルの比較aicbic尤度比検定)）。$\ell$ を周辺対数尤度、$k$ を自由パラメタ数、
$N$ を回答者数（重み付きの当てはめでは重みの和）として、$\mathrm{AIC}=-2\ell+2k$（Akaike, 1974）、
$\mathrm{SABIC}=-2\ell+k\log\frac{N+2}{24}$（Sclove, 1987）、$\mathrm{HQ}=-2\ell+2k\log\log N$（Hannan & Quinn,
1979）、$\mathrm{BIC}=-2\ell+k\log N$（Schwarz, 1978）。2 行目以降は直前の行と
$X^2=2(\ell_m-\ell_{m-1})$、自由度 $\mathit{df}=k_m-k_{m-1}$ で検定する（Wilks, 1938）。mirt の
`anova(mod1, mod2, ...)` に当たる。

| 引数 | 型 | 説明 |
|---|---|---|
| `*results` | `FitResult` | 同じ回答への 2 つ以上の当てはめ。制約の強いものから |
| `names` | list[str]、省略可 | `model` 列のラベル（既定は `model1`, `model2`, ...） |

**戻り値**: 当てはめごとに 1 行の `DataFrame`: `model`, `n_params`, `loglik`, `aic`, `sabic`, `hq`, `bic`,
`x2`, `df`, `p`。1 行目の `x2`・`df`・`p` は NaN。`df <= 0` のとき `p` は NaN。

**例外**: 当てはめが 2 つ未満、`FitResult` でない引数、`names` が当てはめごとに異なる 1 つのラベルでない、回答者数が
異なる、のいずれかで `SpecificationError`。

**警告**: パラメタ数が増えない、パラメタを増やしたのに対数尤度が下がる、事前分布のある当てはめがある、のいずれかで
`FlexpyirtWarning`。

入れ子関係は確かめられないので利用者の責任。境界の補正（分散を 0 に固定、混合成分を減らす、`DavidianCurve` 対
`Normal`）はしない。

**例**

```python
rasch_fit = fp.fit(fp.Model.uniform(fp.Rasch(), items=items), data)
print(fp.compare_fits(rasch_fit, res, names=["Rasch", "2PL"]))
```

### `simulate_responses`

```text
simulate_responses(source, *, n_obs=None, key, parameters=None, theta=None, group=None,
                   dependence=None, covariates=None) -> SimulatedData
```

推定済みのモデル、または項目パラメタを与えた `Model` から項目反応を生成する
（[ガイド 5 節](guide.ja.md#回答データのシミュレーション)）。各回答者の $\boldsymbol\theta_i$ を所属する群の潜在分布から
引き（または `theta` から取り）、各回答を一様乱数の逆変換
$X_{ij}=\min\{k: u_{ij}\le\sum_{c\le k}P_{jc}(\boldsymbol\theta_i)\}$ で引く（Devroye, 1986）。潜在特性は、
`Normal` は推定された平均・分散・相関、`NormalMixture` は成分ごと、`DavidianCurve` は連続密度（細かいグリッド上の
累積分布関数の逆変換）、`EmpiricalHistogram` は求積点を推定された重みで（推定どおりの離散分布）引く。すべての項目
モデルとモデルの構造（1 次元、`with_factors`、双因子、two-tier、多母集団）に対応する。

| 引数 | 型 | 説明 |
|---|---|---|
| `source` | `FitResult` / `Model` | 当てはめ（その推定値を使う）または仕様 |
| `n_obs` | int / dict[str, int]、省略可 | 回答者数。多母集団モデルでは群ごとの人数、または群 → 人数の対応。`theta` を与えないときは必須 |
| `key` | `jax.Array` | JAX の PRNG キー（`jax.random.key(0)`）。同じキーからは同じデータ |
| `parameters` | DataFrame、省略可 | `Model` のとき（必須）: `Model.fix_from()` と同じ傾き・切片表現の項目バンクで、すべての項目パラメタを含む |
| `theta` | 配列、省略可 | 生成の代わりに使う潜在特性: 1 因子は `(N,)`（または `(N, 1)`）、それ以外は `(N, D)`。`n_obs` は省く |
| `group` | 配列、省略可 | 多母集団モデルで `theta`（または `covariates`）を与えるとき: 各行の群ラベル |
| `dependence` | dict[str, float]、省略可 | テストレットのコピュラ（`Model.with_copula`）がある `Model` のとき（必須）: テストレットごとの依存パラメタ。コピュラ族の範囲内で、全群共通。`FitResult` とは併用不可 |
| `covariates` | DataFrame / 配列、省略可 | 潜在回帰の推定では必須（`theta` を与えるときを除く）: 行ごとに 1 人、$\boldsymbol\theta_i\sim N(\boldsymbol\mu_g+B_g^\top\mathbf x_i,\Sigma_g)$。`n_obs` は省く |

`Model` から生成するときの潜在分布は仕様のもの: `Normal` の `mean` と `var`（因子間相関 0）、または
`NormalMixture` の `means`・`variances`・`weights`。`EmpiricalHistogram` と `DavidianCurve` は推定前に形がないので
`theta` が要る。

**戻り値**: [`SimulatedData`](#simulateddata)。

**例外**: `key`・`n_obs`・`theta`・`group`・`dependence`・`parameters` が不正
（たとえばバンクに項目パラメタが足りない）、または `FitResult` に `parameters` / `dependence` を渡すと `SpecificationError`。

欠測は生成しない。テストデザインや欠測の機構には `responses` の要素を NaN にする。

**例**

```python
simulated_fit = fp.simulate_responses(res, n_obs=500, key=jax.random.key(14))
print(simulated_fit.responses.head())
print(simulated_fit.theta[:5])

simulated_bank = fp.simulate_responses(
    spec, parameters=bank, theta=np.linspace(-2, 2, 5), key=jax.random.key(15)
)
print(simulated_bank.responses)

simulated_groups = fp.simulate_responses(
    res_mg, n_obs={"ref": 300, "focal": 200}, key=jax.random.key(16)
)
print(pd.Series(simulated_groups.group).value_counts())
```

### `SimulatedData`

[`simulate_responses`](#simulate_responses) が返す frozen dataclass。

| 属性 | 型 | 説明 |
|---|---|---|
| `responses` | DataFrame | 項目ごとの `int64` の列（モデルの項目名）、コード `0..K-1`。`fit()` に渡せる |
| `theta` | ndarray | 潜在特性。1 因子は `(N,)`、それ以外は `(N, D)` |
| `group` | ndarray または None | 各行の群ラベル（多母集団モデル）。それ以外は `None` |

---

## 図

図の元になる数値（[ガイド 5 節](guide.ja.md#図)）は DataFrame を返す下の関数で作り（`wright_map_table` は 2 つの DataFrame の名前付きタプル）、
`flexpyirt.plotting` がそれを matplotlib で描く。`item_parameter_covariance` 以外は 1 次元モデル用で、多次元モデルでは `SpecificationError`。

### `item_probabilities`

```text
item_probabilities(res, theta, *, items=None, group=None) -> DataFrame
```

すべての項目モデルのカテゴリ確率（トレースライン）$P_{jk}(\theta)=\Pr(Y_j=k\mid\theta)$、
$k=0,\dots,K_j-1$（mirt の `probtrace()`）。

| 引数 | 型 | 説明 |
|---|---|---|
| `res` | `FitResult` | 推定済みの 1 次元モデル |
| `theta` | float / 1 次元配列 | 潜在特性の値（有限） |
| `items` | str / list[str]（任意） | 含める項目（既定: すべて） |
| `group` | str（任意） | 群名。多母集団モデルでは必須 |

**戻り値**: 項目・カテゴリ・`theta` ごとに 1 行の縦長の `DataFrame`。列は `item`, `category`,
`theta`, `probability`。

**例**

```python
print(fp.item_probabilities(res, theta, items=["q1"]))
print(fp.item_probabilities(res_grm, theta, items=["r1"]).head(8))
```

### `empirical_item_curve`

```text
empirical_item_curve(res, data, *, items=None, n_bins=5, leave_item_out=True, group=None, item_names=None) -> DataFrame
```

EAP の $\theta$ の区間ごとの観測カテゴリ比率と、モデルの確率（Bock, 1972; Yen, 1981）。項目ごとに、その
項目に回答した回答者を EAP 推定値で並べ（同順位は行の順）、$\lfloor n/B\rfloor$ 人ずつの連続する
`n_bins` 個の区間に分ける。余り $c=n\bmod B$ のうち $\lfloor c/2\rfloor$ 人は最初の区間に、残りは
最後の区間に入れる（mirt の `itemfit()` と同じ）。既定では、各項目を、その項目を欠測として
ほかの項目から求めた EAP 推定値で並べる。その項目自身の回答が得点に入っていると、モデルが正しくても
点が曲線より急になるためである。区間 $b$ とカテゴリ $k$ ごとに、EAP の平均
$\bar\theta_b$、区間の回答者のうちカテゴリ $k$ の割合 $O_{bk}$、モデルの確率
$E_{bk}=P_{jk}(\bar\theta_b)$ を返す。`leave_item_out=False` のとき、$n_bO_{bk}$ と $n_bE_{bk}$ は mirt の
`itemfit(fit_stats = "X2", return.tables = TRUE)` の表（セル併合なし）に当たる。

| 引数 | 型 | 説明 |
|---|---|---|
| `res` | `FitResult` | 推定済みの 1 次元モデル |
| `data` | DataFrame / 2 次元配列 | 推定した項目への回答（NaN は欠測。回答者は回答した項目の区間にだけ入る） |
| `items` | str / list[str]（任意） | 含める項目（既定: すべて） |
| `n_bins` | int | 区間の数（mirt の `group.bins`。mirt の既定は 10）。既定 5 |
| `leave_item_out` | bool | 各項目を、ほかの項目から求めた EAP で並べる（既定 `True`）。`False` で mirt と同じく全項目の EAP を使う |
| `group` | 配列（任意） | `data` の各行の群ラベル（多母集団モデルでは必須。区間は群ごとに作る） |
| `item_names` | list[str]（任意） | `data` が配列のときの列名 |

**戻り値**: 項目・区間・カテゴリごとに 1 行の `DataFrame`。列は `item`, `bin`（1, ..., B）, `theta`,
`n`, `category`, `observed`, `expected`（多母集団モデルでは先頭に `group` 列）。

**例外**: `n_bins` が正の整数でないとき、（ある群で）回答数が `n_bins` 未満の項目があるときも
`SpecificationError`。

**例**

```python
print(fp.empirical_item_curve(res, data, items=["q1"], n_bins=5))
```

### `wright_map_table`

```text
wright_map_table(res, data, *, group=None, item_names=None, method="EAP") -> WrightMapTable
```

項目–受検者（Wright）マップの受検者の推定値と項目の位置。項目の位置はサーストン閾値で、
$k=1,\dots,K_j-1$ について $P(Y_j\ge k\mid\theta)=\sum_{c\ge k}P_{jc}(\theta)=1/2$ となる $\theta$
（Wright & Masters, 1982; TAM の `tam.threshold()`）。2PL / Rasch 項目では $b$、GRM 項目では $b_k$ に
等しい。3PL / 4PL 項目では正答確率が 1/2 になる点、GPCM / PCM 項目ではステップ困難度とは異なる値になる。
$[-20, 20]$ で探し（最初の交点を二分法で詰める）、交点がなければ NaN（例: $g\ge1/2$ の 3PL 項目）。
名義項目ではデータのカテゴリ順で数える。

| 引数 | 型 | 説明 |
|---|---|---|
| `res` | `FitResult` | 推定済みの 1 次元モデル |
| `data` | DataFrame / 2 次元配列 | 推定した項目への回答 |
| `group` | 配列（任意） | `data` の各行の群ラベル（多母集団モデルでは必須） |
| `item_names` | list[str]（任意） | `data` が配列のときの列名 |
| `method` | `"EAP"` / `"MAP"` / `"WLE"` | 受検者の推定法。既定 `"EAP"` |

**戻り値**: [`WrightMapTable`](#wrightmaptable)。

**例**

```python
wright = fp.wright_map_table(res, data)
print(wright.persons.head())
print(wright.items)
```

### `WrightMapTable`

2 つの DataFrame の名前付きタプル（`persons, items = wright_map_table(...)` で分解できる）。

| フィールド | 説明 |
|---|---|
| `persons` | 回答者ごとの `theta`。インデックスは `data` のもの（多母集団モデルでは先頭に `group` 列） |
| `items` | 項目の閾値ごとに 1 行: `item`, `category`（$1,\dots,K_j-1$）, `location`（多母集団モデルでは先頭に `group` 列があり、全群の閾値を含む） |

### `item_parameter_covariance`

```text
item_parameter_covariance(res, x="d", y="a", *, items=None, group=None) -> DataFrame
```

項目ごとに 2 つのパラメタの推定値と、その $2\times2$ の標本共分散を返す。共分散は `res.vcov` の
2 つのパラメタの `free_id` のブロックで、推定の `se` の方法に従う。この節のほかの関数と違い、多次元
モデルを含むどのモデルでも使える。固定パラメタは分散と共分散が 0。

| 引数 | 型 | 説明 |
|---|---|---|
| `res` | `FitResult` | `vcov` のある推定済みモデル（`se` が `None` でない） |
| `x`, `y` | str | `res.parameters["param"]` のパラメタ名。既定は `"d"` と `"a"` |
| `items` | str / list[str]（任意） | 含める項目（既定: 両方のパラメタを持つすべての項目） |
| `group` | str（任意） | 群名（既定: 多母集団モデルの全群） |

**戻り値**: 項目ごとに 1 行の `DataFrame`。列は `item`、`x`、`y`（推定値）、`x_var`、`y_var`、
`covariance`、`correlation`（分散が 0 なら NaN）。多母集団モデルでは先頭に `group` 列。

**例外**: `vcov` がないとき、`x == y`、未知の項目・群、パラメタ `x` か `y` を持たない項目、回転した探索的モデルの
傾き（`vcov` に含まれない）では `SpecificationError`。

**例**

```python
print(fp.item_parameter_covariance(res, x="d", y="a", items=["q1", "q2"]))
```

### `latent_density`

```text
latent_density(res, theta=None, *, group=None) -> DataFrame
```

1 次元モデルの、推定した潜在特性の密度 $f_g(\theta)$。

- `Normal`、`DavidianCurve`、`NormalMixture`: 推定値での連続な密度。平均と分散は `res.latent` の `mean` と `var`
  （求積点で正規化した重みではない）。
- `EmpiricalHistogram`: 各節点を中心とする幅 $h$（格子の間隔）の区間で $w_{gq}/h$、格子の外で 0 の階段。積分は 1、平均は
  `res.latent` と同じで、分散は $h^2/12$ だけ大きい。平滑化はしない。

| 引数 | 型 | 説明 |
|---|---|---|
| `res` | `FitResult` | 推定済みの 1 次元モデル |
| `theta` | float / array、省略可 | 潜在特性の値（既定: 推定に使った格子の節点） |
| `group` | str、省略可 | 群の名前（既定: 多群モデルでは全群） |

**戻り値**: 群と `theta` ごとに 1 行の `DataFrame`: `group`、`theta`、`density`。

**例外**: 多次元モデル、潜在回帰（密度が共変量で変わる）、未知の群、有限でない `theta` は `SpecificationError`。

**例**

```python
print(fp.latent_density(res, [-1.0, 0.0, 1.0]))
```

### `expected_score_difference`

```text
expected_score_difference(result, theta, *, items=None, focal=None) -> DataFrame
```

1 次元の多群モデルの、各焦点群 $f$ と参照群 $r$（第 1 群）の期待項目得点の差
$D_{fj}(\theta)=E_{fj}(\theta)-E_{rj}(\theta)$ と、項目についての和（テスト）。潜在密度についての、符号つきの平均と
絶対値の平均が [`dif_effect_sizes`](#dif_effect_sizes) の効果量になる。

| 引数 | 型 | 説明 |
|---|---|---|
| `result` | `FitResult` / `DIFScreenResult` | 多群の推定結果（`DIFScreenResult` ではその `fit`） |
| `theta` | float / array | 潜在特性の値 |
| `items` | str / list[str]、省略可 | 項目（既定: 全項目）。テストの行はこれらの和 |
| `focal` | str / list[str]、省略可 | 焦点群（既定: 第 1 群以外のすべて） |

**戻り値**: 焦点群・項目・`theta` ごとに 1 行の `DataFrame`（各群の最後がテストの行）: `group`、`level`（`"item"` /
`"test"`）、`item`（テストの行では `"test"`）、`theta`、`reference`、`focal`（期待得点）、`difference`。

**例外**: 単一群・多次元のモデル、未知の群や項目、参照群を焦点群に指定、有限でない `theta` は `SpecificationError`。

**例**

```python
print(fp.expected_score_difference(screen, [-1.0, 0.0, 1.0]))
```

### `flexpyirt.plotting`

```text
plot_item_curves(res, items=None, *, data=None, group=None, n_bins=5, leave_item_out=True, theta=None, item_names=None, ax=None) -> Figure
plot_information(res, items=None, *, standard_error=False, group=None, theta=None, ax=None) -> Axes
plot_expected_score(res, *, group=None, theta=None, ax=None) -> Axes
plot_wright_map(res, data, *, group=None, item_names=None, method="EAP", n_bins=30) -> Figure
plot_parameter_ellipses(res, x="d", y="a", *, items=None, group=None, radii=(1.0, 2.0), labels=True, ax=None) -> Axes
plot_common_items(screening, *, parameter=None, labels="flagged", ax=None) -> Figure
plot_latent_density(res, *, group=None, theta=None, normal_reference=False, ax=None) -> Axes
plot_dif_effects(result, items=None, *, level="item", focal=None, density="focal", theta=None, ax=None) -> Figure
plot_local_dependence(result, *, statistic=None, group=None, annotate=False, ax=None) -> Figure
```

`from flexpyirt.plotting import ...` で使う。matplotlib（`pip install "flexpyirt[plot]"`）が必要で、
関数を呼んだときに import する。入っていなければ [`MissingDependencyError`](#missingdependencyerror)
を投げる。matplotlib のオブジェクトを返し、`plt.show()` は呼ばない。既定の `theta` 格子は
$[-4, 4]$ の 161 点。

| 関数 | 描くもの | 数値の出どころ |
|---|---|---|
| `plot_item_curves` | 項目ごとに 1 パネル: 2 値項目は $P(Y=1\mid\theta)$、多値項目は全カテゴリ。`data` があれば観測比率を点で描く。多母集団モデルでは群ごとに 1 本（DIF の図）。`ax=` は 1 項目のとき。`group=` は `data` と一緒に使う行ラベル | [`item_probabilities`](#item_probabilities), [`empirical_item_curve`](#empirical_item_curve) |
| `plot_information` | テスト情報量、または `items` の情報量。`standard_error=True` で SE を第 2 の y 軸（`ax.twinx()`）に描く（テスト情報量だけ。`items` とは併用できない）。`group=` は群名（既定: 全群） | [`test_information`](#test_information), [`item_information`](#item_information) |
| `plot_expected_score` | テスト特性曲線。既定では群ごとに 1 本 | [`expected_score`](#expected_score)（`total`） |
| `plot_wright_map` | 受検者の推定値の横向きヒストグラム（`n_bins` 区間）と項目の閾値を、$\theta$ 軸を共有して並べる | [`wright_map_table`](#wright_map_table) |
| `plot_parameter_ellipses` | 項目ごとの `x` と `y` の推定値と、`radii` の各 $r$ について入れ子の楕円 $\{\xi:(\xi-\hat\xi)^\top\hat\Sigma^{-1}(\xi-\hat\xi)\le r^2\}$（マハラノビス半径。被覆確率は $1-e^{-r^2/2}$ で、1 と 2 なら 39% と 86%。凡例に示す）。内側ほど濃く塗る。群ごとに 1 色。`labels=` で項目名を書く。`vcov` があればどのモデルでも使える | [`item_parameter_covariance`](#item_parameter_covariance) |
| `plot_common_items` | `screen_common_items()` の結果の共通項目: `target` の推定値に対する変換後の `source` の推定値（$b^*=Ab+B$、$a^*=a/A$）と対角線。位置と傾きの 2 パネル（すべて Rasch か PCM なら位置だけ。`parameter="a"` / `"b"` で 1 つ）。残した項目、フラグ付きで残した項目、外した項目で印を変える。`labels=` は名前を書く項目（`"flagged"`、`"all"`、`"none"`）。`ax=` は 1 パネルのとき | [`screen_common_items`](#screen_common_items)（`table`） |
| `plot_latent_density` | 推定した潜在分布の密度。既定では群ごとに 1 本。`EmpiricalHistogram` は格子全体を階段で描く（`theta` で範囲を絞る）。`normal_reference=True` で、平均と分散が同じ正規密度を破線で重ねる | [`latent_density`](#latent_density) |
| `plot_dif_effects` | 項目ごとのパネルに、期待得点の差（焦点群 − 参照群）を焦点群ごとに 1 本描く。`level="test"` は項目の和。効果量の重みになる潜在密度（`density="focal"` / `"reference"`）を別の縦軸で背景に塗り、符号つき・符号なしの効果量を凡例に書く。既定の項目は、`DIFScreenResult` ではフラグの付いた項目、`FitResult` では推定値が群の間で異なる項目。`ax=` は 1 パネルのとき | [`expected_score_difference`](#expected_score_difference)、[`latent_density`](#latent_density)、[`dif_effect_sizes`](#dif_effect_sizes) |
| `plot_local_dependence` | 項目 × 項目のヒートマップ。`LocalDependenceResult`（既定は `statistic="q3_star"`、ほかに `"q3"`、`"cramer_v"`。群ごとのパネル、または `group=`）か `JSIResult`（既定は `"jsi"` で、行が除いた項目。ほかに `"folded"`）を描く。白が 0 で、全パネルの色の幅は共通。対角と値のないペアは灰色。`annotate=True` で値を書く。`ax=` は 1 パネルのとき | [`LocalDependenceResult`](#localdependenceresult)、[`JSIResult`](#jsiresult) |

**例**

```python
from flexpyirt import plotting

figure = plotting.plot_item_curves(res, ["q1", "q5"], data=data)
axes = plotting.plot_information(res, standard_error=True)
axes = plotting.plot_expected_score(res)
figure = plotting.plot_wright_map(res, data)
axes = plotting.plot_parameter_ellipses(res, items=items[:5])
```

---

## 分類

### `classification_accuracy`

```text
classification_accuracy(res, *, cut_scores, method="lee", scale=None, data=None, group=None,
                        item_names=None, score_method="EAP") -> ClassificationResult
```

カット得点による分類の正確さと一貫性（[ガイド 7 節](guide.ja.md#分類の正確さと一貫性)）。カット
$c_1<\dots<c_C$ がカテゴリ $h(v)=\#\{k: v\ge c_k\}=0,\dots,C$ を決める。真の値 $\theta$ で、各方法は観測
カテゴリの確率 $P_h(\theta)$ と真のカテゴリ $t(\theta)$ を与える:

- `"lee"`（Lee, 2010）: $P_h(\theta)=\sum_{s:\,h(s)=h}L(s\mid\theta)$（合計得点の Lord–Wingersky の分布）、
  期待合計得点 $\tau$ で $t(\theta)=h(\tau(\theta))$。整数でないカット $c$ では $s\ge\lceil c\rceil$ が上。
- `"rudner"`（Rudner, 2001, 2005）: $P_h(\theta)=\Phi((c_{h+1}-\theta)/\mathrm{SE})-\Phi((c_h-\theta)/\mathrm{SE})$、
  $\mathrm{SE}=I(\theta)^{-1/2}$、$t(\theta)=h(\theta)$。

点 $\theta_n$ と重み $w_n$（`data` なしでは推定時の求積点と潜在分布の重み = D 法、`data` ありでは受検者の推定値と
重み $1/N$ = P 法。Lathrop & Cheng, 2013）で $A_{tk}=\sum_nw_n[t(\theta_n)=t]P_k(\theta_n)$、
$B_{hk}=\sum_nw_nP_h(\theta_n)P_k(\theta_n)$ とし、正確さ $\sum_hA_{hh}$、一貫性 $\sum_hB_{hh}$、一貫性の
Cohen の κ を返す。cacIRT の `class.Lee()` / `class.Rud()` にあたる。

| 引数 | 型 | 説明 |
|---|---|---|
| `res` | `FitResult` | 推定済みの 1 次元モデル |
| `cut_scores` | float / 配列 | 狭義単調増加のカット。合計得点上では $(0, S_{\max}]$ にあり、異なる得点を選ぶこと |
| `method` | `"lee"` / `"rudner"` | 方法（既定 `"lee"`） |
| `scale` | `"summed_score"` / `"theta"`、省略可 | カットの尺度。既定は方法の本来の尺度。違えばテスト特性曲線で変換する（Lee は $\tau(c)$、Rudner は $\tau^{-1}(c)$） |
| `data` | DataFrame / 2 次元配列、省略可 | 反応。受検者の推定値で平均する（P 法） |
| `group` | 配列、省略可 | `data` の各行の群ラベル（多母集団モデルで `data` を与えるときは必須） |
| `item_names` | list[str]、省略可 | `data` が配列のときの列名 |
| `score_method` | `"EAP"` / `"MAP"` / `"ML"` / `"WLE"` | P 法の推定値（既定 `"EAP"`）。Rudner の SE は常に $I(\hat\theta)^{-1/2}$ |

**戻り値**: [`ClassificationResult`](#classificationresult)。

**例外**: 多次元モデル、未知の `method` / `scale` / `score_method`、不正なカット、テスト特性曲線の範囲外の合計
得点のカット（Rudner）、`data` なしの `group` / `item_names` / `score_method`、P 法での有限でない推定値（極端な
パターンの ML）では `SpecificationError`。

**例**

```python
classification = fp.classification_accuracy(res, cut_scores=[4, 7])
print(classification.summary)
print(classification.by_category.round(3))

rudner = fp.classification_accuracy(res, cut_scores=[0.0], method="rudner", data=data)
print(rudner.accuracy, rudner.consistency)
```

### `ClassificationResult`

[`classification_accuracy`](#classification_accuracy) が返す frozen dataclass。多母集団の結果ではどの
DataFrame にも先頭に `group` 列がつく（2 つの表は `(group, category)` の行索引）。

| 属性 | 内容 |
|---|---|
| `method`, `scale`, `cut_scores`, `approach` | 設定（`approach` は `"D"` か `"P"`） |
| `summary` | 群ごとに 1 行: `accuracy`、`consistency`、`kappa`（P 法では `n` も） |
| `by_category` | `category`、`true_proportion`、`proportion`（観測）、`accuracy`（真が $h$ のとき観測も $h$）、`consistency`（1 回目が $h$ のとき 2 回目も $h$） |
| `by_cut` | `cut`（変換したときは `summed_score_cut` / `theta_cut` も）、`accuracy`、`consistency`、`kappa`、`false_positive`（真は下、観測はカット以上）、`false_negative` |
| `conditional` | 求積点（D）または受検者（P）ごと: `theta`、`weight`、`true_category`、`accuracy`、`consistency`、Lee では `true_score`、Rudner では `se` |
| `accuracy_table` | $A$: 真（行）と観測（列）のカテゴリの同時確率 |
| `consistency_table` | $B$: 独立な 2 回の実施のカテゴリの同時確率 |
| `accuracy`, `consistency`, `kappa` | 単一群の結果の float（多母集団の結果では `SpecificationError`） |

---

## 設定

### `BAEM`

```text
BAEM(tol=1e-4, max_iter=2000, m_step_newton_steps=3, squarem=False, m_step_scale="natural",
     asymptote_m_step="joint", anderson=False,
     warmup_dtype=None, e_step_dtype=None)
```

| 引数 | 説明 |
|---|---|
| `tol` | 連続する採択反復点の間での自由パラメタの最大絶対変化がこれ未満で収束（mirt の `TOL` と同じ定義） |
| `max_iter` | 採択される最大反復回数。到達すると `ConvergenceWarning` |
| `m_step_newton_steps` | 1 回の M-step で進める Newton 法のステップ数。各ステップで期待対数尤度は減らない |
| `squarem` | SQUAREM スキーム S3 加速（Varadhan & Roland, 2008）と単調性・実行可能性の安全装置を有効にする（既定 `False`） |
| `m_step_scale` | `"natural"`（既定）: M-step の Newton 法を範囲つきの自然尺度で行い、境界解にちょうど到達する。`"unconstrained"`: 範囲のあるパラメタ（$g$、$u$、潜在分散、因子間相関、事前分布や編集した範囲で制限された傾き）を $\operatorname{logit}$ / $\log$ 尺度で動かす。範囲のないパラメタは変換しない。目的関数と内点解は同じで、推定値・表・事前分布・SE は自然尺度のまま。境界解には近づくだけ（[ガイド 4 節](guide.ja.md#4-推定する)） |
| `asymptote_m_step` | 3PL / 4PL 項目の M-step。`"joint"`（既定）: $(a, d, g, u)$ をまとめて Newton 法で更新する。`"mixture"`: 混合モデルによる書き直し（EMM。Zheng, Meng, Guo & Liu, 2018）で、漸近線を閉形式で、$(a, d)$ を重み付き 2PL で更新する。最大値・事前分布・SE は同じだが、反復回数がずっと多い（[ガイド 4 節](guide.ja.md#4-推定する)） |
| `anderson` | EM の Anderson 加速（Anderson, 1965; Henderson & Varadhan, 2019）を有効にする。下限か上限の片方だけがあるパラメタは $\log$ 尺度、それ以外は自然尺度で、直近 5 回の EM ステップを組み合わせ、1 反復あたり EM 評価 1 回。提案が範囲を出るか対数事後確率を下げたら EM ステップからやり直す。`squarem` とは同時に指定できない（既定 `False`、[ガイド 4 節](guide.ja.md#4-推定する)） |
| `warmup_dtype` | `None`（既定）または `"float32"`: 最大変化が `warmup_tol` $=\max(10\,\mathtt{tol},10^{-3})$ 未満になるまで `float32` で EM を回し、そこから元の問題で `float64` により `tol` 未満まで回す。推定値・対数尤度・SE は `float64` の段階から得られ、ウォームアップなしの推定と `tol` 程度で一致する。`FitResult.n_warmup_iter` は `float32` の反復回数。`float64` が遅いハードウェア（GPU）向けで、CPU では効果が小さい。`jax_enable_x64` が必要（[ガイド 4 節](guide.ja.md#4-推定する)） |
| `e_step_dtype` | **試験的。** `None`（既定）、`"float16"`、`"bfloat16"`: E ステップの「反応パターン × 項目 × 求積点」の積を、被演算子をこの 16 ビットの型に丸めて計算し、推定の精度で足し合わせる。M ステップ、潜在分布、報告する対数尤度（推定値で計算し直す）、SE はその精度のまま。推定値は全精度の推定と `tol` によらず約 $10^{-3}$（`float16`）・$10^{-2}$（`bfloat16`）ずれる。`ExperimentalWarning` を出す。`warmup_dtype`、`n_starts > 1`、項目デザイン、双因子・two-tier モデル、`Quadrature.adaptive_qmc()` とは使えない（[ガイド 4 節](guide.ja.md#4-推定する)） |

**例**

```python
res_squarem = fp.fit(spec, data, method=fp.BAEM(tol=1e-6, squarem=True), se=None)
print(res_squarem.n_iter, res_squarem.n_em_evaluations, res.n_iter)
```

### `MHRM`

```text
MHRM(n_burn_in=150, n_sem_cycles=100, max_cycles=2000, stopping=None, tol=None, gain=(0.1, 0.75),
     initial_gain=0.2, n_mh_steps=5, target_acceptance=None, n_se_cycles=1000,
     sampler="random_walk", loglik="quadrature", n_loglik_points=1000)
```

Metropolis–Hastings Robbins–Monro 推定（Cai, 2010）。`fit(spec, data, method=MHRM(), key=jax.random.key(0))` のように渡す。
各サイクルで潜在特性をランダムウォーク Metropolis（受検者ごとに 1 本の連鎖）で代入し、完全データ対数尤度で確率的な Newton
ステップを取る。第 I・II 段は $\boldsymbol\eta+\gamma_0\operatorname{clip}(\mathbf H^{-1}\mathbf s,\pm1)$、第 III 段は第 II 段の
反復の平均から始めて Robbins–Monro の更新 $\boldsymbol\Gamma_k=\boldsymbol\Gamma_{k-1}+\gamma_k(\mathbf H_k-
\boldsymbol\Gamma_{k-1})$、$\boldsymbol\eta_k=\boldsymbol\eta_{k-1}+\gamma_k\boldsymbol\Gamma_k^{-1}\mathbf s_k$
（$\gamma_k=(g_1/k)^{g_2}$）を使う。既定値は、停止規則を除いて mirt のもの。多次元モデル（1 群でも多母集団でもよい）で潜在分布が正規のもの（探索的・確認的。潜在相関は
自由でも固定でもよい）と 2PL・GRM・GPCM 項目が対象で、それ以外は `SpecificationError`（事前分布、`weights` / `cluster`、`covariates`、`n_starts > 1`、項目デザイン、潜在回帰、テストレットのコピュラ、1 次元・双因子・two-tier モデルも同様）。結果の `loglik` は、その求積（既定は
3 因子までは直積格子、4〜5 因子は `Quadrature.qmc()`、それ以上は `Quadrature.adaptive_qmc()`）上の推定値での周辺対数尤度で、
採点やその他の機能もその求積で動く。`bootstrap()` は各反復を `key` から分けたキーで 1 つずつ MH-RM で推定し直す
（ブートストラップ SE には推定値と同じく MH-RM のモンテカルロ誤差が入る）。`profile_ci()` は結果の求積上の尤度を BA-EM で
プロファイルし、その求積上の BA-EM の推定結果の区間になる（`Quadrature.adaptive_qmc()` では使えない）。`history` には列 `stage`・`gain`・`acceptance`・
`proposal_scale`・`complete_loglik` が加わる。推定値にはモンテカルロ誤差がある（既定値では、よく決まるパラメタで標準誤差の
約 0.1〜0.3 倍、決まりにくいものではそれ以上）。`tol` を小さくするとサイクルが増える代わりに小さくなる。

| 引数 | 説明 |
|---|---|
| `n_burn_in` | 第 I 段のサイクル数（mirt `BURNIN`）。この間に提案の幅を調整する |
| `n_sem_cycles` | 第 II 段のサイクル数（mirt `SEMCYCLES`）。平均して第 III 段の開始点にする |
| `max_cycles` | 第 III 段の最大サイクル数（mirt `NCYCLES`）。達すると `ConvergenceWarning` |
| `stopping` | 第 III 段の停止規則。`"relative"`（既定）は、それまでの $K$ サイクルの後半の平均の Newton ステップ $u_k=(\eta_{K,k}-\eta_{h,k})/(s_k\sum_{j=h+1}^K\gamma_j)$ を見る。$h=\lfloor K/2\rfloor$ で、$s_k=\sqrt{[\boldsymbol\Gamma_K^{-1}]_{kk}}$ は完全データの標準誤差。$u_k$ のパラメタについての二乗平均平方根が `tol` 未満で、$\lvert u_k\rvert$ の最大が `tol` の 3 倍未満なら収束とする。100 サイクル目から 50 サイクルごとに判定し、意味は受検者数によらない。`"absolute"` は mirt の規則で、パラメタの変化の絶対値の最大が 3 サイクル続けて `tol` 未満なら収束とする。変化はゲインとともに、また受検者数とともに小さくなるので、因子どうしの相関が高い場合などに、大きな標本では最大点から遠いところで収束と報告することがある |
| `tol` | 規則の許容値。`"relative"` では標準誤差の単位（既定 0.25）、`"absolute"` ではパラメタの単位（既定 0.001、mirt の MH-RM の `TOL`）。バージョン 0.5 までの `tol` は常に `"absolute"` の規則のものだったので、`stopping` なしで `tol` だけを指定すると `FlexpyirtWarning` を出す。規則を明示すれば出ない |
| `gain` | 第 III 段のゲイン $(g_1/k)^{g_2}$ の $(g_1, g_2)$。$0.5<g_2\le1$（mirt `gain`） |
| `initial_gain` | 第 I・II 段のゲイン $\gamma_0$ |
| `n_mh_steps` | 受検者・サイクルあたりの Metropolis の歩数（mirt `MHDRAWS`） |
| `target_acceptance` | 第 I 段で提案の幅を合わせる受理率。既定はランダムウォークで 0.3、MALA で 0.574（Roberts & Rosenthal, 1998） |
| `n_se_cycles` | `se="louis"` の Louis の情報量のために推定値で回すサイクル数: $\hat{\mathbf I}=\overline{\mathbf H}-\sum_i\widehat{\operatorname{Cov}}(\mathbf s_i)$（完全データの情報量の平均から受検者ごとのスコアの共分散の和を引く。Louis, 1982） |
| `sampler` | `"random_walk"`（既定）か `"mala"`。`"mala"` は潜在特性を Metropolis-adjusted Langevin algorithm（Roberts & Tweedie, 1996; Oka, Chen & Moustaki, 2025）で引く。提案 $\boldsymbol\theta^*=\boldsymbol\theta+h\nabla\ell_i(\boldsymbol\theta)+\sqrt{2h}\,\mathbf z$ は受検者の完全データ対数尤度 $\ell_i$ の勾配に沿い、この非対称な提案の Metropolis–Hastings 比で受理する。このとき調整するのはステップ幅 $h$（`proposal_scale` に出る）で、パラメタの更新は同じ |
| `loglik` | 結果の `loglik` の求め方。`"quadrature"` は結果の求積上で評価する。`"importance"` は重点サンプリングで推定する（受検者ごとに `n_loglik_points` 個を、その受検者の連鎖の平均を中心とし、そこでの完全データ対数尤度の曲率を精度とする正規分布から引き、対数の 1 次の偏りを補正する。モンテカルロ標準誤差が 1 を超えると `FlexpyirtWarning` で知らせる）。`None` は計算せず、`loglik`・`aic`・`bic` は NaN になり、`compare_fits()` はエラーになる。求積上の評価は、因子数と受検者数が多いと遅いか実行できない。既定: `"quadrature"` |
| `n_loglik_points` | `loglik="importance"` の受検者あたりの抽出数。モンテカルロ標準誤差はその平方根に反比例して小さくなる |

### `SOMALA`

```text
SOMALA(batch_size=None, batch_sampling="permutation", n_burn_in=50, max_epochs=2000, stopping=None, tol=None,
       window=50, n_consecutive=None, n_average=None, gain=(1.0, 0.51), n_steps=1, step_size=None, target_acceptance=None,
       n_se_cycles=1000, loglik=None, n_loglik_points=1000)
```

MALA とミニバッチによる確率的最適化（Oka, Chen & Moustaki, 2025 に基づく）。
`fit(spec, data, method=SOMALA(batch_size=500), key=jax.random.key(0))` のように渡す。潜在特性を Metropolis-adjusted
Langevin algorithm（[`MHRM`](#mhrm) の `sampler="mala"` を参照）で引き、パラメタを完全データ対数尤度の確率的勾配に沿って
動かす。1 エポックは、受検者の無作為な置換を `batch_size` 人ずつ $B$ 個のバッチに切ったものの 1 巡で、バッチ $S$ ごとに
その受検者だけを引き直して

$$\boldsymbol\eta\leftarrow\boldsymbol\eta+\frac{\gamma_t}{B}\operatorname{clip}\Big(
\mathbf C^{-1}\frac1n\sum_{i\in S}\nabla_{\boldsymbol\eta}\ell_i(\boldsymbol\theta_i;
\boldsymbol\eta),\pm1\Big),\qquad\gamma_t=g_1t^{-g_2}$$

と更新する。$t$ はエポックの番号、$\mathbf C$ は受検者あたりの完全データ情報量の移動平均で、項目パラメタは
対角だけ、互いに強く結びつく潜在分布の平均・分散・相関はブロック全体を使う（エポックごとに 1 回更新）。推定値は、直近 `n_average`
エポックのすべての更新についてのパラメタの Polyak–Ruppert 平均（Polyak & Juditsky, 1992; Ruppert, 1988）。ステップの
スケール（前処理 $\mathbf C$、$B$ で割ること）は論文と異なる（論文の更新には前処理がない）。すべて自由な相関行列は、
コレスキー因子の行を単位ノルムに正規化し直す形で更新するので、常に相関行列のままになる。

確認的モデルで `table` を渡さないときは、同じ負荷のパターンの線形因子モデルを応答の相関に当てはめ、そこから始める。
各受検者の特性を、このモデルのもとで応答を所与として抽出し、パラメタはその特性に最もよく合う値から始める。因子が多い
とき、最初のエポックがかなり短くなる。`table` を渡したときはその `value` 列が
初期値になり、探索的モデルは通常の初期値から始まる。
対象のモデル、結果の `loglik` と求積、`se="louis"` は [`MHRM`](#mhrm) と同じ。`bootstrap()`（各反復を推定結果の
設定の SOMALA で、推定値から始めて推定し直す）と `profile_ci()`（結果の求積上の BA-EM。6 因子以上で既定の
`Quadrature.adaptive_qmc()` では使えない）も同様。`history` はエポックごとに 1 行で、列 `stage`（1 はバーンイン、2 はその後）・`gain`・
`acceptance`・`step_size`・`complete_loglik`（受検者あたり）を持つ。推定値にはモンテカルロ誤差があり、平均を長くする
（`n_average`）と小さくなる。

| 引数 | 説明 |
|---|---|
| `batch_size` | パラメタの 1 回の更新に使う受検者数。`None` は全員（1 エポックに 1 回の更新） |
| `batch_sampling` | 1 エポックのバッチの作り方。`"permutation"`（既定）は受検者の無作為な置換を切り分けるので、同じ受検者が 1 エポックの 2 つのバッチに入ることはない。`"independent"` は論文のコードと同じく、バッチごとに全受検者から非復元で引き直す。1 エポックの中で複数のバッチに入る受検者も、一度も入らない受検者もいる |
| `n_burn_in` | 最初のエポック数。この間に MALA のステップ幅を調整する。平均には入れない |
| `max_epochs` | バーンインの後の最大エポック数。達すると `ConvergenceWarning` |
| `stopping` | 停止規則。`"relative"`（既定）は、推定値に平均する直近 `n_average` エポックの前半と後半の平均 $\bar\eta_{1k}$、$\bar\eta_{2k}$ を比べ、$(\bar\eta_{2k}-\bar\eta_{1k})/s_k$ のパラメタについての二乗平均平方根が `tol` 未満で、絶対値の最大が `tol` の 3 倍未満なら収束とする。$s_k=\sqrt{[\mathbf C^{-1}]_{kk}/N}$ は完全データの標準誤差で、規則の意味は受検者数によらない。`"absolute"` は論文の規則で、`window` エポックの隣り合う窓のパラメタの平均の差の絶対値の最大が `tol` 未満なら収束とする。標本が小さいと届きにくく、大きいと早く止まる |
| `tol` | 規則の許容値。`"relative"` では標準誤差の単位（既定 0.5）、`"absolute"` ではパラメタの単位（既定 0.05）。バージョン 0.5 までの `tol` は常に `"absolute"` の規則のものだったので、`stopping` なしで `tol` だけを指定すると `FlexpyirtWarning` を出す。規則を明示すれば出ない。`max_epochs` に達したときは、`ConvergenceWarning` が到達した値を示す |
| `window` | 判定の間隔のエポック数（`"absolute"` では窓の幅でもある） |
| `n_consecutive` | 続けて満たすべき判定の回数。既定は `"relative"` で 1、`"absolute"` で 10 |
| `n_average` | 推定値に平均するエポック数。既定は `"relative"` で 500、`"absolute"` で `window * n_consecutive`。`"relative"` の最初の判定はこのエポック数の後 |
| `gain` | エポックのゲイン $\gamma_t=g_1t^{-g_2}$ の $(g_1, g_2)$。$0.5<g_2\le1$ |
| `n_steps` | バッチの受検者あたりの MALA の歩数 |
| `step_size` | MALA のステップ幅 $h$。既定では 0.1 から始め、ウォームアップとバーンインの間 `target_acceptance` に合わせて調整し、その後は減衰するゲインで調整を続ける。値を渡すとその値で固定する |
| `target_acceptance` | ステップ幅を合わせる受理率。既定は 0.574（Roberts & Rosenthal, 1998） |
| `n_se_cycles` | `se="louis"` の Louis の情報量のために推定値で回すサイクル数 |
| `loglik` | 結果の `loglik` の求め方。`"quadrature"` は結果の求積上で評価する。`"importance"` は重点サンプリングで推定する（受検者ごとに `n_loglik_points` 個を、その受検者の連鎖の平均を中心とし、そこでの完全データ対数尤度の曲率を精度とする正規分布から引き、対数の 1 次の偏りを補正する。モンテカルロ標準誤差が 1 を超えると `FlexpyirtWarning` で知らせる）。`None` は計算せず、`loglik`・`aic`・`bic` は NaN になり、`compare_fits()` はエラーになる。求積上の評価は、因子数と受検者数が多いと遅いか実行できない。既定: `None` |
| `n_loglik_points` | `loglik="importance"` の受検者あたりの抽出数。モンテカルロ標準誤差はその平方根に反比例して小さくなる |

**例**

```python
res_mhrm = fp.fit(two_factor, data_2d, method=fp.MHRM(), key=jax.random.key(17), se=None)
print(res_mhrm.items[["item", "a1", "a2", "d"]].round(2))
print(res_2d.items[["item", "a1", "a2", "d"]].round(2))
```

### `Quadrature`

```text
Quadrature.equispaced(n_points=61, *, bounds=(-6.0, 6.0))
Quadrature.default(n_factors=1, *, bounds=(-6.0, 6.0))
Quadrature.gauss_hermite(n_points=21)
Quadrature.qmc(n_points=5000, *, mean=None, cov=None)
Quadrature.adaptive_qmc(n_points=2048, *, sequence="sobol", max_stages=100, stage_tol=0.01,
                        stage_iterations=10, proposal_scale=None)
quadrature.with_proposal(mean, cov)
```

等間隔の求積格子（両端を含む）。2・3 次元では直積格子として使う。`Quadrature.default(n_factors)` は
mirt の既定と同じく、1 因子で 61 点、2 因子で各軸 31 点（$31^2 = 961$）、3 因子で各軸 15 点
（$15^3 = 3{,}375$）、区間 $[-6, 6]$ を返す。`nodes()` は 1 次元軸 `(n_points,)`、`grid(n_factors)` は
直積格子 `(n_points**n_factors, n_factors)` を返す。軸あたり点数は 3 以上、範囲は有限で `lower < upper`。

`Quadrature.gauss_hermite(n_points)` は `Normal` 潜在分布用に Gauss–Hermite 節点 $\sqrt2\,x_q$（次元あたり 3–200 点、
2・3 次元では直積則）を使い、推定した平均・共分散に合わせて重みを付け直す。`base_log_weights(n_factors)` は
節点ごとの固定の対数重み（等間隔格子では 0）を返す。`NormalMixture` でも使える（各成分はその平均・分散の `Normal` と同じ重みを受け取る）。`EmpiricalHistogram`・`DavidianCurve` とは併用できない。

`Quadrature.qmc(n_points)` は直積格子の代わりに固定の準モンテカルロ節点 `n_points` 個（Halton 点を $\Phi^{-1}$ で写したもの）を使う。
6 因子までの多次元 `Normal` モデル用（`MHRM` の既定は 4〜5 因子。1 次元・双因子・two-tier モデルでは使えない）。
6 因子では 16,384 点以上が必要で、60 項目以上なら 65,536 点程度がよい。
`grid(n_factors)` が節点を返す。`mean` と `cov`（両方か、どちらもなしか）を与えると節点を $N(\mathbf m, \mathbf C)$ に
移し、潜在密度とその提案分布の比で重みを付ける。`with_proposal(mean, cov)` は同じ格子に提案分布を付けたものを返す。
与えないときの `fit()` は $N(\mathbf 0, \mathbf I)$ の節点で 1 回推定してから、推定した潜在平均・共分散に節点を移して推定し直す。

`Quadrature.adaptive_qmc(n_points)` は回答パターンごとに `n_points` 個の節点（スクランブルした `"sobol"` または `"halton"` の
`sequence`）を持ち、パターンの事後平均を中心に事後共分散の Cholesky 因子で広げる（Schilling & Bock, 2005）。2〜9 因子、
1 群以上、`Normal` 潜在分布が対象。節点は高々 `stage_iterations` 反復の段の間は固定し、段の間に現在の推定値へ
中心を移す（高々 `max_stages` 段）。1 段の改善が `stage_tol` 未満になれば終わる。`proposal_scale` は提案分布の幅を広げる倍率
（既定 1.2、潜在分散または相関が自由なら 1.5。5 因子を超える `MHRM` の既定）。全パターンで共有する節点がないので、
`nodes()`・`grid()`・`base_log_weights()` は `SpecificationError`。

**例**

```python
res_gh = fp.fit(spec, data, quadrature=fp.Quadrature.gauss_hermite(21), se=None)
res_wide = fp.fit(spec, data, quadrature=fp.Quadrature.equispaced(101, bounds=(-8.0, 8.0)), se=None)
print(res.loglik, res_gh.loglik, res_wide.loglik)
```

---

## 例外と警告

### `flexpyirt.errors`

`from flexpyirt.errors import ...` で使う。

**例**

```python
try:
    fp.fit(spec, data.drop(columns="q1"))
except fp.errors.SpecificationError as error:
    print(error)
```

#### `FlexpyirtError`

flexpyirt が意図して出すすべての例外の基底クラス。

`SpecificationError` と警告のクラスは flexpyctt と共通で（`flexpyctt.errors` で定義し、ここで再公開している）、
`FlexpyirtError` と `FlexpyirtWarning` は flexpyctt の基底クラス `FlexpycttError`、`FlexpycttWarning` と同じクラス
である。したがって、flexpyirt のクラスで捕まえれば flexpyctt の関数が出したものも捕まえられる。

#### `SpecificationError`

仕様とデータの矛盾。列の過不足、範囲外の値、データに現れないカテゴリ、存在しない項目・パラメタの固定、
ParameterTable の不正な編集、群ラベルの不一致など。推定の前に出る。`ValueError` を継承。

#### `IdentificationError`

尺度が識別できない指定。例: アンカーなしで焦点群の平均・分散を推定、固定項目なしで単一群の平均を推定。
推定の前に出る。`ValueError` を継承。

#### `MissingDependencyError`

任意依存が入っていない。例: `flexpyirt.plotting` の matplotlib（`flexpyirt[plot]` を入れる）。
`import flexpyirt` には不要。`ImportError` を継承。

#### `PrecisionError`

もう送出しない。JAX の 64 ビット浮動小数点が無効なとき flexpyirt は `float32` で計算する
（[`PrecisionWarning`](#precisionwarning) を参照）。`except PrecisionError` が import できるよう残している。
`RuntimeError` を継承。

#### `PrecisionWarning`

Python のプロセスごとに 1 回出る。JAX が 32 ビットモード（`jax_enable_x64` が無効）で flexpyirt が `float32` で
計算するとき、および GPU・TPU 上で `float64` で計算するとき（多くの場合 `float32` の方がずっと速い）。`float64` で
計算するには JAX の配列を作る前に `jax.config.update("jax_enable_x64", True)` を呼び、`float32` で計算するには
無効のままにする。`FlexpyirtWarning` を継承。

#### `FixedLatentWarning`

`Model.fix()` / `fix_from()` で項目を固定しているのに、参照群の潜在分布の平均か分散が固定のまま（既定は
$N(0, 1)$）のときに `fit()` が出す。固定項目がすでに尺度を決めているので、`with_latent(Normal.free())`
で自由にする（群があるときは `with_groups()`、多次元モデルは `parameter_table()` の `free` 列）。制約を
意図している場合はこの警告を抑止する。`FlexpyirtWarning` を継承。

#### `FlexpyirtWarning`

flexpyirt が出すすべての警告の基底クラス（`UserWarning` を継承）。情報行列が正定値でない場合、
焦点群の平均が 1 つのパラメタだけでつながっている場合、または事前分布が有効なモデルで `FitResult.aic` /
`FitResult.bic` を参照した場合に直接出る。

#### `ConvergenceWarning`

`max_iter` までに収束しなかった、または SQUAREM が通常 EM（$\theta_2$）へ頻繁に退避した（5 回以上かつ全反復の 50% 超）。`MHRM` が `max_cycles` に、`SOMALA` が `max_epochs` に達したとき、リンクや `irt_equate()` の真値の解法が収束しなかったときにも出る。

#### `HeywoodWarning`

推定後、自由な項目パラメタが有限の境界から `1e-4` 以内に到達した（3PL / 4PL で `g` が 0 付近、`u` が 1 付近
など）か、自由な傾きが $|a| > 20$ になった場合に出る。該当する項目名をすべて列挙する。`NormalMixture` の解が退化した
場合（重みが `1e-3` 未満、標準偏差が格子間隔の半分未満、平均が格子の外のいずれかの成分、または 2 つの成分の一致）にも出る。

#### `NotPositiveDefiniteWarning`

`polychoric()` でペアごとの行列が正定値でなく、`smooth=True` により平滑化したときに出る。

#### `ScreeningWarning`

`screen_common_items()` で、フラグの立った項目をアンカーに残したまま純化が止まったときに出る。`max_iter` 回の除外を
使い切ったか、除外すると `min_items` 項目を下回る場合。
