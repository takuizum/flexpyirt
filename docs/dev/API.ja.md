# flexpyirt 公開 API スケッチ

[English](API.md) | 日本語

> **実装済みの API は [API リファレンス](../reference.ja.md) と [ユーザーガイド](../guide.ja.md) を参照。**
> このファイルは設計段階のスケッチで、未実装の機能（`TruncNormal` など）も含む。

> 目標: 「仕様（Spec）・推定（fit）・結果（FitResult）」を分ける。仕様は不変オブジェクトで、メソッドチェーンは新しい仕様を返す。
> ここに書いたシグネチャは設計案。実装時に変える場合はこのファイルを先に更新する。

## 1. 最小例（単一群 2PL）

```python
import jax

jax.config.update("jax_enable_x64", True)

import pandas as pd
from flexpyirt import Model, TwoPL, fit

df = pd.read_csv("responses.csv")  # 列 = 項目, 0/1, 欠測 NaN
spec = Model.uniform(TwoPL(), items=df.columns)
res = fit(spec, df)

res  # Jupyter では表（_repr_html_）
res.items  # DataFrame: item, a, b(=-d/a), a_se, b_se, ...
res.loglik, res.aic, res.bic, res.sabic, res.hq
res.person_loglik(df)  # ndarray (N,): 行ごとの対数周辺尤度。和は res.loglik
res.score(df, method="EAP")  # DataFrame: theta, se
res.person_fit(df)  # DataFrame: theta, lz, infit, z_infit, outfit, z_outfit, n_items
res.item_fit(df, statistics=("infit", "outfit"))  # item, infit, z_infit, outfit, z_outfit
```

## 2. 混合形式 + 事前分布（MAP）

```python
from flexpyirt import Model, ThreePL, GRM, LogNormalPrior, BetaPrior, fit

spec = (
    Model.from_items(
        {
            **{f"mc{i:02d}": ThreePL() for i in range(1, 31)},
            **{f"cr{i}": GRM(n_categories=4) for i in range(1, 6)},
        }
    )
    .prior(param="a", dist=LogNormalPrior(0.0, 0.5))
    .prior(param="g", dist=BetaPrior(5, 17), items=lambda name: name.startswith("mc"))
)
res = fit(spec, df)
res.log_posterior, res.loglik
```

## 3. 多母集団（部分アンカー）

```python
from flexpyirt import Model, TwoPL, Normal, EmpiricalHistogram, fit

anchors = [f"q{i:02d}" for i in range(1, 11)]

spec = (
    Model.uniform(TwoPL(), items=df.columns.drop("form"))
    .with_groups(
        ref=Normal.standard(),  # 参照群 N(0,1) 固定
        focal=Normal.free(),  # 平均・分散を推定
    )
    .equal_across_groups(items=anchors)  # アンカー項目は全パラメタ群間等値
)
res = fit(spec, df.drop(columns="form"), group=df["form"])
res.latent  # DataFrame: group, mean, var, mean_se, var_se
res.items  # group 列つき（等値項目は同値）
```

EH にしたい場合は全群を `EmpiricalHistogram()` にする（EH と `Normal` は群の間で混在できない）。参照群のヒストグラムは標準化される。

## 4. 固定パラメタ推定（FIPC）

```python
bank = pd.read_csv("item_bank.csv")  # item, a, d（または a, b）
spec = (
    Model.uniform(TwoPL(), items=df.columns)
    .fix_from(bank, items=anchors, parameterization="irt")  # a, b で与えてもよい
    .with_latent(Normal.free())  # FIPC では潜在分布を推定（DESIGN §4.5）
)
res = fit(spec, df)
```

個別に固定: `.fix(item="q01", a=1.2, d=0.3)`。

## 5. パラメタ表を直接編集（上級者向け、mirt の pars='values' 相当）

```python
table = spec.parameter_table(df)  # 長形式 DataFrame（DESIGN §5.1）
table.loc[(table.item == "q05") & (table.param == "a"), ["value", "free"]] = [1.0, False]
res = fit(spec, df, table=table)  # 表が spec より優先
```

## 6. 推定オプション

```python
from flexpyirt import BAEM, Quadrature

res = fit(
    spec,
    df,
    method=BAEM(tol=1e-4, max_iter=2000, squarem=True, m_step_newton_steps=5),
    quadrature=Quadrature.equispaced(61, bounds=(-6, 6)),  # または Quadrature.gauss_hermite(41)
    se="oakes",  # "oakes" | "hessian" | "crossprod" | "sandwich" | None
    progress=True,  # EM の反復を stderr に表示（FLEXPYIRT_PROGRESS=0 で止まる）
    verbose=False,  # 1/True: 段階ごとにログを 1 行、2: 反復ごとにも（ロガー "flexpyirt"）
)
# verbose= は内部状態を標準の logging のロガー "flexpyirt" に報告する（水準 1 は INFO、2 は DEBUG）。
# ハンドラを設定していなければ stderr に出る（DESIGN §50）。bootstrap() / FitResult.bootstrap() と
# rotate() / FitResult.rotate() にもある。
# 標本ウェイトとクラスタ抽出（学校の中の生徒）: 標本設計に基づくサンドイッチ SE。
res_cl = fit(spec, df, weights=w, cluster=school, se="sandwich")
# float32 でウォームアップしてから float64 で tol まで（GPU 向け。DESIGN §29）。res_w.n_warmup_iter が反復回数。
res_w = fit(spec, df, method=BAEM(warmup_dtype="float32"))
# 精度は JAX のフラグに従う: jax_enable_x64 なしでは float32（res.dtype。DESIGN §44）。
# 試験的: E ステップの積を 16 ビットで計算し、推定の精度で足し合わせる。
res_h = fit(spec, df, method=BAEM(e_step_dtype="bfloat16"))

# 複数の初期値をまとめて推定し（1 つのバッチ計算）、最もよい解を採る。
res_ms = fit(spec, df, n_starts=8, key=jax.random.key(0))  # res_ms.starts に一覧
(
    res.converged,
    res.n_iter,
    res.history,
)  # history: DataFrame(iter, loglik, log_posterior, max_change, ...)
```

## 6.1 M1 時点で実装済みの範囲
- 項目モデル: `TwoPL`, `Rasch`。潜在分布: `Normal`（`Normal.standard()`, `Normal.free()`, `Normal(free_var=True)`）。
  全項目 Rasch の単一群では既定で分散自由（DESIGN §4.5）。
- `fit(spec, data, *, group=None, table=None, item_names=None, method=None, quadrature=None, se="oakes")`。
  `se` は `"oakes" | "hessian" | None`。`group=` は M2 まで `NotImplementedError`。
- `BAEM(tol=1e-4, max_iter=2000, m_step_newton_steps=3)`（`squarem` は M3）。
  `Quadrature.equispaced(n_points=61, bounds=(-6, 6))`。Gauss–Hermite は `Quadrature.gauss_hermite(n)`（DESIGN §15.44）。準モンテカルロは 2〜6 因子用の `Quadrature.qmc(n_points=5000)`（DESIGN §31。6 因子では 16,384 点以上。4 因子以上ではこれか `Quadrature.adaptive_qmc()` が必須。VALIDATION V60 で mirt の細かい直積格子の EM と照合）。
- `Model.uniform`, `Model.from_items`, `.fix(item=..., a=..., d=...)`, `.with_latent(...)`, `.parameter_table(data)`。
- `FitResult`: `items`, `latent`, `parameters`（表 + `estimate`, `se`）, `vcov`, `loglik`, `aic`, `bic`,
  `converged`, `n_iter`, `history`, `score(data, method="EAP")`。
- 入力は 0/1 の pandas / polars DataFrame または numpy 配列（`item_names=`）。欠測は M2 まで `SpecificationError`。

## 6.2 M2 で追加された範囲
- 項目モデル `GRM(n_categories=K)`（カテゴリ $0..K-1$）。欠測（NaN, MAR）を受け付ける。
- 多母集団: `Model.with_groups(ref=Normal.standard(), focal=Normal.free())`（最初が参照群。#79 以降は
  位置引数のマッピング `with_groups({"ref": ..., "s01": ...})` も受け付け、多数の群や識別子でないラベルに使う。#75 以降は
  全群が同じ次数の `DavidianCurve` または同じ成分数の `NormalMixture` を使ってもよく、群ごとに形を持つ）、
  `.equal_across_groups(items=..., params=None)`、`fit(..., group=labels)`。`FitResult.items` は `group` 列つき、
  `score(data, group=labels)`。
- FIPC: `Model.fix_from(bank, items=None, parameterization="slope_intercept" | "irt")` + `.with_latent(Normal.free())`。
- 識別不能な仕様（アンカーなしで焦点群自由、固定項目なしで平均自由など）は fit 前に `IdentificationError`。

## 6.3 M3 で追加された範囲
- 項目モデル: `ThreePL`, `FourPL`, `GPCM(n_categories=K)`, `PCM(n_categories=K)`（境界解で `HeywoodWarning`）。
- SQUAREM 加速: `BAEM(squarem=True)`（スキーム S3 と単調性・実行可能性の安全装置。
  `FitResult.n_em_evaluations`, `FitResult.n_safeguards`）。
- Anderson 加速: `BAEM(anderson=True)`（#155。非拘束尺度で履歴 5、1 反復あたり EM 評価 1 回、やり直しの安全装置。
  `squarem` とは排他。DESIGN.md §15.50）。
- 事前分布と MAP 推定: `log_pdf` を持つ `NormalPrior(mean, sd)`, `LogNormalPrior(mean_log, sd_log)`,
  `BetaPrior(a, b)` を `Model.prior(*, param, dist, items=None)` または ParameterTable の `prior` 列で指定。
  `FitResult.log_posterior`（事前分布なしでは `loglik` と同値）、`history["log_posterior"]`、
  事前分布ありの `aic`/`bic` での `FlexpyirtWarning`、`se="oakes"`・`se="hessian"` 両方への事後情報行列。
  群の潜在分布の平均と分散には `Model.latent_prior(*, mean=None, covariance=None, groups=None)`（`NormalPrior` と
  `InverseWishartPrior`。DESIGN §53）。それ以外の潜在分布パラメタへの事前分布は `SpecificationError`。

## 6.4 コピュラ IRT（DESIGN §40）

どちらのモデルも利用者向け文書に載せている: ガイド 22 節、理論 21 節、API リファレンスの `Model.with_copula()`、
`flexpyirt.copulas` のクラス、`FactorCopula`、`FactorCopulaKernel`、`LinkCopula`。それぞれのモジュールから import する
（トップレベルには再公開しない）。

```python
from flexpyirt import Model, TwoPL, fit
from flexpyirt.copulas import Frank, BoundaryMixture
from flexpyirt.factor_copula import FactorCopula

# A. Residual dependence inside testlets: the item response functions stay as they are.
spec = Model.uniform(TwoPL(), items=df.columns).with_copula(
    testlets={"passage1": ["q01", "q02", "q03"], "passage2": ["q07", "q08"]},
    copula={"passage1": Frank(), "passage2": BoundaryMixture()},
)
res = fit(spec, df)
res.copulas  # testlet, copula, items, delta, delta_se, kendall_tau, kendall_tau_se
res.local_dependence(df).pairs  # what the copulas leave unexplained
res.m2(df)

# B. Items linked to the latent variable by a copula instead of a logistic curve.
spec = Model.from_items({name: FactorCopula(4, link="gumbel") for name in df.columns})
res = fit(spec, df)
```

- A のコピュラは `Frank`、`CookJohnson`、`BoundaryMixture`、`GumbelHougaard`（`flexpyirt.copulas`）。単一群・多母集団、
  すべての潜在分布、多次元モデル（双因子・two-tier モデルでは、テストレットは 1 つの特殊因子の中に収める）。多母集団では群ごとに `delta_<testlet>` の行があり、パラメタ表で同じ `free_id` を与えると
  群間で等しくなる。A では `fit(method=MHRM())`・`fit(method=SOMALA())`・`project()`・`dif_effect_sizes(data=)` は
  `SpecificationError`（DESIGN §40.3、§40.6）。
- A で使える機能と、テストレット内の依存のもとでのそれぞれの定義は DESIGN §40.6 にまとめてある。
  `simulate_responses(spec, parameters=bank, dependence={"passage1": 2.0, ...})` で `Model` からシミュレーションする。
  テストレットの項目の `item_information()` は、その項目の反応だけの情報量。
- B のリンクは `"normal"`、`"t"`（自由度 `nu` は固定、既定 5）、`"frank"`、`"gumbel"`、`"survival_gumbel"`。1 因子、または
  `Model.with_factors(...)` で直交する 2 因子（`FactorCopula(n_categories, link=, nu=)`。DESIGN §40.8）。
  利用者向け文書には、B の多母集団・適合度・情報関数は検証していないと書いている。

## 6.5 M3 のあとに加わったもの（名前のみ。実装済みのシグネチャは API リファレンス）
- 推定: `BAEM(squarem=, anderson=, warmup_dtype=, m_step_scale=, asymptote_m_step=)`、`MHRM(...)`
  （`fit(..., method=MHRM(), key=)`、DESIGN §42）、`SOMALA(...)`（`fit(..., method=SOMALA(batch_size=), key=)`、
  DESIGN §46）、`fit(..., weights=, cluster=, covariates=, n_starts=,
  start_scale=, key=)`、`Quadrature.qmc()` / `Quadrature.adaptive_qmc()`。
- モデルの構造: `Model.with_factors()`、`.with_bifactor()`、`.with_two_tier()`、`.with_exploratory_factors()`、
  `.with_latent_regression()`、`.with_item_design()`、`.with_copula()`。
- 探索的モデル: `rotate()`、`Rotation`、`Loadings`、`FitResult.loadings()`、`FitResult.rotate()`。
- 推測: `FitResult.bootstrap()`（`BootstrapResult`）、`.wald()`、`.profile_ci()`、`.lagrange()`。
- `pool_plausible_values()`（Rubin の規則。`PooledEstimate`）。
- `flexpyirt.experimental`（トップレベルには再公開しない）。推定を行う関数（6 つのギブスサンプラー、
  `consensus_calibration()`、`link_periods()`、`population.consensus_population()`）は呼ぶたびに
  `ExperimentalWarning` を出す。それ以外は出さない（収束診断、`waic()`・`psis_loo()` などの規準、`GibbsPriors`、結果のメソッド、
  `population` のほかの関数）。内容: ギブスサンプリングによる
  ベイズ推定（DESIGN §43）。`gibbs_probit_2pl`、`gibbs_logistic_2pl`、`gibbs_logistic_rasch`、`gibbs_probit_graded`、
  `gibbs_probit_3pl`、`gibbs_logistic_3pl`、`GibbsPriors`、`GibbsResult`、収束診断（`rhat`、`rhat_basic`、`ess_basic`、`ess_bulk`、`ess_tail`、
  `mcse_mean`、`mcse_sd`）。`group=`、`factors=`（探索的も）、1 因子の 3PL の周辺化した受験者の更新を含む。ドローでの周辺尤度による
  モデル評価: `GibbsResult.person_loglik()`、`waic()`、`psis_loo()`、`GibbsResult.to_inference_data(data)` の
  `log_likelihood` グループ（DESIGN §54.5、§54.7）。周辺 DIC（`dic()`、`GibbsResult.person_loglik_at_mean()`）、モデルの
  比較（`compare_elpd()`、`stacking_weights()`、`pseudo_bma_plus_weights()`）、`pareto_k_threshold()`（DESIGN §54.9.10）。
  別々に較正した期間のコンセンサス較正: `consensus_calibration()`（`ConsensusResult`。DESIGN §47.11〜§47.25）と
  `link_periods()`（`PeriodLinks`。DESIGN §49.14）。

## 7. 主なクラス・関数の一覧

推定済みのモデルを使わない道具（下の表の `polychoric` から `logistic_dif` まで。`model_parallel_analysis` と
`dimensionality` を除く）は flexpyctt で定義し、flexpyirt が再公開する。これらは JAX の `key` の代わりに `rng`
（シードまたは `numpy.random.Generator`）を取る。`flexpyirt.polychoric` は JAX 版、`flexpyctt.polychoric` は
NumPy / SciPy 版（DESIGN.md §16.18）。

| 名前 | 種類 | 役割 |
|---|---|---|
| `Model` | frozen dataclass | 仕様全体。`uniform`, `from_items` で生成、`.fix`, `.fix_from`, `.prior`, `.equal_across_groups`, `.equal_across_items`, `.with_groups`, `.with_latent`, `.parameter_table` |
| `Rasch`, `TwoPL`, `ThreePL`, `FourPL`, `GRM`, `GPCM`, `PCM`, `Nominal` | frozen dataclass（`ItemModel` を満たす） | 項目モデル |
| `items.ItemModel`, `items.ItemKernel`, `items.register_item_model` | Protocol、関数 | ユーザー定義の項目モデルとその JSON 登録（DESIGN §20） |
| `Normal`, `EmpiricalHistogram`, `DavidianCurve`, `NormalMixture` | frozen dataclass（`LatentDist` を満たす） | 潜在分布。`Normal.standard()`, `Normal.free()`, `DavidianCurve(degree)`, `NormalMixture(n_components)` |
| `LogNormalPrior`, `NormalPrior`, `BetaPrior`, `LogitNormalPrior`, `InverseWishartPrior`, `TruncNormal`（未実装） | frozen dataclass | 事前分布（`log_pdf` を持つ）。潜在分布の `Normal` と名前がぶつからないよう事前分布側は `NormalPrior` |
| `BAEM`, `MHRM`, `SOMALA`, `Quadrature` | frozen dataclass | 推定設定。`MHRM`（Metropolis–Hastings Robbins–Monro。DESIGN §42）と `SOMALA`（MALA とミニバッチによる確率的最適化。DESIGN §46）は `fit(..., key=)` が必要 |
| `fit` | 関数 | 推定。`FitResult` を返す。`n_starts` / `start_scale` / `key` で複数の初期値を 1 つのバッチで推定し、最もよい解を採る（DESIGN §30） |
| `enable_compilation_cache` | 関数 | JAX のコンパイル結果をディスクに残す設定（`jax_compilation_cache_dir`）を有効にする。後のプロセスはコンパイルせずに読み込む。キャッシュのディレクトリを返す。import 時には呼ばない（DESIGN §28） |
| `FitResult` | クラス | 結果（`items`, `latent`, `parameters`, `vcov`, `loglik`, `score`, `summary`, `item_fit`, `person_fit`, `local_dependence`, `jsi`, `dif`, `m2`, `to_json` / `from_json`）。プロパティ: `se_method`（`str` または `None`）、`item_design`（`Model.with_item_design()` の項目デザイン係数の DataFrame `feature`・`estimate`・`se`、なければ `None`。DESIGN §39）、`latent_weights`（`EmpiricalHistogram` の重みの DataFrame `group`・`node`・`weight`。他の潜在分布では `None`）、`free_parameter_names`（`list[str]`。`vcov` の行の順に並べた自由パラメータで、`wald()` と `profile_ci()` が受け付ける名前。DESIGN §37） |
| `dif_screen`, `dif_effect_sizes` | 関数 | 1 次元の多母集団モデルの DIF の分析手順: アンカーの純化つきの全項目のスクリーニング（`strategy="all_others"` / `"sequential_free"` / `"sequential_constrain"`、尤度比検定または Wald 検定。`table`・`history`・`flagged_items`・`anchor_items`・最終モデル `fit` を持つ `DIFScreenResult` を返す）と効果量（期待得点の符号つき・符号なしの差、ESSD、RMSD、テストの行）。`FitResult.dif(..., test="wald")` で Wald 検定（DESIGN §16.22） |
| `project` | 関数 | 射影 IRT: 双因子・2 層・確認的モデルの 1 つの因子への 1 次元 `FitResult`（`method="MML"`、`"logistic_kernel"`、`"normal_ogive"`。DESIGN.md §32） |
| `link` | 関数 | 微分可能な IRT 尺度リンキング（Haebara・Stocking–Lord の非対称・対称版。多次元モデルでは `transformation=` で対角・直交・斜交の $\mathbf A$ を選ぶ。`loss="power"` / `"pseudo_huber"` でロバストな Haebara。`item_weights=` で Haebara の共通項目に重み。2 値・段階反応・GPCM の共通項目では `method="precision_weighted"` も使え、位置ごとの定数は `LinkResult.item_constants` に入る）。`LinkResult` を返す |
| `LinkResult` | クラス | 尺度リンキング結果（`A`, `B`, `A_se`, `B_se`, `vcov`, `criterion`, `transformation`, `loss`, `loss_parameters`, `items`, `item_constants`, `transform_theta`, `inverse`, `summary`） |
| `link_chain` | 関数 | 連続するリンクを 1 つにまとめる。標準誤差は全フォームについて |
| `link_multiple` | 関数 | 複数フォームの同時リンキング（多重等化係数: Haebara、Stocking–Lord、平均-平均、平均-幾何平均、および推定値を共分散で重み付けする尤度に基づく `"likelihood"` / `"independent_likelihood"`、自由な項目パラメータとロバストな `loss=`、`item_weights=` の `"joint_haebara"`）。`MultipleLinkResult`（`links`, `constants`, `vcov`, `between`, `summary`）を返す |
| `screen_common_items` | 関数 | リンキングの共通項目の点検と項目パラメータドリフト（頑健 z・変位・期待得点の RMSD。`link()` による反復的な純化）。`CommonItemScreeningResult` を返す |
| `CommonItemScreeningResult` | クラス | 点検の結果（`table`, `link`, `initial_link`, `kept_items`, `removed_items`, `history`, `flagged_items`, `summary`） |
| `stack_screening_tables` | 関数 | 複数の実施回の点検の表を `administration` 列を付けて積む |
| `irt_equate` | 関数 | 同じ尺度上の（または `LinkResult` を介した）新フォームの合計得点を旧フォームへ IRT 真値等化・観測得点等化する（観測得点等化は多次元の推定結果にも対応）。`IRTEquatingResult`（`table`, `new_distribution`, `old_distribution`, `summary`）を返す |
| `score_distribution` | 関数 | フォーム（項目・群）の推定母集団におけるモデル上の合計得点分布 |
| `scale_table` | 関数 | 素点-尺度得点変換表: 合計得点ごとの $\theta$（真値または EAPsum）、その SE、切って丸めた線形の尺度得点。`link=` でリンクの目標の尺度上に、`se=True` で変換そのものの SE を加える |
| `polychoric` | 関数 | ポリコリック・テトラコリック相関行列（2 段階の最尤法、平滑化）。`PolychoricResult` を返す |
| `parallel_analysis`, `velicer_map`, `empirical_kaiser` | 関数 | 次元数の診断。`ParallelAnalysisResult`, `MAPResult`, `EmpiricalKaiserResult`（`n_factors` を持つ frozen dataclass）を返す |
| `comparison_data` | 関数 | 比較データ法（Ruscio & Roche, 2012）。`ComparisonDataResult` を返す |
| `efa`, `hull` | 関数 | 相関行列の回転なしの ULS / ML 因子分析（EFAtools と同じ適合度指標）と Hull 法。`EFAResult`, `HullResult` を返す |
| `dimtest` | 関数 | ブートストラップでバイアス補正する DIMTEST。`DimtestResult` を返す |
| `mantel_haenszel`, `mantel`, `generalized_mantel_haenszel`, `logistic_dif` | 関数 | 観測得点による DIF（flexpyctt）: ETS 分類つきの Mantel–Haenszel、Mantel 検定、一般化 MH、ロジスティック回帰。マッチング得点の純化つき。`DIFResult`（`table`, `anchor_items`, `n_iter`, `converged`, `flag_history`）を返す |
| `score_responses`, `item_analysis`, `coefficient_alpha`, `coefficient_omega`, `distractor_analysis` | 関数 | 古典的項目分析（flexpyctt）: キーによる採点、項目統計量、α と Feldt の区間（`AlphaResult`）、ω total（`OmegaResult`）、選択肢の統計量 |
| `detect`, `exploratory_detect` | 関数 | 確認的・探索的 DETECT。`DetectResult`, `ExploratoryDetectResult` を返す |
| `model_parallel_analysis`, `dimensionality` | 関数 | `FitResult` のモデルに基づく平行分析と、まとめのレポート。`ModelParallelAnalysisResult`, `DimensionalityResult` を返す |
| `item_information`, `test_information`, `expected_score` | 関数 | `FitResult` の、与えた `theta` での項目・テスト情報量（条件付き SE つき）と期待得点。`theta` をインデックスにした DataFrame を返す（DESIGN §18.2） |
| `information_matrix` | 関数 | 与えた `theta` でのテスト（または 1 項目）の Fisher 情報行列。形 `(T, D, D)` の配列。多次元モデルでは `item_information` / `test_information` が `direction=`（方向別の情報量と合成値の SE）と形 `(T, D)` の `theta` をとり、因子名の `MultiIndex` をインデックスにする（DESIGN §18.3） |
| `item_probabilities`, `empirical_item_curve`, `wright_map_table`, `item_parameter_covariance`, `latent_density`, `expected_score_difference` | 関数 | 図の元になる数値: トレースライン（縦長の DataFrame）、EAP の $\theta$ の等人数区間ごとの観測カテゴリ比率とモデルの確率、Wright マップの受検者の推定値と項目のサーストン閾値（`WrightMapTable(persons, items)`）、項目ごとの 2 つのパラメタの推定値と `vcov` の $2\times2$ ブロック、群ごとの推定した潜在分布の密度、$\theta$ に沿った焦点群と参照群の期待得点の差（DESIGN §21） |
| `flexpyirt.plotting` | モジュール | `plot_item_curves`（観測比率つき。群ごとの曲線が DIF の図）、`plot_information`、`plot_expected_score`、`plot_wright_map`、`plot_parameter_ellipses`（2 つの項目パラメタの 1σ・2σ の楕円）、`plot_common_items`（`CommonItemScreeningResult` の共通項目。目標側と変換後の元側の推定値の比較）、`plot_latent_density`（経験ヒストグラムは階段）、`plot_dif_effects`（期待得点の差と潜在密度）、`plot_local_dependence`（Q3*、Q3、Cramér の V、JSI のヒートマップ）。matplotlib は任意依存 `flexpyirt[plot]` から遅延 import（なければ `MissingDependencyError`）（DESIGN §21） |
| `reliability`, `summed_score_table` | 関数 | 周辺信頼性・経験的信頼性と、合計得点 EAP の表（`FitResult.score(method="EAPsum")` も）。DataFrame を返す |
| `summed_score_distribution` | 関数 | カテゴリ確率に対する Lord–Wingersky / Poisson 二項分布のカーネル（DESIGN §18.1） |
| `compare_fits` | 関数 | 同じデータへの当てはめの比較表: `n_params`、`loglik`、AIC、SABIC、HQ、BIC と直前の行に対する尤度比検定（mirt の `anova()`。DESIGN §24.1） |
| `FitResult.person_loglik` / `sabic` / `hq` | メソッド / 属性 | `person_loglik(data, *, group=None, covariates=None, item_names=None) -> ndarray`: 推定に使った求積での、行ごとの対数周辺尤度（自分の群の潜在分布、EH の重み、潜在回帰では自分の事前分布。`weights=` があっても重みは掛けない。すべて欠測の行は 0。`Quadrature.adaptive_qmc()` では `SpecificationError`）。`sabic` と `hq` は、`compare_fits` と同じ定義で `aic`・`bic` を補う（DESIGN §54） |
| `experimental.GibbsResult.person_loglik`, `experimental.waic`, `experimental.psis_loo` | メソッド / 関数 | `person_loglik(data, *, group=None, quadrature=None, batch_size=None) -> ndarray`。形は `(n_chains, n_draws, n_persons)`。項目パラメタと潜在分布のパラメタの事後ドローごとの、行ごとの対数周辺尤度。個人パラメタは `quadrature`（既定は `Quadrature.default(n_factors)`。等間隔か Gauss–Hermite、3 因子まで）の上で BA-EM の求積によって積分消去し、`batch_size` ドローずつ評価する（既定は 1 バッチが 256 MiB に収まる大きさ）。すべてのサンプラーとオプション（群、確認的・探索的な因子、階層的な項目事前分布）に対応する。保存した `theta` のドローは使わない。`waic(log_likelihood) -> WaicResult`（`elpd`、`elpd_se`、`p_waic`、`lppd`、`waic`、`waic_se`、`elpd_pointwise`、`p_waic_pointwise`）と `psis_loo(log_likelihood, *, relative_efficiency=None) -> PsisLooResult`（`elpd`、`elpd_se`、`p_loo`、`lppd`、`looic`、`looic_se`、`elpd_pointwise`、`pareto_k`、`pareto_k_threshold`）は NumPy だけで計算する。`GibbsResult.to_inference_data(data, *, group=None, quadrature=None, batch_size=None)` は ArviZ の `log_likelihood` グループ（変数 `responses`、次元 `chain`・`draw`・`person`）を加え、`az.loo` が使えるようにする。1 つの観測は 1 人で、規準は新しい受検者の予測を測る。`theta` を与えた条件付き尤度による規準は提供しない（DESIGN §54.5、§54.7） |
| `experimental.dic`, `experimental.GibbsResult.person_loglik_at_mean`, `experimental.compare_elpd`, `experimental.stacking_weights`, `experimental.pseudo_bma_plus_weights`, `experimental.pareto_k_threshold` | 関数 / メソッド | `person_loglik()` の `(n_chains, n_draws, n_persons)` の配列と、`waic()`／`psis_loo()` の結果から計算する。NumPy と SciPy だけを使う（DESIGN §54.9.10）。`dic(log_likelihood, *, log_likelihood_at_mean=None) -> DicResult` は周辺 DIC で、両方の罰則を返し、表に立てる数を決めない。`mean_deviance`、`p_v`（$2\operatorname{Var}_s(\ell_s)$。ドローだけで計算する）、および `deviance_at_mean`、`p_d`（$\bar D-D(\bar{\boldsymbol\eta})$）、`dic_d`（$D(\bar{\boldsymbol\eta})+2p_D$）、`dic_v`（$D(\bar{\boldsymbol\eta})+2p_V$。Gelman et al., 2014 と bleval の形。R2jags の $\bar D+p_V$ ではない。そちらは `mean_deviance + p_v`）。後ろの 4 つは、`log_likelihood_at_mean` がなければ `None`。代入点がなければ DIC はない。負の `p_d` は `FlexpyirtWarning` とともにそのまま返す。`GibbsResult.person_loglik_at_mean(data, *, group=None, quadrature=None) -> ndarray`（形は `(n_persons,)`）が代入点での値を用意する。報告している配列（`a`、`d`、`g`、`latent_sd`、`group_mean`、`group_sd`、`factor_correlation`）を、報告している尺度のままドローについて平均した点での尤度である。探索的モデルでは `SpecificationError`（回転した傾きの平均は代入点にならない）。したがって、探索的モデルでは平均デビアンスと $p_V$ が得られ、DIC は得られない。DIC は、同じドローで R パッケージ bleval と照合している（ロジスティック 2PL と Rasch。V111）。`compare_elpd(results, *, reference=None, n_bootstrap=1000, seed=0) -> DataFrame` は、モデル名から `WaicResult` または `PsisLooResult`（混在は不可）への対応を受け取る。同じ受検者が同じ順序で並んでいること（確認できるのは人数だけ）。1 モデル 1 行を `elpd` の大きい順に返す。列は `elpd`、`elpd_se`、`p`、`elpd_difference` と `elpd_difference_se`（そのモデルから `reference` を引いた値。既定の基準は elpd が最大のモデル。$\sqrt{N\operatorname{Var}_i(d_i)}$）、`stacking_weight`、`pseudo_bma_plus_weight`、PSIS-LOO ではさらに `n_high_pareto_k`。`stacking_weights(elpd_pointwise) -> ndarray` と `pseudo_bma_plus_weights(elpd_pointwise, *, n_bootstrap=1000, seed=0) -> ndarray` は、人ごとの elpd の `(n_models, n_persons)` の配列を受け取る。後者のベイズ的ブートストラップは `numpy.random.default_rng(seed)` を使うので、同じ seed なら同じ重みになる。`pareto_k_threshold(n_draws) -> float` は $\min(1-1/\log_{10}S,\,0.7)$。`PsisLooResult.pareto_k_threshold` がその実行の値を持ち、`PsisLooResult.n_high_pareto_k` がそれを超える受検者を数える。`psis_loo()` は、超えていても警告を出さない |
| `experimental.consensus_calibration`, `experimental.ConsensusResult` | 関数、frozen dataclass | `consensus_calibration(results, *, reference=None, link_through=None, anchors=None, n_link_draws=200, target_uncertainty=True, loss="pseudo_huber", ...) -> ConsensusResult`: 別々に較正した期間の事後ドロー（2PL・段階反応・Rasch。期間のラベルから `GibbsResult` への写像）を、基準期間の尺度の上で結合する。ドローごとにロバストな Haebara リンクでつなぎ、各期間の事前分布は 1 回だけ数える。`ConsensusResult` は項目パラメータの結合後の `mean`・`cov`・`precision`、期間ごとの要約、`links`・`anchors`・`screening`・`rhat` を持つ。`parameter_names`、`summary()`（DESIGN §47.11〜§47.25） |
| `experimental.link_periods`, `experimental.PeriodLinks` | 関数、frozen dataclass | `link_periods(results, *, reference=None, anchors=None, n_link_draws=1000, loss="pseudo_huber", ...) -> PeriodLinks`: 2PL の推定結果（`item_covariates=` の有無を問わない）について、`consensus_calibration` のスクリーニングとドローごとのリンクだけを行い、結合はしない。結果は `experimental.population.consensus_population(..., links=)` に渡す。`PeriodLinks` は `constants`・`reference_constants`・`converged`・`draw_index`・`anchors`・`screening`・`rhat` を持つ。`summary()`（DESIGN §49.14） |
| `experimental.rhat`, `rhat_basic`, `ess_basic`, `ess_bulk`, `ess_tail`, `mcse_mean`, `mcse_sd` | 関数 | 1 つの量のドローの収束診断。`(draws) -> float`、`draws` の形は `(n_chains, n_draws)`（DESIGN §43.8） |
| `simulate_responses`, `SimulatedData` | 関数、frozen dataclass | `FitResult` または `Model` + 項目バンクから JAX の `key` で回答データを生成する。`responses`、`theta`、`group` を返す（DESIGN §24.2） |
| `classification_accuracy` | 関数 | カット得点による分類の正確さと一貫性（合計得点上の Lee, 2010、$\theta$ 上の Rudner, 2001, 2005。D 法と P 法）。1 次元の `FitResult` に対し `ClassificationResult`（`summary`、`by_category`、`by_cut`、`conditional`、`accuracy_table`、`consistency_table`。DESIGN §18.4）を返す |
| `LocalDependenceResult` | frozen dataclass | `FitResult.local_dependence()` の戻り値（`pairs`, `q3`, `q3_mean`, `max_q3_star`） |
| `JSIResult` | frozen dataclass | `FitResult.jsi()` の戻り値（`matrix`, `pairs`, `method`, `converged`） |
| `PolychoricResult` | frozen dataclass | `correlation`, `unsmoothed_correlation`, `thresholds`, `categories`, `n_obs`、ペアごとの `converged` / `at_boundary` / `zero_cell_corrected`、`smoothed`, `min_eigenvalue` |
| `errors` | モジュール | 例外（基底は `FlexpyirtError`）: `SpecificationError`、`IdentificationError`、`MissingDependencyError`、`PrecisionError`（現在は送出しない）。警告（基底は `FlexpyirtWarning`）: `ConvergenceWarning`、`HeywoodWarning`、`NotPositiveDefiniteWarning`、`PrecisionWarning`、`FixedLatentWarning`、`ScreeningWarning`。基底クラス、`SpecificationError`、警告の最初の 3 つは flexpyctt のもの（DESIGN §10、§16.18） |
| `__version__` | `str` | インストールされている flexpyirt のバージョン（git タグ由来） |

## 8. 設計上の約束
- 公開関数は keyword-only を基本にする（`fit(spec, data, *, group=None, ...)`）。
- 文字列で選ぶ選択肢は `Literal` で型付け（`se: Literal["oakes", ...]`）。
- 入力は pandas / polars / numpy を受け付ける。列名を項目名に、NaN を欠測に。numpy の場合は `item_names=` で指定。項目名と列名は `str` に限る
  （`str` 以外は `SpecificationError`、#285）。グループラベルは文字列にして照合し、同じ文字列になる異なるラベル（`1` と `"1"`）と
  欠測のラベルは `SpecificationError`（#290）。
- 仕様の誤りは fit の**前**に、どの項目・どのパラメタが悪いかを含むメッセージで `SpecificationError` を投げる。
- 乱数を使う処理（plausible values など）は `key: jax.Array` を明示的に受け取る（グローバル乱数状態を持たない）。
