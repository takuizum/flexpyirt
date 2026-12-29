# mirt ユーザーのために

[English](mirt-users.md) | 日本語

R の mirt パッケージを知っている人向けに、同じ分析を flexpyirt で何と呼ぶかをまとめたページである。
[ユーザーガイド](guide.ja.md)の各節に書いてある対応を 1 か所に集めた。モデルとパラメータ化は mirt と同じなので、数値も同じになる
（[精度と検証](accuracy.ja.md)）。名前は違う。flexpyirt は Python の命名規則に従い（`mincell` ではなく `min_cell`）、mirt の
文字列によるモデル記述や `invariance =` のキーワードの代わりに、いくつかのメソッド呼び出しでモデルを組み立てる。

## 同じ分析を両方で

2 群の 2PL で、アンカー項目が 4 つ、焦点群の平均と分散を推定し、得点と適合度を求める例:

```r
library(mirt)
mod <- multipleGroup(
  data, 1, itemtype = "2PL", group = group,
  invariance = c("q01", "q02", "q03", "q04", "free_means", "free_var"),
  SE = TRUE
)
coef(mod, IRTpars = TRUE, simplify = TRUE)
fscores(mod, method = "EAP")
itemfit(mod)
M2(mod)
```

```python
import jax

jax.config.update("jax_enable_x64", True)

from flexpyirt import Model, Normal, TwoPL, fit

spec = (
    Model.uniform(TwoPL(), items=data.columns)
    .with_groups(ref=Normal.standard(), focal=Normal.free())  # 最初の群が基準群
    .equal_across_groups(items=["q01", "q02", "q03", "q04"])  # アンカー
)
res = fit(spec, data, group=group)  # 標準誤差は既定で計算する（Oakes）
res.items  # 群ごとの a, d と b = -d/a、標準誤差つき
res.latent  # 焦点群の平均と分散
res.score(data, group=group)  # EAP
res.item_fit(data, group=group)  # S-X2
res.m2(data, group=group)
```

始める前に知っておくこと:

- **mirt と合わせるなら 64 ビット浮動小数点を有効にする。** 最初の推定の前に `jax.config.update("jax_enable_x64", True)`。
  これがないと flexpyirt は 32 ビット浮動小数点で計算し、mirt とは収束の許容誤差程度までしか一致しない（警告が 1 回出る）。
- **カテゴリは 0 から始まる。** mirt はどんな整数の符号でも受け付けるが、flexpyirt は `0, 1, ..., K-1` を前提とする
  （1 から始まるデータは 1 を引く）。欠測は `NaN`。
- **標準誤差は既定で計算する。** mirt は `SE = TRUE` としない限り計算しないが、flexpyirt は `se=None` としない限り Oakes の
  恒等式で計算する。

## モデルの指定と推定

| mirt | flexpyirt |
|---|---|
| `mirt(data, 1, itemtype = "2PL")` | `fit(Model.uniform(TwoPL(), items=data.columns), data)` |
| `itemtype = "Rasch"` / `"3PL"` / `"4PL"` | `Rasch()` / `ThreePL()` / `FourPL()` |
| `itemtype = "graded"` / `"gpcm"` / `"nominal"` | `GRM(n_categories=K)` / `GPCM(n_categories=K)` / `Nominal(n_categories=K)` |
| 多値項目に `itemtype = "Rasch"` | `PCM(n_categories=K)` |
| `itemtype` のベクトル | `Model.from_items({"x1": TwoPL(), "s1": GRM(n_categories=4)})` |
| `mirt.model("F1 = 1-6\nF2 = 6-10\nCOV = F1*F2")` | `.with_factors({"F1": [...], "F2": [...]})`（既定で相関あり。直交なら `correlated=False`） |
| `mirt(data, 2)`（探索的、`D` 因子） | `.with_exploratory_factors(2)`（2〜9 因子） |
| `bfactor(data, specific)` | `.with_bifactor(specific={"s1": [...], ...})` |
| `bfactor(data, specific, model2 = ...)`（2 層モデル） | `.with_two_tier(primary={...}, specific={...})` |
| `multipleGroup(..., group = g)` | `.with_groups(ref=Normal.standard(), focal=Normal.free())` と `fit(..., group=g)` |
| `invariance = c(<項目>, "free_means", "free_var")` | `.equal_across_groups(items=[...])` と、焦点群に `Normal.free()` |
| `invariance = "slopes"` | `.equal_across_groups(items=None, params=["a"])` |
| `CONSTRAIN`（項目間でパラメータを等しく） | `.equal_across_items(items=[...], params=["a"])` |
| `pars = "values"`、`mod2values()`、`est` / `value` の編集 | `spec.parameter_table(data)` で表を取り出し、`free` / `value` / `free_id` を編集して `fit(..., table=table)` |
| `pars` で項目バンクの値を固定（FIPC） | `.fix_from(bank).with_latent(Normal.free())` |
| `parprior` / `PRIOR = (...)` | `.prior(param="a", dist=LogNormalPrior(0.2, 0.3))`。ほかに `NormalPrior`、`BetaPrior`、`LogitNormalPrior` |
| `dentype = "EH"` | `.with_latent(EmpiricalHistogram())` |
| `dentype = "Davidian-k"` | `.with_latent(DavidianCurve(k))` |
| `dentype = "mixture-k"` | `.with_latent(NormalMixture(k))`（項目パラメータは 1 組。下を参照） |
| `survey.weights = w` | `fit(..., weights=w)`（`se="sandwich"` を使う。必要なら `cluster=` も） |
| `covdata = x, formula = ~ ses`（潜在回帰） | `.with_latent_regression(["ses"])` と `fit(..., covariates=x)` |
| `itemdesign =`、`item.formula =`（LLTM） | `.with_item_design(design)` |

## 推定の設定

| mirt | flexpyirt |
|---|---|
| `TOL = 1e-4` | `method=BAEM(tol=1e-4)`（停止規則は同じ。既定値） |
| `technical = list(NCYCLES = 2000)` | `BAEM(max_iter=2000)` |
| `accelerate = "squarem"`（mirt の既定は `"Ramsay"`） | `BAEM(squarem=True)` または `BAEM(anderson=True)`。既定は加速なしの EM（同じ最大値に、より多い反復で達する） |
| `quadpts = 61`、`technical = list(theta_lim = c(-6, 6))` | `quadrature=Quadrature.equispaced(61, bounds=(-6, 6))`（既定値） |
| `SE = TRUE, SE.type = "Oakes"` | `se="oakes"`（既定値） |
| `SE.type = "sandwich"` / `"crossprod"` | `se="sandwich"` / `se="crossprod"`。ほかに `se="hessian"` |
| `SE = FALSE`（mirt の既定） | `se=None` |
| `verbose = TRUE` | `progress=True`（既定） |
| `method = "MHRM"`（`SE.type = "MHRM"`） | `method=MHRM()` と `key=jax.random.key(0)`（`se="louis"`）。多次元モデルのみ。mirt の停止規則は `MHRM(stopping="absolute")` |
| `method = "QMCEM"` | `quadrature=Quadrature.qmc()`（節点が固定なので、結果は準モンテカルロ誤差の範囲で一致する）または `Quadrature.adaptive_qmc()` |

## 結果

| mirt | flexpyirt |
|---|---|
| `coef(mod, simplify = TRUE)$items` | `res.items`（列 `a`、`d`、… と `a_se`、`d_se`、…） |
| `coef(mod, IRTpars = TRUE)` | `res.items` の `b` / `b1`、`b2`、… の列（デルタ法の `b_se` つき） |
| `coef(mod)$GroupPars` | `res.latent`（`mean`、`var` や因子の `cor_12`、標準誤差つき） |
| `logLik(mod)`、`extract.mirt(mod, "AIC")` | `res.loglik`、`res.aic`、`res.sabic`、`res.hq`、`res.bic`、`res.n_params` |
| `summary(mod)`、`mod` の表示 | `res.summary()`、`print(res)` |
| `summary(mod, rotate = "oblimin")` | `res.loadings(rotation="oblimin")` |
| `coef(mod, rotate = "oblimin")`、`fscores(mod, rotate = )` | `res.rotate("oblimin")` のあと `.score(data)` |
| `vcov(mod)` | `res.vcov`（行は `res.parameters` の `free_id` の順） |
| `saveRDS(mod)` で保存 | `res.to_json(path)` / `FitResult.from_json(path)` |

## 得点

| mirt | flexpyirt |
|---|---|
| `fscores(mod)`（EAP） | `res.score(data)`（列 `theta`、`se`） |
| `fscores(mod, method = "MAP" / "ML" / "WLE")` | `res.score(data, method="MAP" / "ML" / "WLE")` |
| `fscores(mod, method = "EAPsum")` | `res.score(data, method="EAPsum")`。換算表は `summed_score_table(res)` |
| `fscores(mod, plausible.draws = 5)` | `res.score(data, method="PV", n_draws=5, key=jax.random.key(0))` |
| `fscores(mod, response.pattern = new)` | `res.score(new)` |
| `personfit(mod)`（`Zh`、`infit`、`outfit`） | `res.person_fit(data)`（`lz`、`infit`、`outfit`、…） |

## 適合度、局所依存、DIF

| mirt | flexpyirt |
|---|---|
| `itemfit(mod)`（S-X2） | `res.item_fit(data)` |
| `itemfit(mod, fit_stats = c("infit"))` | `res.item_fit(data, statistics=("infit", "outfit"))` |
| `M2(mod)` | `res.m2(data)` |
| `anova(mod1, mod2)` | `compare_fits(res1, res2)` |
| `boot.mirt(mod, R = 500)` | `res.bootstrap(data, n_replicates=500, key=jax.random.key(0), kind="nonparametric")` |
| `wald(mod)` | `res.wald(...)` |
| `PLCI.mirt(mod)` | `res.profile_ci(data)` |
| `lagrange(mod, parnum)` | `res.lagrange(data, free=[...])` |
| `pirt(bfactor の推定結果)`（射影 IRT） | `project(res, data)` |
| `residuals(mod, type = "LD")` / `"Q3"` | `res.local_dependence(data)`（両方とも `.pairs` に入る） |
| `residuals(mod, type = "JSI")` | `res.jsi(data)` |
| `DIF(mod, which.par = c("a1", "d"), scheme = "add")` / `"drop"` | `res.dif(data, group=group, items=[...])` / `scheme="drop"` |
| すべての項目に `DIF(..., scheme = "drop" / "drop_sequential" / "add_sequential")` | `dif_screen(spec, data, group=group, strategy="all_others" / "sequential_free" / "sequential_constrain")` |
| `empirical_ES(mod)`、`DRF(mod, DIF = TRUE)` | `dif_effect_sizes(res, data=data, group=group)` |

## 情報量、曲線、図

| mirt | flexpyirt |
|---|---|
| `probtrace(extract.item(mod, 1), Theta)` | `item_probabilities(res, theta, items="q01")` |
| `iteminfo(extract.item(mod, 1), Theta)` | `item_information(res, theta)` |
| `testinfo(mod, Theta)` | `test_information(res, theta)`（条件付き標準誤差つき） |
| `expected.test(mod, Theta)` | `expected_score(res, theta)` |
| `marginal_rxx(mod)`、`empirical_rxx(fscores(mod, full.scores.SE = TRUE))` | `reliability(res)`、`reliability(res, data)` |
| `plot(mod, type = "trace")`、`itemplot(mod, 1)` | `plot_item_curves(res, items, data=data)`（`flexpyirt.plotting`） |
| `plot(mod, type = "info")` / `"SE"` | `plot_information(res, standard_error=True)` |
| `plot(mod, type = "score")` | `plot_expected_score(res)` |
| `simdata(a, d, N, itemtype = "2PL")` | `simulate_responses(spec, parameters=bank, n_obs=N, key=jax.random.key(0))` |
| `key2binary(data, key)` | `score_responses(data, key=key)` |

## 結果が違うところ

ほとんどの結果は mirt と $10^{-8}$ 程度まで一致する。違うところでは、flexpyirt は自分が最大化した量をそのまま報告している。
それぞれの理由は[精度と検証](accuracy.ja.md#mirt-との既知の違い)にある。出会いやすいもの:

- **3PL / 4PL の漸近線**は、元の尺度で推定し、元の尺度の標準誤差とともに報告する。mirt はロジットの尺度で推定する。
  変換すれば推定値は一致する。
- **有限の格子上の潜在分散**: ある群の分散が大きいか平均が 0 から遠いと、両方のプログラムで格子を広げるまで推定値がわずかに
  違う。
- mirt の **`dentype = "mixture-k"`** は、既定ではクラスごとに項目パラメータをもつ混合 IRT モデルである。`NormalMixture` は
  項目パラメータが 1 組のモデルである。
- 古い mirt（1.48.5 まで）の **`M2()`** は、自由な潜在パラメータ、多母集団、欠測のある場合に違う。flexpyirt は厳密な導関数と
  重みを使う。mirt 1.49 とは一致する。
- **経験ヒストグラム**は flexpyirt では標準化するので、固定した項目がなくても尺度が識別される。

## flexpyirt にないもの

MCEM による推定（QMCEM には上の準モンテカルロ求積が対応する）、`mixedmirt()`（変量効果を含む説明的 IRT）、認知診断モデル、上に挙げた以外の項目
モデル（5PL、nested logit、理想点モデルなど）。独自の項目モデルは Python で書ける（[ユーザーガイド](guide.ja.md#20-ユーザー定義の項目モデル)）。
