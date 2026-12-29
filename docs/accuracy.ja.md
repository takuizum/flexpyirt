# 精度と検証

[English](accuracy.md) | 日本語

flexpyirt の結果をどう確かめているか、R `mirt` とどこまで一致するか、両者が意図して異なるのはどこか。

## 結果の確かめ方

flexpyirt は mirt を移植したものではなく、数式から実装している（[理論](theory.ja.md) を参照）。mirt
（Chalmers, 2012）は独立な参照値として使う:

- 参照値は R `mirt` で計算してソースコードと一緒に保存し、変更のたびにテストで照合する。機能は mirt と一致して
  はじめて（mirt に相当する機能がない場合は R の独立な実装と一致してはじめて）対応済みとする。
- 参照に使うのは CRAN 版ではなく GitHub 上の開発版の mirt である。現在保存してある参照値は R 4.6.2 と
  mirt 1.49.4 で計算した（MH-RM の参照値は 1.48.7）。下に挙げる違いのいくつかはこの版で直っているが、mirt 1.48.5 以前には残っている。
- 両者を**同じ条件**で動かす: 同じ求積格子、mirt 側はずっと厳しい収束判定、加速なし、同じ事前分布。
- データは mirt に同梱の公開データ（`LSAT7`、`Science`）と、固定シードのシミュレーションデータ（多母集団、欠測、
  固定項目、境界解になりやすいモデルを含む）。

mirt との一致に加えて、参照値によらず成り立つべき性質もテストしている:

- **EM の単調性**: どのケースでも、対数尤度（MAP では対数事後）は反復の間に決して減らない（SQUAREM の有無とも）。
- **標準誤差の内部整合**: Oakes の恒等式と周辺対数尤度の直接の Hessian が丸め誤差の範囲で一致する。
- **不変性**: 受検者や項目の並べ替えで結果が変わらない。

## 許容誤差

テストで許す最大の差。実際にはほとんどのケースでずっと近く一致する（パラメタ・対数尤度・標準誤差はおおむね
$10^{-8}$ 程度）。

| 量 | 許容誤差 |
|---|---|
| 対数尤度 | $10^{-6}$（相対） |
| 項目パラメタ（傾き–切片の尺度） | $10^{-4}$（絶対） |
| 潜在分布の平均・分散 | $10^{-4}$（絶対） |
| 標準誤差 | $10^{-3}$（相対） |
| EAP スコア | $10^{-5}$（絶対） |
| MAP / ML / WLE スコアとその SE | $10^{-4}$（絶対）、$10^{-3}$（相対） |

## 照合の対象

| 機能 | 照合相手 |
|---|---|
| 2PL、Rasch、3PL、4PL、GRM、GPCM、PCM、Nominal | `mirt(..., itemtype = ...)`: 推定値、対数尤度、Oakes の SE |
| 欠測（MAR） | `NA` を含むデータでの `mirt()` |
| 標本ウェイト | `mirt(..., survey.weights = w)` と `multipleGroup(..., survey.weights = w)`: 推定値、対数尤度、AIC、BIC、Oakes の SE（2PL、graded、欠測を含む 2 群、固定項目パラメタ推定）。双因子モデルは `bfactor(..., survey.weights = w)` |
| アンカー項目つき多母集団 | `multipleGroup(..., invariance = c(<アンカー>, "free_means", "free_var"))` |
| 項目間の等値制約 | `mirt.model(... CONSTRAIN = ...)` |
| 固定項目パラメタ推定 | パラメタを固定した `mirt()`（`pars = "values"`、`est = FALSE`） |
| 事前分布と MAP | `mirt.model(... PRIOR = ...)` |
| 表示用閾値とデルタ法の SE | `coef(m, IRTpars = TRUE, printSE = TRUE)` |
| EAP、MAP、ML、WLE スコア | `fscores(m, method = ...)` |
| 確認的 2–3 因子モデル（多母集団も） | `mirt.model` と `COV = F1*F2` を使った `mirt()` / `multipleGroup()` |
| 経験ヒストグラム | 固定項目つきの `mirt(..., dentype = "EH")` |
| Davidian 曲線 | mirt の中で当てはめた厳密な標準化 Davidian 尤度（`createGroup()`）と、mirt 組み込みの `dentype = "Davidian-k"`（下記参照） |
| 混合正規 | 全項目を不変にした `multipleGroup(..., dentype = "mixture-k")` と、R の独立な実装 |
| S-X2 項目適合度 | `itemfit(m, fit_stats = "S_X2")` |
| 項目・テスト情報量、期待得点 | mirt の推定値での `iteminfo()`・`testinfo()`・`expected.item()`・`expected.test()`（2PL、3PL、GRM、GPCM、名義、混合形式、2 群）。相対 $10^{-9}$ まで |
| 多次元の情報量 | すべての項目モデルと交差負荷を含む 2 因子・3 因子モデル、双因子モデル、two-tier モデルの情報行列（`iteminfo(..., multidim_matrix = TRUE)`）、方向別の項目・テスト情報量（`degrees =` を渡した `iteminfo()` / `testinfo()`）と期待得点。相対 $10^{-10}$ まで |
| 信頼性 | `marginal_rxx()`（積分の許容誤差を厳しくした再計算とも照合。平均・分散が 0・1 でない群は、標準化した等価モデルで照合）と `empirical_rxx()`。$10^{-10}$ まで |
| 合計得点による EAP | `fscores(m, method = "EAPsum")` の表と受検者ごとの得点（欠測のある反応パターンが `NA` になる点も含む）。$10^{-9}$ まで |
| $M_2$ / $M_2^*$ | `M2(m)`。mirt と異なる場合は R による厳密な計算（下記参照） |
| DIF 検定 | `DIF(mg, scheme = "add" / "drop")` |
| 双因子モデルと two-tier モデル | `bfactor()`（two-tier は `model2 =`）と `fscores()` |
| 多数の群 | 大きさの異なる 10 群、アンカー項目、焦点群の平均・分散を推定、欠測ありの `multipleGroup()`: 推定値、Oakes の SE、群ごとの EAP スコア |
| 複数の群での `DavidianCurve` と `NormalMixture` | 同じ群の密度を与えた mirt（`createGroup()`）を、R の独立な周辺対数尤度の上で Newton 法で磨いたもの。SE は R の Richardson Hessian、EAP スコア、群ごとの S-X2 |
| 受験者適合度、infit・outfit | EAP・MAP・ML・WLE の推定値での `personfit()` と `itemfit(fit_stats = "infit")`、sirt の `personfit.stat()`。$l_z^*$ は式を R で計算した値と照合 |
| DIF のスクリーニング、Wald 検定、効果量 | `scheme = "drop"`・`"drop_sequential"`・`"add_sequential"` の `DIF()`、`DIF(Wald = TRUE)`、`DRF()` の内部の計算、`empirical_ES()`、`RMSD_DIF()` |
| 共通項目の点検 | 個別の `mirt()` 推定と、頑健 z・変位・RMSD、除外の順序、各段階のリンキング係数の素の R による再計算。ドリフトした項目の確認に equateIRT の `dif.test` |
| IRT 等化と素点–尺度得点の変換表 | equateIRT の真値等化・観測得点等化、SNSequate の `irt.eq()`、および mirt の `expected.test()`・`probtrace()`・`testinfo()`・`fscores(method = "EAPsum")` と equate の等パーセンタイル等化による再計算 |
| 等化得点の SE、リンクの連鎖、複数フォームの同時リンキング | equateIRT の `direc()`・`chainec()`・`score(se = TRUE)`。equateMultiple の `multiec()`（Haebara・Stocking–Lord・平均-平均・平均-幾何平均・尤度に基づく方法の多重等化係数とその SE）と `score(se = TRUE)`。`scale_table(se=True)` の SE は中心差分と比べる |
| 分類の正確さと一貫性 | cacIRT の `class.Lee()`、`Lee.poly.D()` / `Lee.poly.P()`、`Rud.D()` / `Rud.P()` と、mirt の `probtrace()`・`expected.test()`・`testinfo()` からの再計算 |
| 図のもとになる数値 | 経験的項目曲線は `itemfit(..., return.tables = TRUE)`、トレースラインは `probtrace()`、サーストン閾値は `probtrace()` に対する `uniroot()` と TAM の `tam.threshold()` |
| 射影 IRT | `bfactor()` の推定結果に対する mirt の `pirt()`: MML の推定値と Oakes・完全データ・Hessian の SE、ロジスティック核と正規オージャイブの閉じた式とデルタ法の SE |
| 準モンテカルロ求積 | 4 因子の確認的モデルについて、細かい直積格子での mirt の通常の EM と照合（準モンテカルロ誤差の範囲） |
| 探索的モデル | `mirt(data, D, itemtype = )`: 2PL の 2〜4 因子と、GRM・GPCM・3PL・4PL・名義反応モデルの 2 因子について、推定値・対数尤度・Oakes SE。適応的な準モンテカルロによる 6 因子は、複数回の MH-RM 推定のばらつきと照合 |
| 回転 | GPArotation の varimax・quartimax・oblimin・quartimin・geomin・target 回転と mirt の promax（固定した負荷量行列）。探索的モデルの推定結果に対する mirt の回転後の負荷量と因子間相関。回転後の負荷量の SE は R の数値的なデルタ法と照合 |
| MH-RM 推定 | `mirt(..., method = "MHRM")` を複数のシードで動かし、そのモンテカルロのばらつきの範囲で照合（推定値と Louis の SE）。mirt の EM による最尤推定値とも照合 |
| ブートストラップ | mirt の `boot.mirt()` による標準誤差（欠測のある 2PL、GRM）とモンテカルロ誤差の範囲で照合。設計に基づくブートストラップは survey パッケージの反復ウェイトを使った R での再計算と照合 |
| Wald 検定とプロファイル尤度の区間 | mirt の `wald()` と `PLCI.mirt()`。標本ウェイトとクラスタがある場合は、mirt の再推定からの R での再計算と照合 |
| スコア（Lagrange 乗数）検定 | mirt 自身の対数尤度と情報量から R で正しく組み立てた同じ統計量（mirt の `lagrange()` とは違う。下を参照） |
| 項目デザイン（LLTM） | Rasch・2PL・PCM・GPCM のデザインについて、TAM の `tam.mml(A = )` と `tam.mml.2pl()`（多母集団と標本ウェイトを含む）: 推定値と対数尤度（SE は異なる。下を参照） |
| テストレットのコピュラ（`Model.with_copula()`） | 2 値項目・単一群では sirt の `rasch.copula2()`（Frank・Cook–Johnson・境界混合。傾きは固定または推定）: すべての反応パターンの尤度、推定値、対数尤度。項目情報量は mirt の `iteminfo()` と、テスト情報量（4 つのコピュラ族、2 値と段階反応の項目）と 2 因子・双因子・two-tier モデルの対数尤度は式からの R の計算と照合。多値項目、多母集団、標準誤差、スコア、適合度、等化は R に対応するものがないので、全反応パターンの数え上げ、直接計算、または数値微分と照合 |
| 因子コピュラ（`FactorCopula`） | 閾値を標本の割合に固定し、同じ求積格子を使った R の FactorCopula パッケージ: 1 因子は `mle1factor()`（すべてのリンク）、2 因子は `mle2factor()`。2 因子は尤度に極大が複数ありうるので、FactorCopula の推定値から始める |
| 潜在回帰 | 2PL・GRM・Rasch と、相関のある 2 因子の 2PL（`formula = list(F1 = ..., F2 = ...)`）の `mirt(..., covdata =, formula =)`: 推定値、対数尤度、EAP と MAP の得点。標準誤差は対数尤度を通じて（下記）。群が複数のときは mirt の `multipleGroup()` が潜在回帰を扱わないので、群の指示変数（とその共変量との積）を加えた同等の単一群モデルで mirt と比べ、焦点群の分散が自由な場合は mirt と一致することを確かめた R の周辺尤度の実装と比べる。クロス積 SE とサンドイッチ SE（標本ウェイト・クラスタつきも）は、mirt が共変量とウェイト・クラスタを組み合わせられないので、周辺尤度と受験者ごとのスコアを R で独立に実装したものと比べる。推定後の infit / outfit、受験者適合度、テスト情報量は mirt と比べ、各受験者の事前分布を使う S-X2・合計得点の EAP・LD・M2・JSI は R の再計算と比べる（mirt の S-X2 と EAPsum は共変量を無視し、M2 と LD は潜在回帰を扱わない） |
| 推算値の統合（`pool_plausible_values`） | mitools の `MIcombine()`（統合した推定値、全共分散、自由度、欠測情報の割合）と mice の `pool.scalar()`（小標本の自由度も）。約 $10^{-14}$ まで一致 |
| モデル比較（`compare_fits`） | Rasch / 2PL / 3PL、PCM / GPCM、入れ子の 2 群モデルでの `anova(mod1, mod2, ...)`: 表全体が $10^{-10}$ で一致 |
| シミュレーション（`simulate_responses`） | 乱数は R と一致させられないため、同じパラメタ・$\theta$・一様乱数で `probtrace()` の確率と R と同じ回答になること、生成したデータのカテゴリと合計得点の分布がモンテカルロ誤差の範囲でモデルと一致すること、再推定でパラメタが戻ることを確かめる |
| ロバスト標準誤差 | `mirt(..., SE.type = "crossprod")`・`SE.type = "sandwich"`: mirt の推定値での共分散行列全体と、通しで当てはめたときの標準誤差 |
| 標本ウェイト・クラスタのもとでのロバスト標準誤差 | mirt には標本設計に基づく重み付きサンドイッチもクラスタロバスト版もないので、mirt の重み付き Oakes 共分散と、数値微分（`numDeriv`。mirt の `estfun()` と照合）で求めた個人ごとのスコアから R で参照値を計算する。クラスタ版は学校ごとに合計する（40 校の単一群 2PL、アンカーつき 2 群で学校が群をまたぐもの）。ウェイトつきの `se="crossprod"` は `mirt(..., survey.weights = w, SE.type = "crossprod")` と照合 |
| SQUAREM | 上のすべての照合を `BAEM(squarem=True)` でも行う |
| M-step の非拘束尺度 | 3PL・4PL、事前分布と MAP、欠測、多母集団、項目パラメタ固定の尺度調整、2–3 因子の確認的モデルの照合を `BAEM(m_step_scale="unconstrained")` でも同じ許容誤差で行う |
| 3PL / 4PL の混合 M-step | 3PL・4PL の照合を `BAEM(asymptote_m_step="mixture")`（SQUAREM あり）でも行う。対数尤度・推定値・Oakes SE を同じ許容誤差で比べる |
| `float32` ウォームアップ | 3PL・4PL と 2–3 因子の確認的モデルの照合を `BAEM(warmup_dtype="float32")` でも同じ許容誤差で行う。2PL、GRM、2 母集団、経験ヒストグラム、MAP の推定はウォームアップなしの推定と一致する（`tol=1e-7` で推定値 $10^{-5}$、対数尤度 相対 $10^{-8}$、Oakes SE 相対 $10^{-4}$） |
| 群の平均と分散への事前分布（`Model.latent_prior()`） | mirt の参照値はないため独立に検証する: 密度を SciPy と照合し、2 群の MAP 推定値・対数事後・標準誤差を、NumPy で別に書いた対数事後の直接最大化と数値微分に照合する（推定値 $2\times10^{-4}$、対数事後 $10^{-8}$、標準誤差は相対 $10^{-3}$）。因子が 2 つのモデルの平均では、対数事後の事前分布の項と、2 つの標準誤差の計算法の一致を確かめる |
| `LogitNormalPrior` | 既定の `mode_scale="natural"` は mirt に同等のものがないため独立に検証する: 密度を SciPy と照合し（積分が 1、logit $X$ の平均と分散が指定どおり）、MAP 推定値が式から書いた対数事後の停留点であることを $10^{-6}$ で確かめる。`mode_scale="logit"` は mirt の `g` への `norm` 事前分布に一致し（対数尤度と対数事後は相対 $10^{-9}$、$a$・$d$・$g$ は $10^{-6}$、Oakes の SE は相対 $10^{-5}$）、独立に計算した flexMIRT の logit 尺度のモードにも一致する |
| ポリコリック相関 | 順序変数に対する lavaan の `lavCor()` と $10^{-6}$ まで、psych の `polychoric()` と $10^{-3}$ まで（その最適化の許容誤差による）、平滑化は psych の `cor.smooth()` |
| 平行分析、MAP、経験的カイザー基準 | 同じ相関行列に対する EFAtools の `EKC()`・`PARALLEL()`、psych の `vss()`、EFA.dimensions の `MAP()`、4 乗版 MAP の R による独立な実装と $10^{-11}$ まで。正規データの参照固有値は Monte Carlo 誤差の範囲で |
| Q3、LD $X^2$ / $G^2$ | mirt で推定した同じモデルでの `residuals(m, type = "Q3" / "LD" / "LDG2")` |
| ジャックナイフ傾き指標 | 同じモデルでの `residuals(m, type = "JSI")`。既定（推定し直す方法）は $10^{-5}$ で一致。推定し直さない近似は推定し直した値と比べ、15 項目程度からは 0.02 程度で一致するが、4〜5 項目のテストでは 1 以上ずれる |
| モデルに基づく平行分析 | 同じ項目パラメタでの ltm の `unidimTest()`。観測された統計量と、Monte Carlo 誤差の範囲でシミュレーションの分布 |
| 因子分析（ULS、ML）と Hull 法 | 同じ行列での EFAtools の `EFA()`・`HULL()` と psych の `fa()`。含意する負荷量は $10^{-4}$、適合度は $2\times10^{-4}$ まで、Hull の選択は同じ |
| 比較データ法 | EFAtools の `CD()`。同じ乱数から同じ母集団、同じ順位和検定、同じ提案 |
| DIMTEST | 単独のプログラム DIMPACK 以外に実装がないので、シミュレーションで確認する。5% 水準での第 1 種の誤りは 0.5〜1%（保守的）、相関 0.7〜0.8 の 2 次元に対する検出力は 99〜100% |
| DETECT（確認的・探索的） | 同じ分割での sirt の `conf.detect(use_sum_score = TRUE, smooth = FALSE)` と `expl.detect(use_sum_score = TRUE)`。条件付き共分散・指標・分割が $10^{-12}$ まで |
| 観測得点による DIF（Mantel–Haenszel、Mantel、一般化 MH、ロジスティック回帰） | difR の `difMH()`、`difGMH()`、`difLogistic()`（統計量、オッズ比とその分散、$\Delta R^2$、係数、純化の経過と検出結果）と R の `mantelhaen.test()`: $10^{-10}$ まで、ロジスティック回帰は $10^{-8}$ まで（標準誤差と Wald 統計量は $10^{-6}$）。Mantel の統計量と累積オッズ比は `difMantel.poly()` / `liu_agresti_ccor()` と R での直接の実装と照合 |
| 精度加重リンキング | van der Linden & Barrett (2016) の数値例（表 1〜4）を表の丸めの範囲で再現。mirt の推定値と共分散行列を使い、勾配を手で導いた R の独立な実装（2PL・3PL・GRM・GPCM と、2PL + GPCM の混在の共通項目） |
| 尺度リンキング（Haebara、Stocking–Lord。1 次元と確認的多次元モデル） | mirt の反応関数を使って規準を計算する R の独立な実装（mirt 自体に特性曲線法のリンキングはない） |
| ロバストな Haebara リンキング（べき乗・pseudo-Huber の損失） | 式から R で書いて R で最小化した規準。ソース側のフォームに大きな重みを掛けた sirt の `linking.haebara(dist = "Lp")`（その同時推定が同じ対のリンクに近づく） |
| 古典的項目分析（キーによる採点、α、項目–合計・項目–残りの相関、点双列・双列・多分系列相関、ω total、選択肢の統計量） | psych の `alpha()`、`score.multiple.choice()`、`polyserial()`、`biserial()`、`omega()`、ltm の `cronbach.alpha()` と `biserial.cor()`、polycor の `polyserial()`、素の R。閉じた式は $10^{-12}$、ω は $10^{-6}$ まで |

ポリコリック相関、平行分析、MAP、経験的カイザー基準、因子分析、Hull 法、比較データ法、DETECT、DIMTEST、古典的項目分析、観測得点による DIF は、対になる
パッケージ flexpyctt（NumPy / SciPy。JAX は使わない）の関数である。flexpyirt 自身の `polychoric()` は同じ推定量の
JAX による実装で、同じ照合を通り、すべての照合ケースで 2 つは $10^{-9}$ まで一致する。

## 検証ケース

以下の各ケースはリポジトリのテストである。参照値は R で生成し（V30 はシミュレーション研究による）ソースと一緒に
保存してあり、テストがそれと照合する。推定したモデルは上の許容誤差で mirt と照合する。独自の許容誤差を持つ量は
ケース一覧の後の表に示す。ケースごとの R の呼び出し、設定、測った最大の差は
[検証計画](https://github.com/takuizum/flexpyirt/blob/main/docs/dev/VALIDATION.ja.md)にある。V26 は 2 部からなる。

| ID | 機能 | モデルとデータ | 照合先 |
|---|---|---|---|
| V1 | 2PL | `LSAT7`、単一群 | `mirt(..., "2PL")`、Oakes の SE |
| V2 | Rasch | 単一群、潜在分散を推定 | `mirt(..., "Rasch")` |
| V3 | GRM | `Science` | `mirt(..., "graded")` |
| V4 | 多母集団 | 2PL、2 群、一部のアンカー項目、焦点群の平均・分散を推定 | `multipleGroup(..., invariance = c(<アンカー>, "free_means", "free_var"))` |
| V5 | FIPC | 固定項目、潜在分布を推定 | `pars = "values"`・`est = FALSE` での `mirt()` |
| V6 | 経験ヒストグラム | FIPC のもとで 1 群・2 群 | `mirt(..., dentype = "EH")`、`multipleGroup(...)` |
| V7 | 事前分布と MAP | 事前分布つきの 3PL | `mirt.model(... PRIOR = ...)` |
| V8 | GPCM、PCM | `Science` とシミュレーション | `mirt(..., "gpcm")`、`mirt(..., "Rasch")` |
| V9 | 欠測反応 | MAR のデータ | `NA` を含むデータでの `mirt()` |
| V10 | 標準誤差 | Oakes の恒等式（ロバスト SE は V35） | `mirt(..., SE.type = "Oakes")` |
| V11 | 3PL、4PL | シミュレーション、単一群 | `mirt(..., "3PL" / "4PL")` |
| V12 | IRT 閾値とデルタ法 SE | 2PL、Rasch、GRM、GPCM、PCM、2 群の 2PL | `coef(m, IRTpars = TRUE, printSE = TRUE)` |
| V13 | MAP・ML・WLE スコア | 2PL、GRM、GPCM、3PL、2 群、欠測 | `fscores(m, method = ...)` |
| V14 | 確認的 2〜3 因子モデル | 単純構造と交差負荷の 2PL、GRM、3 因子の 2PL | `mirt.model(... COV = ...)` での `mirt()` |
| V15 | S-X2 項目適合度 | GRM、GPCM、PCM、3PL、FIPC。最小セル 1 と 3。2 群では群ごと | `itemfit(m, fit_stats = "S_X2")` |
| V16 | 項目間の等値制約 | 共通の傾き、モデルをまたぐ制約の 2PL + GRM、2 群 | `mirt.model(... CONSTRAIN = ...)` |
| V17 | DIF 検定 | V4 のデータ、`add` と `drop` の方式 | `DIF(mg, scheme = ...)` |
| V18 | $M_2$ / $M_2^*$ | 2PL、3PL、分散を推定する Rasch、GRM、GPCM | `M2(m)` と R による厳密な計算 |
| V19 | Davidian 曲線 | 2PL、GRM、平均・分散を推定する FIPC の 2PL | `mirt(..., dentype = "Davidian-k")` と mirt 内での厳密な尤度 |
| V20 | 尺度リンキング | 2PL、GRM、GPCM、3PL、2PL + GPCM の混在。Haebara と Stocking–Lord の両方の対称形、SE | 別々の `mirt()` 推定 + R による独立な基準関数 |
| V21 | 多母集団の確認的モデル | 2 因子、両因子にアンカー、焦点群の平均・分散を推定 | `COV = F1*F2` での `multipleGroup()` |
| V22 | 混合正規 | 2 成分の 2PL と GRM、3 成分の GPCM | 全項目を不変とした `multipleGroup(..., dentype = "mixture-k")` と R による独立な実装 |
| V23 | 名義反応モデル | `Science`、順序のない得点係数、2PL との混在、2 因子 | `mirt(..., "nominal")`、`itemfit()` |
| V24 | ポリコリック相関 | テトラコリック、2〜5 カテゴリ、10% の MCAR、空セル、`LSAT7`、`Science`。平滑化 | lavaan `lavCor()`、psych `polychoric()`、`cor.smooth()` |
| V25 | 次元数 | V24 の行列での EKC・MAP・固有値。平行分析の参照値 | EFAtools `EKC()`・`PARALLEL()`、psych `vss()`、EFA.dimensions `MAP()` |
| V26 | 局所依存、モデルに基づく平行分析 | `LSAT7` の 2PL、`Science` の GRM、依存するペアと MCAR を含むシミュレーションの 2PL | `residuals(m, type = "LD" / "LDG2" / "Q3")`、ltm `unidimTest()` |
| V26（第 2 部） | 1 群を超える局所依存 | 2 群。EH・Davidian・混合の潜在分布。2 因子・3 因子 | 対応する mirt の推定結果での `residuals()` |
| V27 | DETECT | 確認的（2 次元・1 次元・`Science`）と探索的 | sirt `conf.detect()`、`expl.detect()` |
| V28 | EFA、Hull 法 | ULS と ML、すべての因子数。CAF、CFI、RMSEA | EFAtools `EFA()`・`HULL()`、psych `fa()` |
| V29 | 比較データ法 | 母集団の生成、順位和検定、3 つのデータ | EFAtools `CD()` とその内部の各段階 |
| V30 | DIMTEST | 2PL、$N$ 1000〜2000、$J$ 20〜30、条件ごとに 200 回 | シミュレーション研究（DIMPACK 以外に参照実装がない） |
| V31 | ジャックナイフ傾き指標 | `LSAT7` の 2PL、`Science` の GRM、シミュレーションの 2PL と GPCM | `residuals(m, type = "JSI")` |
| V32 | 双因子モデル | 特殊因子 3 つと一般因子だけの項目を含む 2PL、テストレット 3 つの GRM | `bfactor()`、`fscores()` |
| V33 | two-tier モデル | 相関する主因子 2 つの 2PL、交差負荷項目を含む GRM | `bfactor(..., model2 = )` |
| V34 | 標本ウェイト | 2PL、GRM、欠測を含む 2 群、FIPC、双因子の 2PL | `survey.weights` つきの `mirt()`・`multipleGroup()`・`bfactor()` |
| V35 | ロバストな標準誤差 | 誤指定の 2PL、混在形式、MAP、2 群、FIPC、2 因子・3 因子、EH | `mirt(..., SE.type = "crossprod" / "sandwich")` |
| V36 | 合計得点の分布 | $J$ 10〜300 の Poisson 二項分布、GRM と混在形式 | poibin `ppoibin()`・`dpoibin()`、`dpois()`、`fscores(method = "EAPsum")` |
| V37 | 情報量・期待得点・信頼性・合計得点 EAP | 2PL（欠測ありも）、3PL、GRM、GPCM、名義、混在形式、2 群 | `iteminfo()`、`testinfo()`、`expected.item()`、`marginal_rxx()`、`empirical_rxx()`、`fscores(method = "EAPsum")` |
| V38 | 双因子・two-tier モデルの局所依存 | MCAR を含む双因子の 2PL、双因子の GRM、two-tier の 2PL | `bfactor()` の推定結果での `residuals()` |
| V39 | 確認的モデルの $M_2$ と S-X2 | V14 の 4 つのモデル | `M2()`、`itemfit()` と R による厳密な $M_2^*$ |
| V40 | リンキング: 4PL・名義・多次元 | 4PL、名義、2PL + 名義の混在。対角・直交・斜交の $\mathbf A$ による 2 因子・3 因子モデル | 別々の `mirt()` 推定 + R による独立な基準関数 |
| V42 | 多母集団・欠測データ・MAP 推定の $M_2^*$ | 2 群の 2PL（欠測なしと 15% MCAR）、2 群の GRM、2 群の 2 因子 2PL、20% MCAR の 2PL、2PL の MAP | mirt の推定値での `M2()` と、R による独立な計算 |
| V43 | 多次元の情報量と期待得点 | すべての項目モデルと交差負荷を含む相関する 2 因子・3 因子。双因子と two-tier の 2PL + GRM | `iteminfo()`、`testinfo()`、`expected.item()`、`expected.test()` |
| V45 | M-step の非拘束尺度、`LogitNormalPrior` | V3・V4・V5・V7・V9・V11・V14 のケース。$g$ に事前分布を置いた 3PL | 各ケースの参照値。SciPy と停留条件。mirt の `g` への `norm` 事前分布 |
| V46 | 古典的項目分析 | 多肢選択 10 項目と 0〜4 の 6 項目。欠測なしと MCAR | psych、ltm、polycor、lavaan、素の R |
| V47 | 観測得点による DIF | `difR::verbal`。均一・不均一 DIF を入れたシミュレーションの 2PL。段階反応。3 群 | difR `difMH()`、`difGMH()`、`difLogistic()`、`difMantel.poly()`。`mantelhaen.test()` |
| V48 | 図のもとになる数値 | 2PL（欠測ありも）、GRM、混合形式、2 群、GPCM | `itemfit(..., return.tables = TRUE)`、`probtrace()`、`uniroot()`。TAM `tam.threshold()` |
| V49 | DIF のスクリーニング、Wald 検定、効果量 | 2PL + GRM の 2 群。2PL の 3 群 | `DIF()`（逐次の scheme、`Wald = TRUE`）、`empirical_ES()`、`RMSD_DIF()` |
| V50 | 共通項目の点検 | 2PL。2PL + GRM + GPCM の混在 | 個別の `mirt()` 推定 + 素の R。equateIRT `dif.test` |
| V51 | IRT 等化、素点–尺度得点の変換表 | 3PL + 2PL のフォーム。多値を含む混合形式のフォーム。新・旧・合成の母集団 | equateIRT、SNSequate `irt.eq()`、equate `equate()`、mirt |
| V52 | 分類の正確さと一貫性 | 3PL、GRM、2 群の 2PL。カット 1〜3 個 | cacIRT。mirt からの再計算 |
| V53 | 受験者適合度、infit / outfit | 2PL（欠測ありも）、3PL、GRM、GPCM、名義、混合形式、2 群、Rasch | `personfit()`、`itemfit(fit_stats = "infit")`。sirt `personfit.stat()` |
| V54 | モデル比較、シミュレーション | Rasch / 2PL / 3PL、PCM / GPCM、入れ子の 2 群モデル。すべての項目モデル | `anova()`。同じ $\theta$ と一様乱数での `probtrace()` |
| V55 | 多数の群 | 2PL、大きさの異なる 10 群、アンカー項目、5% MCAR | `multipleGroup(...)`、群ごとの `fscores()` |
| V56 | 群ごとの Davidian 曲線と混合正規 | 3 群の 2PL。混合正規の 2 群。FIPC | `multipleGroup(customGroup = createGroup(...))` + R の独立な尤度 |
| V57 | 重み付き・クラスタロバストなサンドイッチ SE | 40 校・不均等なウェイトの 2PL。30 校の 2 群 | mirt の重み付き Oakes 共分散 + `numDeriv` による個人ごとのスコア |
| V58 | 3PL / 4PL の混合 M-step | V11 のケース（SQUAREM あり） | V11 の参照値 |
| V59 | `float32` ウォームアップ | V11・V14 のケース。2PL、GRM、2 群、EH、MAP | 各ケースの参照値。ウォームアップなしの推定 |
| V61 | 射影 IRT | 双因子 2PL（Ip, 2010, 表 3）、GRM、3PL、GPCM、名義モデル。重み付き推定 | `bfactor()` の推定結果に対する `pirt()` |
| V70 | 複数フォームの同時リンキング | 共通項目が循環する 2PL のフォーム 5 つと 3PL のフォーム 5 つ。4 つの方法、2 つの基準フォーム。SE つきの等化得点 | equateMultiple `multiec()`、`score()` |
| V71 | テストレットのコピュラ | 2 値 9 項目の $2^9$ 個の反応パターン。2 値 8 項目、3 項目と 2 項目のテストレット。Frank・Cook–Johnson・境界混合、傾きは 1 に固定または推定 | sirt `rasch.copula2()`、`IRT.likelihood()` |
| V72 | 因子コピュラ（1 因子） | 2 カテゴリと 4 カテゴリの 6 項目。正規・Frank・Gumbel・生存 Gumbel と、混在したリンク | FactorCopula `mle1factor()` |
| V82 | テストレットのコピュラがあるときの情報量 | 2 値と段階反応の 7 項目、3 項目と 2 項目のテストレット、4 つのコピュラ族 | `iteminfo()`。`probtrace()` からの R の計算 |
| V83 | 多次元モデルでのテストレットのコピュラ | 相関のある 2 因子・双因子・two-tier モデル、Frank のテストレット、2 値と段階反応の項目、欠測 | `probtrace()` からの、完全な直積格子での R の計算 |
| V96 | 因子コピュラ（$t$ リンクと 2 因子） | 2 カテゴリと 4 カテゴリの 6 項目。自由度 1・3・5・9 の $t$ リンク。正規・$t$・Frank・Gumbel・生存 Gumbel の 2 因子 | FactorCopula `mle1factor()`、`mle2factor()` |
| V98 | ロバストな Haebara リンキング | 一部がドリフトした 2PL・3PL・段階反応の共通項目。べき乗（$p=1, 0.5$）と pseudo-Huber の損失、両方向。共通項目の重み。計算し直したリンクとの SE の比較。複数因子 | R による規準の実装、sirt `linking.haebara()`。複数因子は規準の独立な再計算 |
| V99 | 精度加重リンキング | van der Linden & Barrett (2016) の数値例。2PL・3PL・段階反応・GPCM と、2PL と GPCM を混ぜた共通項目 | 論文の表。mirt の推定値と共分散行列を使った base R の実装 |
| V100 | 尤度に基づく同時リンキング | V70 のフォーム。共分散行列の全体（2 つの基準フォーム）と分散だけ | equateMultiple `multiec(method = "lik" / "indlik")` |
| V107 | 自由な項目パラメタの同時 Haebara リンキング | 2PL の 4 フォーム、2〜4 フォームにある 24 項目、うち 3 個がドリフト。二乗とべき乗（$p=1, 0.5$）の損失、重みあり・なし | sirt `linking.haebara()` |

mirt で推定したモデルとの単純な比較ではないケースの許容誤差:

| 量 | 許容誤差 |
|---|---|
| 同じ項目推定値での尺度リンキングの $(A,B)$ / 基準関数 | $10^{-9}$ / $10^{-9}$（相対） |
| 同じ推定値と共分散での尺度リンキングの SE | $10^{-5}$（相対） |
| 推定からリンキングまで通した $(A,B)$ / 基準関数 / SE | $10^{-6}$ / $10^{-5}$（相対） / $10^{-3}$（相対） |
| ロバストな Haebara リンキングの $(A,B)$ / 基準関数、sirt との比較、計算し直したリンクとの SE の比較 | $10^{-8}$ / $10^{-10}$（相対）、$10^{-4}$、6%（相対） |
| 同じ推定値と共分散での精度加重リンキングの項目の定数・SE・項目内の重み・$(A,B)$ の共分散。推定から通した $(A,B)$ / SE | $10^{-10}$（相対）。$10^{-7}$ / $10^{-6}$（相対） |
| テストレットのコピュラと sirt の比較: 反応パターンの尤度。推定から通した対数尤度 / 推定値 | $10^{-10}$（相対）。$10^{-8}$ / $10^{-6}$ |
| 固定したパラメタでのテストレットのコピュラ: 項目情報量 / テスト情報量。多次元モデルの対数尤度 | $10^{-10}$ / $10^{-8}$（相対）。$10^{-10}$（相対） |
| 1 因子の因子コピュラ（正規・Frank・Gumbel 系のリンク）: 対数尤度 / $\delta$ | $10^{-6}$ / $2\times10^{-4}$ |
| 因子コピュラの $t$ リンクと 2 因子: 対数尤度 / $\delta$（独立の近くで尤度が平らな、生存 Gumbel リンクの 2 因子） | $10^{-5}$ / $10^{-3}$（$2\times10^{-3}$ / $2\times10^{-2}$） |
| ポリコリック相関（lavaan / psych と）、閾値、平滑化 | $10^{-6}$ / $10^{-3}$、$10^{-12}$、$10^{-12}$ |
| EKC・MAP・観測固有値、正規参照の平均 / 95 パーセンタイル | $10^{-11}$、$\lvert z\rvert\le4.5$ / $6\times10^{-3}$ |
| LD $X^2$ / $G^2$、符号付き $V$・Q3、モデルに基づく平行分析の観測値 / シミュレーションの平均 / 95 パーセンタイル | $10^{-5}$（相対）、$10^{-6}$、$2\times10^{-4}$ / $\lvert z\rvert\le4.5$ / 0.02 |
| DETECT の条件付き共分散・指標・Ward の高さ | $10^{-12}$ |
| EFA の $\Lambda\Lambda^\top$ / 共通性、CAF・CFI・RMSEA、$\chi^2$、Hull の適合度 / $st$ | $10^{-4}$、$2\times10^{-4}$、$10^{-4}$（相対）、$10^{-5}$ / $10^{-2}$（相対） |
| 比較データ法: PAF、同じ乱数からの母集団、順位和検定の $p$、RMSE の平均 | $10^{-12}$、完全一致、$10^{-10}$（相対）、残す $k$ で 15%・次の $k$ で 60%（相対） |
| DIMTEST（シミュレーション研究の小さな再実行）: 帰無仮説のもとでの .05 での棄却 / 検出力 | 20 回中 3 回以下 / 10 回中 8 回以上 |
| mirt の推定値でのクロス積・サンドイッチ共分散（要素は $\sqrt{v_{ii}v_{jj}}$ に対する相対）、推定から通したパラメタ / SE | $10^{-9}$ / $10^{-6}$、$10^{-6}$ / $10^{-5}$（相対） |
| 重み付き・クラスタのサンドイッチ: mirt の推定値での中央の行列（$\sqrt{m_{ii}m_{jj}}$ に対する相対）、推定から通したパラメタ / SE | $10^{-7}$（実測 $\le1.2\times10^{-9}$）、$10^{-6}$ / $10^{-5}$（相対。実測 $\le1.7\times10^{-7}$） |

## mirt との既知の違い

これらの違いは意図したもので、flexpyirt は自分が報告する量を厳密に最大化している。ふつうの使い方では小さいか
現れないが、2 つのプログラムを比べると目にすることがある。

- **標本ウェイトつきのサンドイッチ標準誤差.** `survey.weights` があるとき、mirt の `SE.type = "sandwich"` は
  情報行列の逆行列の間に $\sum_iw_is_is_i^\top$ を挟むので、すべてのウェイトを $k$ 倍すると共分散は $1/k$ 倍に
  なる。flexpyirt の `se="sandwich"` は標本設計に基づく分散（Binder, 1983）の $\sum_iw_i^2s_is_i^\top$ を使い、
  ウェイトの尺度によらない（[理論 14 節](theory.ja.md#14-標本ウェイト)）。両者が一致するのはすべてのウェイトが
  1 のときだけである。ウェイトつきの `se="crossprod"` は mirt と同じ。
- **有限の格子上の潜在平均・分散.** mirt は正規の潜在分布を期待度数の平均・分散で更新し、flexpyirt は離散化した
  尤度を厳密に最大化する（[理論 4 節](theory.ja.md#4-bockaitkin-em-アルゴリズム)）。格子が分布を切る場合（分散が
  大きい群や平均が 0 から遠い群）は推定値が少しずれ（例: Rasch の分散で $10^{-4}$ 程度）、対数尤度は flexpyirt の方が
  高い。両方で格子を広げると（`Quadrature.equispaced(81, bounds=(-8, 8))` と mirt の
  `technical = list(theta_lim = c(-8, 8))`）一致する。
- **潜在分布の密度の正規化.** flexpyirt は群の正規密度を、格子上の和が 1 になるように正規化する。mirt 1.49 は代わりに標準正規
  密度の和で割るので、格子が分布を切ると重みの和が 1 より少し小さくなる。推定値は変わらないが、対数尤度と標準誤差は変わる
  （テストしたケースでは潜在分散の SE で最大 0.5%）。格子を広げれば差はなくなる。
- **報告される対数尤度.** mirt は最後の E ステップでの対数尤度を報告し、最終的な推定値での値と一致するとは限らない。
  flexpyirt は推定値での値を報告する。
- **3PL / 4PL の漸近線.** mirt は $g$ と $u$ をロジット尺度で推定し、$\mathrm{logit}(g)$ とロジット尺度の SE を報告する。
  flexpyirt は $g$ と $u$ を自然な尺度で推定・報告する。推定値は変換すれば一致する
  （$g=\sigma(\mathrm{logit}\,g)$、$SE_g=g(1-g)\,SE_{\mathrm{logit}\,g}$）。
- **経験ヒストグラム.** mirt はヒストグラムを標準化せずに推定し直すので、全項目が自由だと尺度が識別されず EM が
  漂流する。flexpyirt は参照群のヒストグラムを M ステップの中で平均 0・分散 1 に制約する。固定項目が尺度を決める
  場合（FIPC）は両者が一致する。
- **Davidian 曲線.** mirt の `dentype = "Davidian-k"` は、1.48.5 までは毎サイクル期待度数を補間で標準化したため、
  厳密に最大化する flexpyirt より低い対数尤度で終わることがあった。mirt 1.49 は flexpyirt と同じ最大値に達する。mirt の
  組み込みの Davidian 曲線には、標準誤差も、潜在平均・分散の自由推定もない。
- **混合正規.** mirt の `dentype = "mixture-k"` は既定でクラスごとの項目パラメタを推定する（混合 IRT モデル）。
  flexpyirt の `NormalMixture` は項目パラメタが全体で共通で、全項目をクラス間で等値にした mirt のモデルに
  $\theta$ の尺度を除いて対応する。混合モデルに対する mirt の Oakes の SE は、1.48.5 までは
  観測情報量の SE ではなかったが、いまは flexpyirt の SE と一致する。
- **Nominal モデル.** mirt 1.48.5 までは、既定の初期値で鞍点に止まることがあり（例: `Science`）、ML スコアは全最低・
  全最高*カテゴリ*のパターンですべて $\pm\infty$ だった。flexpyirt はカテゴリ傾き $a\,\mathrm{ak}_c$ で判断するので、
  $\mathrm{ak}_1<0$ での全 0 のようなパターンは有限の推定値になる。mirt 1.49 はどちらも flexpyirt と一致する。
- **$M_2$.** 自由な潜在パラメタ、多母集団、欠測のある場合も含めて、テストしたすべてのモデルで flexpyirt と mirt 1.49 は
  一致する。それより前の mirt の値は違う。1.48.5 までの `M2()` は、自由な潜在パラメタを微分行列 $\Delta_2$ に含めず
  （因子間相関で $M_2$ の最大 0.07%）、群の行に $\sqrt{N_g/N}$ を掛けず（テストしたケースは潜在分布の自由パラメタも持ち、
  差は 0.4–2.6%）、欠測を近似的な再尺度化で扱っていた（6–18%）。CRAN 版の 1.46.1 は、3PL と GPCM の項目の微分も不正確
  だった（5–11%）。flexpyirt は R による独立な計算とも照合し、MCAR の欠測があっても統計量が参照 $\chi^2$ 分布に従うことを
  シミュレーションで確かめた。TLI と CFI は 2 値モデルでのみ報告する。多値項目では独立帰無モデルがランク落ちするためである。
- **潜在回帰の標準誤差.** 潜在回帰（`covdata =`、`formula =`）では、推定値・対数尤度・EAP / MAP は mirt と一致する。
  mirt の標準誤差は版とモデルによる。1.48.5 までの `SE.type = "Oakes"` は、テストした 2PL で係数の SE が 30〜45% 小さかった。
  mirt 1.49 は、1 因子で残差分散が固定なら flexpyirt と一致し、自由なら 6% 違い、相関のある 2 因子では SE を出せない。
  推定値のまわりのパラメタで flexpyirt の対数尤度は mirt と一致し、flexpyirt の SE はその関数の有限差分 Hessian による
  SE と一致する。
- **スコア（Lagrange 乗数）検定.** mirt の `lagrange()` は、スコアのうち解放したパラメタの部分だけを使う。固定した
  パラメタを解放するときはそれで足り、mirt 1.49 は flexpyirt と一致する。群間の等値を分けるときには足りない（たとえば切片の
  DIF 検定で 2.2 に対し 1.5）。1.48.5 までは情報量行列も違うモデルのものだった。flexpyirt は、mirt 自身の対数尤度と
  情報量から正しく組み立てた同じ統計量と比べている。
- **多次元の ML スコア.** ML 推定値のある次元が発散すると、flexpyirt は $\pm\infty$（SE は NaN）を報告するが、
  mirt は境界付近（$|\theta|\approx20$）で SE 0 のまま止まることがある。

すべてのケース、mirt の呼び出し、測った差を載せた完全な検証計画は、GitHub の
[検証計画](https://github.com/takuizum/flexpyirt/blob/main/docs/dev/VALIDATION.ja.md) にある。
## 他のパッケージとの既知の違い

- **TAM のデザイン係数の標準誤差。** デザイン行列（`tam.mml(A = )`）では TAM の `se.xsi` は観測情報量の逆行列より
  小さい（テストした LLTM で 0.040 に対し 0.017、LPCM で 0.038 に対し 0.009）。そのため項目デザインの係数の標準誤差は、推定値は一致しても TAM と
  違う。flexpyirt の値は対数尤度の数値 Hessian によるものと一致する。
- **EFA.dimensions の 4 乗版 MAP。** EFA.dimensions (0.1.9.3) は「4 乗」の MAP 統計量を行列のべき乗 $(\operatorname{tr}(R^{*4})-p)/(p(p-1))$ で計算しており、Velicer, Eaton & Fava (2000) のように各偏相関を 4 乗していない（値が 1 を超えることがある）。flexpyirt は要素ごとの 4 乗を使う。2 乗版は EFA.dimensions・psych と一致する。
- **sirt の `conf.detect()` の総得点による DETECT。** `use_sum_score = TRUE` で既定の `smooth = TRUE` のまま
  だと、sirt 4.2 は総得点を標準化してから 2 項目の得点を引くため、「残りの得点」の群が残りの得点の群にならず、
  指標が変わる（あるテストケースで DETECT 1.60 が 6.73 になる）。`smooth = FALSE` と `expl.detect()` では sirt と
  flexpyirt は一致する。
- **psych の `alpha()` と ltm の `cronbach.alpha()` の欠測の扱い。** 欠測があるとき、psych の `raw.r` は各項目と
  観測された得点の和（欠測は 0 点）との相関で、α と `r.drop` はペアワイズの共分散を使う。flexpyctt の `item_total`
  はそのペアワイズの共分散から求める相関なので `raw.r` とは違う（欠測 6% のテストケースで最大 0.014）。ltm の素の α は
  `na.rm = TRUE` のとき合計の分散を欠測のない行から、項目の分散をすべての回答から求める。flexpyctt の
  `missing="listwise"` はどちらも欠測のない行から求める。欠測がなければすべて一致する。
- **psych の `biserial()`** は合計得点の分母 $n-1$ の標準偏差で割るので、2 段階の双列相関（polycor の値）より
  $\sqrt{(n-1)/n}$ 倍小さい。
- **difR の Liu–Agresti オッズ比の標準誤差。** difR 6.1 の `liu_agresti_ccor()`（`difMantel.poly()` が使う）が
  `SE_log_Psi` として返すデルタ法の値は、焦点群の度数による微分の符号が誤っており、割る和も違うため、
  $\ln\hat\psi$ の標準誤差でも $\hat\psi$ の標準誤差でもない。flexpyctt の `mantel()` は Liu & Agresti（1996）自身の
  分散の推定量（式 (3)）を使う。マッチング得点で小さな層が多数できても妥当な推定量である。論文の計算例（SE .571）を
  再現し、1 層 4〜10 人のシミュレーションでの $\ln\hat\psi$ のばらつきと一致し、層が大きい 0 / 1 項目では Phillips &
  Holland による Mantel–Haenszel の標準誤差と一致する。オッズ比そのものは一致する（逆数として。difR の $\hat\psi$ は 1 より大きいと
  焦点群に有利）。
- **`mantelhaen.test()` の連続修正。** R の `mantelhaen.test()` は $\lvert\sum A-\sum E(A)\rvert<\tfrac12$ のとき
  $\tfrac12$ の修正を省く。difR、Holland & Thayer (1988)、flexpyctt は常に修正するので、そのような項目（DIF の
  ない項目）の修正つき $\chi^2_{MH}$ は `mantelhaen.test()` と異なる。
- **difR の `difMantel.poly()` の純化。** 検出された項目を、その項目自身のマッチング得点からも外す。flexpyctt は
  difR のほかの関数と同じく、どの方法でも検定する項目をそのマッチング得点に含める。

## 参考文献

- Binder, D. A. (1983). On the variances of asymptotically normal estimators from complex surveys. *International Statistical Review*, 51(3), 279–292.
- Chalmers, R. P. (2012). mirt: A multidimensional item response theory package for the R environment. *Journal of Statistical Software*, 48(6).
- Holland, P. W., & Thayer, D. T. (1988). Differential item performance and the Mantel–Haenszel procedure. In H. Wainer & H. I. Braun (Eds.), *Test Validity* (pp. 129–145). Erlbaum.
- Ip, E. H. (2010). Empirically indistinguishable multidimensional IRT and locally dependent unidimensional item response models. *British Journal of Mathematical and Statistical Psychology*, 63(2), 395–416.
- Liu, I.-M., & Agresti, A. (1996). Mantel–Haenszel-type inference for cumulative odds ratios with a stratified ordinal response. *Biometrics*, 52(4), 1223–1234.
- Phillips, A., & Holland, P. W. (1987). Estimators of the variance of the Mantel–Haenszel log-odds-ratio estimate. *Biometrics*, 43(2), 425–431.
- Velicer, W. F., Eaton, C. A., & Fava, J. L. (2000). Construct explication through factor or component analysis: A review and evaluation of alternative procedures for determining the number of factors or components. In R. D. Goffin & E. Helmes (Eds.), *Problems and Solutions in Human Assessment* (pp. 41–71). Kluwer.
