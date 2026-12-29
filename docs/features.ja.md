# 機能一覧

[English](features.md) | 日本語

flexpyirt でできることを、分野ごとにまとめる。最後の列の「✓」は、R `mirt` またはほかの独立な R の実装と
数値照合していることを示す（[精度と検証](accuracy.ja.md)）。「—」は照合する相手がない機能である。
使い方は[ユーザーガイド](guide.ja.md)、引数は [API リファレンス](reference.ja.md)にある。

## モデル

| 機能 | 内容 | 照合 |
|---|---|---|
| 項目モデル | 2PL、Rasch（潜在分散を自由推定）、3PL、4PL、GRM（段階反応モデル）、GPCM、PCM（潜在分散を自由推定）、Nominal（名義反応モデル。1 因子・2 因子で mirt と照合済み） | ✓ |
| 多母集団 | 群ごとの項目パラメタ、アンカー項目の群間等値、焦点群の平均・分散の推定。数十〜数百の群（学校、学校 × 学年）も 1 つのマッピングで宣言できる | ✓ |
| 項目間の等値制約 | 項目・項目モデルをまたぐ共通パラメタ（`Model.equal_across_items()`、例: 全項目共通の傾き）。群間等値と組み合わせ可 | ✓ |
| FIPC | 項目バンクの値で一部の項目を固定し、残りの項目と潜在分布を推定 | ✓ |
| 多次元モデル | 確認的 MIRT（`Model.with_factors()`、多母集団も可）。交差負荷、相関／直交の多変量正規因子、Oakes/Hessian SE、EAP・MAP・ML・WLE スコアリング。2–3 因子は直積求積格子、4〜9 因子は準モンテカルロ求積（`Quadrature.qmc()` は 6 因子まで、`Quadrature.adaptive_qmc()` は 9 因子まで）。次元縮約による、特殊因子 31 個までの双因子モデル（`Model.with_bifactor()`、単一群、EAP スコアリング）。相関してよい主因子 1〜2 個の two-tier モデル（`Model.with_two_tier()`） | ✓ |
| 探索的因子モデル | すべての項目がすべての因子に負荷する 2〜9 因子のモデル（`Model.with_exploratory_factors()`。2PL・3PL・4PL・GRM・GPCM・名義反応モデルの項目）。mirt と同じ階段状の制約で識別する。解析的回転（`FitResult.loadings()`、`FitResult.rotate()`、`rotate()`: varimax・quartimax・oblimin・quartimin・geomin・target・promax）後の標準化負荷量とそのデルタ法 SE。mirt の探索的推定と GPArotation と照合済み | ✓ |
| 潜在回帰 | 潜在特性を個人の共変量に回帰する（`Model.with_latent_regression()`、`fit(..., covariates=...)`）。1 次元モデルと確認的 2–3 因子モデル、多母集団、すべての `se`、推定後の統計量に対応 | ✓ |
| 項目デザイン | 項目パラメタを項目特徴の線形関数にする。Rasch 項目の線形ロジスティックテストモデルと、その 2PL・多値の版（`Model.with_item_design()`、`FitResult.item_design`）。多母集団と標本ウェイトにも対応 | ✓ |
| テストレットのコピュラ | $\theta$ を与えたときのテストレット内の項目の残差依存をコピュラで表す（`Model.with_copula()`。`flexpyirt.copulas` の Frank・Cook–Johnson・境界混合・Gumbel–Hougaard）。項目反応関数は変わらない。2 値と順序のある項目、すべての潜在分布、多母集団、確認的・双因子・two-tier モデルに対応。依存パラメタとその SE、Kendall の $\tau$（`FitResult.copulas`）。スコア、適合度、情報量、等化、シミュレーションもテストレットを考慮する。推定は 2 値項目・単一群で sirt の `rasch.copula2()` と、そのほかは R での再計算または全反応パターンの数え上げと照合済み | ✓ |
| 因子コピュラ | 項目と潜在特性を 2 変量の正規・$t$・Frank・Gumbel・生存 Gumbel コピュラで結ぶ項目モデル（`flexpyirt.factor_copula.FactorCopula`）。1 因子または 2 因子の推定、標準誤差、EAP スコア。R の FactorCopula パッケージと照合済み | ✓ |
| 射影 IRT | 双因子・two-tier・確認的モデルの推定結果の 1 つの因子に射影した 1 次元モデル（`project()`: 周辺最尤法、および Ip, 2010 と Stucky et al., 2013 のロジスティックカーネル近似・正規累積近似） | ✓ |
| ユーザー定義の項目モデル | 組み込みにない項目モデルを `flexpyirt.items` の `ItemKernel` / `ItemModel` プロトコルに沿って書き、組み込みのモデルと同じように `Model` で使える（推定、標準誤差、スコアリング、適合度、多母集団）。ユーザー定義の 2PL と GRM は組み込みのモデルを再現する | — |
| 識別性の検査 | 識別できない指定は推定前に `IdentificationError` | — |

## 推定

| 機能 | 内容 | 照合 |
|---|---|---|
| 事前分布と MAP | 項目パラメタの事前分布 `NormalPrior`・`LogNormalPrior`・`BetaPrior`・`LogitNormalPrior`（`Model.prior()`）、群の潜在分布の平均と分散の事前分布（`Model.latent_prior()`）、自然尺度、`FitResult.log_posterior` | ✓ |
| 欠測 | 欠測（MAR）を含むデータ | ✓ |
| 標本ウェイト | 調査ウェイト `fit(..., weights=...)`: すべてのモデル・多母集団・FIPC での重み付き周辺尤度（mirt の `survey.weights`）。Oakes / Hessian の SE は mirt と一致するが、度数ウェイトでのみ正しい。標本設計に基づくサンドイッチ SE（`se="sandwich"`、Binder, 1983）と、学校などのクラスタ抽出に対するクラスタロバスト SE（`cluster=`）は、mirt の重み付き情報行列と R で数値微分した個人ごとのスコアと照合済み。項目適合度・M2・局所依存・DIF はウェイト付きの推定結果には使えない | ✓ |
| 標準誤差 | Oakes の恒等式（既定）／周辺対数尤度（MAP 時は対数事後）の Hessian、表示用 IRT 閾値のデルタ法 SE（`b_se` / `bk_se`）、ロバストなサンドイッチ・クロス積の SE（`se="sandwich"` / `"crossprod"`。Davidian 曲線・正規混合・双因子・two-tier モデルでは不可） | ✓ |
| EM の加速 | 単調性の安全装置つき SQUAREM（スキーム S3）、`BAEM(squarem=True)`。有無どちらでも mirt と一致 | ✓ |
| MH-RM | Metropolis–Hastings Robbins–Monro 推定（Cai, 2010、`fit(..., method=MHRM(), key=...)`）。正規潜在分布と 2PL・GRM・GPCM 項目の探索的・確認的な多次元モデル（多母集団も可）、Louis の SE。mirt の `method = "MHRM"` とはモンテカルロ誤差の範囲で、mirt の EM とも照合済み | ✓ |
| SOMALA | Metropolis 調整 Langevin 法の抽出と回答者のミニバッチによる確率的最適化（Oka, Chen & Moustaki, 2025、`fit(..., method=SOMALA(batch_size=...), key=...)`）。使えるモデルは MH-RM と同じ。Louis の SE、`bootstrap()`、`profile_ci()`。Bock–Aitkin EM および MH-RM の mirt 参照値と、モンテカルロ誤差の範囲で照合済み | ✓ |
| 求積 | 等間隔格子、Gauss–Hermite 節点（`Quadrature.gauss_hermite()`）、固定の準モンテカルロ節点（`Quadrature.qmc()`）、因子数の多いモデル向けの反応パターンごとの適応的な準モンテカルロ節点（`Quadrature.adaptive_qmc()`） | ✓ |
| ブートストラップ・Wald 検定・プロファイル尤度・スコア検定 | パラメトリック・ノンパラメトリックのブートストラップ（パーセンタイル区間とブートストラップ p 値。`FitResult.bootstrap()`）、線形・非線形の仮説の Wald 検定（`FitResult.wald()`）、プロファイル尤度の信頼区間（`FitResult.profile_ci()`）、制約を外す Lagrange 乗数検定（`FitResult.lagrange()`）。ノンパラメトリックのブートストラップ、プロファイル区間、スコア検定は標本ウェイトとクラスタにも対応 | ✓ |
| ParameterTable | mirt の `pars = "values"` に相当する表で、固定・等値・事前分布・初期値を編集できる（`Model.parameter_table()`、`fit(..., table=...)`） | ✓ |
| 推定を助ける機能 | 複数の初期値をまとめて推定（`fit(..., n_starts=...)`）、進捗の表示（`progress=True`）、`logging` による推定の内部状態の報告（`verbose=1` か `2`）、反復ごとの自由パラメタの記録（`track="params"`、`FitResult.trace`）、繰り返し実行のための永続的なコンパイルキャッシュ（`enable_compilation_cache()`） | — |
| 結果の保存 | `FitResult.to_json()` / `FitResult.from_json()`（厳密なスキーマ、pickle 不使用） | — |

## 潜在分布

| 機能 | 内容 | 照合 |
|---|---|---|
| 経験ヒストグラム | 歪んだ・多峰の潜在分布のための `EmpiricalHistogram()`（Woods, 2007）。参照群は厳密な制約付き M-step で平均 0・分散 1 に標準化、FIPC では自由。重みと 4 次までのモーメントを報告 | ✓ |
| Davidian 曲線 | 1 次元モデル向けの半ノンパラメトリック潜在分布（多母集団では群ごと。アンカーつき・FIPC） `DavidianCurve(degree)`（Zhang & Davidian, 2001; Woods & Lin, 2009）。厳密な連続 `mean`/`var` へ解析的に標準化（Rasch・PCM・FIPC で `free_mean`/`free_var` 可）、項目・潜在パラメタの同時 Oakes/Hessian SE と EAP/PV 採点に対応 | ✓ |
| 混合正規 | 1 次元モデル向けの、項目を共通とする有限混合正規潜在密度（多母集団では群ごと） `NormalMixture(n_components)`（Mislevy, 1984）。mirt の `dentype = "mixture-k"` のクラスのパラメタ化を厳密な連続 `mean`/`var` へ解析的に標準化、標準化した成分（`pi_c`・`mean_c`・`var_c`）とデルタ法 SE、項目・潜在パラメタの同時 Oakes/Hessian SE、EAP/PV 採点、退化解の警告 | ✓ |

## スコアリング・情報量・図

| 機能 | 内容 | 照合 |
|---|---|---|
| スコアリング | EAP・MAP・ML・WLE（1–3 因子、標準誤差つき）および plausible values（`PV`、1–3 因子、明示的な JAX PRNG `key`）。ベイズ手法は群ごとの潜在分布を事前分布に使う。plausible values は Rubin の規則で統合できる（`pool_plausible_values()`） | ✓ |
| 合計得点 | 項目のカテゴリ確率を与えたときの合計得点の分布（`summed_score_distribution()`）。Lord–Wingersky 再帰（2 値項目では Poisson 二項分布）、その対数空間版、FFT による方法、正規・精密化正規・Poisson 近似。`jit`・`vmap`・自動微分に対応 | ✓ |
| 情報関数と信頼性 | 自動微分によるすべての項目モデルの項目・テスト情報量（`item_information()`、条件付き標準誤差つきの `test_information()`）、期待得点とテスト特性曲線（`expected_score()`）、周辺信頼性・経験的信頼性（`reliability()`）、合計得点 EAP の表（`summed_score_table()`）と `score(method="EAPsum")`。これらは 1 次元モデル（単一群・多母集団）。確認的・双因子・two-tier モデルでは情報行列（`information_matrix()`）、方向別の情報量（`direction=` を渡した `item_information()` / `test_information()`）と期待得点 | ✓ |
| 図 | EAP の $\theta$ の区間ごとの観測比率つき項目特性曲線（群ごとにも描け、DIF の図になる）、標準誤差つきの項目・テスト情報量、テスト特性曲線、Wright マップ、共分散から描く 2 つの項目パラメタの 1σ・2σ の同時楕円、ドリフトした項目に印を付けたリンキングの共通項目、推定した潜在分布の密度、$\theta$ に沿った DIF の大きさ、局所依存のヒートマップ（`flexpyirt.plotting`。matplotlib は `flexpyirt[plot]`）。数値は `item_probabilities()`、`empirical_item_curve()`、`wright_map_table()`、`latent_density()`、`expected_score_difference()` が返し、mirt の `itemfit()` の表・`probtrace()`、TAM の `tam.threshold()` と照合済み。楕円・共通項目・局所依存のヒートマップ以外は 1 次元モデル | ✓ |
| 分類の正確さ | カット得点による分類の正確さと一貫性、一貫性の Cohen の κ、カットごとの偽陽性・偽陰性率、カテゴリごとの指標（`classification_accuracy()`: 合計得点上のカットの Lee, 2010 と $\theta$ 上のカットの Rudner, 2001, 2005。推定された潜在分布で積分、または受検者の推定値で平均）。1 次元モデル（単一群・多母集団） | ✓ |

## 適合度と DIF

| 機能 | 内容 | 照合 |
|---|---|---|
| 項目適合度 | Orlando–Thissen の S-X2（`FitResult.item_fit()`、多母集団は群ごと。単一群の確認的 2〜3 因子モデルにも対応）。mirt と同じセルのまとめ方・自由度・RMSEA・p 値。項目の infit / outfit 平均平方と $z$ 値（`item_fit(statistics=("infit", "outfit"))`、1 次元） | ✓ |
| 受検者適合度 | EAP・MAP・ML・WLE の推定値での $l_z$ と受検者の infit / outfit、$z$ 値（`FitResult.person_fit()`。1 次元、全項目モデル、欠測、多母集団） | ✓ |
| 限定情報の適合度 | Maydeu-Olivares & Joe の M2 / M2*（`FitResult.m2()`。1 次元モデルと確認的 2〜3 因子モデル、単一群・多母集団、欠測のある反応（MCAR）、MAP 推定）。自由度・p 値・RMSEA と信頼区間・SRMSR・2 値の TLI / CFI | ✓ |
| モデル比較とシミュレーション | AIC・SABIC・HQ・BIC の表と、入れ子のモデル間の尤度比検定（`compare_fits()`、mirt の `anova()` と同じ）。1 つの推定結果についての同じ規準と、回答者ごとの対数周辺尤度（`res.sabic`、`res.hq`、`res.person_loglik()`）。推定したモデルまたは項目パラメタからの反応のシミュレーション（`simulate_responses()`） | ✓ |
| DIF | 多母集団の尤度比検定・Wald 検定による DIF（`FitResult.dif()`。mirt の `DIF()` の `add` / `drop` 方式、AIC・SABIC・HQ・BIC の差、Holm または BH で補正した p 値）、アンカーを純化する全項目のスクリーニング（`dif_screen()`。mirt の `drop` / `drop_sequential` / `add_sequential`）と効果量（`dif_effect_sizes()`: 符号つき・符号なしの差、ESSD、RMSD、DTF） | ✓ |
| 観測得点による DIF | IRT モデルを使わず、観測得点でマッチングする DIF のスクリーニング。ETS の分類つきの Mantel–Haenszel 法（`mantel_haenszel()`）、順序のある項目の Mantel 検定（`mantel()`）、焦点群が複数のときの一般化 Mantel–Haenszel 検定（`generalized_mantel_haenszel()`）、ロジスティック回帰（`logistic_dif()`）。純化つき。difR と R の `mantelhaen.test()` と照合済み。flexpyctt が提供する | ✓ |

## リンキングと等化

| 機能 | 内容 | 照合 |
|---|---|---|
| 尺度リンキング | 微分可能な特性曲線法リンキング（`link()`, `LinkResult`: Haebara・Stocking–Lord の非対称・対称版、Ogasawara デルタ法 SE、項目・$\theta$ の変換。2 値・段階反応・一般化部分採点の共通項目の精度加重リンキング（van der Linden & Barrett, 2016。多値項目は項目内の一般化最小 2 乗。論文の数値例と R の独立な実装と照合済み）。2PL・3PL・4PL・GRM・GPCM・名義反応モデルと混在形式の共通項目、および確認的 2・3 因子モデルの対角・直交・斜交変換 $\boldsymbol\theta^* = \mathbf A\boldsymbol\theta + \boldsymbol\beta$ について R の独立な実装と照合済み）。リンクの連鎖（`link_chain()`、equateIRT と照合済み）。複数フォームの同時リンキング（`link_multiple()`: 2 値の共通項目についての Haebara・Stocking–Lord・平均-平均・平均-幾何平均の多重等化係数と、項目パラメタの推定値を共分散行列で重み付けする尤度に基づく多重等化係数、それぞれの SE。equateMultiple と照合済み。自由な項目パラメタとロバストな損失の `method="joint_haebara"` は sirt と照合済み。ドリフトした共通項目の影響を抑えるロバストな損失の Haebara リンキング（`link(..., loss="power")`・`"pseudo_huber"`）は、1 因子について R の実装・sirt と照合済み。共通項目に重みを付けた Haebara リンキング（`item_weights=`）は R の実装・sirt と照合済み） | ✓ |
| 共通項目のスクリーニング | 1 次元のリンキングの共通項目について、項目パラメタのドリフトを調べる（`screen_common_items()`: ロバスト z、ずれの大きさ、項目の期待得点の RMSD。フラグのついた項目を除いてリンキングし直す。`loss=` でロバストなリンクからも調べられる）。`stack_screening_tables()` は複数の実施回をまとめる。mirt の推定結果に対する R での再計算と照合済み | ✓ |
| IRT 等化 | 同じ尺度上のフォーム間の合計得点の真値等化・観測得点等化（`irt_equate()`。テスト特性曲線の値域外の得点に Kolen & Brennan の規則、合成母集団。観測得点等化は多次元モデルにも対応）、モデル上の合計得点分布（`score_distribution()`）、素点-尺度得点変換表（`scale_table()`: 真値または EAPsum、切り捨て・丸めつき）。2 値項目は equateIRT・SNSequate、多値・混合形式は mirt と equate パッケージから組み立てた参照と照合済み | ✓ |

## 次元性と古典的分析

| 機能 | 内容 | 照合 |
|---|---|---|
| ポリコリック相関 | ポリコリック・テトラコリック相関行列（`polychoric()`: two-step の最尤法、欠測は利用可能なケース、lavaan と同じ 2 x 2 表の空セル補正、正定値でない行列の平滑化。lavaan の `lavCor` と照合済み）。対になるパッケージ [flexpyctt](https://pypi.org/project/flexpyctt/)（JAX 不要。flexpyirt と一緒に入る）が提供する | ✓ |
| 次元数 | 平行分析（`parallel_analysis()`: ポリコリックまたは Pearson 相関、PCA または SMC の固有値、並べ替えまたは正規の参照データ、分位点または平均の基準）、Velicer の MAP（`velicer_map()`、元の版と改訂版）、経験的カイザー基準（`empirical_kaiser()`）、回転しない ULS / ML の因子分析（`efa()`）、Hull 法（`hull()`）、比較データ法（`comparison_data()`）。EFAtools・psych・EFA.dimensions と照合済み。flexpyctt が提供する | ✓ |
| 局所依存と一次元性 | Q3、Q3\*、Chen & Thissen の LD $X^2$ / $G^2$（`FitResult.local_dependence()`、mirt の `residuals()` と同じ）、ジャックナイフ傾き指標（`FitResult.jsi()`、mirt と同じ。速い近似もある）、モデルに基づく平行分析（`model_parallel_analysis()`、ltm の `unidimTest` と同じ）、確認的・探索的 DETECT（`detect()`、`exploratory_detect()`、sirt と同じ）、ブートストラップでバイアス補正する DIMTEST（`dimtest()`、シミュレーションで確認）、複数の手法を実行して合意を別々に示す `dimensionality()` のレポート。DETECT と DIMTEST は flexpyctt が提供する | ✓ |
| 古典的項目分析 | 正答キーによる採点（`score_responses()`）、項目の困難度と項目–合計・項目–残りの相関（点双列相関または双列・多分系列相関。`item_analysis()`）、Feldt の信頼区間つきの α 係数（`coefficient_alpha()`）、ω total（`coefficient_omega()`）、得点群ごとの選択肢分析（`distractor_analysis()`）。psych、ltm、polycor と照合済み。flexpyctt が提供する | ✓ |

## まだ対応していないもの

- 双因子・two-tier モデルでの $M_2$。双因子・two-tier・多母集団の多次元モデルでの S-X2
- ウェイト付きの推定結果での項目適合度・$M_2$・局所依存・DIF
- テストレットのコピュラと、潜在回帰・項目デザイン・探索的モデル・依存パラメタへの事前分布との併用。テストレットのあるモデルでの `project()` とデータに基づく DIF の効果量。テストレットのある多次元モデルでの S-X2・$M_2$・局所依存
- 単一群・1 次元・正規潜在分布以外のモデルでのジャックナイフ傾き指標

MH-RM と SOMALA は 1 次元・双因子・two-tier モデル、ほかの潜在分布、事前分布、標本ウェイト、項目デザイン、潜在回帰、テストレットのコピュラには使えない。MCEM による推定と
認知診断モデルは当面の対象外である。要望は
[GitHub Issues](https://github.com/takuizum/flexpyirt/issues) へ。

## 関連パッケージ

- [flexpyctt](https://pypi.org/project/flexpyctt/) — 推定済みのモデルを使わない分析（ポリコリック相関、次元数、
  DETECT、DIMTEST、古典的項目分析、観測得点による DIF）。依存は NumPy、SciPy、pandas だけで、flexpyirt と
  一緒に入る。flexpyirt はその関数を再公開している。
- [flexpyequate](https://pypi.org/project/flexpyequate/) — 得点分布の等化（線形等化、等パーセンタイル等化、
  カーネル等化）。flexpyirt とは独立で、flexpyirt をインストールしても入らない。
