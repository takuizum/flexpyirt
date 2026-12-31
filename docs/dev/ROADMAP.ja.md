# ロードマップ

[English](ROADMAP.md) | 日本語

各マイルストーンは「受け入れ基準」をすべて満たして完了とする。順番を飛ばさない。

## M0 足場
- `uv` プロジェクト、`src/flexpyirt/` レイアウト、ruff / mypy / pytest の設定、GitHub Actions（Linux, Python 3.11–3.13）。
- `flexpyirt.errors`、x64 チェック関数、空の `Model` / `fit` / `FitResult` の型だけ。
- **受け入れ基準**: CI が通る。editable install（`uv run --isolated --no-project --with-editable .`）で import できる。環境管理は uv のみで pip は使わない。

## M1 単一群 2PL / Rasch の BA-EM
- Compile 層: パターン圧縮、ParameterTable、FreeMap（固定・等値の仕組みはここで作る）。
- Core: E-step、項目ごとの Newton M-step（vmap）、`lax.while_loop` の EM ループ、Normal(0,1) 固定。
- SE: Oakes と直接 Hessian。
- スコアリング: EAP。
- **受け入れ基準**: V1, V2, V10(Oakes) が許容誤差内。EM 単調性テストが通る。

## M2 多母集団・FIPC・GRM・欠測
- 群ごとの潜在分布（Normal 自由）、群間等値（`free_id` 共有）、識別性チェック。
- FIPC（固定項目 + 潜在分布推定）。
- GRM。欠測（MAR）。
- **受け入れ基準**: V3, V4, V5, V9 が許容誤差内。識別不能な仕様で `IdentificationError`。

## M3 EH・MAP・3PL/4PL・GPCM・SQUAREM
- [x] EmpiricalHistogram（`EmpiricalHistogram`、モーメント制約付き M-step による参照群の標準化、平方根尺度の SQUAREM。V6 で照合済み）。
- [x] 事前分布と MAP（`NormalPrior`, `LogNormalPrior`, `BetaPrior`, `Model.prior()`, `FitResult.log_posterior`、V7 で照合済み）。
- [x] 3PL / 4PL（`ThreePL`, `FourPL`, `HeywoodWarning`、V11 で照合済み）。
- [x] GPCM / PCM（`GPCM`, `PCM`、V8 で照合済み）。
- [x] SQUAREM（`BAEM(squarem=True)`、スキーム S3 と単調性・実行可能性の安全装置。全 mirt 照合スイートが SQUAREM あり・なしで通過）。
- [x] ベンチマーク（mirt との wall time。いまは flexpyirt-tutorials のノートブック、DESIGN §16.25）。
- **受け入れ基準**: V6, V7, V8, V11 が許容誤差内。SQUAREM ありでも照合が通る。

## M4 結果まわり・多次元の入口
- [x] `FitResult.summary()`、`FitResult._repr_html_()`、デルタ法による表示用 IRT パラメタ化の SE
  （`b_se` / `bk_se`、V12 で照合済み）。
- [x] `FitResult` の JSON 入出力（`FitResult.to_json`, `FitResult.from_json`）。
- [x] スコアリング（MAP, ML, WLE, plausible values。V13 で照合済み）。
- [x] 確認的 2–3 次元 MIRT（`Model.with_factors()`、直積格子、多変量正規の因子間相関、Oakes/Hessian SE、EAP・MAP・ML・WLE スコアリング。V14 で照合済み。多母集団は V21 で照合済み）。
- **受け入れ基準**: mirt の `fscores` と EAP / MAP が一致。2 次元確認的モデルが mirt と一致。

## M5 以降（候補）
- [x] 項目をまたぐ等値制約の M-step（`Model.equal_across_items()`、項目・項目モデルをまたぐ `free_id` の共有、連結成分ごとの同時 Newton。V16 で照合済み）。
- [x] Davidian 曲線の潜在分布（`DavidianCurve`、単一群 1 次元、解析的標準化、Oakes/Hessian SE。V19 で照合済み）。
- [x] 混合正規の潜在分布（`NormalMixture`、単一群 1 次元、mirt の混合のパラメタ化を解析的に標準化、Oakes/Hessian SE。V22 で照合済み）。
- [x] 微分可能なリンキング（`link()`, `LinkResult`: Haebara / Stocking–Lord の非対称・対称版、自動微分による Ogasawara デルタ法 SE。2PL・3PL・GRM・GPCM と 2PL + GPCM 混在の共通項目について V20 で照合済み）。
- [x] IRT 真値等化・観測得点等化と素点-尺度得点変換表（#106。`irt_equate()`, `score_distribution()`, `scale_table()`。1 次元、全項目モデル、単一群・多母集団。V51 で equateIRT・SNSequate と、mirt と equate パッケージから組み立てた参照に照合済み）。等化得点の標準誤差（`irt_equate(..., se=True)`）、リンクの連鎖（`link_chain()`）、ちょうど逆のリンク（`LinkResult.inverse()`）は #180（DESIGN §35。V63 で equateIRT と照合）。複数フォームの同時リンキング（`link_multiple()`: Haebara・Stocking–Lord・平均-平均・平均-幾何平均の多重等化係数）と `scale_table(..., link=, se=True)` の変換の標準誤差も #180（DESIGN §35。V70 で equateMultiple と照合）。多次元のリンクの `link_chain()` と `inverse()`（デルタ法の SE つき）は #206（DESIGN §35.15。中心差分で確認、R の参照なし）。多次元の `link_multiple()`（対角・直交・斜交。Haebara と Stocking–Lord）も #206（DESIGN §35.16。V94）。多次元の観測得点の `irt_equate()` と `score_distribution()` も #206（DESIGN §35.17。V103、R の参照なし）。項目パラメタの推定値を共分散行列で重み付けする、尤度に基づく同時リンキング（`link_multiple(method="likelihood" | "independent_likelihood")`。Battauz, 2017。DESIGN §35.18。V100 で equateMultiple と照合）。
- [x] 精度加重リンキング（#315。`link(method="precision_weighted")`、2 値・段階反応・GPCM の共通項目、1 次元。DESIGN §48。V99 で論文の数値例と、V20 の mirt の推定（GRM・GPCM・2PL + GPCM の混在を含む）に対する base R と照合）。名義反応・多次元の項目と `link_multiple()` は未了。
- [x] 項目適合度: S-X2（`FitResult.item_fit()`、1 次元、多母集団は群ごと。V15 で照合済み）。
- [x] DIF: 多群の尤度比検定（`FitResult.dif()`、`add` / `drop` の 2 方式、Holm / BH 補正。V17 で照合済み）。
- [x] M2 限定情報の適合度（`FitResult.m2()`、単一群 1 次元の $M_2$ / $M_2^*$、RMSEA と信頼区間、SRMSR、2 値の TLI / CFI。V18 で照合済み）。
- [x] 名義反応モデル（`Nominal(n_categories)`、mirt の `itemtype = "nominal"` と同じ Thissen, Cai & Bock (2010) のパラメタ化。V23 で 1 因子・2 因子を照合済み、3 因子は単体テストのみ）。
- [x] 次元性診断（DESIGN.md §16.8。問い A「次元はいくつか」と問い B「本質的一次元性は認められるか」を分けて扱う。推定にはつなげない。探索的 MIRT は別に予定、DESIGN §41）:
  - [x] D1 ポリコリック・テトラコリック相関と平滑化（`polychoric()`、`PolychoricResult`。V24 で `lavaan::lavCor`、`psych::polychoric` / `cor.smooth` と照合済み）。
  - [x] D2 固有値、平行分析、改訂 MAP、EKC（`parallel_analysis()`、`velicer_map()`、`empirical_kaiser()`。V25 で EFAtools・psych・EFA.dimensions と照合済み）。
  - [x] D3 局所依存 Q3 / Q3* / LD-X2 / G2（`FitResult.local_dependence()`、`mirt::residuals` と照合）とモデルに基づく平行分析（`model_parallel_analysis()`、`ltm::unidimTest` と照合）、アンサンブル `dimensionality()`（V26 で照合済み。アンサンブルは再計算で確認）。
  - [x] JSI（Edwards, Houts & Cai, 2018。`FitResult.jsi()`。推定し直す方法と、推定し直さない 2 つの近似。推定し直す方法は
    V31 で `mirt::residuals(type = "JSI")` と照合済み）。
  - [x] D4 DETECT の確認的・探索的版（`detect()`、`exploratory_detect()`。総得点による条件付けで `sirt::conf.detect` / `expl.detect` と V27 で照合済み。カーネル平滑化による条件付けと遺伝的アルゴリズムによる分割の探索は未実装）。
  - [x] D5a flexpyirt に実装した ULS / ML の EFA（`efa()`。`factor_analyzer` は scikit-learn 1.8 以降で失敗する。DESIGN §16.8）と Hull 法（`hull()`）。V28 で EFAtools の `EFA` / `HULL` と `psych::fa` と照合済み。
  - [x] D5b 比較データ法（`comparison_data()`。V29 で EFAtools の `CD()` とその生成器と照合済み）。
  - [x] D6 ブートストラップでバイアス補正する DIMTEST（`dimtest()`。V30 のシミュレーション研究で受け入れ済み: .05 での第 1 種の誤り 0.5〜1.0%（保守的）、検出力 0.99〜1.00）。
- [x] flexpyctt の観測得点による DIF（#102、DESIGN §16.20）: ETS 分類つきの Mantel–Haenszel（`mantel_haenszel()`）、順序のある項目の Mantel 検定（`mantel()`）、一般化 MH（`generalized_mantel_haenszel()`）、ロジスティック回帰（`logistic_dif()`）。純化つき。V47 で difR と `mantelhaen.test()` に照合済み。
- [ ] 順序ロジスティック回帰による DIF（#102 の 2 本目の PR。参照は `difR::difPolyLogistic`）。
  2026-11-27 に分割した flexpyctt の機能で、flexpyctt 0.1.0 にはまだない。

## M6 単一群・1 次元の制限をなくす
各項目は mirt（または独立な実装）との照合が通って完了とする。参照先は issue に書く。
- [x] Davidian 曲線・混合正規の潜在分布を多母集団モデルで使えるようにする（#75、DESIGN §27）: モデルごとに 1 つの族、
  群ごとの形、アンカーつき・FIPC のデザイン、Oakes / Hessian SE、EAP / PV、群ごとの `item_fit()`（S-X2 は 1 群でも使える
  ようになった）、JSON は変更なし。V56 で照合（mirt `multipleGroup(customGroup = ...)` と独立な R の尤度）。
- [x] M2 を多母集団・欠測ありのデータ・MAP 推定に広げる（#76。DESIGN §16.23、V42 で照合）: 群について並べた統計量
  （$\Delta$ の群の行を $\sqrt{N_g/N}$ 倍）、ペアごとに利用可能な周辺と MCAR のもとでのその厳密な共分散、MAP 推定値での
  計算（mirt と同じ）。多母集団の `DavidianCurve`・EH・混合分布はエラーのまま。
- [x] 確認的多次元モデルでの M2 と S-X2（#77）: 単一群の `with_factors()` モデル（2〜3 因子、直積格子）で `FitResult.m2()` と `FitResult.item_fit()` が使える（V39 で照合済み）。双因子 / two-tier と多母集団の多次元モデルは引き続きエラー。
- [x] 4PL・名義反応モデル・多次元モデルのリンキング（#78。確認的 2・3 因子モデルでは `link(..., transformation=)` で対角・直交・斜交の $\mathbf A$ を選ぶ。V40 で照合済み）。
- [x] 群の数が多い場合（#79、DESIGN §12 の未決事項 2、§26）: E-step と Oakes の交差項を固定長の単一群パターンブロック上で
  回し（計算量は受験者数に比例、コンパイル時間は群の数によらない）、潜在分布の M-step は積み重ねた群パラメタ上で `vmap`、
  `with_groups()` はマッピングも受け付ける。10 群で mirt `multipleGroup` と照合（V55）。10・50・200 群のベンチマークは flexpyirt-tutorials。
- [x] 固定節点の準モンテカルロ求積による 4〜5 因子の確認的モデル（#164、`Quadrature.qmc()`、DESIGN §31）。実装し、細かい
  直積格子（3 次元）と厳密に分解した尤度（4 次元）で確認し、V60 で $13^4$ 格子の mirt の EM と照合した（mirt 自身の
  `QMCEM` はこのケースで失敗する）。
- **受け入れ基準**: 各項目が VALIDATION.md の許容誤差内で mirt（または R による独立な実装）と一致。

## M7 双因子・診断・情報関数・調査設計（この順に実装する）
1. [x] 次元縮約つきの双因子モデル・two-tier モデル（#80）。
   - [x] 双因子モデル（`Model.with_bifactor()`、単一群、特殊因子数に制限なし、Oakes/Hessian SE、EAP スコアリング。
     V32 で mirt の `bfactor()` と照合済み）。
   - [x] two-tier モデル（`Model.with_two_tier()`、相関してよい主因子 1〜2 個と特殊因子、単一群、Oakes/Hessian SE、
     EAP スコアリング。V33 で mirt の `bfactor(model2 = )` と照合済み）。
2. [x] 局所依存（Q3, LD-X², JSI）を多母集団・正規以外の潜在分布・多次元 / 双因子モデルに広げる（#81）。
   - [x] `FitResult.local_dependence()`（Q3、Q3\*、LD-X²、G²）を多母集団、`EmpiricalHistogram` /
     `DavidianCurve` / `NormalMixture` の潜在分布、確認的な 2〜3 因子モデルに広げた（V26 で mirt の
     `residuals()` と照合。混合分布は密度を与えたときの統計量のみ）。
   - [x] 双因子・two-tier モデルの `FitResult.local_dependence()`。期待度数表は縮約した格子の上で求める
     （V38 で `bfactor()` の適合に対する mirt の `residuals()` と照合）。
   - 実装しない（決定済み、#81）: 単一群・1 次元・`Normal` 以外の JSI。JSI は単一群・1 次元のモデルについてのみ
     定義されており、多次元・多母集団への拡張は研究されておらず、参照となる実装もない（mirt の `type = "JSI"` は
     1 因子が必要）。これらのモデルでは `jsi()` は `SpecificationError` を出す（DESIGN.md §16.17）。
3. [x] 項目・テスト情報関数、信頼性、合計得点による EAP（#82）。公開する Lord–Wingersky / Poisson 二項分布の
   カーネル（#83）の上に作る。
   - [x] カーネル（#83）: `summed_score_distribution()`。Poisson 二項分布のカーネルとしての Lord–Wingersky 再帰
     （通常と対数空間）、DFT-CF 法、2 値項目用の正規・精密化正規・Poisson 近似。`jit` / `vmap` / 自動微分に対応。
     V36 で `poibin`・`dpois`・mirt の EAPsum の表と照合済み。
   - [x] 1 次元モデル（単一群・多母集団）（#82）: `item_information()`、`test_information()`、`expected_score()`、
     `reliability()`（周辺・経験的。潜在分布は `Normal`）、`summed_score_table()`、
     `FitResult.score(method="EAPsum")`。V37 で 2PL・3PL・GRM・GPCM・名義・混合形式のテスト・2 群モデルについて
     `iteminfo()`・`testinfo()`・`expected.item()` / `expected.test()`・`marginal_rxx()`・`empirical_rxx()`・
     `fscores(method = "EAPsum")` と照合済み。
   - [x] 多次元モデル（確認的 2–3 因子、双因子、two-tier。単一群と多母集団）: `information_matrix()`、
     `item_information(direction=)` / `test_information(direction=)` による方向別の情報量（合成値の SE つき）と
     `expected_score()`。V43 で `iteminfo(multidim_matrix = TRUE)`・`iteminfo(degrees = )`・
     `testinfo(degrees = )`・`expected.item()` / `expected.test()` と照合。
4. [x] 標本ウェイト（#84）。
   - [x] `fit(..., weights=...)`: ウェイトを足し合わせるパターン圧縮による重み付き周辺尤度（EM、SQUAREM、多群、
     欠測、FIPC）。BIC はウェイトの和を使う。Oakes / Hessian の SE は警告つき（度数ウェイトでのみ正しい）。
     mirt の `survey.weights` と V34 で照合（2PL、GRM、2 群、FIPC、双因子）。標本設計に整合する SE は #85 で扱う。
     項目適合度、M2、局所依存、JSI、DIF はウェイト付きの推定結果に対してエラーを出す。
   - [x] 標本設計に基づく SE: $\sum_iw_i^2s_is_i^\top$ による `fit(..., weights=, se="sandwich")`（DESIGN §17.6）。
     V57 で照合。
5. [x] ロバスト標準誤差: sandwich と cross-product（#85）。
   - [x] 標本ウェイトなし: `fit(se="sandwich" | "crossprod")`。単一群・多母集団、FIPC、EH、2〜3 因子、事前分布
     （Davidian 曲線・正規混合・双因子・two-tier モデルでは不可）。V35 で mirt の `SE.type = "sandwich"` / `"crossprod"` と照合済み。
   - [x] 標本ウェイトとクラスタ: 重み付きサンドイッチ、ウェイトつき `crossprod`（mirt の定義、度数ウェイトの
     警告つき）、$G/(G-1)$ によるクラスタロバストなサンドイッチ `fit(..., cluster=)`（DESIGN §17.6）。mirt の
     重み付き Oakes 共分散と numDeriv の個人スコアから作った R の参照値と V57 で照合。
- **受け入れ基準**: mirt の `bfactor()`、`residuals()`、`iteminfo()` / `testinfo()` / `marginal_rxx()` /
  `fscores(method = "EAPsum")`、`survey.weights`、`SE.type = "sandwich"` / `"crossprod"` との V 番号つき照合。

## 現場向け機能
- [x] 図（#103）: `item_probabilities()`、`empirical_item_curve()`、`wright_map_table()` が図の元になる数値を
  返し、`flexpyirt.plotting`（観測比率と群ごとの曲線（DIF）つきの `plot_item_curves`、`plot_information`、
  `plot_expected_score`、`plot_wright_map`）が任意依存 `flexpyirt[plot]` の matplotlib で描く。1 次元モデル、
  全項目族、単一群・多母集団。V48 で mirt の `itemfit(return.tables = TRUE)`、`probtrace()`、
  `coef(IRTpars = TRUE)` と TAM の `tam.threshold()` に照合。
- [x] 診断の図（DESIGN §21 の項目 7〜12）: `plot_common_items`、`plot_latent_density` と `latent_density()`、
  `plot_dif_effects` と `expected_score_difference()`、`plot_local_dependence`（V108）。
  2026-12-25 に実装（#404〜#407）。`expected_score_difference()` を mirt の `probtrace()`・`DRF()` と、Davidian の密度を
  mirt の事前分布の重みと照合し、それ以外は閉形式・SciPy との照合と、描かれた値と表の一致で確かめる（V108。テストは
  夜間の CI で通っている）。
- [x] DIF の分析手順（#104）: `dif_screen()` がアンカーを純化しながら全項目をスクリーニングし（`"all_others"`、
  `"sequential_free"`、`"sequential_constrain"`。尤度比検定または Wald 検定）、最終的な部分不変モデルを返す。
  `dif_effect_sizes()` が期待得点の符号つき・符号なしの差、ESSD、RMSD とテスト（DTF）の行を返す。
  `FitResult.dif(test="wald")`。1 次元の多母集団モデル、2 群以上。V49 で mirt の `DIF(scheme = "drop" /
  "drop_sequential" / "add_sequential", Wald = TRUE)`、`DRF()` の点推定、`empirical_ES()`、`RMSD_DIF()` に照合。
- [x] リンキングの共通項目の点検と項目パラメータドリフト（#105。`screen_common_items()`、
  `CommonItemScreeningResult`、`stack_screening_tables()`: 頑健 z・変位・期待得点の RMSD と反復的な純化、1 次元。V50 で照合済み）。
- [x] 受験者適合度と残差にもとづく項目適合度（#108）: `FitResult.person_fit()`（$l_z$、$l_z^*$、受験者の infit / outfit と
  $z$ 値）と `FitResult.item_fit(statistics=("infit", "outfit"))`。1 次元モデル（全項目モデル、欠測、多母集団）。
  V53 で mirt の `personfit()` / `itemfit(fit_stats = "infit")`、sirt の `personfit.stat()` と照合。$l_z^*$ は式の R での
  再計算と帰無分布のシミュレーションで照合（R パッケージの参照値はない。オーナーの承認待ち）。
- [x] モデル比較表と回答データのシミュレーション（#109）: `compare_fits()`（AIC・SABIC・HQ・BIC・尤度比検定。
  mirt の `anova()`）と `simulate_responses()` / `SimulatedData`（`FitResult` または項目バンクを与えた `Model`
  から。全項目モデル・全潜在分布・全モデル構造。JAX のキー）。V54 で照合。
- [x] カット得点による分類の正確さと一貫性（#107。`classification_accuracy()`、`ClassificationResult`: 合計得点上の
  カットの Lee, 2010 と $\theta$ 上のカットの Rudner, 2001, 2005、D 法と P 法、κ、カットごとの偽陽性・偽陰性率。
  1 次元モデル、単一群と多母集団。V52 で cacIRT と mirt からの再計算と照合）。
- [x] 潜在回帰（#179、DESIGN §34）: `Model.with_latent_regression()`、`fit(..., covariates=)`、
  `FitResult.score(..., covariates=)` による条件付きの EAP / MAP / PV。単一群・1 因子・`Normal` の潜在分布、Oakes /
  Hessian の SE。V62 で mirt の `covdata =` / `formula =` と照合（推定値・対数尤度・EAP / MAP。SE は対数尤度を通じて）。
  第 2 段階: 多母集団（群ごとの切片と残差分散。係数は既定で共有、
  パラメタ表で群ごとにもできる。識別の階数検査）と `pool_plausible_values()` / `PooledEstimate`（Rubin の規則、
  Barnard–Rubin の自由度）。V69: 統合は mitools / mice と、多母集団は群のダミーを使った mirt の単一群の推定と、
  焦点群の分散が自由な場合は R で書いた周辺尤度と照合（mirt の `multipleGroup()` は潜在回帰を扱わない）。
  第 3a 段階: 確認的な 2〜3 因子（$\boldsymbol\theta_i\sim N(\boldsymbol\mu+B^\top\mathbf x_i,\Sigma)$、
  行 `beta_<名前>_<m>`。DESIGN §34.12）。V85 で mirt の `formula = list(F1 = ..., F2 = ...)` と照合。
  第 3b 段階: 潜在回帰の `se="crossprod"` / `"sandwich"`（ウェイト・クラスタつきも。DESIGN §34.13）。
  V86 で R の周辺尤度と numDeriv による受験者ごとのスコアと照合。次の段階:
  第 3c 段階: 受験者の事前分布を使う推定後の統計量（`item_fit`・`person_fit`・`local_dependence`・`m2`・`jsi` の
  `covariates=`、受験者ごとの EAPsum、`simulate_responses`。情報量と真値等化は項目だけ。DESIGN §34.14）。V87 で mirt
  （infit / outfit、受験者適合度、テスト情報量）と R の再計算（S-X2、EAPsum、LD、M2、JSI）と照合。
  設計上エラーのまま: 周辺信頼性、合計得点の表、観測得点等化、`project()`、`dif()`。
- [x] バッチ推定によるパラメトリック・ノンパラメトリックなブートストラップ（#181、DESIGN §36）: `FitResult.bootstrap()`、
  `BootstrapResult`（反復ごとの推定値、ブートストラップ SE、パーセンタイル区間、`statistic(fit, data)` とそのブートストラップ
  p 値）。V64: mirt の `boot.mirt()` とモンテカルロ誤差の範囲で一致、ブートストラップ M2 検定の第 1 種の誤りの研究。
- [x] 一般の Wald 検定とプロファイル尤度区間（#182、DESIGN §37）: `FitResult.wald()`（線形・非線形）、
  `FitResult.profile_ci()`、`FitResult.free_parameter_names`。V65 で mirt の `wald()` と `PLCI.mirt()` と照合。
- [x] Lagrange 乗数（スコア）検定（#183、DESIGN §38）: 固定パラメタと等値の解放についての `FitResult.lagrange()`
  （スコア全体。Holm / BH）。V66 で mirt の部品から組み立て直した値と照合（mirt の `lagrange()` は誤り）。
- [x] 標本ウェイトとクラスタのもとでのデザインベースのブートストラップ（#217、DESIGN §36.8）:
  `bootstrap(..., kind="nonparametric", weights=, cluster=)`（Rao–Wu–Yue のリスケーリング・ブートストラップ）。V91 で
  survey の `subbootweights()` の乗数による mirt の再推定とすべての反復を照合し、情報のある 2 段抽出の繰り返し標本で
  確かめる。
- [x] 標本ウェイトとクラスタのもとでのプロファイル区間とスコア検定（#217、DESIGN §37.8、§38.8）: 閾値を Rao–Scott の
  デザイン効果で尺度調整する `profile_ci()` と、デザインベースの分散を使う一般化スコア検定としての `lagrange()`。V92 で
  R での再計算（mirt の `survey.weights` による再推定、numDeriv のスコアとヘッセ行列）と照合。
- [x] 項目デザイン（#184、DESIGN §39）: `Model.with_item_design()`（Rasch の切片の LLTM、2PL の切片または傾き）、
  `FitResult.item_design`。単一群・1 因子。JSON は後で。V67 で TAM と照合（SE は数値 Hessian で。TAM の値は違う）。
- [x] 項目デザインの第 2 段階（#184、DESIGN §39）: `(item, param)` を索引とするデザインで、PCM / GPCM / GRM の
  カテゴリ切片（LPCM）と複数のパラメタを同時に構造化できる。JSON の保存と読み込み（スキーマ 14）。V68 で TAM と照合
  （PCM、GPCM、傾きと切片の同時。GRM は等値制約で）。残り: 多母集団・
  多因子、ウェイト、複数の初期値、加速 EM。
- [x] 項目デザインの第 3 段階（#184、DESIGN §39.9）: 多母集団（係数は群に共通で、群をつなぐ）、多因子、bifactor と
  two-tier。識別の検査はデザインが位置を固定する場合を扱う。V79 で TAM と照合（2 群の Rasch と 2PL、2 次元）。
  残り: ウェイト、複数の初期値、加速 EM。
- [x] 項目デザインの第 4 段階（#184、DESIGN §39.10）: 標本ウェイト、`se="sandwich"`（`cluster=` も）、
  `se="crossprod"`。V80 で TAM の `pweights` と照合。残り: 複数の初期値、
  加速 EM。
- [x] 項目デザインの第 5 段階（#184、DESIGN §39.11）: `fit(n_starts > 1)` と `BAEM(squarem=True)`（単体テストで
  そのままの EM と比べる）。Anderson 加速と `float32` のウォームアップは未対応のまま。
- [x] 残差依存コピュラ（DESIGN §40.1〜40.7）: `Model.with_copula()`、`flexpyirt.copulas`（`Frank`、`CookJohnson`、
  `BoundaryMixture`）、`FitResult.copulas`。単一群・1 因子・`Normal` の潜在分布・2 値項目から始める。Hessian / Oakes の SE、
  EAP / MAP。局所独立を仮定する下流の機能はエラー。V71 で sirt の `rasch.copula2()` に照合（R の `copula` パッケージとの
  比較は未実施。DESIGN §40.9）。
  多値項目、`GumbelHougaard`、多母集団、JSON、推定結果からのシミュレーションも対応（R の参照は 2 値・単一群のみ）。
  スコア（MAP / ML / WLE / PV / EAPsum）、合計得点表、テスト情報量と信頼性、ブートストラップも対応（全パターンの列挙と比較）。
  適合度（S-X2、受験者適合度、M2、局所依存）、得点分布を使う等化と分類、プロファイル尤度区間、Lagrange 乗数検定、頑健 SE も対応。
  項目情報量、JSI、等化得点の標準誤差、`Model` からのシミュレーション（`dependence=`）も対応済み（V82: 項目情報量は mirt の `iteminfo()`、テスト情報量は R での独立な計算と照合。DESIGN §40.9）。
  組み合わせ（DESIGN §40.3、V83、#216）: すべての潜在分布（`EmpiricalHistogram`、`DavidianCurve`、`NormalMixture`）、
  項目やテストレットをまたぐパラメタの共有（`equal_across_items()`、テストレットをまたぐ `free_id`、共通の `delta`）、
  多次元モデル（`with_factors`。`with_bifactor` / `with_two_tier` は各テストレットが 1 つの特殊因子の中に収まる場合）。
  `with_factors` では EAP / MAP / ML / WLE / PV のスコアとテスト情報量も対応。V83 でパターンの対数尤度を R の独立な
  実装と照合し、推定は直接計算と比べる。
- [ ] 残差依存コピュラの次の段階（DESIGN §40.3）: $\delta$ への事前分布、潜在回帰、項目デザイン、テストレットのある
  多次元モデルでの S-X2・M2・局所依存。
- [x] 因子コピュラの項目モデル（DESIGN §40.8）: `flexpyirt.factor_copula.FactorCopula(n_categories, link=)`。2 変量正規・
  Frank・Gumbel・生存 Gumbel のコピュラで潜在変数と結ぶ。段階 1 は 1 因子（2 因子と `"t"` リンクは下の段階 3）。公開の拡張の契約だけで実装（コアは変えない）。
  利用者向け文書（ガイド、API リファレンス、理論、機能一覧、精度）に載せている。トップレベルからは再公開しておらず、
  再公開するかは未決（オーナーが決める）。V72 で FactorCopula の `mle1factor()` と照合。
  #216 の段階 3（`Model.with_factors(..., correlated=False)` による 2 因子と、$\nu$ を固定した
  `"t"` リンク）は実装済みで、V96 で FactorCopula の `mle1factor()` / `mle2factor()` と照合した。
- [x] 射影 IRT（`project()`）: 双因子・2 層・確認的モデルの 1 つの因子への 1 次元モデル。MML-PIRT（Chalmers, Falk &
  Reise, 2026。2PL と GRM の項目。Oakes・complete・Hessian の SE）または Ip (2010) と Stucky et al. (2013) の閉じた式
  （デルタ法の SE）。V61 で mirt `pirt()` と照合。
- [x] 射影 IRT の項目モデルの拡張（#173、DESIGN §32.1）: 3PL・4PL はどの方法でも `g`・`u` を親モデルの推定値のままにする。
  GPCM・名義・ユーザー定義の項目は MML だけ。Rasch と PCM は拒否。V61c–e で mirt `pirt()` と照合（3PL は `pars` で `g` を
  固定、GPCM、名義）。
- [x] 重み付き推定の射影（#173、DESIGN §32.2）: `project(..., weights=)` に親モデルと同じウェイトを渡す（和で確認）。E 表・
  目的関数・対数尤度を重み付きにする。MML の SE は `fit(..., weights=)` と同じく警告。V61f で mirt `pirt(survey.weights = )`
  と照合。

## 探索的 MIRT と回転（DESIGN §41）
2026-12-01 に実装。各項目は照合が夜間の CI で通ったらチェックを付ける。
- [x] 探索的モデルの指定: `Model.with_exploratory_factors(n_factors, *, anchors=None)`（mirt と同じく最後の項目を
  アンカーにする階段形の識別、潜在分布は $N(\mathbf 0,\mathbf I)$）。初期値はポリコリック相関と ULS の EFA から。
  項目は 2PL / GRM / GPCM。傾きの列和が正になるよう鏡映し、弱いアンカーには警告。JSON スキーマ 15。
- [x] 直積格子での $D=2,3$ の回転前の探索的推定。V75 で mirt `mirt(data, D)` と照合（推定値、対数尤度、Oakes の SE、
  EAP）。
- [x] JAX による解析的回転: `flexpyirt.rotate()`（GPA と Newton 法による仕上げ。varimax、quartimax、oblimin /
  quartimin、geomin、promax、部分指定を含む target。ランダム始点）。V76a で固定した負荷量行列について GPArotation と
  照合。
- [x] 回転した結果: `FitResult.loadings(rotation=)`、`FitResult.rotate()`（回転後の同値なモデル。得点やほかの
  メソッドに使う）、`summary(rotation=)`。V76b で mirt の `summary(rotate = )`、`coef(rotate = )`、
  `fscores(rotate = )` と照合。
- [x] 1 段の QMC による $D=4,5$（潜在分布が固定なので 1 段目は不要）。V75 の 4 因子のケースを $11^4$ 格子での mirt の
  EM と照合。
- [x] 回転後の負荷量・因子間相関・傾きの標準誤差（陰関数微分とデルタ法）。V77 で R の数値的なデルタ法と照合。回転
  全体の差分との単体テスト。
- [x] 6〜9 因子の適応型 QMC（`Quadrature.adaptive_qmc()`。Laplace で中心を置いたパターンごとの Sobol 点、段ごとに
  L-BFGS。検討は `studies/adaptive_qmc_study.py`）。V78: 6 因子の厳密な分解、2 因子の Gauss–Hermite との照合、
  6 因子の探索的モデルの mirt MH-RM との照合。
- [x] 1 群を超える適応型 QMC（#215）: 平均・分散・相関が自由な多母集団、事前分布と境界、項目間で共有するパラメタ、
  複数の初期値、ウェイトとクラスター（`se="sandwich"` / `"crossprod"`）、MAP / ML / WLE / PV の得点。V89 で mirt の細かい
  格子の EM と、Gauss–Hermite 格子の BA-EM と照合。
- [x] 3PL、4PL、名義反応の項目による探索的モデル（#215。名義反応の負荷量は mirt の得点関数の再尺度化に合わせる）。
  V88 で mirt `mirt(data, 2, itemtype = )` と照合（推定値、対数尤度、Oakes の SE、回転した負荷量、3PL の回転した
  傾きと EAP。4PL は mirt の EM が最大値の手前で止まるので対数事後で比べる）。
- [x] `compare_fits()` は、因子数の違う探索的モデルの尤度比検定が $\chi^2$ に従わないことを警告する（§41.8）。

## MH-RM 推定（DESIGN §42）
各項目は、その照合が夜間の CI で通ったらチェックする。
- [x] `fit(..., method=MHRM(), key=)`: mirt の 3 段と既定値に合わせた Metropolis–Hastings Robbins–Monro（Cai, 2010）。
  1 群の多次元正規モデル（探索的・確認的。潜在相関は自由でもよい）、2PL・GRM・GPCM 項目。標準誤差は推定値での
  サンプラーによる Louis の情報量から。結果の対数尤度・採点・その他の機能は決定的な求積（直積格子、QMC、$D\ge6$ では
  適応型 QMC）上で。V74（$D=2$ で BA-EM との一致、$D=6$ で厳密な分解、V78c の 6 因子の探索的 2PL と 3 因子の確認的
  GRM で mirt MH-RM と比較）。
- [x] MH-RM の推定結果での `bootstrap()` と `profile_ci()`（#217、DESIGN §42.9）: 反復はキーを引き継いで MH-RM で推定
  し直し、プロファイルは結果の求積上で BA-EM で求める。V93（プロファイルが BA-EM の推定結果のものと一致、MH-RM の
  ブートストラップを同じ反復の BA-EM の推定と比較）。

- [x] 多母集団の MH-RM（#215。群ごとの項目パラメタと潜在分布）。V90 で mirt `multipleGroup(method = "MHRM")` と EM と
  照合。正規でない潜在分布は対象外のまま（mirt の MH-RM が受け付けず、参照がない）。

## MALA とミニバッチによる確率的最適化（DESIGN §46）
各項目は、照合が夜間の CI で通ってからチェックする。
- [x] `MHRM(sampler="mala")`: 受検者の特性の Metropolis-adjusted Langevin サンプラーを MH-RM の選択肢として加える
  （Oka, Chen & Moustaki, 2025）。V97a（カーネルを式と格子上の事後分布と照合）と V97b（BA-EM との一致）。
- [x] `fit(..., method=SOMALA(batch_size=...), key=)`: MALA の抽出、全受検者またはミニバッチでの前処理つきの
  確率的勾配の更新、Polyak–Ruppert 平均、Louis の SE。対象のモデルは MH-RM と同じ。V97c〜f（$D=2$ で BA-EM、
  $D=6$ で厳密な分解、V74c と V78c の mirt の参照値）。
- [x] 因子数と $N$ を増やしたときの MH-RM との速さの比較（DESIGN §46.9 (g)）。ゲインのスケールとバッチの
  抽出のしかたは決定済み（§46.10、#324）。8 因子、$N=16000$ までは 2026-12-23 に測定した（§46.10）。
- [x] SOMALA の推定結果での `bootstrap()` と `profile_ci()`（DESIGN §46.15）。V97 (g): 反復を同じ行の BA-EM の推定と
  照合、プロファイルが BA-EM の推定結果のものと一致。

## ロバストなリンキング（DESIGN §47）
各項目は、照合が夜間の CI で通ってからチェックする。
- [x] `link(..., method="haebara", loss="power" | "pseudo_huber")`: カテゴリ曲線の差にロバストな損失を掛ける
  Haebara リンキング（He, Cui & Osterlind, 2015; Robitzsch, 2020。Jewsbury et al., 2026 のリンク）。1 因子、
  デルタ法の SE つき。V98a〜d（二乗損失への退化、R で作る参照値、ソース側に重みを掛けた sirt の
  `linking.haebara`、計算し直したリンクとの SE の比較）。
- [x] 共通項目がドリフトするときの定数の回復を二乗損失と比べ、`huber_scale` の既定値を 0.03 に決めた（V98e。
  DESIGN §47.7、§47.8）。`screen_common_items()` のあとの二乗のリンクとも比べた
  （`validation/simulation/robust_linking/`。差が最もはっきりした条件を夜間のテストにした）。
- [x] 複数因子でのロバストな損失。すべての `transformation` とデルタ法の SE つき（V98f。参照実装はないので、独立な再計算、
  退化、数値微分で確かめる。DESIGN §47.8）。
- [x] `screen_common_items(loss=)`: ロバストなリンクから測る共通項目の点検（V98g。DESIGN §47.8）。
- [x] `link_multiple(method="joint_haebara")`: 共通の項目パラメータを自由にした同時 Haebara リンキングとロバストな損失
  （V107、sirt の `linking.haebara`。DESIGN §47.10）。
- [x] 共通項目の重み、`link(method="haebara")` と `link_multiple(method="joint_haebara")` の `item_weights=`
  （V98h、V107。DESIGN §47.10）。
- [x] 較正が発散した共通項目の警告（#397、#403。DESIGN §47 の 26 項）: `link()` と `link_multiple()` は、
  共分散行列が使えない項目や、傾きが段差になった項目の名前を警告する。定数と標準誤差は変えない。
  `screen_common_items()` は各警告を 1 回だけ出す（`tests/test_link_unusable_items.py`、
  `validation/simulation/link_diverged_slopes.py`。参照実装はない）。
- [x] 合意較正の第 2 段階（実験的、`flexpyirt.experimental.consensus_calibration`。DESIGN §47.11〜§47.19）: 各時期の
  2PL の事後ドローを、ロバストな Haebara リンクでドローごとに基準の時期にリンクし（アンカーは R-hat と平均–シグマ法の
  純化でスクリーニング）、$(a, d)$ のガウスで要約し、各時期の事前分布を 1 回だけ数えて結合する（Jewsbury et al., 2026）。
  V102a〜b（結合を NumPy と共役ガウスモデルと、ドローごとのリンクを固定した推定での `link()` と照合）、V102d（アンカーの
  ドリフトのもとでの回復。slow）、V102c（全時期をまとめた多群 Gibbs 推定との一致。研究で、CI では走らせない。平均は一致し、
  リンクの目標の誤差を入れないとアンカーの SD は 15〜25% 小さすぎる。DESIGN §47.20）。
- [x] `consensus_calibration` でのリンクの目標の誤差（`target_uncertainty=True`。DESIGN §47.21）: アンカーと固有の項目の
  SD を、自由なリンクを持つ同時事後分布（V102 e）と、V102c のまとめた推定（研究。SD の比の中央値 1.00〜1.02）と比べる。
- [x] 多群の時期の合意較正（実験的。DESIGN §47.22）。V102f: 2 群の時期 2 つと、まとめた 4 群の Gibbs 推定との
  照合（slow）。
- [x] 段階反応の時期の合意較正（実験的。DESIGN §47.23）: V102g、自由なリンクを持つ同時事後分布およびまとめた Gibbs 推定
  との照合（slow）。
- [x] ずれだけのリンクによる Rasch の時期の合意較正（実験的。DESIGN §47.24）: V102h、ずれを自由にした厳密な同時事後分布
  およびまとめた Gibbs 推定との照合（slow）。
- [x] 途中の時期を経由するリンクを使う合意較正（`link_through=`。実験的。DESIGN §47.25）: V102i、木の形につないだ時期の
  厳密な同時事後分布、および鎖の形の時期をまとめた Gibbs 推定との照合（slow）。
- [ ] 未決（DESIGN §47.18、§47.22）: 合意較正では 3PL の時期。

## ギブスサンプリング（試験的。DESIGN §43）
§43 の項目 9 と V95 が CI で通るまで `flexpyirt.experimental` に置く。
- [x] 段階 A: プロビット 2PL のギブスサンプラー（Albert, 1992）と、位置・尺度の尾根に沿った群移動（Liu & Sabatti,
  2000）と部分的に周辺化した項目の更新（van Dyk & Park, 2008）、分割 $\hat R$ と bulk / tail ESS、素朴な掃引と各移動の同時分布の検定（Geweke, 2004）。V95a で
  `MCMCpack::MCMCirt1d`、V95b で診断を R の `posterior` と照合（どちらも夜間の CI で通過）。
- [x] 混合: 項目ブロックの織り込み（ASIS。`item_step="asis"` を実装済み、効くのは小さな $N$ だけ。DESIGN §43.5）、比較用の項目ブロックの HMC（`item_step="hmc"` を実装済み。移動つきでは掃引あたりの ESS が `"collapsed"` と同じで、秒あたりで速いのはプロビットだけ。DESIGN §43.5）、`studies/gibbs_mixing.py`（各移動の有無での
  秒あたり ESS）。
- [x] 段階 B: Pólya–Gamma のデータ拡大によるロジスティック 2PL / Rasch。2PL は実装済み（`gibbs_logistic_2pl`、
  DESIGN §43.10。PG の抽出は V95d で BayesLogit と照合し、同時分布の検定、回収、V95i での NumPyro の NUTS との照合は夜間の CI で通過）。Rasch も実装済み
  （`gibbs_logistic_rasch`、DESIGN §43.11: 同じ掃引の上の非中心化した共通の傾きの形。各移動の同時分布の検定、回収、
  2PL との一致、V95g での NumPyro の NUTS との照合は夜間の CI で通過）。
- [x] 段階 C: 多因子、多母集団、3PL、段階反応モデル。順序は多群 → 段階反応モデル → 3PL → 多因子（DESIGN §43.12）。
  - [x] 多群（2PL のサンプラーの `group=` / `reference_group=`、DESIGN §43.13）: 母集団の更新と、焦点群の平均と SD を
    一緒に動かす位置・尺度の移動。各移動の同時分布の検定（壊した 2 つの移動を検出）、両方のリンクでの回収、NumPyro の
    NUTS との V95h が夜間の CI で通る。
  - [x] Rasch の多群（`gibbs_logistic_rasch` の `group=` / `reference_group=`、DESIGN §43.21: `fit()` と同じく基準群の
    SD $\tau$ は自由、群の平均と SD は $z$ の尺度に置いてそこに事前分布を置き、$\theta$ の尺度で返す）: 各移動の同時分布の
    検定（壊した 2 つの移動を検出）、両方の項目の更新での回収、NumPyro の NUTS との V95p が夜間の CI で通る。
  - [x] 段階反応モデル（`gibbs_probit_graded`、DESIGN §43.14。プロビット。Albert & Chib, 1993。閾値は傾きと一緒に
    周辺化した更新で。Cowles, 1996。2 値と多値の項目を混ぜられる）: 各移動の同時分布の検定（壊した 2 つの更新を
    検出）、回収、2 値の項目での 2PL のサンプラーとの一致、NumPyro の NUTS との V95j が夜間の CI で通る。
  - [x] 3PL（`gibbs_probit_3pl`、`gibbs_logistic_3pl`、DESIGN §43.15。当て推量の潜在指示変数。Béguin & Glas, 2001;
    Sahu, 2002。$g_j$ にベータの事前分布、$(a_j, d_j, \mathrm{logit}\,g_j)$ の同時の更新）: 各移動の同時分布の検定（壊した
    2 つの更新を検出）、両方のリンクでの回収、$g_j$ を 0 の近くに抑えたときの 2PL との一致、NumPyro の NUTS との
    V95k が夜間の CI で通る。
    1 因子の 3PL では、各掃引でさらに、当て推量の指示変数を積分消去して $\theta_i$ を引き直す（周辺化した受験者の
    更新、DESIGN §43.22、#263。`Moves(marginal_theta=True)`）: #263 の設計で最小の bulk ESS が 28 → 165。同時分布の
    検定で、提案密度を落とした更新を検出し、ESS の遅いテストが夜間の CI で通る。
  - [x] 多因子（2PL と段階反応のサンプラーの `factors=` / `correlated=`、DESIGN §43.16: 確認的なパターン、
    相関行列に LKJ 事前分布を置き偏相関での独立 Metropolis で抽出、相関を固定した因子ごとの尺度の移動。
    直交因子では多群）: 各移動の同時分布の検定と壊した 2 つの更新の検出、回収、1 因子で 1 因子のサンプラーと
    抽出ごとに一致、NumPyro の NUTS との V95l が夜間の CI で通る。探索的モデル
    （次の項目）、当て推量との組み合わせ、相関のある因子の多群は下で加える。
  - [x] 探索的モデル（2PL と段階反応のサンプラーの `factors=K` と `rotation=` / `rotation_options=`、DESIGN §43.17:
    回転不変な事前分布で制約のない傾き、各抽出を主軸へのプロクラステスの後 `flexpyirt.rotate()` で回転し、列の
    順序と符号で揃える）: 回転不変な統計量での同時分布の検定と壊した更新の検出、既知の回転・符号の反転・置換の
    揃え、回転を除いた回収、BA-EM の `loadings()` との一致、NumPyro の NUTS との V95m が夜間の CI で通る。
    多群、当て推量、Rasch の形、ASIS は扱わない。
  - [x] 多因子と当て推量（3PL のサンプラーの `factors=` / `correlated=`、DESIGN §43.18: すべての因子を使う
    指示変数 $W$、$W$ への多因子の掃引、傾きをマスクした $(\mathbf a_j, d_j, \mathrm{logit}\,g_j)$ の同時の更新。
    因子ごとに 3 項目以上）: 各移動、両方のリンク、相関のある因子と直交因子と多群の同時分布の検定と壊した 2 つの
    更新の検出、回収、1 因子で 3PL のサンプラーと抽出ごとに一致、NumPyro の NUTS との V95n が夜間の CI で通る。
    当て推量つきの探索的因子はまだ扱わない。
  - [x] 相関のある因子の多群（`factors=` と `group=`、DESIGN §43.19: 焦点群ごとに因子の平均、SD、LKJ の
    相関行列を持ち、基準群は平均 0、SD 1 で自分の相関行列を持つ。BA-EM と同じ。焦点群の SD と相関の更新は
    防御的混合の提案）: 各移動の同時分布の検定と壊した 2 つの更新の検出、回収、1 群で相関のある因子の
    サンプラーと抽出ごとに一致、NumPyro の NUTS との V95o が夜間の CI で通る。
    当て推量と相関のある因子と多群の 3 つの組み合わせは当面拒否する。
  - [x] 3PL の受検者・項目の同時 HMC（`guessing_step="hmc"`、DESIGN §43.23: 当て推量の指示変数を積分で消した
    $(\boldsymbol\theta, \log\mathbf a, \mathbf d, \mathrm{logit}\,\mathbf g)$ の静的な HMC の遷移 1 回、軌道の長さは
    無作為、そのあと群の移動。1 群・1 因子。明示的に選ぶ）: 両方のリンクで移動ありとなしの同時分布の検定と壊した
    2 つのヤコビアンの検出、両方のリンクでの回収、項目と受検者についての NumPyro の NUTS との V95k が夜間の CI で通る。
    §43.20 の 3PL の設計で、§43.22 の周辺化した受検者ステップつきの
    既定の `"joint"` と比べて、抽出あたり ESS は 2.5〜5 倍、秒あたりではプロビットで 1.7〜2.6 倍、ロジットで 4〜7 倍。
  - [x] 2 値の周辺化した項目更新（1 因子と多因子の 2PL、Rasch）とプロビットの段階反応の周辺化した更新（1 因子と
    多因子）の防御的な提案（DESIGN §43.24）: 条件付き分布の裾から始まった項目がラプラスの正規分布からの提案をすべて棄却し、凍ったままだった（コンセンサス
    較正の研究の併合した推定、PR #321: 最大の R-hat 1.55、混合では 1.009）。3 つの更新の単体テストと slow の通しの
    テストが夜間の CI で通り、通常の初期値から 9 回中 1 回凍った段階反応の更新にも単体テストがある。
    3PL の同時項目更新と周辺化した受検者更新は凍らない（毎回の掃引で別の更新が動かす）。
- [x] 大きな $N$ での BA-EM `fit()` との一致（DESIGN §43.20。Bernstein–von Mises）: 事後平均が推定値から
  0.2 SE（と MCSE の 4 倍）以内、事後 SD が SE から 10%（と MCSE の 4 倍）以内。ロジスティック 2PL、Rasch、
  3PL（サンプラーと同じ事前分布での MAP）と、テスト専用の正規累積の項目モデルに対するプロビット 2PL の多群、
  相関のある因子、プロビットの段階反応モデル。$N$ = 5,000〜10,000（`slow`。夜間の CI で通過）。
  3PL での発見: 項目ブロックは大きな $N$ で混合が遅く（ESS は抽出の 3〜15%。§43.22 の周辺化した受検者ステップの前は 3〜12%）、事後平均は MAP から最大 0.25 SE
  ずれる（歪度）ので、照合は最も弱い。
- [x] ArviZ: 任意依存 `flexpyirt[arviz]` による `GibbsResult.to_inference_data()`（DESIGN §43.7。ArviZ 0.x では
  `az.InferenceData`、1.x では `xarray.DataTree`）。上のすべての変種で、往復と、`az.summary` / `az.rhat` / `az.ess` と
  DESIGN §43.8 の診断の一致が夜間の CI で通る（ArviZ 1.x の tail ESS は `stats.ci_prob` を 0.95 にする）。

## 階層的な項目事前分布と合意（試験的。DESIGN §49）

- [x] `gibbs_probit_2pl` / `gibbs_logistic_2pl(..., item_covariates=)` の、項目共変量つきの階層的な項目事前分布
  $(\log a_j,b_j)\sim N(\mathbf B^\top\mathbf x_j,\boldsymbol\Sigma)$（1 群、1 因子、collapsed の項目ステップ）: 同時分布の
  検定、回復、NUTS との比較（V101 a–c。`slow`。夜間の CI で通過）。
- [x] `flexpyirt.experimental.population` の、項目の母集団のリンク、対数 Cholesky 平均、ガウスの結合（V101 d–f。
  夜間の CI で通過）。
- [x] `consensus_population`: 共通項目のある 3 時期をプールした推定 1 回と比べる。母集団で各項目を 1 回にする方法
  （`population="items"`）は一致し、論文の結合は過信（V101 g。`slow`。夜間の CI で通過）。
- [x] 段階 2 のドローごとのリンクを `consensus_population(..., links=link_periods(...))` に渡し、リンクの不確かさを
  伝える（DESIGN §49.14）: 自由なリンクを持つ同時事後分布と比べる（V101 h）。

## 群の潜在分布への事前分布（DESIGN §53）

- [x] 段階 1: `Model.latent_prior(mean=, covariance=)` と `InverseWishartPrior`。1 次元の平均と分散、因子が 2 つ以上のモデルの
  平均（V106）。
- [ ] 段階 2: 因子が 2 つ以上のモデルの共分散行列（`CovariancePriorBlock`）。

## モデル評価指標（DESIGN §54、#400）

- [x] 段階 1（周辺最尤推定）: `FitResult.person_loglik()`（人ごとの対数周辺尤度。多母集団、経験ヒストグラム、潜在回帰）と、
  `aic`・`bic` に並ぶ `FitResult.sabic`・`hq`。情報量規準の定義は 1 か所にまとめる。ベクトルを独立な NumPy の求積と照合し、
  求積点数についての収束を確かめ、1 つの推定結果の規準を mirt の `anova()` と照合する（V109。mirt との照合は夜間 CI で
  通っている）。
- [x] 段階 2（Gibbs、試験的）: `GibbsResult.person_loglik()`（ドロー × 人の対数周辺尤度。`pattern_loglik` をバッチごとに
  ドロー方向に写す。すべてのサンプラーとオプション、3 因子まで）、`waic()` と `psis_loo()`（NumPy）、
  `GibbsResult.to_inference_data(data)` の `log_likelihood` グループ。行列を独立な NumPy の求積と、`waic()` を式と、
  `psis_loo()` を ArviZ と照合し、MML 推定との目安チェックをする（V110。slow ティアは夜間 CI で通っている）。未実装:
  issue の任意項目である、人ごとに中心化・スケーリングする適応型の格子と、「後回し」の項目（ブリッジサンプリングによる
  ベイズファクター、4 因子以上の格子、混合 IRT）。
- [ ] 追加の規準（DESIGN §54.9）。段階 3a は承認されて実装済み。段階 3b と 3c は提案で、決まっておらず、実装も
  していない。どれも周辺尤度を使い、単位は受検者とする。
  - [x] 段階 3a（ドロー × 人の行列から計算。DESIGN §54.9.10）。実装済みで、夜間 CI を通過
    （2026-12-30）。両方の罰則を返す周辺 DIC
    （`dic()`。$p_V$ はドローから、$p_D$ と 2 つの DIC（$D(\bar{\boldsymbol\eta})+2p$）は
    `GibbsResult.person_loglik_at_mean()` の代入点を使う。`dic_v` は 2026-12-31 から Gelman et al., 2014 と bleval の
    形）、モデル間の elpd の
    差とその標準誤差、スタッキングと pseudo-BMA+ の重み（`compare_elpd()`、`stacking_weights()`、
    `pseudo_bma_plus_weights()`）、ドロー数に応じたパレート $\hat k$ の閾値（`pareto_k_threshold()`、
    `PsisLooResult.pareto_k_threshold`）。差・重み・閾値は ArviZ と照合する。DIC は、直接計算した式、および正則な
    2PL でのパラメタ数と AIC と比べ（V111）、同じドローで R パッケージ bleval と照合する（ロジスティック 2PL と
    Rasch。V111 (g)）。
  - [ ] 段階 3b: ドローに対する対数事前密度の関数と、潜在変数を積分消去した構造パラメタのブリッジサンプリングによる
    対数周辺尤度（ベイズファクター）。
  - [ ] 段階 3c: WBIC。焼きなました*周辺*事後分布（$\beta=1/\log N$）のサンプラーが要るが、Gibbs サンプラーからは
    作れない。求積による尤度に対する HMC を使い、熱力学的積分で検算する。

## 継続的な作業
- [ ] GitHub 上の最新の R mirt で照合し、参照値を定期的に確認する（#74）。
  参照値は mirt 1.49.4 に更新済み（#355）。作り直した週次チェックが GitHub で通るまで未完了とする（#307）。
- [x] ユーザー定義の項目モデルの公開拡張 API と docs の例（#86）: `ItemModel` / `ItemKernel` の契約、JSON 用の
  `register_item_model`、ガイドの 2PL の実例（DESIGN §20）。2PL / GRM の再実装は組み込みと機械精度で一致する。
- [x] CI のフルティアを所要時間のほぼ等しい 6 シャードに分割（`tests/durations.json`）。ジョブのタイムアウト
  （240 分）とテストごとのタイムアウト（`pytest-timeout`）を設け、`develop` の夜間実行とリリース PR で走らせる
  （#272、`.github/workflows/ci.yml`）。上で「夜間の CI で通ったら」と待っているチェックは、フルティアが通ったときに付ける。
  直近の見直しは 2026-12-25。2026-12-24 の夜間実行（`ef3d565`、5,006 件通過、1 件スキップ: `develop` にない文書のページ）と
  照合した。DESIGN §54 の 2 項目と診断の図（V108）の項目は 2026-12-28 に、2026-12-27 の夜間実行（`fd7579e`）と照合して
  チェックを付けた。このとき、ほかの項目は見直していない。
- [x] $\boldsymbol\theta$ に線形な項目モデル（1 群、欠測なし）の、期待度数の表を使わない EM（#283、DESIGN §4.2、V104）。
- [x] `Quadrature.qmc()` での 6 因子（16,384 点以上。#283、DESIGN §31 の 10 項、V105）。
- [x] 警告が利用者の呼び出しの行を指す（#412、#414。DESIGN §44 の 7 項）: すべてのモジュールが `warn_user()` で
  警告する。例外はフレーム数を数える `method.py`（`tests/test_warning_locations.py`、
  `tests/test_link_unusable_items.py`）。2026-12-28 に実装し、slow を含むテストが
  夜間の CI で通った（2026-12-30）。
- [ ] 組み込みでないモデルの照合済みの例（GGUM を mirt の `itemtype = "ggum"` と照合、V44 など）。新しい項目モデルは
  本体に組み込まず、このように追加する。
- [x] flexpyctt: 古典的項目分析（キーによる採点、項目統計量、α / ω、選択肢分析。#101）。V46 で psych・ltm・polycor
  と照合済み。
