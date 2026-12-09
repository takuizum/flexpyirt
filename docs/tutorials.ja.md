# チュートリアル

[English](tutorials.md) | 日本語

分析の目的ごとにまとめたノートブックである。どれも公開データから始めて、手順と結果を 1 つずつ説明している。手元に何も
インストールせずに Google Colab で動く（最初のセルが flexpyirt をインストールする）。ノートブックは別のリポジトリ
[flexpyirt-tutorials](https://github.com/takuizum/flexpyirt-tutorials) に置いてあり、GitHub 上では実行しなくても結果が表示される。

| チュートリアル | 内容 | データ | 開く |
|---|---|---|---|
| [0. クイックスタート](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/00_quickstart.ja.ipynb) | データの読み込み、2PL モデルの推定、項目パラメータ、項目特性曲線とテスト情報量、得点、推定結果の保存 | LSAT 第 6 セクション: 1000 人、5 項目（Bock & Lieberman, 1970） | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/00_quickstart.ja.ipynb) |
| [1. テスト開発の事前分析](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/01_test_development.ja.ipynb) | 正答キーによる選択肢の採点、古典的項目分析、α と ω、選択肢（誤答選択肢）の分析、テトラコリック相関、平行分析、次元性のレポートと DETECT | ICAR: 1525 人、多肢選択式 16 項目（psychTools の `iqitems`） | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/01_test_development.ja.ipynb) |
| [2. 2 値項目のモデル選択](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/02_dichotomous_models.ja.ipynb) | Rasch、2PL、当て推量に事前分布を置いた 3PL、$M_2$、S-X2 と infit / outfit、項目特性曲線と観測比率、Q3・LD $X^2$・ジャックナイフ傾き指標、局所依存が 3PL の傾きを大きくすること | 正誤で採点した ICAR（psychTools の `ability`） | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/02_dichotomous_models.ja.ipynb) |
| [3. 多値項目のモデル](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/03_polytomous.ja.ipynb) | PCM・GPCM・GRM・名義反応モデル、入れ子のモデルと入れ子でないモデルの比較、GPCM の閾値の逆転の読み方、名義反応モデルのカテゴリ得点によるカテゴリの順序の確認、カテゴリ反応曲線・情報量・信頼性、回答の少ないカテゴリをまとめる影響、S-X2 | `bfi` の誠実性尺度: 2800 人、6 段階の 5 項目（psych） | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/03_polytomous.ja.ipynb) |
| [4. 得点化と結果の報告](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/04_scoring_and_reporting.ja.ipynb) | 欠測のあるデータでの EAP・MAP・ML・WLE、推算値、合計得点から報告用の尺度への換算表、信頼性と条件付き標準誤差、水準判定の正確さと一貫性、受検者適合度 | 正誤で採点した ICAR、1525 人全員 | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/04_scoring_and_reporting.ja.ipynb) |
| [5. 特異項目機能（DIF）の分析](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/05_dif.ja.ipynb) | Mantel–Haenszel 法とロジスティック回帰、アンカーを純化する多母集団 IRT のスクリーニング、効果量と DTF、群ごとの項目特性曲線、アンカーのスコア検定、DIF が群の平均の比較をどう変えるか | 言語的攻撃性: 316 人、24 項目、性別で比較（lme4 の `VerbAgg`） | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/05_dif.ja.ipynb) |
| [6. 調査データの分析](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/06_survey_data.ja.ipynb) | 学校から抽出した生徒のクラスタロバストな標準誤差、大問の中の局所依存、背景変数による潜在回帰、背景変数を条件にした推算値としない推算値、推算値による回帰分析と Rubin の規則による統合 | PISA 2009 の数学（オーストリア）: 51 校の 565 人、11 項目（sirt の `data.pisaMath`） | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/06_survey_data.ja.ipynb) |
| [7. リンキングと等化](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/07_linking_equating.ja.ipynb) | 別々に推定した 2 つのフォームの Stocking–Lord 法と Haebara 法によるリンキング、共通項目のドリフトの点検、2 群の同時推定、標準誤差つきの IRT 真値等化と IRT 観測得点等化、14 のフォームの一括リンキングと連鎖リンキング | TIMSS 2007 の数学（ロシア）: ランダムに割り当てた 14 冊子に答えた中学 2 年生 4472 人（sirt の `data.timss07.G8.RUS`） | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/07_linking_equating.ja.ipynb) |
| [8. 項目バンクと FIPC](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/08_item_bank_fipc.ja.ipynb) | 項目バンクの作成と CSV での保存、新しいフォームの固定項目パラメータ較正、単独の推定とリンキングとの比較、固定した項目の点検、項目ごとの点検では見つからないブロック全体のずれ、新しい項目のバンクへの追加 | TIMSS 2007 の数学（ロシア、チュートリアル 7 と同じ） | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/08_item_bank_fipc.ja.ipynb) |
| [9. 多次元モデルと双因子モデル](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/09_multidimensional.ja.ipynb) | 項目の種類ごとの局所依存、確認的な 3 因子モデル、双因子モデル（特殊因子が推定できない例を含む）、標準化負荷量と説明共通分散、局所依存を考えたときと考えないときの得点の標準誤差、射影 IRT | ICAR の 4 種類 16 項目（チュートリアル 2、4 と同じ） | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/09_multidimensional.ja.ipynb) |
| [10. 正規分布でない潜在分布](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/10_nonnormal_latent.ja.ipynb) | 床効果の強い尺度、経験的ヒストグラム、Davidian 曲線（次数を AIC・BIC で選ぶ）、複数の初期値による正規混合分布、推算値で見る潜在分布の形、項目パラメータと分布の端の得点への影響 | Motivational State Questionnaire の否定的感情の 10 語（0〜3）に答えた 2975 人（psychTools の `msqR`） | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/10_nonnormal_latent.ja.ipynb) |
| [11. 制約、LLTM、自作のモデル](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/11_constraints_lltm_custom.ja.ipynb) | 項目の特徴とその交互作用で困難度を表す LLTM、共通の傾きと Rasch モデルの同等性、パラメータ表で書く制約、制約の尤度比検定、Python で書いた正規オージャイブモデル | 言語的攻撃性の質問紙（チュートリアル 5 と同じ） | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/11_constraints_lltm_custom.ja.ipynb) |
| [12. 統計的推測とシミュレーション](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/12_inference_simulation.ja.ipynb) | Oakes・サンドイッチ・外積の標準誤差、線形・非線形の仮説の Wald 検定と尤度比検定、プロファイル尤度の信頼区間、パラメトリック・ノンパラメトリックなブートストラップと $M_2$ のブートストラップ検定、標本の大きさ・推定の失敗・被覆率のシミュレーション | LSAT6（チュートリアル 0 と同じ） | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/12_inference_simulation.ja.ipynb) |
| [13. テストレット](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/13_testlets.ja.ipynb) | 大問の中と大問の間の残差相関、3 項目では特殊因子の傾きが推定できない双因子モデル、特殊因子の傾きを等しくしたテストレットモデル、得点・標準誤差・信頼性への影響、テストレットを多値項目として扱う方法、1 次元モデルが信頼性をどれだけ高く見積もるかのシミュレーション | PISA 2009 の読解、オーストリア: 623 人、4 つの大問の 12 項目（sirt の `data.pisaRead`） | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/13_testlets.ja.ipynb) |
| [14. 当て推量と事前分布](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/14_priors_guessing.ja.ipynb) | 混合形式のモデル（多肢選択は 3PL、記述式は 2PL）、最尤推定での下側漸近線の境界解、選択肢の数に応じたベータ事前分布とその強さ、最尤推定で曲線がゆがむ項目、低い得点の標準誤差、回復のシミュレーション、事前分布つきの 4PL | TIMSS 2007 の数学、ロシア（チュートリアル 7 と同じ） | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/14_priors_guessing.ja.ipynb) |
| [15. テストの組み立てと判定の精度](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/15_test_assembly.ja.ipynb) | 基準点での項目情報量、内容領域の配分を守った 20 項目のテスト（基準点に集める・無作為・maximin）、Rudner と Lee の方法による判定の精度と一致性とシミュレーションによる確認、テストの長さと精度、並行テスト | TIMSS 2007 の数学、ロシアから作った項目バンク（チュートリアル 7 と同じ） | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/15_test_assembly.ja.ipynb) |

英語版のノートブックもある:
[0](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/00_quickstart.ipynb)、
[1](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/01_test_development.ipynb)、
[2](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/02_dichotomous_models.ipynb)、
[3](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/03_polytomous.ipynb)、
[4](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/04_scoring_and_reporting.ipynb)、
[5](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/05_dif.ipynb)、
[6](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/06_survey_data.ipynb)、
[7](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/07_linking_equating.ipynb)、
[8](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/08_item_bank_fipc.ipynb)、
[9](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/09_multidimensional.ipynb)、
[10](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/10_nonnormal_latent.ipynb)、
[11](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/11_constraints_lltm_custom.ipynb)、
[12](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/12_inference_simulation.ipynb)、
[13](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/13_testlets.ipynb)、
[14](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/14_priors_guessing.ipynb)、
[15](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/15_test_assembly.ipynb)。

- データはノートブックの実行時にダウンロードする。LSAT6、`bfi`、`VerbAgg` は
  [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/) から、ICAR と `msqR` のデータは psychTools パッケージの CRAN の
  ミラーから（[pyreadr](https://pypi.org/project/pyreadr/) で読む）、PISA と TIMSS のデータは sirt パッケージの CRAN の
  ミラーから（[rdata](https://pypi.org/project/rdata/) で読む）取得する。読むためのパッケージは最初のセルが
  インストールする。flexpyirt には同梱していない。
- チュートリアル 1、2、4 は 1 つのテストを、生の回答から報告する得点までたどる。ただし、どのノートブックも単独で動く。
- Colab の CPU で、それぞれ 1 分から数分で終わる。大半は、初めて推定するときにモデルをコンパイルする時間である。
- [ケーススタディ](case-studies.ja.md)ではほかに 2 つのデータを最初から最後まで分析している。関数ごとの詳しい説明は
  [ユーザーガイド](guide.ja.md)にある。

## 文献

- Bock, R. D., & Lieberman, M. (1970). Fitting a response model for *n* dichotomously scored
  items. *Psychometrika*, 35(2), 179–197.
- Bradlow, E. T., Wainer, H., & Wang, X. (1999). A Bayesian random effects model for testlets. *Psychometrika*,
  64(2), 153–168.
- Condon, D. M., & Revelle, W. (2014). The International Cognitive Ability Resource: Development and
  initial validation of a public-domain measure. *Intelligence*, 43, 52–64.
- De Boeck, P., & Wilson, M. (Eds.). (2004). *Explanatory item response models: A generalized linear
  and nonlinear approach*. Springer.
- Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.
- Fischer, G. H. (1973). The linear logistic test model as an instrument in educational research. *Acta
  Psychologica*, 37(6), 359–374.
- Gibbons, R. D., & Hedeker, D. R. (1992). Full-information item bi-factor analysis. *Psychometrika*, 57(3),
  423–436.
- Goldberg, L. R. (1999). A broad-bandwidth, public domain, personality inventory measuring the
  lower-level facets of several five-factor models. In I. Mervielde, I. Deary, F. De Fruyt, &
  F. Ostendorf (Eds.), *Personality psychology in Europe* (Vol. 7, pp. 7–28). Tilburg University Press.
- Ip, E. H. (2010). Empirically indistinguishable multidimensional IRT and locally dependent unidimensional item
  response models. *British Journal of Mathematical and Statistical Psychology*, 63(2), 395–416.
- Kim, S. (2006). A comparative study of IRT fixed parameter calibration methods. *Journal of Educational
  Measurement*, 43(4), 355–381.
- Kolen, M. J., & Brennan, R. L. (2014). *Test equating, scaling, and linking* (3rd ed.). Springer.
- Lord, F. M. (1952). *A theory of test scores* (Psychometric Monograph No. 7). Psychometric Society.
- Mislevy, R. J. (1984). Estimating latent distributions. *Psychometrika*, 49(3), 359–381.
- Mislevy, R. J. (1986). Bayes modal estimation in item response models. *Psychometrika*, 51(2), 177–195.
- OECD. (2012). *PISA 2009 technical report*. OECD Publishing.
- Reise, S. P. (2012). The rediscovery of bifactor measurement models. *Multivariate Behavioral Research*, 47(5),
  667–696.
- Revelle, W. (2024). *psych: Procedures for psychological, psychometric, and personality research*
  [R package]. <https://CRAN.R-project.org/package=psych>
- Revelle, W. (2024). *psychTools: Tools to accompany the 'psych' package for psychological research*
  [R package]. <https://CRAN.R-project.org/package=psychTools>
- Revelle, W., & Anderson, K. J. (1998). *Personality, motivation and cognitive performance* (Final report to the
  Army Research Institute on contract MDA 903-93-K-0008). Northwestern University.
- Robitzsch, A. (2024). *sirt: Supplementary item response theory models* [R package].
  <https://CRAN.R-project.org/package=sirt>
- van der Linden, W. J. (2005). *Linear models for optimal test design*. Springer.
- Watson, D., Clark, L. A., & Tellegen, A. (1988). Development and validation of brief measures of positive and
  negative affect: The PANAS scales. *Journal of Personality and Social Psychology*, 54(6), 1063–1070.
- Woods, C. M. (2007). Empirical histograms in item response theory with ordinal data. *Educational and
  Psychological Measurement*, 67(1), 73–87.
- Woods, C. M., & Lin, N. (2009). Item response theory with estimation of the latent density using Davidian curves.
  *Applied Psychological Measurement*, 33(2), 102–117.
