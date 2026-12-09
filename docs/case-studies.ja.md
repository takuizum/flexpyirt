# ケーススタディ

[English](case-studies.md) | 日本語

公開データを、回答の読み込みから得点の推定まで分析した 2 つの例である。どちらも Jupyter ノートブックで、手元に何も
インストールせずに Google Colab で動く（最初のセルが flexpyirt をインストールする）。ノートブックは別のリポジトリ
[flexpyirt-tutorials](https://github.com/takuizum/flexpyirt-tutorials) に置いてあり、GitHub 上では実行しなくても結果が表示される。

| ケーススタディ | データ | 内容 | 開く |
|---|---|---|---|
| [LSAT 第 7 セクション](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/lsat7.ja.ipynb) | 1000 人、2 値項目 5 つ（Bock & Lieberman, 1970） | 古典的な項目統計、Rasch モデルと 2PL モデルとその尤度比検定、推定値と標準誤差を R の mirt と並べた比較（$10^{-9}$ 程度まで一致）、S-X2 による項目適合度、$M_2$、局所依存、項目特性曲線・テスト情報量・Wright マップ、合計得点の換算表と EAP 得点 | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/lsat7.ja.ipynb) |
| [性格尺度](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/bfi.ja.ipynb) | 2800 人、6 件法の性格項目 25 個（R の psych パッケージの `bfi`）、欠測あり | 25 項目の平行分析、神経症傾向 5 項目への GRM と GPCM、カテゴリ特性曲線・情報量・信頼性、項目適合度と局所依存およびそこから導かれる 2 側面のモデル、男女間の DIF と効果量、神経症傾向と外向性の 2 因子モデル、EAP 得点 | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/takuizum/flexpyirt-tutorials/blob/main/notebooks/bfi.ja.ipynb) |

英語版のノートブックもある:
[LSAT Section 7](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/lsat7.ipynb)、
[a personality scale](https://github.com/takuizum/flexpyirt-tutorials/blob/main/notebooks/bfi.ipynb)。

- LSAT7 のデータは、公表されている解答パターンの表からノートブックの中で作る。`bfi` のデータは psych パッケージのデータを
  [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/) からダウンロードする（flexpyirt には同梱していない）。
- Colab の CPU で、それぞれ 1 分から数分で終わる。大半は、初めて推定するときにモデルをコンパイルする時間である。
- ここで使っている関数の詳しい説明は[ユーザーガイド](guide.ja.md)にある。

## 文献

- Bock, R. D., & Lieberman, M. (1970). Fitting a response model for *n* dichotomously scored
  items. *Psychometrika*, 35(2), 179–197.
- Revelle, W. (2024). *psych: Procedures for psychological, psychometric, and personality
  research* [R package]. Northwestern University. <https://CRAN.R-project.org/package=psych>
