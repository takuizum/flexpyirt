# flexpyirt の引用

[English](citation.md) | 日本語

論文・報告書・学位論文で flexpyirt を使ったときは、ソフトウェアを引用し、使った版を書いてほしい。
1.0.0 より前は版によって結果が変わることがあるので、版を書くことで解析を再現できるようになる。

```bash
python -c "import flexpyirt; print(flexpyirt.__version__)"
```

引用情報はリポジトリの [`CITATION.cff`](../CITATION.cff) にある。GitHub ではサイドバーの
「Cite this repository」から APA 形式や BibTeX で書き出せる。

## 引用の例

APA 形式（`X.Y.Z` は使った版に置き換える）:

> Itamiya, T. (2026). *flexpyirt: Item response theory estimation in Python, built on JAX*
> (Version X.Y.Z) [Computer software]. https://github.com/takuizum/flexpyirt

BibTeX:

```bibtex
@software{flexpyirt,
  author  = {Itamiya, Takumi},
  title   = {{flexpyirt}: Item response theory estimation in {Python}, built on {JAX}},
  year    = {2026},
  version = {X.Y.Z},
  url     = {https://github.com/takuizum/flexpyirt},
  license = {MIT}
}
```

## 手法と関連ソフトウェア

ソフトウェアの引用は、どのプログラムで計算したかを示すものである。解析で使った手法の文献も引用してほしい。例:

- Bock, R. D., & Aitkin, M. (1981). Marginal maximum likelihood estimation of item parameters:
  Application of an EM algorithm. *Psychometrika*, 46(4), 443–459.
- 使ったモデル・標準誤差・適合度指標・リンキング法について、[理論](theory.ja.md)と
  [API リファレンス](reference.ja.md)に挙げている文献。

flexpyirt は R の mirt パッケージと数値照合している（[精度と検証](accuracy.ja.md)）。その一致に触れるときや、
両者の結果を比べるときは mirt も引用してほしい。

- Chalmers, R. P. (2012). mirt: A multidimensional item response theory package for the R
  environment. *Journal of Statistical Software*, 48(6), 1–29.

[flexpyctt](https://pypi.org/project/flexpyctt/) から再公開しているポリコリック相関、次元性の診断、古典的項目分析を
使ったときは、flexpyctt も同じように、その版とともに引用できる。
