# flexpyirt 設計書（DESIGN）

[English](DESIGN.md) | 日本語

> 状態: ドラフト v0.2（2026-11-20、M1 実装を反映）。実装前の設計。決定事項は「決定」、未確定は §12「未決事項」に置く。

## 1. 目的と非目的

### 目的
- **Bock–Aitkin EM（BA-EM, Bock & Aitkin, 1981）による周辺最尤推定（MMLE）** を中核にした、Python の IRT 推定ライブラリ。
- R `mirt` が実務で担っている以下を、Python らしい API で提供する:
  - 多母集団（multiple-group）同時推定（群間の等値制約・部分アンカー）
  - 固定パラメタ推定（FIPC: fixed item parameter calibration）
  - 潜在分布の柔軟な指定（Normal / Empirical Histogram / Davidian 曲線 / 混合正規）
  - 項目パラメタへの事前分布（Bayes modal = MAP 推定、EM で事後モードを求める）
  - 標準誤差（Oakes 1999 の恒等式を自動微分で）
- JAX による jit・vmap・GPU 対応、自動微分による拡張容易性（新しい項目モデルやリンキング基準を微分を手書きせず追加できる）。

### 非目的（少なくとも v1 では）
- R `mirt` の全機能の網羅。MCEM, CDM, CAT は対象外（探索的 MIRT は §41。6 因子以上も適応型 QMC で扱う。MH-RM は 2 つ目の確率的な推定法として §42。ギブスサンプリングによるベイズ推定は試験的に §43。MALA とミニバッチによる確率的最適化は §46）。
- R の `mirt.model` 文字列構文の再現。
- 速度で mirt（C++）に勝つこと自体。小規模問題では jit のコンパイル時間で負けてよい。売りは「正しさの検証済み」＋「微分可能・拡張可能」。

## 2. レイヤ構成

```
┌──────────────────────────────────────────────────────────────┐
│ ① Spec 層（ユーザーが書く・不変）                              │
│   Model, ItemSpec(TwoPL, GRM, ...), Group, LatentSpec(Normal, │
│   EmpiricalHistogram), Prior, 制約（fix / equal）              │
├──────────────────────────────────────────────────────────────┤
│ ② Compile 層（Python・検証）                                   │
│   Spec + Data → ParameterTable（mirt の pars='values' 相当）   │
│   → FreeMap（自由パラメタベクトル ⇄ 全パラメタの写像）          │
│   → 反応パターン圧縮・パディング・識別性チェック                 │
├──────────────────────────────────────────────────────────────┤
│ ③ Core 層（純粋 JAX・jit）                                     │
│   e_step, m_step_items, m_step_latent, em_loop(lax.while_loop) │
│   squarem, oakes_information, scoring                         │
├──────────────────────────────────────────────────────────────┤
│ ④ Result 層（Python）                                          │
│   FitResult: パラメタ表(DataFrame), SE, logLik, AIC/BIC,       │
│   収束履歴, score(), summary(), _repr_html_                    │
└──────────────────────────────────────────────────────────────┘
```

**決定**: ③ は名前・文字列・DataFrame を一切知らない。③ の入出力は pytree（`jax.Array` の入れ子と
`NamedTuple`／`flax.struct` ではなく自前の `@jax.tree_util.register_dataclass` な frozen dataclass）のみ。

## 3. 記法

| 記号 | 意味 |
|---|---|
| $g=1..G$ | 群（母集団）。$g=1$ を参照群とする |
| $j=1..J$ | 項目 |
| $p$ | 群内のユニークな反応パターン、$c_p$ はその度数 |
| $q=1..Q$ | 求積点 $\theta_q$ |
| $w_{gq}$ | 群 $g$ の潜在分布の求積重み（$\sum_q w_{gq}=1$） |
| $\xi_j^{(g)}$ | 群 $g$ における項目 $j$ のパラメタ（等値制約があれば群間で同一） |
| $\eta$ | 自由パラメタベクトル（FreeMap で $\xi,\ w$ のパラメタに展開） |

## 4. アルゴリズム

### 4.1 前処理: 反応パターン圧縮
- 群ごとに反応行列（欠測は `-1`）をユニーク化し、度数 $c_p$ を得る。標本ウェイトがあるとき、$c_p$ は
  パターン $p$ を持つ行のウェイトの和（§17.4）。
- jit の再コンパイルを抑えるため、パターン数を **バケットにパディング**（度数 0 の行で埋める）。バケットは 8 以上の
  $\{1, 1.5\}\times 2^k$（8, 12, 16, 24, 32, 48, ...、`pattern_bucket`、#152）。パディング後の行数はパターン数の
  高々 1.5 倍（平均約 1.2 倍）で、2 のべき乗の 2 倍（約 1.4 倍）より少ない。代わりにコンパイルされうる形状は 2 倍になる。
  パディング行は度数 0 なので、尤度・期待度数・それらの微分に厳密に何も足さない。チャンクに分けて処理するもの（Oakes の
  交差項、サンドイッチのスコア）は自分のチャンク長に合わせてパディングし、2 のべき乗を仮定しない。
- 群ごとにパターン数が違うので、全群を連結した 1 本の配列 + `group_index` で持つ（群ごとの Python ループを jit 内に持ち込まない）。

### 4.2 E-step
各パターン・求積点で
$$\ell_{pq}=\sum_j m_{pj}\log P_j(y_{pj}\mid\theta_q;\xi_j^{(g)}),\qquad m_{pj}=\mathbf 1[y_{pj}\ \text{観測}]$$
$$h_{pq}=\operatorname{softmax}_q\big(\ell_{pq}+\log w_{g(p)q}\big)$$
期待度数（「人工データ」）:
$$\bar n_{gq}=\sum_{p\in g}c_p h_{pq},\qquad \bar r_{gjkq}=\sum_{p\in g}c_p h_{pq}\mathbf 1[y_{pj}=k]$$
周辺対数尤度: $\ell(\eta)=\sum_p c_p\operatorname{logsumexp}_q(\ell_{pq}+\log w_{g(p)q})$。

実装メモ: $\bar r$ は `one_hot(y)` と $c_p h_{pq}$ の einsum。メモリは $P\times J\times K\times Q$ を避け、
`(P,Q)` の重みと `(P,J,K)` の one-hot を einsum で縮約して `(G,J,K,Q)` を直接得る。

**高速経路（#152）。** どれも結果を加算順序の違い以上には変えない（テストは固定したパラメタで汎用経路と
$10^{-12}$ で比べる）。`ItemKernel` プロトコルも変えない。

- *欠測のない family。* `compile_problem` は、実際のパターン行（度数 0 でない行）に family の項目への欠測反応が
  1 つもないとき、その family に `complete`（`FamilyBlock` の静的フラグ）を立てる。このとき全項目が観測されているので、
  カテゴリ 0 を基準にして
  $$\ell_{pq}=\sum_j\log P_{j0}(\theta_q)+\sum_j\sum_{k\ge1}\mathbf 1[y_{pj}=k]\,\Delta_{jkq},\qquad
  \Delta_{jkq}=\log P_{jk}(\theta_q)-\log P_{j0}(\theta_q),$$
  $$\bar r_{gj0q}=\bar n_{gq}-\sum_{k\ge1}\bar r_{gjkq}$$
  と書ける。第 1 項は `(G,Q)` のオフセット 1 つで、パターンとの縮約は $K_f$ でなく $K_f-1$ カテゴリになる（2 値項目では
  半分）。フラグはコンパイル時の反応から計算する。あとで `y` を差し替える処理（`_jsi.without_item`、サンドイッチの中央の
  行列）は `_core.with_responses` を通し、全フラグを `False`（常に正しい汎用経路）に戻す。欠測があると、同じ分解には
  置き換える one-hot と同じ幅の観測マスクの積が要るので使わない。$\bar r_{gj0q}$ は差なので、真の値が $\bar n_{gq}$
  よりずっと小さいセルは $\epsilon\,\bar n_{gq}$ 程度の絶対誤差を持つ（0 の代わりに $-10^{-12}$ になりうる）。M-step の
  目的関数ではこれに $\log P_{j0}$ が掛かるだけで、その水準では影響しない。
- *ランク $D$ の対比。* 組み込みの `DichotomousKernel`（2PL、Rasch）と `GPCMKernel`（GPCM、PCM）そのものの型では
  $\Delta_{jkq}=k\,\mathbf a_j^\top\boldsymbol\theta_q+d_{jk}$（2PL では $\log\sigma(z)-\log\sigma(-z)=z$）。欠測のない
  family は、パターンを `(J_f, K_f-1, D+1)` の係数 $(k\mathbf a_j, d_{jk})$ と縮約し、得た `(P, D+1)` に
  $(\boldsymbol\theta_q, 1)$ を 1 回掛ける。対数同時確率は $O(PJ_fK_fQ)$ から $O(PJ_fK_fD+PDQ)$ になる（期待度数には
  $O(PJ_fK_fQ)$ の積が引き続き要る。EM では次の次の項のとおり避ける）。振り分けは内部（`_core._is_rank_d`、`type` の完全一致）なので、サブクラスと
  ユーザー定義カーネルは汎用経路のまま。オフセットはカーネル自身の $\log P_{j0}$ から計算する。
- *極端なパラメタ（#193）。* この分け方はオフセットと対比を足すが、傾きが極端なとき（$a\approx10^{25}$。プロファイル尤度
  などで EM を遠くまで押し出すと届く）両者は $\pm10^{26}$ 程度になり、float64 で桁落ちして打ち消し合う: 周辺対数尤度が
  飽和モデルより大きくなった。次の 2 つで、どこでも十分に正確に保つ:
  (1) E-step の項目の表は `LOG_PROB_FLOOR` $=-10^4$ で下を切った $\log P$ を使う（尤度の定義を 1 つにするため、すべての
  経路で。$e^{-10^4}$ 未満の確率は float64 ではどのみち 0）。打ち消し合う項と丸め誤差は $J\cdot10^4\varepsilon$ 程度で
  抑えられる。(2) 線形予測子が格子のどこかで `RANK_D_MAX_LOGIT` $=10^3$ を超える rank-$D$ の family は、代わりに下を
  切った表で汎用の分け方を使う（項目パラメタから計算したスカラーのフラグでの `lax.cond`。述語はパターンに依存しない
  ので、ブロック化した E-step の `vmap` の下でも分岐のまま）。$10^3$ 以内では $\log P\ge-10^3-\log K$ なので下限は
  効かず、2 つの分け方は同じ関数になる。確率そのものを使う呼び出し元（`_item_log_probs`: 情報量、M2、シミュレーション、
  M-step と Oakes の表）は変わらない。`tests/test_extreme_parameters.py` が、傾き $10^{18}$〜$10^{25}$（3PL、2PL、GPCM、
  欠測あり・なし）で周辺対数尤度をパターンと節点についての直接の和と比べる（相対 $10^{-9}$）。速度は変わらない
  （2PL 20000×40 の E-step は前後とも 9.89 ms）。
- *期待度数の代わりのモーメント（#283）。* ランク $D$ の family では、$Q$ の項目部分（§4.3）が表 $\bar r$ を使うのは
  1 次のモーメントを通してだけになる。$\log P_{jk}=\log P_{j0}+k\,\mathbf a_j^\top\boldsymbol\theta+d_{jk}$ と
  $\bar r_{j0q}=\bar n_q-\sum_{k\ge1}\bar r_{jkq}$ から
  $$Q_j(\xi_j)=\sum_{k\ge1}(k\,\mathbf a_j,\,d_{jk})\,\mathbf T_{jk}^\top
  +\sum_q\bar n_q\log P_{j0}(\boldsymbol\theta_q;\xi_j)+\log\pi(\xi_j),$$
  $$\mathbf T_{jk}=\sum_q\bar r_{jkq}(\boldsymbol\theta_q,1)
  =\sum_pc_p\mathbf 1[y_{pj}=k]\,(\bar{\boldsymbol\theta}_p,1),\qquad
  \bar{\boldsymbol\theta}_p=\sum_qh_{pq}\boldsymbol\theta_q .$$
  2PL の $\mathbf a_j$ についての勾配は
  $\sum_pc_py_{pj}\bar{\boldsymbol\theta}_p-\sum_q\bar n_q\sigma(z_{jq})\boldsymbol\theta_q$ になる。事後平均は
  1 回 $O(PQD)$、項目への集計は $O(PJ_fK_fD)$ で、$P\times J_f\times Q$ の積は残らない。関数としては同じものなので、
  最大点、事前分布、等値制約、SQUAREM / Anderson（保存する度数が $\bar r$ の代わりに $\mathbf T$ を持つ）も変わらない。
  - *表を読むもの。* Oakes の情報行列（自身のヘッセ行列と中心化）、`item_fit()`、DIF、`project()`、項目デザイン、
    複数モデルの一括推定（§30）は $\bar r$ を読む。これらは変えていない: どちらの形かは静的フラグ `CompiledProblem.moments` で決まり、
    `_core.with_moments` が、`fit()` が EM のループに渡すコピーにだけ立てる。フラグがあるとき、その family の
    `ExpectedCounts.r` は節点の軸の長さが 0 なので、誤って表として読むコードは形の不一致で失敗する。
  - *規則。* 1 群、`float64`、16 ビットの E-step でないこと、そしてランク $D$ の family の対比の数
    $\sum_j(K_j-1)$ が 1 因子あたり `MOMENT_MIN_CONTRASTS` $=5$ 以上。同じモデルのほかの family（GRM、3PL、4PL、名義、
    ユーザー定義カーネル、欠測のある family）は表のまま。名義モデルは当てはまらない: スコア係数
    $\mathrm{ak}_k$ が自由なので、対比は $\boldsymbol\theta$ に線形だが $(k\mathbf a,d_k)$ の係数では表せない（同じやり方で
    追加はできる）。
  - *傾きの急な項目。* $\mathbf T$ とそのモデル値の差は全受検者にわたる和どうしの差なので、勾配の絶対誤差は
    $\varepsilon N$ 程度になる（表の形は節点ごとに相対精度を保つ）。41 点の格子で傾き 20 と 40 なら、5 反復後に両者は
    $2\times10^{-11}$ で一致する。しかし傾き 150 では、傾きについての情報量（$10^{-20}$）が丸め誤差を下回り、モーメントからの
    Newton ステップは $10^{26}$ に達する。そこで `fit()` は実行後に、格子上の隣接カテゴリのロジット
    $|\mathbf a_j^\top\boldsymbol\theta_q+d_{jk}-d_{j,k-1}|$ を調べる（`_core.moments_reliable`）。
    `MOMENT_MAX_LOGIT` $=100$ を超えるか、推定値が有限でなければ、その実行を捨て、同じ初期値から表でやり直す。
  - *パターンの分割。* すべての family がモーメントを使い、共変量もテストレットもなければ、$(P,Q)$ の形の配列は E-step の
    外に出ない。$P\times Q$ が 32 MiB を超えるときは、`(B, Q)` の配列が 16 MiB 以下になるようにパターンを分割して計算する。
    作業メモリは $O(PQ)$ でなく $O(BQ+PJK)$ になる。
- *1 群。* 群がないとき、期待度数は `(J_f K_f, P) × (P, Q)` の単純な行列積で、多群の einsum の `(P, G)` 群 one-hot を
  使わない（XLA はこれを行列積にまとめず、`P = 24576`、`J = 40`、`Q = 61` で約 2.7 倍遅かった）。
- *指数関数 1 回。* $h_{pq}$ と $\log\sum_q e^{\lambda_{pq}}$ は $e_{pq}=\exp(\lambda_{pq}-\max_q\lambda_{pq})$ を共有し、
  `logsumexp` のあとにもう一度 `exp` を計算しない。

bifactor / two-tier の E-step（§17.1）は汎用の one-hot 経路のまま。

*計測（#152）。* `fit()` の 2 回目以降の時間（通常の EM、`se=None`、CPU 8 コアに固定して交互に 2 回走らせた最小値、
#152 直前のコードとの比較、秒）: 2PL 20000×40 0.922 → 0.612、2PL 5000×40 0.298 → 0.235、3PL 5000×30
0.504 → 0.337、GRM(4) 0.178 → 0.187、GPCM(4) 0.335 → 0.303、2 次元 MIRT 5000×20 0.850 → 0.649、2 群
1.028 → 0.629。GRM には rank-$D$ の経路がなく、オフセットの処理のぶん約 5% 遅くなる。ほかはすべて 10〜40% 速い。
収束した対数尤度の相対差は $2\times10^{-14}$ 以下。

*計測（#283）。* `studies/table_free_em.py`: EM 1 反復（E-step、項目と潜在分布の M-step）を、表とモーメントのそれぞれで、
2 つのプログラムを交互に 3〜5 回走らせた最小値。16 コアの Linux VM、2026-12-22〜23、8 コアに固定、負荷平均 4〜6
（最後の 3 行は 1〜3）。「一時メモリ」は XLA の一時領域。

| 条件（$N\times J$） | $Q$ | 表 (ms) | モーメント (ms) | 比 | 一時メモリ (MiB) |
|---|---:|---:|---:|---:|---:|
| 1-D 2PL, 20000×40 | 61 | 11.6 | 7.5 | 0.65 | 53 → 53 |
| 1-D 2PL, 5000×40 | 61 | 3.2 | 2.3 | 0.72 | 13 → 13 |
| 1-D GPCM(5), 5000×20 | 61 | 4.7 | 3.7 | 0.79 | 19 → 19 |
| 2-D 2PL, 5000×20 | 961 | 22.2 | 18.0 | 0.81 | 95 → 34 |
| 2-D GPCM(5), 5000×20 | 961 | 27.3 | 23.4 | 0.86 | 107 → 44 |
| 3-D 2PL, 2000×15 | 3375 | 52.1 | 52.1 | 1.00 | 83 → 30 |
| 3-D 2PL, 2000×30 | 3375 | 80.8 | 71.0 | 0.88 | 113 → 34 |
| 3-D GPCM(5), 5000×60 | 3375 | 330 | 206 | 0.62 | 401 → 166 |
| 4-D 2PL, 2000×20 | 5000 | 102–112 | 109–114 | 0.97–1.12 | 163 → 27 |
| 4-D GPCM(5), 2000×40 | 5000 | 232 | 176 | 0.76 | 212 → 153 |
| 5-D 2PL, 2000×25 | 5000 | 127 | 126 | 0.99 | 165 → 30 |
| 5-D 2PL, 2000×50 | 5000 | 156 | 139 | 0.90 | 173 → 38 |
| 5-D 2PL, 2000×50 | 20000 | 537 | 480 | 0.89 | 683 → 131 |
| 5-D GPCM(5), 2000×50 | 20000 | 786 | 714 | 0.91 | 873 → 754 |
| 5-D 2PL, 5000×100 | 20000 | 1569 | 1278 | 0.81 | 2002 → 186 |
| 1-D 2PL, 500×10 | 61 | 0.25 | 0.21 | 0.83 | 0 → 0 |
| 2-D 2PL, 500×10 | 961 | 4.2 | 3.1 | 0.75 | 6 → 6 |
| 5-D 2PL, 2000×15 (table kept) | 5000 | 110 | 123 | 1.11 | 161 → 28 |

（「table kept」は規則により表のままにする条件。）同じ反復数のあとの推定値の差は $1.2\times10^{-14}$ 以下。2 コアでは
差が大きい（さらに 8 回ずつ、負荷 3〜6）: 2 次元 39 → 25 ms、3 次元 15 項目 79 → 57、4 次元 20 項目 178 → 129、5 次元 25 項目
202 → 154、5 次元 15 項目 186 → 147。コンパイル時間は同じ（1.3〜2.3 秒）。

#283 の想定と違い、$O(PJKQ)$ の積は主な費用では*なかった*。これは BLAS 型の行列積で、8 コアでは、事後分布の $PQ$ 回の
指数関数と、$D\ge3$ では潜在分布の Newton ステップ（全節点で $D(D+3)/2$ 個のパラメタについての自動微分のヘッセ行列）が
反復の大半を占める。したがって速くなるのは 0〜40% で、何倍にもはならず、大きな $Q$ の費用は $PQ$ に比例したまま。何分の 1 かに
なるのはメモリのほうである。次の 2 つは遅くなるので表のままにする。

- 1 因子あたりの対比が 5 未満（8 コアで、5 次元 15 項目: +8〜+11%（2 コアでは −21%）。V75 の 4 次元の探索的モデル（16 項目、
  10,000 節点）: +11〜+16%（3 コアでは −7%）。6 次元 24 項目 16,384 節点: +5%）。1 因子 5 項目の 6 次元 30 項目では −3%。
- 複数の群。ブロック化した E-step（§26）はすでに 32 MiB ずつ計算するので減らせるメモリがなく、時間はどちらにも動いた: 8 コアで
  −19%（3 次元・2 群・GPCM）から +11%（2 次元・3 群）、2 コアで −14%（1 次元・2 群）から +24%（2 次元・3 群）、50 群は 0〜+4%。

### 4.3 M-step（項目）
群 $g$・項目 $j$ の期待完全データ対数尤度に対数事前分布を足したもの:
$$Q_j(\xi_j)=\sum_g\sum_q\sum_k \bar r_{gjkq}\log P_{jk}(\theta_q;\xi_j^{(g)})\;+\;\log\pi(\xi_j)$$
- 群間等値制約は**同一項目内**に閉じるので、項目ごとの分解は保たれる（多母集団でも項目単位に解ける）。
- **決定（v1）**: 項目ごとの Newton–Raphson（自動微分で勾配・Hessian、$\dim\xi_j\le 5$ 程度）。
  同じ項目モデル（"item family"）の項目は配列にまとめて `vmap`。ステップは backtracking line search
  で $Q_j$ の増加を保証（一般化 EM として単調性を保つ）。M-step は完全収束させず、Newton 数ステップで打ち切ってよい。
  Newton は既定では自然尺度と有界アクティブセット（§15.2）で走る。`BAEM(m_step_scale="unconstrained")` では
  範囲のある座標を logit / log 尺度にして、同じ目的関数で走らせる（§15.47）。
- 固定パラメタは $\eta$ に含めない（定数として ParameterTable から渡す）。
- **項目をまたぐ等値制約**（例: 全項目共通の $a$）は分解を壊す。**決定（M5、§16.1）**: `free_id` の共有で連結された項目の成分ごとに、その自由パラメタ全体について同時にマスク付き Newton を解く。成分に属さない項目は従来どおり項目ごとの `vmap`。

### 4.4 M-step（潜在分布）
- **Normal**（群 $g$ の平均・分散が自由な場合）:
  **決定（M1）**: 求積重みは格子上の密度を正規化したもの
  $w_{gq}(\mu_g,\sigma_g^2)=\phi(\theta_q;\mu_g,\sigma_g^2)/\sum_{q'}\phi(\theta_{q'};\mu_g,\sigma_g^2)$ なので、
  M-step は離散化した期待対数尤度 $Q_g^{\text{lat}}=\sum_q\bar n_{gq}\log w_{gq}(\mu_g,\sigma_g^2)$ を
  項目と同じマスク付き Newton（§4.3）で最大化する。閉形式のモーメント
  $\mu_g=\frac{1}{N_g}\sum_q\bar n_{gq}\theta_q$、$\sigma_g^2=\frac{1}{N_g}\sum_q\bar n_{gq}(\theta_q-\mu_g)^2$
  は連続密度に対する最大化であり、離散化した周辺尤度の EM としては厳密ではない（単調性の保証が崩れ、
  Oakes の恒等式とも整合しない）。差は等間隔 61 点では無視できるほど小さいが、厳密さを優先する。
  パラメタは自然尺度（平均・**分散**）で持ち、$\sigma^2>0$ は line search の実行可能性判定で守る。
  （M1 で確認: mirt は閉形式で更新しており、Rasch の分散で最大 ~8e-5 の差が出る。VALIDATION.md 参照。）
  **決定（2026-11-20, レビュー済み）**: 厳密な M-step のみを持ち、mirt 互換の閉形式更新はオプションとしても提供しない。
  両者の差は格子の打ち切り（$V_w(\sigma^2)<\sigma^2$）から生じ、停留条件はそれぞれ
  厳密: $V_w(\hat\sigma^2)=\hat m$、閉形式: $\hat\sigma^2=\hat m$（$\hat m$ は期待度数の 2 次モーメント）。
  報告する `var` は格子で打ち切る前の正規分布のパラメタであり、格子上の分布の分散は $V_w(\hat\sigma^2)$ である。
  平均・分散が大きい群（M2 の焦点群など）では打ち切りの影響が平均にも及ぶので、格子幅の選択が結果に効く。
  **決定（2026-12-23）: 潜在分布のパラメタを共有する群は 1 つのブロックで解く。** 表で複数の群の同じ行に同じ `free_id` を
  付けると、$Q^{\text{lat}}=\sum_g Q_g^{\text{lat}}$ は群ごとに分かれない。共有のある群の集合 $S$ について
  $\sum_{g\in S}Q_g^{\text{lat}}$ を、その群の異なる自由パラメタすべての上で 1 回の Newton で最大化する
  （`_m_step_shared_latent`。Davidian 曲線と混合正規も同じ）。残りの群は今までどおり `vmap` で解き、共有がなければ計算は
  変わらない。潜在回帰は §34.11 の経路のまま。以前は群ごとに解いた値を最後の群が上書きし、対数尤度が下がって推定値が
  誤っていた。表を拒否しないのは、等値制約が `free_id` の本来の使い方で（§5.1）、情報行列や MH-RM は $\eta$ で微分する
  ので共有を正しく扱えていたため。NumPy で書いた格子の対数尤度の直接最大化と照合する（`tests/test_shared_latent.py`）。
- **Empirical Histogram (EH)**（`EmpiricalHistogram(*, min_weight=1e-10)`；Woods, 2007；§15.34–§15.38）:
  各群の潜在分布を固定求積格子 $\theta_1<\dots<\theta_Q$（既定は $[-6,6]$ の等間隔 61 点）上の離散重み
  $w_{g1},\dots,w_{gQ}$ で表し、空節点でも $\log w_{gq}$ が常に有限になるよう設定可能な正の下限
  $w_{gq}\ge\tau$（$\tau=\texttt{min\_weight}>0$、$\tau Q<1$）を課す。EH の M-step は制約付き完全データ目的関数
  $\max_{w\in\Delta^{Q-1},\,w_q\ge\tau}\sum_q\bar n_{gq}\log w_q$ を厳密な KKT water-filling
  $w_{gq}=\max(\tau,\,c_g^*\bar n_{gq})$ で解く（どの節点も下限に当たらないときは $\bar n_{gq}/N_g$ と厳密に一致）。
  **決定（M3、§12-1 を解決）**: 参照群（$g=0$）を**毎 EM 反復で**平均 0・分散 1 に標準化する（平均は参照群の連結成分に
  固定切片がないとき、分散は非ゼロの固定傾きがないとき。**例外**: 固定傾きと固定切片を持つ FIPC では標準化せず全群の EH 重みを
  自由とし、傾き固定・切片自由の Rasch / PCM では平均のみ標準化する。固定切片があり非ゼロの固定傾きがない場合は、分散のみの制約が
  重みについて線形でないため `IdentificationError`）。標準化は参照群の M-step の一部として行い、
  $w_q\ge\tau$、$\sum_q w_q=1$、$\sum_q w_q\theta_q=0$、$\sum_q w_q\theta_q^2=1$ の制約下で $\max\sum_q\bar n_{0q}\log w_q$ を解く
  （§15.34）。したがって EM は厳密に単調で、項目パラメタの変換は行わない。（最初の実装は $\theta$ をアフィン変換して項目パラメタを
  逆変換し、全群の重みを CDF 補間で再格子化していた（mirt の `EHW` や Woods (2007) と同様の再格子化）。補間誤差によって反復間で
  対数尤度が減少し SQUAREM が停滞したため、リリース前に置き換えた。）
  多母集団モデルで EH を指定するときは
  **全群が EH を使う**（`EmpiricalHistogram` と `Normal` の混在は `SpecificationError`）。
- **Davidian 曲線**（`DavidianCurve(degree, *, mean=0.0, var=1.0, free_mean=False, free_var=False)`；
  Zhang & Davidian, 2001；Woods & Lin, 2009；§16.4）:
  単一群・1 次元の半ノンパラメトリック密度 $h_k(z;\boldsymbol\phi)=P_k(z;\boldsymbol\phi)^2\varphi(z)$ を、
  正規化確率論的 Hermite 多項式 $He_j(z)/\sqrt{j!}$ と単位球面上の係数 $\mathbf c(\boldsymbol\phi)\in S^k$
  （$k\in\{1,\dots,10\}$ 個の角度 $\boldsymbol\phi=(\phi_1,\dots,\phi_k)$ で表現し、$\boldsymbol\phi=\mathbf 0$ が非特異に
  $N(0,1)$ を与える）で展開する。$h_k$ の閉形式の連続モーメント $(\mu_Z(\boldsymbol\phi),\sigma_Z^2(\boldsymbol\phi))$ で
  解析的に標準化し、$\theta=\mu+\sigma(Z-\mu_Z)/\sigma_Z$ が任意の $\boldsymbol\phi$ で厳密に連続平均 $\mu$・分散 $\sigma^2$
  を持つようにする。求積重みは格子上で正規化した密度とし、潜在分布の M-step は
  $Q^{\text{lat}}=\sum_q \bar n_q\log w_q(\mu,\sigma^2,\boldsymbol\phi)$ を既存のマスク付き Newton（`_newton.py`）で最大化する。
  これにより EM の単調性（非減少）・SQUAREM の適用・Oakes の恒等式の厳密性を保つ。
- **混合正規**（`NormalMixture(n_components, *, mean=0.0, var=1.0, free_mean=False,
  free_var=False, means=None, variances=None, weights=None)`；Mislevy, 1984；§16.7）:
  単一群・1 次元で、$k\in\{2,\dots,10\}$ 個の正規成分の有限混合と共通の 1 組の項目パラメタ。形状は mirt の
  `dentype = "mixture-k"` と同じパラメタ化（素の成分 1 が $N(0,1)$、成分 $c\ge 2$ は素の平均・素の分散・ロジット
  $\log(\pi_c/\pi_1)$）とし、混合全体を厳密な連続モーメントで解析的に標準化して $\theta$ が平均 $\mu$・分散 $\sigma^2$
  を持つようにする（Davidian 曲線と同様）。各成分を格子上で正規化してから混合し、潜在分布の M-step は
  $Q^{\text{lat}}=\sum_q \bar n_q\log w_q$ を同じマスク付き Newton で最大化する。

### 4.5 識別性ルール（Compile 層で検査）
- 既定: 参照群は $N(0,1)$ 固定、焦点群の平均・分散は自由。焦点群を自由にするには、群間で全パラメタが等しいアンカー項目が必要
  （2PL なら最低 1 項目で理論上は識別、実務的には複数を推奨し、少ない場合は警告）。
- **FIPC**: 固定項目が尺度を決めるので、全群の平均・分散を自由にしてよい。固定項目が 0 なら参照群を固定。
  潜在分布を $N(0,1)$ に固定したまま固定項目以外を推定すると尺度がずれる（Kim, 2006）ので、
  FIPC では潜在分布（Normal の平均・分散、または EH の重み）を各 EM 反復で更新する方式（Kim の MWU-MEM に相当）を既定にする。
- **Empirical Histogram (EH)**: 全群が `EmpiricalHistogram` を使うとき、参照群の位置（平均）は連結成分に固定切片があればそれで、
  なければ §4.4 の平均 0 制約で識別する。尺度（分散）は連結成分に非ゼロの固定傾きがあればそれで、なければ分散 1 制約で
  識別する（したがって FIPC は全 EH 重みを自由のまま残し、Rasch / PCM は平均のみ標準化し、傾き・切片とも自由なモデルは両方標準化する）。
  焦点群の EH 重みは自由な位置と尺度を持つため、すべての焦点群はアンカー項目の傾き・切片（または固定項目）で識別済みの群と
  連結していなければ `IdentificationError`（`Normal` と同じグラフ検査および単一位置アンカーの警告）。
- **Rasch・PCM（決定, M1/M3）**: Rasch と PCM は $a_j=1$ 固定・$d_j$（$d_{jk}$）自由で、尺度は傾きで決まるので
  **潜在分布の分散を自由推定**し、平均は 0 に固定する（mirt の `itemtype="Rasch"` と同じ: 2 値データでは Rasch、
  多値データでは PCM になり、`a1` 固定、`MEAN_1` 固定、`COV_11` 自由）。潜在分布を明示しない単一群モデルでは、
  **全項目が Rasch または PCM のとき既定を $N(0,\sigma^2)$（分散自由）**、それ以外は $N(0,1)$ 固定とする。
- 一般則（M1 で検査）: 分散を自由にするには傾きを固定した項目（値が 0 でない）が 1 つ以上、
  平均を自由にするには切片を固定した項目が 1 つ以上必要。
- 識別できない指定は `IdentificationError` を fit 前に投げる。

### 4.6 収束と加速
- 収束判定: 連続して採択された反復点の間での自由パラメタ（自然尺度の $\eta$）の最大絶対変化 $<$ `tol`（既定 1e-4、
  mirt の `TOL` と同じ定義）。対数尤度・対数事後・最大変化・累積 EM 写像評価回数・SQUAREM 安全装置の発動履歴を保存し、
  対数事後（事前分布なしでは対数尤度）の単調性はテストで検査する。
  **決定（M1）**: 停止条件は最大絶対変化のみとする（対数尤度の変化量を条件に足すと mirt との対応が崩れるため）。
- **SQUAREM**（Varadhan & Roland, 2008, スキーム S3）を `BAEM(squarem=True)` で選択可能（M3 では mirt との
  wall-time ベンチマーク前のため既定 `False`、§15.13）。外挿候補が境界（事前分布の台との積集合）を出るか対数事後が
  非有限・$\theta_1$ 未満なら $\alpha$ を $-1$ 方向へ固定回数まで半減し、なお不適なら $\theta_2$ をそのまま採って
  対数事後の単調性を保つ（§15.11–§15.12, §15.17）。候補の対数事後はその候補での E-step から得て、安定化 EM ステップが
  その E-step を使い回す（#155、§15.50）。
  SQUAREM は `m_step_scale` によらず常に自然尺度で動く（§15.47）。
- **Anderson 加速**を `BAEM(anderson=True)` で選択可能（#155、§15.50。既定 `False`、`squarem` と排他）:
  §15.47 の非拘束尺度で履歴 5、1 反復あたり EM 写像評価 1 回。候補が境界を出るか対数事後を下げたら通常の EM ステップから
  やり直す。停止には `tol` 未満の加速反復が 2 回、または種類を問わず `tol` 未満の採択点が 20 回続くことが要る（#265）。
  下限か上限の片方だけがあるパラメータは対数尺度、両方あるパラメータは自然尺度で外挿する（#265）。
- 通常の EM・SQUAREM・Anderson 加速とも全体がデバイス上の `lax.while_loop` で走る（Python の反復ループやホストコールバックなし）。
  `fit(..., progress=True)` のときだけループの 1 回ごとに `jax.debug.callback` を 1 回呼ぶ（§33）。
- `BAEM(warmup_dtype="float32")`（#156）は、まず問題の `float32` の複製で $\max(10\,\mathtt{tol},10^{-3})$ まで EM を
  回し、そこから上のとおり `float64` で `tol` まで回す（§29）。

### 4.7 MAP（Bayes modal）
- **決定（M3, §15.14–§15.17）**: 公開の不変事前分布 `NormalPrior(mean, sd)`, `LogNormalPrior(mean_log, sd_log)`,
  `BetaPrior(a, b)` を提供する（各々 `log_pdf` とパラメタ検証を持つ。潜在分布 `Normal` との衝突を避けるため `NormalPrior`）。
- 事前分布は**自然なパラメタ尺度**（$a, d, g, u, d_k$ など）で定義し、Jacobian 項は入れない（自然尺度での事後モード。
  R mirt 1.46 の `LL.Priors` でも `expbeta` は `dbeta(plogis(logit_g), a, b, log = TRUE)` を logit ヤコビアンなしで
  評価していることを確認済み。VALIDATION.ja.md 参照）。
- 内部の最適化を変換後の尺度で行っても（`BAEM(m_step_scale="unconstrained")`、§15.47）、目的関数自体は
  自然尺度の事前分布で評価する。
- **決定（#15、§15.48）**: 4 つ目の事前分布 `LogitNormalPrior(mean_logit, sd_logit)` を追加する。
  $\operatorname{logit}X\sim N(\mu,s^2)$ となる $(0,1)$ 上の分布。自然尺度の密度に logit の Jacobian が入るのは、
  それが $X$ 自体の密度の一部だからで、最適化の尺度を変えるのではない。
  `LogitNormalPrior(..., mode_scale="logit")` はこの Jacobian を除き、flexMIRT と mirt の logit 尺度の事後モードを与える（§15.48）。
- 固定パラメタは事前分布を無視し、群間で共有するパラメタ（同じ `free_id`）の事前分布は **1 回だけ**数える。
  潜在分布パラメタへの事前分布は、群の平均と分散だけ（`Model.latent_prior()`、§53）。
- 結果には `loglik`（尤度のみ）と `log_posterior`（事前分布なしでは `loglik` と同値）を分けて返し、`history` も
  `loglik`・`log_posterior` の両方を記録する。事前分布が有効なときの `aic`/`bic` は `FlexpyirtWarning` を出す。

### 4.8 標準誤差
- **決定**: 既定は Oakes (1999) の恒等式
  $$I(\hat\eta)=-\Big[\tfrac{\partial^2 Q_{\mathrm{post}}(\eta\mid\eta')}{\partial\eta\,\partial\eta^\top}+\tfrac{\partial^2 Q_{\mathrm{post}}(\eta\mid\eta')}{\partial\eta\,\partial\eta'^\top}\Big]_{\eta=\eta'=\hat\eta}$$
  で計算する。ここで $Q_{\mathrm{post}}(\eta\mid\eta')=Q(\eta\mid\eta')+\log\pi(\eta)$
  （「E-step の重みを $\eta'$ で計算し、完全データ尤度と対数事前分布を $\eta$ で評価する」2 引数関数）。
  微分はすべて JAX の自動微分で得つつ、1 回の E-step を再利用し、第 1 項のブロック構造と第 2 項の
  パターン分割カテゴリ共起構造を活用する（§15.20）。
- 代替: 基底ベクトルをチャンク分割した前向き×後ろ向き自動微分
  （`jax.linearize(jax.grad(...))`）による観測（事後）情報行列
  $-\nabla^2_\eta[\ell(\eta)+\log\pi(\eta)]$（Oakes の検証にも使う）。
- **決定（M7, §17.5）**: `se="crossprod"` はパターンごとのスコアのクロス積
  $B_{\mathrm{post}}=\sum_p c_p s_p s_p^\top-\nabla^2_\eta\log\pi(\hat\eta)$ の逆行列、`se="sandwich"` は
  上の観測（事後）情報行列 $H$ を使ったロバスト共分散 $H^{-1}B_{\mathrm{post}}H^{-1}$
  （Huber, 1967; White, 1982）。
- MAP 時は `oakes`・`hessian` とも情報行列に $-\nabla^2_\eta\log\pi(\hat\eta)$ を加え、数学的恒等性を保つ。
  固定パラメタは $\eta$ に含まれないので自動的に除外される。

### 4.9 求積
- **決定**: 1 次元の既定は等間隔 61 点、$[-6,6]$（EH と同じ格子を共有でき、Normal でも重みを密度から作る）。
- Normal 潜在分布では Gauss–Hermite も選べる（`Quadrature.gauss_hermite(n)`、§15.44）。
- **多次元直積格子（M4, §15.30）**: 2・3 次元モデルは 1 次元等間隔格子の直積（`Quadrature.grid(n_factors)` → `(Q, D)`）を使う。次元あたりの既定節点数は `Quadrature.default(n_factors)` により mirt の `select_quadpts` に合わせ、1 次元で 61 点、2 次元で 31 点（$31^2 = 961$）、3 次元で 15 点（$15^3 = 3{,}375$）、区間 $[-6, 6]$ とする。直積格子での 4 次元以上は対象外（非目的）。双因子モデルは特殊因子がいくつあっても $(1+1)$ 次元の格子に縮約する（§17.1）。Smolyak 疎格子は検討したうえで BA-EM には採用しない（符号付きの重み。§12 の 6）。
- **準モンテカルロ（§31）**: `Quadrature.qmc(n)` は正規潜在分布に再重み付けした固定の Halton 節点で、2〜6 因子の多次元モデル用（4〜6 因子で全パターン共通の節点はこれだけ）。

### 4.10 初期値
- $d_j$: 正答率の logit、$a_j$: 項目−合計の点双列相関から変換（mirt と同様の古典的初期値）。GRM の閾値はカテゴリ累積比率の logit。
- **決定（M1, 2PL/Rasch）**: 正答率 $p_j$（$[0.01,0.99]$ に丸める）と項目−残余得点の点双列相関 $r_j$ から
  $a_j^{(0)}=\operatorname{clip}(1.7\,r_j/\sqrt{1-r_j^2},\,0.25,\,3)$（Rasch は 1）、
  $d_j^{(0)}=\operatorname{logit}(p_j)\sqrt{1+(a_j^{(0)}/1.7)^2}$（周辺確率を近似的に合わせるため）。
  分散の初期値は 1。初期値は収束点に影響しない前提で、照合テストもそれを確認する。
- **決定（M3, 3PL/4PL）**: $[0.01,0.99]$ に丸めた正答率 $p_j$ から $g_j^{(0)}=\min(0.2,\,p_j/2)$、
  $u_j^{(0)}=\max(0.95,\,(1+p_j)/2)$（4PL）または $1$（3PL）とし、$g_j^{(0)}<p_j<u_j^{(0)}$ を保つ。
  $a_j^{(0)}$ は 2PL と同じ、$d_j^{(0)}$ は漸近線の幅で換算した正答率 $(p_j-g_j^{(0)})/(u_j^{(0)}-g_j^{(0)})$
  から 2PL と同じ式で求める（§15.4）。
- **決定（M3, GPCM/PCM）**: $a_j^{(0)}$ は 2PL と同じ項目−残余相関から（PCM は 1）、
  $d_{jk}^{(0)}=\sum_{c=1}^{k}\operatorname{logit}(p_{jc})\sqrt{1+(a_j^{(0)}/1.7)^2}$（ここで
  $p_{jc}=\operatorname{clip}(\hat P(y_j\ge c),\,0.01,\,0.99)$、§15.9）。$K=2$ では 2PL / Rasch の初期値と
  完全に一致する。
- ユーザー指定の初期値は ParameterTable の `value` 列で上書き可能。

## 5. データ構造

### 5.1 ParameterTable（Compile 層、ユーザーにも公開）
mirt の `pars='values'` に相当する長形式の表。**全ての制約はこの表の列で表現する。**

| 列 | 型 | 意味 |
|---|---|---|
| `group` | str | 群名 |
| `item` | str | 項目名（潜在分布パラメタは `"__latent__"`） |
| `param` | str | `a`, `d`, `g`, `u`, `d1..dK` など、内部パラメタ名 |
| `value` | float | 初期値（固定なら固定値） |
| `free` | bool | 推定するか |
| `lower`, `upper` | float | 範囲 |
| `prior` | `Prior \| None`（object） | 自然尺度の事前分布オブジェクト（なしは `None`、固定なら無視） |
| `free_id` | int \| -1 | 自由パラメタ番号。**等値制約は同じ `free_id` を共有することで表す** |

- ユーザーは `spec.parameter_table(data)` で表を取り出し、値・固定・範囲・事前分布・`free_id` を pandas で編集して
  `fit(..., table=edited)` に渡せる（mirt の pars 編集ワークフローを残す）。同じ `free_id` を共有する行は事前分布が一致している必要がある。
- **決定（2026-12-24）: 編集した表についてのメッセージは行を名指しする。** `validate_table` のエラーは、該当する行の
  `(group, item, param)`、食い違う値、直し方を示し、`free_id` はユーザーが書いた番号のまま出す（番号を振り直す前に検査する）。
  黙って変換していた値はエラーにする: 小数の `free_id` と、真偽値でない `free`（文字列 `"False"` は真になっていた）。自由な行と
  同じ `free_id` を持つ固定行はエラーではなく `FlexpyirtWarning`: 等値の組のうち 1 群の行だけを固定する編集は正当で、
  意図したものなら `free_id = -1` で示せる。共有する行の初期値の違いは今までどおり知らせない（最初の値を使う）。
  `tests/test_parameter_table_messages.py`。
- `FreeMap`（コードでは `FamilyBlock` と `LatentBlock` の `free_index` 配列で、この名前のクラスはない）は `free_id` から「全パラメタ配列（群 × family × 項目 × パラメタ、パディング付き）」へのギャザー添字を持つ。$\eta\mapsto\xi$ は `xi = fixed_values.at[idx].set(eta[free_id])` の 1 行。

### 5.2 Core に渡す pytree
```python
@register_dataclass
@dataclass(frozen=True)
class CompiledProblem:
    y: Array  # (P, J) int, 欠測 -1, パディング行は度数 0
    counts: Array  # (P,)
    group: Array  # (P,) int
    nodes: Array  # (Q, D) float, D in {1, 2, 3}
    families: tuple[FamilyBlock, ...]  # 項目カーネルごとの塊（静的）
    latent: LatentBlock  # (G, L_D): L_1=2 (mean, var), L_2=5, L_3=9 (平均・分散・相関)
    priors: PriorBlock  # free_id ごとの事前分布パラメタ
    node_log_base: Array  # (Q,) 各ノードの固定の対数基底重み（等間隔格子では 0。§15.44）
    n_groups: int  # 静的
    # 任意。使わないときは空または None:
    coupled: tuple[CoupledBlock, ...] = ()  # 項目間の等値制約で結ばれた項目（§16.1）
    reduction: BifactorBlock | None = None  # 双因子・two-tier の次元縮約（§17）
    blocks: GroupBlocks | None = None  # 群ごとのパターン添字（§26）
    covariates: Array | None = None  # パターンごとの潜在回帰の共変量（§34）
    copulas: tuple[CopulaBlock, ...] = ()  # 残差依存のあるテストレット（§40）
```
`families`（各カーネルの `n_factors`・`n_categories` を含む）と `n_groups` は静的（jit の static）、パラメタ値と配列は動的。

## 6. 拡張プロトコル

```python
class ItemKernel(Protocol):
    n_factors: int  # 1, 2, または 3
    param_names: tuple[str, ...]  # ("a", "d") または ("a1", ..., "aD", "d")
    n_categories: int
    slope_params: tuple[str, ...]
    intercept_params: tuple[str, ...]

    def with_factors(self, n_factors: int) -> ItemKernel: ...
    def log_prob(self, theta: Array, params: Array) -> Array: ...  # theta (Q, D) -> (Q, K)

    # 任意: 表示用閾値（D > 1 では空）
    irt_names: tuple[str, ...]
    irt_dependency_indices: tuple[tuple[int, ...], ...]

    def irt_thresholds(self, params: Array) -> Array: ...
```
新しい項目カーネルは `(Q, D)` 節点に対する `log_prob` を書くだけで、$D \in \{1, 2, 3\}$ の E-step・M-step（自動微分 Newton）・Oakes/Hessian SE・EAP スコアリングがすべて動くことを設計目標にする。
このプロトコルは `ItemModel` とともに公開で、ユーザー定義の項目モデルの契約は §20 で定める。

## 7. 対応する項目モデル（段階的）
| モデル | 内部パラメタ | マイルストーン |
|---|---|---|
| Rasch / 2PL | $a, d$（$P=\sigma(a\theta+d)$） | M1 |
| 3PL / 4PL | $a, d, g, u$（自然尺度、$0<g<u\le 1$、§15.2） | M3 |
| GRM | $a, d_1>\dots>d_{K-1}$ | M2 |
| GPCM / PCM | $a, d_1..d_{K-1}$ | M3 |
| Nominal | $a, \mathrm{ak}_1..\mathrm{ak}_{K-2}, d_1..d_{K-1}$（$\mathrm{ak}_0=0, \mathrm{ak}_{K-1}=K-1, d_0=0$、§16.6） | M5 |

表示用の IRT パラメタ化（2PL / Rasch / 3PL / 4PL は $b=-d/a$、GRM は $b_k=-d_k/a$、GPCM / PCM は
ステップ困難度 $b_k=-(d_k-d_{k-1})/a$、$d_0=0$）は Result 層（`FitResult.items`）で計算し、SE
（`b_se` / `bk_se`）は JAX の前向き自動微分によるヤコビアンを用いたデルタ法で求める（§15.18）。

## 8. スコアリング
`FitResult.score(data, *, method="EAP"|"MAP"|"ML"|"WLE"|"PV"|"EAPsum", group=None, item_names=None, key=None, n_draws=5)`:
- **EAP**（Bock & Mislevy, 1982）: 推定済みモデルと同じ求積格子上で、回答者の群の推定済み潜在分布を事前分布とする事後平均と事後 SD。
- **MAP**: 群の推定済み正規潜在分布を連続事前分布として $\log L(\theta\mid y) + \log\phi(\theta;\mu_g,\sigma_g^2)$ を最大化するベイズ最頻値推定。SE は最頻値における観測事後情報量 $(-\partial^2/\partial\theta^2)^{-1/2}$（§15.22）。
- **ML**: $\log L(\theta\mid y)$ を最大化する最尤推定。SE は観測情報量 $(-\partial^2\log L/\partial\theta^2)^{-1/2}$。有限の最大値を持たないパターンは $-\infty$ / $+\infty$（全欠測は NaN）、SE は NaN（§15.23）。
- **WLE**（Warm, 1989; Firth, 1993）: 観測項目にわたる Fisher テスト情報量 $I(\theta)$ と JAX 自動微分による $J(\theta) = \partial I/\partial\theta$ を用いて $\partial\log L/\partial\theta + J(\theta)/(2I(\theta)) = 0$（等価に $\log L(\theta\mid y) + \tfrac{1}{2}\log I(\theta)$ の最大化）を解く重み付き最尤推定。極端パターンでも有限。SE は mirt の既定に合わせて WLE 目的関数の観測曲率から計算（§15.24）。
- **PV**（Mislevy, 1991）: 細かい等間隔格子上の事後分布から区分線形逆 CDF 補間により回答者ごとに独立に `n_draws` 個を抽出し、`pv1..pvM` 列の DataFrame を返す。明示的な `key: jax.Array` が必須（未指定は `SpecificationError`）で、`key` に対して決定的（§15.25）。
- **EAPsum**（Thissen, Pommerich, Billeaud & Williams, 1995）: 合計得点を与えたときの事後平均と事後 SD。回答者の群の合計得点の表を引く。欠測が 1 つでもある回答者は NaN。1 次元で潜在分布が `Normal` のモデルのみ（§18.2）。

EAPsum 以外の手法では欠測反応を尤度（および WLE の $I(\theta)$）から除く。EAPsum 以外のすべての手法がユニークパターン圧縮とバケットへのパディング（§4.1）を用いてデータ値に依存しない形状で `jit` 実行される（§15.21）。

## 9. 性能方針
- パターン圧縮 + バケットパディングで再コンパイルを抑える。
- item family ごとの `vmap`。異種項目混在でも family 数（静的）だけのループ。
- `float64` が遅いハードウェア向けの任意の `float32` ウォームアップ。パターン軸のシャーディングは試作して不採用（§29）。
- 既定は CPU で十分速いことを目標。GPU は大規模（N ≥ 10^5, J ≥ 100）で効けばよい。
- ベンチマーク: R mirt（`TOL=1e-4`、既定設定および検証設定）との wall time 比較を
  [flexpyirt-tutorials](https://github.com/takuizum/flexpyirt-tutorials) のベンチマークのノートブックで行い（§16.25）、Apple M5 CPU での計測結果は
  [benchmarks/results/2026-11-21-apple-m5.md](https://github.com/takuizum/flexpyirt-tutorials/blob/main/benchmarks/results/2026-11-21-apple-m5.md) に
  ある。この 1 環境の計測（$[-6, 6]$ 上の 61 点求積、CPU 専用。XLA CPU は複数スレッドを
  使う場合がある一方、mirt は既定で単一スレッド）の要約:
  - **warm 実行**: 全 6 ケースで mirt 既定より速い（通常 EM で `0.16×–0.60×`、`squarem=True` で
    `0.12×–0.46×`）。`TOL = 1e-4` で $|\Delta \log L| \le 1.5 \times 10^{-3}$。
  - **cold 実行**: コンパイルを含む初回の EM 推定は約 0.8–1.1 秒（`20000 × 40` の Oakes SE では
    さらに長い）かかるため、標準誤差なしの 1 回限りの推定では mirt の方が速い（6 ケースすべて）。Oakes SE
    つきでは 6 ケース中 4 ケースで flexpyirt の cold 推定の方が速い。
  - **大規模 `(N, J)` の Oakes SE**: `2PL (20000 × 40)` では `se="oakes"` が warm で約 3.1–3.5 秒
    （EM 本体は約 0.28–0.39 秒）と全体の大半を占める。
  - **SQUAREM のトレードオフ**: `BAEM(squarem=True)` は EM 評価回数を 33–69% 削減し、warm の EM 時間を
    全ケースで通常 EM 比 `0.38×–0.90×` に短縮する（2 群 2PL と 3PL で効果が大きい）一方、cold のコンパイル
    時間が約 0.05–0.4 秒（`20000 × 40` の Oakes SE ではさらに）増える。既定値（`squarem=False`）は据え置きとし、cold 遅延と warm／収束の遅いモデルの
    どちらを優先するかはメンテナーの判断に委ねる。#154 で SQUAREM のループの EM 写像を 1 つにし、この追加のコンパイル
    時間の大部分をなくした（§28.1）。

## 10. エラーと警告
- `SpecificationError`: 仕様の矛盾（存在しない項目名を固定、カテゴリ数不一致など）
- `IdentificationError`: 識別不能（アンカーなしで焦点群自由など）
- `ConvergenceWarning`: 最大反復到達、SQUAREM の安全装置多発
- `HeywoodWarning`: 境界解 — 推定後、自由な項目パラメタが有限の境界から `1e-4` 以内（$g\to 0$ や $u\to 1$ など）
  または自由な傾きが $|a|>20$ になった場合に発する（§15.6）。

## 11. テスト方針（詳細は VALIDATION.md）
- 単体: 各 `log_prob` の確率和 = 1、勾配の有限差分チェック、E-step の度数保存（$\sum_q\bar n_{gq}=N_g$）。
- 性質: hypothesis でランダムなパラメタ・データを生成し、EM の単調増加を検査。
- 回復: シミュレーションでのパラメタ回復（バイアス・RMSE）。
- 照合: R mirt の推定値・SE・対数尤度と許容誤差内で一致。

## 12. 未決事項
1. ~~**EH の識別の取り方**~~ → **決定（2026-11-21）**: 参照群を毎反復で平均 0・分散 1 に標準化する（FIPC では行わない）。モーメント制約付きの EH M-step として実装（§4.4、§15.34）。
2. ~~多母集団で群の数が多いとき（例: 学校 × 学年）の扱い。群ごとの潜在分布を vmap できる形にしておく。~~
   → **決定（2026-11-26、#79）**: 群ブロック化したパターン配置。E-step は固定長の単一群ブロック上で回し、
   潜在分布の M-step は積み重ねた `(G, L)` の潜在パラメタ上の `vmap` のまま（§26）。
3. ~~欠測の設計~~ → MAR 前提の除外のみ（§14.8、2026-11-20）。
4. ~~パッケージ名~~ → `flexpyirt` に決定（2026-11-20）。
5. ~~項目をまたぐ等値制約の M-step（§4.3）の実装方式~~ → 項目の連結成分ごとの同時 Newton（§16.1、2026-11-21）。
6. ~~4 次元以上のモデルのための Smolyak 疎格子（#152「将来の拡張」）~~ →
   **決定（2026-11-28）: BA-EM では採用しない。$D\ge4$ の直積格子は非目的のまま（§4.9）。この問題を再開するときの
   候補は、重要度の再重み付けをする固定節点の準モンテカルロ（mirt の `QMCEM` と照合）で、次が適応的求積。**その後（#164）、
   この QMC を 2〜6 因子向けに実装した（§31）。照合の参照は、検証ケースで `QMCEM` が失敗するため、mirt の細かい
   直積格子の EM に変えた（§31.8、V60）。直積格子は $D\le3$ のまま。
   検討用のコードはパッケージに入れない。生成器は `studies/sparse_grid.py`（R `SparseGrid` との照合は
   `tests/test_sparse_grid.py`）、以下の表は `studies/sparse_grid_study.py`、KPN 則は
   `validation/r/sparse_grid_reference.R` から作る。

   **構成。** $N(0,1)$ に対する 1 次元則の列 $U^i$（水準 $i\ge1$）から、$D$ 次元・水準 $L$ の Smolyak 則を
   $$A_{L,D}=\sum_{L\le|\mathbf i|\le L+D-1}(-1)^{L+D-1-|\mathbf i|}\binom{D-1}{L+D-1-|\mathbf i|}
   \,U^{i_1}\otimes\cdots\otimes U^{i_D}$$
   の組み合わせで作る（Smolyak, 1963; Gerstner & Griebel, 1998; Heiss & Winschel, 2008）。複数のテンソル項に
   共通する節点はまとめて重みを足し、$N(\boldsymbol\mu,\Sigma)$ の節点は $\Sigma=\mathbf L\mathbf L^\top$ として
   $\boldsymbol\mu+\mathbf L\mathbf z_q$ とする。1 次元則の列は 2 つを比べた。$i$ 点の Gauss–Hermite（入れ子でない
   「GQN」。全次数 $2L-1$ まで厳密）と、入れ子の Genz–Keister（Kronrod–Patterson）拡張で 1, 3, 9, 19, 35 点の
   もの（「KPN」; Genz & Keister, 1996）。後者は水準をまたいで節点を使い回すので、同じ次数に必要な点が少ない。
   箱の上の Gauss–Legendre・Clenshaw–Curtis 則は考えない（潜在密度は正規で、M-step には裾が効く）。GQN の生成器は
   R `SparseGrid` 0.8.2 の節点と重みを $10^{-13}$ で再現し、全次数 $2L-1$ 以下のすべての MVN モーメントを
   $10^{-11}$ で積分する（Cholesky 変換後の相関のあるモーメントも含む）。

   **点数。** $D\ge4$ では、同じ多項式次数の直積則よりずっと少ない点で済む。ただし重みのかなりの割合が負で、
   $\sum_q|w_q|$（丸め誤差と被積分関数の誤差を増幅する倍率）が急に大きくなる。

   | $D$ | GQN $L=4$（次数 7） | KPN $L=4$ | 直積 $4^D$ | GQN $L=5$（次数 9） | KPN $L=5$ | 直積 $5^D$ | GQN $L=5$: $w<0$ の割合、$\sum\lvert w\rvert$ | mirt EM の既定 |
   |---|---|---|---|---|---|---|---|---|
   | 2 | 29 | 17 | 16 | 53 | 37 | 25 | 0.38, 9 | $31^2=961$ |
   | 3 | 69 | 39 | 64 | 165 | 93 | 125 | 0.30, 41 | $15^3=3{,}375$ |
   | 4 | 137 | 81 | 256 | 385 | 201 | 625 | 0.27, 129 | $9^4=6{,}561$ |
   | 5 | 241 | 151 | 1,024 | 781 | 401 | 3,125 | 0.24, 321 | $7^5=16{,}807$ |
   | 6 | 389 | 257 | 4,096 | 1,433 | 749 | 15,625 | 0.22, 681 | $3^6=729$ |
   | 8 | 849 | 609 | 65,536 | 3,905 | 2,193 | 390,625 | 0.18, 2,241 | $3^8$ |
   | 10 | 1,581 | 1,201 | 1,048,576 | 8,761 | 5,301 | 9,765,625 | 0.16, 5,641 | $3^{10}$ |

   KPN の重みがすべて正になるのは最小の則だけ（$D=2$ で $L\le4$、$D=3$ で $L\le3$）。$D=4$ 以上では 0.7–24% が負で、
   $\sum|w|$ は $D=10$ で 37 に達する。同じ次数で重みが正の則は存在する（Tchakaloff, 1957。次数 $m$ に対して高々
   $\binom{D+m}{m}$ 点、例えば $D=5$, $m=9$ で 2,002 点）が、多項式に対して厳密という同じ基準に立っており、それが
   次に述べる問題である。

   **負の重みと BA-EM。** §4.2–§4.8 はどこも $w_q\ge0$ を前提にしている。
   - *周辺尤度。* $\tilde L_p=\sum_q w_qL_p(\boldsymbol\theta_q)$ が $\le0$ になることがあり、そのとき $\log\tilde L_p$ は
     存在しない。例外的な場合ではない。下の精度の検討では、シミュレーションしたパターンのうち GQN で 2–50%、
     5 次元の KPN で 0.2–13% が $\tilde L_p\le0$ になり、5 次元で GQN $L\ge4$ の直接当てはめは対数尤度が定義できずに止まる。
   - *E-step。* $h_{pq}=w_qL_p(\boldsymbol\theta_q)/\tilde L_p$ に符号が付くので、$h_{p\cdot}$ は分布ではなく、
     $\bar n_{gq}$, $\bar r_{gjkq}$ が負になりうる。コアは対数空間で計算しており
     （$\log w_q=b_q+\log\phi-\operatorname{logsumexp}$、§15.44）、符号を持たせる場所がない。節点にわたるすべての
     `logsumexp` に符号の引数が要り、パターンの和が $\le0$ になった時点で失敗する。
   - *項目の M-step。* $\bar r_{jkq}<0$ だと、$\bar r_{jkq}\log P_{jk}(\boldsymbol\theta_q)$ はその節点で $P_{jk}\to0$
     に報いる。2PL・GPCM でも $Q_j$ は凹でなくなり、上に有界でないこともあるので、マスク付き Newton と直線探索
     （§13.1）の前提が崩れる。
   - *単調性。* EM の上昇性は $h_{p\cdot}$ を確率分布とみなした Jensen の不等式に拠る。$h$ に符号が付くと成り立たず、
     SQUAREM の安全装置（§4.6）も一緒に失われる。Fisher の恒等式
     $\nabla\tilde\ell=\sum_pc_p\sum_qh_{pq}\nabla\log L_p$ は $\tilde L_p>0$ の範囲では代数的に成り立つので、
     不動点は $\tilde\ell$ の停留点だが、反復がそこへ向かう保証はない。
   - *潜在分布の厳密な M-step。* $Q^{\text{lat}}=\sum_q\bar n_q\log w_q(\boldsymbol\mu,\Sigma)$ には $w_q>0$ が要る。
     固定節点を $\phi(\cdot;\boldsymbol\mu,\Sigma)/\phi(\cdot;0,I)$ で再重み付けする方法（Gauss–Hermite と同じ、§15.44）
     なら符号は保たれるが、正規化定数 $\sum_q w_q$ が 0 に近づきうる。節点を動かす方法（$\boldsymbol\mu+\mathbf L\mathbf z_q$、
     mirt の `QMCEM` と同じ）では潜在パラメタがすべての項目の尤度に入るので、潜在分布の M-step は分離できず、厳密でもない。
   - *Oakes。* Oakes の恒等式は微分の恒等式なので、$\tilde L_p>0$ の範囲では符号付きの重みでも成り立つ。ただし得られるのは
     不正確な $\tilde\ell$ のヘッセ行列である。
   - *採点。* EAP $\sum_qh_{pq}\boldsymbol\theta_q$ は定義できるが、事後分散が負になりうる（半正定値でない）。推算値は
     符号付きの事後分布から抽出できない。ML・WLE・MAP は格子を使わない。合計得点の漸化式（S-X2、§18）は符号付きの
     確率を出す。
   - *他の潜在分布。* EH は等間隔格子の上の自由な重みで、疎格子の上では意味がない。Davidian 曲線と正規混合は 1 次元
     だけで、1 次元の Smolyak は Gauss–Hermite そのものである。

   **定義できるときの精度。** Smolyak 則は*全*次数の低い多項式に厳密で、混合微分が有界な被積分関数に対して精度が高い。
   反応パターンの尤度はどちらでもない。因子ごとの尖った関数（事後 SD はおよそ $1/\sqrt{\text{情報量}}$）の積であり、
   組み合わせ法は低い水準での 1 次元誤差が 1 のオーダーの大きなテンソル項を足し引きする。$\log\int L_p\phi$ の
   パターンごとの誤差（2PL のパターン 500 個、単純構造、因子は独立なので真値は 1 次元積分の積に分かれる。「割合」は
   $\tilde L_p\le0$ のパターンで、誤差からは除く）:

   | $D$、因子あたり項目数 | 則 | $Q$ | 平均 / 最大誤差 | $\tilde L\le0$ の割合 |
   |---|---|---|---|---|
   | 3, 5 | GQN $L=7$ | 681 | 0.32 / 4.9 | 2.6% |
   | 3, 5 | KPN $L=8$ | 381 | 0.015 / 0.083 | 0 |
   | 3, 5 | 直積 GH $7^3$ | 343 | 0.025 / 0.094 | 0 |
   | 3, 5 | 直積等間隔 $15^3$（現在の既定） | 3,375 | 0.0021 / 0.0076 | 0 |
   | 3, 5 | Halton QMC | 5,000 | 0.0026 / 0.030 | 0 |
   | 5, 5 | GQN $L=6$ | 2,203 | 0.92 / 4.2 | 30% |
   | 5, 5 | KPN $L=7$ | 2,033 | 0.072 / 0.77 | 0.2% |
   | 5, 5 | 直積 GH $5^5$ | 3,125 | 0.12 / 0.41 | 0 |
   | 5, 5 | Halton QMC | 1,000 / 5,000 | 0.066 / 0.85; 0.019 / 0.24 | 0 |
   | 5, 5 | パターンごとの適応的 GH $3^5$ | 243 | 0.024 / 0.044 | 0 |
   | 5, 10 | KPN $L=7$ | 2,033 | 0.28 / 2.7 | 3.8% |
   | 5, 10 | Halton QMC | 5,000 | 0.047 / 0.80 | 0 |
   | 5, 10 | パターンごとの適応的 GH $3^5$ | 243 | 0.021 / 0.049 | 0 |

   GQN は水準を上げてもまったく収束しない（5 次元では $L=3$ から $L=6$ まで誤差が 1 前後のまま）。KPN は収束するが、
   同じ点数の Halton QMC より良くはなく、テストが長いほど悪くなり、$\tilde L_p\le0$ もなくならない。

   **当てはめ。** 相関のある確認的 2PL（因子あたり 5 項目、$N=2{,}000$）の周辺最尤の直接当てはめ。L-BFGS と JAX の
   勾配で $\sum_pc_p\log\tilde L_p$ を最大化し、節点は相関行列の Cholesky 因子で動かす（符号付きの重みは EM コアを
   通せない）。細かい直積 Gauss–Hermite の参照値との差の最大絶対値（3 次元は $21^3$ で、$15^3$ との差は
   $8\times10^{-4}$ 以内。5 次元は $7^5$ で、$5^5$ との差が 0.12 あるので、参照値自体に数 $10^{-2}$ の不確かさがある）:

   | $D$（$\rho$） | 則 | $Q$ | $\max\lvert\Delta a\rvert$ | $\max\lvert\Delta d\rvert$ | $\max\lvert\Delta\rho\rvert$ | $\Delta\log L$ |
   |---|---|---|---|---|---|---|
   | 3 (0.5) | GQN $L=8$ | 1,233 | 0.50 | 0.080 | 0.079 | −92 |
   | 3 (0.5) | KPN $L=8$ | 381 | 0.027 | 0.014 | 0.0034 | −1.0 |
   | 3 (0.5) | 直積 GH $7^3$ | 343 | 0.027 | 0.011 | 0.0017 | +0.47 |
   | 3 (0.5) | Halton QMC | 5,000 | 0.0048 | 0.0044 | 0.0002 | +0.29 |
   | 3 (0.5) | mirt 1.48 EM、等間隔 $15^3$ | 3,375 | 0.0026 | 0.0009 | 0.0001 | −0.03 |
   | 3 (0.5) | mirt 1.48 `QMCEM`（既定） | 5,000 | 0.0023 | 0.0012 | 0.0020 | −0.06 |
   | 5 (0.4) | GQN $L=4,6,7$ | 241–5,593 | 失敗（$\tilde L_p\le0$） | | | |
   | 5 (0.4) | KPN $L=7$ | 2,033 | 0.069 | 0.047 | 0.023 | +0.32 |
   | 5 (0.4) | 直積 GH $5^5$ | 3,125 | 0.12 | 0.075 | 0.0084 | −6.7 |
   | 5 (0.4) | Halton QMC | 1,000 / 5,000 | 0.055 / 0.050 | 0.033 / 0.021 | 0.016 / 0.0072 | +1.6 / +1.7 |

   時間は問題ではない。ここのどの則も 2 コアで 1 回の当てはめが数秒である（同じ 2 コアで mirt の 3 次元 EM は 76 秒、
   `QMCEM` は 43 秒）。QMC と同じ精度の疎格子にはほぼ同じ点数が要るので、時間の節約にもならない。

   **API への収まり方（採用した場合）。** `Quadrature.sparse(n_factors, level, rule="kpn")` が節点 `(Q, D)` と基底重みを
   データとして返す形になる。`Quadrature.gauss_hermite`（§15.44）と同じく `CompiledProblem.nodes` と `node_log_base` に入り、
   MVN 潜在分布は、標準の固定節点を再重み付けする（EM の厳密な構造が保たれるが、$\Sigma$ が $I$ から離れるほど精度が落ちる）か、
   Cholesky 因子で節点を動かす（mirt と同じ）。どちらもコア全体に `node_sign` 配列と符号付きの `logsumexp` が要り、どちらも
   上の問題は解決しない。

   **代替案。**
   - *双因子・二層モデルの縮約*（§17.1、§17.2）: 厳密で、実装済み。高次元の確認的構造で最もよく使われるものを
     $(1+1)$ 次元または $(P+1)$ 次元の格子で扱える。
   - *準モンテカルロ*（Halton, 1960）: 重みが正で等しいので、E-step、項目の M-step、単調性、Oakes がそのまま使える。
     固定点 $\Phi^{-1}(\mathbf u_q)$ に §15.44 の $\phi(\cdot;\boldsymbol\mu,\Sigma)/\phi(\cdot;0,I)$ の再重み付けを
     組み合わせれば、潜在分布の厳密な M-step も保たれる。誤差はおよそ $O((\log Q)^D/Q)$。5,000 点の E-step は現在の
     3 次元格子の 1.5 倍で、#152 のランク $D$ 分解が入れば安くなる。mirt の `QMCEM` が参照になるが、mirt は毎サイクル
     節点を動かすので、両者の一致は QMC の誤差まで（上の 3 次元の当てはめで約 $2\times10^{-3}$）。
   - *適応的 Gauss–Hermite*（Schilling & Bock, 2005）: 点あたりの精度は最も高い（5 次元でパターンごとに 243 節点が
     5,000 点の QMC に勝つ）。しかし節点がパターンごとなので、共有節点の表 $\bar n_q$, $\bar r_{jkq}$ とそれを使う
     項目ごとの M-step がなくなり、Oakes は適応の部分も微分しなければならず、mirt には EM の参照値がない。
   - *MH-RM*（Cai, 2010, *Psychometrika* 75(1)）と MCEM: 確率的。mirt にはどちらもあるが、決定論的な BA-EM の
     設計の外（§1 の非目的）。MH-RM は後に、求積ではなく別の推定法として加えた（§42）。

   **mirt と R の参照値。** mirt 1.48 には `method = "QMCEM"`（`sfsmisc::QUnif` の `leap = 409` の Halton 点を `qnorm`
   に通し、毎サイクル $\boldsymbol\mu$ と $\operatorname{chol}(\Sigma)$ で動かす。重みは等しく、既定は 5,000 点。Oakes の
   SE は使える）、`"MCEM"`、`"MHRM"` があり、$D\ge4$ の EM では QMCEM か MCEM を勧めるメッセージを出す。疎格子はない。
   `technical = list(customTheta = ...)` は利用者の節点を受け取るが、重みは密度から作るので、符号付きの基底重みは
   渡せない。R の `SparseGrid`（Heiss–Winschel の GQN・KPN の表）と `mvQuad` は則を作るだけで、IRT モデルは当てはめない。
   `SparseGrid` は生成器の参照値に使う。

## 13. 実装上の決定（M1）
1. **M-step の Newton**: 勾配・Hessian はすべて JAX の自動微分（`jax.grad` / `jax.hessian`）で得て、手書きの解析微分は持たない。
   ループ（ステップ更新と line search）だけ自前で書く: 自由座標のマスク付き Newton。固定座標は Hessian を $-I$・勾配 0 に置き換えて動かさない。
   Newton 方向が上昇方向でない（Hessian が負定値でない）ときは勾配方向に切り替える。ステップ幅は
   $2^{-k}\ (k=0,1,\dots,29)$ を `lax.while_loop` で順に試し、目的関数が減らず範囲内に収まる最初の（最大の）ものを採る
   （該当なしなら動かない）。jit 内に Python 分岐を持ち込まないための形。項目の `vmap` の下では全項目が止まるまで
   （通常 $k=0$ か $1$ で）回り、30 候補をすべて評価することはない（#150。候補点と受理条件は以前の 30 候補一括評価と
   同じなので、選ばれるステップも同じ）。値・勾配・Hessian は 1 回の forward-over-reverse（`value_and_grad` の
   `jacfwd`、値と勾配は補助出力）で得る。局所パラメタ $n\le4$ で `jnp.linalg.solve` の代わりに展開した $LDL^\top$ を
   使う案は計測して採らなかった（2PL/3PL/GRM で warm の改善がなく、コンパイルが約 0.3 秒延びる）。
   「減らない」は丸め誤差を許す: 現在の値 $f_0$ より $64\,\varepsilon\max(|f_0|,1)$ 以内だけ小さい試行値は同値とみなして
   受理する（#256）。最大点の近くでは Newton ステップによる真の増加（$\approx\tfrac12\delta^\top H\delta$、ステップ
   $10^{-7}$ で約 $10^{-12}$）が $Q$ の丸め誤差と同じ大きさになり、厳密な判定 $f\ge f_0$ では丸め誤差だけでステップが
   半減され、続けて 4 回半減されることもあった。すると EM の変化量が 1 反復だけ厳しい `tol` を下回り、反復値が
   最大点からまだ約 $10^{-6}$ 離れているのに止まった（2 群の 2PL を `tol=1e-9` で推定したときに起きた）。既定の
   `tol=1e-4` はこの水準よりずっと大きい。
2. **FreeMap**: family ごとに `free_index (J_f, P_f)`（固定は -1）と `fixed_values`。
   $\xi=\text{where}(\text{free\_index}\ge0,\ \eta[\text{free\_index}],\ \text{fixed})$。
   M-step 後は `eta.at[free_index].set(xi, mode="drop")` で戻す。M1 では `free_id` を異なる項目間で共有すると
   `SpecificationError`（§4.3、M5 で対応）。
3. **M1 の範囲外は明示的に拒否**: 多母集団（`group=`）、欠測（NaN）、等間隔以外の求積は M2 以降。
   E-step 自体は欠測マスクを持つ形で書くが、照合（V9）が済むまでデータ層で拒否する。
   全員が同じ反応の項目は MLE が発散するので `SpecificationError`。
   （多母集団と欠測は M2 で有効にした。§14。）
4. **依存**: pandas は必須依存（結果は DataFrame で返す）、polars は任意依存。
5. **SE**: $\eta$（自然尺度）に対する情報行列。Oakes は $Q(\eta\mid\eta')$ を
   `jax.jacfwd(jax.grad(Q, 0), argnums=(0, 1))` で微分。直接法は周辺対数尤度の `jax.hessian`。
   両者は恒等式として一致するので、内部整合テストは機械精度近く（相対 1e-6）で比較する。

## 14. 実装上の決定（M2）
1. **群ごとの項目パラメタ**: ParameterTable は群 × 項目 × パラメタの行を持ち、既定では群ごとに別の `free_id`
   （mirt `multipleGroup` の既定と同じ）。`equal_across_groups(items=..., params=None)` は指定項目の行を群間で
   同じ `free_id` にする。Core では family ごとに `free_index (G, J_f, P_f)`。
2. **項目内の局所パラメタ**: 項目 $j$ が群間で共有するパラメタを含めて解くため、項目ごとに局所ベクトル
   $u_j$（長さ $G\cdot P_f$ のパディング付き）を作り、`local_index (G, J_f, P_f)` で $\xi^{(g)}_j=u_j[\text{local}]$ と展開する。
   M-step は $\sum_g Q_{jg}(\xi_j^{(g)}(u_j))$ を $u_j$ についてマスク付き Newton で最大化し（§13.1）、`vmap` する。
   `free_id` は項目をまたがない（M5 まで）ので、局所ベクトルは項目内で閉じる。
3. **E-step の群**: $\ell_{pq}$ は全群ぶん `einsum("pjk,gjqk->pgq")` で計算してから各パターンの群を取り出す
   （$P\times J\times Q\times K$ の中間配列を作らない）。$\bar r$ は `(G, J_f, K, Q)`。
4. **群の指定**: `Model.with_groups(**latents)` のキーワード順で群を定義し、最初が参照群。`fit(..., group=labels)`
   の値はこの群名と一致しなければならない（過不足は `SpecificationError`）。`with_groups` なしで `group=` を
   渡すのもエラー。
5. **識別性（多群）**: 平均について、群を節点・切片の共有 `free_id` を辺とするグラフを作り、各連結成分に
   「平均が固定された群」または「固定された切片」が 1 つ以上あることを要求する（分散は傾きで同様）。
   必要条件であり十分条件ではない。自由な平均を持つ群がアンカー 1 項目だけで連結している場合は警告する。
6. **FIPC**: `Model.fix_from(bank, items=..., parameterization="slope_intercept" | "irt")` で項目パラメタを固定し、
   潜在分布は利用者が `with_latent(Normal.free())` で自由にする（既定は変えない。§4.5 の識別性検査で許可される）。
   IRT 表記（$b$）は $d=-ab$ で変換する（2PL のみ。GRM は $b_k$ → $d_k=-ab_k$）。
7. **GRM**（Samejima, 1969）: $P(y\ge k\mid\theta)=\sigma(a\theta+d_k)$、$d_1>\dots>d_{K-1}$、カテゴリは $0..K-1$。
   対数確率は端のカテゴリを $\log\sigma(-z_1)$、$\log\sigma(z_{K-1})$、中間を
   $\log\sigma(z_k)+\operatorname{log1mexp}(\log\sigma(z_{k+1})-\log\sigma(z_k))$ で安定に計算する
   （log1mexp は両分岐の入力を安全域に丸める二重 where で勾配の NaN を防ぐ）。順序制約は line search で
   有限値でない候補を棄却することで守る。family は `GRM(n_categories=K)` の $K$ ごと。データに現れないカテゴリが
   ある項目は閾値が発散するので `SpecificationError`。
8. **欠測（MAR）**: NaN を `-1` に符号化し、E-step で one-hot を全 0 にして尤度から除く（§4.2 の $m_{pj}$）。
   全員欠測の項目はエラー。初期値は観測値だけから計算する。not-reached は扱わない（§12-3 はこれで決着）。
9. **照合の格子**: 潜在分布の平均・分散が自由な照合（V4, V5）は、VALIDATION.md の方針どおり mirt・flexpyirt とも
   81 点・$[-8,8]$（刻み 0.2 は既定と同じ）で行う。

## 15. 実装上の決定（M3）
1. **3PL・4PL 項目モデル**: `ThreePL()`（$P(y=1\mid\theta)=g+(1-g)\sigma(a\theta+d)$、Birnbaum, 1968）と
   `FourPL()`（$P(y=1\mid\theta)=g+(u-g)\sigma(a\theta+d)$、Barton & Lord, 1981）は、内部パラメタ
   `(a, d, g, u)`（mirt と同じ名前）を持つ 1 つの共通カーネル `FourPLKernel` を共有する。これにより 3PL と
   4PL は 1 つの family にまとまる（Rasch と 2PL が `DichotomousKernel` を共有するのと同じ）。`ThreePL` は
   既定で `u = 1` を固定し、`FourPL` は `u` を自由推定する。
2. **自然尺度と有界アクティブセット Newton**: `g`, `u` は $\eta$ 上も自然尺度のままとし、自由パラメタの範囲は
   `0 < g < 1`, `0 < u < 1`（固定値としての `g = 0` や `u = 1` は許可し、$g < u$ を課す）。標準誤差もそのまま
   自然尺度で得られる（mirt の `coef(..., printSE=TRUE)` は `logit(g)` / `logit(u)` と logit 尺度の SE を
   返すため、照合時はデルタ法 $SE_g = g(1-g)\,SE_{\mathrm{logit}(g)}$ で変換する）。マスク付き Newton
   （`_newton.py`）では、箱 `(lower, upper)` の外に出る座標は他の座標のステップを縮める代わりに境界までの中点へ
   進め、境界から $10^{-8}$ 以内で勾配が外側を向く自由座標はそのステップで固定する（$\varepsilon$-active set;
   Bertsekas, 1982）。これにより、境界に張り付いた漸近線が `a`, `d` の収束を妨げず、目的関数の増加判定により
   EM の単調性も保たれる。
   `BAEM(m_step_scale="unconstrained")` はこの箱の代わりに logit / log 座標を使う（§15.47）。既定はこの
   アクティブセット Newton のまま。
3. **$g=0$・$u=1$ での数値安定性**: 対数確率を
   $$\log P_1 = \operatorname{logaddexp}\big(\log g,\ \log(u-g)+\log\sigma(z)\big),\qquad
   \log P_0 = \operatorname{logaddexp}\big(\log(1-u),\ \log(u-g)+\log\sigma(-z)\big)$$
   （$z=a\theta+d$）で計算する。二重 `where`（$g=0$ または $u=1$ では $\log$ の引数を $1$ に差し替えたうえで
   本体分岐を選ぶ）により、`g = 0` や `u = 1` を固定しても 2PL と厳密に一致する対数確率と、全パラメタ
   （固定座標を含む）に対する有限な勾配・Hessian を返す。不正な漸近線（$u\le g$、$g<0$、$u>1$）は NaN を
   返して line search に棄却される（`validate_table` でも事前に拒否する）。
4. **初期値**: $[0.01,0.99]$ に丸めた正答率 $p_j$ から $g_j^{(0)}=\min(0.2,\,p_j/2)$、
   $u_j^{(0)}=\max(0.95,\,(1+p_j)/2)$（4PL）または $1$（3PL）として $g_j^{(0)}<p_j<u_j^{(0)}$ を満たすようにし、
   $a_j^{(0)}$ は 2PL と同じ項目−残余相関の式（§4.10）、$d_j^{(0)}$ は漸近線の幅で換算した正答率
   $(p_j-g_j^{(0)})/(u_j^{(0)}-g_j^{(0)})$ に 2PL の切片の式を適用する。
5. **表示と FIPC**: `FitResult.items` は引き続き `b = -d/a` を追加し、`g`, `u`, `g_se`, `u_se` は
   ParameterTable から自動的に現れる。`Model.fix_from()` は `"slope_intercept"`・`"irt"` のどちらでも
   `g`, `u` をそのまま渡し、3PL 項目では `u` 列を省略できる。
6. **HeywoodWarning**: 推定後、`fit()` はすべての自由な項目パラメタを検査し、有限の境界から `1e-4` 以内に
   到達したパラメタ（0 や 1 に近い `g`, `u`）または $|a|>20$ の自由な傾きがあれば、該当する項目名を列挙した
   `flexpyirt.errors.HeywoodWarning` を 1 回発する。
7. **識別性**: `g`, `u` は潜在変数の尺度も位置も担わない（`slope_params=("a",)`, `intercept_params=("d",)`）。
   したがって漸近線を固定しても潜在分布の平均や分散は識別されない。
8. **GPCM・PCM 項目モデル**: `GPCM(n_categories)`（Muraki, 1992）と `PCM(n_categories)`（Masters, 1982）は `n_categories` ごとに
   共通カーネル `GPCMKernel(n_categories)` を共有する。カテゴリは `0..K-1`（`n_categories >= 2` を検証）で、mirt の
   `itemtype="gpcm"` と同じ傾き・切片形式（採点係数 $\mathrm{ak}_k=k$ と $d_0=0$ を固定し、パラメタに含めない）:
   $$P(y=k\mid\theta)=\frac{\exp(k\,a\theta+d_k)}{\sum_{c=0}^{K-1}\exp(c\,a\theta+d_c)},\qquad d_0=0.$$
   内部パラメタは `(a, d1, ..., d{K-1})`。対数確率は `jax.nn.log_softmax` で計算する（数値安定で滑らかな微分を
   持ち、`d` に順序制約は不要）。`PCM(n_categories)` は既定で `a = 1` を固定し、単一群の既定潜在分布ルール（§4.5）を
   拡張して、全項目が `Rasch` または `PCM` のとき $N(0,\sigma^2)$（分散自由）とする（多値データに対する mirt の
   `itemtype="Rasch"` と同じ）。`n_categories = 2` では `GPCM(2)` は `TwoPL` に、`PCM(2)` は `Rasch` に厳密に一致する。
9. **GPCM/PCM の初期値・識別性・推定可能性**: $a_j^{(0)}$ は 2PL と同じ項目−残余相関の式（PCM は `1.0`）。
   各ステップの初期値を累積比率 $p_{jc}=\operatorname{clip}(\hat P(y_j\ge c),\,0.01,\,0.99)$ から
   $\delta_{jc}^{(0)}=\operatorname{logit}(p_{jc})\sqrt{1+(a_j^{(0)}/1.7)^2}$ とし、その累積和を
   $d_{jk}^{(0)}=\sum_{c=1}^{k}\delta_{jc}^{(0)}$ とする。識別性は `slope_params=("a",)`、
   `intercept_params=("d1", ..., "d{K-1}")`。自由パラメタを持つ項目では `0..K-1` の全カテゴリがデータに
   観測されている必要がある（GRM と同じ、`_check_estimable` で検査）。
10. **GPCM/PCM の表示と FIPC**: `FitResult.items` は GPCM / PCM 項目についてステップ困難度
    $b_k=-(d_k-d_{k-1})/a$（$d_0=0$）を `b1`…`b{K-1}` として表示し、2PL / Rasch / 3PL / 4PL（`b = -d/a`）と
    GRM（`bk = -dk/a`）の表示は同一モデルに混在しても変えない。`Model.fix_from(..., parameterization="irt")` は
    これを $d_k=-a\sum_{c=1}^{k}b_c$ で逆変換し、PCM 項目では `a` 列の省略を許す。
11. **SQUAREM スキーム S3（Varadhan & Roland, 2008）**: `lax.while_loop` 内の `_core.squarem` として実装。
    採択点 $\theta_0$ から EM 写像 $F$ を 2 回適用して $\theta_1=F(\theta_0)$、$\theta_2=F(\theta_1)$ を得て、
    $r=\theta_1-\theta_0$、$s=\theta_2-\theta_1$、$v=s-r$ からステップ長
    $\alpha=\min(-\|r\|_2/\|v\|_2,\,-1)$ を計算する（$\|v\|_2=0$ または非有限なら $\alpha=-1$）。
    $\delta=\alpha+1\le 0$ と置くと $\theta'(\alpha)=\theta_0-2\alpha r+\alpha^2 v$ は代数的に
    $\theta'(\alpha)=\theta_2-2\delta s+\delta^2 v$ と一致し、$\delta=0$ で桁落ちなく厳密に $\theta_2$ になるうえ、
    $-1$ への半減（$\alpha\leftarrow(\alpha-1)/2$）が単に $\delta\leftarrow\delta/2$ になる。
12. **SQUAREM の単調性・実行可能性の安全装置**: $\alpha<-1$ のとき、ループ前に `FamilyBlock.slot_lower/upper` と
    `LatentBlock.lower/upper` から一度だけ抽出した座標ごとの厳密境界 `(lower, upper)`（`_core._eta_bounds`）で
    $\theta'(\alpha)$ の実行可能性を検査する（M-step と完全に同一の境界: 潜在分散 $>0$、$0<g,u<1$、ユーザー編集の
    境界を含む）。境界内のときのみ `lax.cond` で $\theta'$ での E-step を行い、対数事後が有限かつ
    $\ge\ell(\theta_1)$ なら採択する（GRM の閾値逆転や 4PL の $g\ge u$ もカーネルが NaN を
    返すため棄却される）。棄却された場合は内側の `lax.while_loop` で $\delta$ を最大 10 回半減する。採択された
    $\theta'$ には安定化 EM ステップ $\theta_{\text{new}}=F(\theta')$ を 1 回適用し、その M-step は採択を決めた E-step の
    期待度数を使う（その反復の EM 評価回数 3）。$\delta=0$（$\alpha=-1$、EM の像 $\theta_2$）は比較なしで採択する。
    すべて棄却された場合は $\theta_{\text{new}}=\theta_2$ をそのまま採る（EM 評価回数 2）。$F$ が単調なので
    $\ell(\theta_1)\ge\ell(\theta_0)$ であり、採択点では常に $\ell(\theta_{\text{new}})\ge\ell(\theta_0)$ が保たれる。
    **変更（#155）**: 以前の基準は $\max(\ell(\theta_2),\ell(\theta_0))$ で、$\theta_2$ と候補で `marginal_loglik` を
    評価し、そのあと安定化ステップのために $\theta'$ で別に E-step を行っていた。1 反復あたり周辺対数尤度の評価が 2 回
    余分にかかっていた。新しい基準 $\ell(\theta_1)$ は $\theta_1$ での E-step で手に入り、なお $\ell(\theta_0)$ 以上なので、
    単調性は変わらない。単群のベンチマークケースと $G=10$ では採択されたステップが
    以前と同じ（`3pl_n5000_j30` は安全装置が 1 回減った）。$G=50$ と $G=200$ では経路が変わる（§15.50）。
13. **SQUAREM の API 既定値・履歴・警告**: `BAEM(squarem: bool = False)` は、mirt との wall-time ベンチマーク
    （JIT コンパイル時間や問題規模ごとの得失を含む）を M3 後半で行うまで通常の EM を既定に保つ。停止条件は
    $\max_i|\eta^{(t+1)}_i-\eta^{(t)}_i|<\text{tol}$ のまま。`FitResult` に `n_em_evaluations`（$F$ の総評価回数、
    通常 EM では `n_iter` と同値）と `n_safeguards`（安全装置が $\alpha$ の縮小または $\theta_2$ への退避を行った
    反復数、通常 EM では 0）を追加し、`history` は `squarem` の有無にかかわらず統一スキーマ
    （`iter`, `loglik`, `max_change`, `em_evaluations`, `safeguard`）を持つ。`ConvergenceWarning` は `max_iter`
    到達時に安全装置・退避回数を含めて報告するほか、収束した SQUAREM でも $\theta_2$ への完全退避
    （`3 * n_iter - n_em_evaluations`）が 5 回以上かつ全反復の 50% を超えた場合に発する（部分縮小しつつ加速した
    反復では不要な警告を出さない）。
14. **事前分布と自然尺度 MAP 目的関数（M3, §4.7）**: `NormalPrior(mean, sd)`, `LogNormalPrior(mean_log, sd_log)`,
    `BetaPrior(a, b)` を `priors.py` の公開 frozen dataclass とし、パラメタ検証（`SpecificationError`）と `log_pdf(x)` を
    実装する。事前分布はヤコビアンなしの自然尺度で評価する（R mirt 1.46 の `LL.Priors` でも `expbeta` が
    `dbeta(plogis(logit_g), a, b, log = TRUE)` を logit ヤコビアンなしで評価することを確認済み。mirt 1.46 の
    `DerivativePriors` / `BL.LL` の不具合は VALIDATION.ja.md に記録）。`BetaPrior.log_pdf` の $\log B(a, b)$ は
    float64 で ~1e-7 の誤差を持つ `jax.scipy.special.betaln` ではなく `gammaln(a) + gammaln(b) - gammaln(a + b)` で
    計算し、完全な float64 精度を保つ。
15. **事前分布の指定・表編集・適用範囲**: `Model.prior(*, param, dist, items=None)` で選択した項目の `param` に全群
    共通の事前分布を付ける。ParameterTable に `prior` 列（`object` 型、未指定は `None`）を追加し、`fit(..., table=...)`
    は表で編集された事前分布を受け取って検証する（不正なオブジェクト、自由パラメタの初期値が
    事前分布の開区間台の外にある場合、境界が台と交わらない場合、同一 `free_id` の行で事前分布が矛盾する場合は
    `SpecificationError`）。固定パラメタは事前分布を無視し、群間で共有されるパラメタ（同一 `free_id`）は **1 回だけ**
    数える。潜在分布の行には §53 の事前分布だけを置ける。
16. **分岐なしの Core 事前分布表現**: `CompiledProblem` は自由パラメタごと（`free_id` ごとに 1 件）の
    `priors: PriorBlock`（`kind: (n_free,) int32`、`param1/param2: (n_free,) float64`）を持ち、`eval_log_prior` が
    全分岐で二重 `where` ガードを使って評価する（未選択分岐やパディング `PRIOR_NONE = 0` から NaN/inf 勾配が漏れない）。
    `m_step` では `slot_free_index` で項目局所スロットへ事前分布をギャザーして `q_item` に加算し、項目ごとの分解（§14.2）と
    共有パラメタの 1 回計上を保つ。`compile_problem` は自由スロットの `slot_lower`/`slot_upper` を事前分布の台
    （`LogNormalPrior` は `(0, inf)`、`BetaPrior` は `(0, 1)`）と交差させ、ParameterTable のモデル定義域を変えずに有界 Newton と
    SQUAREM が台を守るようにする。
17. **MAP の結果・履歴・SQUAREM 安全装置・事後 SE**: `FitResult.loglik` は周辺対数尤度のみとし、
    `FitResult.log_posterior` に $\ell(\hat\eta)+\log\pi(\hat\eta)$（事前分布なしでは `loglik` と同値）を返す。
    `history` は統一スキーマ `("iter", "loglik", "log_posterior", "max_change", "em_evaluations", "safeguard")` を持ち、
    EM・SQUAREM とも `log_posterior` が単調非減少で、SQUAREM 安全装置も `log_posterior` を比較する。自由パラメタに
    1 つ以上事前分布がある場合、`FitResult.aic` と `FitResult.bic` は `loglik` で計算しつつ `FlexpyirtWarning` を出す。
    `information_oakes` は $Q(\eta\mid\eta')$ に `log_prior(prob, e)` を足し、`information_hessian` は
    `log_posterior(prob, e)` を微分することで、両者とも厳密に $-\nabla^2_\eta\log\pi(\hat\eta)$ を加える。
18. **表示用 IRT 閾値のデルタ法 SE（M4, §7）**: 各 `ItemKernel` に `irt_names`（例: `("b",)` や
    `("b1", ..., "b{K-1}")`）、`irt_dependency_indices`（各閾値に入る内部パラメタの添字）、純粋 JAX 関数
    `irt_thresholds(params)`（2PL / Rasch / 3PL / 4PL は $b = -d/a$、GRM は $b_k = -d_k/a$、GPCM / PCM は
    `jnp.diff` による $b_k = -(d_k - d_{k-1})/a$、$d_0 = 0$）を持たせる。`FitResult.items` ではカーネルごとに
    キャッシュした jit 関数 `(irt_thresholds, jax.jacfwd(irt_thresholds))` で表示値とヤコビアン
    $J = \partial g/\partial\xi$ を手書き微分なしで同時に評価する。各閾値 $m$ について、その閾値に入る自由パラメタの
    `free_id` で `FitResult.vcov` を参照し、$\operatorname{Var}(g_m(\hat\xi)) \approx J_m\Sigma_\xi J_m^\top$
    （Casella & Berger, 2002; Oehlert, 1992）を計算する。固定パラメタは分散に寄与しない（$a=1$ 固定の
    Rasch / PCM では `b_se = d_se` / `b1_se = d1_se`、PCM のステップ差は $\operatorname{Cov}(d_{k-1}, d_k)$ を含む）。
    群間等値制約は同一の `free_id` を共有するため自動的に共有パラメタの共分散が使われる（傾き `a` のみ共有・切片 `d` は
    群別といった部分等値も含む）。`vcov` が `None` または非正定値（NaN）のとき、および閾値に入るパラメタがすべて固定
    （FIPC の固定項目や `a, d` 固定で `g` 自由の 3PL など）のとき、`b_se` / `bk_se` は NaN とする。
19. **結果の要約表示（`FitResult.summary()` と `FitResult._repr_html_()`）（M4, §2 ④）**:
    `FitResult.summary(*, digits=4)` はモデルと推定種別（`MMLE` / `MAP`）、データ規模とパラメタ数、群情報、
    収束状況・反復回数・EM 評価回数（0 でなければ SQUAREM の安全装置回数か Anderson のやり直し回数も）、SE 手法、求積格子、対数尤度・対数事後確率・
    AIC・BIC、潜在分布表、および項目パラメタ表（`b_se` / `bk_se` を含む）を読みやすいプレーンテキストで返す。事前分布が
    有効なときは、AIC / BIC が MLE ではなく MAP 推定値での周辺対数尤度を使う旨を本文に注意文として記載し、描画時に重複した
    `FlexpyirtWarning` を出さない。`FitResult._repr_html_()` は同じ内容を外部リソースなし・ライト／ダーク両対応の素の
    HTML/CSS で描画し、すべての名前を `html.escape()` でエスケープする。`__repr__` は短い 1 行要約のまま保つ。
20. **構造化 Oakes とチャンク分割 Hessian による高速化・省メモリ化（M3, §4.8, §9）**:
    初期の `information_oakes` は問題全体に対して `jax.jacfwd(jax.grad(q, argnums=0), argnums=(0, 1))(eta, eta)`
    を走らせており、全 $n_{\text{free}}$ 方向を同時に E-step へ通すため `(n_free, P, Q)` の巨大中間配列と
    方向ごとの密な $J$ 項目 einsum を生じていた。2PL・$N=20{,}000, J=40$（ユニークパターン $19{,}926$ を
    $P=32{,}768$ にパディング、$Q=61$、$n_{\text{free}}=80$）では EM 本体が ~0.43 s なのに対し、ウォーム時 ~2.66 s
    （コールド 5.46 s）・ピーク RSS 増分 ~6.11 GB を要していた。構造化実装は Oakes の恒等式を厳密に保ち、
    項目カーネル・潜在分布・事前分布の微分をすべて JAX 自動微分のみから求める:
    - **単一 E-step の再利用**: `_e_step_details` で期待度数 `counts` と事後重み $h_{pq}$ を一度だけ計算し、
      `e_step` と共有する。
    - **第 1 項のブロック構造**（`_oakes_own_hessian`）: $\partial^2 Q_{\mathrm{post}}/\partial\eta\,\partial\eta^\top$
      を項目局所スロットごとの `vmap(jax.hessian)`（`m_step` と同じ構成で固定境界座標を微分しない）、
      群ごとの潜在 `(mean, var)` に対する `vmap(jax.hessian)`、`prob.priors` に対する対角
      `vmap(jax.grad(jax.grad(...)))` に分解し、`(n_free, n_free)` へ scatter-add する。
    - **交差項の構造化**（`_oakes_cross_hessian`）:
      $Q(\eta\mid\eta')=\sum_p c_p\sum_q h_{pq}(\eta')\,\psi_{pq}(\eta)$・
      $h_{pq}(\eta')=\operatorname{softmax}_q(\psi_{pq}(\eta'))$ から
      $\partial^2 Q/\partial\eta\,\partial\eta'^\top|_{\eta'=\eta}=\sum_p c_p(\sum_q h_{pq}s_{pq}s_{pq}^\top-\bar s_p\bar s_p^\top)$
      （$s_{pq}=\nabla_\eta\psi_{pq}$、$\bar s_p=\sum_q h_{pq}s_{pq}$；Oakes, 1999; Louis, 1982）を得る。
      項目・潜在のスコア表を `jax.jacfwd` で一度求め、各 `(g, j, k, s)` で $\bar r$ 重み付き $q$ 平均を引く
      （$s_{pq}-\bar s_p$ は代数的に不変で、差の桁落ちを防ぐ）。群ごとにパターン分割 `lax.scan` で度数 0 の
      パディングチャンクを `lax.cond` でスキップしながら節点別カテゴリ共起行列
      $C_{g,q}=\sum_{p\in g}c_p h_{pq}x_p x_p^\top$ と $\sum_{p\in g}c_p\bar s_p\bar s_p^\top$ を蓄積し
      （`(Q, B, D)` 作業配列を ~32 MB に抑え、`(P, Q, n_free)` や `(P, D)` を実体化しない）、
      続けて $q$ 方向の `lax.scan` で $\sum_q L_{g,q}^\top C_{g,q} L_{g,q}$ を縮約する（`(G, Q, D, n_free)` も実体化しない）。
    - **直接 Hessian のチャンク分割**: `information_hessian` は全 $n_{\text{free}}$ 方向を一括微分する代わりに
      `jax.linearize(jax.grad(log_posterior), eta)` を基底ベクトル 8 本ずつ `lax.scan` で評価する。
    - **参考計測値**（同一の 2PL $N=20{,}000, J=40$、CPU、独立サブプロセスでのウォーム 5 回中央値、他ジョブ並行稼働下）:
      `information_oakes`: ウォーム **2.658 s → 0.0843 s**（約 31.5 倍高速）、コールド **5.464 s → 0.365 s**
      （約 15 倍高速）、ピーク RSS 増分 **6,110 MB → 9.6 MB**；
      `information_hessian`: ウォーム **0.768 s → 0.602 s**（約 1.28 倍高速）、コールド **1.215 s → 0.898 s**、
      ピーク RSS 増分 **4,991 MB → 612 MB**。
      V1–V11（2PL, Rasch, GRM, 2 群アンカー, FIPC, 欠測, 3PL, GPCM, PCM, MAP 事前分布）すべてで旧
      `jacfwd(grad(q))` 実装との差は $\max|\Delta I|/\max|I|\le 8.8\times 10^{-16}$（要素別相対誤差
      $\le 3.1\times 10^{-12}$、`tests/test_oakes.py`）。
    - **他の処理がない状態での計測**（メンテナー、同じ 2PL $20{,}000\times40$ データ、EM 約 0.41 s を含む
      ウォーム 5 回の中央値）: `fit(..., se="oakes")` 3.39 s → **0.50 s**（Oakes 部分は約 2.98 s → 約 0.09 s）、
      `se="hessian"` 1.16 s → 1.07 s。共分散行列は従来の実装と最大要素比 $8.5\times10^{-16}$ で一致。
    - **交差項の縮小と 1 回のパスでのサンドイッチ（#151）**: 交差項に 3 つの変更を入れる。どれも同じ和の
      厳密な書き換えである。
      (1) *完全なファミリーではカテゴリ 0 の列を落とす。* ファミリーのどの項目にも欠測のあるパターンが
      なければ $\mathbb 1[y_{pj}=0]=1-\sum_{k>0}\mathbb 1[y_{pj}=k]$ なので、
      $d_{j,y_{pj},q}=d_{j0q}+\sum_{k>0}\mathbb 1[y_{pj}=k](d_{jkq}-d_{j0q})$ となる。$d_{j0q}$ は
      $L_q$ の定数行（行 0）に移し、残りの列は $d_{jkq}-d_{j0q}$ にする。2PL では $D$ が半分
      （$1+2J$ から $1+J$）になる。`FamilyBlock.complete` は静的なフラグで、`compile_problem` で実際の
      パターン行から 1 回だけ決める（パディング行はカテゴリ 0・度数 0 なので除く）。`y` を置き換える
      コード（`_jsi.without_item`、`fit` のウェイト・クラスタ付きサンドイッチの meat）はすべて
      `_core.with_responses` を通り、ここでフラグを `False` に戻す。そのときは列を落とす形を使わない
      だけである。フラグが静的なので、完全な問題と欠測のある問題は別々にコンパイルされる。この費用は
      ファミリー構成ごとに 1 回で、項目ごとではない（ジャックナイフは除いた項目すべてで 1 回のコンパイル
      を使い回す）。
      (2) *$C_q$ の上三角。* $C_q$ は対称なので、各チャンクでは上三角だけを 1 回の GEMM
      `w.T @ (x[:, iu] * x[:, ju])`（形 `(Q, D(D+1)/2)`）で作る。`_oakes_t1` が群ごとに 1 回だけ
      対称行列に戻してから $\sum_q L_q^\top C_q L_q$ を計算する。チャンクの大きさは 1 行あたり
      `D(D+1)/2 + Q` 要素で見積もる。
      (3) *サンドイッチの一体化。* `information_oakes_and_cross_product` は Oakes の情報行列と
      スコアの外積和 $\sum_p c_p s_ps_p^\top$ を同じパターンのパスで返す。生のスコア $s_p$ は中心化した
      $\bar s_p$ に、パターンのカテゴリで集めた $q$ に依存しない中心化の量を足したもの
      （$\sum_q h_{pq}=1$ なので厳密）。事前分布の対角は §17.5 と同じく引く。`fit()` はウェイトも
      クラスタもない `se="sandwich"` でこれを使う（あるときは従来どおり別々に呼ぶ）。次元縮約のある
      モデル（双因子、two-tier。§17.1–§17.2）と $n_{\text{free}}=0$ は関数の中で別々の呼び出しに戻る。
      計測（他の処理がない 16 コアの Linux、jit した関数のウォーム 7 回の最小、秒。「tri」と「drop」は
      それぞれの変更だけ。base は #150）:

      | ケース | base Oakes | tri | drop | 採用（両方） | base Oakes + 外積和 | 一体化 |
      |---|---|---|---|---|---|---|
      | 2PL 20000×40 | 0.177 | 0.123 | 0.110 | **0.077** | 0.514 | **0.090** |
      | 2PL 5000×40 | 0.049 | 0.042 | 0.026 | **0.021** | 0.146 | **0.023** |
      | 3PL 5000×30 | 0.046 | 0.028 | 0.023 | **0.021** | 0.134 | **0.024** |
      | GRM(4) 2000×20 | 0.022 | 0.024 | 0.023 | **0.014** | 0.075 | **0.014** |
      | 2 群 6000×30 | 0.059 | 0.034 | 0.034 | **0.026** | 0.158 | **0.028** |
      | 200 群（ブロック化）† | 5.22 | – | 3.76 / 3.96 | 3.84 / 3.82 | 23.1 | 3.44 / 3.94 |

      † 8 コアに固定し、残りのコアでは他の処理が動いていた。各変種 2 回。

      単群・2 群のすべてのケースで、両方を入れたものがどちらか片方だけより速い。200 群では列を落とす効果が大半で、上三角の効果は測れないが損もない（負荷の高いマシンでの
      以前の計測では GRM で tri だけのほうが速かったが、再現しなかった）。コールドの時間は目に見えては
      変わらない。Oakes の情報行列と外積和は、これらのケースで base と
      $\max|\Delta|/\max|I|\le 8\times10^{-16}$ で一致する（200 群では Oakes が $3\times10^{-16}$、外積和が $5\times10^{-15}$）。`tests/test_oakes.py` は、完全な形と欠測の
      ある形、多数のチャンク、4 群のブロック化、ジャックナイフでのリセット、一体化した形と別々の呼び出し
      を比べる。
21. **スコアリング API と共通の Core 構成（M4, §8）**: `FitResult.score(data, *, method="EAP", group=None, item_names=None, key=None, n_draws=5)` は `Literal["EAP", "MAP", "ML", "WLE", "PV"]` に対応する。
    EAP（`_core.eap`）の挙動と結果は変更しない。新規スコアリングカーネルは純粋 JAX の Core モジュール `_scoring.py` に置き、EAP と同じくユニークな `(group, pattern)` 圧縮とバケットへのパディング（§4.1）を行い、欠測反応（`y == -1`）をマスクで除外し、データ値に依存しない静的形状で `jit` 実行する。PV 以外に `key` を渡した場合、PV で `key` が未指定または不正な場合、不正な `method` や `n_draws` の場合は `SpecificationError` を送出する。
22. **MAP スコアリング（`method="MAP"`、M4, §8）**: 回答者の群の推定済み正規潜在分布 $(\mu_g, \sigma_g^2)$ を（求積格子ではなく）**連続**事前分布として $f_{\mathrm{MAP}}(\theta)=\log L(\theta\mid y) - (\theta-\mu_g)^2/(2\sigma_g^2)$ を最大化し、最頻値で $\mathrm{SE}=(-f''_{\mathrm{MAP}}(\hat\theta))^{-1/2}$ を計算する。最適化はユニークパターンに `vmap` した安全装置つき 1 次元 Newton 上昇法（`_newton_1d`、初期値は EAP）で行う: 微分 $f', f''$ はすべて JAX 自動微分から求め、$f''\ge -10^{-12}$（3PL / 4PL の非凹領域など）では勾配上昇方向へフォールバックし、ステップ幅 $2^{-k}\delta$（$k=0..29$、ステップ長上限 `10.0`）を `vmap` で一括評価して目的関数が減少することを防ぐ。全項目欠測の行は $\log L\equiv 0$ となるため連続事前分布の最頻値 $\mu_g$ と標準偏差 $\sigma_g$ を返す（全欠測で事前分布の平均・SD を返す既存の EAP と整合。mirt は全手法で全欠測行を `NA` に落とす点が異なる）。
23. **ML スコアリング（`method="ML"`、M4, §8）**: 同じ `vmap` 済み安全装置つき 1 次元 Newton（初期値 EAP。凹でないモデルでは格子からも探索する: 項目 52）で $[-20, 20]$ 上（mirt の既定 `max_theta = 20` に対応）において $f_{\mathrm{ML}}(\theta)=\log L(\theta\mid y)$ を最大化し、観測情報量から $\mathrm{SE}=(-f''_{\mathrm{ML}}(\hat\theta))^{-1/2}$ を求める（mirt 既定の `expected.info = FALSE` に一致）。極端パターンの規約: 全欠測は `(NaN, NaN)`、全観測項目が低 $\theta$ 側の端カテゴリ（$a_j>0$ なら `0`、$a_j<0$ なら `K_j-1`）のときは `(-inf, NaN)`、高 $\theta$ 側の端カテゴリのときは `(+inf, NaN)`。非凹モデル（3PL / 4PL）で全端カテゴリ以外でも有限の内部最大値を持たないパターン（当て推量により低得点パターンで $\log L(\theta)$ が $\theta\to -\infty$ へ単調増加する場合など）も検出し、$|\hat\theta|$ が `±20` の上限に達した・$f''(\hat\theta)\ge 0$・$\mathrm{SE}>30$（`mirt:::ML` の閾値）・$f(\pm 20) > f(\hat\theta)$ のいずれかで `±inf` と SE NaN を返す。`±inf` の符号は、$f(\pm 20) > f(\hat\theta)$ が成り立つときにのみ優越する端点から決め、それ以外は $\operatorname{sign}(\hat\theta)$ に従う（`mirt:::ML` の `Inf * sign(est)` に一致）。特に、3PL の二峰性対数尤度で $-\infty$ の下側漸近線が厳密に凹な内部の局所最頻値を上回る場合、flexpyirt は真の大域上限である `(-inf, NaN)`（本来の最尤推定）を意図的に返すのに対し、mirt 1.46.1 の EAP 出発の局所 `nlm` 探索は内部の局所最頻値で停止するため両者は異なる（`v11_3pl` の 3,790 ユニークパターン中 25 件。この判定により、`nlm` 有限差分 Hessian が `SEest > 30` 判定をすり抜ける境界ケースもあわせて正しく扱える。VALIDATION.ja.md V13 参照）。
24. **WLE スコアリング（`method="WLE"`、M4, §8）**: Warm (1989) の重み付き最尤推定を、Jeffreys / Firth (1993) の罰則付き対数尤度 $f_{\mathrm{WLE}}(\theta)=\log L(\theta\mid y)+\tfrac{1}{2}\log I(\theta)$ の $[-20, 20]$ 上での最大化として同じ `vmap` 済み安全装置つき 1 次元 Newton（初期値 EAP）で解く。ここで $I(\theta)=\sum_{j:\,y_j\ge 0}\sum_k P_{jk}(\theta)\,(\partial\log P_{jk}/\partial\theta)^2$ は観測項目にわたる Fisher テスト情報量であり、各カーネルの `log_prob` に対する `jax.jacfwd` のみで計算する（手書き微分なし、全項目ファミリーで動作）。停留条件は $\partial\log L/\partial\theta + J(\theta)/(2I(\theta)) = 0$（$J(\theta)=\partial I/\partial\theta$）と恒等的に一致し、2PL・Rasch・GRM・GPCM・PCM・3PL・4PL のすべてで `mirt:::WLE.mirt` と一致する（指数型分布族では $J=\partial I/\partial\theta$ が Warm の $\sum P'P''/P$ と恒等的に一致し、3PL / 4PL / GRM では Firth の Jeffreys 事前分布バイアス補正および mirt と一致する）。極端パターン（全最低・全最高）でも有限の推定値を与え、全欠測パターンは $I(\theta)=0$ のため `(NaN, NaN)` を返す。SE は JAX 自動微分による $(-f''_{\mathrm{WLE}}(\hat\theta))^{-1/2}$ であり、mirt の既定 `fscores(..., method="WLE", full.scores.SE=TRUE)` と一致する（Warm の漸近式 $I(\hat\theta)^{-1/2}$ は mirt の `expected.info=TRUE` に対応し、短いテストや極端パターンで差が出る。VALIDATION.ja.md V13 参照）。
25. **Plausible values（`method="PV"`、M4, §8）**: 回答者ごとに事後分布 $p(\theta\mid y_i;\mu_{g(i)},\sigma_{g(i)}^2)$ から独立な `n_draws` 個（既定 `5`）の標本を抽出し、`pv1..pvM` 列の DataFrame を返す。求積格子による離散化を避けて連続な標本を得つつ `jit` 内で静的形状・高速動作を保つため、圧縮・バケットへパディングしたユニークパターンごとに推定済みモデルの求積区間 `[quad.lower, quad.upper]` 上の細かい等間隔格子（`501` 点）で事後密度を評価し、台形則で $[0, 1]$ 上の区分線形 CDF を構成したうえで、`jax.random.uniform(key, (N_pad, n_draws))`（回答者数 `N` も 2 のべき乗 `N_pad` へパディングして `N` にスライス）に対し分岐なしの `searchsorted(..., side="right")` 線形補間で逆 CDF 抽出を行う。同じ反応パターンの回答者は事後 CDF を共有しつつ独立な一様乱数を用いるため独立な標本となり、全欠測行は群の事前分布から抽出される。明示的な JAX PRNG の `key`（`jax.random.key` または `jax.random.PRNGKey`、未指定・不正は `SpecificationError`）が必須で、`key` に対して完全に決定的。
26. **`FitResult` の JSON 入出力 API とバージョン付き形式（M4, API §7）**: `FitResult.to_json(path=None, *, indent=2) -> str` は推定結果を厳格な JSON 文字列に直列化し、`path`（`str` または `os.PathLike`）が指定された場合は UTF-8 ファイルにも書き出す。`FitResult.from_json(source) -> FitResult` はファイルパスまたは JSON 文字列から再推定なしで復元する。素の JSON のみを使い、`pickle` や `eval` は一切使わない。最上位オブジェクトには `"format": "flexpyirt.FitResult"`、`"schema_version"`（§15.46 の命名リファクタから 4、双因子モデル（§17.1）から 5、two-tier モデル（§17.2）から 6、標本ウェイト（§17.4）から 7。それより前の version のファイルも読める）、および書き出した版を記録する `"flexpyirt_version": flexpyirt.__version__` を持たせる。`FitResult` は `_model`・`_quadrature` とあわせて推定設定 `_method: BAEM` も保持し、メタデータ全体が往復保存できるようにする。`from_json` は入口で `check_precision()` を呼ぶ（§44 以降はフラグの型で計算し、`PrecisionError` は出さない）。
27. **厳格な JSON と正確な float64 往復保存（M4）**: 書き出しは `json.dumps(..., allow_nan=False)` で厳格な RFC 8259 JSON のみを出力し、読み込みは `json.loads` に `parse_constant` を渡して生の `NaN`/`Infinity` リテラルを `SpecificationError` で拒否する。有限な IEEE-754 float64 値は通常の JSON 数値（Python の `repr` 厳密な最短 10 進表現）として書き出し、`-0.0` を含むすべての有限 float64 をビット単位で正確に往復保存する。浮動小数点型のフィールド（無制約の `lower`/`upper`、固定または未計算の `se`、非正定値の `vcov` など）に現れる非有限値（`NaN`, `+Inf`, `-Inf`）は明示的に文字列 `"NaN"`, `"Infinity"`, `"-Infinity"` として符号化する。これらを浮動小数点へ復号するのはスキーマ上 float 型のスロットのみであるため、項目名や群名などの文字列フィールドとは衝突しない。
28. **明示的レジストリと完全な状態保存（M4）**: 項目モデル（`"2PL"`, `"Rasch"`, `"3PL"`, `"4PL"`, `"GRM"`, `"GPCM"`, `"PCM"`、多値モデルでは `n_categories` を含む）、潜在分布（`"Normal"`）、事前分布（`"NormalPrior"`, `"LogNormalPrior"`, `"BetaPrior"`）、求積（`"equispaced"`）、推定手法（`"BAEM"`）は `_json.py` の明示的な名前レジストリで（逆）直列化する。未知の `format` タグ・スキーマ版・レジストリ名・不正な JSON・整合しない表や行列形状は明確なメッセージつきで `SpecificationError` を送出する。完全な `Model` 仕様（項目名と順序、項目モデル、`fixed`, `latent`, `groups`, `equal`, `priors`）と、`estimate`・`se` を含む検証済み `ParameterTable`（ユーザーによる `table=` 編集もそのまま保持）、`vcov`、`loglik`/`log_posterior`、収束情報と `history`、`quadrature`、`method`、`se_method`、`n_obs` をすべて保存する。`_eta` は `parameters` の検証済み自由行から直接復元し（`free_id` が `0..n_free-1` に連続であること、共有 `free_id` の `estimate` が一致すること、`vcov` 形状が整合することを検証）、推定値の重複を持たせない。復元後の `FitResult` はすべての公開属性・`items`・`latent`・`summary()`・`_repr_html_()`・`aic`/`bic`・全 5 手法の `score()` で完全に同一の結果を返す。
29. **確認的 2–3 次元 MIRT の仕様とカーネル（M4, §4.9, §6）**:
    `Model.with_factors(factors, *, correlated=True)` で 2 または 3 個の名前つき因子と負荷項目の確認的パターン（`Mapping[str, ItemSelector]`）を指定する。1 項目が複数因子に負荷すること（交差負荷）を許し、各因子には 1 項目以上が必要で、すべてのモデル項目がいずれか 1 因子以上に負荷しなければならない。負荷しない因子の傾きは 0 に固定する。`with_factors()` を呼ばない `Model.uniform(...)` / `Model.from_items(...)` は厳密に 1 次元（`n_factors=1`）のままビット単位で挙動を変えない。4 つのカーネル（`DichotomousKernel`, `FourPLKernel`, `GradedKernel`, `GPCMKernel`）はすべて静的な `n_factors: int = 1` と `with_factors(n_factors)` を持ち、線形予測子 $z = \mathbf a^\top\boldsymbol\theta + d$（$D=1$ は `params[0] * theta[:, 0]`、$D \in \{2, 3\}$ は `theta @ params[:D]`）を評価するため、既存の 7 項目モデル（`TwoPL`, `Rasch`, `ThreePL`, `FourPL`, `GRM`, `GPCM`, `PCM`）がすべて 2・3 次元でそのまま動作する。$D > 1$ では内部パラメタ名が mirt に合わせて `a1..aD`, `d`（GRM / GPCM / PCM は `d1..d{K-1}`）となり、1 次元用の表示閾値（`b` / `bk`）は省略する。$D > 1$ での `with_latent()` と `fix_from(..., parameterization="irt")` は `SpecificationError` を送出する（$D > 1$ の多母集団は §15.43）。
30. **直積求積と多変量正規潜在分布の厳密 M-step（M4, §4.4, §4.9）**:
    `Quadrature.default(n_factors)` は mirt の `select_quadpts` に合わせた既定値（1 次元 `61`、2 次元 `31` → $961$ 点、3 次元 `15` → $3{,}375$ 点、区間 $[-6, 6]$）を返し、`Quadrature.grid(n_factors)` が `(Q, D)` の直積格子を返す（`nodes()` は 1 次元の `(n_points,)` のまま）。`CompiledProblem.nodes` の形状は `(Q, D)`。$D \in \{2, 3\}$ の多変量正規潜在分布は `ParameterTable` と `LatentBlock` 上で自然尺度の `(mean_1..D, var_1..D, cor_ij...)`（$L_2 = 5$, $L_3 = 9$、$1 \le i < j \le D$）としてパラメタ化する: $\Sigma_{ii} = v_i > 0$（`lower = 0`）、$\Sigma_{ij} = \rho_{ij}\sqrt{v_i v_j}$ かつ $\rho_{ij} \in (-1, 1)$（`lower = -1, upper = 1`）。分散が 1 固定（2PL / GRM / 3PL / 4PL / GPCM の既定）では `cor_ij` が $\Sigma_{ij}$ と一致するため mirt の `COV_ji` およびその SE と直接一致し、全項目が `Rasch` または `PCM` の場合は `cor_ij` に加えて `var_1..var_D` も既定で自由推定とする。`mvn_log_weights(nodes, params)` は $D = 1$ では従来の `normal_log_weights` にそのまま振り分け、$D \in \{2, 3\}$ では相関行列の正定値性を Sylvester の判定法（主座小行列式 $> 0$）と二重 `where` で保護しつつ、閉形式二次形式（$D = 2$）または Cholesky + `solve_triangular`（$D = 3$）と `log_softmax` で格子上の正規化対数重みを計算する。正定値領域内部では滑らかで NaN のない微分を与え、非正定値候補は NaN を返して境界つき Newton の直線探索および SQUAREM の安全装置で棄却される。1 次元（§4.4）と同様、潜在 M-step は離散化後の厳密な $Q_g^{\text{lat}} = \sum_q \bar n_{gq}\log w_{gq}$ を最大化する（EM の単調性と Oakes 恒等式の厳密性を保つ）。
31. **$D > 1$ の識別性・符号不定性・初期値（M4, §4.5, §4.10）**:
    `_check_identification_mirt` が推定前に必要条件を検査する: 各因子に有効な負荷（自由または非ゼロ固定）が 1 つ以上あること、自由な `var_m` には非ゼロ固定の `a{m}` が 1 つ以上あること、自由な `mean_m` にはその因子に負荷する項目のうち切片が固定されたものが 1 つ以上あること、確認的な回転識別のため $c_m$ 個の自由な相関に関わる因子 $m$ は少なくとも $c_m$ 個の固定負荷（通常は 0 固定）を持ち、非ゼロ固定負荷のない 2 因子が同一の自由負荷集合を共有しないこと（Bollen, 1989; Reckase, 2009）。**符号不定性**: $\theta_m$ とすべての $a_{jm}$・$\mu_m$・$\rho_{mm'}$（$m' \neq m$）の符号反転で周辺尤度は不変（1 次元と同様）。逆転項目や自然尺度 SE を不自然な境界で歪めないよう傾き自体は非有界（`(-inf, inf)`）のまま保ち、各因子の向きは因子別項目−残余相関から $1/\sqrt{L_j}$（$L_j$ は項目 $j$ が負荷する因子数。切片・漸近線には $\|\mathbf a_j^{(0)}\|$ を使用）で計算する厳密に正の既定初期傾き $a_{jm}^{(0)} \in [0.25, 3.0]$ と、常に正定値な相関初期値 `0.0`（$R^{(0)} = I_D$）によって正の方向に揃える。編集済み表である因子の初期傾きがすべて 0 の場合は `SpecificationError` で弾く。
32. **多次元の結果・Oakes SE・EAP スコアリング（M4, §4.8, §8）**:
    Core 層の E-step・M-step・SQUAREM・構造化 Oakes（`_oakes_own_hessian`, `_oakes_cross_hessian`）・チャンク分割 Hessian はすべて `(Q, D)` 節点と `(G, L_D)` 潜在ブロックに対して静的形状・自動微分のみでそのまま動作する。`FitResult.items` は `a1..aD`, `d`（`d1..`）とその SE を表示し、`FitResult.latent` は `mean_1..D`, `var_1..D`, `cor_ij` とその SE を表示する。`FitResult.score(data, method="EAP")` は宣言した因子順に `theta_<factor>`, `se_<factor>` 列を返す。`"MAP"`（§15.39）、`"ML"`・`"WLE"`（§15.41）、`"PV"`（§15.42）も使える。
33. **多次元 `FitResult` の JSON 入出力（schema version 2、M4）**: JSON のモデルオブジェクトに `"factors"`
    （`null`、または宣言順の `{"name", "items"}` のリスト）と `"correlated_factors"` を保存し、`to_json()` /
    `from_json()` が 2–3 次元の結果（`items`・`latent`・`parameters`・`vcov`・`summary()`・EAP スコア）を厳密に
    往復保存する。読み込み時は因子構造を `Model.with_factors()` で組み立て直すので、宣言時と同じ検証がかかり、
    固定値・等値制約・事前分布は多次元のパラメタ名（`a1`..`aD`）で検査する。因子を持つモデルは `latent`・`groups` を
    持ってはならない。`schema_version` は 2。因子を保存する前に書かれた version 1 のファイルも読み込めるが、
    新しい 2 つのキーを含んではならない。`model_parameter_schema()` は `build_table()` と同じく `a1`..`aD` に
    傾きの範囲を繰り返す。
34. **経験ヒストグラム（`EmpiricalHistogram`）の仕様・KKT 下限・モーメント制約付き参照群 M-step（M3, §4.4, §4.5, §12-1 解決）**:
    `EmpiricalHistogram(*, min_weight: float = 1e-10)` を `flexpyirt` から公開する不変 dataclass とし、生成時に
    `0 < min_weight < 1`、コンパイル時に `min_weight * Q < 1` を検証する（`SpecificationError`）。
    `Model.with_groups()` で `EmpiricalHistogram` と `Normal` を混在させると `SpecificationError` を送出する
    （EH を使うときは全群が EH）。重みの初期値は求積格子上の標準正規密度をフロア付き単体へ射影したものとする。
    EH の M-step では、標準化しない群（焦点群と FIPC 時の参照群）について
    $\max_{w\in\Delta^{Q-1},\,w_q\ge\tau}\sum_q\bar n_{gq}\log w_q$（$\tau=\texttt{min\_weight}$）を KKT water-filling
    $w_{gq}=\max(\tau,\,c_g^*\bar n_{gq})$ で厳密に解く（`jnp.sort` で $O(Q\log Q)$。どの節点も下限に当たらなければ
    $\bar n_{gq}/N_g$ と厳密に一致）。標準化する参照群（連結成分に固定切片がなければ `standardize_mean`、非ゼロの固定傾きが
    なければ `standardize_var`；FIPC では両方偽、Rasch / PCM では平均のみ。平均なしの分散のみは `IdentificationError`）では、
    線形のモーメント制約 $\sum_q w_q\theta_q=0$ と（`standardize_var` のとき）$\sum_q w_q\theta_q^2=1$ を加える
    （`eh_constrained_weights`）。$\phi_q=(1,\theta_q,\theta_q^2)$ と乗数 $\lambda$ について KKT 解は
    $w_q=\max\{\tau,\,p_q/\lambda^\top\phi_q\}$（$p_q=\bar n_{0q}/N_0$）で、$\lambda$ は滑らかな凸の双対
    $G(\lambda)=\sum_q[p_q\log w_q(\lambda)-(\lambda^\top\phi_q)w_q(\lambda)]+\lambda^\top c$ を
    $\{\lambda^\top\phi_q>0\ \forall q\}$ 上で最小化する（Boyd & Vandenberghe, 2004, §5.2）。$\lambda=(1,0,0)$ から
    減衰 Newton（未知数 $K\le 3$、`lax.while_loop`、定義域を出ないバックトラック）で、制約残差 $\nabla G$ が $10^{-13}$ 未満に
    なるまで解く。これは識別された集合上で潜在 Q 関数を厳密に最大化するので、EM は厳密に単調で、参照群ヒストグラムは毎反復で
    平均 0・分散 1 を満たし、項目パラメタは変換しない。すべての $p_q>0$（E-step の期待度数は常にそう）なら最小点は内部にある。
    ある $p_q=0$ でその節点に質量が必要な場合は双対の下限が境界にあり Newton が途中で止まるので、最終的な参照群モーメントが
    目標から $10^{-8}$ を超えてずれていれば `fit()` が `ConvergenceWarning` を出す。
35. **EH のパラメタ数カウントと条件付き項目標準誤差（M3, §4.8）**:
    EH の重みは `FitResult.n_params`（および `aic`/`bic`）にパラメタとして数える: 参照群は
    $Q - 1 - \mathbf{1}[\text{standardize\_mean}] - \mathbf{1}[\text{standardize\_var}]$（平均・分散とも標準化なら
    $Q-3$、Rasch / PCM は $Q-2$、FIPC は $Q-1$）、各焦点群は $Q-1$。標準誤差については、既定 61 点格子上の
    $G(Q-1)$ 個の離散ヒストグラム重みすべてを含めた同時観測情報行列は数学的にランク落ちする（解析的な IRT 項目尤度が
    $\mathbb R^Q$ 内の低次元部分空間しか張らず数値ランクが約 $20\ll 60$ となり、境界・フロア節点では曲率が 0 または負になる）。
    そのため、`information_oakes` と `information_hessian` は**収束した EH 重み $\hat w$ を固定した条件での自由な項目パラメタの
    条件付き観測（事後）情報行列**を計算する。これにより `vcov` の正定値性と `oakes == hessian` の厳密な恒等性（相対差
    $<10^{-10}$）が保たれ、R `mirt` の `vcov(m)` の形状（`n_free_items × n_free_items`）および `SE.type = "Richardson"`
    （`mirt:::BL.LL` が `EHPrior` を固定）の定義と一致する。EH モデルの `ParameterTable` は項目行のみを持つ
    （EH 重みは `Model.parameter_table()` ではなく `fit()` に渡される `Quadrature` に依存するため、`__latent__` 行を持たない）。
36. **EH に対する平方根重み尺度での SQUAREM（M3, §4.6）**:
    `EmpiricalHistogram` で `BAEM(squarem=True)` を使う場合、SQUAREM は $z_{gq}=\sqrt{w_{gq}}$ として
    $(\eta_{\text{items}},\,z)$ の結合ベクトル上で外挿し、候補は $w_{gq}\propto z_{gq}^2$（$z$ の符号によらず常に単体上）の後、
    期待度数に使うのと同じ M-step 写像（KKT 下限。標準化する参照群では §15.34 のモーメント制約付き I 射影で、実行可能な入力は
    そのまま返す）で戻す。射影がモーメント制約を $10^{-10}$ を超えて満たさない候補は NaN にし、単調性安全装置
    （`log_posterior(cand) >= max(log_posterior(theta2), log_posterior(theta0))`、$\delta$ を最大 10 回半減し不適なら
    $\theta_2$ へ退避）で棄却させる。平方根尺度では多項分布の Fisher 情報が等方的（$4I$）になる。最初に決めた中心化対数重み
    （softmax）尺度では、尤度にほとんど影響しないほぼ空の節点がステップ長を支配する（$w\approx10^{-9}$ で $\log w$ が 1 単位
    ずつ動く）。V6a と自由推定の 2PL の 2 例（21 点・61 点）で、softmax 尺度では安全装置が反復の 99% 超で作動したのに対し、
    平方根尺度では 1% 未満で、21 点の例では 3.5 倍速く収束し、他の例でも同じ反復数でより高い対数尤度に達した。通常 EM・SQUAREM
    ともに収束判定は $\max(\max_i|\Delta\eta_i|,\;\max_{g,q}|\Delta w_{gq}|)<\text{tol}$（自然尺度の項目変化と確率尺度の重み変化）を用いる。
37. **EH のスコアリング（M3, §8）**:
    `EmpiricalHistogram` モデルに対する `FitResult.score()` は、`"EAP"`（推定済み求積格子上で群ごとの推定 EH 重みを
    事前分布とする事後平均・SD）、`"ML"`・`"WLE"`（尤度のみ、Normal と同一）、および `"PV"`（各群の EH 密度を `prob.nodes`
    から 501 点の細格子へ線形補間・再正規化して台形則逆 CDF 抽出）に対応する。`method="MAP"` は 2 階微分可能な連続事前分布を
    要するため EH モデルでは `SpecificationError` を送出する（なお R `mirt` 1.46.1 の `fscores(..., method="MAP")` は
    `EHW` 重みを暗黙に無視して $N(0,1)$ を使う）。
38. **EH の結果報告と JSON 入出力（M3, §2 ④, §15.26–§15.28）**:
    EH モデルでは、`FitResult.latent` が群ごとの 4 次までの要約モーメント — 列
    `("group", "mean", "var", "sd", "skewness", "kurtosis")`（`kurtosis` は Fisher の超過尖度 $\mu_4/\sigma^4 - 3$、
    正規分布で `0`）— を返し、新しい属性 `FitResult.latent_weights` が列 `("group", "node", "weight")` の DataFrame
    を返す（`Normal` モデルでは `None`）。モーメント表と重み表の双方を `FitResult.summary()` と `FitResult._repr_html_()`
    に含める。`_json.py` の潜在分布レジストリに `"EmpiricalHistogram"`（`{"type": "EmpiricalHistogram", "min_weight": ...}`）
    を登録し、EH 結果にはトップレベルキー `"latent_weights"`（形状 `(G, Q)`。読み込み時に有限・厳密に正・和が 1・`n_groups`
    および `quadrature.n_points` との整合を検証；`Normal` モデルでは省略かつ存在すれば拒否し、既存の schema_version 1 の
    ペイロードと完全互換）を保存する。`_n_eh_params` は読み込み時に `(model, parameters, quadrature)` から決定的に再計算する。
39. **多次元モデルの MAP スコアリング（M4, §8）**: $D \in \{2, 3\}$ の `score(method="MAP")` は、推定した多変量正規
    （$\Sigma_{ij}=\rho_{ij}\sqrt{v_iv_j}$）を連続な事前分布として
    $f(\boldsymbol\theta)=\log L(\boldsymbol\theta\mid y)-\tfrac12(\boldsymbol\theta-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\boldsymbol\theta-\boldsymbol\mu)$
    を EAP から出発して最大化する。安全装置つき $D$ 次元 Newton（`_newton_nd`: 自動微分の Hessian が負定値なら Newton 方向、
    そうでなければ勾配。ステップのノルムを 10 で打ち切り、ステップ幅 $2^{-k}$（$k=0..29$）を同時に評価して $f$ が減少しない
    ようにする）を使う。SE は mirt の `fscores(method = "MAP")` と同じく
    $\big[(-\nabla^2 f(\hat{\boldsymbol\theta}))^{-1}\big]_{mm}^{1/2}$。全欠測行は事前分布の平均と $\sqrt{\Sigma_{mm}}$ を返す。
    $D > 1$ の `ML`・`WLE` は §15.41、`PV` は §15.42。
40. **S-X2 項目適合度（M5、`FitResult.item_fit`）**: `Normal` 潜在分布の単一群 1 次元モデルと欠測のないデータに対する
    Orlando と Thissen（2000, 2003）の S-X2。期待割合
    $E_j[s,k]=\sum_q P_{jk}(\theta_q)L_{-j}(s-k\mid\theta_q)w_q/\sum_q L(s\mid\theta_q)w_q$ を、推定時の求積格子と潜在分布の重みの上で
    Lord–Wingersky 漸化式（Lord & Wingersky, 1984）から合計得点 $1,\dots,S-1$ について求め、各得点の観測人数を掛ける。
    度数の少ないセルは `mirt:::collapseCells`（mirt 1.46–1.48）を 1 行ずつ移植した処理でまとめる（1 件だけの行をまとめる前に
    計算した行のフラグを後で使う点も含め、統計量と自由度が一致するようにヒューリスティックをそのまま再現する）。
    $df_j$ = 残ったセル数 − 行数 − 項目 $j$ の自由パラメタ数 − 潜在分布の自由パラメタ数で、mirt と同じ（mirt はすべての項目から
    潜在分布のパラメタ数を引く）。RMSEA と $\chi^2$ の p 値も mirt に合わせる。表の計算は推定後の NumPy 処理（形がデータに依存
    するので `jit` の外）で、カテゴリ確率は JAX の項目カーネルから得る。EH・欠測データは照合するまで
    `SpecificationError`（mirt は S-X2 で欠測を補完し、EH の重みを無視する）。多母集団は §15.45、確認的多次元モデル
    （直積格子）は §16.19。
41. **多次元モデルの ML・WLE スコアリング（M4, §8）**: $D \in \{2, 3\}$ で、`"ML"` は $\log L(\boldsymbol\theta\mid y)$ を、
    `"WLE"` は Jeffreys/Firth の罰則つき $\log L(\boldsymbol\theta\mid y)+\tfrac12\log\det\mathbf I(\boldsymbol\theta)$
    （`mirt:::WLE.mirt`; Warm, 1989; Wang, 2015。$\mathbf I$ は観測項目の期待テスト情報行列で自動微分から求める）を、
    範囲 $|\theta_m|<20$（mirt の `max_theta`）で、範囲つきの `_newton_nd` により EAP から出発して最大化する。SE は目的関数の
    負の Hessian の逆行列の対角の平方根。ML: 観測された反応がすべて最低（最高）の生カテゴリのパターンは全次元で
    $-\infty$（$+\infty$）を返す（mirt も最適化の前にそうする）。範囲の端に達するか SE が 30 を超えた次元は $\pm\infty$
    （SE は NaN）を返し、残りの次元の SE は負の Hessian のその次元のブロックの逆行列から求める。mirt はそのような次元を
    $\pm20$ 近くの有限値で SE 0 として止めることがある（`diag(hessian) > 0` による部分選択のため）が、flexpyirt は符号付きの
    無限大を返す。WLE は極端なパターンでも有限。全欠測行は NaN を返す。
42. **多次元モデルの plausible values（M4, §8）**: $D \in \{2, 3\}$ で、ユニークなパターンごとの事後分布
    $\log L(\boldsymbol\theta\mid y)-\tfrac12(\boldsymbol\theta-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\boldsymbol\theta-\boldsymbol\mu)$
    （連続な多変量正規の事前分布）を、EAP ± 6 事後 SD（推定時の格子の範囲で切る）にわたる次元あたり 61 点（2 次元）または
    25 点（3 次元）のそのパターン専用の等間隔格子で評価する。各抽出は離散化した事後分布からセルを選び
    （`jax.random.categorical`）、セル内で一様なゆらぎを加えるので連続な値になる。ゆらぎにより分散は $\Delta_m^2/12$
    （2 次元で事後分散の約 0.2%、3 次元で約 0.6%）大きくなる。回答者ごとの鍵は `jax.random.split(key, N)` から作るので、
    同じパターンの回答者でも独立で、`key` に対して決定的。メモリを抑えるためパターンと回答者を `lax.map` で分割して処理する。
    列名は `pv<m>_<factor>`。統計的に検証する: 4,000 回抽出すると標本平均・SD・相関が格子上の事後分布とモンテカルロ誤差の
    範囲で一致する（mirt の既定の plausible values は正規近似なので参照にはしない）。
43. **多次元の多母集団モデル（M4, §4.5, §4.9）**: `with_factors()` と `with_groups()` は順序を問わず組み合わせられる
    （潜在分布は `Normal` のみ。`EmpiricalHistogram` は 1 次元のまま）。各群の `Normal` はすべての因子に適用され、その
    `mean` / `var` と `free_mean` / `free_var` がその群の `mean_1..D` / `var_1..D` を決め、`cor_ij` はすべての群で
    `with_factors(correlated=...)` に従う（mirt の `COV = F1*F2` での `multipleGroup(..., invariance = c(anchors, "free_means",
    "free_var"))` と同じ）。識別性は、§15.31 の回転の検査を群ごとに行い、尺度・位置のつながりを因子ごとに群をまたいで調べる:
    群は共有する自由な `a{m}`（尺度）や因子 $m$ に負荷する項目の共有する自由な切片（位置）でつながり、自由な `var_m` / `mean_m`
    は固定された非ゼロの `a{m}`・固定された切片・そのパラメタを固定した群のいずれかにつながっていなければならない（なければ
    群と因子を示して `IdentificationError`）。JSON の形式はすでに群と因子を保存する（§15.33）。因子を持つモデルは `Normal` の
    群を持てる。
44. **Gauss–Hermite 求積（`Quadrature.gauss_hermite(n)`、§4.9）**: $e^{-x^2}$ に対する Gauss–Hermite 則 $(x_q, w_q)$
    （Golub & Welsch, 1969; `numpy.polynomial.hermite.hermgauss`）から固定節点 $\theta_q=\sqrt2x_q$ と、節点ごとの固定の
    対数基準重み $b_q=\log(w_q/\sqrt\pi)+\tfrac12\theta_q^2$（直積則では次元について和）を作る。潜在分布の重みは
    $\operatorname{softmax}_q\big(b_q+\log\phi(\boldsymbol\theta_q;\boldsymbol\mu,\boldsymbol\Sigma)\big)$、つまり $N(0,1)$ の
    Gauss–Hermite 則を $\phi(\cdot;\boldsymbol\mu,\boldsymbol\Sigma)/\phi(\cdot;0,I)$ で重み付け直したもので、節点は動かず、
    自由な平均・分散・相関でも EM の構造（E-step、厳密な潜在 M-step、Oakes、SQUAREM）はそのまま。
    `CompiledProblem.node_log_base` が $b_q$（等間隔格子では 0）を持ち、潜在分布の対数重みを作るすべての箇所
    （`_normal_logw`）で加える。潜在分散が 1 より十分大きいと裾で重みの比が大きくなり精度が落ちる。`EmpiricalHistogram` は
    等間隔格子が必要（`SpecificationError`）。$D=1$ の PV は自前の細かい等間隔格子で抽出する（基準重み 0）。JSON は
    `{"type": "gauss_hermite", "n_points": n}` を保存する。`scipy.integrate.quad` と比べて検証（$N(0.3, 1.4)$ の周辺対数尤度、
    61 節点で相対誤差 $1.2\times10^{-10}$）し、非常に細かい等間隔格子での推定とも比べた（分散自由の Rasch、41 節点と
    $[-12,12]$ の 401 点: 推定値は $2\times10^{-10}$ 以内。2 次元 2PL、$31^2$ と $121^2$: $5\times10^{-7}$ 以内）。
    mirt は EM で Gauss–Hermite を使わない。
45. **多母集団モデルの S-X2（M5, §15.40）**: `item_fit(data, group=...)` は、mirt の `itemfit()` が `multipleGroup` の
    推定結果に対して行う（`MGC2SC`）のと同じく、群ごとに S-X2 を計算する。群 $g$ の回答者から観測表と $N_s$ を作り、
    期待割合には群 $g$ の項目パラメタと潜在分布の重み $w_{gq}$ を使い、$df_{gj}$ = 残ったセル数 − 行数 − 群 $g$ での
    項目 $j$ の自由パラメタ数 − 群 $g$ の潜在分布の自由パラメタ数（群間で共有するアンカーはどの群でも数え、平均 0・分散 1
    を固定した参照群は引かない）。RMSEA は群の $N_g$ を使う。各群ですべてのカテゴリが観測されている必要がある。結果の先頭に
    `group` 列がつく。mirt 1.48 と照合した（V15）: V4 の 2 群 2PL を mirt の推定値で、Science（GRM）をすべての項目を等値にして
    2 群に分けたものを mirt の推定値で（mirt はそこで項目パラメタが約 2e-4 収束しきらない）評価し、自由度は一致、S-X2 は
    相対 1e-6 以内。

46. **命名のリファクタ（スキーマ版 4）**: 公開名を mirt/R の引数名ではなく Python の慣習に合わせる。項目モデルは
    `n_categories`（旧 `n_cat`）、`Quadrature.equispaced`・`Quadrature.default` は `bounds=(lower, upper)`（旧 `lim`）を
    取り、既定の点数は `quadrature.DEFAULT_N_POINTS`。事前分布はすべて `Prior` で終わる（`NormalPrior`、
    `LogNormalPrior(mean_log, sd_log)`、`BetaPrior(a, b)`。旧 `LogNormal(meanlog, sdlog)`・`Beta`）。
    `FitResult.item_fit(min_cell=...)`（旧 `mincell`、mirt の名前）。文字列の選択肢は snake_case
    （`parameterization="slope_intercept"`、`link(method="stocking_lord")`）。`Model.is_eh` は
    `Model.is_empirical_histogram` にする。未リリースのため旧名は非推奨エイリアスを残さずに削除する。JSON の
    `schema_version` は 4 で、項目モデルは `n_categories` を保存し、事前分布は `"NormalPrior"`・`"LogNormalPrior"`
    （キー `mean_log`・`sd_log`）・`"BetaPrior"` で登録する。version 1–3 のファイルも読める: 検証の前に
    `_upgrade_legacy_names` が `n_cat`・`LogNormal`/`meanlog`/`sdlog`・`Beta` を version 4 の名前に置き換える。
    内部カーネルの数式記号（`G`, `Q`, `K_f` など）と `LinkResult.A`/`B`（Kolen & Brennan, 2014 のリンキング定数）は
    そのまま残し、mirt のセル併合の移植（`_itemfit.collapse_cells`）は行ごとに照合できるよう mirt の局所変数名を保つ。
47. **M-step の非拘束尺度（任意、`BAEM(m_step_scale="unconstrained")`、#15、V45）**: $\eta$・ParameterTable・
    事前分布・標準誤差・SQUAREM はすべて自然尺度のまま（§4.7、§15.2）。M-step のマスク付き Newton
    （`_newton.newton_ascent`。項目ごと・連結成分・潜在分布・two-tier 潜在分布の M-step が使う）だけを非拘束の尺度で
    走らせられる。`BAEM.m_step_scale: Literal["natural", "unconstrained"]` の既定は `"natural"`（§15.2 の有界
    アクティブセット Newton）なので、既存の結果は変わらない。
    - **対象の座標**: `"unconstrained"` では、M-step の箱 `(lower, upper)`（表の範囲と事前分布の台の積集合、§15.16）
      の自由座標をそれぞれ
      $$z=\begin{cases}\operatorname{logit}\frac{x-l}{u-l}, & l,u\text{ が有限},\\
      \log(x-l), & l \text{ だけ有限},\\ \log(u-x), & u \text{ だけ有限},\\
      x, & \text{範囲なし}\end{cases}$$
      で写す（逆変換は $x=l+(u-l)\,\sigma(z)$、$x=l+e^{z}$、$x=u-e^{z}$）。これで $g$・$u$ は logit、潜在分散
      （混合分布の `rvar_c` も）は log、$(-1,1)$ の MVN 相関は $2\operatorname{atanh}(\rho)$ になる。規則は
      パラメタ名ではなく範囲で決まる: 傾きは $(-\infty,\infty)$ のままで**変換しない**（$\exp(a)$ の尺度は
      $a>0$ という制約を足すが、負の傾きは正当）。ただし `LogNormalPrior` や利用者が編集した範囲で箱が
      $(0,\infty)$ になった傾きは $\log a$ で最適化する。箱がすでに課している以上の制約は足さない。
    - **目的関数とステップ**: Newton は $f(T^{-1}(z))$ を最大化する。$f$ は同じ自然尺度の目的関数（期待完全データ
      対数尤度 + 自然尺度の対数事前分布）。$z$ での勾配と Hessian は $T^{-1}$ を通した自動微分（連鎖律）で得る。
      目的関数は $z$ の密度ではないので Jacobian 項は足さない。ステップは箱を除いて §15.2 と同じ: $z$ での Newton
      方向、上昇方向でなければ勾配、$k<30$ の $2^{-k}$ 半減。候補は、自然尺度の値 $x=T^{-1}(z)$ が自由座標で
      `(lower, upper)` の真に内側にあり（飽和した $\sigma(z)$ が境界に丸められたものは棄却）、目的関数が有限で
      $f(x_{\text{cand}})\ge f(x)$ のときだけ採る。反復点は自然尺度で持ち、比較も $f(x)$ そのもので行うので、
      棄却されたステップはビット単位で $x$ を返し、§15.2 と同じく EM の単調性が厳密に保たれる。
    - **内点解と境界解**: $T$ は開いた箱の単調な一対一変換なので、EM の内点の不動点は両尺度で同じ（M-step が
      部分的な Newton 最大化なので経路だけが違う）。境界の最適解には到達しない: $z\to\pm\infty$ となり、反復ごとの
      自然尺度の変化が幾何的に小さくなって、パラメタが境界に近いが境界ではない点で $\max|\Delta\eta|<$ `tol` に
      よって止まる。アクティブセット Newton よりかなり多くの反復を要することが多い。`HeywoodWarning`（§15.6）は
      自然尺度の距離 $<10^{-4}$ を使うので、そこまで近づいてはじめて出る。`tol` で早めに止まったゆっくりした
      漂流は警告なしに終わりうる。このため既定は `"natural"` のままにする。
    - **SQUAREM**（§15.11–§15.12）は変えない: 自然尺度の $\eta$ を外挿し、同じ自然尺度の範囲で検査する。
      `m_step_scale` が変えるのは SQUAREM が呼ぶ EM 写像 $F$ だけ。
    - **変えないもの**: ParameterTable（`value`、`lower`、`upper`）、標準誤差（Oakes、Hessian、cross-product、
      sandwich はすべて自然尺度の $\eta$ で計算するので、このオプションで $g$ の Wald 区間が $(0,1)$ に収まる
      わけではない）、事前分布、停止規則。`BAEM` は JSON に保存する（スキーマ版 8 で `m_step_scale` キーを追加。
      版 7 以下は `"natural"` として読む）。
48. **ロジット正規事前分布（`LogitNormalPrior(mean_logit, sd_logit)`、#15、V45）**: $(0,1)$ のパラメタ（通常は
    $g$ や $u$）に対する事前分布で、$\operatorname{logit}X\sim N(\mu,s^2)$（Aitchison & Shen, 1980）。§4.7 の
    ほかの事前分布と同じく自然尺度で評価し、その密度には logit の Jacobian が入る:
    $$\log\pi(x)=-\log x-\log(1-x)-\log s-\tfrac12\log(2\pi)-\frac{(\operatorname{logit}x-\mu)^2}{2s^2},\qquad 0<x<1,$$
    $(0,1)$ の外では $-\infty$。台は $(0,1)$ なので `BetaPrior` と同じく箱と交わらせる（§15.16）。Core では
    `eval_log_prior` の `PRIOR_LOGITNORMAL = 4`。箱の外の初期値は事前分布の中央値 $\sigma(\mu)$ に移す。
    - **flexMIRT との関係**: flexMIRT（Houts & Cai）は 3PL の下側漸近線を logit 尺度 $\lambda=\log[g/(1-g)]$ で
      推定し、`Prior ..., Guessing : Normal(μ, s);`（例: $g\approx 1/4$ に対する `Normal(-1.09, 0.5)`）は
      $\lambda$ 上の正規事前分布。その事後モードは $\lambda$ について $\ell+\log\phi(\lambda;\mu,s)$ を最大化し、
      これは $g$ について $\ell+\log\phi(\operatorname{logit}g;\mu,s)$ を最大化する点、つまり同じ正規の核から
      $-\log g-\log(1-g)$ の項を**除いた**ものの最頻値になる。`LogitNormalPrior` は $g$ 上の正式な密度なので、
      その自然尺度の MAP（§4.7）は flexMIRT の推定値とこの項の分だけ違う。この項は両端に向かって大きくなるので、
      `LogitNormalPrior` の最頻値は flexMIRT のものより $1/2$ から遠い。事前分布そのもの（$g$ の分布として）は
      同じ。R mirt の `g` への `norm` 事前分布も mirt 内部の logit($g$) に作用し、flexMIRT と同じふるまいになる。
      下の `mode_scale="logit"` でこのモードを再現できる。
    - **`mode_scale: Literal["natural", "logit"] = "natural"`**（キーワード専用）。`"natural"` は上の密度。
      `"logit"` は Jacobian を除き、$\lambda=\operatorname{logit}x$ の正規対数密度を自然尺度の値で評価する:
      $$\log\tilde\pi(x)=-\log s-\tfrac12\log(2\pi)-\frac{(\operatorname{logit}x-\mu)^2}{2s^2},\qquad 0<x<1,$$
      （外では $-\infty$）。$\operatorname{logit}$ は $(0,1)$ の一対一変換で Jacobian を足さないので、
      $\arg\max_g[\ell+\log\tilde\pi]=\sigma(\arg\max_\lambda[\ell+\log\phi(\lambda;\mu,s)])$ となる。
      つまり MAP は flexMIRT の `Guessing : Normal(μ, s)` と mirt の `PRIOR = (..., g, norm, μ, s)` の推定値で、
      `log_posterior` はそれらの logit 尺度の対数事後（mirt の `logPrior` は $\sum\log\phi(\operatorname{logit}g)$）に
      一致する。$\log\tilde\pi$ は $x$ の密度ではない（$\lambda$ の密度）。`log_pdf` は、ほかの事前分布と同じく
      目的関数の項としてこれを返す（§4.7）。
      - Core: `eval_log_prior` に別コード `PRIOR_LOGITNORMAL_LOGIT = 5` を設け、同じ 2 つのパラメタを使う。
        `PriorBlock` と jit カーネルは変えない（ほかのコードと同じ分岐なしの二重 `where`）。台、箱との交わり、
        初期値（$\sigma(\mu)$。logit 尺度の事前分布の最頻値でもある）は `"natural"` と同じ。
      - 標準誤差は同じ目的関数を自然尺度の $\eta$ で微分するので、目的関数と整合する。停留点では自然尺度の
        Hessian は $J=\operatorname{diag}(g(1-g))$ として $J^\top H_\lambda J$ なので、
        $\mathrm{SE}(g)=g(1-g)\,\mathrm{SE}(\lambda)$、すなわち logit 尺度の推定値のデルタ法 SE になる。
        `m_step_scale`（§15.47）とは独立で、あちらは Newton の経路を変えるだけで目的関数は変えない。
      - JSON: `"LogitNormalPrior"` オブジェクトにスキーマ版 8 の中で `mode_scale` キーを加える。書き出しでは常に
        書き、読み込みでは省略可（ないときは `"natural"`）。
    - 超パラメタは `LogNormalPrior` と同じく検証する（`mean_logit` は有限、`sd_logit` は正で有限）。JSON では
      キー `mean_logit`・`sd_logit` を持つ `"LogitNormalPrior"` として登録する（スキーマ版 8）。

49. **3PL / 4PL 項目の混合（EMM）M-step（任意、`BAEM(asymptote_m_step="mixture")`、#165、V58）**:
    Zheng, Meng, Guo & Liu (2018) は 3PL を混合モデルとして書き直した。回答は、推測（確率 1 で正答）か、
    能力による回答（$P^*=\sigma(z)$、$z=\mathbf a^\top\boldsymbol\theta+d$）のどちらかである。3 つ目の状態として
    うっかりミス（確率 1 で誤答）を加えると 4PL にも使える。状態は $\boldsymbol\theta$ と独立に
    確率 $g$、$1-u$、$u-g$ で選ばれるので、§15.1 と同じ $P(y=1\mid\boldsymbol\theta)=g+(u-g)P^*$ になる。
    - **E-step。** 状態を 2 つ目の欠測変数とする。回答と前の反復 $\xi'$ を与えたときの、求積点 $q$ での状態の
      事後確率は、正答では $\omega^G_q=g'/P'_{1q}$、誤答では $\omega^S_q=(1-u')/P'_{0q}$ である。通常の期待度数
      $\bar r_{kq}$（§4.3）から、状態の期待度数 $n_G=\sum_q\bar r_{1q}\omega^G_q$、
      $n_S=\sum_q\bar r_{0q}\omega^S_q$、$s_{1q}=\bar r_{1q}(1-\omega^G_q)$、$s_{0q}=\bar r_{0q}(1-\omega^S_q)$、
      $n_A=\sum_q(s_{1q}+s_{0q})$ を作る。どれも今の期待度数と $\xi'$ から計算できるので、E-step は変えず、
      項目の M-step の目的関数だけを替える。
    - **M-step の目的関数。**
      $$Q^{\mathrm{mix}}(\xi\mid\xi')=n_G\log g+n_S\log(1-u)+n_A\log(u-g)+\sum_q\big[s_{1q}\log\sigma(z_q)+s_{0q}\log\sigma(-z_q)\big].$$
      漸近線の部分と重み付き 2PL の部分は分かれていて、どちらも凹である。$\xi=\xi'$ での勾配は通常の $Q$ と
      同じなので（Fisher の恒等式）、不動点・最大値・事前分布・標準誤差（常に観測データの尤度から計算する。
      §4.8）は変わらない。
    - **漸近線の閉形式のあとに Newton。** 群の間で共有されるスロットでは、状態の度数をそれらの群について合計
      する。両方の漸近線が自由なら $\hat g=n_G/N$、$\hat u=1-n_S/N$（$N=n_G+n_S+n_A$）。$u$ が固定なら
      $\hat g=u\,n_G/(n_G+n_A)$、$g$ が固定なら $\hat u=(n_A+g\,n_S)/(n_A+n_S)$。スロットを共有する群で、もう一方の
      漸近線の固定値が違うときは平均を使う。閉形式は範囲の内側にクリップし、$Q^{\mathrm{mix}}$ と項目の事前分布の
      和に対する今のマスク付き Newton（§15.2）の開始点にする。ただし、その目的関数を下げない場合に限る。
      事前分布がなければ、Newton は漸近線を動かさずに（ヘッセ行列はブロック対角で、漸近線の勾配は 0）
      $(\mathbf a,d)$ を推定する。$g$ や $u$ に事前分布があれば、Newton が更新を仕上げる。したがってどの M-step も
      $Q^{\mathrm{mix}}$ を下げず、EM は単調のまま（一般化 EM）。
    - **適用範囲。** `FourPLKernel` の項目の、項目ごとの M-step だけ。項目間で結ばれた項目（§16.1）とほかの
      項目モデルは通常の目的関数のまま。2 つの補完は 1 つの完全データモデルにまとまるので、混在しても EM は
      単調。`m_step_scale` と `squarem` はこれまでどおり使える。
    - **速さ（studies/results/2026-11-28-emm-3pl.md）。** 欠測変数が増えるので、EM の収束率が 1 に近づく。
      `"joint"` と比べて、SQUAREM の有無にかかわらず反復回数は 4〜60 倍、実行時間は 3〜40 倍になった。同じ `tol`
      では最大値から遠い点で止まる。小標本の 3PL の複製シミュレーション（$N\in\{500,1000\}$、$J\in\{10,20\}$）でも、
      `"joint"` より多く収束することはなかった。Zheng et al. (2018) が報告する安定性は MMLE/EM のソフトウェアと
      比べたもので、§15.2 のアクティブセット Newton がすでにそれを満たしている。そのため既定は `"joint"` のまま
      とし、`"mixture"` は比較・研究用の選択肢として残す。
    - **JSON。** スキーマ版 10 でメソッドのキー `asymptote_m_step` を加える。`"mixture"` のときだけ書き、
      ないときは `"joint"` として読む。

50. **EM 加速の検討と Anderson 加速 EM（`BAEM(anderson=True)`、#155）**: #155 は収束の遅いモデルで EM 写像の
    評価回数を減らす 3 つの方法を提案した。それぞれを試作し、ベンチマークのケース（$[-6,6]$ 上の 61 点、
    `tol = 1e-4`、§26 の多母集団ケース）で評価回数を数えた。精度は `tol = 1e-8` の SQUAREM の推定（以下「ref」）との
    差で測る。「E 換算」は E-step と周辺対数尤度の評価の合計（どちらもほぼ同じ計算量）。
    - **採用: SQUAREM は候補での E-step を使い回す（§15.12）。** 以前の安全装置は 1 反復あたり周辺対数尤度を 2 回
      （$\theta_2$ と候補で）評価し、そのあと採択した候補で E-step を行っていた。候補を $\ell(\theta_1)$ と比べ、その
      比較に使った E-step の期待度数を安定化 M-step に回すと、この 2 回が要らなくなる。1 回の推定あたりの E 換算:
      2PL 5000×40 30 → 18、3PL 41 → 24、2 群 56 → 34、$G=10$ 98 → 62、$G=50$ 284 → 180。反復回数と安全装置の発動回数は
      同じだった（試作）。jit した推定では、単群のケースと $G=10$ で採択されたステップは旧規則と同じ（3PL は発動が
      1 回減った）。$G=50$ と $G=200$ では弱い基準がいくつか別の候補を採り、経路が分かれる（反復 50 → 54、137 → 126。
      下の表）。どちらも同じ `tol` で止まる。§28.1 の段階分けしたループ（1 回の通過で M-step 1 回）では、採択した
      E-step の期待度数をループの状態に持ち、安定化の通過（段階 2）は M-step だけを行う。ループ本体が追跡するのは、
      バックトラックの中の候補の E-step のほかは E-step と M-step が 1 つずつのまま。
    - **採用（任意）: Anderson 加速。** EM 写像に対する Anderson（1965）の混合（Fang & Saad, 2009 の type II）を
      履歴 $m=5$ で行う。EM への適用は Henderson & Varadhan（2019）と同じ。`_core.anderson` が 1 つの
      `lax.while_loop` の中で行い、式は docstring にある。
      - *尺度.* 残差と差分は $z=T(\eta)$ で取る。下限か上限の片方だけがある座標は §15.47 の対数変換、それ以外は
        恒等変換。EH の重みは $\sqrt w$ で入り、EH の射影で戻す（§15.36）。自然尺度では、試作（履歴 3）が $G=50$ で
        39 回でなく 97 回の評価を要した（潜在分散が乗法的に動く）。下限と上限の両方がある座標（漸近線 $g$、$u$）は
        #265 までは logit 尺度で、それ以降は自然尺度（2 つ下の項目）。その箱を出た候補は $F(\eta_k)$ に置き換える。
      - *安全装置.* 1 反復につき E-step 1 回で候補の対数事後を評価する。直前に採択した対数事後（から相対 $10^{-13}$ の
        丸め余裕を引いた値。余裕がないと、収束近くで丸め程度の棄却が続いて止まらなかった）を下回る候補は棄却し、
        履歴を消して、次の反復点を $F(\eta_{\text{acc}})$ にする。これは計算済みで、EM が単調なので比較なしで採択する。
        非有限または箱の外の候補は、E-step の前に $F(\eta_k)$ に置き換える。`n_iter` は採択した反復点の数、
        `n_em_evaluations` はすべての E-step の数、`n_safeguards` は棄却か実行不能な候補の直後に採択した反復点の数。
        `history["loglik"]` は単調。
      - *停止.* やり直しのあとに通常の EM の規則 $\lVert F(\eta)-\eta\rVert_\infty<$ `tol` を使うと、$G=50$ は ref から
        $|\Delta\ell|=1.1\times10^{-2}$ のところで止まった（通常の EM と同じく、EM の動きが遅い点で止まる）。採った規則は、
        採択した変化 $\lVert\eta_k-\eta_{k-1}\rVert_\infty$ と EM ステップ $\lVert F(\eta_k)-\eta_k\rVert_\infty$ の大きい方が
        `tol` 未満になる Anderson 反復が 2 回あり、その間に `tol` 以上の採択点がないこと（やり直し直後の通常のステップは
        数えず、リセットもしない）。返す推定値は $F(\eta_k)$。2 回でなく 1 回にすると（試作、履歴 3）、$G=10$ は
        $|\Delta\ell|=2.4\times10^{-4}$ で止まった。
      - *両側に境界のある座標の自然尺度と、2 つ目の停止規則（#265）.* 事例: 3PL、$N=3000$、8 項目、
        `asymptote_m_step="mixture"`（§15.49）で、ある項目の $g$ の推定値が下限 0 にある。mixture M-step はその $g$ を
        0 に向けて動かすが、動きは遅くなる一方で（1000 反復後に $10^{-5}$、4000 反復後に $10^{-7}$）、境界に固定する
        ことはない。logit 尺度ではその座標が $-\infty$ に向かい、写像に不動点がない。やり直し直後のセカントペア 1 組から
        作る候補は対数事後を下げ（反復 950 で $10^{-5}$、反復 1200 以降は $10^{3}$ 以上）、毎回棄却される。ループは
        「棄却、通常の EM ステップ 2 回、候補」を繰り返し、Anderson 反復は 1 つも採択されないので、採択した変化が
        すべて `tol` 未満でも停止規則は満たされない。`tol = 1e-8` では macOS で 12018 反復で偶然止まり、CI のランナー
        では 20000 反復でも止まらなかった（#257 より前は、M-step の直線探索の丸め誤差による変化の落ち込み（#256）で
        4155 反復で止まっていた）。joint M-step では起きない。Newton ステップが境界から $10^{-8}$ 以内の座標を固定する
        ので（§15.2）、同じデータで 52 反復。
        この事例で 2 つの案を比べた。下の 2 つ目の停止規則は入れていない（「距離」は `tol = 1e-10` の SQUAREM の
        推定値との最大差）:

        | Anderson ステップ | `tol` | 反復 | EM 評価 | 距離 |
        |---|---|---:|---:|---:|
        | logit（変更前） | 1e-4 | 198 | 245 | 3.4e-2 |
        | | 1e-6 | 749 | 1015 | 4.3e-4 |
        | | 1e-8 | 12018 | 13481 | 9.1e-9 |
        | 両側に境界のある座標は自然尺度（採用） | 1e-4 | 380 | 522 | 3.6e-2 |
        | | 1e-6 | 702 | 947 | 8.5e-4 |
        | | 1e-8 | 919 | 1226 | 1.4e-6 |
        | 境界から $10^{-3}$ 以内の座標を通常の EM に任せる | 1e-8 | 15327 | 15552 | 6.0e-5 |
        | 同、$10^{-4}$ 以内 | 1e-8 | 1083 | 1350 | 4.3e-5 |
        | 同、$10^{-6}$ 以内 | 1e-8 | 3606 | 4854 | 5.6e-7 |

        境界に近い座標を外挿から外す案（その座標は通常の EM ステップ、ほかは外挿）は、しきい値で結果が大きく変わる
        （$10^{-2}$ 以内: 20000 反復で収束しない）。外した座標が通常の EM の速さでしか動かず、ほかの座標がそれを待つ
        ため。不採用。自然尺度は両側に境界のある座標だけに採る。片側だけの境界は対数尺度のまま（上の $G=50$ の結果）。
        同じデータの joint M-step は、自然尺度で `tol = 1e-8` が 52 反復でなく 42 反復（`1e-4` は 35 でなく 28）。
        ベンチマークの 3PL 5000×30 は `tol = 1e-4` でどちらの尺度も 16 評価、`1e-8` で 26 でなく 24。多群の 2PL には
        そういう座標がなく、変わらない（$G=10,50,200$ で 22 / 55 / 94 評価）。代償は mixture の事例の `tol = 1e-4`
        （198 反復でなく 380 反復、距離は同じ）。
        *2 つ目の停止規則.* 停止に使う量が、種類を問わず採択点 20 回続けて `tol` 未満になったときも止める
        （`_ANDERSON_PLAIN_STOP_RUN`）。これは通常の EM の規則で、候補の棄却が続く当てはめのためのもの。対数尺度の
        座標が境界に向かうと、上のループが同じように起きる。自然尺度にした mixture の事例では、1 つ目の規則で止まる
        までの `tol` 未満の最長の連続は、`1e-4` から `1e-8` のどの `tol` でも 10 か 11 回。そのため 10 回では早く
        止まり（`1e-4`: 271 反復、距離は $3.6\times10^{-2}$ でなく $7.6\times10^{-2}$。`1e-8`: 831 反復、
        $1.4\times10^{-6}$ でなく $4.1\times10^{-5}$）、20 回と 30 回では何も変わらない。2 つ目の規則で止まる事例は
        見つかっていない。テストは `_ANDERSON_STOP_RUN` を大きくしてこの規則に到達させる。
      - *履歴の長さ.* $m=3$ は $G=50$ で評価回数が少なかったが ref から遠かった（推定値で $9\times10^{-4}$ と
        $1.2\times10^{-4}$）。ほかのケースでは $m=5$ が同等以上。$m$ は定数（`ANDERSON_MEMORY`）で、オプションにしない。
      - *API.* `BAEM.anderson: bool = False`。`squarem=True` と同時に指定すると `SpecificationError`。JSON の
        schema version 11 で method に `anderson` キーを足す（古いファイルは `false` として読む）。テストは
        `tests/test_anderson.py`（ランダムな 2PL / Rasch / GRM / 3PL / GPCM で単調、遅い V ケース 4 つで `tol = 1e-9`
        の通常の EM と同じ不動点に半分未満の評価回数で到達、V11 の 3PL/4PL と V6 の EH が各モジュールの許容誤差で
        mirt と一致）。
      - *既定.* 既定は通常の EM のまま（§15.13）。Anderson は既定の推定をすべて `tol` の水準で変え、mirt との照合を
        Anderson で走らせているのは上の V ケースだけである。ref（`tol = 1e-8` の SQUAREM）との差は 7 ケース中 6 ケースで
        SQUAREM より小さかった（$G=50$: $6\times10^{-5}$ 対 $7\times10^{-3}$、$G=10$: $6\times10^{-6}$ 対
        $5\times10^{-4}$）が、2PL 20000×40 では $4\times10^{-4}$（$|\Delta\ell|=5.6\times10^{-4}$）離れて止まり、
        通常の EM（$2.9\times10^{-4}$）と同程度だった（SQUAREM は $9\times10^{-6}$）。停止規則が抑えるのは変化量で、
        最大値までの距離ではない。既定の切り替えは、V の全ケースを
        `anderson=True` で走らせたうえで、あとで決める。
    - **不採用: 非拘束尺度での SQUAREM の外挿（#155 (a)）。** 安全装置が発動するのは候補が箱を出るから（例:
      $\sigma_g^2\le0$）、という前提だった。棄却された試行を数えると、箱の外に出たものは 1 つもなく、
      棄却はすべて対数事後の低下だった（$G=10$: 8、$G=50$: 24、$G=200$: 46）。外挿の尺度を変えても、これは消えない。$\eta$ ではなく $T(\eta)$ を外挿すると、
      反復回数は 6/8/5/14/18/64/153（2PL、3PL、GRM、2 群、$G=10,50,200$）で、現行の 6/8/5/11/18/52/107 より良くならず、
      多母集団では悪くなった（潜在分散が log 尺度で動き、その曲率にスカラーの歩幅が合わない）。
    - **不採用: M-step の Newton 回数を変えるスケジュール（#155 (c)）。** M-step の Newton を 3 回でなく 1 回にしても
      EM の反復回数は同じだった（GRM 24/24、3PL 47/51、2PL 20000×40 28/28）。序盤は 1 回、終盤は 3 回というスケジュールは
      `m_step_newton_steps=1`（すでに指定できる）より良くならない。#150 以降、これらのケースで M-step は EM 1 反復の
      7〜15%（GRM では約 45%）で、得られる短縮はそれ以下。既定は 3 のまま（mirt との照合テストが使う）。
    - **不採用: 粗い求積からのウォームスタート（#155 (c)）。** 2 次元（31²、30 項目、$N=4000$）と 3 次元（15³）の 2PL を、
      まず 15² / 9³ 点で `tol = 1e-2` まで推定し、その推定値を本来の格子の初期値にした。2 次元: 通常の EM 1.28 s →
      1.03 s、SQUAREM 1.36 s → 1.21 s。3 次元: 通常の EM 5.13 s → 5.75 s、SQUAREM 5.52 s → 6.43 s。本推定は反復の
      大半を必要とし（粗い初期値で減るのは最初の数回で、もともと速い部分）、実装しない。
    - **測定**（`benchmarks/run_flexpyirt.py`。base は #153 の先端。共有の 16 コア Xeon の 2 コアで続けて実行。warm は
      3 回の中央値（多母集団は 1 回）、ロードアベレージ約 30、`se=None`。Oakes でも同じ傾向）。EM の評価回数は決定的。
      この機械では時間のばらつきが大きく、コードが変わっていない通常の EM が、単群スイートのあとの「new」の実行で
      最大 2 倍速かった（2 群 1.06 → 0.56 s）。そのため単群での SQUAREM の base → new の比は負荷とコードの両方を含む。
      多母集団の実行は安定していた（通常の EM $G=50$ 6.44 / 6.35 s）。表の列は、ケース、通常の EM の評価回数、
      SQUAREM（base）の評価回数（反復、安全装置）、SQUAREM（new）、Anderson、warm 時間（SQUAREM base / new / Anderson）、
      cold 時間（同）。

    | Case | plain EM evals | SQUAREM base evals (iter, sg) | SQUAREM new | Anderson evals (iter, sg) | warm s: SQUAREM base / new / Anderson | cold s: SQUAREM base / new / Anderson |
    |---|---:|---|---|---|---|---|
    | 2PL 1000×20 | 18 | 12 (4, 0) | 12 (4, 0) | 9 (9, 0) | 0.105 / 0.113 / 0.119 | 8.9 / 11.2 / 7.0 |
    | 2PL 5000×40 | 32 | 18 (6, 0) | 18 (6, 0) | 11 (11, 0) | 0.403 / 0.348 / 0.250 | 8.9 / 8.0 / 5.5 |
    | 2PL 20000×40 | 28 | 15 (5, 0) | 15 (5, 0) | 8 (8, 0) | 1.177 / 0.979 / 0.678 | 9.1 / 8.0 / 5.1 |
    | GRM 2000×20 | 24 | 15 (5, 0) | 15 (5, 0) | 11 (11, 0) | 0.252 / 0.120 / 0.108 | 9.9 / 5.7 / 4.2 |
    | 3PL 5000×30 | 51 | 24 (8, 1) | 24 (8, 0) | 16 (16, 0) | 0.470 / 0.286 / 0.219 | 12.8 / 7.7 / 4.9 |
    | 2-group 2PL | 105 | 33 (11, 1) | 33 (11, 1) | 18 (18, 0) | 0.573 / 0.257 / 0.180 | 14.2 / 7.7 / 5.8 |
    | $G=10$ | 200 | 54 (18, 8) | 54 (18, 8) | 22 (22, 0) | 0.240 / 0.221 / 0.212 | 5.4 / 6.8 / 5.1 |
    | $G=50$ | 777 | 150 (50, 18) | 162 (54, 21) | 53 (45, 8) | 2.323 / 1.744 / 0.632 | 7.8 / 7.0 / 4.7 |
    | $G=200$ | — | 411 (137, 46) | 378 (126, 43) | 94 (75, 19) | 26.703 / 20.525 / 5.542 | 31.8 / 25.5 / 9.3 |

    Anderson は 2PL 1000×20（どれも約 0.1 s）以外のすべてで warm が最速で、新しい SQUAREM に対して $G=200$ で 3.7 倍、
    $G=50$ で 2.8 倍速い。ループ本体が E-step と M-step を 1 回ずつしかトレースしない（SQUAREM は複数回）ので、
    cold 時間も最短。

    #154 の段階分けした SQUAREM ループ（§28.1）とのマージ後: `run_flexpyirt.py --quick`、基準 = #154 を入れた
    develop（`ea1c46b`）、8 コアの Apple ノートで続けて実行、`se=None`、warm は 1 回。SQUAREM の反復回数と EM 評価回数は
    すべてのケースで基準と同じで、対数尤度の差は最大 $2.5\times10^{-10}$（丸め）。warm 時間は大きいケースで 10–40% 減る
    （$G=50$ 0.894 → 0.519 s、2 群 0.106 → 0.074 s、3PL 0.103 → 0.083 s）。cold 時間は基準と誤差の範囲で同じ（どちらの
    ループも M-step を 1 つトレースする）。Anderson（新しい側のみ）の warm は 2PL 5000×40、3PL、GRM、2 群、$G=10$、
    $G=50$ で 0.043 / 0.058 / 0.040 / 0.048 / 0.066 / 0.183 s、SQUAREM は 0.060 / 0.083 / 0.055 / 0.074 / 0.102 / 0.519 s。

51. **項目名は `str` に限る（#285）**: 項目名はデータの列、`fix`・`equal_across_groups` の選択、パラメタ表、JSON の
    すべてで文字列として完全一致で照合するので、`str` 以外のラベルは `str()` で変換せずエラーにする。#285 までは
    `Model.uniform(items=df.columns)` が整数の列を `"33"`、`"4"`、… に変換する一方、`fit` は元の DataFrame をその文字列で
    参照して素の `KeyError` で落ちていた。データ側の列名も変換すると `1` と `"1"` が同じ項目になってしまう。
    `_names.require_str_names` が `Model.__post_init__`、`Model.uniform`、`Model.from_items`、`Model.fix_from` の
    バンクの `item` 列、および `fit` ほか `coerce_responses` を共有する入口での応答 DataFrame の列名と `item_names=` で
    `SpecificationError` を投げる（該当するラベルと型、`df.rename(columns=str)` などの変換方法を示す）。`numpy.str_` は
    `str` のサブクラスなので通る。保存済みの結果は常に `str` の名前を持っていたので、JSON スキーマは変わらない。
52. **1 次元の ML・MAP・WLE スコアリングの大域探索（#287）**: EAP から始める `_newton_1d` は、EAP のある谷（吸引域）の
    局所最大しか見つけない。3PL / 4PL の項目、テストレット、カスタム項目では目的関数に局所最大が複数あり得て、
    見つけたものが最も高いとは限らない。監査の例: 傾き (3, 1)、切片 (−6, −2)、当て推量 0.2、パターン (1, 0)。
    $L=0.8(0.2+x^3)/((1+x^3)(1+x))$、$x=e^{\theta-2}$ は $-\infty$ で 0.16 に近づき、最大値 0.262127 を
    $\hat\theta=2.346365$（SE 0.837843）でとる。EAP からの探索は平坦部で終わり、ML は $-\infty$ を返していた。
    - **探索**（`_global_newton_1d`）。EAP からの探索のあと、$[-20,20]$ の等間隔の格子（両端を除く）で目的関数を
      評価する。格子上の最大値が見つけた最大より $10^{-9}$ を超えて高ければ、その格子点から 2 回目の探索をして、
      高い方の結果を採る。そうでなければ 2 回目の探索は見つけた最大から始まり 1 反復で止まるので、`vmap` のもとでの
      通常の費用は格子と 1 反復である。そのあと項目 23 の規則（上限、SE > 30、端点）をこれまでどおり結果に当てるので、
      どの有限の最大よりも高い平坦部は今も $\pm\infty$ になる。
    - **格子の大きさ**（`start_grid_size`）。項目の対数尤度は $\theta$ の幅 $1/|a_j|$ 程度で変わるので、間隔を
      $0.5/\max_j|a_j|$ 以下にする: 161、321、641、1281 点のうちそれを満たす最小のもの（傾きが 16 を超えると 1281）。
      大きさは `jit` の外で推定値から計算し、静的な引数として渡す（コンパイルされる変種は最大 4 つ）。EAP からの
      探索は必ず残す。
    - **急な項目**（`steep_item_count`、#297）。傾きが 16 を超えると、最も細かい格子（0.03125）でも $0.5/|a_j|$ より
      粗く、そのような項目のそばの最大を見逃していた: 上の例を $\theta'=2.015625+(\theta-2)/k$ で圧縮したもの
      （傾き $(3k,k)$、尤度は同じ）は、$k=100$ から $-\infty$ を返した。2PL / 3PL / 4PL の項目は
      $z_j=a_j\theta+d_j$ を通してだけ $\theta$ に依存するので、同じ間隔を項目の位置のまわりにだけ保つ:
      観測された $|a_j|>16$ の項目ごとに、開始点 $\theta=(z-d_j)/a_j$、$z=-20,-19.5,\dots,20$ の 81 点を
      $[-20,20]$ に切り詰めて、格子と一緒に評価する。開始点の幅は $1/|a_j|$ で縮むので、傾きが大きすぎて届かないことは
      ない。範囲を遷移の幅（$|z_j|\lesssim8$）より広くとるのは意図したものである: 最大は急な項目の平らな側にも
      あり得て、そこでは項目の $e^{-|z_j|}$ がほかの項目の小さな傾きと釣り合う（実測: 傾き 631 の項目の位置から
      17 ロジット離れた、裾より $7\times10^{-6}$ だけ高い最大を、$|z|\le8$ では見逃した）。急な項目の数（族と群に
      わたる最大）は静的な引数である: 各パターンは、その群で最も急な項目について、その数だけ 81 点のブロックを持つ。
      そこまで急な項目がなければ 0 なので、通常のモデルのカーネルは以前と同じである（ブロックを全項目の数で確保すると、
      20 項目・5000 パターンで 2.4 GB を使った）。
      項目の遷移点を開始点にする考え方は、M. T. Eser による #292 のレビューによる。そのレビューの Python 側の
      区間探索（解析的な上界による分枝限定、2 値項目の ML のみ）は採らなかった: 3PL・20 項目・5000 人で同じ得点を
      26.1 s（こちらは 3.4 s）で返し、`jit` の外で動き、3 つの目的関数のうち 1 つにしか使えない。
    - **得点への影響**（3PL・20 項目のうち 5 項目の傾きが 40–900、シミュレーションした回答者。追加の開始点の
      有無で得点を比べる）。5000 行のうち、ML は 5 行、MAP は 6 行が変わった。1500 行の標本では、変わった行は
      すべて目的関数が高くなった（ML 2 行、MAP 1 行、WLE 631 行。低くなった行はない）。WLE は多くの行で変わり、
      新しい WLE の得点はどれも急な項目の位置から 0.02 以内にある: $\tfrac12\log I(\theta)$ はそこに高さ約
      $\log(|a_j|/2)$、幅 $1/|a_j|$ の山を持ち、格子はそれをまたいでいた。これは定義どおりの WLE の目的関数の最大で
      あり、そのような項目のそばでは WLE が役に立つ推定量でないことを示している。傾きが 16 を超える項目のない
      モデルの得点は以前と同じである。時間（warm、5000 人）: 急な項目 1 つで ML 3.2 → 2.4 s、MAP 0.89 → 0.85 s、
      WLE 3.9 → 2.6 s。5 つで ML 1.8 → 2.0 s、MAP 0.96 → 0.94 s、WLE 2.7 → 2.9 s（差は 1 回ずつの計測の誤差の範囲）。
      メモリは 1281 点の格子が大半を占め、この場合で約 5 GB。
    - **急な項目の開始点の限界。** 開始点を置くのは 2 値のカーネルだけで、傾きが 16 を超える多値項目は今も格子に
      頼る。どの急な項目からも 20 ロジットより離れた、格子より狭い最大は探さない。すでに見つけた値を $10^{-9}$ 未満しか
      上回らない最大も探さない。2 つの急な項目の間で機械精度まで平らな尤度には使える曲率がなく、項目 23 の規則
      （SE > 30）が $\pm\infty$ として報告する。これは規約であって、最大の見逃しではない。
    - **どの目的関数に使うか。** ML と MAP は、すべての項目が 2PL / Rasch、段階反応、（一般化）部分採点、名義の
      いずれかで、テストレットがないときは格子を省く: どの $\log P_{jk}(\theta)$ も凹で、目的関数も凹である
      （`_concave_in_theta`、`jit` の中では Python の値）。WLE は常に格子を使う: $\tfrac12\log I(\theta)$ は 2PL でも
      凹でなく（離れた 2 つの項目群は 2 つの山を作る）、3 項目の 3PL のあるパターンでは EAP からの探索が実際に
      低い局所最大で止まった。
    - **多次元のスコアリング。** 項目 53。
    - **費用**（warm、CPU、各 1 回）: 3PL・20 項目・5000 人で ML 5.8 → 7.0 s、MAP 0.49 → 0.63 s、WLE 2.0 → 2.5 s。
      2PL・40 項目・20000 人で ML と MAP は変わらず（格子なし）、WLE 5.6 → 13.7 s。
    - **テスト**（`tests/test_m4_scoring.py`）: 監査の例を、その mirt の値と閉じた式の最大化と比べる。3 項目の
      3PL 3 つ（1 つは傾き 12、1 つは傾き 148・28.5・613）のすべてのパターンを、各目的関数の 400001 点の格子上の
      最大と比べる。圧縮した例を $k=1,10,100,1000$ で閉じた式と比べる。テストの外では、傾きが最大 3900 の
      3 項目の 3PL 100 個の 600 パターンについて、ML と MAP を各項目のまわりで細かくした参照と比べた: 見逃しは 0 件
      （急な項目の開始点なしでは 7 件）。ML の 75 パターンは SE > 30 まで平らで、無限大として報告される。

53. **多次元の ML・MAP・WLE スコアリングの大域探索（#294）**: 項目 52 を `_newton_nd`（項目 39、41）に広げる。EAP からの探索は
    実際に低い局所最大で止まった: 2 因子の 3PL 4 項目（傾き (0.5, 0)、(0, 0.48)、(1.64, 1.13)、(0, 0.68)、切片
    −2.87、1.65、−0.49、−1.32、当て推量 0.24、0.29、0.23、0.13）、パターン (1, 0, 0, 1)。WLE の目的関数は、EAP から
    見つけた点 (−0.488, 0.572) で −7.1925、最大の点 (7.782, −11.493) で −5.9264 である。
    - **凹な目的関数。** 2PL / Rasch、段階反応、（一般化）部分採点、名義の項目では、どの $\log P_{jk}$ も線形予測子
      $\mathbf a_j^\top\boldsymbol\theta+d$ の凹関数（log-sigmoid、切片が順序づけられた 2 つの sigmoid の差の対数、
      log-softmax）なので、$D$ がいくつでもベクトル $\boldsymbol\theta$ について凹である。テストレットがなければ
      対数尤度は凹で、MAP の目的関数も凹である（多変量正規の対数密度は凹）。こうしたモデルの ML と MAP は EAP からの
      1 回の探索のままで、これまでとビット単位で同じ値を返す（`_concave_in_theta`。カーネルの型だけを見る
      `concave_kernels` の上に作り直した）。
    - **探索**（`_global_newton_nd`）。それ以外では、EAP からの探索のあと、開始点の集合で目的関数を評価する。
      そこでの最大値が見つけた最大より $10^{-9}$ を超えて高ければ、その点から 2 回目の `_newton_nd` を走らせ、
      高い方の結果を採る（項目 52 と同じ）。WLE は常にこうする: $\tfrac12\log\det\mathbf I(\boldsymbol\theta)$ は
      凹でない。
    - **開始点**（`start_nodes`）。項目 52 の格子と同じ細かさは $D$ 次元では払えない（パターンごとに $161^D$ 点）ので、
      開始点には推定の求積ノードを使う: 既定では $[-6,6]^D$ 上の $31^2$ または $15^3$ の直積ノード、あるいは QMC の
      ノード。4096 を超えるノードは、ノードの順に等間隔に 4096 個へ間引く。MAP はノードをそのまま使う（最大は
      事前分布に質量があるところにある）。ML と WLE は事前分布がなく $|\theta_m|<20$ で探索するが、ノードはそこを
      埋めないので、同じノードを原点のまわりに最大の座標が 19.5 になるまで拡大したものも使う（$31^2$ ノードで間隔
      1.3、$15^3$ で 2.8）: 開始点は 2 倍になる。上の例の最大は $[-6,6]^2$ の外にある。目的関数は開始点で直接評価する
      （探索が最大化するのと同じ関数なので、テストレットと潜在回帰に追加の処理は要らない）。パターンごとの
      $(S, J, K)$ の配列を抑えるため、パターンは 64 個ずつ処理する（`lax.map`）。
    - **発散する次元。** 項目 41 の規則（上限、SE > 30）は、これまでどおり結果に当てる。変わるのは、どの点に当てるか
      である: 3PL / 4PL の項目では、一部のパターンの尤度は、どの有限の局所最大よりも、上限へ向かう当て推量の平坦部で
      高い。拡大した開始点がそれを見つけるので、ML はこれまで EAP のそばの有限の局所最大を返していたところで、発散する
      次元に $\pm\infty$ を返す。これは項目 52 と項目 23 が $D=1$ ですでに採っている約束（端点が最大を上回れば
      $\pm\infty$）と同じである。シミュレーションデータ（3PL、標準正規の特性、相関 0.3）では、$D=2$・20 項目・
      2000 人で ML のスコア 34 個が変わり（5 個はより高い有限の最大へ、27 個は有限からある次元の無限大へ、2 個は
      無限大になる次元が変わる）、WLE は 1 個、MAP は 0 個。$D=3$・18 項目・1000 人で ML は 53 個（2、49、2）、WLE は
      3 個、MAP は 0 個。目的関数の値が下がったものはない。発散する次元のあるパターンの有限の座標は、今も探索が
      上限の近くで止まった点であり、その辺に沿った最大ではない。
    - **適応 QMC の推定**（`_adaptive._point_scores`）。各行の適応ノードは 1 つのモードを囲むので使わない。開始点は、
      推定の求積の標準点を行の群の潜在分布のもとに置いたもの $\boldsymbol\mu_g+\mathbf L_g\mathbf z_q$（固定 QMC の
      ノードに当たる）で、規則は同じである。
    - **対象外。** 開始点は粗く、$D\ge4$（QMC）ではまばらである: 吸引域に開始点が 1 つもない最大は今も見逃す。
      bifactor と two-tier のモデルには MAP / ML / WLE のスコアリングがない（§17.1）ので、何も変わらない。
    - **費用**（warm、CPU、各 1 回。前 → 後）。3PL・$D=2$・20 項目・2000 人: MAP 0.21 → 0.45 s、ML 1.96 → 2.71 s、
      WLE 3.63 → 3.08 s（コンパイル: 3.4 → 6.5、4.0 → 6.8、10.0 → 13.1 s）。同じ大きさの 2PL: MAP と ML は変わらず、
      WLE 0.85 → 1.71 s。3PL・$D=3$・18 項目・1000 人: MAP 0.12 → 0.50 s、ML 1.23 → 2.66 s、WLE 1.13 → 6.18 s。
    - **テスト**（`tests/test_m4_scoring_multidim.py`）: 4 項目の 2 次元 3PL 3 つのすべてのパターンを、$[-20,20]^2$ の
      $401\times401$ の格子上の各目的関数の最大と比べる。上の例を 2 回目の開始点のあり・なしで比べる。山が 2 つの
      関数での補助関数。2PL / 段階反応のモデルは ML と MAP で 2 回目の開始点を呼ばない。適応推定の点スコアラーを
      上の例で確かめる。

54. **多人数の WLE スコアリングのメモリ（#334）**: `score(method="WLE")` は数万人でメモリが尽きたが、ML と MAP は尽きなかった。
    - **原因。** 1 次元の WLE は目的関数が凹でないので、常に項目 52 の格子を使う。`wle_scores` は一意なパターンすべてを 1 つの
      `jax.vmap` で解いていた。格子の段は、テスト情報量 $I(\theta)$ と `jacfwd` によるその導関数を含む目的関数を、すべての
      パターンのすべての開始点で一度に評価するので、中間配列 1 つが $P\cdot n_{\text{starts}}\cdot\sum_f J_fK_f$ 要素になる
      （$n_{\text{starts}}$ は格子の 161〜1281 点と、急な項目 1 つにつき 81 点）。`_newton_1d` の直線探索が
      $P\cdot30\cdot\sum_f J_fK_f$ を足す。凹なモデルの ML と MAP は格子を使わないので、最大の中間配列はこの直線探索である。
      例: 一意なパターン $P=30000$、4 カテゴリの段階反応 40 項目、格子 161 点では $30000\cdot159\cdot160\approx7.6\times10^8$
      要素で、float64 の中間配列 1 つが 6.1 GB になり、それが同時にいくつも（対数確率、その接ベクトル、カーネル内部の中間値）
      生きている。ML / MAP の直線探索は中間配列 1 つあたり 1.2 GB である。多次元の WLE はすでに 64 パターンずつ解いていた
      （項目 53）が、開始点 $S$ が最大 8192 で `jacfwd` の接ベクトルが $D$ 本あるので、64 パターンでも
      $64\cdot8192\cdot3\cdot\sum_fJ_fK_f$ 要素（項目・カテゴリ 160 で 2 GB）になりえた。
    - **修正。** パターンを塊に分けて解く（`_map_patterns`、`batch_size` つきの `jax.lax.map`。各塊は `vmap`）。
      `_pattern_batch_size` は、$B\cdot n_{\text{points}}\cdot\sum_fJ_fK_f\le$ `_CHUNK_ELEMENTS` $=2^{23}$（float64 の
      中間配列 1 つあたり 64 MiB）を満たす最大の $B\ge1$ を選ぶ。$n_{\text{points}}$ は 1 パターンの開始点の数（1 次元: 格子と
      急な項目の開始点、$D>1$: $S\cdot D$ で、これまでどおり 64 パターンまで）。形だけで決まるので `jit` の中では Python の値で
      あり、塊がすべてのパターンを覆うときはそのまま `vmap` を使う（小さな問題はこれまでと同じにコンパイルされる）。上の例では
      $B=325$。目的関数、その導関数、探索は変えていない: パターンはそれぞれ独立に解かれ、バッチ化された `while_loop` は
      終わったパターンの状態を他が反復するあいだ固定するので、パターンがどの塊に入るかで結果は変わらない。ピークは塊の中間配列と
      EAP（開始値）の $(P, Q)$ 配列の程度になり、$P\cdot n_{\text{starts}}$ ではなくなる。
    - **対象外。** 凹でないモデル（3PL / 4PL、テストレット、独自の項目）の ML と MAP も項目 52 の格子をすべてのパターンにわたる
      1 つの `vmap` で回しており、同じ増え方をする。変更を小さく保つため手を付けていない。予算は項目のカテゴリを数え、
      テストレットの同時カテゴリは数えない。塊は順に実行されるので、$B$ が小さいと GPU では 1 つの `vmap` より並列度が下がる。
    - **テスト**（`tests/test_m4_scoring.py`）: 40 パターン（極端なものと全欠測を含む）の 2PL で、1 つの `vmap` の WLE と、
      7 パターンずつ（余りあり）の塊になる予算での WLE の推定値と SE が（$10^{-12}$ まで）一致する。
    - **ピークの測り方**（手元の PC ではなく計算機で）: `validation/simulation/wle_memory.py --method {EAP,MAP,ML,WLE}
      --n-obs 30000` は段階反応 40 項目を模擬し、潜在分布だけを推定し、1 プロセスに 1 つの方法で採点して、採点前後の最大
      常駐メモリと時間を表示する。`develop` とこのブランチで走らせ、WLE を ML / MAP と比べる。

55. **多峰性の探索を選択制にする（`score(..., multimodal=False)`、#338）**: 項目 52、53 で、ML、MAP、WLE は、目的関数が局所最大を
    複数持ちうるときは（WLE は常に）EAP に加えて格子（1 次元）または求積点（$D>1$）からも探索するようになった。これは遅く
    （項目 52: 2PL・40 項目・20000 人で WLE 5.6 → 13.7 s）、項目 54 まで WLE のメモリの大半を占め、とても急な項目のそばの WLE では
    推定値を $\tfrac12\log I$ の細い山に動かす（項目 52）。それは定義どおりの最大だが、役に立つ得点ではない。
    - **決定。** `FitResult.score()` にキーワード `multimodal: bool = False` を 1 つ置き、`"MAP"`、`"ML"`、`"WLE"` で使う
      （ほかの方法では `SpecificationError`。黙って無視しない）。1 因子と多因子、適応 QMC の点スコアラーで共通。名前は
      扱い方ではなく効く場面（目的関数が局所最大を複数持つ）を表すので、後で探索の方法（下記）を変えても名前は保てる。
    - **既定 `False`: パターンの EAP 推定値から始める安全策つき Newton 法を 1 回**（ML と WLE では $|\theta|<19.999$ に
      切り詰める）。項目 23 の規則（上限、SE > 30、最大を上回る端点）は変えない。EAP を選ぶ理由: (1) mirt の `fscores()` は
      MAP、ML、WLE の `nlm()` を EAP 推定値から始める（`fscores.internal.R`: `EAP(..., return_zeros = TRUE)` の `scores` から
      `nlm(MAP.mirt / WLE.mirt, scores[ID, ])`）ので、既定が照合の参照と同じ方法になる。(2) EAP はすでに計算してあり、
      求積点を 1 回なめるだけで、極端なパターンを含むすべてのパターンで有限である。(3) 事後分布全体を使うので、事後分布の
      大部分がある谷（吸引域）に入る。MAP のモードはそこにあり、ML と WLE でも 1 回の探索が報告すべき谷である。0 や事前平均から
      始めると反応を無視することになり、MAP から始めると ML と WLE では探索が 2 回要る。
    - **`True`**: 項目 52、53 のとおりで、項目 54 の塊に分けて解く。目的関数が凹なモデル（2PL / Rasch、段階反応、
      （一般化）部分得点、名義反応でテストレットなし。ML と MAP）はどちらでも探索が 1 回なので、得点はビット単位で同じ。
    - **既定で変わるもの。** すべてのモデルの WLE と、3PL / 4PL の項目・テストレット・独自の項目を含む ML / MAP は、EAP から
      行き着く最大に戻る（#287 より前の動作）。大域最大を確かめる単体テスト（`tests/test_m4_scoring.py`: #287 の例、3PL 3 つの
      細かい格子との比較、圧縮した例、急な項目の開始点、項目 54 の塊。`tests/test_m4_scoring_multidim.py`: 格子との比較、
      WLE の例、開始点と適応推定のテスト）は `multimodal=True` を渡すようにした。#287 の例は既定の $-\infty$（EAP から行き着く
      平坦部）も確かめ、2 次元の WLE の例は既定が局所最大 $-7.1925$ で止まることを確かめる。mirt との照合（V13
      `v13_fscores`、V14 `v14_mirt_mlwle`（3PL の例を含む）、V53 の WLE による個人適合）は既定のままにする。mirt は
      EAP から 1 回探索するからで、これらは #287 より前にその探索で通っており、#287 / #294 はどれも変えていない。
      `test_ml_3pl_bimodal_global_supremum_returns_neg_inf` は格子ではなく項目 23 の端点の規則によるので、変わらない。
    - **大域探索: 検討した方法。** 費用はパターンあたり。$G$ は格子点数（$161$〜$1281$）、$C=\sum_fJ_fK_f$、$n$ は Newton の
      反復回数。
      - (a) *目的関数の細かい格子、最もよい点から Newton*（現行）。間隔（$0.5/\max|a_j|$、項目 52）より広い最大はすべて、急な
        2 値項目のそばではより細い最大も見つける。それ以外の場所で間隔より細い最大と、見つけた最大を $10^{-9}$ 未満しか
        上回らない最大は見逃す。費用は目的関数の評価 $G\cdot C$（WLE では情報量とその導関数込み）、メモリは項目 54 の塊で
        抑えられる。形が固定なので `jit`/`vmap` で動く。$D>1$ では格子が $G^D$ になるので求積点で代える（項目 53）が、粗い。
      - (b) *1 次元: 格子上の推定方程式の符号変化で根を挟み、各区間を安全策つき Newton で詰め、目的関数の最もよいものを採る。*
        $f'(x_i)>0\ge f'(x_{i+1})$ のセルは局所最大を挟むので、山の上り側と下り側にそれぞれ格子点があれば、頂上の近くに格子点が
        なくても最大は見つかる。(a) は頂上の近くに、ほかのどの格子点の値よりも高い格子点を要するので、同じ格子では (b) は (a) が
        見つけるものを少なくともすべて見つける: 標本がどれも別の場所の標本より低い細い山を (a) は見逃し、(b) は見つける。
        1 セルより細い出っ張りはどちらも見逃す。費用: 格子上の値と導関数（`jax.value_and_grad`。WLE では Warm の修正スコアで、
        $\log P$ の 2 階導関数）で (a) の格子の 2〜3 倍、それに区間ごとに Newton 1 回。区間の数はパターンで変わるので、`jit` では
        端点の値が高い $K$ 個の区間を詰める（$K$ は固定、例えば 8。パターンの最大の数はおよそ急な項目の数に 1〜2 を足した程度）。
        メモリ: 項目 54 の塊で、1 点あたりの要素が 2〜3 倍。$D>1$ には広がらない（勾配の 1 成分の符号変化は根を挟まない）。
      - (c) *少数の開始点*（EAP、MAP、EAP ± 事後 SD の 2 倍と 4 倍、上下限）のそれぞれから探索して最もよいものを採り、勾配と
        曲率を確かめる。費用は $k\cdot n\cdot C$（$k\approx6$）で 1 次元では (a) よりずっと小さく、$D>1$ にもそのまま広がる
        （軸に沿って $2D+2$ 点）。#287 の例（EAP より 2.3 上の最大）は見つかるが、分解能がない: 急な項目のそばの細い最大（項目 52 の
        傾き 148 / 613）は見逃す。$D=2$ では項目 53 の例を見逃す。その最大 $(7.78, -11.49)$ は EAP ± 4 SD のはるか外で、広げた
        求積点が見つけたものである。また項目 53 の $S$ 個の求積点での評価は、$k$ 回の Newton（直線探索込みでそれぞれおよそ
        $n\cdot 35$ 回の評価）とほぼ同じ費用である。
      - (d) *高い探索を効きうるパターンだけで行う。* 観測したすべての項 $\log P_{jk}$ が凹なパターンは ML / MAP の目的関数が凹で、
        探索は 1 回でよい。3PL の項目で凹な項を与えるのは最も低いカテゴリ $\log(1-g)+\log(1-\sigma)$ だけなので、3PL の項目だけの
        テストでは全最低のパターン（ML ではもともと $-\infty$）しか示せない。省けるのは、凹な項目に 3PL の項目が少し混じるテスト
        だけである。WLE の罰則項は示せない。`vmap` では塊のいちばん遅いパターンの費用を払うので、示せたパターンとそれ以外を
        `jit` の前に分ける必要がある。
      - (e) *その他。* 解析的な上下界による区間分枝限定法は #292 のレビューで測った: 得点は同じで 26.1 s 対 3.4 s、`jit` の外で、
        2 値項目の ML だけ。傾きが等しい（または通約できる）とき 3PL の尤度は $x=e^{a\theta}$ の有理関数で、停留点は次数およそ
        $J$ の多項式の正の実根（コンパニオン行列の固有値）になる。厳密だがこの特別な場合だけで、長いテストでは悪条件になり、
        WLE の罰則項には使えない。
    - **推奨（オーナーと合意）。** 既定は EAP からの 1 回の探索（上記）。`multimodal=True` では:
      - **1 次元: (a) の格子の上で (b)。** 同じ開始点（格子と急な項目の点）で値と一緒に導関数を評価し、最大を挟む区間のうち
        よい $K$ 個を区間内に限った `_newton_1d` で詰め、それらと EAP からの探索の最もよいものを採る。同じ格子で (a) が見つける
        ものを少なくともすべて見つけ、費用は格子の 2〜3 倍。(a) と置き換える前に項目 52 の細かい格子との比較（400001 点、3PL 3 つ、
        $k$ が 1000 までの圧縮した例）と時間を計算機で測り直す必要があるので、後続の PR とする。それまでは (a) のまま。
        項目 56 で行った。
      - **$D>1$: (a) の開始点（求積点）を残す。** (c) だけでは項目 53 の例を見逃し、費用もほぼ同じ。求積点に各軸の EAP ± 2 SD を
        足すのは安く、後続に含めてよい。
      - **(d): 行わない。** 3PL の項目からなるテストではほとんど省けず、WLE では何も省けない。
      - (e) は遅い（区間法）か、等しい傾きの場合だけ（多項式の根）。
    - **テスト**（`tests/test_m4_scoring.py`）: EAP / EAPsum での `multimodal=True` と bool でない値はエラー。指定しないとき、
      3PL の ML、MAP、WLE で格子の補助関数は呼ばれない。2PL の ML と MAP は指定のあり・なしで同じ表を返す。まだ走らせていない:
      テスト一式は CI で、slow と mirt 照合のテストは計算機で走らせる。

56. **1 次元の多峰性の探索を根の挟み込みで行う（#340）**: 項目 55 で合意した推奨 (b) を、1 因子の `multimodal=True` に入れた。
    - **探索**（`_global_newton_1d`、ML・MAP・WLE が使う）。EAP からの探索のあと、項目 52 の開始点（$[-20,20]$ の格子の内側の点と、
      急な項目をまたぐ点）を並べ替え、それぞれで $f$ と $f'$ を前進モードで一緒に評価する（`jax.jvp`: スカラーの $\theta$ なら
      1 回の評価で済み、逆モードのテープを持たない）。$f'(x_i)>0\ge f'(x_{i+1})$ の区間は局所最大を挟む。そのうち端点の値
      $\max(f(x_i),f(x_{i+1}))$ が高い $K=8$ 個を残し（`lax.top_k`、形は固定）、EAP からの最大を含む区間（探索済み）は除く。
      それぞれを、端点の高いほうから、区間内に限った `_newton_1d` で詰める。さらに、値の最も高い点の値が EAP からの最大を
      $10^{-9}$ より上回るときは、その点からも探索する。これは (a) そのものなので、(a) が見つけたものは (b) も見つける
      （(b) だけでは、区間の中で符号が 2 回変わる山を見逃すが、(a) はそれを拾えることがある）。結果が EAP からの最大を置き換える
      のは、これまでどおり $10^{-9}$ より高いときだけ。結果どうしでは最初の最大を採り、有限でない値や導関数は何も挟まない。
    - **費用。** パターンに要る探索（0〜9 個）を前に寄せ、その数だけ `while_loop` で回す。`vmap` の塊では、いちばん多いパターンの
      数だけ回り、たいていのモデルのたいていのパターンでは 0 回である。最初の版は 9 個をすべてのパターンで回し（`lax.map`）、
      EAP の最大を含む区間も詰めていたので、WLE が (a) の最大 7 倍遅かった。それを直しても、格子で逆モードの
      `value_and_grad` を使うと、WLE は前進モードの 1.7 倍（3PL、3.43 s）と 3.1 倍（2PL、17.6 s）かかった。
    - **メモリ。** 項目 54 の塊は、1 点あたりの要素を `_GRAD_ELEMENTS` $=2$ 倍（値と接線）として `_grid_batch_size` で決める。
      目的関数が複数の最大を持ちうるモデルの ML と MAP も同じ塊で回すようにした（項目 54 では全パターンを 1 つの `vmap` で回して
      いた）。どの塊に入るかでパターンの結果は変わらない。
    - **$D>1$。** 項目 53 の開始点に、各軸に沿った EAP $\pm2$ 事後 SD を足す（`_axis_starts`、ML と WLE では
      $|\theta_m|\le19.5$ に切る）。固定の求積点を使う得点関数が `spread` として `_global_newton_nd` に渡す。適応的な QMC の
      得点関数は変えていない。
    - **時間**（計算機、CPU、`validation/simulation/multimodal_timing.py`、`multimodal=True`、warm 秒、括弧内は初回。(a) は `develop` での
      2 回の平均（差は 1% 以内）、(b) はこのブランチでその直後に測った。(b) の以前の 2 回とは 3% 以内で一致）:

      | モデル | 方法 | (a) | (b) |
      |---|---|---|---|
      | 3PL、20 項目、5000 人（4403 パターン） | MAP | 0.89 [2.57] | 0.73 [4.65] |
      | | ML | 5.98 [7.51] | 8.49 [12.33] |
      | | WLE | 1.44 [11.50] | 1.95 [12.86] |
      | 2PL、40 項目、20000 人（19521 パターン） | MAP | 0.99 [1.75] | 0.97 [1.73] |
      | | ML | 7.24 [7.88] | 7.23 [7.85] |
      | | WLE | 4.32 [9.02] | 5.52 [10.94] |

      最大常駐メモリ: 3PL の WLE 1091 → 1192 MiB、2PL の WLE 1016 → 1138 MiB、ほかは ±25 MiB 以内。2PL の MAP と ML は
      どちらでも 1 回の探索（凹）。推定値: 6 つの場合のすべてのパターンで (a) と同じ（$10^{-6}$ を超える差なし、有限の差の最大は 0）。
      このデータでは、(b) は WLE で (a) の 1.36 倍（3PL）と 1.28 倍（2PL）、3PL の ML で 1.42 倍かかり、3PL の MAP では速く
      （0.82 倍）、3PL の MAP と ML のコンパイルは約 2〜2.5 s 長い。
    - **テスト。** `tests/test_m4_scoring.py`: 広い山（高さ 1、−5、EAP からの探索はここで止まる）のそばに、細い山（高さ 2、
      SD 0.05、3.1、格子点 3.0 と 3.25 の間）を置く。細い山の格子の値はすべて 0.3 未満なので (a) は 2 回目の探索を始めず、
      (b) は 3.1 を返す。並べ替えていない追加の開始点と ML の上下限でも同じ。細い山がなければ、結果は EAP からの探索とビット単位で
      同じ。項目 54 の塊のテストは `_grid_batch_size` を使う。計算機で: 項目 52 の細かい格子との比較（3PL 3 つ、400001 点）、
      $k$ が 1000 までの圧縮した例、#287 の例、項目 53 の 2 次元・3 次元の格子との比較、mirt 照合が、変えずに通る。
57. **名前が同じになるグループラベルはエラーにする（#290）**: 群は名前、つまりラベルを文字列にしたもので照合するので、`str` に
    限る項目名（項目 51）と違い、整数のラベルはこれまでどおり使える（`1` は群 `"1"`）。#290 まではラベルを
    `np.asarray(group).astype(str)` に通していたので、`[1, "1", 2]` が何も言わずに 2 群として推定されていた。
    - **規則。** 異なるラベルが同じ名前になったら、ラベルと型（`1 (int), '1' (str)`）を示して `SpecificationError` を投げる。
      種類（`str`・`bool`・`int`・`float`、それ以外は型そのもの）と値が一致すれば同じラベルとみなし、NumPy のスカラーは
      Python の値として扱う。`1` と `np.int64(1)` は 1 つの群で、`1` と `"1"`、`True` と `"True"`、`1.0` と `"1.0"`、
      `b"1"` と `"1"` は衝突する。
    - **`1`・`1.0`・`True`** は Python では等しいが、名前は `"1"`・`"1.0"`・`"True"` なので衝突しない。宣言してあれば
      それぞれ別の群、なければ「宣言されていない」エラーになる。リストでは `np.asarray` がこれらを 1 つの群にしていた。型の混ざった
      リストとタプルは object 配列にするようにしたので（`_names.label_array`）、リストと object 配列の結果は同じになる。
      その結果、`[1, 2.5]` のようなリストの名前は `"1.0"` と `"2.5"` ではなく `"1"` と `"2.5"` になる。
    - **欠測のラベル**（NaN、`None`、`pd.NA`、polars の null）は、`cluster=` と同じく常にエラーにする。以前は `"nan"`・
      `"None"`・`"<NA>"` になり、その名前の群があればそこに入っていた。文字列の `"nan"` と `"None"` は普通のラベルである。
    - **対象。** `coerce_groups`（推定、スコアリング、ブートストラップ、DIF、曲線、情報量、分類、共変量つきの
      シミュレーション）、変換の写しを別に持っていた `simulate_responses(theta=, group=)`、`with_groups()` のマッピングの
      キー（`{1: ..., "1": ...}` は黙って群を 1 つ失っていた）と `n_obs` のキー、実験的な Gibbs サンプラー。サンプラーは元の
      ラベルを群の名前として持つので、等しいが型の違うラベル（`1` と `True`）もエラーにする。
    - **限界。** 呼び出し側ですでに変換された配列（`np.array([1, "1"])` は文字列の配列）からは、元の型は分からない。
    - **費用。** 異なるラベルを 1 回だけ名前にする（§28.4）。object 配列は（型、値）をキーにする。$10^6$ 行・200 群で
      0.20〜0.29 s（以前は 0.17〜0.33 s）。
58. **型の混在と欠測の規則を 2 つに揃える（#366）**: 入力はすべてラベルか数値のどちらかで、それぞれ変換を 1 つだけ持つ。
    - **ラベル**（`_names.py` の `names_of`・`encode_labels`）: 群、クラスタ、共変量・テストレット・因子・特徴量・フォーム・
      モデル・実施回の名前と、項目のリスト。どれも項目 57 の規則に従う。`str(label)` で照合し、名前が同じになる異なる
      ラベルと欠測のラベルは `SpecificationError` にする。回答の列名は `str` に限るままとする（項目 51）。ただし、以前から
      ほかの型も受け付けていた `polychoric()` と Gibbs サンプラーは除く。
    - **名前を宣言しないラベル**（`cluster=` とサンプラーの `group`）: `1`・`1.0`・`True` は Python では等しいが、名前は違う。
      宣言との照合で分かれたことに気づけないので、これもエラーにする。以前の `cluster=` は `1` と `"1"` を別のクラスタとし、
      標準誤差が変わっていた。
    - **数値**（`_values.to_float_array`）: 回答、ウェイト、受験者と項目の共変量、項目デザイン。数値として読めるセルは
      受け付けるので、`1`・`"1"`・`True` は 1 になる。ラベルと違い、意味が 1 つに決まるためである。欠測は None、NaN、
      `pd.NA`、NaT、polars の null、マスクされた値で、文字列は欠測とみなさない。以前は `"nan"` を欠測と読み、`"NA"` では
      素の `ValueError` になっていた。エラーには列、最初の行、値、型を示す。
    - **数値の欠測**は、回答では欠測（MAR）、ウェイト・共変量・デザインではエラーとする。
    - **polars** の表は NumPy を通して列ごとに変換する（`to_pandas` には pyarrow が要る）。`covariates=` は polars の列を名前で
      照合するようになった。以前は並び順で使っていた。
    - **対象外**: flexpyctt は別の変換を持つ。
    - **費用。** 列ごとに、異なるセルを 1 回だけ読む。200,000 × 40 の回答で、数値の列 0.24 s（以前 0.25 s）、object 1.2 s
      （0.6 s）、`Int64` 0.6 s（0.25 s）、文字列 0.9 s（1.0 s）。


## 16. 実装上の決定（M5）
1. **項目をまたぐ等値制約（`Model.equal_across_items`、`free_id` の共有）**:
   `Model.equal_across_items(*, items, params)` は、選んだ項目（2 つ以上）の `params` の各パラメタを各群の中で等値にする。
   自由な行に同じ `free_id` を与えて表す（mirt の `CONSTRAIN = (items, param)` に相当。多母集団では `multipleGroup` の
   `CONSTRAIN` と同じく群ごとに適用）。`equal_across_groups` と組み合わせられ、モデルのすべての等値制約は行の
   union–find でまとめるので、重なる制約は 1 つの id を共有する。固定された行は影響を受けない。`free_id` を共有する行は
   （モデルからでも編集した表からでも）異なる項目・異なる項目モデルにまたがってよい（例: 2PL と GRM の共通傾き）。
   ただし 1 つの項目の中では `free_id` は 1 つのパラメタにだけ対応し、行どうしの範囲と事前分布は一致しなければならない
   （従来どおり）。共有パラメタの既定の初期値は、各行の既定初期値の平均。
   **M-step**: 期待完全データ対数事後は $Q(\eta)=\sum_j Q_j(\xi_j(\eta))+\log\pi(\eta)$ なので、項目ごとの分解（§4.3）は
   項目どうしではなく、「`free_id` の共有を辺とする項目グラフの連結成分」どうしの間で成り立つ。Compile 層は項目の
   union–find で成分を求め、2 項目以上の成分を `CoupledBlock` にする（メンバーの family ごとに静的な family 番号・動的な
   項目位置・成分の自由パラメタベクトル $u_c$ への `(G, n, P_f)` の局所インデックス、および $u_c$ の `free_id` と範囲）。
   その M-step は $\sum_{j\in c}\sum_g Q_{jg}(\xi_j^{(g)}(u_c))+\sum_s\log\pi(u_{cs})$ を $u_c$ について同じマスク付き・範囲つき・
   単調な Newton（§13.1、§15.2。勾配と Hessian は自動微分、メンバー family ごとに項目を `vmap`）で最大化する。共有
   パラメタの事前分布は 1 回だけ数えられ、EM の単調性も保たれる。成分の項目は項目ごとの `vmap` ではマスクして
   （スロットを動かさず）、成分のステップをその後に実行する。成分のパラメタは前の反復値から読む（ほかのブロックと
   重ならない）。成分は静的な Python ループなので、小さな成分が多いモデルは成分ごとに Newton ブロックをトレースする。
   2PL の $J$ 項目共通傾きは $1+J$ パラメタの 1 ブロックで、密な Hessian でも想定する規模では軽い。
   **標準誤差と SQUAREM**: Oakes の第 1 項は各項目の Hessian ブロックを `free_id` で足し込み、交差項もスコアを
   `free_id` で集計するので、項目をまたぐ共有パラメタは変更なしで厳密に合算される（周辺対数事後を直接微分する
   `information_hessian` と SQUAREM の範囲も同様）。デルタ法 SE、`n_params`（`free_id` ごとに 1 回）、JSON
   （モデルの `equal_items` フィールド、スキーマバージョン 3）は表から従う。
   **識別**: §4.5・§14.5 の必要条件は変えない（例: 共通の自由傾きと自由な潜在分散は、固定された傾きがないので引き続き拒否）。
2. **多母集団の尤度比検定による DIF（`FitResult.dif`）**:
   `FitResult.dif(data, *, group, items, params=None, scheme="add", p_adjust="holm", item_names=None)` は、推定済みの多母集団モデルの
   群間で `items` の各項目の特異項目機能（DIF）を検定する（Thissen, Steinberg & Wainer, 1993。mirt の `DIF()` に相当）。
   `scheme="add"` では推定済みモデルを基準とし、各項目の `params`（既定: その項目の全パラメタ）を群間で等値にする。
   `scheme="drop"` では逆に群ごとに自由にする（群ごとに別の `free_id`。これらのパラメタにほかの等値制約があるときは項目 26）。変更したモデルを同じ `BAEM` 設定・求積で
   基準の推定値から推定し直し、$X^2=2(\ell_{\text{free}}-\ell_{\text{constrained}})$、$df=|k_{\text{base}}-k_{\text{new}}|$
   から $p=P(\chi^2_{df}>X^2)$ を求める。結果は項目ごとに 1 行で、`item`、`converged`、AIC・SABIC
   （$-2\ell+k\log((N+2)/24)$）・HQ（$-2\ell+2k\log\log N$）・BIC の差（項目を自由にしたモデル − 制約したモデル。mirt と同じ符号で、負なら DIF を支持）、`x2`、`df`、
   `p`、`adj_p`（検定した項目にわたる補正。既定は mirt の `p.adjust = "holm"` と同じ Holm (1979)、`p_adjust="BH"` で Benjamini & Hochberg (1995)、`"none"` で補正なし）。変更は
   パラメタ表で行うので識別性は通常の推定と同じく検査され（唯一のアンカーを自由にすると `IdentificationError`）、
   すでに等値（`"add"`）またはすでに自由（`"drop"`）な項目は `SpecificationError`。MAP 推定は拒否する（統計量は
   最尤推定値での周辺尤度を必要とするため）。DIF は Result 層の推定後の処理で、`jit` で動くのは再推定だけ。
3. **限定情報の適合度（`FitResult.m2`、$M_2$ / $M_2^*$）**:
   `FitResult.m2(data, *, item_names=None, ci=0.90)` は、Maydeu-Olivares & Joe (2005, 2006) に基づく
   項目得点の 1 次・2 次モーメント — $J$ 個の項目平均 $E[y_j]$ と $\binom{J}{2}$ 個の交差積 $E[y_iy_j]$
   （$i < j$、列優先のペア順で mirt の既定 `M2(type = "M2*")` と同じ。2 値項目では厳密に $M_2$）— による
   限定情報の適合度統計量を計算する。対象は単一母集団・欠測なし・`Normal` 潜在分布の MLE 推定
   （双因子 / two-tier・`EmpiricalHistogram` は `SpecificationError`。直積格子上の確認的多次元モデルは §16.19、
   多母集団・欠測データ・MAP 推定は §16.23）。
   標本周辺モーメント $\hat p_2$、推定時の求積格子と正規化した正規重みの上で積分したモデル周辺モーメント
   $\pi_2(\hat\eta)$、局所独立のもとでの $\sqrt{N}(\hat p_2-\pi_2)$ の漸近共分散 $\Xi_2$
   （条件付き 1 次・2 次モーメント $m_{1,jq}=\sum_k kP_{jk}(\theta_q)$、$m_{2,jq}=\sum_k k^2P_{jk}(\theta_q)$ から構成）、
   および自由パラメタベクトル $\eta$ に関する JAX 前進モード自動微分のヤコビ行列
   $\Delta_2=\partial\pi_2/\partial\eta^\top$（共有パラメタは 1 回だけ現れ、等値制約の列和と一致）を用いて、
   $$M_2 = N\,(\hat p_2-\pi_2)^\top C_2\,(\hat p_2-\pi_2),\qquad
     C_2 = \Delta_c(\Delta_c^\top\Xi_2\Delta_c)^{-1}\Delta_c^\top,\qquad
     df = s - q,$$
   とする。ここで $s = J + \binom{J}{2}$、$q = \text{n\_params}$（自由な潜在分布パラメタを含む全自由パラメタ数）、
   $\Delta_c$ は $\Delta_2$ の SVD から得る $\operatorname{col}(\Delta_2)$ の直交補空間の正規直交基底である。
   漸近 $\chi^2_{s-q}$ 分布が成り立つには $df = s - q > 0$ かつ列フルランク $\operatorname{rank}(\Delta_2) = q$
   （1 次・2 次モーメントからの局所識別可能性。Maydeu-Olivares & Joe, 2005, Theorem 1; 2006, Theorem 2）が
   必要である。$df \le 0$ または $\operatorname{rank}(\Delta_2) < \operatorname{ncol}(\Delta_2)$（例: 多値項目の自由
   パラメタ数が項目数を超える $P_j > J$ や傾きが 0 に固定された場合、$df > 0$ であっても起こりうる）のときは、
   1 次・2 次モーメントからは局所識別できない（または残差自由度がない）旨の `FlexpyirtWarning` を出し、
   `m2`・`p`・RMSEA・信頼区間・`tli`・`cfi` をすべて `NaN` とする（`df` と `srmsr` は有限のまま）。
   $(s - r)$ 次元の 2 次形式を $df = s - q$ と組み合わせることは決してしない。
   **$\Delta_2$ における自由な潜在分布パラメタ**: mirt 1.48.5 までは自由な潜在平均・分散の列を $\Delta_2$ から除きつつ
   $df$ からは引いている（1.49 は含める）。flexpyirt は Maydeu-Olivares & Joe (2005, 2006) に従い、既定ではすべての自由パラメタ
   （項目・潜在分布とも）を $\Delta_2$ に含める。内部関数 `_m2.m2_statistic` に非公開の `_latent_in_delta: bool = True`
   引数を持ち、検証テストで理論定義と `False` 指定時の mirt 一致の両方を確認できるようにしている（自由な潜在パラメタが
   ないモデルでは両者は一致する）。
   **補助適合度指標**:
   - $p = P(\chi^2_{df} > M_2)$（生存関数）。
   - $\mathrm{RMSEA} = \sqrt{\max(0, M_2/df - 1)/(N - 1)}$（$df \le 0$ または $N \le 1$ で `NaN`）。$(100\,\mathrm{ci})\%$ 信頼区間は
     非心 $\chi^2$ 分布の CDF を逆算して $\sqrt{\lambda/(N\,df)}$ で求める（MacCallum, Browne & Sugawara, 1996。
     mirt の `RMSEA.CI` と同じく、$P(\chi^2_{df}\le M_2)$ がすでに目標確率以下のときは 0 とし、上側端点の探索区間は
     $\max(N, 5M_2)$ で根が挟まれない場合に倍増して拡張し、上端が誤って 0 に潰れないようにする）。列名は `ci` に従う
     （例: `ci=0.90` で `rmsea_5`, `rmsea_95`）。
   - $\mathrm{SRMSR} = \sqrt{\binom{J}{2}^{-1}\sum_{i<j}(r_{ij} - \hat\rho_{ij})^2}$（観測とモデルから導く項目得点相関行列の差。
     モデル分散の対角要素は $E[y_j^2] - E[y_j]^2$）。
   - **帰無モデル・TLI・CFI**: 全項目が 2 値（全項目で $K_j = 2$）のとき、すべての傾きを 0 に固定した独立（帰無）モデルは
     各項目 1 個の自由切片を持ち、MLE は観測比率を再現する。このとき直交補空間上の 2 次形式は解析的に
     $M_{2,\text{null}} = N\sum_{i<j} r_{ij}^2$、$df_{\text{null}} = \binom{J}{2}$ へ簡約される（閉形式・厳密、mirt の
     `M2(null.mod)` と一致）。$M_{2,\text{null}} > M_2$ かつ $df > 0$ のとき、
     $\mathrm{TLI} = (M_{2,\text{null}}/df_{\text{null}} - M_2/df)/(M_{2,\text{null}}/df_{\text{null}} - 1)$（上限クリップなし）、
     $\mathrm{CFI} = \operatorname{clip}(1 - (M_2 - df)/(M_{2,\text{null}} - df_{\text{null}}), 0, 1)$ とし、
     $M_{2,\text{null}} \le M_2$ では `FlexpyirtWarning` を出して両者を `NaN` とする。
     多値項目（$K_j > 2$）を含むモデルでは `tli` と `cfi` を `NaN` とする。$M_2^*$ の項目得点モーメントでは、
     帰無モデルの $\Delta_{\text{null}}$ において各項目の $K_j - 1$ 本の切片列が厳密に線形従属となるため
     （$\operatorname{rank}(\Delta_{\text{null}}) = J < \sum_j(K_j - 1)$）、$df_{\text{null}} = s - \sum_j(K_j - 1)$ による
     帰無 $M_2^*$ は定義不能である（mirt 1.46.1 はランクを確認せず `qr.Q(qr(delta), complete = TRUE)` の `ncol(delta)`
     列目以降を取り出しており、項目順や丸め誤差に依存して任意の方向を捨てている）。
   モーメント積分と $\Delta_2$ は JAX、$\Xi_2$・SVD 直交補空間・各適合度指標は `jit` の外の NumPy/SciPy で計算する。
4. **Davidian 曲線潜在分布（`DavidianCurve`、§4.4、V19）**:
   `DavidianCurve(degree, *, mean=0.0, var=1.0, free_mean=False, free_var=False)`（および
   `DavidianCurve.free(degree, *, mean=0.0, var=1.0)`）は、次数 $k\in\{1,\dots,10\}$ の単一群 1 次元 Davidian 曲線密度を
   指定する（Zhang & Davidian, 2001；Woods & Lin, 2009）。多母集団（`Model.with_groups`）および多次元
   （`Model.with_factors`）での `DavidianCurve` は `SpecificationError` を投げる（mirt 1.46.1 は Davidian 曲線の自由平均・
   分散パラメタと標準誤差を禁止しているため）。
   **密度と解析的標準化**:
   $\psi_j(z)=He_j(z)/\sqrt{j!}$（$j=0,\dots,k$）を正規化確率論的 Hermite 多項式（$\varphi(z)=(2\pi)^{-1/2}e^{-z^2/2}$ に対して
   正規直交）とし、$P_k(z;\boldsymbol\phi)=\sum_{j=0}^k c_j(\boldsymbol\phi)\psi_j(z)$ により
   $h_k(z;\boldsymbol\phi)=P_k(z;\boldsymbol\phi)^2\varphi(z)$ とする。単位ベクトル $\mathbf c(\boldsymbol\phi)\in S^k$ には
   余弦優先の球面座標 $c_0=\prod_{m=1}^k\cos\phi_m$、$c_j=\sin\phi_j\prod_{m=j+1}^k\cos\phi_m$（$j=1,\dots,k$）を採用する。
   `dcurver` の正弦優先座標（$c_0=\sin\phi_1$）は $N(0,1)$ を $\partial\mathbf c/\partial\phi_{2:k}=\mathbf 0$ となる極特異点
   $\phi_1=\pi/2$ に置く。本座標系は $N(0,1)$ をヤコビアンが単位行列 $\partial c_j/\partial\phi_m|_{\mathbf 0}=\delta_{jm}$
   となる $\boldsymbol\phi=\mathbf 0$ に置き、かつ $\phi_k=0$ で次数 $k-1$ を厳密に内包する。両座標系はともに $S^k$ 全体を覆うため
   同一の密度族を張る（$P_k^2$ を変えない $\mathbf c\mapsto-\mathbf c$ を除いて識別される）。ただし座標系だけでは $N(0,1)$ は
   停留点でなくならない: 1 次の摂動 $\psi_1(z)\varphi(z)$ と $\psi_2(z)\varphi(z)$ は純粋な位置・尺度の変化であり、解析的標準化で
   除去される（mirt の未標準化パラメタ化では自由な項目パラメタが吸収する）ため、$\boldsymbol\phi=\mathbf 0$ における
   $\phi_1,\phi_2$ のスコアはどのデータでも恒等的に 0 になる（$k=1$ では $\phi=0$ が常に停留点）。mirt 1.46.1 が V19b
   （$k=2$）で $N(0,1)$ に停滞するのはこの理由と $\phi_2$ の極特異点の組み合わせによる。flexpyirt は後述の摂動つき既定初期値で
   これを脱する。
   **$\boldsymbol\phi=\mathbf 0$ での情報行列の特異性**: このため Fisher 情報行列は $\boldsymbol\phi=\mathbf 0$ で
   $(\phi_1,\phi_2)$ 方向に特異になる（$k=1$ では $\phi_1$ 方向）。真の潜在密度が正規に近いと $\hat{\boldsymbol\phi}$ は
   不安定に定まり、尤度が複数の局所最大を持ちうるうえ、角度の SE（とそれに基づく Wald 検定）は信頼できず、`Normal` に対する
   `DavidianCurve` の尤度比検定は通常の $\chi^2$ 参照分布に従わない（帰無仮説がモデルの 1 次の識別が失われる点にある）。
   次数の比較は `Normal` との尤度比検定ではなく AIC/BIC で行う（Woods & Lin, 2009 と同様）。
   Hermite の 3 項漸化式より $Z\sim h_k(\cdot;\boldsymbol\phi)$ の連続モーメントは閉形式で
   $$\mu_Z(\boldsymbol\phi)=2\sum_{j=0}^{k-1}\sqrt{j+1}\,c_jc_{j+1},\qquad
     \sigma_Z^2(\boldsymbol\phi)=\sum_{j=0}^k(2j+1)c_j^2+2\sum_{j=0}^{k-2}\sqrt{(j+1)(j+2)}\,c_jc_{j+2}-\mu_Z(\boldsymbol\phi)^2>0$$
   と与えられる。$\theta=\mu+\sigma(Z-\mu_Z)/\sigma_Z$ により解析的に標準化すると、密度
   $f_k(\theta;\mu,\sigma^2,\boldsymbol\phi)=(\sigma_Z/\sigma)h_k(z(\theta);\boldsymbol\phi)$
   （$z(\theta)=\mu_Z(\boldsymbol\phi)+\sigma_Z(\boldsymbol\phi)(\theta-\mu)/\sigma$）は任意の $\boldsymbol\phi\in\mathbb R^k$ で
   厳密な連続平均 $\mu$・分散 $\sigma^2$ を持つ（また $\mu=\mu_Z$、$\sigma^2=\sigma_Z^2$ と置けば `dcurver::ddc` に厳密一致する）。
   **格子重み・M-step・mirt との比較**:
   求積対数重みは $\log w_q=\operatorname{log\_softmax}_q(\log(P_k(z_q)^2)-\tfrac12 z_q^2)$ で格子上に正規化する
   （多項式の厳密な零点 $P_k(z_q)=0$ は二重 `where` でガードする）。角度 $\phi_1,\dots,\phi_k$ は最適化中 `(-inf, inf)` の
   無制約とし、係数 $c_j$ の符号反転を Newton や SQUAREM が妨げられないようにする。`ParameterTable` は
   `item="__latent__"`、`model="Davidian"` の下に `mean`・`var`・`phi_1..phi_k` を持ち、識別性検査は §4.5
   （`Normal` と同じ平均・分散ルール、潜在パラメタへの事前分布は `SpecificationError`）に従う。解析的標準化により
   $\boldsymbol\phi=\mathbf 0$ で $\phi_1,\phi_2$ の 1 次微分が相殺するため、既定初期値には合計得点の経験的歪度の符号 `sign` に
   合わせた微小摂動（$k=1$ で `phi_1 = 0.1 * sign`、$k\ge 2$ で `phi_1 = -0.1 * sign, phi_2 = 0.1, phi_{3..k} = 0`）を与える。
   これらの初期値では、標準化した初期密度の 3 次標準化モーメントが `sign` と同符号になる: 主要項は $k=1$ で
   $\approx 4\phi_1^3$（$\phi_1=0.1$ で `+0.0039`）、$k\ge 2$ で $\approx -8.3\,\phi_1\phi_2$（$(\phi_1,\phi_2)=(-0.1,0.1)$ で
   `+0.083`）であり、$\phi_2=0.1$ は初期値を $\boldsymbol\phi=\mathbf 0$ の停留点から外す（`tests/test_m5_davidian.py` で検査）。
   潜在分布の M-step は $Q^{\text{lat}}=\sum_q \bar n_q\log w_q$ を既存のマスク付き Newton（`_newton.py`）で最大化し、
   EM の単調性（非減少）・特別処理なしの SQUAREM・相対 $\sim 10^{-12}$ での Oakes == Hessian SE を保つ（対照的に mirt 1.48.5 までは
   期待度数に Woods の線形補間 `standardizeQuadrature` をかけてから未正規化の `ddc` を `nlminb` で最適化するため、EM 単調性が
   崩れ、`SE = TRUE` と自由平均・分散が禁止される。V19a では mirt 自身の離散化尤度に対しても停留点でない点（`PHI_3` の
   スコア $\approx 56.7$）で停止し、V19b では $N(0,1)$ の停留点に停滞する。いずれも対数尤度は真に低い。VALIDATION.ja.md V19 参照）。
   **スコアリング・出力・JSON**:
   `FitResult.latent` は `mean`・`var`・`phi_1..phi_k` とその SE を返し、`latent_weights` はパラメトリック分布のため `None`。
   `score()` は `"EAP"`（求積格子上）と `"PV"`（501 点細密格子上）で推定した Davidian 密度を用い、`"ML"` と `"WLE"` は尤度のみ、
   `"MAP"` は $P_k(z)^2\varphi(z)$ が多峰になったり実根で密度 0 になったりするため `SpecificationError`（mirt の
   `use_dentype_estimate` の制限と同じ）。`item_fit()` は検証されるまで `DavidianCurve` を拒否する。`_json.py` に
   `"DavidianCurve"` を登録し、JSON ペイロードの形は変わらないため `schema_version` は 3 のままとする。
5. **微分可能な IRT 尺度リンキング（`link`、`LinkResult`、V20）**:
   別々に推定した 2 つの 1 次元尺度を共通項目を介して結ぶ特性曲線法（§1）。`source`（新フォーム）の尺度を
   `target`（基準フォーム）の尺度へ写す線形変換 $\theta^* = A\theta + B$（$A > 0$）の係数 $(A, B)$ を求める
   （Kolen & Brennan, 2014）。$\theta = (\theta^* - B)/A$ より、傾き–切片パラメタ化での項目パラメタは
   $a^* = a / A$ および以下で変換される。
   - `DichotomousKernel`（2PL/Rasch）・`FourPLKernel`（3PL/4PL）: $d^* = d - aB/A$（漸近線 $g, u$ は不変）。
   - `GradedKernel`（GRM）: $d_k^* = d_k - aB/A$（$k = 1, \dots, K-1$。順序 $d_1 > \dots > d_{K-1}$ を保存）。
   - `GPCMKernel`（GPCM/PCM）: $d_k^* = d_k - k\,aB/A$（$k = 1, \dots, K-1$、$d_0 = 0$）。
     $k a^* \theta^* + d_k^* = k a\theta + d_k$ とステップ困難度 $b_k^* = A b_k + B$ を保存する。
   - `NominalKernel`（名義反応モデル。V40）: スコアリング係数は不変で $\mathrm{ak}_k^* = \mathrm{ak}_k$
     （$k = 1, \dots, K-2$。$\mathrm{ak}_0 = 0$ と $\mathrm{ak}_{K-1} = K-1$ は固定のまま）、切片は
     $d_k^* = d_k - \mathrm{ak}_k\,aB/A$（$k = 1, \dots, K-1$、$d_0 = 0$）。
     $\mathrm{ak}_k a^* \theta^* + d_k^* = \mathrm{ak}_k a\theta + d_k$ を保存する。GPCM の変換で $k$ を
     $\mathrm{ak}_k$ に置き換えたもので、$1/A$ は $a$ だけが吸収するので mirt の識別制約
     （$\mathrm{ak}_0 = 0$、$\mathrm{ak}_{K-1} = K-1$、$d_0 = 0$）の中に収まる。
   4PL の上方漸近線 $u$ は $g$ と同じく不変である（どちらも確率であり $\theta$ 上の位置ではない）。変わるのは
   $a$ と $d$ だけである（V40）。
   任意の 1 次元 `ItemKernel` で $P_j(y=k \mid \theta^*; \xi_j^*) = P_j(y=k \mid (\theta^* - B)/A; \xi_j)$ が成り立つため、
   目的関数は `kernel.log_prob` から直接計算し、手書きの導関数を持たない。
   - **Haebara 法**（Haebara, 1980; 多値拡張 Kim & Lee, 2006）:
     $H_{\mathrm{fwd}}(A,B) = \sum_q w_q^{(t)} \sum_{j\in\mathcal{C}} \sum_{k=0}^{K_j-1} [P_{jk}^{\mathrm{tgt}}(\theta_q^{(t)}) - P_{jk}^{\mathrm{src}}((\theta_q^{(t)}-B)/A)]^2$。
     和は 2 値項目の両カテゴリを含む全カテゴリにわたる（Kim & Lee, 2006 の流儀）。そのため 2 値項目の寄与は
     $2[P^{\mathrm{tgt}} - P^{\mathrm{src}}]^2$ で Haebara (1980) の原式の 2 倍になる。共通項目がすべて 2 値なら解は変わらず
     報告される目的関数値が 2 倍になり、混在形式のアンカーでは 2 値項目は多値項目に対して Kim & Lee の重みを持つ。
   - **Stocking–Lord 法**（Stocking & Lord, 1983; 多値拡張 Kim & Lee, 2006）:
     $\mathrm{SL}_{\mathrm{fwd}}(A,B) = \sum_q w_q^{(t)} [\mathrm{TCC}^{\mathrm{tgt}}(\theta_q^{(t)}) - \mathrm{TCC}^{\mathrm{src}}((\theta_q^{(t)}-B)/A)]^2$。
     ただし $\mathrm{TCC}(\theta) = \sum_{j\in\mathcal{C}}\sum_{k=0}^{K_j-1} k\,P_{jk}(\theta)$。
     名義項目も他の項目と同じくカテゴリ番号 $k$ で採点する（mirt の `expected.item()` と同じ。$\mathrm{ak}_k$ では
     ない）。変換が厳密に成り立てば曲線が一致するときに限り 0 になる損失である点は変わらないが、名義項目の得点は
     カテゴリの符号化に依存するので、順序のないカテゴリでは得点を使わない Haebara 法が自然な選択である。
   - **対称版**（`symmetric=True`; Kim & Lee, 2006）: 逆方向（$P_{jk}^{\mathrm{src}}(\theta_q^{(s)})$ と
     $P_{jk}^{\mathrm{tgt}}(A\theta_q^{(s)} + B)$、$\mathrm{TCC}$ も同様）の二乗差を加える。既定では $(\theta^{(t)}, w^{(t)})$ は
     `target` 群の推定済み潜在分布の求積格子・重み、$(\theta^{(s)}, w^{(s)})$ は `source` 群のものを使うため、対称版は
     `source` と `target` を入れ替えると厳密に $(1/A, -B/A)$ になる。`nodes` / `weights` を明示すると格子を上書きする
     （重みは和が 1 になるよう正規化し、`nodes` のみ指定時は一様重み）。
   **最適化**: Mean/Mean 初期値（$A_0 = \sum |a_j^{\mathrm{src}}| / \sum |a_j^{\mathrm{tgt}}|$、
   $B_0 = \bar b^{\mathrm{tgt}} - A_0 \bar b^{\mathrm{src}}$）から出発し、`LinkingProblem` pytree 上の jit 済み・
   形状静的な 2 次元範囲付き単調 Newton 最小化器（`_linking.solve_linking`、`lax.while_loop`）で `jax.grad` と
   `jax.hessian` を用いて解く。$A > 0$ は境界の中点への射影で保ち、Hessian が正定値でないときは
   Levenberg–Marquardt 減衰にフォールバックし、ステップのユークリッドノルムを `_MAX_STEP = 1` で打ち切り
   （悪い初期値から曲線が重ならない平坦な領域へ飛ばないため）、40 段階の並列バックトラッキングと最適点近傍での
   1-ULP 勾配仕上げを行う。収束判定は $\|\nabla F\|_\infty \le$ `tol`（絶対値、既定 $10^{-10}$。重みの和が 1 で
   $F$ は共通項目数とともに大きくなるが、スケール調整はしない）。`tol` に達する前に $F$ を減らすステップがなくなると
   `converged = False` で終了し `ConvergenceWarning` を出す。Mean/Mean は初期値にすぎず、傾きの絶対値を合計し、
   全共通項目の表示用閾値をすべてまとめて平均するため、多値項目は項目単位の平均より重みが大きい。名義項目には
   表示用閾値がないので、位置 $-d_{K-1}/((K-1)a)$（最初と最後のカテゴリ曲線の交点）1 つを $\bar b$ に入れる。
   これは $Ab + B$ で変換される。
   **標準誤差（Ogasawara, 2001）**: 最適点 $\hat c = (\hat A, \hat B)$ の停留条件
   $g(c, \eta_s, \eta_t) = \nabla_c F(c, \eta_s, \eta_t) = 0$ に陰関数定理を適用し、共通項目に現れる一意な自由パラメタ
   （固定パラメタや共有 `free_id` をそのまま反映）に対して `jax.jacfwd(g, 0)` と `jax.jacrev(g, 1/2)` から
   $J_s = -H_{cc}^{-1} H_{c,\eta_s}$、$J_t = -H_{cc}^{-1} H_{c,\eta_t}$ を得て、
   $\mathrm{Cov}(\hat A, \hat B) = J_s \Sigma_s J_s^\top + J_t \Sigma_t J_t^\top + J_s \Sigma_{st} J_t^\top + J_t \Sigma_{st}^\top J_s^\top$
   を計算する。別々の `FitResult` は独立な推定とみなす（$\Sigma_{st} = 0$）。同じ `FitResult` を `source` と `target` の
   両方に渡したとき（1 つの多母集団推定の 2 群）は、その同時 `vcov` の交差ブロックを $\Sigma_{st}$ とするため、両群で
   共有される等値制約アンカーでは $(A, B) = (1, 0)$、共分散 0 になる。重なるデータで推定した別々の `FitResult` は
   検出しない。**求積重みは固定とする。** 既定の重みは推定済み潜在分布（群の平均・分散が自由なときや EH では推定値）
   だが、正しく指定されたモデルの下では 1 次まで厳密である: $\partial g/\partial w_q$ は曲線残差と曲線の導関数の積の
   重み付き和で、母集団の解では残差が 0 なので $H_{c,w} = 0$ になる。項目パラメタのドリフトや DIF（母集団の残差が
   0 でない）の下では重みの標本変動を無視する。SE は収束した解でのみ計算する。収束しない場合、自由な共通項目パラメタが
   ある側の `vcov` がない場合、$H_{cc}$ が正定値でない場合は `vcov = None`、SE は `NaN` とする。
   **変換後の項目と得点**: `LinkResult.items` は `source` の全項目を基準尺度で表す。傾き固定のモデル（Rasch・PCM）は
   $a^* = 1/A$（1 ではない）となり、`Model.fix_from` はその傾きで固定する。`transform_theta` は `theta` と全 `pv*` 列を
   $A\theta + B$、`se` を $A\,\mathrm{se}$ で写し、$(A, B)$ を既知として扱う（リンキング誤差は加えない）。
   **Python シェル層での検証**: 多次元結果、群指定のない多母集団結果、共通項目でカーネルまたはカテゴリ数が一致しない場合、
   および不正な `nodes` / `weights` は `SpecificationError` を送出する。
6. **名義反応モデル（`Nominal(n_categories)`、`NominalKernel(n_categories, n_factors=1)`、V23）**:
   Thissen, Cai & Bock (2010) の全体傾き × 採点関数パラメタ化による Bock (1972) の名義反応モデルで、R mirt の
   `itemtype = "nominal"`（Chalmers, 2012）に対応する:
   $$P(y=k\mid\boldsymbol\theta)=\frac{\exp\big(\mathrm{ak}_k\,\mathbf a^\top\boldsymbol\theta+d_k\big)}{\sum_{c=0}^{K-1}\exp\big(\mathrm{ak}_c\,\mathbf a^\top\boldsymbol\theta+d_c\big)},\qquad k=0,\dots,K-1,\quad \mathrm{ak}_0=0,\ \mathrm{ak}_{K-1}=K-1,\ d_0=0.$$
   カテゴリは `0..K-1`（`n_categories >= 2` を検証）で、$D\in\{1,2,3\}$ に対応する（`_linear_predictor(theta, params[:D], D)`
   に採点ベクトル $\mathrm{ak}$ を掛け、`jax.nn.log_softmax` で数値安定に評価する）。
   - **内部パラメタと範囲**: mirt の `coef(m)` / `pars = "values"` は `a1`（`a1..aD`）、`ak0..ak{K-1}`、
     `d0..d{K-1}` を返し、`ak0 = 0`・`ak{K-1} = K - 1`・`d0 = 0` を固定（`est = FALSE`）、範囲はすべて
     `(-Inf, Inf)` とする。`GPCMKernel`（§15.8）と同様、これら 3 つの固定識別定数は `ParameterTable` の行ではなく
     カーネル内部の定数として持つ（`_check_identification` が固定傾きや固定切片と誤認しないようにするため）。したがって
     `param_names` は $D=1$ で `("a", "ak1", ..., "ak{K-2}", "d1", ..., "d{K-1}")`、$D\in\{2,3\}$ で
     `("a1", ..., "aD", "ak1", ..., "ak{K-2}", "d1", ..., "d{K-1}")` となり、既定ですべて自由推定・非有界
     `(-inf, inf)` とする。$\mathrm{ak}_k=k$（$k=1,\dots,K-2$）に固定すると `Nominal(K)` は `GPCM(K)` に厳密に
     一致する（`Nominal(2)` は自由な `ak` を持たず、`GPCM(2)` / `TwoPL` と一致する）。
   - **初期値・識別性・推定可能性**: mirt の既定初期値（`a1 = 0.851`、`ak1 = ... = ak{K-2} = 0.5`、
     `d1 = ... = d{K-1} = 0`）は反復 0 で中間カテゴリ $1,\dots,K-2$ の予測子が同一になり、減衰なしの
     `optimizer = "NR"` では同時 Hessian が不定になって `a1 = 0` に捕捉されることがある（`Science` など）。
     flexpyirt では `Nominal(n_categories)` を GPCM の初期値から開始する: $a_j^{(0)}$ は項目−残余相関（§4.10。$D>1$ では
     因子別項目−残余相関、§15.31）、採点係数は互いに異なる $\mathrm{ak}_{jk}^{(0)}=k$（$k=1,\dots,K-2$）、切片は GPCM の
     初期切片 $d_{jk}^{(0)}$（`_gpcm_intercept_starts`、§15.9）。これにより反復 0 でのカテゴリ対称性を破りつつ、真の
     $\mathrm{ak}_k$ が非単調や負の項目も順序制約なしの最尤解へ収束する。§4.5 / §15.31 の識別性検査では
     `slope_params` を `("a",)`（`("a1", ..., "aD")`）、`intercept_params` を `("d1", ..., "d{K-1}")` とする
     （`ak1..ak{K-2}` はカテゴリ間の相対形状を担い、$\mathrm{ak}_k=k$ を固定しても GPCM になるだけで自由な潜在分散や
     潜在平均を識別しない）。自由パラメタを持つ項目では `0..K-1` の全カテゴリが観測されている必要がある
     （`_check_estimable`）。
   - **表示用閾値・FIPC・JSON・ML スコアリング**: mirt の `coef(m, IRTpars = TRUE)` は名義反応項目について $\theta$
     尺度の閾値 $b_k$ ではなく Bock (1972) のゼロ和パラメタ $a_k^*=a\,\mathrm{ak}_{k-1}-\overline{a\,\mathrm{ak}}$
     （`a1..aK`）と $c_k^*=d_{k-1}-\bar d$（`c1..cK`）を返し、隣接カテゴリの交点
     $-(d_k-d_{k-1})/[a(\mathrm{ak}_k-\mathrm{ak}_{k-1})]$ も $\mathrm{ak}_k=\mathrm{ak}_{k-1}$ で特異になる。そのため
     `NominalKernel` は `irt_names = ()`・`irt_dependency_indices = ()`（`FitResult.items` に `b` / `bk` 列を追加しない）
     とし、`Model.fix_from()` は `Nominal` 項目に対して `parameterization="slope_intercept"` を受け付け、
     `parameterization="irt"` は `SpecificationError` とする。`_json.py` の多値項目レジストリに `"Nominal"` を追加する
     （スキーマバージョン 3 および旧バージョン 1–2 の読み込み互換を維持）。1 次元 ML スコアリング
     （`_scoring._pattern_flags`）では、各カテゴリの有効傾き $s_c=a\,\mathrm{ak}_c$ から最低・最高 $\theta$ カテゴリ
     （$a\neq 0$ のもとで $s_{y_j}=\min_c s_c$ および $s_{y_j}=\max_c s_c$）を判定し、非単調なカテゴリ
     （$\mathrm{ak}_k<0$ や $\mathrm{ak}_k>K-1$）を正しく扱いつつ $0\le\mathrm{ak}_k\le K-1$ では $0$ と $K-1$ に
     帰着させる。これは mirt 1.48.5 までと意図的に異なる（1.49 は一致する）。mirt の `fscores(method = "ML")` は $\mathrm{ak}$ にかかわらず
     全項目カテゴリ 0 / 全項目最上位カテゴリのパタンに $\mp\infty$ を返すが、$\mathrm{ak}_1<0$ では全 0 パタンの
     ML 推定値は内点にあり、flexpyirt はその値を返す（VALIDATION.md V23）。
   - **退化項目**: `fit()` は、傾きが自由な `Nominal` 項目（$K\ge 3$）について、傾きのノルムが $10^{-3}$ 未満
     （項目が情報を持たず $\mathrm{ak}_1..\mathrm{ak}_{K-2}$ が識別されない。mirt の NR が既定初期値から陥る鞍点）か、
     $|\mathrm{ak}_k|$ または $|d_k|$ が 50 を超える（カテゴリの発散）ときに `HeywoodWarning` を出す。
   - **照合（V23）**: mirt の名義モデルの既定初期値では NR が `Science` で鞍点に止まるため、
     `validation/r/m5_nominal_reference.R` は mirt の NR を GPCM の点から開始し、mirt の別の初期値 5 通りのうち最良のものが
     より高ければそこから NR をやり直す（大半が非単調な V23e では GPCM の点からの NR は局所最大に止まる）。flexpyirt は
     自身の既定初期値から推定し、1 次元（`Science`、順序のない・負の $\mathrm{ak}$ を含むシミュレーション、名義 + 2PL、
     大半が非単調な項目）と 2 因子の確認的モデル（V23f）のすべてで VALIDATION.md の許容誤差内で mirt の解に到達する。
     3 因子の名義モデルは単体テストのみ。mirt は V23e の真に $+\infty$ のパタン 1 つを `max_theta = 20` の境界に残す。
     ML の極端パタンは R での独立な対数尤度走査と照合する。

7. **混合正規潜在分布（`NormalMixture`、§4.4、V22）**:
   `NormalMixture(n_components, *, mean=0.0, var=1.0, free_mean=False, free_var=False,
   means=None, variances=None, weights=None)`（および `NormalMixture.free(n_components, ...)`）は、
   $k\in\{2,\dots,10\}$ 個の正規成分の有限混合（Mislevy, 1984）である単一群 1 次元の潜在密度を指定し、
   **項目パラメタは共通の 1 組**とする（潜在密度が非正規な 1 つの母集団）。クラスごとに項目パラメタを持つ混合 IRT
   モデル（Rost, 1990；Bolt, Cohen & Wollack, 2001）ではない。後者は mirt の `dentype = "mixture-k"` の既定だが対象外。
   多母集団（`Model.with_groups`）および多次元（`Model.with_factors`）での `NormalMixture` は `SpecificationError`
   を投げる。
   **素の（ゲージ）パラメタ化**: $\boldsymbol\lambda=(0,\lambda_2,\dots,\lambda_k)$、$\pi=\operatorname{softmax}(\boldsymbol\lambda)$ として
   $$h(z)=\sum_{c=1}^k\pi_c\,\phi(z;\tilde\mu_c,\tilde\sigma_c^2),\qquad
     \tilde\mu_1=0,\ \tilde\sigma_1^2=1$$
   とし、$c=2,\dots,k$ について `rmean_c` $=\tilde\mu_c$、`rvar_c` $=\tilde\sigma_c^2>0$、`logit_c`
   $=\lambda_c=\log(\pi_c/\pi_1)$ を自由にする。これは `multipleGroup(..., dentype = "mixture-k", invariance =
   c(<全項目>, "free_means", "free_var"))` におけるクラス `MIXTURE_c` の `MEAN_1`・`COV_11`・`PI` そのものである
   （クラス 1 は $N(0,1)$・`PI = 0` に固定され、項目はクラス間で等値。mirt は混合係数をクラス 1 との対数比で保持する）。
   素の成分 1 は $z$ の位置・尺度のゲージを固定するだけで、母集団の「基準クラス」ではない。
   **解析的標準化**: 素の混合は厳密な連続モーメント $M=\sum_c\pi_c\tilde\mu_c$、
   $V=\sum_c\pi_c(\tilde\sigma_c^2+\tilde\mu_c^2)-M^2>0$ を持つ。Davidian 曲線（§16.4）と同様に
   $\theta=\mu+\sigma(Z-M)/\sqrt V$ とすると、$\theta$ 尺度で成分 $c$ は $N(\mu_c,\sigma_c^2)$、
   $$\mu_c=\mu+\sigma\,\frac{\tilde\mu_c-M}{\sqrt V},\qquad \sigma_c^2=\sigma^2\,\frac{\tilde\sigma_c^2}{V}$$
   となり、任意の形状で $\sum_c\pi_c\mu_c=\mu$、$\sum_c\pi_c(\sigma_c^2+\mu_c^2)-\mu^2=\sigma^2$ が厳密に成り立つ。
   `mean` $=\mu$ と `var` $=\sigma^2$ は既定で 0 と 1 に固定し、自由にするときは §4.5 の `Normal` の識別規則に従う
   （Rasch/PCM では `free_var=True`、FIPC では `NormalMixture.free(k)`）。形状は $3(k-1)$ 個の自由パラメタを加える。
   **標準化する理由（決定）**: mirt 自身のパラメタ化はクラス 1 を $N(0,1)$ に固定し、項目パラメタがクラス 1 の尺度を
   担う。項目の初期値は全体が $N(0,1)$ である前提で求める（§4.10）ので二峰の母集団のどの成分とも合わず、一般的な
   初期値からの EM は尺度の合わない領域を通り、劣った停留点に止まりうる（例えば自由な成分がほぼすべての質量を吸収し
   $\pi_1\to 0$ となって尺度が識別されない点）。V22a のデータでは、mirt のパラメタ化での同じ EM（下記の節点レベルの
   M-step）は 4 通りの初期形状のうち 2 通り（成分 2 を $+1.5$ または $-1.5$ に置く）で最大値より対数尤度で 12.7–47.6
   低い点に止まり、残り 2 通りでも通常の EM で 3,848–4,505 反復を要した。標準化すると 4 通りすべてから最大値に達し、
   通常の EM で 602–661 反復（SQUAREM で 28–93 反復）だった。mirt 自身は生成値から始めて `TOL = 1e-10` で 4,555 回の
   EM サイクルを要した（VALIDATION.md V22）。
   項目パラメタは全体を標準化した尺度にあり、`Normal`・`EmpiricalHistogram`・`DavidianCurve` の推定と同じ約束なので
   それらと比較できる。
   mirt との同値性: $\mu=0,\sigma^2=1$ のとき、格子 $\theta_q$ 上の flexpyirt のモデルは格子 $z_q=M+\sqrt V\theta_q$ 上の
   mirt のモデルに一致し、$a=a^{\text{mirt}}\sqrt V$、$d_k=d_k^{\text{mirt}}+s_k\,a^{\text{mirt}}M$
   （2PL/3PL/4PL/GRM では $s_k=1$、GPCM/PCM では $s_k=k$）である。正規化した各成分の密度はアフィン変換で不変だからである。
   **格子の重み**: mirt の `dentype = "mixture-k"` がクラスごとに正規化した密度を積み重ねるのと同様に、各成分を
   格子上で正規化してから混合する:
   $$\log w_q=\log\sum_{c=1}^k\pi_c\tilde w_{cq},\qquad
     \log\tilde w_{cq}=\operatorname{log\_softmax}_q\Big(b_q-\frac{(\theta_q-\mu_c)^2}{2\sigma_c^2}\Big)$$
   （$b_q$ は節点ごとの固定の対数基底重みで、等間隔格子では 0）。各成分は同じ格子上で $(\mu_c,\sigma_c^2)$ の `Normal` が
   受け取る重みそのものになるので、Gauss–Hermite 格子（§15.44）も `Normal` と同様に使え、$\pi_c$ は成分 $c$ の格子上の
   質量に厳密に一致する。分散が正でなければ NaN を返す（直線探索と SQUAREM が退ける）。
   **M-step**: 完全データは他の潜在分布と同じく（パタン, 節点）である。潜在部分
   $Q^{\text{lat}}=\sum_q\bar n_q\log w_q(\mu,\sigma^2,\tilde{\boldsymbol\mu},\tilde{\boldsymbol\sigma}^2,\boldsymbol\lambda)$
   を既存のマスク付き・有界・単調な Newton（`_newton.py`、勾配とヘッセ行列は自動微分）で同時に最大化するので、EM は
   単調で、SQUAREM はそのまま動き、Oakes の恒等式（§4.8）と観測情報ヘッセ行列に新しいコードは要らない。mirt はクラスを
   追加の欠測データとして扱う（クラス比率を閉形式で $[10^{-4},1-10^{-4}]$ に切り詰め、クラスごとに平均・分散を更新）。
   両 EM の不動点は同じだが、クラスによる拡大は欠測情報を増やし収束が遅い。
   **初期値**: `means`・`variances`・`weights`（長さ $k$。既定は $(0,1.5,-1.5,3,-3,\dots)$、すべて 1、$1/k$）は
   任意のアフィン尺度で初期形状を与え、$\tilde\mu_c=(m_c-m_1)/\sqrt{v_1}$、$\tilde\sigma_c^2=v_c/v_1$、
   $\lambda_c=\log(\pi_c/\pi_1)$ で素のゲージへ写す。成分がすべて同一の点は停留点である（成分を分ける 1 次の効果は
   位置・尺度の変化で、標準化が取り除く。Davidian 曲線の $\boldsymbol\phi=\mathbf 0$ と同様）ため、既定値は互いに異なる。
   **ラベルスイッチングと退化解**: 尤度は成分の並べ替え（どの物理的成分が素の成分 1 になるかを含む）について不変で、
   局所最大が複数ありうる（McLachlan & Peel, 2000）。EM は決定的かつ単調なので推定中にラベルは入れ替わらないが、
   利用者は複数の初期形状からの推定を比べるべきである。推定後、`fit()` は、成分の重みが $10^{-3}$ 未満（位置と尺度が
   識別されず情報行列がほぼ特異）、成分が格子より細い（$\sigma_c$ が最小の節点間隔の半分未満で格子が分解できない）、
   成分の平均が格子の外、2 つの成分がほぼ一致（$|\mu_c-\mu_{c'}|<10^{-3}$ かつ $|\sigma_c^2-\sigma_{c'}^2|<10^{-3}$、
   潰れた混合）のいずれかで `HeywoodWarning` を出す。
   **表示・スコアリング・その他のメソッド**: `ParameterTable` は `item="__latent__"`、`model="Mixture"` の下に
   `mean`・`var`・`rmean_c`・`rvar_c`・`logit_c` を持つ（潜在分布パラメタへの事前分布は他の潜在分布と同様に
   `SpecificationError`）。`FitResult.latent` は標準化した成分 `pi_c`・`mean_c`・`var_c`（$c=1,\dots,k$）とその
   デルタ法 SE（上の写像の JAX 前進モード Jacobian）を加え、`latent_weights` は `None` のまま。`score()` は
   `"EAP"`（求積格子）と `"PV"`（501 点細密格子、各成分をそこで再正規化）で推定した混合を用い、`"ML"` と `"WLE"` は
   尤度のみ、`"MAP"` は混合の事前分布が多峰になりうるため `SpecificationError` とする（mirt 1.46.1 も混合モデルの MAP
   を拒否する）。`item_fit()` と `m2()` は検証されるまで `NormalMixture` を拒否し、`dif()` は多母集団の推定を要し、
   `link()` は既定で推定した混合の格子重みを使う。`_json.py` に `"NormalMixture"` を登録し、ペイロードの形は
   変わらないため `schema_version` は 3 のまま。
   **照合（V22）**: `validation/r/m5_mixture_reference.R` は標準化した離散化尤度を R で独立に書き直し、mirt の解を
   その厳密な最大値まで磨き（Richardson ヘッセ行列による SE と EAP も R で計算）、さらに組み込みの
   `mirt(dentype = "mixture-k")` を像の格子 $z_q=M+\sqrt V\theta_q$（非対称な `theta_lim`）で推定し直して、推定値と EAP を
   flexpyirt の尺度へ写す。2PL $k=2$（二峰）、GRM $k=2$（小さい成分）、GPCM $k=3$（格子 121 点。VALIDATION.md V22）。SE は R の
   Richardson ヘッセ行列と照合する。mirt 1.48.5 までの混合モデルでの `SE.type = "Oakes"` は観測情報になっていない
   （潜在分布パラメタの SE が数倍小さく、クラス所属を既知とした完全データの SE に近い）ためである。
8. **次元性診断（計画。2026-11-24 決定、未実装）**:
   **範囲**: 2 つの問いを分けて扱う。両方をまとめた多数決は意味を持たないためである。
   (A) *次元はいくつか*: 整数 $k$ を返す（平行分析、MAP、EKC、Hull、CD）。
   (B) *本質的一次元性（Stout, 1990）は認められるか*: 判定・$p$ 値・程度の指標を返す（DIMTEST、DETECT、推定済み
   モデルの局所依存統計量、$M_2$ / RMSEA、モデルベース平行分析、第 1/第 2 固有値比）。単独で信頼できる手法はない
   （Auerswald & Moshagen, 2019）ため、利用者向けの入口はアンサンブルにする。
   **範囲外**: (A) を推定につなげること。(A) は診断であり、探索的 MIRT（§41、2026-12-01 決定）は因子数を
   利用者から受け取る。学習済み予測器（Factor Forest; Goretzko & Bühner, 2020）は学習済みモデルを同梱し、数式から
   照合できないため採らない。カイザー基準は参考表示のみで集計に数えない。EGA（Golino & Epskamp, 2017）と
   バイファクター指標（ECV、$\omega_h$、PUC; Rodriguez, Reise & Haviland, 2016）は後回し。
   **EFA（2026-11-24 改訂）**: 当初は `factor_analyzer` を任意依存として呼ぶ計画だったが、その最新版（0.5.1、
   2024 年 2 月）は scikit-learn 1.8 以降で `fit()` が失敗する（削除された `force_all_finite` 引数を `check_array` に
   渡す）。そのため ULS と ML の EFA は SciPy だけで flexpyirt に実装し（§16.14）、同じ行列で EFAtools と
   `psych::fa` と照合する。`efa` extra は設けない。
   **段階**（前の段階の照合が通ってから次へ。ROADMAP M5）:
   D1 ポリコリック・テトラコリック相関（two-step、Olsson, 1979。ペアごとに `vmap`）と非正定値行列の平滑化。
   `psych::polychoric` と `lavaan::lavCor` と照合。
   D2 固有値、平行分析（Horn, 1965。ポリコリック、PCA と FA の固有値、Glorfeld, 1995 のパーセンタイル。
   Garrido, Abad & Ponsoda, 2013）、改訂 MAP（Velicer, Eaton & Fava, 2000）、EKC（Braeken & van Assen, 2017）。
   `psych::fa.parallel`、`psych::vss`、`EFAtools::EKC` と照合（決定的な部分は厳密に、シミュレーションの参照固有値は
   R の生成データを渡すか Monte Carlo 誤差の許容幅で）。
   D3 推定済み 1 次元モデルの局所依存: Q3（Yen, 1984）、Q3*（Christensen, Makransky & Horton, 2017）、
   LD-$X^2$（Chen & Thissen, 1997）、JSI（Edwards, Houts & Cai, 2018）を `mirt::residuals` と照合。モデルベース平行分析
   （Drasgow & Lissak, 1983）を `ltm::unidimTest` と照合。
   D4 DETECT の確認的・探索的版（Zhang & Stout, 1999; Zhang, 2007）と ASSI・$R$。`sirt::conf.detect` /
   `expl.detect` と照合。分割の探索は外側の層で行う。
   D5 EFA（§16.14）と Hull（Lorenzo-Seva, Timmerman & Kiers, 2011）を EFAtools の `EFA` / `HULL` と `psych::fa` と
   照合。比較データ法（Ruscio & Roche, 2012）を `EFAtools::CD` と照合。
   D6 ブートストラップでバイアス補正する DIMTEST（Stout, Froelich & Gao, 2001; Froelich & Habing, 2008）。CRAN に
   参照実装がないため、シミュレーション研究（1 次元データで名目水準どおりの第 1 種の誤り、2 次元データでの検出力）を
   VALIDATION.md に記録して受け入れる。
   **アンサンブル**（`dimensionality()`、D3 の後）: 各手法は共通の結果（問い A か B か、推奨 $k$ または判定、統計量、
   用いた閾値とその出典）を返す。要約には全手法を並べ、(A) の合意は $k$ の最頻値・中央値と一致数（同数は決めずに報告）、
   (B) は本質的一次元性を支持する手法の数とする。重みはシミュレーション研究の裏付けができるまで付けない。閾値
   （DETECT の 0.2 / 0.4 / 1、Q3* の 0.2、RMSEA）は引数にし、出典を docstring に書く。ポリコリック行列は 1 回だけ計算して
   共有し、シミュレーションは JAX の PRNG キーを使う。アンサンブル自体はシミュレーション研究（1 次元・2 次元・
   バイファクター構造のデータ）で確かめる。
9. **ポリコリック・テトラコリック相関（`polychoric()`、§16.8 の D1、V24。以下は JAX 版。NumPy 版は §16.18）**:
   `flexpyirt.polychoric(data, *, smooth=True, zero_cell_correction=0.5, tol=1e-10, max_iter=100)` を
   `correlation.py`（シェル）と `_polychoric.py`（jit カーネル）に置き、変更不可の `PolychoricResult` を返す。
   **データ**: 任意の数値符号でよい。各項目を観測された値の昇順で $0..K_j-1$ に符号化し直すので、観測されない符号は
   カテゴリにならない（psych・lavaan でも空のカテゴリは確率 0 のセルを足すだけなので結果は同じ）。観測されたカテゴリが
   1 つの項目、両方に回答した回答者がいないペア、その回答者の中で一方の項目が一定のペアは `SpecificationError`。
   **閾値**: $\hat\tau_{jk}=\Phi^{-1}(\hat P(Y_j\le k))$ を項目へのすべての観測された回答（利用可能なケース）から求め、
   その項目を含むすべてのペアで共有する（two-step）。ペアの分割表は両方に回答した回答者から作る。lavaan の
   `missing = "pairwise"`、psych の `global = TRUE` と同じ。psych は項目のカテゴリ数が異なると、ペアごとの閾値
   （`global = FALSE`）に切り替えるため、照合は欠測のないデータに限る。
   **2 変量正規分布**: Genz (2004) の `BVNU`。$r$ によらず 20 点の Gauss–Legendre 則を使い（6 点・12 点の則は安価な
   だけ）、$|r|\ge0.925$ では Drezner & Wesolowsky (1990) の展開を使う。分岐はすべて評価して `jnp.where` で選び、
   無限の端点は厳密に扱う（式の中では $\pm40$ で代用）。`custom_jvp` で解析的な微分
   $\partial_r\Phi_2=\phi_2$、$\partial_h\Phi_2=\phi(h)\Phi((k-rh)/\sqrt{1-r^2})$ を与えるので、Newton に使う 2 階微分も
   厳密である。Plackett の積分を適応求積で計算した値と絶対誤差 $10^{-14}$ で一致する。**ペアごと**: セル確率
   $\pi_{ab}=\Phi_2(\tau_a,\tau'_b)-\Phi_2(\tau_{a-1},\tau'_b)-\Phi_2(\tau_a,\tau'_{b-1})+\Phi_2(\tau_{a-1},\tau'_{b-1})$
   を $+\infty$ で $K_{\max}$ までパディングした格子で計算し（パディングのセルは度数も確率も 0）、
   $\ell=\sum n_{ab}\log\pi_{ab}$ を $z=\operatorname{atanh}\rho$ について Newton 法（凹でないときは勾配ステップ、
   ステップ半減、$|z|\le 8$）で最大化する。全ペアを `vmap` + `lax.while_loop` で処理する。初期値は符号の Pearson
   相関（クリップ）の atanh。射影勾配が `tol` $\times n$ 以下、またはステップが $10^{-14}$ 未満で収束とする。
   **境界**: $\ell$ が $|\rho|=1$ に向けて単調に増える場合（例: 空のセルがある 2 x 2 表）、$z$ での勾配は指数的に
   小さくなり、反復は早く止まる。そこで反復の後に、$\hat z$ の側の $\pm8$ での $\ell$ を $\ell(\hat z)$ と比べ、
   それ以上なら推定値を $\pm\tanh 8$ とし、`at_boundary` を立てて `HeywoodWarning` を出す。**空のセル**: lavaan の
   既定（`zero.add = c(0.5, 0)`、`zero.keep.margins = TRUE`）。空のセルがちょうど 1 つの 2 x 2 表で、空のセルを含む
   対角に $+c$、もう一方に $-c$ を加え、周辺は変えない。それより大きい表は補正しない。次元性の手法は内点の推定値を
   要するので、既定の $c=0.5$ は lavaan に合わせた。$c=0$ でそのままの最尤推定。**平滑化**: psych の `cor.smooth` と
   同じ（最小固有値がマシンイプシロン未満なら、$10^{-12}$ 未満の固有値を $10^{-10}$ にし、和を $p$ にそろえ、行列を
   組み直し、対角を 1 にそろえる）。`errors` に新設した `NotPositiveDefiniteWarning` を出す。$\hat\rho$ の標準誤差は
   返さない（照合しておらず、次元性の手法も使わない）。
   **照合（V24）**: `flexpyctt/validation/r/m5_polychoric_reference.R`（lavaan 0.7-3、psych 2.6.9）。シミュレーションの
   テトラコリック（8 項目）、2 因子で 2〜5 カテゴリの混在、その 10% MCAR（pairwise）、空のセルが 1 つの 2 x 2 表を
   含む極端な 2 値項目、LSAT7、Science。lavaan と $3.1\times10^{-8}$ 以内（その `nlminb` の許容誤差。flexpyirt の
   ペアごとの勾配は $10^{-7}n$ まで 0）、閾値は $10^{-12}$ 以内、psych とは補正したペアを除く欠測のないデータで
   $2\times10^{-5}$ 以内（その `optimize()` の許容誤差）、`cor.smooth` とは $10^{-12}$ 以内で一致する。
10. **平行分析・MAP・EKC（`parallel_analysis()`、`velicer_map()`、`empirical_kaiser()`、§16.8 の D2、V25）**: 2026-11-27 に flexpyctt が自分のリポジトリを持ったとき（§16.24）、flexpyctt の設計文書
    （[DESIGN.ja.md §3](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.ja.md)）に移した。

11. **局所依存とモデルに基づく平行分析（`FitResult.local_dependence()`、`model_parallel_analysis()`、§16.8 の D3、
    V26）**: どちらも単一群・1 次元・`Normal` 潜在分布のモデルを要する（`FitResult._require_unidimensional_normal`）。
    `FitResult._traces(prob, nodes)` は `CompiledProblem.nodes` を差し替えて（カーネルが読むのはノードだけ）任意の
    点で全項目のカテゴリ確率を計算するので、推定した格子・EAP スコア・シミュレーションの $\theta$ に同じコードを使う。
    **Q3**: `score()` の EAP $\hat\theta$ による残差 $x_{ij}-\sum_k kP_{jk}(\hat\theta_i)$（欠測可）の、ペアごとの完全な
    ケースでの Pearson 相関（mirt のペアごとの `na.omit` と同じ）。**Q3\***: Q3 から非対角の Q3 の平均を引いたもの
    （Christensen, Makransky & Horton, 2017）。したがって `max_q3_star` は彼らの $Q3_{\max}-\overline{Q3}$。
    **LD**（Chen & Thissen, 1997、mirt の `residuals(type = "LD")` と同じ）: ペアごとに、両方に回答した回答者の
    $K_i\times K_j$ の観測表、推定した格子の重みによる期待表 $n_{ij}\sum_q P_{ia}P_{jb}w_q$（mirt の 61 点格子での
    正規化した正規密度と同じ）、$X^2$、$G^2$（$O>0$ のセル）、$\chi^2_{(K_i-1)(K_j-1)}$ による $p$、Goodman–Kruskal の
    $\gamma$ による $V=\operatorname{sign}(\gamma_O-\gamma_E)\sqrt{X^2/(n\min(K_i-1,K_j-1))}$（同点なら符号 $+$、$\gamma$ が
    定義できなければ $V$ は NaN）。**モデルに基づく平行分析**（Drasgow & Lissak, 1983）: 統計量は観測された平滑化済み
    ポリコリック行列の第 2 固有値。`_simulate_responses` は $\theta\sim N(\hat\mu,\hat\sigma^2)$ を引き、累積カテゴリ
    確率に対して一様乱数を逆変換して回答を作り、データの欠測をそのまま写す。$B$ 回の反復を `polychoric()` に通し
    （警告は抑え、使えない反復は `FlexpyirtWarning` を出して飛ばす）、$p=(1+\#\{T_b\ge T\})/(B+1)$。
    `eigen_type="max"`（既定）は ltm の `unidimTest` と同じく対角全体を非対角の最大の相関にする。`"smc"` と `"pca"` は
    §16.10 を使う。ltm は推定済みオブジェクトを渡すと $\theta$ を $N(\mathrm{EAP}_i,\mathrm{SE}_i^2)$ から引く。
    flexpyirt は推定した潜在分布（参照となる生成モデル）を使う。ltm もパラメタを渡したときはそうする。
    パラメタは同じデータから推定するので、モデルが正しいとき $p$ 値は保守的になる（シミュレーションの 2PL の
    データ 30 個、$B=50$ で $p$ の平均 0.66、0.05 未満は 30 個中 1 個）。docstring とガイドにそう書く。
    **JSI**（Edwards, Houts & Cai, 2018）: 下の 17 項。
    **照合（V26）**: `validation/r/m5_local_dependence_reference.R`（mirt 1.46.1、ltm 1.2.0）。LSAT7 の 2PL、Science
    の GRM、局所依存のペアを 1 つと 5% MCAR を含むシミュレーションの 2PL。flexpyirt はモデルを推定し直し
    （対数尤度は相対 $10^{-9}$ で一致）、`residuals()` と $10^{-5}$（相対、$X^2$、$G^2$）、$10^{-6}$（$V$、Q3。実測
    $4\times10^{-8}$ 以下）で一致する。LSAT7 に mirt の推定値（`thetas = cbind(d, a1)`、$B=4000$）で ltm の
    `unidimTest` を実行し、観測固有値は $2\times10^{-4}$（polycor の `optimise()` の許容誤差。実測 $2.4\times10^{-5}$）、
    シミュレーションの第 2 固有値の平均は $|z|\le4.5$（2 つのキーで 2000 反復なら実測 $|z|<1$）、その
    95 パーセンタイルは 0.02 で一致する。
    **単一群・1 次元・正規分布以外への拡張（M7、issue #81、V26）**: `local_dependence()` は `group=` を受け取り
    （`item_fit()` と同じ）、推定したモデルのコンパイル済み問題の上で計算する。これで潜在分布と格子の種類に
    よらず同じコードになる。重みは `_latent_log_weights`（`(G, Q)`。EH のモデルではその重み）、カテゴリ確率は
    `_item_log_probs`（`(G, J_f, Q, K)`）、EAP は各受験者の群を事前分布にした `_core.eap`。(a) **多母集団**:
    すべての統計量を群ごとに、その群の受験者・項目パラメタ・潜在分布の重みで計算する。mirt の `residuals()` が
    `multipleGroup` の結果に対してすること（群ごとの単一群オブジェクトで繰り返す）と同じ。`pairs` の先頭に
    `group` 列が付き、`q3` の行インデックスは `(group, item)`、`q3_mean` は群をインデックスにした Series、
    Q3\* はその群の平均を引き、`max_q3_star` は全群での最大。`data` に受験者がいない群は飛ばす。表は、ある群で
    観測されないカテゴリがあっても常に $K_i\times K_j$（mirt の `table()` はそのカテゴリを落とし、そこで失敗する）。
    (b) **`EmpiricalHistogram`、`DavidianCurve`、`NormalMixture`**: $E_{ab}$ は推定した格子の重みを、Q3 は
    推定した分布のもとでの EAP を使う。mirt の `dentype = "EH"` / `"Davidian-k"` の既定は違い、どちらにも
    $N(0,1)$ の事前分布を使う。推定した密度を使うのは `residuals(type = "LD", use_dentype_estimate = TRUE)` と、
    Q3 では `Theta = fscores(m, use_dentype_estimate = TRUE)` を渡したとき（mirt 1.48 の `type = "Q3",
    use_dentype_estimate = TRUE` は残差をスコアではなく格子点で評価してしまい、使えない）。正規の事前分布は
    推定したモデルと矛盾するので、flexpyirt は推定した密度を使う。一致する mirt の呼び出しは docstring に書く。
    (c) **確認的な 2〜3 次元モデル**: 直積格子と推定した多変量正規の重みで $E_{ab}=n\sum_qP_{ia}
    (\boldsymbol\theta_q)P_{jb}(\boldsymbol\theta_q)w_q$、ベクトルの EAP で
    $d_{ij}=x_{ij}-E(X_j\mid\hat{\boldsymbol\theta}_i)$。`_traces` はカーネルを `(N, D)` の点で評価する。EAP は
    推定に使った格子で計算する。mirt の `fscores()` は推定の格子によらず独自の既定（1 / 2 / 3 因子で各次元
    121 / 61 / 31 点）を使うので、格子が同じなら両者は一致する。$df$ はどの場合も $(K_i-1)(K_j-1)$ のまま（mirt と同じ）で、
    推定したパラメタを考慮しない。統計量は診断用（Chen & Thissen, 1997）。**拡張しないもの**: bifactor /
    two-tier モデル（bifactor の PR の後）、`jsi()`、`model_parallel_analysis()`、`dimensionality(fit=...)`。
    これらは `_require_unidimensional_normal` のまま。mirt の JSI は 1 因子が必要で、Davidian 曲線の SE がなく
    （`"No standard error method currently supported"`）、混合分布に対応せず、`multipleGroup` では傾きを多母集団の
    結果から取りながら各群を単独の $N(0,1)$ の単一群モデルとして推定し直す（推定したモデルの再推定ではない）。
    拡張を照合できる参照値がない。**照合（V26、M7）**: `validation/r/m7_local_dependence_reference.R`
    （mirt 1.48）、9 ケース（1 因子と 2 因子の 2 群、EH、Davidian、混合分布、2 因子と 3 因子）。mirt の推定値を、
    すべてのパラメタを固定した `FitResult` に入れて比べる。$X^2$ / $G^2$ は相対 $10^{-7}$（実測
    $8\times10^{-9}$ 以下）、$V$ / Q3 は $10^{-8}$（実測 $3\times10^{-15}$ 以下）。詳細と mirt の既定との違いは
    VALIDATION.md。
12. **`dimensionality()` のアンサンブル（§16.8）**: 1 つのポリコリック行列（`fit` があれば、まずデータを推定した
    項目にそろえる）から問い (A) の `parallel_analysis()`（既定値）、`velicer_map()`（4 乗）、`empirical_kaiser()` を
    計算する。キーはシミュレーションを使う手法ごとに分割する。問い (B) は `fit` があるときだけで、
    `model_parallel_analysis()`（$p\ge\alpha=0.05$）、最大の Q3\* $<0.2$、`m2()` の RMSEA $\le0.05$
    （Maydeu-Olivares & Joe, 2014）。`m2()` の `SpecificationError`（欠測など）は隠さず、使えない行
    （`supports_unidimensionality=None`）として示す。合意 (A) は最頻値（同数ならすべて）、中央値、一致数、(B) は使えた
    手法のうち支持する数。重みは付けず、2 つの問いはまとめない（§16.8）。閾値は引数にし、出典を docstring に書く。
    Q3\* の 0.2 は目安であると明記する。`DimensionalityResult.summary()` はすべての手法とその詳細、2 つの合意を
    表示する。モジュールと関数が同じ名前 `dimensionality` を持つ（`fit` と同じ）ので、`flexpyirt.dimensionality` は
    関数を指す。テストではモジュールを `importlib.import_module` で取得する。`tests/test_m5_ensemble.py` で、各行を
    個々の関数と同じキーで計算し直して確かめる。
13. **DETECT（`detect()`、`exploratory_detect()`、§16.8 の D4、V27）**: 2026-11-27 に flexpyctt が自分のリポジトリを持ったとき（§16.24）、flexpyctt の設計文書
    （[DESIGN.ja.md §4](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.ja.md)）に移した。

14. **EFA と Hull 法（`efa()`、`hull()`、§16.8 の D5、V28）**: 2026-11-27 に flexpyctt が自分のリポジトリを持ったとき（§16.24）、flexpyctt の設計文書
    （[DESIGN.ja.md §5](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.ja.md)）に移した。

15. **比較データ法（`comparison_data()`、§16.8 の D5b、V29。現在は flexpyctt にあり、`key` の代わりに `rng` を
    取る。§16.18）**: 2026-11-27 に flexpyctt が自分のリポジトリを持ったとき（§16.24）、flexpyctt の設計文書
    （[DESIGN.ja.md §6](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.ja.md)）に移した。

16. **DIMTEST（`dimtest()`、§16.8 の D6、V30）**: 2026-11-27 に flexpyctt が自分のリポジトリを持ったとき（§16.24）、flexpyctt の設計文書
    （[DESIGN.ja.md §7](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.ja.md)）に移した。

17. **ジャックナイフ傾き指標（`FitResult.jsi()`、V31）**: `_jsi.py`。**定義**（Edwards, Houts & Cai, 2018。mirt の
    `residuals(type = "JSI")` と同じ）: ジャックナイフは回答者ではなく項目について行う（11 項の以前の版は「部分群」と
    書いていたので直した）。各項目 $j$ について項目 $j$ を除いてモデルを推定し直し、他のすべての項目 $i$ について
    $\mathrm{JSI}_{ji}=(\hat a_i-\hat a_i^{(-j)})/\mathrm{SE}(\hat a_i^{(-j)})$ を求める。SE は推定し直したモデルの
    もの。行列は対称でなく、mirt の `fold = TRUE` は転置を足す（`pairs` の `folded` 列）。mirt はカットオフを示さず、
    flexpyirt も示さない。docstring では、他より目立つ値を探すよう書く。**項目を除く = マスク**: 項目 $j$ の反応を
    欠測にする（`y[:, j] = -1`、one-hot の行がすべて 0）。項目 $j$ は $\ell$ から抜け、配列の shape は変わらない。
    除く項目の番号は trace される引数なので、1 回の jit コンパイルですべての $j$ をまかなえる（§5）。残すパラメタは、
    他のいずれかの行（他の項目と潜在分布）が使う自由パラメタ id なので、項目間の等値制約と事前分布はそのまま
    引き継がれる。項目 $j$ だけの id は推定値のまま置いて無視する。自由な傾きを持たない項目（Rasch、PCM、固定した
    傾き）の列は NaN。単一群・1 次元・`Normal` のモデルのみ（mirt も 1 因子を要求する）。項目は 3 つ以上。
    **方法**（どれも全項目モデルの推定値 $\hat\eta$ から始める）: `"refit"`（既定）は、残す id について
    $\ell_{(-j)}+\log\pi$ を Newton–Raphson で最大化する。ステップ半減を入れ、情報行列が正定値でなければリッジを
    足す。最大のステップが `tol`（$10^{-8}$）未満になれば止め、`max_iter` を超えたら `ConvergenceWarning`。SE は最後に
    評価した観測情報（`information_hessian`。どの点でも Oakes のものと等しい）から求める。ウォームスタートの Newton 法は
    5 ステップ程度で収束する（EM なら数十回）。`"newton"` は同じ反復を `newton_steps` 回だけ行い、SE は最後に評価した
    情報行列（1 ステップなら出発点）から求める。`"one_step"`（オーナーが示した Julia の案）は、全項目モデルの $V$
    （`FitResult.vcov`）を使って $\hat\eta^{(-j)}\approx\hat\eta+V\nabla\ell_{(-j)}(\hat\eta)$ とし、分母にも
    全項目モデルの SE を使う。$J$ 個の勾配は 1 回の `vmap` で求まるので、計算量は E ステップ $J$ 回分ほど。EM 1 ステップ
    は採らない。欠測情報の割合を $f$ とすると、1 ステップでは本来の変化の $1-f$ しか動かない（予備実験で JSI が 3 割ほど
    縮んだ）。**近似の精度**（推定し直した値との差の絶対値の最大。局所依存のペアを 1 組含む 2PL / GRM）:

    | データ | $J$ | refit | `"newton"` 1 ステップ | 2 ステップ | `"one_step"` |
    |---|---|---|---|---|---|
    | 2PL、$N=1000$ | 15 | 0.7 秒 | 0.012（0.20 秒） | 0.010 | 0.021（0.02 秒） |
    | 2PL、$N=2000$ | 30 | 4.6 秒 | 0.002（1.2 秒） | <0.001 | 0.002（0.06 秒） |
    | 2PL、$N=3000$ | 60 | 45 秒 | 0.001（15 秒） | <0.001 | <0.001（0.2 秒） |
    | GRM(4)、$N=2000$ | 30 | 17 秒 | 0.002（5.1 秒） | <0.001 | 0.002（0.06 秒） |
    | LSAT7 の 2PL | 5 | | 2.0 | 0.88 | 1.3 |
    | Science の GRM | 4 | | 2.7 | 2.9 | 2.5 |
    | GPCM(4)、$N=800$ | 8 | | 0.11 | 0.45 | 0.39 |

    項目が少ないと 1 つ除くことは小さな摂動でなく、Taylor 近似は外れる（Newton 法の 2 次収束の段階に入る前は、2 ステップ
    のほうが 1 ステップより悪いこともある）。15 項目以上なら `"one_step"` は推定し直した値と 0.02 以内で、計算時間は
    数百分の一。10 項目未満（`_JSI_APPROXIMATION_MIN_ITEMS`）では近似は警告を出し、refit を勧める。
    **照合（V31）**: `validation/r/m5_jsi_reference.R`（mirt 1.46.1。推定もその中の推定し直しも TOL $=10^{-10}$）。
    LSAT7 の 2PL、Science の GRM、局所依存のペア 2 組と 5% の MCAR を含むシミュレーションの 2PL、局所依存のペア 1 組を
    含むシミュレーションの GPCM。推定し直した値は $10^{-5}$ で一致する（観測値 $\le1.2\times10^{-7}$）。テストでは
    ほかに、推定し直した値を項目を除いたデータへの `fit()` と、近似を 15 項目のデータで推定し直した値と（`"newton"`
    1 ステップ 0.03、2 ステップ 0.02、`"one_step"` 0.05）、vmap した勾配を 1 つずつの勾配と比べる。
    **適用範囲（2026-11-26 決定、#81）**: JSI は単一群・1 次元のモデル（項目ごとに傾きが 1 つ）についてのみ定義されている
    （Edwards, Houts & Cai, 2018）。多次元・多母集団への拡張（双因子・two-tier モデルを含む）や正規分布以外の潜在分布での
    使い方は研究されておらず、参照となる実装もない（mirt の `type = "JSI"` は 1 因子が必要。11 項と §17.3 も参照）ので、
    実装しない。`jsi()` は多母集団・多次元・`Normal` 以外の潜在分布のモデルで、理由を示す `SpecificationError` を出す。
18. **パッケージの分割: `flexpyctt` と `flexpyequate`（2026-11-25 決定、issue #87）**: 推定済みの IRT モデルを使わない道具を、JAX に依存
    しない別の配布物としてこのリポジトリから公開する。flexpyirt は BA-EM による推定と、その結果を使う道具に絞る。

    > **一部を置き換えた（2026-11-27、§16.24）。** 2 つのパッケージは、いまは自分のリポジトリとバージョンを持つ。
    > 配置、単一のバージョン、ツールの設定、ドキュメントサイト、テストと参照値の場所についての段落は、それより前の
    > 状態の記述である。それ以外はいまも成り立つ。

    | 配布物 | 範囲 | 依存 |
    |---|---|---|
    | `flexpyirt` | 推定。`FitResult` を使う道具（`local_dependence()`、`jsi()`、`model_parallel_analysis()`、`link()`、IRT の等化）。`dimensionality()` のレポート | JAX、`flexpyctt` |
    | `flexpyctt` | モデルを使わない項目・テスト分析: `polychoric()`、`parallel_analysis()`、`velicer_map()`、`empirical_kaiser()`、`efa()`、`hull()`、`comparison_data()`、`detect()`、`exploratory_detect()`、`dimtest()`。観測得点による DIF（`mantel_haenszel()`、`mantel()`、`generalized_mantel_haenszel()`、`logistic_dif()`、§16.20）。古典的項目分析（`score_responses()`、`item_analysis()`、`coefficient_alpha()`、`coefficient_omega()`、`distractor_analysis()`、§16.21） | NumPy、SciPy、pandas |
    | `flexpyequate` | 得点分布の等化のみ: 平均等化、線形等化、等パーセンタイル等化、アンカーテストを使う方法、対数線形モデルによる事前平滑化、カーネル等化（設計文書は別にある: `packages/flexpyequate/docs/DESIGN.ja.md`） | NumPy、SciPy、pandas |

    **配置**: uv ワークスペース。flexpyirt はリポジトリのルートに置いたままにする（`pyproject.toml`、`src/flexpyirt/`、
    `tests/`）。issue の `packages/flexpyirt/` への移動は見送る（ディレクトリを動かすと、開いているすべてのブランチと
    衝突するため）。メンバーは `packages/*`。`packages/flexpyctt/` は自分の `pyproject.toml`、`README.md`（PyPI の
    ページ。リンクは絶対 URL）、`LICENSE`、`src/flexpyctt/`、`tests/`（`tests/reference/` を含む）、`validation/` を持つ。
    flexpyirt は flexpyctt に依存する（`[tool.uv.sources] flexpyctt = { workspace = true }`）ので、
    `pip install flexpyirt` だけでこの 2 つの道具はすべて入る。`packages/flexpyequate/` も同じ構成である
    （`docs/DESIGN.md` が加わる。R スクリプトはルートの `validation/r/equate_*.R`）。**flexpyequate は独立している**:
    JAX も flexpyirt も flexpyctt も import せず、その 2 つも flexpyequate に依存せず、再公開もしない
    （`pip install flexpyirt` では入らない）。ルートでは `dev` の依存グループにだけ入れてあり、`uv sync` でテスト用に
    インストールされる。flexpyirt の sdist には含めない。項目パラメータを使う等化は flexpyirt に残す。
    **バージョンは 1 つ**: 3 つとも同じタグ `vX.Y.Z` を hatch-vcs で
    読む（メンバー側は `raw-options.root = "../.."`）。リリースのワークフローは `uv build --package` でそれぞれをビルド
    し、flexpyctt を flexpyirt より先に公開する。flexpyequate は自分の PyPI のジョブを持ち、どちらも待たない。flexpyirt は flexpyctt の非公開ヘルパーをいくつか使う（後述）ので、
    2 つは同じバージョンで使う前提。依存にはまだバージョンの範囲を付けていない（未決: ビルドフックで
    `flexpyctt==<同じバージョン>` に固定する）。

    **flexpyctt は JAX を import しない**。64 ビットの設定も要らない（NumPy は float64）。CI のジョブが flexpyctt
    だけをインストールし、`jax` が無いことを確かめたうえでテストを実行する。別のジョブが flexpyequate について同じことを
    行う（`jax`、`flexpyirt`、`flexpyctt` が無いことを確かめる）。
    **ツールの設定**: flexpyirt と flexpyctt の ruff と mypy は、ルートの `pyproject.toml` で設定する。flexpyequate は
    同じ規則の `[tool.ruff]` と `[tool.mypy]` を自分で持つ（ruff はルートから実行してもそのディレクトリにはその設定を
    使う。mypy は `packages/flexpyequate/` で実行する）。flexpyequate のテストはルートと同じ `tests` という名前の
    パッケージで、同じ名前のパッケージ 2 つを 1 回の mypy では扱えないためである。**ドキュメントサイト**: flexpyctt の
    道具はユーザーガイドと API リファレンスで説明する（flexpyirt が再公開している）。flexpyequate は 1 ページ
    （`docs/equating.md`）で、`scripts/mkdocs_hooks.py` がそこにパッケージの README（PyPI のページ）を入れる。文章は
    1 か所にしかない。

    **ポリコリック相関の 2 つの実装。** `flexpyctt.polychoric()` は §16.9 の推定量を NumPy / SciPy で実装した
    ものである（定義、オプション、既定値、警告、`PolychoricResult` は同じ）。アルゴリズムは flexpyctt の設計文書
    （[DESIGN.ja.md §2](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.ja.md)）に書いてある。

    `flexpyirt.polychoric()` は JAX 版のまま（`_polychoric.py`、`correlation.py`）公開し、動作は変えない。返す
    `PolychoricResult` は同じクラス（flexpyctt で定義）なので、どちらの結果も `velicer_map()`、`efa()` などに渡せる。
    移した道具はすべて NumPy 版を使い、`model_parallel_analysis()` と `dimensionality()` も NumPy 版を使う。
    **照合**: NumPy 版は V24 を同じ許容誤差で通る（lavaan $10^{-6}$、閾値 $10^{-12}$、psych $10^{-3}$）。$\Phi_2$ は
    Plackett の積分と $10^{-14}$ で一致する。flexpyirt のテストで、V24 のすべてのケースについて 2 つの版が $10^{-9}$ で
    一致し、フラグが等しいことを確かめる。

    **乱数。** flexpyctt の関数は、JAX 版が `key` を取っていたところで `rng`（`numpy.random.Generator` または整数の
    シード）を取る。`key` が必須だった関数では `rng` も必須。乱数列は JAX のものと異なるので、参照データを使う結果は
    モンテカルロ誤差の範囲で変わる。決定的な参照値（V24、V25、V27–V29）は変わらない。flexpyirt に残る関数は `key` の
    まま: `model_parallel_analysis()` はそれでシミュレーションし、`dimensionality()` はこれまでどおり 6 つのキーに
    分けてから、flexpyctt の呼び出しごとに生成器に変える（`dimensionality._rng_from_key`: キーのデータをシードにした
    `numpy.random.default_rng`）。

    **エラーと警告。** flexpyctt は `FlexpycttError`、`SpecificationError`、`FlexpycttWarning`、
    `ConvergenceWarning`、`HeywoodWarning`、`NotPositiveDefiniteWarning` を定義する（`flexpyctt.errors`）。
    `flexpyirt.errors` は同じクラスオブジェクトを再公開し、`FlexpyirtError` / `FlexpyirtWarning` は flexpyctt の基底
    クラスの別名とする。これで `except flexpyirt.errors.SpecificationError`（または `FlexpyirtError`）は flexpyctt の
    関数が送出したものも捕まえる。`IdentificationError` と `PrecisionError` は flexpyirt に残す。

    **再公開（決定: する）。** `flexpyirt` は移した関数と結果クラスをすべて再公開する
    （`flexpyirt.parallel_analysis is flexpyctt.parallel_analysis`）。`develop` に対して書いたコードの import は
    そのまま動き、API の変更は `key=` → `rng=` だけ。例外は `polychoric` で、`flexpyirt.polychoric` は JAX 版。
    ドキュメントでは、移した道具を flexpyctt のものとして説明する。

    **置き場所。** `flexpyctt.correlation`（`polychoric`、`PolychoricResult`、`smooth_correlation`）、
    `flexpyctt._polychoric`（カーネル）、`flexpyctt.dimensionality`（9 つの関数と結果クラス）、`flexpyctt._efa`、
    `_detect`、`_dimtest`、`_comparison_data`（そのまま移動）。`flexpyirt.dimensionality` には `dimensionality()`、
    `model_parallel_analysis()`、`LocalDependenceResult`、`JSIResult`、`ModelParallelAnalysisResult`、
    `DimensionalityResult` が残り、flexpyctt の非公開ヘルパー `_coerce_ordinal`、`_observed_correlation`、
    `_eigenvalues`、`_descending_eigenvalues` を import する。**テストと参照値**: 移した道具のテストと `v24`、`v25`、
    `v27`、`v28`、`v29` は `packages/flexpyctt/tests/`（JAX なし）、それらの R スクリプトと DIMTEST のシミュレーションは
    `packages/flexpyctt/validation/` に置く。flexpyirt のテストには、JAX 版ポリコリックのテスト（`v24` は flexpyctt の
    ディレクトリから読む）、2 つの版の一致テスト、V26、アンサンブルのテストが残る。

19. **確認的多次元モデルの $M_2$ / $M_2^*$ と S-X2（M6、#77、V39）**:
    `FitResult.m2()`（§16.3）と `FitResult.item_fit()`（§15.40）は、`Model.with_factors()` で宣言した単一母集団のモデル
    （$D\in\{2,3\}$、直積格子、§15.29–§15.30）を受け付ける。どちらの統計量も、項目カテゴリ確率の積を潜在分布で積分した
    ものなので、定義は $D$ に依存しない。ノードの添字 $q$ は推定時の直積格子の $Q=n^D$ 個のノード $\boldsymbol\theta_q$ を
    動き、重みは推定時と同じ正規化した多変量正規の重み
    $w_q(\boldsymbol\rho)=\phi_D(\boldsymbol\theta_q;\mathbf 0,\mathbf R)/\sum_{q'}\phi_D(\boldsymbol\theta_{q'};\mathbf 0,\mathbf R)$
    （§15.30）、$P_{jk}(\boldsymbol\theta)$ は同じ項目カーネル（線形予測子に $\boldsymbol a_j^\top\boldsymbol\theta$。負荷しない
    因子の識別力は 0 に固定）から得る。
    **$M_2^*$。** $m_{1,jq}=\sum_k kP_{jk}(\boldsymbol\theta_q)$、$m_{2,jq}=\sum_k k^2P_{jk}(\boldsymbol\theta_q)$ として
    $$\pi_j=\sum_q m_{1,jq}w_q,\qquad \pi_{ij}=\sum_q m_{1,iq}m_{1,jq}w_q\quad(i<j)$$
    であり、$\Xi_2$ は §16.3 と同じ和から作る（局所独立はベクトル $\boldsymbol\theta$ 全体を与えたもとで成り立つので、
    2 つの項目が同じ因子に負荷するかどうかによらず、$i\ne j$ で $E[y_iy_j\mid\boldsymbol\theta]=m_{1,i}m_{1,j}$）。
    ヤコビアン $\Delta_2=\partial\pi_2/\partial\eta^\top$ には、項目の列
    $$\frac{\partial\pi_j}{\partial\xi_j}=\sum_q\frac{\partial m_{1,jq}}{\partial\xi_j}w_q,\qquad
      \frac{\partial\pi_{ij}}{\partial\xi_i}=\sum_q\frac{\partial m_{1,iq}}{\partial\xi_i}m_{1,jq}w_q$$
    に加えて、自由な因子間相関 $\rho_{ab}$（$a<b$）ごとに 1 列がある:
    $$\frac{\partial\pi_{ij}}{\partial\rho_{ab}}=\sum_q m_{1,iq}m_{1,jq}\frac{\partial w_q}{\partial\rho_{ab}},\qquad
      \frac{\partial w_q}{\partial\rho_{ab}}=w_q\Big(g_{ab,q}-\sum_{q'}w_{q'}g_{ab,q'}\Big),\qquad
      g_{ab,q}=\big[\mathbf R^{-1}\boldsymbol\theta_q\boldsymbol\theta_q^\top\mathbf R^{-1}-\mathbf R^{-1}\big]_{ab}$$
    （$\pi_j$ も同様）。コードでは、すべての列を周辺モーメントの $\eta$ についての `jax.jacfwd` 1 回で得る（潜在分布の
    パラメタは `_latent_log_weights` を通じて入る）ので、パラメタの種類ごとの式は書かない。上の式は、R の参照値が独立に
    計算し直しているものである。$df=J+\binom J2-q$ で、$q$ = `n_params` は自由な相関を含む。RMSEA とその区間、SRMSR、
    （2 値モデルの）独立モデルに対する TLI / CFI は変わらない（帰無モデルに潜在構造はない）。**mirt との違い**: 自由な
    平均・分散の場合（§16.3）と同じく、mirt の `M2()` は $\Delta_2$ を作るときに `GroupPars` の推定フラグを `FALSE` に
    するので、自由な相関は $df$ では引かれるのに $\Delta_2$ に列を持たない。flexpyirt はすべての自由パラメタを $\Delta_2$
    に入れる（Maydeu-Olivares & Joe, 2005, 2006）ため、自由な相関のあるモデルでは $M_2$ が mirt よりわずかに小さい
    （V39 では相対 $3\times10^{-7}$ 〜 $7\times10^{-4}$）。非公開の `_latent_in_delta=False` で mirt 1.48.5 までの値を再現できる。mirt 1.49 はこの列を含み、既定の値と一致する。
    **周辺モーメントからの識別**はこれまでどおり調べる（$\Delta_2$ の階数、$df>0$）。たとえば、小さいテストでは
    3 カテゴリの GRM 項目の自由パラメタ数がその項目を含む行数を超えることがあり、1 項目だけで測る因子は識別されない。
    **S-X2。** 合計得点は mirt と同じく全項目の合計（因子ごとではない）。Lord–Wingersky 漸化式を直積格子のすべての
    ノードで回し、
    $$L_j(s\mid\boldsymbol\theta_q)=\sum_{k=0}^{K_j-1}L_{j-1}(s-k\mid\boldsymbol\theta_q)P_{jk}(\boldsymbol\theta_q),$$
    期待割合はすべての因子について積分する:
    $$E_j[s,k]=\frac{\sum_qP_{jk}(\boldsymbol\theta_q)L_{-j}(s-k\mid\boldsymbol\theta_q)w_q}{\sum_qL(s\mid\boldsymbol\theta_q)w_q}.$$
    `_itemfit.lord_wingersky` と `s_x2_expected_tables` は `(Q, K_j)` の配列のリストと重みベクトルを受け取り、ノードの
    座標は見ないので、平らにした格子でそのまま使う（計算量は $O(J^2SQ)$、$Q=15^3$・9 項目で約 1 秒）。セルの併合
    （`mirt:::collapseCells`）と $df_j$ = 残ったセル数 − 行数 − 項目 $j$ の自由パラメタ数 − 潜在分布の自由パラメタ数
    （自由な相関。交差負荷のある項目は自由な識別力が 1 つ多い）は §15.40 と同じ。mirt の
    `itemfit(fit_stats = "S_X2")` は `thetaComb(seq(-6, 6, length.out = quadpts), nfact)` の上で `mirt_dmvnorm` の重みを
    使って同じ計算をする。既定の `quadpts`（`select_quadpts(nfact)`: 2 因子で 31、3 因子で 15）と範囲は `mirt()` と
    `Quadrature.default()` の既定と同じだが、mirt の `itemfit()` と `M2()` は推定時の格子を読まないので、別の
    `quadpts` や `theta_lim` で推定したときは R 側で改めて渡す必要がある（flexpyirt は常に推定時の格子を使う）。
    **未対応**（いずれも `SpecificationError`）: 双因子モデルと two-tier モデル（次元縮約した E-step には同時格子がなく、
    §17 のブロック構造に沿った計算が必要）、S-X2 については多母集団の多次元モデル（未照合。$M_2$ は §16.23 で対応）。
    1 次元の結果はビット単位で変わらない（$D=1$ の同じコードパス）。
    **照合（V39）**: V14 の 4 モデルで mirt 1.48 と照合した。VALIDATION.md を参照。
20. **flexpyctt の観測得点による DIF（`mantel_haenszel()`、`mantel()`、
    `generalized_mantel_haenszel()`、`logistic_dif()`、`DIFResult`。issue #102、V47）**: 2026-11-27 に flexpyctt が自分のリポジトリを持ったとき（§16.24）、flexpyctt の設計文書
    （[DESIGN.ja.md §8](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.ja.md)）に移した。

21. **古典的項目分析（flexpyctt、#101、V46）**: 2026-11-27 に flexpyctt が自分のリポジトリを持ったとき（§16.24）、flexpyctt の設計文書
    （[DESIGN.ja.md §9](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.ja.md)）に移した。

22. **DIF の分析手順: アンカーの純化つきスクリーニング、Wald 検定、効果量（#104、V49）**: Result 層での推定後の
    処理（`dif.py`、`_dif.py`）。`jit` で動くのは推定し直しだけ。範囲: 1 次元の多母集団モデル（2 群以上、全項目モデル、
    全潜在分布）、MLE のみ（事前分布なし）、標本ウェイトなし、仕様に項目間の等値制約がないこと。検定はすべて全群に
    わたる総括検定。
    - **Wald 検定（`FitResult.dif(..., test="wald")`）**: 検定する項目ごとに、推定値の自由パラメタ
      $\boldsymbol\eta$ と `vcov` の $\mathbf V$ を使い、パラメタ $p$ の群間で異なる $m_p$ 個の `free_id`
      $u_k$ の対比 $\eta_{p,u_1}-\eta_{p,u_k}$（$k=2..m_p$）計 $r=\sum_p(m_p-1)$ 行で $\mathbf L$ を作り、
      $W=(\mathbf L\boldsymbol\eta)^\top(\mathbf L\mathbf V\mathbf L^\top)^{-1}
      (\mathbf L\boldsymbol\eta)\sim\chi^2_r$（Wald, 1943; Lord, 1980）。mirt の `DIF(Wald = TRUE)` に相当。
      推定し直さない。推定時に `se=` が必要。`scheme="add"` のみ（パラメタが群間で自由でなければならない）。
      対比は flexpyirt の自然なパラメタ上でとるので、3PL/4PL の `g`/`u`（mirt はロジット尺度で検定する）では mirt と
      値が違う。2PL・GRM・GPCM・Rasch・名義反応のパラメタは mirt と同じ。列は `item`、`x2`（統計量 $W$）、`df`、
      `p`、`adj_p`。
    - **`dif_screen(spec, data, *, group, items, anchor_items, strategy, test, params,
      p_adjust="BH", alpha=0.05, max_iter=10, method, quadrature, se, item_names)`** はモデルを `spec` から自分で
      作る（`spec` の `equal_across_groups()` は置き換える）。検定しない項目（`anchor_items` と `items` にない項目）の
      全パラメタと、`params` 以外のパラメタは群間で等値。検定する項目の `params` は手順の状態に応じて等値（制約）か
      群ごとに自由。自由な検定項目の集合を $F$ とすると、状態 $F$ での項目 $i$ の検定は $F\cup\{i\}$ と
      $F\setminus\{i\}$ の比較（項目 $i$ 以外は $F$ のとおり）: 尤度比
      $X^2=2(\ell_{F\cup\{i\}}-\ell_{F\setminus\{i\}})$、$df=k_{F\cup\{i\}}-k_{F\setminus\{i\}}$、または
      $F\cup\{i\}$ の推定の Wald 統計量。推定は $F$ ごとにキャッシュし、推定し直しは現在のラウンドのモデルの推定値から
      始める。各ラウンドで、検定する全項目の最新の $p$ を検定項目にわたって補正し（`p_adjust`、スクリーニングの既定は
      `"BH"`）、$\tilde p<\alpha$ を検出とする。戦略（Candell & Drasgow, 1988; Kopf, Zeileis & Strobl, 2015; mirt の
      `DIF()` の scheme）:
      - `"all_others"`（mirt の完全不変モデルからの `scheme = "drop"`）: $F=\varnothing$ で 1 ラウンド。各項目を他の
        全項目をアンカーとして検定する。
      - `"sequential_free"`（`"drop_sequential"`）: 1 ラウンド目は `"all_others"` と同じ。以後、検出結果が変わる間
        （最大 `max_iter` ラウンド）、$F$ = 検出された項目とし、検出されていない項目を $F$ に対して検定し直す（検出
        された項目は最新の統計量のまま）。
      - `"sequential_constrain"`（`"add_sequential"`）: 検定しないアンカー項目が 1 つ以上必要。1 ラウンド目は
        $F$ = 全検定項目（アンカーだけ制約）で全項目を検定し、以後 $F$ = 検出された項目として、検出された項目を
        $F$ に対して検定し直す。
      あるラウンドが直前のラウンドと同じ検出結果を出したら収束（1 ラウンド目は開始時の $F$ と比べる）。`max_iter`
      ラウンドで収束しなければ `ConvergenceWarning`。mirt の `max_run = r` は `max_iter = r - 1` に当たる。
      結果の `DIFScreenResult` は `table`（検定項目ごとに 1 行: `item`、`x2`、`df`、`p`、`adj_p`、`flagged`、
      `converged`）、`flagged_items`、`anchor_items`（検出されなかった全項目、モデルの順）、`history`（ラウンドと検定
      項目ごとに 1 行: `round`、`item`、`retested`、`x2`、`df`、`p`、`adj_p`、`flagged`）、`fit`（最終モデル。
      $F$ = 検出された項目、`se=` つき）、`n_rounds`、`converged` を持つ。`"all_others"` の表は 1 ラウンド目。逐次
      戦略の表は最終的な $F$ に対する各項目の検定（純化したアンカーに対する各項目の検定。検出された項目は mirt の最終
      出力と同じ）で、`adj_p` は表にわたって補正する。`flagged` は手順の判定。推定し直しが収束しなかったことは
      `converged` に記録する（推定ごとの警告は出さない）。
    - **`dif_effect_sizes(result, *, data=None, group=None, focal=None, items=None,
      density="focal", item_names=None)`**（`result` は多母集団の `FitResult` か `DIFScreenResult`）: 各焦点群
      $f$（既定は第 1 群 = 参照群 $r$ 以外の全群）と項目 $j$ について、期待項目得点
      $E_{gj}(\theta)=\sum_kkP_{gjk}(\theta)$ の差 $D_j(\theta)=E_{fj}(\theta)-E_{rj}(\theta)$ を、推定時の格子
      $\theta_q$ と焦点群（`density="reference"` なら参照群）の正規化した推定潜在分布の重み $w_q$ で積分する:
      $\text{signed}_j=\sum_qw_qD_j(\theta_q)$、$\text{unsigned}_j=\sum_qw_q|D_j(\theta_q)|$（Chalmers, 2018;
      mirt の `DRF(DIF = TRUE, best_fitting = TRUE)` の `sDIF` / `uDIF`）。`data` を渡すと、焦点群の $n$ 人の EAP
      $\hat\theta_i$ での期待得点の標準化差（Meade, 2010; mirt の `empirical_ES()` の `ESSD`）
      $\big(\overline{E_{fj}(\hat\theta)}-\overline{E_{rj}(\hat\theta)}\big)/\sqrt{(s^2_{f}+s^2_{r})/2}$（標本分散、
      分母 $n-1$。同じ大きさの 2 標本の併合 SD）と、2 群それぞれの RMSD（`rmsd_reference`、`rmsd_focal`）も求める。
      群の E-step の期待度数 $\bar r_{gjkq}$ から $\hat E_{gj}(\theta_q)=\sum_kk\bar r_{gjkq}/\sum_k\bar r_{gjkq}$
      とし、$\mathrm{RMSD}_{gj}=\big(\sum_qw_{gq}(\hat E_{gj}(\theta_q)-E_{gj}(\theta_q))^2\big)^{1/2}$（期待得点の
      形。2 値項目では von Davier, 2005、Köhler, Robitzsch & Hartig, 2020 のカテゴリ 1 の RMSD; mirt の
      `RMSD_DIF(probfun = FALSE)`）。RMSD は各群のパラメタがその群に合うかを測るので、群間で等値な項目（不変・部分
      不変モデル）の DIF を検出する。焦点群ごとにもう 1 行（`level="test"`、`item="test"`）で $D_j$ を `items`
      にわたって合計する（符号つき・符号なしの DTF、mirt の `DRF(DIF = FALSE)`。期待テスト得点の標準化差、mirt の
      `ETSSD`。RMSD は NaN）。列: `group`、`level`、`item`、`signed_difference`、`unsigned_difference`、`data` を
      渡すと `expected_score_standardized_difference`、`rmsd_reference`、`rmsd_focal`。符号は焦点群 − 参照群
      （mirt と同じ）。範囲外: mirt の DRF の既定の密度（データの事後期待度数）、DRF の抽出による検定と区間、焦点群
      どうしの対比較、多次元モデル。
23. **多母集団・欠測データ・MAP 推定の $M_2$ / $M_2^*$（M6、#76、V42）**:
    `FitResult.m2(data, *, group=None, item_names=None, ci=0.90)` は §16.3 / §16.19 を、多母集団モデル
    （1 次元または確認的多次元、`Normal` 潜在分布）、欠測を含む反応、事前分布つきの推定に広げる。3 つとも統計量の
    1 つの性質に基づく: $\Delta_c$ を $\operatorname{col}(\Delta)^\perp$ の正規直交基底とすると、**任意の**
    $\sqrt N$ 一致推定量 $\hat\eta$ について $\Delta_c^\top\{\hat p-\pi(\hat\eta)\}
    =\Delta_c^\top\{\hat p-\pi(\eta_0)\}+O_p(N^{-1})$ なので、帰無分布は標本周辺 $\hat p$ の漸近共分散だけで決まり、
    $\hat\eta$ の共分散にはよらない（Maydeu-Olivares & Joe, 2005, 2006）。
    **mirt 1.46.1 の扱い**（`M2()` のソースから。mirt 1.49 は上の統計量と一致する。V42）: (i) `MultipleGroupClass` では群ごとに周辺・$\Xi_2$・$\Delta$ を計算し、
    残差 $\sqrt{N_g}(\hat p_g-\pi_g)$ を縦に並べ、$\Xi$ と $\Delta$ を群についてブロック対角にし、群間で等値制約した
    パラメタの列を足し合わせ、$df=G\,s-q$、RMSEA は全体の $N$ を使う。SRMSR は群ごと。(ii) 以前の版の `impute`
    引数はなくなった（本体で `impute <- 0`）。欠測があると各周辺はその項目（ペア）に答えた $N_a$ 人の平均で、統計量は
    $d=\hat p-\pi$、欠測なしの $C_2$ を $C$ として $\sum_{a,b}(N_a/\sqrt N)\,d_a\,C_{ab}\,(N_b/\sqrt N)\,d_b$
    （`N.ratio` による再尺度化）。これはこの残差の共分散の逆行列ではない。(iii) 事前分布は無視し、MAP 推定値で計算して
    自由パラメタはすべて $df$ から引く。
    **多母集団.** $N=\sum_gN_g$、$\rho_g=N_g/N$ とすると、並べた残差
    $r=(\sqrt{N_g}\{\hat p_g-\pi_g(\hat\eta)\})_g$ は
    $r\approx(\sqrt{N_g}\{\hat p_g-\pi_g(\eta_0)\})_g-\Delta^\ast\sqrt N(\hat\eta-\eta_0)$、
    $\Delta^\ast=(\sqrt{\rho_g}\,\Delta_g)_g$（群 $g$ の行を $\sqrt{\rho_g}$ 倍）で、共分散は
    $\Gamma=\operatorname{blockdiag}(\Gamma_g)$（群は独立）。flexpyirt は
    $$M_2=r^\top\Delta_c^\ast(\Delta_c^{\ast\top}\Gamma\Delta_c^\ast)^{-1}\Delta_c^{\ast\top}r,\qquad
      df=G\,s-q$$
    を計算する。$\Delta_c^\ast$ は $\operatorname{col}(\Delta^\ast)$ の補空間、
    $\Delta=\partial(\pi_1,\dots,\pi_G)/\partial\eta^\top$ の列は共有の自由ベクトルについての 1 回の `jax.jacfwd` から得る
    （群間で等しいパラメタは 1 列。§16.1 と同じ）。これは通常の形
    $N e^\top\Delta_c(\Delta_c^\top\Gamma_N\Delta_c)^{-1}\Delta_c^\top e$、$\Gamma_N=\operatorname{blockdiag}(\Xi_g/\rho_g)$ に
    等しい。行の重みで列空間が変わるのは、大きさの異なる群が共有する列だけである。mirt はこの重みを付けないので、
    大きさの異なる群のあいだでパラメタを等しくしたとき（および §16.3 と同じく、群の潜在分布の平均・分散・相関が自由な
    とき。mirt はその列を落とす）に値が flexpyirt と異なる。`_m2.m2_statistic` の非公開引数 `_mirt_convention=True` は
    mirt の $\Delta$（行の重みなし。潜在分布の列なしは `_latent_in_delta=False`）と欠測時の重み付けを再現する（照合専用）。
    RMSEA は全体の $N$ を使い、`srmsr` は群ごとに返す（mirt の `SRMSR.<群>` に対応する `srmsr_<群>` の列）。TLI / CFI
    の独立モデルは群ごとに切片を持つ（mirt の `computeNullModel(group =)`）ので $df_{\text{null}}=G\binom J2$、
    欠測がなければ $M_{2,\text{null}}=\sum_gN_g\sum_{i<j}r_{g,ij}^2$。
    **欠測データ: ペアごとに利用可能な周辺と、MCAR のもとでのその厳密な共分散.** 回答者 $n$ が周辺 $a$（項目または
    ペア）のすべての項目に答えたとき $o_{na}=1$ とし、$N_a=\sum_no_{na}$、$\hat p_a=N_a^{-1}\sum_no_{na}y_{na}$、
    $N_{ab}=\sum_no_{na}o_{nb}$（$a\cup b$ のすべての項目に答えた人数。行列 $O^\top O$）とする。反応が欠測パターンと
    独立（MCAR）なら、パターンで条件付けて $\hat p$ は $\pi$ の不偏推定量で、
    $$\operatorname{Cov}(\hat p_a,\hat p_b)=\frac{N_{ab}}{N_aN_b}\,\Xi_{ab},\qquad
      \Gamma_{ab}=N\,\frac{N_{ab}}{N_aN_b}\,\Xi_{ab}$$
    が $\sqrt N(\hat p-\pi)$ について厳密に成り立つ（両方の周辺を観測した回答者だけが、2 つの和の共分散に $\Xi_{ab}$ を
    1 つずつ加える）。FIML 推定量 $\hat\eta$ は MAR $\supseteq$ MCAR のもとで一致するので、上の性質から
    $M_2=N e^\top\Delta_c(\Delta_c^\top\Gamma\Delta_c)^{-1}\Delta_c^\top e$ は MCAR のもとで漸近的に $\chi^2_{s-q}$。
    欠測がなければ $N_{ab}=N_a=N$ で §16.3 に戻る。MCAR でない MAR では利用可能ケースの周辺が $\pi$ に対して偏り、
    統計量に参照分布はない（文書に書き、検出はしない）。検討した代案: 以前の mirt の多重代入（$\theta$ と反応を代入し、
    統計量を代入ごとに平均）は平均した統計量に $\chi^2$ の参照分布がなく、モンテカルロ誤差も加わる。mirt 1.46.1 の
    `N.ratio` の重み付けは上のとおり残差の共分散の逆行列ではない。モデルに基づく期待周辺（欠測した反応を条件付き期待値で
    置き換える）は、得られる $\hat p$ の共分散が $\hat\eta$ に依存する。誰も観測していない周辺（$N_a=0$。たとえば
    冊子設計で一緒に出題されない 2 項目）は推定できないので、`m2()` はそのペアを示して `SpecificationError` を出す:
    そうした設計では 2 次の周辺による限定情報の適合度は定義されない。SRMSR は mirt に合わせ、ペアごとに利用可能な共分散
    $\sum_no_{n,ij}y_{ni}y_{nj}/N_{ij}-\hat p_i\hat p_j$（$\hat p_i$ は項目の利用可能ケース平均）を相関に直す。
    帰無モデルは切片を利用可能ケースの平均に置いた独立モデル（その FIML 推定値）で、その $M_2$ も同じ $\Gamma$ を使う
    （閉形式は使えない）。RMSEA は行数 $N$ を使う。
    **MAP 推定.** 事前分布があっても $\hat\eta$ は $\sqrt N$ 一致（対数事前分布は $O(1)$、対数尤度は $O(N)$）なので、
    上の性質から $M_2$ の参照分布 $\chi^2_{s-q}$ は保たれる。flexpyirt は MAP 推定値で計算し、$q=$ `n_params`
    （事前分布の有無によらずすべての自由パラメタ）とする。mirt と同じである。有限標本では、弱くしか識別されない
    パラメタ（3PL の下側漸近線など）を事前分布の平均の近くに留める強い事前分布は自由度を 1 より少なくしか減らさないので、
    検定は保守的になる。また事前分布だけで識別されるパラメタがあると $\Delta$ がランク落ちし、§16.3 の `NaN` + 警告になる。
    どちらも docstring に書く。
    **未対応**（`SpecificationError`）: `EmpiricalHistogram`・`NormalMixture` の潜在分布、多母集団の `DavidianCurve`、
    双因子 / two-tier モデル、ウェイト付きの推定（§17.4）。
    **照合（V42）**: mirt 1.46.1 の `M2()` を mirt の推定値で、大きさの異なる 2 群とアンカー項目の 2PL、2 群の GRM、
    2 群の 2 因子 2PL、MCAR の欠測を含む単一群・2 群の 2PL、2PL の MAP 推定で照合する。`_mirt_convention=True` は
    mirt の生の出力を再現し、既定の値は上の式を R で独立に計算した値と比べる（VALIDATION.md を参照）。

24. **パッケージごとに 1 つのリポジトリ（2026-11-27 決定。§16.18 のうち、配置・バージョン・リリースの部分を置き換える）**:
    flexpyctt と flexpyequate を、このリポジトリから `takuizum/flexpyctt` と `takuizum/flexpyequate` に移す
    （`packages/<name>/` の履歴は保つ）。各パッケージの範囲、2 つのポリコリックの実装、`rng`、共有するエラークラス、
    再公開は §16.18 のまま変えない。

    **理由。** 3 つの配布物を 1 つのタグで公開していたので、リリースのたびに、変更の有無にかかわらず 3 つすべての
    バージョンが上がり、どれか 1 つだけをリリースすることもできなかった。また、他の 2 つとコードを共有しない
    flexpyequate が、別のパッケージの名前のリポジトリにあった。分けることの代償は、flexpyctt と flexpyirt にまたがる
    変更が 2 段階になることである。道具の移動が終わったいま、そのような変更は少ないので受け入れる。

    **バージョン。** 各リポジトリが自分の `vX.Y.Z` タグを打つ（hatch-vcs）。flexpyctt と flexpyequate は 0.1.0 から
    始める。バージョンどうしに対応関係はない（flexpyirt 0.3 と flexpyctt 0.3 を組にする必要はない）。

    **依存。** flexpyirt は、完全に固定したバージョンではなく、範囲 `flexpyctt>=0.X,<0.(X+1)`（現在は
    `>=0.1,<0.2`）を要求する。完全に固定すると、flexpyctt のバグ修正のたびに flexpyirt のリリースが必要になり、
    利用者が自分で指定した flexpyctt の要件とも衝突するためである。1.0 より前は、flexpyctt のマイナーバージョンを
    互換性の単位とする:
    - flexpyctt のパッチリリース（`0.x.Y`）は公開 API を変えない。`flexpyirt.dimensionality` が import している
      非公開のヘルパー 4 つ（`_coerce_ordinal`、`_observed_correlation`、`_eigenvalues`、
      `_descending_eigenvalues`）も変えない。flexpyctt のテストがそのシグネチャを確認する。これで §16.18 の未決事項
      （ビルドフックで同じバージョンに固定する）は閉じる。
    - flexpyctt のマイナーリリースはそれらを変えてよい。そのとき flexpyirt は、範囲を上げる PR を別に作り、
      その CI で 2 つが合うことを確かめる。
    - `tests/test_packaging.py` が、範囲に下限があり 1 つのマイナーバージョンに収まっていること、flexpyctt を
      ワークスペースやローカルのパスから取っていないことを確認する。

    **再公開。** `flexpyirt/__init__.py` は再公開する名前を明示しているので、flexpyctt のパッチリリースで増えた名前は、
    ここに足すまで flexpyirt には現れない。flexpyctt が公開していて flexpyirt が再公開していない名前があると
    `tests/test_m5_ensemble.py` が失敗するので、足し忘れに気づける。

    **両方にまたがる変更の順序。** 先に flexpyctt のリポジトリで変更してリリースし、そのあと flexpyirt を変える
    （マイナーバージョンが上がったなら範囲も上げる）。flexpyirt をリリースするには、範囲に入る flexpyctt が PyPI に
    なければならない。`publish` ジョブは、ビルドした wheel を PyPI の flexpyctt と一緒にインストールする。

    **参照値。** flexpyirt のテストは flexpyctt の参照値を 2 つ使う（JAX 版ポリコリックのテストと 2 つの実装の一致の
    テストに V24、アンサンブルのテスト 1 つに V27）。これらを変更せずに `tests/reference/flexpyctt/v24_polychoric.json` と
    `v27_detect.json` にコピーする。書き出すスクリプトは flexpyctt の `validation/r/` にある。flexpyctt で
    再生成したら、ここにもコピーする。この文書と VALIDATION.md で `flexpyctt/` から始まるパスは、flexpyctt の
    リポジトリの中のパスである。

    **文書。** flexpyctt の道具の設計の記録（§16.10、§16.13〜§16.16、§16.20、§16.21 と、§16.18 のうち NumPy 版
    ポリコリックのアルゴリズム）と、その照合ケースについての記述は、flexpyctt の
    [docs/DESIGN.ja.md](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.ja.md) に移した。この文書では項目の番号を残し、移した先を示す。
    ここに残すのは、計画（§16.8）、ポリコリックの推定量とその JAX による実装（§16.9）、推定済みのモデルが要る道具
    （§16.11、§16.12、§16.17）、パッケージについての 2 つの決定（§16.18 とこの項目）である。flexpyequate は自分の
    リポジトリに設計文書を持つ。ドキュメントサイトでは、flexpyctt の道具はユーザーガイドと API リファレンスに
    残す（flexpyirt が再公開しているため）。flexpyequate のページは削除し、ホームからそのリポジトリにリンクする。

    **このリポジトリの CI とリリース。** ワークスペースはやめる。`uv build` は flexpyirt だけをビルドし、
    リリースのワークフローの `pypi` ジョブは 1 つになる。他の 2 つを JAX なしでテストしていた CI のジョブは、
    それぞれのリポジトリに移した。flexpyequate は開発用の依存（`dev` グループ、`flexpyequate>=0.1,<0.2`、
    PyPI から）に残す。`tests/test_equating.py` が等パーセンタイルのカーネルをそれと照合するためである。
    実行時の依存ではない。

25. **ベンチマークは flexpyirt-tutorials に、設計の検討用スクリプトは `studies/` に置く（2026-12-13 決定）**:
    ほかのソフトウェアやデバイス間の速さの比較を、このリポジトリから
    [flexpyirt-tutorials](https://github.com/takuizum/flexpyirt-tutorials) に移す。

    **移したもの。** ベンチマークのスクリプト（`benchmarks/data.py`、`run_flexpyirt.py`、`run_mirt.R`、
    `report.py`、`run_batched.py`、`libraries/`、`mhrm.py`、`mhrm_mirt.R`、`colab/`）は、Google Colab で
    動く 4 つのノートブック（英語と日本語）に置き換える。`perf_cpu`（CPU での R mirt との比較、多数の群、
    まとめての推定）、`perf_gpu`（同じマシンの CPU と GPU）、`perf_libraries`（ほかの IRT ライブラリ）、
    `perf_mhrm`（MH-RM の mirt との比較）。記録済みの結果（`benchmarks/results/`）はそのまま移し、
    ドキュメントサイトの性能と比較のページはそちらにリンクする。

    **理由。** ベンチマークは内部に触れる必要がなく、開発者だけでなく利用者も走らせる（借りた GPU で
    走らせるのがいちばん役に立つ）。また、R のパッケージやほかの Python の IRT ライブラリの手順を
    このリポジトリに持ち込んでいた。ノートブックはチュートリアルと同じく PyPI の flexpyirt を入れるので、
    利用者が実際に使うものを測ることになる。代わりに、未リリースの変更のベンチマークは、開発版を
    入れて（`uv run --with "flexpyirt @ git+...@<branch>"`）そちらで走らせる。

    **残すもの。** この文書に記録した決定の根拠で、非公開モジュールやテスト用のデータを使うスクリプト:
    `studies/sparse_grid.py`、`sparse_grid_study.py`、`sparse_grid_mirt.R`（§12）、`studies/emm_3pl.py`
    （§15.49。結果は `studies/results/`）、`studies/adaptive_qmc_study.py`（§41.11）、
    `studies/gibbs_mixing.py`（§43）。パッケージには含めない。`tests/test_sparse_grid.py` が疎格子の
    生成器を R `SparseGrid` と照合する。GPU での実行方法はサイトの性能のページに書く。

    **これより前の項目。** この文書で `benchmarks/run_flexpyirt.py` や `benchmarks/run_batched.py` を
    挙げている計測は、その時点のスクリプトで行った。これらを含む最後のコミットは `develop` の
    `bc3862e`。
26. **DIF 検定は同値類をまるごと変える（#288）**: `free_id` は同値類で、`_dif.set_shared` は検定する行だけを
    付け替えていた。モデルが検定する行をそれ以外の行と等値にしていると（`equal_across_items`、または手で編集した表）、
    その付け替えが等値を外し、尤度比検定の 2 つのモデルが入れ子でなくなった。監査の例: 群 A、B、C の Rasch 項目
    $i,j$ で、$j$ は A と B で固定、$j_C$ は $i_C$ と等値。$i$ の `scheme="add"` は $j_C$ が自由な 2 パラメタの
    「帰無」モデルを作った（LR 10.43617、自由度 1）。
    - **`add`。** パラメタごとに、検定する行の同値類を 1 つに併合する。等値は推移的なので、例の帰無仮説は
      $i_A=i_B=i_C=j_C$: 1 パラメタ、LR 14.429285、自由度 2（$p=0.000736$。対数尤度は −33.71966636 と
      −40.93430897 で、監査の R の計算と、帰無モデルを直接推定した結果に一致）。
    - **`drop`。** 検定する行の同値類を、それぞれ群ごとに分ける: 同じ群の行は等値のまま（群の中の項目間の等値は
      残す）で、その類に群をまたぐ等値は残らない。`add` の鏡像で、例の 1 パラメタのモデルからは 3 パラメタの
      モデルに戻る。その帰結: どの群でも項目どうしが等値なら、1 つを群間で自由にすると全部が自由になる。
    - **境界。** `add` が併合する行は同じ境界を持たなければならない。違えば `SpecificationError`（黙って共通部分を
      取らない。コンパイルも境界の違う類を拒む、§16.1）。事前分布は関係しない（`dif()` は MAP 推定を拒む）。
    - **自由度と情報量規準**は 2 つの推定のパラメタ数から決まるので、そのまま正しくなる。
    - **Wald。** `wald_statistic` は検定する行の異なる類のあいだの対比を作る。同じ仮説なので（例では自由度 2）、
      変更なし。
    - **`dif_screen()`** は項目間の等値のない完全不変の表を自分で作るので、結果は変わらない。通常のアンカーの
      設計（項目が群間で自分自身とだけ等値）も変わらない。

## 17. 実装上の決定（M7）

1. **Gibbons–Hedeker の次元縮約による双因子モデル（`Model.with_bifactor`、V32）**:
   **指定。** `Model.with_bifactor(*, specific, general="general")` は、全項目が負荷する一般因子
   1 つと $S\ge1$ 個の特殊因子（`specific: Mapping[str, ItemSelector]`）を宣言する。各項目が負荷
   する特殊因子は高々 1 つで、どこにも挙げない項目は一般因子のみに負荷する。特殊因子はそれぞれ
   2 項目以上を要する（1 項目の特殊因子の傾きは識別されない）。表現は §15.29 の確認的モデルを
   再利用し、`factors = ((general, 全項目), (s_1, 項目), …)`、傾きは $D=1+S$ 個の `a1..aD`
   （`a1` が一般因子、負荷しない傾きは 0 に固定）で、mirt の `bfactor()` の列順と一致する。新しい
   フィールド `Model.bifactor = True` が縮約 E ステップを選ぶ。因子は直交で、潜在パラメータの行は
   `mean_1..D`（0 に固定）と `var_1..D`（1 に固定）のみで `cor_ij` 行はない
   （`Model.latent_parameter_names()`）。項目カーネルは `MAX_KERNEL_FACTORS = 32` 次元まで受け付ける
   （直積格子は `with_factors()` と `Quadrature.grid()` で 3 次元までのまま）。未対応（いずれも
   `SpecificationError`）: 多母集団、`with_latent()`、`with_factors()` との併用、Rasch / PCM 項目
   （一般因子・特殊因子の分散を自由にする必要がある）、編集したテーブルでの潜在パラメータの自由
   推定。two-tier モデル（相関する主因子）は下の 2 を参照。
   **尤度**（Gibbons & Hedeker, 1992; Cai, 2010）。項目 $j$ は $(\theta_0,\theta_{s(j)})$ にしか
   依存せず因子は独立なので、1 次元格子 $\{\theta_g\}_{g=1}^{n}$（一般）と
   $\{\theta_t\}_{t=1}^{n}$（各特殊）で
   $$L_p=\sum_g w^{(0)}_g\,\prod_{s=1}^{S}\Big[\sum_t w^{(s)}_t\prod_{j\in s}P_j(y_{pj}\mid\theta_g,\theta_t)\Big]
   \prod_{j\in s_\varnothing}P_j(y_{pj}\mid\theta_g)$$
   となる。$s_\varnothing$ は一般因子のみの項目の集合、
   $w^{(m)}=\mathrm{softmax}(b+\log\phi(\cdot;\mu_m,\sigma^2_m))$ は因子ごとの正規化した 1 次元重み
   （§4.4、§15.44）。計算量はパターンあたり $O(n^{1+S})$ ではなく $O(S\,n^2)$。**実装。**
   一般因子のみの項目は「特殊」重みが一様な追加ブロック $s_\varnothing$ に入れ、すべてのブロックを
   同じに扱う（その対数確率は $\theta_t$ に依存しないので内側の和は厳密）。ブロック $s$ は形
   $(n^2, D)$ の埋め込み節点を持ち（0 列目が $\theta_g$、$s$ 列目が $\theta_t$、他は 0）、既存の
   カーネルがそのまま $P_j$ を評価する（他の特殊因子への傾きは 0 に固定）。
   $\ell^{(s)}_{pgt}=\sum_{j\in s}\log P_j$、
   $L^{(s)}_{pg}=\operatorname{logsumexp}_t(\ell^{(s)}_{pgt}+\log w^{(s)}_t)$、
   $\lambda_{pg}=\log w^{(0)}_g+\sum_s L^{(s)}_{pg}$ とおくと、周辺対数尤度は
   $\sum_pc_p\operatorname{logsumexp}_g\lambda_{pg}$、ブロック $s$ の事後確率は
   $h^{(s)}_{pgt}=\exp(\lambda_{pg}-\log L_p)\exp(\ell^{(s)}_{pgt}+\log w^{(s)}_t-L^{(s)}_{pg})$。
   項目 $j$ の期待度数はそのブロックの $(n^2)$ 格子上
   $\bar r_{jkgt}=\sum_pc_ph^{(s(j))}_{pgt}\mathbf 1[y_{pj}=k]$ なので、項目ごとの Newton M ステップ
   （§4.3）、項目間の等値制約（§16.1）、事前分布は、項目のブロック節点を使う以外は変わらない。
   $\bar n$ は一般因子の周辺と各ブロックの特殊因子の周辺 $(G, 1+B, n)$ を持つ（後の潜在 M ステップ
   用）。`CompiledProblem.reduction`（`BifactorBlock`: ブロック節点、1 次元節点と基底重み、
   各ファミリーのブロック番号）が Core の関数を切り替え、`CompiledProblem.nodes` は一般因子の
   格子を $D$ 列に埋め込んだものを持つ。
   **標準誤差。** `"hessian"` は縮約した周辺対数尤度を微分する（チャンク化した forward-over-reverse、
   §15.20）。`"oakes"` は Oakes の恒等式を $I(\hat\eta)=-\,\mathrm d F(\eta)/\mathrm d\eta$、
   $F(\eta)=\nabla_\eta Q_{\mathrm{post}}(\eta\mid\eta')\big|_{\eta'=\eta}$（同じ点で計算した
   E ステップの重みでの完全データ勾配。両方の引数で微分するとちょうど Oakes の 2 項になる）の形で、
   縮約 E ステップを通したチャンク化 forward-mode 自動微分で計算する。§15.20 の構造化した交差項は
   全節点上の同時事後分布 1 つを前提とするので使わない。**スコアリング。** EAP は分解した事後分布で
   厳密に計算する: $\hat\theta_{p0}=\sum_g\theta_g h_{pg}$、
   $\hat\theta_{ps}=\sum_{g,t}\theta_t h^{(s)}_{pgt}$（事後 SD も同様）。MAP・ML・WLE・PV、項目
   適合度、$M_2$、局所依存、JSI、DIF、リンキングは双因子モデルでは `SpecificationError`（多次元
   なので）。**求積。** 1 つの `Quadrature` が全因子の 1 次元格子を与え、既定は mirt の
   `select_quadpts(2) = 31` 点、$[-6, 6]$（mirt の `bfactor()` は
   `select_quadpts(nfact - nspec + 1)` を使う）。**JSON**（schema version 5）: モデルに
   `"bifactor": true|false` を保存する。版 1–4 はこのキーを含んではならず、`false` として読む。
   読み込み時、双因子構造は `with_bifactor()` で組み立て直す。

2. **two-tier モデル（`Model.with_two_tier`、V33）**（Cai, 2010）:
   **指定。** `Model.with_two_tier(*, primary, specific, correlated=True)` は $P\in\{1,2\}$ 個の
   主因子（primary）と $S\ge1$ 個の特殊因子を宣言する（どちらも `Mapping[str, ItemSelector]`）。
   各項目は主因子の少なくとも 1 つに負荷し（主因子どうしのクロスローディングは可）、特殊因子には
   1 つまで負荷する。各特殊因子には 2 項目以上が必要。因子の順は主因子が先で、傾き `a1..aP` が
   主因子、`a(P+1)..aD` が特殊因子（$D=P+S$）。mirt の `bfactor(data, model, model2 = )` の列順と
   同じ。主因子どうしは相関してよく（`correlated=True` で `cor_ij`、$i<j\le P$ を自由推定）、
   特殊因子は他のすべてと直交する。潜在分布の行は `mean_1..D`（0 固定）、`var_1..D`（1 固定）と、
   主因子の組だけの `cor_ij`。`Model.n_primary_factors = P` がこの構造を示す（他のモデルでは 0）。
   双因子モデルは $P=1$ で主因子が全項目に負荷する場合にあたり、どちらも Core の同じ縮約経路を
   使う（`Model.is_reduced`、`Model.n_primary`）。$P=3$ はブロックごとに 4 次元格子が必要なので、
   積格子の 3 次元までという制限（§4.9）に合わせて受け付けない。未対応（いずれも
   `SpecificationError`）: 双因子モデルと同じもの（多母集団、`with_latent()`、Rasch / PCM 項目、
   平均・分散の自由推定）と、`with_factors()` / `with_bifactor()` との併用。
   **尤度。** 主因子の積格子 $\{\boldsymbol\theta_g\}_{g=1}^{n^P}$ と、その正規化した多変量正規の
   重み $w^{(0)}_g(\boldsymbol\rho)$（§15.30）を使って
   $$L_p=\sum_g w^{(0)}_g\,\prod_{s=1}^{S}\Big[\sum_t w^{(s)}_t\prod_{j\in s}P_j(y_{pj}\mid\boldsymbol\theta_g,\theta_t)\Big]
   \prod_{j\in s_\varnothing}P_j(y_{pj}\mid\boldsymbol\theta_g)$$
   となる。§17.1 の一般因子の節点を主因子の節点に置き換えたもので、計算量はパターンあたり
   $O(n^{P+S})$ ではなく $O(S\,n^{P+1})$。**実装。** `BifactorBlock` を一般化する: 主因子の格子
   `(Q_p, P)`（$Q_p=n^P$）とその基底重み、形 $(B, Q_p n, D)$ のブロック節点（列 $0..P-1$ が主因子の
   節点、列 $P+b$ が特殊因子の節点、主因子の添字が上位）、static な `n_primary` を持つ。§17.1 の
   式は、$g$ が $Q_p$ 個の主因子節点を動くと読み替えればすべて成り立つ。$\bar n$ は平坦に
   `(G, Q_p + B n)` で持つ（主因子の周辺、続いて各ブロックの特殊因子の周辺）。
   **潜在分布の M ステップ。** $Q$ の潜在部分は
   $Q^{\text{lat}}=\sum_g\bar n^{(0)}_g\log w^{(0)}_g(\boldsymbol\rho)+\sum_{s,t}\bar n^{(s)}_t\log w^{(s)}_t$
   で、自由な相関に依存するのは第 1 項だけ。これを §4.4 のマスク付き Newton で主因子の多変量正規
   パラメタについて最大化する（離散化した尤度に対して厳密なので EM は単調のまま。正定値でない
   候補は NaN になり、直線探索で棄却される）。双因子モデルには自由な潜在パラメタがないので、
   これまでどおり何もしない。**識別。** §15.31 の規則を主因子に適用する（相関を自由にするには
   固定した傾きが必要。因子構造による 0 固定の傾きも数える）。**標準誤差・スコアリング。** §17.1 と
   同じ: 縮約した対数尤度のヘッセ行列、E ステップを通した全微分としての Oakes（相関を含む）、
   分解した事後分布による EAP（主因子の平均は主因子の格子上でとる）。**求積。** 次元あたり
   `Quadrature.default(P+1)` 点: $P=1$ で 31、$P=2$ で 15（mirt の
   `select_quadpts(nfact - nspec + 1)`）。**JSON**（schema version 6）: モデルに
   `"n_primary_factors"`（two-tier 以外は 0）を保存する。版 1–5 はこのキーを含んではならない。
   読み込み時、two-tier 構造は `with_two_tier()` で組み立て直す。
3. **双因子・two-tier モデルの局所依存（`FitResult.local_dependence`、V38、issue #81）**:
   §16.11 の統計量を項目 1–2 の縮約グリッド上で計算し、$n^{P+S}$ の積グリッドは作らない。
   記法は上と同じ: 主因子のノード $\boldsymbol\theta_g$ と重み $w^{(0)}_g$（$g=1..Q_p$、$Q_p=n^P$）、
   特殊因子のノード $\theta_t$ と重み $w^{(s)}_t$、$s(j)$ は項目 $j$ の特殊因子（持たないとき
   $\varnothing$）、$P_{ja}(\boldsymbol\theta_g,\theta_t)$ はブロックグリッド上のカテゴリ確率。
   **期待度数表。** 1 項目について特殊因子を積分すると、主因子を与えたときのトレースになる:
   $$\bar P_{ja}(\boldsymbol\theta_g)=\sum_t w^{(s(j))}_t\,P_{ja}(\boldsymbol\theta_g,\theta_t)$$
   （$s(j)=\varnothing$ なら $\bar P_{ja}=P_{ja}$。そのブロックの一様重みでも同じ値になる）。
   特殊因子は互いに、また主因子とも独立なので、両方に回答した $n_{ij}$ 人についてのモデル上の表は
   $$E_{ab}=n_{ij}\sum_g w^{(0)}_g\sum_t w^{(s)}_t\,P_{ia}(\boldsymbol\theta_g,\theta_t)
   P_{jb}(\boldsymbol\theta_g,\theta_t)\qquad s(i)=s(j)=s,$$
   $$E_{ab}=n_{ij}\sum_g w^{(0)}_g\,\bar P_{ia}(\boldsymbol\theta_g)\,\bar P_{jb}(\boldsymbol\theta_g)
   \qquad s(i)\ne s(j)\ \text{または}\ s(i)=s(j)=\varnothing .$$
   どちらも、重み $w^{(0)}_g\prod_s w^{(s)}_{t_s}$ の完全な積グリッド上の和を並べ替えただけの
   厳密な式である（どちらの項目も負荷しない因子の和は 1）。したがって 1 次元グリッドが同じなら、
   積グリッドを作る mirt の `residuals(type = "LD")`（`thetaComb(theta, nfact)`）と一致する。
   計算量は 1 ペアあたり $O(n^{P+S}K_iK_j)$ ではなく $O(Q_p n K_iK_j)$。$X^2$、$G^2$、
   $df=(K_i-1)(K_j-1)$、$p$ 値、符号付き Cramér の $V$ は §16.11 と同じく $O_{ab}$ と $E_{ab}$
   から求める。
   **Q3。** $d_{ij}=x_{ij}-E(X_j\mid\hat{\boldsymbol\theta}_i)$ を、因子分解した事後分布
   （`_bifactor_eap`）による全 $D=P+S$ 因子のベクトル EAP で評価する。カーネルは縮約を外して
   （`CompiledProblem.reduction = None`。`_family_nodes` がスコアを返す）`(N, D)` のスコアで
   評価する。Q3\* は §16.11 と同じ。
   **実装。** `_local_dependence.ld_pairs` を分割した: `ld_pairs_from_tables(y,
   pair_probabilities)` はペアの $K_i\times K_j$ 同時確率を返す関数から統計量を計算し、
   `ld_pairs`（共通グリッド）と `reduced_pair_probabilities`（上の 2 式。ブロックグリッド上の
   トレース `(Q_p, n, K_j)`、`_bifactor_log_weights` の重み、各項目のブロックから）がその関数を
   与える。双因子・two-tier モデルは単一群のみ（項目 1–2）なので、群についての処理は既存のまま。
   **解釈。** 同じ特殊因子内のペアは、その因子を**超える**依存について検定される。`specific` に
   入れなかったテストレットは、その中の大きな正の $V$ として現れる（シミュレーションデータの単体テストで確認）。
   **検証（V38）。** 双因子 2PL（一般因子のみの項目と欠測を含む）、双因子 GRM、two-tier 2PL
   （`bfactor(model2 = )`）の mirt の推定値を、全パラメータ固定の `FitResult` に入れ、
   `residuals(type = "LD" / "LDG2" / "Q3")` と比較する（Q3 は `Theta = fscores(m, quadpts =
   <適合時の値>)`。指定しないと `fscores()` は独自のグリッドを使う）。単体テストでは因子分解した
   表を積グリッドの総当たり計算と比較する。**拡張しないもの。** `jsi()` はこれらのモデルで
   引き続き `SpecificationError` を出す。統計量は 1 項目 1 傾きについて定義されており
   （Edwards, Houts & Cai, 2018）、ここでは 1 項目が主因子と特殊因子の傾きを持ち、mirt の
   `type = "JSI"` も 1 因子を要求するため、定義も参照値もない。

4. **標本ウェイト（`fit(..., weights=...)`, V34）**: 受験者ごとのウェイト $w_i\ge0$ に対し、`fit()` は重み付き
   周辺対数尤度（擬似尤度。Skinner, 1989。mirt の `survey.weights`）
   $$\ell_w(\eta)=\sum_i w_i\log L_i(\eta)=\sum_p c_p\log L_p(\eta),\qquad c_p=\sum_{i:\,y_i=p}w_i$$
   （MAP では対数事前分布を加える）を最大化する。§4.2 の尤度で、パターンの度数 $c_p$ を、そのパターンを持つ行の
   ウェイトの和（群ごと）に置き換えたものなので、Core は変更しない。E-step、項目と潜在分布の M-step、SQUAREM、
   多群、FIPC、すべての潜在分布、2 つの情報行列は、もともと実数の `CompiledProblem.counts` で動く。変わるのは
   Compile 層だけ（`coerce_weights`、`np.bincount` で和をとる `compress_patterns(..., weights)`）。
   - **引数**: `weights` は `data` の行ごとに 1 つの数を持つ array-like（NumPy 配列、リスト、pandas / polars の
     Series）。列名は**受け付けない**。`data` はモデルの項目だけを持つ決まりで、`group=` も array-like のみなので、
     `weights=` も同じ規則にする。長さや形が違う、数値でない、NaN・無限大・負の値がある、合計が 0、宣言した群の
     ウェイトがすべて 0、の場合は `SpecificationError`。
   - **再スケールしない**: ウェイトは与えられたまま使う（mirt と同じ）。したがって `loglik`、`log_posterior`、AIC、
     情報行列はウェイトの尺度に従う。合計が行数になるウェイトなら、ウェイトなしの推定と比べやすい。事前分布が
     あるとき、事前分布の絶対的な重みは $w$ の尺度によらないので、ウェイトを定数倍すると MAP 推定値は変わる
     （MLE は変わらない）。
   - **ウェイト 0**: $w_i=0$ の行は検証の直後、初期値と推定可能性の検査（§14.5）の前に取り除く。したがって何にも
     影響しない（ウェイト 0 の行にしか現れないカテゴリは「観測されない」扱い）。
   - **整数ウェイト**は度数ウェイトである。行 $i$ を $w_i$ 回繰り返したデータへの推定と一致する（尤度・推定値・
     情報行列が同じ。単体テストで確認）。
   - **「N」の意味**: `n_obs` はウェイトが正の行の数。BIC は $\log N$ の代わりに $W=\sum_i w_i$ の $\log W$ を使う。
     mirt と同じで（mirt の $N$ はパターン度数の和）、BIC は mirt と一致し、整数ウェイトでは行の複製とも一致する。
     AIC は $N$ を使わない。$W$ は非公開の `FitResult._sum_weights`（ウェイトなしでは `None`）に保持し、
     `summary()` に表示する。**初期値**（§4.10）は、ウェイトが正の行からウェイトなしで計算する。初期値は EM の
     経路を変えるだけで収束先を変えず、ウェイトなしの積率で十分よい出発点になる。識別性の検査と Heywood・退化解の
     警告は $N$ を使わない。
   - **標準誤差**: `se="oakes"`（既定）と `se="hessian"` は $-\nabla^2\ell_w(\hat\eta)$ の逆行列を返す。度数
     ウェイトなら通常の情報行列である。標本ウェイトでは**正しい分散推定量ではない**。標本設計に整合する分散は
     サンドイッチ $H^{-1}\big(\sum_i w_i^2 s_i s_i^\top\big)H^{-1}$（Binder, 1983）で、ロバスト標準誤差として
     実装する（項目 6）。決定: 既定は `"oakes"` のままとし（値は `survey.weights` を付けた mirt の
     `SE.type = "Oakes"` と一致するので照合できる）、`weights` があり `se` が `"oakes"`・`"hessian"`・
     `"crossprod"` のとき `fit()` は `FlexpyirtWarning` を出す。警告は標本設計に基づく代わりとして
     `se="sandwich"`（項目 6）を挙げる。
   - **推定の後**: スコアリング（`score()`）は推定値だけに依存し、変わらない。`link()` は推定値と `vcov` を使う
     （その SE は上の注意を引き継ぐ）。データを使う診断にはウェイト付きの検証済みの形がない（統計量と参照分布が
     ウェイトなしの度数を前提とする）ので、`item_fit()`、`m2()`、`local_dependence()`、`jsi()`、`dif()`、
     `model_parallel_analysis()`、`dimensionality(fit=...)` はウェイト付きの推定結果に対して
     `SpecificationError` を出す（`FitResult._require_unweighted`）。データの記述的な要約
     （`reliability(res, data)`、`classification_accuracy(res, data=...)`、`empirical_item_curve()`、
     `wright_map_table()`）はウェイトを受け取らず、推定のウェイトにかかわらず `data` の各行を 1 回ずつ数える。
     ドキュメントにもそう書く（#145）。
   - **JSON**: `schema_version` 7 で、省略可能なトップレベルのキー `sum_weights` を加える（ウェイト付きの推定に
     だけ書く。正の有限な数）。version 6 以下のファイルにこのキーがあれば拒否し、version 6 以下のファイルは
     これまでどおり読める。ウェイトそのものは保存しない（データと同じ）。
   - **照合（V34）**: `validation/r/m7_weights_reference.R`（mirt 1.48、`survey.weights`、TOL $=10^{-10}$、
     Oakes）。合計が $N$ でない非整数ウェイトと 5 つのウェイト 0 を持つ 2PL、合計を $N$ に正規化したウェイトの
     Science GRM、アンカー・focal 群の潜在分布の推定・5% の欠測を持つ 2 群、潜在分布を推定する FIPC、双因子 2PL（`bfactor()`）。双因子モデルと two-tier モデル（§17.1、§17.2）に
     特別な扱いは要らない。次元縮約した E-step も `counts` で動く。two-tier は行の複製との一致だけで確かめる。推定値、
     対数尤度、AIC、BIC、Oakes の SE が共通の許容誤差内で一致する（VALIDATION.ja.md V34）。
5. **ロバスト標準誤差: クロス積とサンドイッチ（`fit(se="crossprod" | "sandwich")`, V35, #85）**:
   **定義。** 応答パターン $p$（度数 $c_p$）の周辺尤度を
   $L_p(\eta)=\sum_q w_{g(p)q}(\eta)\prod_j P_j(y_{pj}\mid\theta_q;\eta)$、そのスコアを
   $s_p=\nabla_\eta\log L_p(\hat\eta)$ として
   $$B=\sum_p c_p\,s_p s_p^\top,\qquad B_{\mathrm{post}}=B-\nabla^2_\eta\log\pi(\hat\eta),$$
   $$V_{\mathrm{crossprod}}=B_{\mathrm{post}}^{-1},\qquad
     V_{\mathrm{sandwich}}=H^{-1}B_{\mathrm{post}}H^{-1}$$
   とする。$H=-\nabla^2_\eta[\ell(\hat\eta)+\log\pi(\hat\eta)]$ は §4.8 の観測（事後）情報行列で、
   Oakes の恒等式（`information_oakes`、`information_hessian` と同一）で計算する。$B$ は Fisher 情報量の
   勾配外積推定（Berndt, Hall, Hall & Hausman, 1974）、サンドイッチはモデル誤特定のもとでの最尤推定量の
   共分散（Huber, 1967; White, 1982）。独立な単位は受検者で、$c_p$ 回観測されたパターンは同じ項を
   $c_p$ 個寄与するので、圧縮したデータと行を複製したデータで $B$ は一致する。スコアは中心化しない
   （最尤推定値では $\sum_p c_p s_p=0$。mirt も中心化しない）。
   **事前分布。** 事前分布の曲率は、$H$ に加えるのと同じように（§15.17）クロス積にも加える。これで
   `oakes`/`hessian` と `crossprod` は同じ事後情報量の推定になり、情報等式 $B=-\nabla^2\ell$ が成り立てば
   サンドイッチは既存の MAP の共分散 $H^{-1}$ に一致する。mirt と同じ規約（`SE.simple` の
   `info <- Igrad + Iprior` が `"crossprod"`、同じ行列が `"sandwich"` の中央）なので照合できる。尤度の
   スコアだけを使う $H^{-1}BH^{-1}$（罰則付き推定量の反復標本分散。対数凹の事前分布では正しいモデルでも $H^{-1}$ より小さい）は
   提供しない。固定パラメタは $\eta$ に含まれない。群や項目をまたいで共有されるパラメタ（同じ
   `free_id`）のスコアは 1 成分で、出現箇所の和になる。
   **多母集団と潜在分布のパラメタ。** $\eta$ は全群の項目・潜在分布パラメタを持つ。群 $g$ のパターンは
   他の群にしか現れないパラメタについてスコアが 0 なので、特別な処理なしで $B$ は各群のクロス積の和になる。
   **経験ヒストグラム。** `oakes`/`hessian` と同じく（§15.35）、ヒストグラムの重みは推定値に固定する。
   $s_p$ と $H$ は自由な項目パラメタだけの微分で、`vcov` の形は `n_free_items × n_free_items` のまま。
   したがってサンドイッチは、推定されたヒストグラムを与えたときの項目パラメタについてロバストであり、
   ヒストグラムの推定に対してロバストなわけではない。
   **対象外。** 潜在分布が `DavidianCurve`・`NormalMixture` のとき、どちらのオプションも
   `SpecificationError` を出す。mirt はこれらを計算しないので（"No standard error method currently
   supported for Davidian curves"、"Only Oakes and complete SE.types current supported for mixture
   models"）、照合する参照値がない（原則 1）。双因子・two-tier モデル（§17.1、§17.2）も
   `SpecificationError` を出す。これらの尤度は次元縮約（`CompiledProblem.reduction`）で評価するが、下の
   スコアのカーネルは全体のグリッド上の表を使うためである。mirt は `bfactor()` でどちらの種類も計算する
   ので、これは参照値がないのではなく実装が未対応なだけで、あとで照合できる。
   標本ウェイトとクラスタロバスト版は項目 6 で扱う。
   **計算**（`_robust_se.py`。`_core.py` を変更しないよう Core の別モジュールにした）。
   `_fold_pattern_scores` はノード上の表 $\log P_{gjqk}(\eta)$ と $\log w_{gq}(\eta)$ を 1 回だけ評価し、
   `jax.vjp` で線形化する。パターンは `lax.scan` でチャンクごとに処理する。チャンクの各パターンの対数尤度を
   `vmap(jax.grad)` で表について微分し、保存した pullback で各余接ベクトルを $\eta$ に戻して `(B, n_free)` の
   スコアを得て、$\sum c_p s_p s_p^\top$ に足し込む。`(P, n_free)` も `(P, G, J, Q, K)` も作らない。
   チャンクサイズは `chunk × G × Q × (1 + Σ_f J_f K_f (P_f + 1))` が $8\times10^6$ 要素（約 64 MB）以下に
   なる最大値（上限 1024）で、度数 0 のパディング行だけのチャンクは `lax.cond` で飛ばす。微分はすべて
   自動微分。単体テストで `score_sum`（$\sum_p c_p s_p$）を `jax.grad(marginal_loglik)` と、クロス積を
   パターン対数尤度の密な `jax.jacfwd` と照合する。`fit()` はサンドイッチを $H$ の逆行列から NumPy で
   組み立てる（既存の正定値チェックを使う。$H$ が正定値でなければ `FlexpyirtWarning` を出して標準誤差は
   NaN。`crossprod` では同じチェックを $B_{\mathrm{post}}$ に行う。異なるパターン数が自由パラメタ数より
   少ないと特異になる）。
   **`vcov` を使う箇所。** `FitResult.vcov`、`se` 列、デルタ法の表示用 SE（`b_se`・`bk_se`、潜在分布の
   `sd`/`cor` の SE。§15.18）、`link()`（§16.5）は `vcov` を読むので、変更なしで選んだ共分散を使う。
   `FitResult.jsi(method="one_step")` は `vcov` を Newton ステップの観測情報行列の逆行列として使うが、
   $V_{\mathrm{sandwich}}$・$V_{\mathrm{crossprod}}$ はそれに当たらないので、`oakes`・`hessian` 以外の当てはめでは
   `SpecificationError` を出す。
   **オプション名と JSON。** `se` に `"sandwich"`・`"crossprod"` を追加する（mirt の `SE.type` の綴り。
   §15.46 の命名規則に従えば `"cross_product"` で、どちらにするかはオーナーが決める）。JSON の
   `se_method` には同じ文字列を保存する。値の追加だけで保存名は変わらないので `schema_version` は
   上げない（§16.4・§16.7 で潜在分布の種類を追加したときと同じ）。mirt の `"sandwich.Louis"` は $H$ を
   Oakes ではなく Louis (1982) の式で計算するだけの同じ推定量で、どちらの式も観測情報行列を与えるので、
   別のオプションにはしない。

6. **標本ウェイトとクラスタのもとでのロバスト標準誤差（`fit(..., weights=, cluster=, se="sandwich")`, V57, #84, #85）**:
   **重み付きサンドイッチ。** 項目 4 の重み付き推定量は $\sum_i w_i s_i(\hat\eta)=0$（MAP では事前分布の
   勾配を加える）を解く。$s_i=\nabla_\eta\log L_i(\hat\eta)$ は行 $i$ のスコア。標本設計に基づく
   （線形化による）共分散は（Binder, 1983; Skinner, 1989; Asparouhov, 2005）
   $$V_{\mathrm{sandwich}}=H_w^{-1}B_wH_w^{-1},\qquad
     B_w=\sum_i w_i^2\,s_i s_i^\top-\nabla^2_\eta\log\pi(\hat\eta),\qquad
     H_w=-\nabla^2_\eta\big[\ell_w(\hat\eta)+\log\pi(\hat\eta)\big].$$
   同じ群で同じパターンの行はスコアが等しいので、$c^{(2)}_p=\sum_{i:\,y_i=p}w_i^2$ として
   $B_w=\sum_p c^{(2)}_p s_p s_p^\top-\nabla^2\log\pi$。$w_i=1$ なら項目 5 に一致する。事前分布がなければ、
   すべてのウェイトを同じ定数倍しても $V_{\mathrm{sandwich}}$ は変わらない（$H_w$ は $k$ 倍、$B_w$ は $k^2$ 倍）。
   事前分布の曲率は項目 5 と同じく中央の行列に加える（mirt の規約。事前分布があると、MAP 推定値そのものと
   同様に、行列はウェイトの尺度に依存する。項目 4）。
   **mirt の重み付きサンドイッチとは異なる。** mirt 1.48 は `SE.type = "sandwich"`（と `"crossprod"`）の中央の
   行列をパターン度数 `Data$Freq` から作り、`survey.weights` のときそれはウェイトの和である（`dpars.cpp` の
   `computeInfo`: `add2outer(Igrad, grad, rs(g, pat))`）。したがって中央の行列は $\sum_i w_i s_i s_i^\top$
   で、度数ウェイトのクロス積である。ウェイトを $k$ 倍すると mirt のサンドイッチは $1/k$ 倍になるので、
   標本設計に基づく分散ではない（mirt の `estfun.AllModelClass` の説明自身が、その行列を再現するには
   スコアに $\sqrt{w_i}$ を掛けるよう書いている）。決定: Binder (1983) に従う。そのため照合（V57）では、
   (a) 重み付きのスコアを `survey.weights` 付きの mirt の `SE.type = "crossprod"`（下のとおり定義は
   flexpyirt と同じ）と、(b) 標本設計に基づくサンドイッチとクラスタ版を、mirt の重み付き Oakes 共分散
   （ブレッド）と `numDeriv` による個人ごとのスコアから R で計算した値と比べる。
   **ウェイトつきの `crossprod`。** `se="crossprod"` は $c_p=\sum_{i:\,y_i=p}w_i$ として
   $\sum_p c_p s_p s_p^\top-\nabla^2\log\pi$ の逆行列を返す（mirt の定義）。情報行列等式を通じて重み付き
   対数尤度の情報行列を推定するので、`oakes`・`hessian` と同じく度数ウェイトのときだけ正しい分散であり、
   使用は認めて同じ `FlexpyirtWarning` を出す（$B_w^{-1}$ は重み付きスコアの分散の逆行列で、$\hat\eta$ の
   分散ではないので、そもそも分散にならない）。
   **クラスタロバストなサンドイッチ。** `fit(..., cluster=labels)` は行ごとに 1 つのラベルを受け取る
   （`group=` と同じく配列風: NumPy 配列、リスト、pandas / polars の Series。ラベルはハッシュ可能なら何でも
   よい。列名は受け付けない。欠損ラベル（NaN / None）は `SpecificationError`）。クラスタ（たとえば学校）内の
   行のスコアを合計してから外積を取る:
   $$u_c=\sum_{i\in c}w_i s_i,\qquad
     B_{\mathrm{cl}}=\frac{G}{G-1}\sum_{c=1}^{G}u_c u_c^\top-\nabla^2_\eta\log\pi(\hat\eta),\qquad
     V=H_w^{-1}B_{\mathrm{cl}}H_w^{-1}$$
   （`weights` がなければ $w_i=1$）。クラスタを、1 つの層から復元抽出された独立な第一次抽出単位として扱う
   （Binder, 1983; Williams, 2000）。
   **小標本補正: 決定 $G/(G-1)$。** 復元抽出の第一段の分散推定量の係数（Binder, 1983。R の survey
   パッケージの `svyrecvar` は層ごとに $n_h/(n_h-1)$ で、ここでは層は 1 つ）であり、Stata の
   最尤推定量に対する `vce(cluster)` の係数でもある。これがないと推定量は $(G-1)/G$ だけ下に偏り、学校数が
   数十のときに効く。線形回帰版の $(N-1)/(N-K)$ は使わない。スコアは中心化しない（項目 5 と同じ。最尤推定値
   では $\sum_c u_c=0$）。帰結: 1 クラスタ 1 行なら $B_{\mathrm{cl}}$ はクラスタなしの $B_w$ の $N/(N-1)$ 倍で
   あり（単体テストで確認）、一致はしない。クラスタなしのサンドイッチには係数を付けず、ウェイトなしの mirt と
   一致させたままにする。
   **範囲。** 層、有限母集団修正、多段抽出には対応しない（1 段、クラスタが PSU）。多群モデルでクラスタが
   群をまたいでもよい。クラスタは（ウェイト 0 の行をラベルごと除いたあとで）2 つ以上必要で、そうでなければ
   `SpecificationError`。`weights=` なしの `cluster=` は認める。`se` が `"sandwich"` 以外で `cluster=` を
   渡すと `SpecificationError`（ほかの方法はクラスタを使わない）。項目 5 と同じく、`DavidianCurve`、
   `NormalMixture`、双因子・two-tier モデルは対象外（`SpecificationError`）。
   **計算**（`_robust_se.py`）。クラスタなし: 同じパターンのまま `counts` を $c^{(2)}_p$ に置き換えた
   `CompiledProblem` のコピーで `score_cross_product` を使う。クラスタあり: 行を（群、クラスタ、パターン）で
   圧縮し（`compress_patterns(..., cluster=)`。高々 $N$ 行で、§4.1 と同じくパディングする）、度数は
   ウェイトの和とする。`score_cluster_cross_product` は同じパターンのチャンク畳み込み
   （`_fold_pattern_scores` は度数と一緒にパターンごとの整数ラベルもチャンクに分けるようにした）で
   `(G, n_free)` の行列 $U$ を `U.at[cluster].add(c_p s_p)` で積み上げ、$U^\top U$ を返す。複数のクラスタに
   現れるパターンはクラスタごとに 1 回ずつ微分するので、コストは高々圧縮しないデータと同じ。$G$ は `jit`
   の静的引数（クラスタ数ごとに 1 回コンパイルする）。
   **ウェイトつきの既定: 決定、`"oakes"` のまま。** `se` の既定をほかの引数によって変えない。`"oakes"` は
   mirt の `survey.weights` と照合済みで、すべての潜在分布と双因子・two-tier モデルで使える唯一の方法である。
   項目 4 の `FlexpyirtWarning` は `se="sandwich"` を勧めるようにし、`"sandwich"` では出さない。オーナーに
   残す選択肢: `weights` か `cluster` があるときの既定を `"sandwich"` にする。
   **結果と JSON。** `FitResult._n_clusters` はクラスタ数（`cluster=` なしでは `None`）で、`summary()` は
   `sandwich (cluster-robust, G clusters)` と表示する。`schema_version` 9 で省略可能な最上位キー
   `n_clusters`（2 以上の整数。`se_method` が `"sandwich"` のときだけ）を追加する。バージョン 8 以下の
   ファイルでは拒否し、それらのファイルは引き続き読める。ラベルそのものは保存しない（ウェイトやデータと
   同じ）。`vcov` を使う箇所（`se` 列、デルタ法の表示用 SE、`link()`）は変更なしで選んだ共分散を使う
   （項目 5）。`jsi(method="one_step")` は引き続き `oakes` か `hessian` を要求する。
   **照合（V57）**: `validation/r/v57_weighted_cluster_se_reference.R`（GitHub の mirt 1.48.5、`survey.weights`、
   TOL $=10^{-10}$）。学校を模した 2PL（$\theta$ に学校効果）で不均等なウェイト、および群をまたぐクラスタを
   持つアンカーつき 2 群 2PL。参照値のサンドイッチは、mirt の Oakes 共分散と個人ごとのスコア（mirt の
   グリッド上の個人ごとの周辺対数尤度の `numDeriv::jacobian`。`estfun.AllModelClass` と照合）から R で
   計算し、クラスタ版では学校ごとに合計する。

## 18. 合計得点分布のカーネル、情報関数と信頼性（M7）

1. **Poisson 二項分布のカーネルとしての Lord–Wingersky 再帰（`summed_score_distribution`、V36）**:
   **計算するもの。** $\theta$ を与えると、項目得点 $X_j\in\{0,\dots,K_j-1\}$ はカテゴリ確率
   $P_{jk}(\theta)$ をもつ独立な変数になる。カーネルは合計得点 $S=\sum_jX_j$ の分布
   （$s=0,\dots,S_{\max}=\sum_j(K_j-1)$）を返す。2 値項目なら $S$ は独立で同一でない Bernoulli 変数の
   和、つまり成功確率 $p_j(\theta)$ の **Poisson 二項分布**である（González, Wiberg & von Davier,
   2016）。多値項目なら、独立なカテゴリ得点の和の分布になる。Lord–Wingersky (1984) の再帰（多値項目は
   Thissen, Pommerich, Billeaud & Williams, 1995）は、この分布を直接たたみ込みで求める算法で、
   Poisson 二項分布の文献でいう再帰式「RF」（Hong, 2013）と同じものである。
   **API（決定、オーナー 2026-11-25）。** `summed_score_distribution(probs, *, method="recursion",
   log=False)`。`probs` の形は `(..., J, K)`: $J$ 項目のカテゴリ確率で、各行の和は 1、カテゴリ数が
   $K$ より少ない項目は 0 で埋める。先頭の軸（求積節点、受検者など）はバッチ軸。結果の形は
   `(..., J(K-1)+1)` で、その項目集合の最大得点を超える得点の確率は 0 になる。関数は純粋な JAX の
   カーネルで、どの方法でも `jit`・`vmap`・自動微分が通る。値の検査はしない（`jit` の中から呼ばれると
   検査できないため）。検査するのは形と `method` だけ（`SpecificationError`）。
   **方法。**
   - `"recursion"`（既定、厳密）: $L_j(s)=\sum_kL_{j-1}(s-k)P_{jk}$、$L_0(0)=1$ を、固定長ベクトル上の
     項目についての `lax.scan` で計算する。バッチ要素あたり $O(JKS_{\max})$。すべての項が非負なので
     桁落ちがなく、各確率の相対誤差は裾も含めて数 ulp の $J$ 倍程度。`log=True` では対数空間で再帰する:
     $\log L_j(s)=\operatorname{logsumexp}_k[\log L_{j-1}(s-k)+\log P_{jk}]$。通常の再帰では 0 に
     アンダーフローする、倍精度の最小値（$\approx10^{-308}$）より小さい裾の確率も保てる（長いテスト、
     極端な $\theta$）。
   - `"fft"`（丸め誤差の範囲で厳密）: 特性関数の離散フーリエ変換（DFT-CF; Hong, 2013）。
     $\omega_l=2\pi l/(S_{\max}+1)$ で $\varphi(\omega_l)=\prod_j\sum_kP_{jk}e^{i\omega_lk}$ を求め、
     $P(S=s)=\frac1{S_{\max}+1}\sum_l\varphi(\omega_l)e^{-i\omega_ls}$ をバッチ化した FFT 1 回で計算する。
     誤差は確率の大きさによらず**絶対誤差**で約 $10^{-16}$。$\sim10^{-15}$ より小さい確率には正しい桁が
     ない（丸めで負になった値は 0 に切り上げる）。裾が効く用途（S-$X^2$、極端な得点の対数尤度）には
     使ってはならない。`log=True` は結果の対数をとるだけ。
   - `"normal"`・`"refined_normal"`・`"poisson"`（近似。2 値項目 $K=2$ のみ。それ以外の $K$ は
     `SpecificationError`。R の参照があるのが 2 値の場合だけのため）: $\mu=\sum_jp_j$、
     $\sigma^2=\sum_jp_j(1-p_j)$、$\gamma=\sigma^{-3}\sum_jp_j(1-p_j)(1-2p_j)$ として、連続修正つきの
     正規近似は $P(S\le s)\approx\Phi(x)$、$x=(s+0.5-\mu)/\sigma$。精密化正規近似は
     $P(S\le s)\approx G(x)$、$G(x)=\Phi(x)+\gamma(1-x^2)\phi(x)/6$ を $[0,1]$ に切り詰めたもの
     （Volkova, 1996; Hong, 2013）。$s$ の確率は隣り合う値の差なので、和がちょうど 1 になるとは
     限らない。Poisson 近似は $P(S=s)\approx e^{-\mu}\mu^s/s!$（Le Cam, 1960）で、全変動距離の誤差は
     高々 $\sum_jp_j^2$。すべての $p_j$ が小さいときにだけ役に立つ。近似の計算量は $O(J+S_{\max})$ で、
     任意で使える高速な経路という位置づけ。flexpyirt の内部では使わない。
   **再利用。** `_itemfit.lord_wingersky`（S-$X^2$）は同じカーネルを呼ぶようにする。V15 の参照値は
   変わらない。合計得点 EAP と IRT 観測得点等化もこれを使う（#82）。
   **精度と速度の実測**は VALIDATION.md（V36）に記録する。

2. **情報関数・期待得点・信頼性・合計得点 EAP（#82、V37）**:
   **範囲。** 1 次元モデル（単一群・多母集団）。多次元モデルの情報行列と方向別の情報量は項目 3 で扱う。
   信頼性と合計得点の関数は、多次元モデルでは `SpecificationError`。
   **API（決定、オーナー 2026-11-25）。** `link()` や `dimensionality()` と同じく、推定結果を第 1 引数に
   とるモジュール関数にする: `item_information(res, theta, *, group=None)`、
   `test_information(res, theta, *, group=None)`、`expected_score(res, theta, *, group=None)`、
   `reliability(res, data=None, *, group=None, item_names=None)`、`summed_score_table(res)`、および
   `FitResult.score(data, method="EAPsum")`。$\theta$ の関数 3 つは `theta` をインデックスにした
   DataFrame を返す（`.plot()` でそのまま曲線になる）。多母集団モデルでは `group=`（群名）が必須
   （項目が群で異なりうるため）。`reliability()` と `summed_score_table()` は、多母集団モデルでは
   `item_fit()` と同じく先頭に `group` 列を付けて群ごとの行（ブロック）を返す。`reliability()` の
   `group=` は `score()` と同じく `data` の各行の群ラベル。
   **項目情報量・テスト情報量。** すべての項目族について、項目カーネルのカテゴリ対数確率を JAX で
   自動微分して求める（導関数は手書きしない。§15.24 の WLE と同じ式）:
   $$I_j(\theta)=\sum_{k=0}^{K_j-1}P_{jk}(\theta)\Big(\frac{\partial\log P_{jk}(\theta)}{\partial\theta}\Big)^2,\qquad
   I(\theta)=\sum_jI_j(\theta),\qquad \mathrm{SE}(\theta)=I(\theta)^{-1/2}$$
   （Birnbaum, 1968; Samejima, 1969）。mirt の `iteminfo()` は、代数的に等しい
   $\sum_k[(P'_{jk})^2/P_{jk}-P''_{jk}]$（$\sum_kP''_{jk}=0$）を手書きの導関数で計算する。
   `item_information` は項目ごとに 1 列、`test_information` は `information` と `se`（$\theta$ の
   有効推定量の条件付き測定標準誤差）の 2 列。
   **期待得点。** 項目ごとの $E_j(\theta)=\sum_kk\,P_{jk}(\theta)$ と、テスト特性曲線
   $T(\theta)=\sum_jE_j(\theta)$（列 `total`。`total` という名前の項目があれば
   `SpecificationError`）。カテゴリの得点はデータのコードと同じ $0,\dots,K_j-1$ で、観測された最小
   カテゴリが 0 のときの mirt の `expected.item()` / `expected.test()` に一致する。
   **周辺信頼性。** 潜在分布が $N(\mu_g,\sigma_g^2)$、テスト情報量が $I_g$ の群 $g$ について
   $$\bar\rho_g=\int\frac{\sigma_g^2I_g(\theta)}{\sigma_g^2I_g(\theta)+1}\,\phi(\theta;\mu_g,\sigma_g^2)\,d\theta .$$
   誤差分散 $1/I(\theta)$ の得点の条件付き信頼性 $\sigma^2/(\sigma^2+I(\theta)^{-1})$ を潜在分布で
   平均したもの（Green, Bock, Humphreys, Linn & Reckase, 1984; Thissen & Wainer, 2001）。mirt の
   `marginal_rxx()` が計算するのは $\int\frac{I(\theta)}{I(\theta)+\sigma^2}\phi(\theta;0,1)\,d\theta$
   で、$\mu=0$、$\sigma^2=1$（既定の識別をした単一群モデルはすべて）なら同じ値になるが、それ以外の
   $(\mu,\sigma^2)$ では推定された密度で積分しておらず、潜在尺度の線形変換に対して不変でもない。
   flexpyirt の定義は不変である: $\theta^*=(\theta-\mu)/\sigma$ とすると情報量は
   $I^*(\theta^*)=\sigma^2I(\theta)$ で、$\bar\rho$ は $\int I^*/(I^*+1)\,\phi(\theta^*)\,d\theta^*$ になる。
   そこで $\sigma^2\ne1$ や $\mu\ne0$（標準でない固定の `Normal`、多母集団モデルの焦点群）の参照値は、
   **標準化した等価モデル**（$a^*=a\sigma$、$d^*=d+a\mu$、潜在分布 $N(0,1)$）に対する mirt の
   `marginal_rxx()` と、mirt の `testinfo()` を使って上の式を直接 `integrate()` した値にする。
   積分は推定に使った求積ではなく専用の格子で評価する: $\mu_g\pm8\sigma_g$ 上の等間隔 801 点、重みは
   $\propto\phi$（矩形則）。被積分関数は解析的で、正規の重みは両端で消えるので、この則は幾何級数的に
   収束する（打ち切り $2\Phi(-8)\approx10^{-15}$）。結果はモデルの推定に使った求積に依存しない。mirt は
   R の既定の許容誤差（`rel.tol` $\approx1.2\times10^{-4}$）で `integrate()` を呼ぶので、参照値には
   `rel.tol = 1e-12` での再計算も保存する。
   **経験的信頼性。** `data` の受検者の EAP 得点 $\hat\theta_i$ と事後 SD $\mathrm{SE}_i$
   （`score(method="EAP")`、推定に使った格子上）から
   $$\hat\rho=\frac{s^2_{\hat\theta}}{s^2_{\hat\theta}+\overline{\mathrm{SE}^2}},\qquad
   s^2_{\hat\theta}=\frac1{N-1}\sum_i(\hat\theta_i-\bar{\hat\theta})^2,\quad
   \overline{\mathrm{SE}^2}=\frac1N\sum_i\mathrm{SE}_i^2 .$$
   mirt の `empirical_rxx()`（既定の `T_as_X = FALSE`）と同じ。EAP 得点の分散が真の得点の分散を、
   事後分散の平均が誤差分散を推定し、その和が $\sigma^2$ を推定する（Thissen & Wainer, 2001）。
   多母集団モデルでは群ごとに、その群の受検者から計算する（mirt は `multipleGroup` の全受検者を
   まとめて計算する。群ごとの値は、その群の行に対する `empirical_rxx()` に等しい）。欠測のある行も
   通常どおり採点して含める（mirt と同じ）。受検者が 2 人未満の群は NaN。`reliability(res)` は列
   `marginal` を返し、`data` を渡すと `empirical` が加わる。
   **合計得点 EAP**（Thissen, Pommerich, Billeaud & Williams, 1995）。推定に使った求積節点 $\theta_q$ と
   潜在重み $w_{gq}$（EM が積分に使う重み）、および `summed_score_distribution`（項目 1、厳密な再帰）で
   求めた $L_g(s\mid\theta_q)$ から
   $$P_g(s)=\sum_qL_g(s\mid\theta_q)w_{gq},\qquad
   \hat\theta_g(s)=\frac{\sum_q\theta_qL_g(s\mid\theta_q)w_{gq}}{P_g(s)},\qquad
   \mathrm{SD}_g(s)=\Big(\frac{\sum_q(\theta_q-\hat\theta_g(s))^2L_g(s\mid\theta_q)w_{gq}}{P_g(s)}\Big)^{1/2}.$$
   `summed_score_table(res)` は $s=0,\dots,\sum_j(K_j-1)$ について `score`・`theta`・`se`・
   `probability`（$P_g(s)$、モデルが含意する合計得点分布）を返す。mirt の
   `fscores(method = "EAPsum", full.scores = FALSE)` は同じ表で、`expected` $=N\,P(s)$。観測度数と
   $X^2$ はデータが必要なので再現しない。$P_g(s)$ が 0 にアンダーフローした得点の `theta` と `se` は
   NaN。`score(data, method="EAPsum")` は、各受検者の合計得点をその受検者の群の表で引く。
   **欠測のあるパターン**: 1 つでも欠測のある受検者の `theta` と `se` は NaN にする。観測された項目だけの
   合計得点は表の尺度に乗らないため。mirt の `fscores(method = "EAPsum", full.scores = TRUE)` も
   同じ（`NA`）。観測された項目だけの部分テストで採点する方式（欠測パターンごとに表を作る）は
   入れていない。
   **潜在分布。** 情報量と期待得点は潜在分布を使わないので、1 次元モデルならどれでも使える。信頼性・
   合計得点の表・EAPsum 採点は、`Normal` の潜在分布（平均・分散は任意、単一群と多母集団）でのみ照合
   している。`EmpiricalHistogram`・`DavidianCurve`・`NormalMixture` は `SpecificationError`
   （推定された非正規の密度に対応するものが mirt の `marginal_rxx()` になく、mirt の EAPsum は既定で
   正規の事前分布を使うため）。
   **`FitResult` に新しく保存するものはない。** `schema_version` は変えない。
   **一致の実測値**は VALIDATION.md（V37）に記録する。

3. **多次元モデルの情報行列と方向別の情報量（#82、V43）**:
   **範囲。** `with_factors` による確認的モデル（2–3 因子、交差負荷を含む任意の負荷パターン）、
   bifactor モデル（`with_bifactor`）と two-tier モデル（`with_two_tier`）。単一群と多母集団。
   `item_information`・`test_information`・`expected_score` がこれらを受け付け、新しい
   `information_matrix` が行列そのものを返す。`reliability`・`summed_score_table`・
   `score(method="EAPsum")` は 1 次元のまま（多次元の合計得点 EAP や合成得点の周辺信頼性は別の問題で、
   mirt の参照値もない）。
   **情報行列。** $\boldsymbol\theta\in\mathbb R^D$ について、項目 $j$ の Fisher 情報行列とテスト情報行列は
   $$\mathbf I_j(\boldsymbol\theta)=\sum_{k=0}^{K_j-1}P_{jk}(\boldsymbol\theta)\,
     \nabla_{\boldsymbol\theta}\log P_{jk}(\boldsymbol\theta)\,
     \nabla_{\boldsymbol\theta}\log P_{jk}(\boldsymbol\theta)^\top,\qquad
     \mathbf I(\boldsymbol\theta)=\sum_j\mathbf I_j(\boldsymbol\theta)$$
   （Reckase, 2009, 5 章）。項目 2 と同じく項目カーネルのカテゴリ対数確率の前進モード自動微分で求め、
   今度は $D$ 個の座標すべてで微分する（`jax.jacfwd` が $K_j\times D$ のヤコビ行列を返す）。組み込みの
   項目族ではどれも $P_{jk}$ が $\boldsymbol\theta$ に $\mathbf a_j^\top\boldsymbol\theta$ を通してだけ
   依存するので、$\mathbf I_j=c_j(\boldsymbol\theta)\,\mathbf a_j\mathbf a_j^\top$ は階数 1 になる。
   コードはこの性質を使わない（利用者定義のカーネルが満たすとは限らない）。1 次元モデルでは $D=1$ で、
   行列は項目 2 のスカラーそのもの。コードの経路は 1 つ。bifactor と two-tier モデルでは、カーネルを
   $D$ 次元ベクトル全体で評価する。§17 の次元縮約は $\boldsymbol\theta$ についての積分だけの話で、
   ここでは関係しない。
   **方向別の情報量。** 単位ベクトル $\mathbf u$（$\|\mathbf u\|=1$）の方向について
   $$I_{j,\mathbf u}(\boldsymbol\theta)=\mathbf u^\top\mathbf I_j(\boldsymbol\theta)\mathbf u,\qquad
     I_{\mathbf u}(\boldsymbol\theta)=\mathbf u^\top\mathbf I(\boldsymbol\theta)\mathbf u$$
   （Reckase & McKinley, 1991; Ackerman, 1994）。$\boldsymbol\theta$ が $\mathbf u$ に沿って動くときの
   情報量である。mirt の `iteminfo(..., degrees = )` / `testinfo(..., degrees = )` は各軸との角度
   $\alpha_m$ をとり、正規化せずに $u_m=\cos\alpha_m$ を使う。flexpyirt は方向ベクトルをとって
   **正規化する**ので、角度が整合していれば（$\sum_m\cos^2\alpha_m=1$）両者は一致し、mirt の角度は
   `direction=np.cos(np.radians(degrees))` にあたる。
   **API（決定、2026-11-26）。**
   - 多次元モデルの `theta` は `(T, D)` の配列様のもの、または列がちょうど因子名である DataFrame
     （順序は任意で、モデルの順に並べ替える）。長さ $D$ の 1 次元配列は 1 点を表す。1 次元モデルは
     項目 2 の 1 次元の `theta` のまま。結果のインデックスは、水準名が因子名の `MultiIndex`（1 次元
     モデルではこれまでどおり名前 `theta` のインデックス）。
   - `item_information(res, theta, *, direction=None, group=None)` と
     `test_information(res, theta, *, direction=None, group=None)`: 多次元モデルでは `direction`
     （1 次元、長さ $D$、有限、0 でない。正規化する）が**必須**。自然な既定の方向がないため（mirt も
     `degrees` を必須にしている）。列はそれぞれ項目ごとに 1 列、`information` と `se`。1 次元モデルでは
     `direction` は `None` でなければならない。1 回の呼び出しで方向は 1 つ。複数の方向は複数回呼ぶ。
   - `test_information` の `se` は $\sqrt{\mathbf u^\top\mathbf I(\boldsymbol\theta)^{-1}\mathbf u}$、
     つまり合成値 $\mathbf u^\top\boldsymbol\theta$ の ML 推定量の漸近的な条件付き標準誤差で、$D=1$ では
     $I(\theta)^{-1/2}$ になる。$I_{\mathbf u}^{-1/2}$ ではない（こちらは $\mathbf u$ に直交する座標が既知の
     ときの標準誤差）。両者が一致するのは $\mathbf u$ が $\mathbf I$ の固有ベクトルのときだけ。
     $\mathbf I(\boldsymbol\theta)$ が数値的に特異な（最小固有値が最大固有値の $D\varepsilon$ 倍
     以下。$\varepsilon$ は倍精度の機械イプシロン。たとえば一次独立な傾きベクトルが因子数より少ない）
     点では、1 次元で $I=0$ のときと同じく `se` は $+\infty$。項目の行列は $(\mathbf M+\mathbf M^\top)/2$
     で対称化し、厳密に対称にする。**mirt とは異なる**: mirt の `testinfo()` に SE はないが、2・3 因子モデルの
     `plot(type = "SE")` / `type = "infoSE"` は $1/\sqrt{I_{\mathbf u}}$（`1/sqrt(testinfo(x, Theta, degrees = ))`、
     上の「他の座標が既知」の値）を描く。flexpyirt は推定可能な量の標準誤差であり $D=1$ で 1 次元の SE に一致する
     合成値の SE を返す。$1/\sqrt{I_{\mathbf u}}$ は同じ DataFrame の `1 / np.sqrt(information)`。参照値は R で
     mirt の項目情報行列の和を逆行列にして作る。
   - `information_matrix(res, theta, *, item=None, group=None)` は形 `(T, D, D)` の NumPy 配列を返す:
     テスト情報行列、または `item=`（項目名）を与えればその項目の行列。DataFrame ではなく配列にするのは、
     点ごとの $D\times D$ 行列には引きやすい平らな配置がないため。行と列は推定したモデルの `Model.factor_names` の順。
     1 次元モデルでは `(T, 1, 1)`。mirt の `iteminfo(..., multidim_matrix = TRUE)`（点ごと）にあたり、
     テストはその項目についての和。
   - `expected_score(res, theta, *, group=None)`: $E_j(\boldsymbol\theta)=\sum_kk\,P_{jk}(\boldsymbol\theta)$
     と `total`。項目 2 と同じで、`theta` が多次元になるだけ。$D$ 列の `Theta` を与えた mirt の
     `expected.item()` / `expected.test()` にあたる。
   **`FitResult` に新しく保存するものはない。** `schema_version` は変えない。
   **一致の実測値**は VALIDATION.md（V43）に記録する。

4. **カット得点による分類の正確さと一貫性（#107, V52）**:
   **何を計算するか。** カット得点 $c_1<\dots<c_C$ のあるテストは受検者を $H=C+1$ 個の順序づいた
   カテゴリ $h=0,\dots,C$ に分ける。値がカット以上ならそのカットより上なので、値 $v$ のカテゴリは
   $h(v)=\#\{k: v\ge c_k\}$。1 回の実施と推定済みモデルから、観測されたカテゴリが真のカテゴリに一致する
   確率を**分類の正確さ**（accuracy）、独立な平行測定 2 回のカテゴリが一致する確率を**分類の一貫性**
   （consistency）として求める（Lee, 2010; Rudner, 2001, 2005）。
   **条件つきカテゴリ確率。** 真の値 $\theta$ において:
   - **Lee (2010)**（`method="lee"`、カットは合計得点上）。観測カテゴリは合計得点 $S$ で決まり、その
     条件つき分布は項目 1 の Lord–Wingersky の尤度 $L(s\mid\theta)$（厳密な漸化式、全項目モデル）:
     $P_h(\theta)=\sum_{s:\,h(s)=h}L(s\mid\theta)$。真のカテゴリは期待合計得点（真の得点）
     $\tau(\theta)=\sum_j\sum_kk\,P_{jk}(\theta)$ のカテゴリ $t(\theta)=h(\tau(\theta))$。整数でない
     カット $c$ では $s\ge\lceil c\rceil$ が上になる（cacIRT と同じ）。
   - **Rudner (2001, 2005)**（`method="rudner"`、カットは $\theta$ 上）。推定値を
     $\hat\theta\sim N(\theta,\mathrm{SE}(\theta)^2)$、$\mathrm{SE}(\theta)=I(\theta)^{-1/2}$（項目 2 の
     テスト情報量）とし、
     $P_h(\theta)=\Phi\big((c_{h+1}-\theta)/\mathrm{SE}\big)-\Phi\big((c_h-\theta)/\mathrm{SE}\big)$
     （$c_0=-\infty$、$c_H=\infty$）。真のカテゴリは $t(\theta)=h(\theta)$。
   **真の値についての積分。** 点 $\theta_n$ と重み $w_n$（$\sum_nw_n=1$）で:
   - **D 法**（`data=None`; Lathrop & Cheng, 2013）: 推定に使った求積点と、その群の推定された潜在分布の
     重み（EM が積分に使う重みなので潜在分布の種類を問わない。R の参照は `Normal` のみ）。
   - **P 法**（`data` を与える）: 群の受検者の推定値 $\hat\theta_i$
     （`score(data, method=score_method)`、既定 `"EAP"`）を真の値とみなし、重みは各 $1/N_g$。
     Rudner の SE は採点の SE ではなく情報量からの $I(\hat\theta_i)^{-1/2}$（Rudner, 2005 と cacIRT に
     同じ）。有限でない推定値（極端なパターンの ML）は `SpecificationError`。
   **指標。** すべて 2 つの $H\times H$ 表から求める:
   $$A_{tk}=\sum_nw_n\,[t(\theta_n)=t]\,P_k(\theta_n),\qquad
   B_{hk}=\sum_nw_nP_h(\theta_n)P_k(\theta_n)$$
   （（真, 観測）カテゴリの同時分布と、独立な 2 回の実施のカテゴリの同時分布）。正確さ
   $\gamma=\sum_hA_{hh}$、一貫性 $\phi=\sum_hB_{hh}$、一貫性の Cohen (1960) の κ
   $\kappa=(\phi-\phi_c)/(1-\phi_c)$、$\phi_c=\sum_hp_h^2$、$p_h=\sum_kB_{hk}$（Lee, 2010）。
   $\theta_n$ での条件つき指標は $\gamma(\theta_n)=P_{t(\theta_n)}(\theta_n)$ と
   $\phi(\theta_n)=\sum_hP_h(\theta_n)^2$。カテゴリ $h$ ごとに: `true_proportion` $\sum_kA_{hk}$、
   `proportion` $p_h$、`accuracy` $A_{hh}/\sum_kA_{hk}$（真が $h$ のとき観測も $h$）、`consistency`
   $B_{hh}/p_h$（1 回目が $h$ のとき 2 回目も $h$）。分母が 0 なら NaN。カット $c_k$ ごと（「$c_k$
   未満」と「$c_k$ 以上」の 2 分割）: その 2 分割の正確さ・一貫性・κ（$A$ と $B$ のブロックの和）、
   `false_positive` $\sum_{t<k\le h}A_{th}$（真は下、観測は上）、`false_negative`
   $\sum_{h<k\le t}A_{th}$。カットが 1 つならカットごとの指標と全体の指標は一致する。これらは cacIRT の
   "Marginal"（カットごと）と "Simultaneous"（全体）の指標。κ・偽陽性/偽陰性率・カテゴリごとの指標は
   cacIRT になく、R での独立な再計算で照合する。
   **尺度。** `scale=None` は方法の本来の尺度。`method="lee", scale="theta"` は各カットをテスト特性
   曲線で写す（$c^S_k=\tau(c_k)$）。`method="rudner", scale="summed_score"` はその逆
   （$c^\theta_k=\tau^{-1}(c_k)$、$[-40, 40]$ での二分法。$\tau$ が単調増加であること（名義反応以外の
   項目モデルでは成り立つ）と $\tau(-40)<c_k<\tau(40)$ が必要）。多母集団モデルでは変換後のカットが
   群で異なり、`by_cut` に出す（`summed_score_cut` / `theta_cut`）。
   **離散化（D 法）。** D 法は求積点上、つまり EM が扱う離散の潜在分布で積分する（cacIRT も与えた
   求積点で同じことをする）。一貫性は $\theta$ について滑らかで、61 点なら連続な潜在分布の積分と
   $10^{-10}$ 程度で一致する。正確さは $t(\theta)$ が変わるところで跳ぶので、連続な積分との差は
   求積点の間隔の程度になる（61 点・$[-6,6]$・5 項目のテストで最大 0.008、VALIDATION V52）。
   EH を含むどの潜在分布も同じ扱いにするため、専用の細かい格子ではなく推定時の格子で報告する。
   細かい `Quadrature` か P 法で対処する。
   **カットの検査。** 有限で狭義単調増加。合計得点上では $0<c_k\le S_{\max}$ で、$\lceil c_k\rceil$ が
   互いに異なること（同じなら観測カテゴリが空になる）。違反は `SpecificationError`。
   **API（決定。オーナーが #107 の提案を承認）。**
   `classification_accuracy(res, *, cut_scores, method="lee", scale=None, data=None, group=None,
   item_names=None, score_method="EAP") -> ClassificationResult`。1 次元モデルのみ。
   `ClassificationResult` は DataFrame `summary`（`accuracy`・`consistency`・`kappa`、群ごとに 1 行）、
   `by_category`、`by_cut`、`conditional`（求積点または受検者ごと: `theta`・`weight`・
   `true_category`・`accuracy`・`consistency`、Lee では `true_score`、Rudner では `se` も）、
   `accuracy_table`（$A$、行が真・列が観測）と `consistency_table`（$B$）を持つ。多母集団の結果には
   先頭に `group` 列（表は `(group, category)` の索引）がつく。float のプロパティ `accuracy`・
   `consistency`・`kappa` は単一群の結果用で、それ以外では `SpecificationError`。多母集団モデルでは
   群ごと（その群の項目パラメタと潜在分布）に指標を出す。`data` を与えたとき受検者のいない群は省く。
   **カーネル。** `_classification.py` に純粋な JAX 関数（両方法のカテゴリ確率、表 $A$ と $B$）を置き、
   派生する指標は小さな $H\times H$ 表から外側で NumPy で計算する。
   **範囲外。** 観測得点だけを使うモデルを仮定しない方法（Livingston & Lewis, 1995; Hanson & Brennan,
   1990）、合成得点、指標の標準誤差、多次元モデル。
   **`FitResult` に新しく保存するものはない。** `schema_version` は変えない。
   **一致の実測値**は VALIDATION.md（V52）に記録する。

## 19. 多次元尺度リンキング（M6）

1. **確認的多次元モデルのリンキング（`link(..., transformation=)`、V40、#78）**:
   `link()`（§16.5）は、`Model.with_factors` で宣言した同じ因子数 $D \in \{2, 3\}$ の 2 つの推定結果も受け付ける
   （直積格子。双因子・two-tier は拒否する）。因子は位置で対応させ、`source` の第 $m$ 因子を `target` の第 $m$ 因子に写す。
   **変換。** `source` の尺度を $\boldsymbol\theta^* = \mathbf A\boldsymbol\theta + \boldsymbol\beta$
   （$\mathbf A$ は正則な $D \times D$ 行列）で `target` の尺度へ写す（Oshima, Davey & Lee, 2000; Li & Lissitz, 2000）。
   $\boldsymbol\theta = \mathbf A^{-1}(\boldsymbol\theta^* - \boldsymbol\beta)$ を線形予測子
   $\mathbf a^\top\boldsymbol\theta + d$ に代入すると、どのカーネルでも
   $$\mathbf a^* = \mathbf A^{-\top}\mathbf a, \qquad d_k^* = d_k - m_k\,\mathbf a^{*\top}\boldsymbol\beta$$
   となる。$m_k$ はカテゴリ $k$ における線形予測子の係数で、1（2PL/Rasch、3PL/4PL、GRM）、$k$（GPCM/PCM）、
   $\mathrm{ak}_k$（名義、$\mathrm{ak}_{K-1} = K-1$）。漸近線と名義モデルのスコアリング係数は不変で、
   $P_{jk}(\boldsymbol\theta^*; \xi^*) = P_{jk}(\mathbf A^{-1}(\boldsymbol\theta^* - \boldsymbol\beta); \xi)$
   が成り立つ。$D = 1$ では §16.5 に一致する。潜在分布 $N(\boldsymbol\mu, \boldsymbol\Sigma)$ は
   $N(\mathbf A\boldsymbol\mu + \boldsymbol\beta, \mathbf A\boldsymbol\Sigma\mathbf A^\top)$ になる。
   **$\mathbf A$ の 3 つの族**（`transformation`、静的引数。自由パラメタ $c$ は $p$ 個）:
   - `"diagonal"`（既定。$p = 2D$）: $\mathbf A = \operatorname{diag}(A_1, \dots, A_D)$、$A_m > 0$、
     $c = (A_1..A_D, \beta_1..\beta_D)$。因子ごとに尺度と原点を変える。*同じ*確認的構造（各推定で平均 0・分散 1）で
     推定した 2 つの結果のあいだの変換はこれであり、0 に固定した傾きは 0 のまま、因子間相関も変わらない。
     変換後の項目が `source` のモデル構造を保つのはこの族だけである。
   - `"orthogonal"`（$p = 1 + D(D-1)/2 + D$; Li & Lissitz, 2000）: $\mathbf A = k\,\mathbf R$。$k > 0$ は中心拡大、
     $\mathbf R = \exp(\mathbf S(\boldsymbol\phi))$ は回転で、$\mathbf S$ は $S_{ij} = -\phi_{ij}$、
     $S_{ji} = \phi_{ij}$（$i < j$、辞書式順）の歪対称行列、$c = (k, \boldsymbol\phi, \boldsymbol\beta)$。$D = 2$ では
     $\mathbf R = \begin{pmatrix}\cos\phi & -\sin\phi\\ \sin\phi & \cos\phi\end{pmatrix}$。到達するのは
     $\det\mathbf R = +1$ の回転だけで、鏡映は含まない。
   - `"oblique"`（$p = D^2 + D$; Oshima, Davey & Lee, 2000）: $\det\mathbf A > 0$ の任意の $\mathbf A$、
     $c = (\operatorname{vec}(\mathbf A)$ 行優先$, \boldsymbol\beta)$。
   回転と斜交変換は `source` 項目の構造的な 0 の傾きを 0 でない値にする。因子の識別のしかたが異なるフォームのための変換である。
   **目的関数**は `target` の直積格子 $(\boldsymbol\theta_q^{(t)}, w_q^{(t)})$（§15.30 の推定済み多変量正規重み、または
   形状 $(Q, D)$ の `nodes` と `weights`）の上で
   $$H_{\mathrm{fwd}}(c) = \sum_q w_q^{(t)} \sum_{j\in\mathcal C}\sum_{k=0}^{K_j-1}\big[P_{jk}^{\mathrm{tgt}}(\boldsymbol\theta_q^{(t)}) - P_{jk}^{\mathrm{src}}(\mathbf A^{-1}(\boldsymbol\theta_q^{(t)} - \boldsymbol\beta))\big]^2,$$
   $$\mathrm{SL}_{\mathrm{fwd}}(c) = \sum_q w_q^{(t)} \big[\mathrm{TCC}^{\mathrm{tgt}}(\boldsymbol\theta_q^{(t)}) - \mathrm{TCC}^{\mathrm{src}}(\mathbf A^{-1}(\boldsymbol\theta_q^{(t)} - \boldsymbol\beta))\big]^2$$
   とする。Oshima, Davey & Lee (2000) の項目特性関数法・テスト特性関数法を Kim & Lee (2006) のカテゴリ形式で書いたもので、
   $\mathrm{TCC}(\boldsymbol\theta) = \sum_j\sum_k k\,P_{jk}(\boldsymbol\theta)$。`symmetric=True` は `source` の格子上の
   逆方向の項（$\boldsymbol\theta_q^{(s)}$ での `source` 曲線と $\mathbf A\boldsymbol\theta_q^{(s)} + \boldsymbol\beta$ での
   `target` 曲線）を加える。Stocking–Lord 法は 1 つのスカラー曲面を合わせるので、$\mathbf A$ は共通項目の傾きの方向の
   多様さを通じてしか識別されない。Haebara 法はすべての項目曲面を使う。目的関数の Hessian が正定値でなければ標準誤差は出さない。
   **最適化。** `_linking.solve_multidim_linking` は §16.5 の Newton 反復を $p$ 次元にしたもの（Hessian が正定値なら
   厳密なステップ、そうでなければ Levenberg–Marquardt、ステップのノルムは 1 で打ち切り、40 段階の並列ステップ幅、勾配仕上げ）。
   有効領域の外（$A_m \le 0$、$k \le 0$、$\det\mathbf A \le 0$）では目的関数が NaN になりステップ幅探索で棄却されるので、
   反復は初期値と同じ連結成分にとどまる。**初期値**: 共通項目の傾き行列（$J_c \times D$）を $X_s, X_t$ とすると
   $\mathbf a_s = \mathbf A^\top\mathbf a_t$ から最小二乗解 $\mathbf A_0 = X_t^{+} X_s$ を得る（斜交。Oshima, Davey & Lee, 2000
   の「直接法」）。直交の初期値はその極分解（$\mathbf A_0 = U\Sigma V^\top \Rightarrow \mathbf R_0 = UV^\top$、
   $k_0 = \operatorname{mean}\Sigma$、$\boldsymbol\phi_0$ は行列対数から。$\det UV^\top < 0$ なら $\mathbf R_0 = I$）、
   対角の初期値は $A_{m,0} = \sum_j |a^{\mathrm{src}}_{jm}| / \sum_j |a^{\mathrm{tgt}}_{jm}|$。$\mathbf A_0$ が無効なら対角の
   初期値に戻す。$\boldsymbol\beta_0$ は共通項目の全切片についての
   $d^{\mathrm{tgt}}_{jk} - d^{\mathrm{src}}_{jk} = -m_k\,\mathbf a_j^{\mathrm{tgt}\top}\boldsymbol\beta$ の最小二乗解。
   **標準誤差。** §16.5 と同じく $J_s = -H_{cc}^{-1}H_{c,\eta_s}$、$J_t = -H_{cc}^{-1}H_{c,\eta_t}$、
   $\operatorname{Cov}(\hat c) = J_s\Sigma_sJ_s^\top + J_t\Sigma_tJ_t^\top$（同じ推定の 2 群なら交差項を加える）。報告する定数
   $\kappa(c) = (\operatorname{vec}(\mathbf A)$ 行優先$, \boldsymbol\beta)$ は $c$ の滑らかな関数なので、
   $G = \partial\kappa/\partial c^\top$（`jax.jacfwd`）を使って
   $\operatorname{Cov}(\hat\kappa) = G\operatorname{Cov}(\hat c)G^\top$ とする。この $(D^2 + D)$ 次の行列の階数は高々 $p$ で、
   対角の $\mathbf A$ の構造的な 0 は分散 0、直交の $\mathbf A$ の要素は 1 次の範囲で線形従属である。
   **結果。** $D > 1$ では `LinkResult.A` は $D \times D$ 配列 $\mathbf A$、`B` は長さ $D$ の配列 $\boldsymbol\beta$、
   `A_se` / `B_se` は同じ形の配列、`vcov` は $(\operatorname{vec}(\mathbf A), \boldsymbol\beta)$ の $(D^2 + D)$ 次の共分散行列。
   $D = 1$ では従来どおり float と $2 \times 2$ 行列。`LinkResult.transformation` に族を記録する（$D = 1$ では 3 つが一致するので
   常に `"diagonal"`）。`items` は変換後の傾き `a1..aD` と切片を持つ。`transform_theta` は `theta_<因子>` 列、
   `pv<m>_<因子>` 列、形状 $(\dots, D)$ の配列を $\mathbf A\boldsymbol\theta + \boldsymbol\beta$ で写す。`se_<因子>` 列は
   対角の $\mathbf A$ では $A_m\,\mathrm{se}_m$、それ以外では NaN にする（回転後の標準誤差には事後共分散が必要だが、
   得点表はそれを持たない）。

## 20. ユーザー定義の項目モデル（#86）

1. **公開の契約。** `flexpyirt.items.ItemModel` と `flexpyirt.items.ItemKernel`（§6）を公開の拡張点とする。
   これらを実装したオブジェクトは組み込みの項目モデルと同じように `Model` に入れられ、`log_prob` を評価するだけの機能はすべて動く。
   組み込みのモデルを増やす代わりに、GGUM のようなモデルはユーザーが書く。
   - **`ItemModel`**（Spec 層、すべて必須）: クラス属性 `name`（空でなく組み込みの名前と重ならない文字列。`model` 列に表示し JSON に保存する）、
     `kernel`（`n_factors == 1` のカーネル）、`default_free()`、`start_values(item, rest)`、`bounds()`。
     後の 3 つは 1 次元のパラメタ並び `kernel.param_names` を表し、$D$ 因子のモデルでは傾きの要素を $D$ 個の傾きそれぞれに使う。
     frozen dataclass にする（`Model` と同じくハッシュ可能で値で比較する）。
   - **`ItemKernel`**（Core 層）の必須メンバ: `n_factors`、`with_factors(n_factors)`、`param_names`、
     `n_categories`（2 以上。カテゴリは $0..K-1$ で符号化）、`slope_params`、`intercept_params`、`log_prob(theta, params)`。
     カーネルはハッシュ可能で、同じ関数を表すときに限り等しくなること（frozen dataclass なら両方を満たす）。
     jit の静的引数であり、カーネルの等しい項目が 1 つのファミリーになる（§4.3）。
   - **任意のカーネルメンバ**: `irt_names`、`irt_dependency_indices`、`irt_thresholds(params)`。
     あれば `FitResult.items` にデルタ法 SE 付きの表示用閾値を加え（§7、§15.18）、なければ内部パラメタだけを表示する。
     内部のコードは `items.irt_names(kernel)`、`items.irt_dependency_indices(kernel)`、`items.irt_thresholds(kernel, params)`
     を通して読み、これらはメンバのないカーネルには空の値を返す。`slope_params` と `intercept_params` は必須のまま
     （パラメタの並びと §4.5 の識別チェックを決めるため。`intercept_params` は空でもよい）。
   - **パラメタの並び**: `param_names[:n_factors]` が傾きで、`slope_params` に等しい（どのモデルにも傾きがある。
     多次元の初期値、識別チェック、Heywood チェック、ML/WLE の極端パターンの規則がこれを読む）。
     ほかのパラメタは `n_factors` によらない順に続く。
   - **`log_prob(theta, params)`** は、どの経路でも節点を `(Q, D)` の float64 配列で受け取り（1 次元の `theta` を渡していた
     ML/WLE スコアリングの補助関数は `(1, D)` に整形するよう直した）、`params` を `param_names` 順の float64 ベクトルで受け取って、
     `(Q, n_categories)` の対数確率を返す。`jax.numpy` で書き（jit でトレースされ、Newton の M-step と SE のために自動微分で
     2 回微分される）、パラメタの値で Python の分岐をしないこと。モデルの定義域外のパラメタには NaN を返す。NaN は M-step の
     直線探索が退ける（§15.3）。
2. **契約のチェック。** `Model.__post_init__` は、組み込みでないモデルの項目ごとに `items.check_item_model` を呼ぶ:
   空でなく組み込みでない `name`、`n_factors == 1` のハッシュ可能なカーネル、重複のない `param_names`、先頭にちょうど 1 つの傾き、
   傾き以外のパラメタに含まれる `intercept_params`、`n_categories >= 2`、長さ `len(param_names)` で `lower < upper` の
   `default_free()` と上下限。エラーは項目名を含む `SpecificationError`。`log_prob` 自体はチェックしない
   （形と値はトレースして初めてわかる）。
3. **ユーザー定義モデルで使える機能。**

   | 機能 | 状態 |
   |---|---|
   | `fit`（EM、事前分布つき MAP、パラメタの固定、等値制約、多母集団、重み、潜在分布） | 使える |
   | 多次元・bifactor・two-tier モデル | `kernel.with_factors` を通して使える |
   | 標準誤差（すべての `se=`） | 使える |
   | `score`: EAP、MAP、PV、EAPsum | 使える |
   | `score`: ML、WLE | 使えるが、全最低・全最高パターンの規則（§15.24）は傾きが正のときカテゴリ $0$ が最低、$K-1$ が最高の反応であることを仮定する。単調でないモデルでは意味をなさない |
   | `item_fit`、`m2`、`local_dependence`、`jsi`、`dif`、情報量、期待得点、信頼性、合計得点 | 使える（`log_prob` を評価する。項目得点はカテゴリ $0..K-1$） |
   | `FitResult.items` の表示用閾値 | 任意のカーネルメンバがあるときだけ |
   | `Model.fix_from(parameterization="slope_intercept")` | 使える |
   | `Model.fix_from(parameterization="irt")` | 使えない（`SpecificationError`）。$b$ からの変換はモデルごとに違う |
   | `link()` | 使えない（`SpecificationError`）。パラメタの尺度変換（§16.5、§19）はモデルごとに違う |
   | 既定での潜在分散の推定（§4.5） | 組み込みの `Rasch` / `PCM` だけ。傾きを固定したユーザー定義モデルでは `Model.with_latent(Normal(free_var=True))` を使う |
   | `to_json` / `from_json` | `register_item_model` の後（項目 4） |

4. **JSON（`register_item_model(cls, *, to_dict=None, from_dict=None)`）。** ユーザー定義の項目モデルは
   組み込みと同じ形（§15.28）の `{"type": cls.name, **to_dict(model)}` で保存し、`from_dict(fields)`（`"type"` を除いたオブジェクト）
   で復元する。既定では、`__init__` のフィールドが `bool`・`int`・有限の `float`・`str` の dataclass を扱う。
   レジストリは Python セッションごと（`eval` も `pickle` も使わない）で、登録していないモデルの `to_json` と未知の `"type"` の
   `from_json` は `register_item_model` を名指しする `SpecificationError` を出す。組み込みの名前の登録と、すでに使われている名前への
   （`__qualname__` の違う）別クラスの登録はエラー。`__qualname__` が同じクラスは前の登録を置き換える（ノートブックのセルの再実行）。
   `from_dict` は登録したクラスのその `name` のインスタンスを返すこと。復元したモデルは項目 2 と同じくチェックする。
   保存する名前は変わらないので `schema_version` は 7 のまま。ユーザー定義モデルを含むファイルはクラスを登録したセッションで読め、
   古い flexpyirt はその `"type"` を未知として報告する。
5. **多次元モデルの初期値。** ユーザー定義モデルでは、傾き以外の初期値を全項目の残余得点による `start_values(item, rest)[1:]` とする
   （§15.31 の組み込みの実効傾きの規則はモデルごとに違う）。傾きは組み込みの規則（因子ごとの項目–残余相関）を使い、
   既定で傾きが固定なら負荷するすべての因子に `start_values(...)[0]` を使う。傾きの尺度が違うモデルは、任意のメソッド
   `factor_slope_start(item, rest, n_loaded)` で独自の規則を与える（§40.8）。
6. **検証。** `tests/test_custom_items.py` は公開のプロトコルだけを使って 2PL（表示用メンバなし）と GRM（あり）を実装し直す。
   1 つの混合モデルで推定すると、対数尤度・反復回数・推定値・Oakes SE・表示用閾値とその SE・EAP/MAP/ML/WLE の得点・S-X2・M2・
   項目情報量が組み込みの推定と $10^{-12}$ まで一致する。多次元の場合は $10^{-5}$ まで一致する（初期値が違う、項目 5）。
   JSON の登録、契約のチェック、使えない機能のテストも含む。ユーザー定義モデルの正しさは `log_prob` の正しさで決まる。
   flexpyirt が検証するのは仕組みであり、モデルではない。ガイドの実例は 2PL の再実装で、組み込みでないモデル
   （GGUM、Roberts, Donoghue & Laughlin, 2000 など）は、それ自身の mirt との照合があるときだけ検証済みとして示す。

## 21. 図と、その元になる数値（#103、V48）

1. **図の置き場所（決定、オーナー 2026-11-26: #103 の案 A）。** モジュール `flexpyirt.plotting` とし、
   matplotlib は任意依存 `flexpyirt[plot]` にする。matplotlib は各描画関数の中で import し、
   `import flexpyirt` や `import flexpyirt.plotting` では読み込まない。入っていなければ描画関数は
   extra の名前を示す `errors.MissingDependencyError`（`FlexpyirtError` かつ `ImportError`）を投げる。
   図の元になる数値はすべて DataFrame を返す公開関数で作る（`flexpyirt.curves` に定義し、`flexpyirt`
   から公開）。照合するのはその数値だけ（V48）。描画関数は薄く、それらの関数を呼んで列を描き、
   matplotlib のオブジェクトを返し、`plt.show()` は呼ばない。Agg バックエンドでのスモークテスト
   （オブジェクトができること、描いたデータが DataFrame と等しいこと）だけで、画像比較はしない。
   **レイアウト（#259）。** ここで作る Figure は `layout="constrained"` を使い、呼び出し側の Figure（`ax=`）は
   そのままにする。constrained layout は軸からはみ出すものに合わせて軸を縮めるので、凡例は列に分けて
   レイアウトの計算から外し、Wright マップは項目名が長いときに Figure を高くする。
   **範囲。** 1 次元モデル、全項目族、単群・多群、任意の潜在分布。対話的なバックエンド、多次元の曲面、
   スタイルのテーマ、flexpyctt / flexpyequate の図は範囲外。`FitResult` には何も保存せず、
   `schema_version` は変えない。

2. **項目反応曲線（トレースライン）: `item_probabilities(res, theta, *, items=None, group=None)`。**
   カテゴリ確率 $P_{jk}(\theta)=\Pr(Y_j=k\mid\theta)$、$k=0,\dots,K_j-1$ を項目カーネルから求める
   （`_information.category_probabilities`。0 で埋めた $(G, T, J, K_{\max})$ を返す jit カーネル）。
   縦長形式で列は `item`, `category`, `theta`, `probability`（項目・カテゴリ・$\theta$ の順に 1 行）。
   `group` は `item_information()` と同じく群の名前で、多群モデルでは必須。mirt: `probtrace()`。

3. **経験的項目曲線: `empirical_item_curve(res, data, *, items=None, n_bins=5,
   leave_item_out=True, group=None, item_names=None)`。** 項目 $j$ に回答した $n_j$ 人を EAP 推定値 $\hat\theta_i$（推定に使った格子での
   `score(method="EAP")`。同順位は行の順、安定ソート）で並べ、連続する $B$ 個の区間に分ける。
   各区間に $\lfloor n_j/B\rfloor$ 人を入れ、余り $c=n_j\bmod B$ のうち $\lfloor c/2\rfloor$ 人を最初の
   区間に、$c-\lfloor c/2\rfloor$ 人を最後の区間に入れる。これは mirt の `itemfit()` の規則
   （`group.bins`）で、#103 で提案した「EAP $\theta$ の等人数区間」である。区間 $b$ について
   $$\bar\theta_b=\frac1{n_b}\sum_{i\in\mathcal B_b}\hat\theta_i,\qquad
   O_{bk}=\frac1{n_b}\sum_{i\in\mathcal B_b}[y_{ij}=k],\qquad E_{bk}=P_{jk}(\bar\theta_b)$$
   （Bock, 1972; Yen, 1981）。それぞれ列 `theta`, `observed`, `expected` で、ほかに `n` $=n_b$、
   `bin` $=1,\dots,B$、`category`。$n_bO_{bk}$ と $n_bE_{bk}$ は mirt の
   `itemfit(fit_stats = "X2", return.tables = TRUE)` の観測表・期待表（セル併合 `mincell.X2` の前）、
   $(\bar\theta_b,O_{bk})$ は `itemfit(empirical.plot = )` の点に当たる。
   欠測: 回答者は回答した項目の区間にだけ入る（mirt の `pick`）。多群モデルでは群ごとにその群の
   パラメタで区間を作る（mirt の群ごとの `itemfit()`）。`group=` は `score()` と同じく `data` の各行の
   群ラベルで、結果の先頭に `group` 列が付く。（ある群で）回答数が `n_bins` 未満の項目は
   `SpecificationError`（mirt なら空の区間ができる）。意図して mirt と変えた点: セル併合と $X^2$ は
   しない（適合度統計量は別 issue）、`empirical.CI` の Clopper–Pearson 区間は出さない、`method` は EAP
   だけ（mirt の `method=`）。
   **項目を除く（決定、オーナー 2026-12-05）。** 既定では、項目 $j$ を $\hat\theta_{i(-j)}$
   （項目 $j$ を欠測として求めた EAP 推定値。選んだ項目ごとに `score()` を 1 回呼ぶ）で区間に分け、
   $\bar\theta_b$ は区間内の $\hat\theta_{i(-j)}$ の平均とする。$\hat\theta_i$ にその項目自身の回答が
   入っていると、正答した回答者ほど上の区間に移るので、モデルが正しくても点は $P_{j1}(\theta)$ より
   急になる。推定した 2PL から作った模擬データ（$J=16$、$N=1248$）では、外側へのずれの平均
   $(O_{b1}-E_{b1})\operatorname{sign}(\bar\theta_b)$ は 5 区間で $+0.022$、10 区間で $+0.026$、項目を
   除くと $-0.008$ / $-0.002$ だった。代表値は区間の平均のままにする（中央値にすると点はさらにずれた。
   EAP は事後平均なので、区間の平均が対応する要約である）。区間の数の既定値は 5 にした（mirt は 10）。
   区間の人数が 2 倍になるので、各点の標本標準偏差はおよそ $1/\sqrt2$ になる。`leave_item_out=False` が mirt の
   規則で、V48 はこちらを照合する。

4. **Wright マップの項目位置: `wright_map_table(res, data, *, group=None, item_names=None,
   method="EAP")`。** 2 つの DataFrame の名前付きタプル `WrightMapTable(persons, items)` を返す。
   `persons` は `score(method=method)`（`"EAP"`, `"MAP"`, `"WLE"`。いずれも有限）の `theta` で、
   インデックスは `data` のもの。`items` は項目の閾値ごとに 1 行で、`item`、`category`
   $k=1,\dots,K_j-1$、`location`。`location` はサーストン閾値
   $$\tau_{jk}:\quad P(Y_j\ge k\mid\tau_{jk})=\sum_{c\ge k}P_{jc}(\tau_{jk})=\tfrac12$$
   （Wright & Masters, 1982; Wu, Adams, Wilson & Haldane, 2007; TAM の `tam.threshold()`）。2PL / Rasch
   では $b_j=-d_j/a_j$、GRM では $b_{jk}$ に等しい。3PL / 4PL では $P=1/2$ となる点（$P=(g+u)/2$ と
   なる $b$ ではない）、GPCM / PCM ではステップ困難度と異なる。すべての項目族で 1 つの定義にするため、
   issue の「`b` / サーストン閾値」は閾値だけにした。**求根**: $P(Y_j\ge k\mid\theta)$ を $[-20,20]$ の
   等間隔 4001 点で評価し、$P(Y_j\ge k\mid\theta)-1/2$ の最初の符号変化を二分法 64 回で詰める（全閾値を
   まとめて、1 回あたりカーネル呼び出し 1 回）。$a>0$ の順序付き項目族ではこの関数は増加する。名義
   項目（カテゴリに順序がない）ではデータのカテゴリ順での最初の交点、交点がなければ（例: $g\ge1/2$ の
   3PL 項目）NaN。多群モデルでは `items` に各群のパラメタによる閾値を全群分入れる（両方の表に
   `group` 列）。

5. **描画関数**（`flexpyirt.plotting`。既定の $\theta$ 格子は $[-4,4]$ の 161 点で、`theta=` で変える）。
   - `plot_item_curves(res, items=None, *, data=None, group=None, n_bins=5,
     leave_item_out=True, theta=None, item_names=None, ax=None) -> Figure`: 項目ごとに 1 パネル（1 行 3 個）。2 値項目は $P_{j1}$、
     多値項目は全カテゴリ。`data` があれば `empirical_item_curve()` の点。多群の推定結果では各パネルに
     群ごとの曲線を描く（色が群、線種がカテゴリ）。これが **DIF の図**。`ax=` は 1 項目を既存の Axes に
     描く（`ax` の Figure を返す）。`group=` は `data` と一緒に使う行ラベルで、曲線は常に全群を描く。
   - `plot_information(res, items=None, *, standard_error=False, group=None, theta=None, ax=None)
     -> Axes`: `test_information()`（既定）または指定項目の `item_information()`。
     `standard_error=True` で `se` を `ax.twinx()` に描く。`group` は群の名前（既定: 全群）。
   - `plot_expected_score(res, *, group=None, theta=None, ax=None) -> Axes`: `expected_score()` の列
     `total`。既定では群ごとに 1 本。
   - `plot_wright_map(res, data, *, group=None, item_names=None, method="EAP", n_bins=30) ->
     Figure`: $\theta$ 軸を共有する 2 つの Axes。`persons` の横向きヒストグラムと、`items` の閾値を
     項目ごとの印で描く（群ごとに重ねる）。
   **`FitResult.plot_*()` メソッドではなく関数**にした（`item_information()` や `link()` と同じ）。
   描画の依存を結果クラスに持ち込まないため。
   **`group=` の意味**は、$\theta$ の関数（`item_probabilities`, `plot_information`,
   `plot_expected_score`。`item_information` と同じ）では群の名前、`data` を取る関数
   （`empirical_item_curve`, `wright_map_table`, `plot_item_curves`, `plot_wright_map`。
   `reliability` や `score` と同じ）では `data` の各行の群ラベル。

6. **2 つの項目パラメタの同時標本楕円: `item_parameter_covariance(res, x="d", y="a", *, items=None,
   group=None)` と `plot_parameter_ellipses(res, x="d", y="a", *, items=None, group=None,
   radii=(1.0, 2.0), labels=True, ax=None) -> Axes`。** 項目 $j$ について、`res.parameters["param"]`
   の名前で指定した 2 つのパラメタの推定値 $\hat{\boldsymbol\xi}_j=(\hat x_j,\hat y_j)^\top$ と、
   その共分散 $\hat{\boldsymbol\Sigma}_j$（`res.vcov` の 2 つの `free_id` の $2\times2$ ブロック。
   推定の `se` の方法に従い、等値制約で共有するパラメタは共有した行を読む）を表にする。列は `item`、
   `x`、`y`、`x_var`、`y_var`、`covariance`、`correlation`（多群では先頭に `group`。`group` で 1 群を
   選ばなければ全群）。固定パラメタは分散と共分散が 0 で、相関は NaN。既定の項目は両方のパラメタを
   持つ項目（`("d", "a")` なら 2PL / 3PL / 4PL / Rasch）。それを持たない項目を `items=` で指定したとき、
   `x == y` のとき、`vcov` のない推定（`se=None`）では `SpecificationError`。図は項目ごとに領域
   $$\{\boldsymbol\xi:(\boldsymbol\xi-\hat{\boldsymbol\xi}_j)^\top\hat{\boldsymbol\Sigma}_j^{-1}
   (\boldsymbol\xi-\hat{\boldsymbol\xi}_j)\le r^2\},\quad r\in\texttt{radii}$$
   を描く。楕円の軸は $\hat{\boldsymbol\Sigma}_j$ の固有ベクトルの向きで、半径は $r\sqrt{\lambda}$。
   **`radii` はマハラノビス半径（「1σ・2σ」）で、被覆確率ではない**。漸近正規性のもとで真値を含む確率は
   $1-e^{-r^2/2}$（$\chi^2_2$）で、$r=1,2$ なら 39%・86%。凡例にこの確率を書く。いちばん内側の楕円を
   不透明度 0.18 で塗り、外側はそれぞれ内側の 0.4 倍にする。外側の楕円が重なっても内側が読めるように
   するため。固定パラメタがあると楕円は線分になる。群は 1 色ずつ。この節のほかの図と違い、2 つの関数は
   項目パラメタを持つどのモデルでも使える（多次元でも。例: `x="a1", y="a2"`）。`res.parameters` と
   `res.vcov` を読むだけだから。数値は mirt と照合済みの共分散そのもの（VALIDATION.md の SE のケース）なので、新しい参照値は
   作らない。テストは表が `res.vcov` と一致すること、描いた楕円が表と一致することを確かめる。範囲外:
   IRT パラメタ化（$b=-d/a$。`b_se` と同じくデルタ法が要る）、潜在分布のパラメタの楕円、項目をまたぐ
   共分散。

7. **診断の図（第 1 段。2026-12-24 に設計、項目 8〜11 は実装済み）。** 項目 2〜6 は推定した 1 つのモデルを描く。項目 8〜11 は、
   これまで表でしか見られなかった結果を描く: 共通項目のドリフト、DIF の効果、局所依存、潜在分布。項目 1 の
   決まりはそのまま守る（数値は公開関数か結果オブジェクトから取る、描画関数は薄く、`layout="constrained"`、
   Agg でのスモークテスト、`FitResult` には何も保存せず `schema_version` は変えない）。新しい公開関数は
   `expected_score_difference()` と `latent_density()` の 2 つで、`flexpyirt.curves` に置く。
   **既定で全群。** どちらも `group` 列を返し、群を指定しなければ全（焦点）群を返す
   （`item_parameter_covariance()` と同じ）。`item_probabilities()` は今までどおり群の名前を必須とする。
   **第 1 段の範囲外**: $D_j(\theta)$ の信頼帯と共通項目の誤差棒（デルタ法が要る。元の表にこれらの標準誤差は
   ない）、潜在密度に重ねる受検者得点のヒストグラム（EAP は縮小しているので潜在分布の推定にならない）、
   局所依存の図の臨界値の印（Q3* に一律の基準はない。Christensen, Makransky & Horton, 2017）。

8. **共通項目: `plot_common_items(screening, *, parameter=None, labels="flagged", ax=None) ->
   Figure`。**
   `CommonItemScreeningResult`（§22）を受け取り、その `table` だけを読む。位置 $b$ と傾き $a$ の 2 パネルで、
   x 軸は目標側の推定値、y 軸は変換後の元側の推定値（$b_j^*=Ab_j+B$、$a_j^*=a_j/A$）。両軸の範囲と縮尺を
   そろえ、$y=x$ の線を引く。$A$ と $B$ が何であっても、ドリフトのない項目は標本誤差の範囲でこの線に乗る。
   印は `kept` と `flagged` から 3 種類: 残した項目、フラグが付いたまま残した項目（`purify=False`、または純化が
   途中で止まったとき）、除いた項目。`labels` は `"flagged"`（後の 2 種類に名前を付ける）、`"all"`、`"none"`。
   - 共通項目がすべて Rasch か PCM のときは傾きのパネルを描かない。全部の点が $(1,1/A)$ に重なるため。
     `ax=` を渡せるのは、このときか、1 パネルだけ描く `parameter="a"` / `"b"` のとき（引数は
     `parameter: Literal["a", "b"] | None = None`。`None` は両方）。
   - 受け取るのは点検の結果だけで、`LinkResult` は受け取らない。ふつうのリンクでも
     `screen_common_items(purify=False)` で同じ表が得られる。閾値の線は引かない。`robust_z` と `rmsd` は
     $y=x$ からの距離ではないので、どの統計量でも判定は印で示す。

9. **DIF の効果: `expected_score_difference(result, theta, *, items=None, focal=None)` と
   `plot_dif_effects(result, items=None, *, level="item", focal=None, density="focal", theta=None,
   ax=None) -> Figure`。** `dif_effect_sizes()`（§16.22）の被積分関数
   $$D_{fj}(\theta)=E_{fj}(\theta)-E_{rj}(\theta),\qquad E_{gj}(\theta)=\sum_kk\,P_{gjk}(\theta)$$
   （焦点群 − 基準群。基準群は最初の群）と、`items` についての和 $D_f(\theta)=\sum_jD_{fj}(\theta)$（DTF）。
   `result` は `dif_effect_sizes()` と同じく 1 次元の多群の `FitResult` か `DIFScreenResult`（その `fit`）で、
   `focal` と `items` の検査も同じ。縦長形式で、列は `group`（焦点群）、`level`（`"item"` / `"test"`）、
   `item`（テストの行は `"test"`）、`theta`、`reference`、`focal`（2 つの期待得点）、`difference`。テストの行は
   各焦点群の最後に置く。`items` の既定は全項目。
   - 図は項目ごとに 1 パネルで y 軸を共有し、焦点群ごとに 1 本の線と 0 の線を引く。背景に、効果量の重みになる
     潜在密度（`density="focal"` か `"reference"`。`latent_density()` から）を、目盛りのない第 2 の y 軸で塗る。
     受検者のいないところで $D$ が大きいだけなら、それが見て分かる。凡例に `dif_effect_sizes(density=)` の
     符号つき・符号なしの効果量を書く。`level="test"` は DTF の 1 パネルを描く。`ax=` は 1 パネルのときだけ。
   - 図の既定の項目: `DIFScreenResult` では `flagged_items`。`FitResult` では、基準群と描く焦点群のどれかで
     パラメタの推定値が違う項目（等値制約の項目は $D\equiv0$）。1 つもなければ、そう伝える `SpecificationError`。
     テストの水準は、`items` を渡さない限り常に全項目の和をとる。等値制約の項目が足すのは 0 である。
   - 群ごとの曲線そのものを見せる `plot_item_curves()` を補う図である。

10. **局所依存: `plot_local_dependence(result, *, statistic=None, group=None, annotate=False,
    ax=None) -> Figure`。** モデルの項目順に並べた項目 × 項目のヒートマップ。
    - `LocalDependenceResult`: `statistic` は `"q3_star"`（既定）、`"q3"`、`"cramer_v"`（符号つき）。`pairs` から
      取り、対称に描く。既定を Q3* にするのは、モデルが正しいとき Q3 の中心は 0 ではなく約 $-1/(J-1)$ だから
      （Yen, 1993）。群ごとに 1 パネルで色の尺度は共通。`group` で 1 群を選べる。
    - `JSIResult`: `"jsi"`（既定。`matrix`。対称ではなく、行が除いた項目、列が影響を受けた項目で、軸ラベルに書く）
      か `"folded"`（`pairs`。対称）。群がないので `group=` はエラー。
    - 発散型の色を使い、範囲は描くパネル全体の $\pm\max|\cdot|$ とする。白が 0 になる。対角と NaN のセル
      （両方に回答した人がいない組、自由な傾きのない項目）は灰色。`annotate=True` で値を書く。もう一方の
      クラスの `statistic` を渡すと `SpecificationError`。

11. **潜在密度: `latent_density(res, theta=None, *, group=None)` と `plot_latent_density(res, *,
    group=None, theta=None, normal_reference=False, ax=None) -> Axes`。** 列は `group`、`theta`、`density`。
    `theta=None` なら推定に使った格子の節点で返す。
    - `Normal`、`DavidianCurve`、`NormalMixture`: 推定値での連続な密度
      $\varphi(\theta;\mu_g,\sigma_g^2)$、$f_k(\theta;\mu_g,\sigma_g^2,\boldsymbol\phi_g)$（§16.4）、
      $\sum_c\pi_{gc}\varphi(\theta;\mu_{gc},\sigma_{gc}^2)$（§16.7）。平均と分散は `FitResult.latent` の `mean` と
      `var` に一致する。格子の重みを間隔で割った値は使わない。格子の上で正規化されていて、格子の端の位置に
      左右されるため。
    - `EmpiricalHistogram`: あるのは節点の重みだけである。間隔 $h$ の等間隔の格子で、
      $\theta\in[\theta_q-h/2,\theta_q+h/2)$ なら $f_g(\theta)=w_{gq}/h$、格子の外では 0 とする。積分は 1 になり、図では
      階段状に描く。平均は `FitResult.latent` と同じで、分散は $h^2/12$ だけ大きい。平滑化はしない。凹凸は
      推定値そのものの性質だから。等間隔でない格子では `SpecificationError`。
    - `normal_reference=True` は、同じ平均と分散の正規密度を破線で重ねる。非正規性を目で判断するため。
    - 多次元モデルと潜在回帰（§34）では `SpecificationError`。潜在回帰の密度は共変量で変わり、推定結果は共変量を
      保存していない。

12. **項目 7〜11 の照合（V108）。** float64 で、既存の参照値だけを使う。R は走らせ直さない。
    - `expected_score_difference()`: V48 の 2 群のケースの mirt `probtrace()` から求めた
      $\sum_kk(P_{fjk}-P_{rjk})$ と $10^{-10}$ で一致。V49 の格子での $\sum_qw_qD_{fj}(\theta_q)$ と
      $\sum_qw_q|D_{fj}(\theta_q)|$ を、項目とテストについて mirt の `DRF()` の値と V49 の許容誤差で照合。
    - `latent_density()`: Davidian は、mirt の推定値での V19 の格子上の密度をその和で割り、mirt の事前分布の
      重み（`mirt_builtin.prior`）と V19 と同じ $10^{-12}$ で照合。正規と混合正規は `scipy.stats.norm` と $10^{-12}$ で
      一致。パラメトリックな分布はどれも積分が 1 で、平均と分散が `FitResult.latent` に一致
      （`scipy.integrate.quad`、$10^{-8}$）。ヒストグラムは $h f_g(\theta_q)$ が `latent_weights` に等しく、全体の
      質量が 1（$10^{-12}$）。
    - 描画関数: 描いたデータが表と等しいこと、既定の項目とパネル、上のエラー。
    **作業の順番**（1 つずつ PR にする）: 項目 8（新しい数値なし）、11（その密度が 9 の背景になる）、9、10。
    それぞれで `docs/dev/API.md`、ガイド、リファレンスのページを更新する。

## 22. 共通項目の点検と項目パラメータドリフト（#105）

1. **`screen_common_items()`（V50、#105）**: 1 次元リンキング（§16.5）の共通項目について項目パラメータドリフトを点検し、
   動いた項目を外してリンキングをやり直す。`link()` の引数ではなく別の関数にする。`link()` はアンカー集合を与えられたまま使い、
   点検は純化の各段階で `link()` を 1 回呼ぶ。対象は `link()` が受け付ける項目モデル（2PL・Rasch・3PL・4PL・GRM・GPCM・PCM・
   名義・混在）の 1 因子モデルで、多群の推定結果は `source_group` / `target_group` で群を選ぶ。多次元モデルは
   `SpecificationError`。
   **項目ごとの量**（現在のリンキング $(A, B)$ の下で、`source` の項目を `target` の尺度へ変換した $\xi_j^*$（§16.5）を使う）:
   - 傾きの比 $\ell_j = \log|a_j^{*}| - \log|a_j^{\mathrm{tgt}}|$（`log_ratio_a`）。$a_j^* = a_j^{\mathrm{src}}/A$。
     傾きが 0 なら NaN。
   - 位置の差 $\delta_j = b_j^{*} - b_j^{\mathrm{tgt}}$（`difference_b`、source − target）。項目の**位置** $b_j$ は、
     2PL・Rasch・3PL・4PL では表示用の困難度 $-d/a$、GRM と GPCM・PCM では表示用閾値の平均
     $\bar b_j = \frac{1}{K_j-1}\sum_k b_{jk}$（GPCM はステップ困難度）、名義モデルでは $-d_{K-1}/((K-1)\,a)$
     （最初と最後のカテゴリ曲線の交点。§16.5 の Mean/Mean 初期値と同じ）。どれも $b^* = A\,b + B$ と変換されるので
     $\delta_j = A\,b_j^{\mathrm{src}} + B - b_j^{\mathrm{tgt}}$（#105 の未決事項 4 の決定: 閾値の平均を使えば 1 項目 1 つの
     位置になり、多値項目が中央値と IQR に $K_j - 1$ 回数えられない）。
   - 変位 $|\delta_j|$（`displacement`）。
   - $\mathrm{RMSD}_j = \big\{\sum_q w_q^{(t)}\,[E_j^{*}(\theta_q) - E_j^{\mathrm{tgt}}(\theta_q)]^2\big\}^{1/2}$（`rmsd`）。
     期待項目得点曲線 $E_j(\theta) = \sum_{k=0}^{K_j-1} k\,P_{jk}(\theta)$（カテゴリ番号を得点とする。§16.5 の Stocking–Lord の
     TCC と同じ）の差の二乗平均平方根を、`target` 群の推定済み格子 $(\theta_q^{(t)}, w_q^{(t)})$（`link()` の既定の格子）で
     とる。$E_j^*(\theta) = E_j^{\mathrm{src}}((\theta - B)/A)$。2 つのモデル曲線の比較であり、項目適合度の観測値対モデルの
     RMSD ではない。項目の得点の尺度（$0$ 〜 $K_j - 1$）のままで、$K_j - 1$ で割らない。
   **頑健 z**（Huynh & Meyer, 2010）: $x \in \{\ell, \delta\}$ と共通項目 $\mathcal C$ について
   $$z_j = \frac{x_j - \operatorname{median}_{i\in\mathcal C} x_i}{0.74\,\mathrm{IQR}_{i\in\mathcal C}(x_i)}.$$
   IQR は線形補間の分位点（R の `quantile(type = 7)`、NumPy の既定 `linear`）。$0.74 \approx 1/1.349$ により
   $0.74\,\mathrm{IQR}$ は正規分布の標準偏差の一致推定量になる。中央値と IQR は除外した項目も含む**すべての**共通項目でとり、
   リンキングをやり直すたびに計算し直すのは差だけにする。中央値と IQR はもともとドリフトした項目に頑健であり、縮んでいくアンカー集合で
   推定し直すと IQR が縮んで段階ごとに別の項目にフラグが立つ（V50a のシミュレーションでは、12 個の共通項目に 3 個のドリフトを
   仕込んだところ、`min_items` で止まるまでに 10 項目を外した）。
   IQR が正でない（$10^{-12}$ 未満。たとえば Rasch 項目の傾きの比はすべて $-\log A$）ときその z は NaN とし、フラグに
   使わない。Huynh & Meyer は 2 回の推定の生のパラメータで計算するが、ここではリンキング後の $b^*$・$a^*$ で計算する。
   傾きの統計量はどちらでも同じ（$\log A$ はすべての $\ell_j$ を同じだけずらす）で、位置の統計量は $A = 1$（Rasch）なら同じ。
   それ以外では変換後のほうが両方の位置を `target` の尺度にそろえ、変位と同じ尺度になる。
   **統計量とフラグ。** `statistic="robust_z"`: $s_j = \max(|z_{a,j}|, |z_{b,j}|)$（NaN は無視）、既定の閾値 1.645
   （Huynh & Meyer, 2010）。`"displacement"`: $s_j = |\delta_j|$、既定 0.3 ロジット。`"rmsd"`: $s_j = \mathrm{RMSD}_j$、
   既定 0.1。$s_j > $ `threshold` の項目にフラグを立てる。変位と RMSD の既定値は #105 で合意した慣行であり、導出された値では
   ない。運用ごとに決める。
   **純化**（`purify=True`。Candell & Drasgow, 1988 の意味での反復リンキング）: 段階 0 ですべての共通項目でリンクする。
   各段階で現在のリンキングとアンカー集合の下で統計量を計算し直し、残っている項目にフラグがなければ終える。そうでなければ
   `removal="largest"` はフラグの立った項目のうち $s_j$ が最大のもの（同値なら項目順で先のもの）を、`removal="all"` はフラグの
   立った項目をすべて $s_j$ の大きい順に外し、残りの項目でリンキングをやり直す。アンカー集合が `min_items`（既定 2）を下回る
   除外はしない。外せる項目がないときは `ScreeningWarning` を出して終え、`max_iter` 回の除外を使い切ってもフラグの立った
   項目が残るときも同じ。`purify=False` は全共通項目でのリンキングの下で統計量を 1 回計算し、何も外さない。
   **結果**（`CommonItemScreeningResult`）: `table`（最終のリンキングの下での共通項目ごとの行: `item`、`target_item`、`model`、
   `a_source` / `b_source`（変換後）、`a_target` / `b_target`、`log_ratio_a`、`difference_b`、`displacement`、`robust_z_a`、
   `robust_z_b`、`rmsd`、`statistic`、`flagged`、`kept`、`iteration_removed`（欠測可の整数））、`link`（最終の `LinkResult`）、
   `initial_link`、`kept_items`、`removed_items`（外した順）、`history`（段階ごとの行: `iteration`、`n_items`、`A`、`B`、
   `criterion`、`converged`、`removed`）。`stack_screening_tables({実施回: 結果, ...})` は、1 つの基準フォームに対して点検した
   複数の実施回の表を、先頭に `administration` 列を付けて積む。
   **含めないもの**: 1 つの多群推定の中での尤度比・Wald の DIF 検定（`FitResult.dif()`、#104）、項目を外さずに重みを下げる
   頑健なリンキング基準、連鎖リンキングの誤差、多次元の点検。

## 23. IRT 真値等化・観測得点等化と素点-尺度得点変換表（#106）

1. **範囲と API（決定、オーナー 2026-11-26: #106 で提案した API と範囲）**:
   1 次元モデル、全項目モデル、単一群・多母集団。
   - `irt_equate(new, old, *, method="true_score", new_items=None, old_items=None, link=None,
     new_group=None, old_group=None, population="new", synthetic_weight=None)` →
     `IRTEquatingResult` は新フォーム $X$ のすべての合計得点 $x=0,\dots,X_{\max}$ を旧フォーム $Y$ の
     合計得点の尺度に変換する。`new` と `old` は $\theta$ 尺度が一致している `FitResult`（FIPC、同時推定、
     または同じ推定結果を `new_items` / `old_items` で 2 つのフォームに分けたもの）か、`link=` に
     `new` の尺度を `old` の尺度へ写す `LinkResult`（$\theta_Y = A\theta_X + B$、§16.5）を渡す。
     共通尺度は常に旧フォームの尺度。`link` の source / target の群は `new_group` / `old_group` と
     一致しなければならない。この節は 1 因子の場合で、$D>1$ の観測得点等化は §35.17。
   - `score_distribution(res, *, items=None, group=None)` → DataFrame `score`, `probability`:
     ある群の推定母集団におけるフォームのモデル上の合計得点分布。
   - `scale_table(res, *, slope, intercept, method="true_score", items=None, group=None,
     lowest=None, highest=None, n_digits=0)` → DataFrame `score`, `theta`, `theta_se`,
     `scale_score`, `scale_score_se`, `scale_score_rounded`。
   **#106 の案からの変更。** `synthetic_weight` の既定値は `None` で、`population="synthetic"` の
   ときだけ指定できる（必須）。`population="new"` / `"old"` は重み 1 / 0。一方の引数が他方を黙って
   上書きすることがない。
   **範囲外**（後続 issue）: 等化得点の標準誤差（`vcov` を通したデルタ法）、モデル上の分布のカーネル平滑化、
   非線形の尺度変換、多次元モデル。

2. **共通尺度上のフォームの曲線**: フォームは 1 つの推定結果の 1 つの群の、カーネルパラメタ $\xi_j$ を
   持つ項目の集まり。リンクがあるとき、新フォームの項目は自分の尺度の $\theta_X=(\theta-B)/A$ で評価する。
   つまり $P^{X}_{jk}(\theta)=P_{jk}((\theta-B)/A;\xi_j)$ で、パラメタを変換しなくても全カーネルで
   §16.5 の変換後の項目そのものになる。テスト特性曲線（TCC）は
   $$\tau(\theta)=\sum_j\sum_{k=0}^{K_j-1}k\,P_{jk}(\theta)$$
   （カテゴリは `expected_score()` と同じく $0,\dots,K_j-1$ で得点化）。漸近値
   $\tau_{\mathrm{lo}}=\lim_{\theta\to-\infty}\tau$、$\tau_{\mathrm{hi}}=\lim_{\theta\to\infty}\tau$
   （3PL/4PL 項目の下側・上側漸近線 $g_j$, $u_j$ の和、他の項目は 0 と $K_j-1$）は $\theta_X=\mp10^{8}$ で
   評価する。傾きが約 $10^{-6}$ 未満でない限り、倍精度ではどのカーネルもそこで極限に達している。
   真値の方法は TCC が単調非減少であることを要する。$[-20,20]$（自尺度）の 801 点で確かめ、
   $10^{-10}(1+X_{\max})$ を超えて減少すれば `SpecificationError`（負の傾き、期待得点が単調でない名義項目）。
   裾の遠くでは、段階反応カーネルは 2 つの累積確率が同じ倍精度数に丸まるカテゴリで NaN を返す（`log1mexp(0)`）。
   そこでは確率がアンダーフローしているので、フォームのカテゴリ確率では NaN を 0 にする。曲線は 1024 点以上の 2 の
   べき乗の長さに詰めた θ の配列で評価するので、得点の数によらず各曲線のコンパイルはフォームごとに 1 回で済む。

3. **真値等化（Lord, 1980; Kolen & Brennan, 2014, §6.5）**:
   $\tau^X_{\mathrm{lo}}<x<\tau^X_{\mathrm{hi}}$ について $\tau^X(\theta_x)=x$ を解き、$e_Y(x)=\tau^Y(\theta_x)$。
   **解法**: 全得点を 1 つの `jit` した `lax.while_loop` でまとめて解く安全化 Newton 法（Newton–二分法）。
   区間はフォーム自身の尺度で $[-10,10]$ から始め、すべての根を含むまで（Python 側で $|\theta|=10^{6}$ まで）倍にする。
   $\tau'$ は `jax.jvp`。区間を出る Newton ステップや非正の導関数は二分に置き換える。
   すべての $|\tau^X(\theta)-x|\le10^{-13}(1+X_{\max})$ か区間幅が $10^{-14}(1+|\theta|)$ 未満で停止
   （最大 300 反復。収束しなければ `ConvergenceWarning`）。
   **TCC の値域外の得点**（Kolen & Brennan, 2014, §6.5, 式 6.27 と最高点の扱い）: 方程式を満たす
   $\theta$ がないので、点 $(0,0)$ と $(\tau^X_{\mathrm{lo}},\tau^Y_{\mathrm{lo}})$、上側では
   $(\tau^X_{\mathrm{hi}},\tau^Y_{\mathrm{hi}})$ と $(X_{\max},Y_{\max})$ の間の線形補間で等化する:
   $$e_Y(x)=x\,\frac{\tau^Y_{\mathrm{lo}}}{\tau^X_{\mathrm{lo}}}\ (0\le x\le\tau^X_{\mathrm{lo}}),\qquad
   e_Y(x)=\tau^Y_{\mathrm{hi}}+(x-\tau^X_{\mathrm{hi}})\frac{Y_{\max}-\tau^Y_{\mathrm{hi}}}{X_{\max}-\tau^X_{\mathrm{hi}}}\ (\tau^X_{\mathrm{hi}}\le x\le X_{\max}).$$
   $\tau^X_{\mathrm{lo}}=0$（下側漸近線なし）のときは $x=0$ だけが前者に入り 0 に写る。
   $\tau^X_{\mathrm{hi}}=X_{\max}$ のときは $x=X_{\max}$ だけが $Y_{\max}$ に写る。`theta` 列は
   $x\le\tau^X_{\mathrm{lo}}$ で $-\infty$、$x\ge\tau^X_{\mathrm{hi}}$ で $+\infty$（$\theta_x$ の極限。漸近値を
   厳密に越える $x$ には解がない）。

4. **観測得点等化（Lord & Wingersky, 1984; Kolen & Brennan, 2014, §6.6）**:
   **母集団。** 新母集団は `new` の `new_group` の推定潜在分布（`link()` と同じ節点と重み:
   Normal、EH、Davidian、混合。`_fitted_grid`）で、リンクがあれば節点を $A\theta+B$ で共通尺度へ写す。
   旧母集団は `old` の `old_group` のもの。合成母集団は $w_1\cdot\text{new}+(1-w_1)\cdot\text{old}$、
   $w_1$ は 1、0 または `synthetic_weight`（Braun & Holland, 1982）。
   **分布。** 各フォーム・各母集団で $f(x)=\sum_qL(x\mid\theta_q)w_q$（§18.1 の Lord–Wingersky 尤度。
   既存カーネル `summed_score_distribution`、`method="recursion"`）。合成母集団では
   $f_s(x)=w_1f_1(x)+(1-w_1)f_2(x)$、$g_s(y)$ も同様。
   **等パーセンタイルの計算（#106 のオーナー判断 2 への決定: 案 (b)）**: flexpyirt は整数得点用の
   パーセンタイル順位関数を自前で持ち、flexpyequate（開発依存のみ）の
   `flexpyequate.equate(method="equipercentile")` と照合して検査する。累積分布を $F$, $G$ として
   $P(x)=F(x-1)+f(x)/2$、
   $$e_Y(x)=Q^{-1}(P(x)),\quad Q^{-1}_U(p)=\frac{p-G(y_U-1)}{g(y_U)}+y_U-\tfrac12,\ y_U=\min\{y:G(y)>p\},$$
   $Q^{-1}_L(p)=\frac{p-G(y_L)}{g(y_L+1)}+y_L+\tfrac12$、$y_L=\max\{y:G(y)<p\}$、
   $Q^{-1}=(Q^{-1}_U+Q^{-1}_L)/2$（Kolen & Brennan, 2014, 2 章。ある $g(y)=0$ でない限り両者は一致）。
   flexpyequate、`equate::equate(type = "equipercentile")`、equateIRT の OSE と同じ計算。
   flexpyequate への依存（案 (a)）は採らなかった。NumPy 約 30 行のために 2 つ目の配布物を引き込むことに
   なり、逆向きの依存は flexpyequate の設計がもともと禁じている。

5. **素点-尺度得点変換表**: `method="true_score"`: $\theta(x)$ は 3 と同じく推定結果自身の尺度で求める
   （TCC の値域外は $\pm\infty$）。`theta_se` $=I(\theta)^{-1/2}$（フォームの項目のテスト情報量、§18.2。
   $\theta$ が無限大のところは NaN）。
   `method="EAPsum"`: §18.2 の合計得点 EAP と事後 SD を、フォームの項目について群の推定潜在分布の下で
   計算する（潜在分布の種類は問わない。Normal で全項目なら `summed_score_table()` と一致）。そのうえで
   `scale_score` $=\mathrm{clip}(\text{slope}\cdot\theta+\text{intercept},\text{lowest},\text{highest})$
   （slope $>0$。指定のない側は切らないので、無限大の $\theta$ は $\pm\infty$ になる）、
   `scale_score_se` $=\text{slope}\cdot$`theta_se`（切らない）、`scale_score_rounded` は NumPy の
   `round(scale_score, n_digits)`（偶数丸め。実際上ちょうど .5 にはならない）。

6. **層**: `_equating.py`（Core、純粋 JAX: フォームのカテゴリ確率、TCC とその導関数、情報量、
   Newton–二分法、格子上の合計得点分布と EAP。NumPy: 等パーセンタイル関数）と `equating.py`（シェル:
   検証、推定結果からのフォーム構築、Kolen–Brennan の境界の規則、DataFrame、`IRTEquatingResult`）。
   V51 で照合。

## 24. モデル比較と回答データのシミュレーション（#109）

1. **モデル比較表（`compare_fits()`、V54）**: `compare_fits(*results, names=None)` は同じ回答への
   2 つ以上の `FitResult` を、最も制約の強いモデルから弱いモデルの順に受け取り、当てはめごとに 1 行を返す:
   `model`, `n_params`, `loglik`, `aic`, `sabic`, `hq`, `bic`、および直前の行に対する `x2`, `df`, `p`。
   $\ell$ を周辺対数尤度、$k$ = `n_params`（EH の重みを含む、§4.8）、$N$ を回答者数（重み付きの当てはめでは
   `bic` と同じく重みの和、§17.4）として
   $$\mathrm{AIC}=-2\ell+2k,\quad\mathrm{SABIC}=-2\ell+k\log\tfrac{N+2}{24},\quad
   \mathrm{HQ}=-2\ell+2k\log\log N,\quad\mathrm{BIC}=-2\ell+k\log N$$
   （Akaike, 1974; Sclove, 1987; Hannan & Quinn, 1979; Schwarz, 1978）、
   $X^2_m=2(\ell_m-\ell_{m-1})$、$\mathit{df}_m=k_m-k_{m-1}$、$p_m=\Pr(\chi^2_{\mathit{df}_m}>X^2_m)$
   （Wilks, 1938）。mirt の `anova(mod1, mod2, ...)` に当たる。情報量規準は `FitResult.dif()`（§16.2）と
   `_criteria.information_criteria`（`_dif` から移した。§54.4） を共有し、列の順も `dif()` に合わせる（`aic, sabic, hq, bic`）。
   **検査。** 当てはめが 2 つ未満、`FitResult` 以外の引数、`names` が当てはめごとに異なる 1 つのラベルでない、
   $N$ が異なる（データそのものは比べない）場合は `SpecificationError`。$\mathit{df}\le0$（このとき $p$ は NaN。
   制約の強い順に並んでいない）、パラメタを増やしたのに $X^2<0$（入れ子でない組か局所最大。$p$ は $X^2=0$ で
   計算し 1）、事前分布のある当てはめ（`FitResult.aic` と同じ）は、mirt と同じくエラーではなく
   `FlexpyirtWarning`。**検査しないこと。** 入れ子関係は 2 つの当てはめからは確かめられず、境界の補正もしない
   （分散を 0 に固定、混合成分を減らす、`DavidianCurve` 対 `Normal`、§16.4）。どちらも利用者の責任とし、
   docstring に書く。`df` は欠測を持てる整数列（`Int64`）で、1 行目は NaN。
2. **回答データのシミュレーション（`simulate_responses()`、V54）**: `simulate_responses(source, *,
   n_obs=None, key, parameters=None, theta=None, group=None)` は `SimulatedData`（`responses`: 項目名の列と
   `int64` のコード $0..K-1$ の DataFrame で `fit()` にそのまま渡せる、`theta`: $(N,)$ か $(N,D)$、
   `group`: ラベルか `None`）を返す。乱数は明示した JAX の PRNG キーから取る（`score(method="PV")` と同じ）。
   キーを $\boldsymbol\theta$ 用（さらに群ごとに分割）と $N\times J$ 個の一様乱数用に分けるので、`key` から
   再現できる。**回答。** 推定に使うカーネルそのもの（`_core._item_log_probs` を jit したもの。
   `compile_problem(nodes=)` がグリッドの代わりに引いた点を置き、bifactor / two-tier の次元縮約を省く。
   求積点を作らないので求積法の因子数の上限は効かず、9 因子までのモデルと `Quadrature.adaptive_qmc()`
   で推定した結果も使える）による
   カテゴリ確率 $P_{jk}(\boldsymbol\theta_i)$ から、一様乱数 1 つの逆変換で各回答を引く:
   $$X_{ij}=\min\{k:\ u_{ij}\le F_{jk}(\boldsymbol\theta_i)\}=\#\{k<K_j-1:\ u_{ij}>F_{jk}\},\qquad
   F_{jk}=\textstyle\sum_{c\le k}P_{jc}$$
   （Devroye, 1986, §III.2）。最後の累積確率とは比べないので、$\sum_cP_{jc}$ の丸め誤差で $K_j-1$ を超える
   カテゴリが出ることはない。**潜在特性の生成**（群ごと、推定された／指定された分布から）:
   - `Normal`: $\boldsymbol\mu+\mathbf L\mathbf z$、$\mathbf{LL}^\top=\boldsymbol\Sigma$ は `mean_m`,
     `var_m`, `cor_ij` から作る（表にない相関は 0: bifactor の因子、two-tier の特殊因子）。
   - `NormalMixture`: 成分 $c\sim\mathrm{Cat}(\boldsymbol\pi)$ を引き、`mixture_components` の標準化された
     成分（§16.7）の $N(\mu_c,\sigma_c^2)$ から引く。期待値で平均 $\mu$、分散 $\sigma^2$ に厳密に一致する。
   - `DavidianCurve`: §16.4 の連続密度 $f_k$。$h_k(z)=P_k(z)^2\varphi(z)$ の累積分布関数（$[-12,12]$ 上の
     24 001 点の台形則、線形補間。打ち切られる質量は $k\le10$ で $10^{-16}$ 未満）の逆変換で $z$ を引き、
     $\theta=\mu+\sigma(z-\mu_Z)/\sigma_Z$ とする。
   - `EmpiricalHistogram`: 求積点を推定された重みで引く。推定された分布はこの離散分布そのもの（§4.4）なので、
     値はグリッド上の点だけになる。ビン内でずらすと推定していない分布から引くことになる。
   尤度は連続密度をグリッド上で正規化したもの（§4.4）を使うが、既定のグリッドでは差はモンテカルロ誤差より
   はるかに小さい。**生成元。** `FitResult` はその推定値（`parameters["estimate"]`, `_eta`, `_eh_weights`）を
   使う。`Model` には `parameters`（`Model.fix_from()` と同じ傾き・切片表現の項目バンクで、すべての項目
   パラメタを含む。自由な項目パラメタが残ると `SpecificationError`）が必要。表は全カテゴリを含むダミーの
   回答で `build_table` から作り、潜在分布の値は仕様のもの（`Normal` の mean / var、因子間相関 0、
   `NormalMixture` の開始時の形）。`EmpiricalHistogram` と `DavidianCurve` は推定前に形がないので、
   `theta` を与えない限りエラー。**人数。** `n_obs` は整数（多母集団では群ごと）か群→人数の対応
   （書かない群は 0 人）。行は群の順に並ぶ。`theta`（1 因子は $(N,)$ / $(N,1)$、それ以外は $(N,D)$）を
   与えるときは `n_obs` を省き、多母集団モデルでは行ごとの `group=` ラベルが要る。**範囲外**（#109）:
   欠測の機構とテストデザイン（利用者が `responses` をマスクする）、復元研究の実行枠組み、適合度統計量の
   パラメトリックブートストラップ、適応型テスト。`FitResult._simulate_responses`（1 次元 `Normal`。
   モデルに基づく平行分析で使う、§16.11）は、乱数列と検証済みの結果を変えないためそのまま残す。

## 25. 受験者適合度と残差にもとづく項目適合度（#108）

1. **範囲と API（V53、#108）**: `FitResult.person_fit(data, *, method="EAP", group=None,
   item_names=None, statistics=("lz", "infit", "outfit"))` は受験者 1 人 1 行で、`theta`、要求した統計量
   （`lz`・`lz_star`・`infit`・`z_infit`・`outfit`・`z_outfit`）と `n_items`（回答した項目数）を返す。
   `FitResult.item_fit(data, *, statistics=("s_x2",), method="EAP", ...)` に `"infit"` と `"outfit"` を加える。
   既定は S-X2（§15.40）のままなので既存の呼び出しは変わらず、両方を要求すると残差の列を S-X2 の表に結合する。
   対象は 1 次元モデル（1 群・多群、全項目族、選んだ推定法で `score()` が受け付ける潜在分布）で、欠測は飛ばす。
   `method` は `score()` の能力推定法のうち点推定の EAP・MAP・ML・WLE に限る（PV と EAPsum はエラー）。
   どの統計量も受験者の推定値 $\hat\theta$ で、その受験者の群の項目パラメータを使って評価する。
   #108 で決めたこと: `FitResult` のメソッドにする（`item_fit()` と同じ）、別メソッドではなく `item_fit()` に
   `statistics=` を足す、infit / outfit は全項目族で計算する（mirt と同じ。参照分布は Rasch 系モデルで導かれたもので、
   それ以外では記述的な指標であることをガイドに書く）、$l_z^*$ は R での再計算で照合する（5 項）。
   範囲外: ノンパラメトリックな受験者適合度（U3、$H^T$、caution index）、CUSUM、リサンプリングの p 値、
   TAM の周辺版 infit / outfit、多次元モデル。
   **層。** `_personfit.pattern_statistics`（jit、コンパイル済み問題の一意なパターンに `vmap`）がパターンごとに
   $l_z$・$l_z^*$・回答項目数と項目ごとの残差モーメント $r_{pj}^2$・$W_{pj}$・$C_{pj}$（未回答は NaN）を返す。
   $\theta$ による微分は JAX の自動微分（各カーネルの `log_prob` の `jacfwd`）。`_personfit.mean_square` が
   NumPy で項目方向（受験者）または受験者方向（項目、群ごと）に平均平方と $z$ 値を作る。
2. **$l_z$（Drasgow, Levine & Williams, 1985）**: 回答した項目を $A$、$P_{jk}=P_{jk}(\hat\theta)$ として
   $$l_0=\sum_{j\in A}\log P_{jy_j},\qquad
   \mathrm E(l_0)=\sum_{j\in A}\sum_k P_{jk}\log P_{jk},\qquad
   \mathrm{Var}(l_0)=\sum_{j\in A}\Big[\sum_k P_{jk}(\log P_{jk})^2-\Big(\sum_k P_{jk}\log
   P_{jk}\Big)^2\Big],$$
   $l_z=(l_0-\mathrm E(l_0))/\sqrt{\mathrm{Var}(l_0)}$。mirt の `Zh` の多値版である（mirt は分散を
   $\sum_{k\ne k'}P_kP_{k'}\log P_k\log(P_k/P_{k'})$ と書くが同じ量）。$P_{jk}=0$ の項は 0 とする。
3. **$l_z^*$（Snijders, 2001; 多値項目は Sinharay, 2016）**: $\theta$ の代わりに $\hat\theta$ で評価した $l_z$ は
   分散が 1 より小さい。$l_0-\mathrm E(l_0)=\sum_j a_j$、$a_j=\log P_{jy_j}-\sum_k P_{jk}\log P_{jk}$（平均 0）とし、
   推定量が $\sum_j b_j(\theta)+r_0(\theta)=0$（$b_j=\partial\log P_{jy_j}/\partial\theta$）を解くとする。
   $\sum_j a_j(\hat\theta)$ を $\theta$ のまわりで 1 次展開し、
   $\mathrm E[\partial a_j/\partial\theta]=-\mathrm{Cov}(a_j,b_j)=-\sum_k P'_{jk}\log P_{jk}$ と
   $\hat\theta-\theta\approx(\sum_j b_j+r_0)/\sum_j I_j$ を使うと
   $$l_z^*=\frac{l_0-\mathrm E(l_0)+c\,r_0(\hat\theta)}{\tau},\quad
   c=\frac{\sum_j\sum_k P'_{jk}\log P_{jk}}{\sum_j I_j},\quad
   \tau^2=\sum_j\Big[\mathrm{Var}(a_j)-2c\sum_k P'_{jk}\log P_{jk}+c^2I_j\Big]$$
   を得る（すべて $\hat\theta$ で評価、$I_j=\sum_k P'^2_{jk}/P_{jk}$）。2 値項目では $w_j=\log(P_j/Q_j)$、
   $r_j=P'_j/(P_jQ_j)$ とした Snijders の $l_z^*$ に一致する。推定法の項は ML で $r_0=0$、MAP で
   $r_0=-(\theta-\mu_g)/\sigma_g^2$（群の正規事前分布、§15.22）、WLE で $r_0=I'(\theta)/(2I(\theta))$。
   flexpyirt の WLE は $\log L+\tfrac12\log I$ を最大化する（§15.24）ので $r_0$ は $I'=\partial I/\partial\theta$ を使う。
   これは 1PL / 2PL では Warm の $\sum_jP'_jP''_j/(P_jQ_j)$ と等しいが、3PL / 4PL では異なる。
   EAP にはこの形の推定方程式がないので、`method="EAP"` で `"lz_star"` を要求するとエラーにする。
4. **残差・infit・outfit（Wright & Masters, 1982）**: カテゴリ得点 $0,\dots,K_j-1$ について
   $E_j=\sum_k kP_{jk}$、$r_j=y_j-E_j$、$W_j=\sum_k(k-E_j)^2P_{jk}$、$C_j=\sum_k(k-E_j)^4P_{jk}$ とし、
   受験者が回答した $n$ 項目（または項目 $j$ に回答した $N_j$ 人）にわたって
   $$\mathrm{outfit}=\frac1n\sum\frac{r^2}{W},\quad
   q_{\mathrm{out}}^2=\frac1{n^2}\sum\frac{C}{W^2}-\frac1n,\qquad
   \mathrm{infit}=\frac{\sum r^2}{\sum W},\quad
   q_{\mathrm{in}}^2=\frac{\sum(C-W^2)}{(\sum W)^2}$$
   とする。$q$ の上限は 1.4142、$z=(\mathrm{MS}^{1/3}-1)(3/q)+q/3$（Wilson–Hilferty 変換）。
   カテゴリ得点 $0,\dots,K_j-1$ は名義反応モデルを含む全項目族で使う（mirt と同じ）。$W_j^2<10^{-5}$ のときは
   $W_j=\sqrt{10^{-5}}$ とする（極端な $\hat\theta$ に対する mirt の保護）。多群モデルの項目統計量は群ごとに計算する
   （mirt の `multipleGroup` に対する `itemfit()` と同じ）。重み付きの推定結果はエラー（S-X2 と同じ）。
5. **mirt との違いと照合**: (a) 受験者の `z_outfit` は平方根の中で $n^2$（回答項目数）を使う。mirt の
   `personfit()` は $J^2$（全項目数）を使い絶対値を取るので、欠測のある行だけが異なる。項目の `z_outfit` は項目ごとの
   回答者数 $N_j$ を使う。mirt の `itemfit()` は長さ $J$ のベクトル `N` で `colSums((C / W^2) / N^2)` と書いており、R が
   列方向ではなく行方向に再利用するので、項目ごとの回答者数が違う（欠測がある）と `z.outfit` がずれる（欠測がなければ
   正しい）。(b) $\hat\theta$ が有限でない行（全項目が最低・最高カテゴリのパターンの ML、全欠測の行）は
   統計量を NaN にし、項目統計量からは除く。mirt は $\pm\infty$ を有限な推定値の最大・最小 $\pm0.1$ に置き換える。
   (c) mirt は $l_0$ で選ばれた確率が計算機イプシロン未満なら 1 に置き換えるが、flexpyirt は対数確率をそのまま使う。
   V53 では $l_z$ と受験者の infit / outfit を mirt の `personfit()` と、受験者と項目の $z_{\mathrm{out}}$ を mirt 自身の残差
   モーメントに上の式を当てた値（欠測のないデータでは mirt の値とも）と、項目の infit / outfit を `itemfit(fit_stats = "infit")` と、Rasch モデルの
   lz・infit・outfit を `sirt::personfit.stat()` と、$l_z^*$ を 3 項の式から R で再計算した値（`probtrace()` と中心差分、
   `iteminfo()`。差分の精度が落ちる $|\hat\theta|>10$ は除く）と、単体テストの 2PL の閉じた式および帰無分布の
   シミュレーションと比べる。$l_z^*$ を実装した R パッケージは手元にない（`PerFit::lzstar` はインストールできず、
   2 値項目しか扱わない）。$l_z^*$ は、この照合をオーナーが認めた場合にだけ利用者向け文書に載せる（#108）。

## 26. 多数の群: 群ブロック化した E-step（#79）

1. **問題.** #79 以前の E-step はすべてのパターンをすべての群で評価していた。対数同時確率は
   `einsum("pjk,gjqk->pgq")` のあとで各パターン自身の群を選び、期待度数は群の one-hot を使った
   `einsum("pg,pjk,pq->gjkq")`。どちらも時間 $O(P\,G\,J\,K\,Q)$・メモリ $O(P\,G\,Q)$ で、必要な計算の
   $G$ 倍になる。また Oakes の交差項（§15.20）は jit 内で群の Python ループを展開していたため、
   コンパイル時間とパターンチャンクの走査回数が $G$ に比例して増えた。各パターンはちょうど 1 つの群に属する。
   潜在パラメタは既に `(G, L)` に積まれ、潜在分布の M-step は既に群上の 1 つの `vmap` だった（§4.4、§14）。
2. **決定: 群ブロック.** `compile_problem` は各群の（実在する）パターン行を共通の長さ $B$ のブロックに分け、
   `GroupBlocks` pytree に記録する: `rows (N_B, B)`（平坦なパターン配列への添字。パディングは番兵 $P$）、
   `group (N_B,)`（ブロックの群）、`last (N_B,)`（群の最後のブロックか）。ブロックは群の順に並ぶ。
   `CompiledProblem` の平坦な `(P, J)` 配置は変えないので、E-step 以外の呼び出し側（スコアリング、項目適合度、
   受験者適合度、M2、JSI、ロバスト SE）はそのまま動く。ブロックの添字は派生データで、`compile_problem`
   でだけ作る（コンパイル済み問題の `y` の行・`group`・`counts` を差し替えるコードはない）。
   パディングは度数 0・全欠測の行を読むので寄与しない。
   - **ブロック長**: $B\in\{8,16,\dots,1024\}$ のうち
     $\sum_g\lceil P_g/B\rceil B + 64\,N_B(B)$（パディング込みの行数 + ブロックあたり 64 行相当のオーバーヘッド）
     を最小にするもの。同点なら大きい $B$。パディングの総量は高々 $G(B-1)$ 行。（$N_B$ を 8 の倍数に揃えることも
     試したが、2 群で E-step の計算が 3 倍になったのでやめた。）
   - **適用範囲**: $G\ge2$ の縮約なしモデルすべて。単一群（$G=1$）と bifactor / two-tier
     （§17.1。E-step がブロック格子上で分解されている）は平坦な経路のままで、`CompiledProblem.blocks` は `None`。
3. **ブロック化した E-step.** 群 $g=g(b)$ のブロック $b$ の行 $p\in b$ について
   $$\lambda_{pq}=\log w_{gq}+\sum_f\sum_{j,k}\mathbf 1[y_{pj}=k]\log P^{(g)}_{jkq},\qquad
   h_{pq}=\mathrm{softmax}_q\lambda_{pq},$$
   $$\bar n_{gq}=\sum_{b:g(b)=g}\sum_{p\in b}c_ph_{pq},\qquad
   \bar r_{gjkq}=\sum_{b:g(b)=g}\sum_{p\in b}c_p h_{pq}\mathbf 1[y_{pj}=k].$$
   項目の表 $\log P^{(g)}_{jkq}$ `(G, J_f, Q, K_f)` と潜在分布の対数重み `(G, Q)` は E-step ごとに 1 回計算し
   （従来どおり）、各ブロックは自分の群の切片を取り出して family ごとに `(B, J_f K_f) x (J_f K_f, Q)` の積を
   1 回行う。ブロックは `lax.scan` で畳み込み（1 ステップに $M$ ブロックを `vmap`。§26.10）、$\bar n$ と $\bar r$ を
   ブロックの群の位置にその場で加算する（`.at[g].add`）ので、ピークメモリは $N_B$ によらず
   $O(G J K Q + M B J K Q)$。ブロックごとの事後確率
   $h$ `(N_B, B, Q)` は平坦な `(P, Q)` の行へ書き戻す（どのブロックにも入らない平坦配置のパディング行は
   $\lambda_{pq}=0$・度数 0）。周辺対数尤度、EAP、plausible values、Hessian SE（scan を通した自動微分）、
   E-step はすべてこの経路を通る。計算量は $O(P G J K Q)$ から $O(N_B B\,J K Q)$ になる。
   和の順序が平坦な経路と異なるので、結果は丸め誤差（相対 $\sim10^{-12}$）の範囲で一致し、ビット単位では一致しない
   （回帰テストは `tests/test_many_groups.py`）。
4. **Oakes の交差項**（§15.20）はブロック上の 1 つの `lax.scan` になる。各ブロックはカテゴリの共起を
   現在の群の $C_{q}$（上三角、`(Q, D(D+1)/2)`。§15.20）に、$\bar s_p\bar s_p^\top$ の項を $T_2$ に加える。群の最後のブロック（`last`）
   では `lax.cond` で $\sum_q L_{gq}^\top C_q L_{gq}$ を $T_1$ に足して $C$ を 0 に戻す。群のスコア表は
   ブロックの群（動的な添字）でブロックごとに 1 回取り出し（ブロック内のサブチャンクはそれを使い回し、パディング行だけの
   サブチャンクは `lax.cond` で飛ばす）、トレースされるプログラムは $G$ に依存しない（コンパイル時間は $G$ によらず一定）。
5. **潜在分布.** 潜在パラメタは `(G, L)`（`free_index` も `(G, L)`）に積んだまま。潜在分布の M-step、
   Oakes の自身の Hessian、潜在分布のスコア表は群上で `vmap` する。全群が 1 つの潜在分布の族と静的な形 $L$ を
   共有する（§4.4。群ごとの Davidian / 混合は #75、§27）。jit 内で群の Python ループは回らない。
6. **API.** `Model.with_groups()` は位置引数のマッピングも 1 つ受け取る
   （`with_groups({"ref": Normal.standard()} | {s: Normal.free() for s in schools})`。挿入順が群の順で、
   先頭が参照群）。識別子でない群ラベルや数百の群でも `**` 展開が要らない。アンカー・不変性は従来どおり
   `equal_across_groups()` で 1 回宣言し、`FitResult.latent` は既に群ごとに 1 行の DataFrame。
7. **範囲外・制約（後続課題）.** (a) 多数の群で群ごとに異なる項目パラメタ: 各項目の局所ベクトルは最大
   $G\,P_f$ 個のスロットを持ち、その Newton の Hessian は密（§14.2）なので、完全に非不変な項目は項目あたり
   $O(G^2)$ になる。不変な項目でつないだアンカー付きデザインには影響しない。(b) `se="crossprod"` /
   `"sandwich"` は各パターンを全群の表で微分する（§17.5）ので、チャンク長が $1/G$ で縮む。
   (c) bifactor / two-tier の多母集団モデルは $G$ 倍の平坦な E-step のまま。#153 では見送った。分解した
   対数同時確率（`_bifactor_parts`）と度数の集計（`_bifactor_e_step`。群の one-hot との `einsum`）の両方が
   $G$ 倍なので、ブロック化には両方と縮約モデルの EAP・Oakes の経路の書き直しが要る。一方、このデザインで群が
   数個を超えることはまれ。
8. **照合.** 回帰: 小さな $G$ でブロック化した経路と平坦な経路が $10^{-10}$ で一致すること（推定値、対数尤度、
   Oakes と Hessian の SE、EAP）。V55: 不変なアンカー項目を持つ $G=10$ 群の 2PL を mirt `multipleGroup`
   と照合（VALIDATION.md）。$G=10,50,200$ のベンチマーク（flexpyirt-tutorials、§16.25）で（コンパイル時間、ウォーム時間、
   ピークメモリ）を mirt と比べる。
9. **不変な項目は 1 回だけ評価する（#153）.** パラメタが全群で同じ項目（各パラメタを全群が同じ局所スロットに
   対応させ、固定パラメタは同じ値。アンカー項目と完全に不変な項目）は `FamilyBlock.invariant` で印を付ける
   （`compile_problem` が $G\ge2$ のときに作る静的なタプル。1 群では空）。分配法則
   $$\sum_g\sum_{q,k}\bar r_{gjkq}\log P_{jk}(\theta_q;\xi_j)
   =\sum_{q,k}\Big(\sum_g\bar r_{gjkq}\Big)\log P_{jk}(\theta_q;\xi_j)$$
   により、そうした項目の M-step（§4.3、§14.2）と Oakes の自身の Hessian（§15.20）は、期待度数を先に群で
   足してから項目を 1 群として（長さ 1 の群の軸で）1 回だけ評価する（$G$ 回ではなく）。両方の種類を含む family は
   2 つの静的な部分集合（不変なものはまとめ、残りは群ごと）に分け、それぞれ項目上で `vmap` する。E-step の
   項目の表、Oakes のスコア表（群ごとに中心化する）、$Q(\eta\mid\eta')$ は変えない。これらは $O(GJKQ)$ で、
   Newton の計算に比べて小さい。変わるのは和の順序だけで、Newton 1 ステップは丸め誤差の範囲で一致し、収束した
   M-step は約 $\sqrt{\varepsilon}$（平らな最適点での「減らない」直線探索の分解能）で一致する（回帰テストは
   `tests/test_many_groups.py`）。$G=200$（`manygroups_2pl_g200`）では M-step 1 回が約 340 ms から 30 ms になる。
10. **スーパーバッチにしたブロック化 E-step（#153）.** 小さなブロック $N_B$ 個を逐次の `lax.scan` で回すと、
    各ステップの行列積が小さすぎる。ブロック化した E-step は scan の 1 ステップで $M$ ブロックを取り、`vmap` で
    まとめて評価する。各ブロックは $\bar n$ `(Q,)` と $\bar r$ `(J_f, K_f, Q)` の寄与を返し、ステップごとに
    1 回の scatter-add でブロックの群の位置に足す（同じ群が重なれば加算される）。$M$ は作業領域（one-hot
    $B\sum_fJ_fK_f$、対数同時確率と事後確率 $2BQ$、取り出した表と度数の寄与 $2Q\sum_fJ_fK_f$。単位は浮動小数点数）が
    `_E_STEP_BATCH_BYTES`（32 MiB）に収まる最大のブロック数（上限 $N_B$）。ブロックの列は番兵行（度数 0）だけの
    ブロックで $M$ の倍数に詰める。ピークメモリは $N_B$ によらず有界のまま。逐次の畳み込みとの違いはやはり和の順序だけ。
    ブロック化した対数同時確率（バッチ長付きの `lax.map`）は既にこの形だった。
11. **計測（#153）.** `fit()` の 2 回目以降の時間（秒）。`benchmarks/run_flexpyirt.py --quick` で、#151/#152 を含む
    develop と交互に、共有マシンの 8 コアに固定して計測（負荷 4〜50 なので目安）。通常の EM / SQUAREM、`se=None`:
    `manygroups_2pl_g10` 1.78 → 0.83 / 0.40 → 0.26、`manygroups_2pl_g50` 15.0 → 4.96 / 4.01 → 1.92、
    `manygroups_2pl_g200` 142 → 35.8 / 42.4 → 14.6。`se="oakes"` では G = 200 の通常の EM が 136 秒から 38.1 秒になる。
    1 群の 2PL（5000×40）は変わらない（通常の EM で 0.29 → 0.33 秒、ノイズの範囲。プールする項目がなく、1 ステップ 1 ブロック）。
    通常の EM の反復回数は同じ。SQUAREM は平らな G = 50 / 200 の最大値で停止が 1〜8 反復ずれる（対数尤度の差は 1e-3 以内）。

## 27. 群ごとの Davidian 曲線と正規混合（#75）

1. **範囲.** `DavidianCurve`（§4.4、§16.4）と `NormalMixture`（§4.4、§16.7）を `with_groups()` モデルの潜在分布として
   使えるようにする。各群が自分の平均・分散・形（Davidian の角度 $\boldsymbol\phi_g$、混合の生の平均・生の分散・ロジット）を持ち、
   項目パラメタはアンカーでつながった 1 組（FIPC では `fix_from()` で固定）。1 群のときと同じく、等間隔格子上の 1 次元モデルのみ。
2. **モデルごとに 1 つの族（決定）.** 全群が同じクラスと同じ `degree`（Davidian）・`n_components`（混合）を使う。族や次数を
   混ぜる（例: 参照群は `Normal`、焦点群は `DavidianCurve`）と `SpecificationError`。理由: 潜在ブロックは 1 つの静的な種類で
   `(G, L)` に積まれており（§26.5）、混在には $L$ の群ごとのパディングと、全群で全族を評価する `lax.switch` が要る。また主な用途は
   混在なしで実現できる: $\boldsymbol\phi=\mathbf 0$ の Davidian 曲線は正規密度**そのもの**なので、Davidian モデルの中で正規のままに
   したい群は、パラメタ表（`table=`）でその群の `phi_*` 行を 0 に固定すれば格子上でちょうど $N(\mu_g,\sigma^2_g)$ になる。混合には
   正規分布にちょうど一致する要素がない（成分の重みを 0 にする必要がある）ので、混合モデルの中の正規の群は提供しない。
3. **識別.** `Normal` と同じ（§4.5、§14.5）。既定では参照群を標準化し（`mean = 0`・`var = 1` を固定、形は 1 群のときと同じく自由）、
   各焦点群は `DavidianCurve(k, free_mean=True, free_var=True)` / `NormalMixture(k, free_mean=True, free_var=True)` で
   `mean`・`var` を自由にし、同じアンカーのグラフで検査する（潜在分布の行はどの族でも `mean`・`var` という名前）。各群の形は
   1 群のときと同じくその群のデータで識別される（§16.4・§16.7 の解析的な標準化が形と位置・尺度を分ける）。FIPC: `fix_from()` で
   項目を固定し、全群が平均と分散を自由にしてよい。
4. **コア.** 新しいものはない。`LatentBlock` は既に静的な `(davidian_degree, mixture_components)` とともに `(G, L)` のパラメタを持ち、
   対数重み・潜在分布の M-step（$\sum_q\bar n_{gq}\log w_{gq}$ のマスク付き Newton）・Oakes の自身の Hessian・潜在分布のスコア表は
   群上で `vmap` され、$G\ge2$ では E-step が群ブロック化される（§26）。EM は単調のままで、Oakes の恒等式も群ごとに厳密。
5. **外側の層.** `FitResult.latent` は群ごとに 1 行（混合は群ごとの標準化した成分つき）。退化した混合の警告（§16.7）は群ごとに
   行い、群名を示す。EAP・ML・WLE・PV の採点は受験者の群の密度を使う（MAP は使えないまま。§16.4、§16.7）。`item_fit()`
   （S-X2、Orlando & Thissen, 2000）は Lord–Wingersky の期待度数表に各群の求積重み $w_{gq}$ を使い、重みしか要らないので、
   1 群でも多群でも Davidian・混合モデルで使えるようにする（自由度からはその群の自由な潜在分布パラメタを形も含めて引く。
   `Normal` と同じ）。既定の重みの `link()` は選んだ群の推定密度で積分する（変更なし）。`simulate_responses()` は各群の密度から
   引く（変更なし）。JSON は 1 群のときと同じく群ごとの潜在分布の指定を保存するので形式は変わらない（`schema_version` は 8 のまま）。
   SE: `oakes` と `hessian`。`crossprod` / `sandwich` は使えないまま（§17.5）。これらの族で引き続き使えないもの: `m2()`、
   `information()`、`EAPsum`。
6. **照合（V56）.** mirt の `multipleGroup()` は平均・分散が自由な群ごとの Davidian を持たず（"not currently supported"）、
   `dentype = "mixture-k"` は潜在クラスモデルで、群ごとの混合密度ではない。V19・V22 が 1 群で行うのと同じく、V56 は格子上で
   正規化した標準化密度（Davidian は `dcurver::ddc`、混合は各成分を格子上で正規化してから混ぜる）を
   `multipleGroup(customGroup = createGroup(...))` に与えて厳密な離散化モデルを mirt で推定し、mirt の解を独立な R の周辺対数尤度
   上の Newton ステップで磨き、R の Richardson Hessian による SE、mirt の Oakes SE、`probtrace()` から R で計算した EAP、
   群の推定値で固定した同じ `customGroup` の 1 群 mirt オブジェクトでの `itemfit()` による群ごとの S-X2 を記録する。

## 28. 初回実行: コンパイルと前処理（#154）

16 コアの共有 x86 Linux マシンで 2 コアに固定（`taskset -c 8,9`）、求積点 61、`TOL = 1e-4`。数値はすべて新しい
プロセスでの測定。ここでの初回の推定は 4〜17 秒かかり、そのほとんどが JAX のトレースと XLA のコンパイルである。
Python の前処理は 1〜2 群なら 0.05〜0.1 秒。

1. **SQUAREM: ループの 1 回で EM 写像を 1 回（採用）。** #154 より前の SQUAREM の `while_loop` 本体には EM 写像
   $F$（E-step と M-step）が 3 つあった: $\theta_1=F(\theta_0)$、$\theta_2=F(\theta_1)$、安定化の $F(\theta')$。
   それに安全策の対数事後密度も加わる。XLA はそれぞれを別々にコンパイルするので、SQUAREM のコンパイルは通常の EM より
   2.9〜4.5 秒長かった。ループは 1 回の繰り返しで EM 写像を 1 回だけ評価し、状態（`_SquaremState`）に `phase`
   （0, 1, 2 = 3 つの評価のどれが次か）を持つ。phase 0 は $\theta_1$ と $\theta_0$ での対数尤度・対数事後密度を記録する。
   phase 1 は $r,s,v$、ステップ長、バックトラックした候補を以前とまったく同じに作り（§4.6）、$\theta'$ を phase 2 に
   渡すか $\theta_2$ を採る（フォールバック、評価 2 回）。phase 2 は $F(\theta')$ を採る（評価 3 回）。SQUAREM の 1 反復は
   phase 1（フォールバック）か 2 でだけ終わり、そのときだけ反復数・変化量・履歴を更新して（ほかの回は `mode="drop"` で
   書かない）停止規則を調べる。計算とその順序は 3 つのコピーを持つ本体と同じなので、推定値・履歴・反復数・評価回数は
   変わらない（テストの SQUAREM のテストと mirt との照合はそのまま通る）。EH 版（`_squarem_eh`、§15.36）も
   $(\eta,\sqrt w)$ で同じことをする。コンパイル時間（トレース + lower + XLA、2 回の測定）:

   | ケース | 通常の EM | 変更前の SQUAREM | 変更後の SQUAREM |
   |---|---|---|---|
   | 2PL 1000 × 20 | 3.7〜3.8 秒 | 6.6〜7.0 秒 | 4.3〜4.9 秒 |
   | GRM(4) 2000 × 20 | 4.9〜5.7 秒 | 8.4〜10.0 秒 | 4.3〜4.6 秒 |
   | 2 群 2PL 6000 × 30 | 5.0〜6.2 秒 | 8.6〜10.7 秒 | 6.6〜8.3 秒 |

   HLO のテキストの大きさは通常の EM の 2.4 倍から 1.2〜1.3 倍になる。ウォームの時間はノイズの範囲で変わらない
   （ループの回数は最大 3 倍になり、各回に `lax.switch` がある）。
   - **不採用: EM 写像を入れ子の `jax.jit` のサブルーチンにする**（#154 の提案）。JAX はサブルーチンを 1 回だけ
     トレース・lower する（トレース + lower が0.9〜1.4 秒短くなる）が、XLA の CPU のパイプラインは最適化の前に
     呼び出しをすべてインライン展開するので、XLA の時間は変わらなかった（2PL 4.8〜5.2 秒 対 4.9〜5.2 秒、
     2 群 8.0〜10.6 秒 対 6.2〜7.8 秒）。サブルーチンの要らない phase 付きのループで置き換えた。
2. **`enable_compilation_cache(path=None, *, min_compile_time=0.0)`（採用、明示的に呼んだときだけ）。** flexpyirt の
   import は JAX の設定に触れない（CLAUDE.md 原則 4）。この公開関数が、`jax_compilation_cache_dir`（既定は OS の
   ユーザーキャッシュのディレクトリの下の `flexpyirt/jax`）と `jax_persistent_cache_min_compile_time_secs`（既定 0。
   JAX の 1 秒のしきい値では flexpyirt のプログラムの多くが書かれない）を設定する明示的な呼び出しである。同じ形の
   あとのプロセスはコンパイル済みの実行ファイルを読み込み、結果はビット単位で同じ（2 つのプロセスを走らせて比べる
   テストがある）。キャッシュのキーには形が入るので、パディング後のパターン数（§4.1）や群の数が違えばコンパイルし直す。
   JAX はディレクトリを最初にキャッシュを読み書きするときに読むので、ほかの JAX のコードがコンパイルしたあとでも
   効く（テストで確認）。呼ぶ前にコンパイルしたプログラムは書かれない。CI は自分の `JAX_COMPILATION_CACHE_DIR` を使い続ける（CONTRIBUTING.md）。
3. **パックした行でのパターン圧縮（採用）。** `compress_patterns` は `np.unique(np.column_stack([group, y]), axis=0)` で
   $(N, J+1)$ の行を構造化レコードとして並べ替えていた。各列を最小値だけずらし、
   $b_c=\lceil\log_2(\max_c-\min_c+1)\rceil$ ビット（最低 1）のビットフィールドとして上位から `uint64` の語に詰める
   （`_pack_rows`）。欠測のある 2 値項目は 2 ビットで、1 語に 32 項目入る。詰め方は単射で順序を保つので、1 語なら
   `np.unique`、複数語なら `lexsort` で、以前とまったく同じ一意な行・順序・度数・逆引きが得られる（ハッシュではないので
   衝突の確認は要らない）。Hypothesis のテストで以前の実装と比べる。ベンチマークのデータ（N ≤ 40 000、J ≤ 40）での
   短縮は 10〜40 ms で、$N$ と $J$ とともに大きくなる。
4. **多数の群での前処理（採用）。** $G=200$（`manygroups_2pl_g200`、40 000 行）で `prepare` + `compile_problem` は
   1.2 秒かかっていた。重い箇所は #154 が挙げたところではなかった。`coerce_groups` は $N$ 個のラベルの集合を群ごとに
   作り直していた（0.69 秒。ラベルを 1 回 `np.unique` して異なるものだけを引くようにした）。`_check_identification` は
   群ごとに表を絞り込み、自由パラメータの id について pandas の `groupby` を回していた（0.59 秒。群の番号の NumPy 配列、
   union-find のための（free id, 群）の組の `np.unique` 1 回、アンカー 1 つの警告のための `bincount` にした）。
   `build_table` は項目の行を 1 回だけ作って群ごとに繰り返し（固定値・事前分布・初期値は項目とパラメータで決まり、
   群によらない）、行ごとの `dict` ではなく列で組み立てる（0.16 秒 → 0.12 秒）。合計 1.2 秒 → 0.52 秒。パラメータ表、
   コンパイルしたすべての配列、識別のエラーと警告は 16 のモデル（1 群と多群、EH、Davidian、事前分布、項目間の等値、
   2 因子）で以前と同一。`compile_problem` の（群, 項目, パラメータ）ごとのループ（$G=200$ で 0.1 秒）はそのままにした。
   残りのコストは多くの小さな検査に散らばり、どれも 0.16 秒以下で、数秒のコンパイルに比べて小さい。

## 29. 任意の float32 ウォームアップとパターン軸のシャーディング（#156）

1. **問題。** コンシューマ向け GPU の `float64` は `float32` の 1/32–1/64 の速さで、`float32` はどこでもメモリ転送量が
   半分になる。推定値と情報行列には `float64` が要る（CLAUDE.md の原則 4）。`float32` の分解能は相対 $10^{-7}$ 程度で、
   対数尤度 $-4.5\times10^{5}$ は 0.03 程度までしか分からず、Newton 法や SQUAREM の安全装置はその分解能で値を比べる。
2. **決定: `BAEM(warmup_dtype="float32")`、既定はオフ。** 指定すると `fit()`（`_run_em`）はまず、同じ jit 済みの
   `em` / `squarem` を `_core.cast_floats(problem, float32)`（`CompiledProblem` の浮動小数点の葉をすべて変換し、
   整数の葉・静的フィールド・pytree の構造は変えない）の上で、`float32` にした `eta0` から、最大変化が `warmup_tol`
   $=\max(10\,\mathtt{tol},10^{-3})$ 未満になるまで回す。結果を `float64` に戻し、`float64` の範囲に切り詰め（`float32`
   に丸めた範囲は少し外にあることがある）、EH の重みは正規化し直す。そこから**元の**問題で通常の `float64` の実行を始め、
   `tol` で止める。`loglik`、`log_posterior`、`history`、`n_iter`、収束の警告、SE はすべてこの実行から得る。
   ウォームアップの対数尤度・対数事後密度・推定値・EH の重みのどれかが有限でなければ、`FlexpyirtWarning` を出して
   捨て、`float64` の実行は `eta0` から始める（このとき既定とビット単位で同じ）。`FitResult.n_warmup_iter` は `float32`
   の反復回数。JSON スキーマ 10 は `method.warmup_dtype` と、正のときだけ `n_warmup_iter` を保存する。`fit()` の x64
   チェックはそのままで、グローバル設定には触れない。`warmup_dtype=None` では `float32` のコードを通らないので、既定は
   ビット単位で変わらない。
3. **コアを変えずに済んだ理由。** コアは入力の dtype で配列を作る（`dtype=prob.nodes.dtype`、`eta0.dtype`、Python の
   スカラーは弱い型）ので、変換した問題からは EM 全体が `float32` でトレースされる。スケールしない定数が 1 つあり、
   SQUAREM の EH モーメント検査（`< 1e-10`、§15.34）は `float32` では必ず失敗するので、そこでは安全装置が EM の
   ステップに戻る。ウォームアップが遅くなるだけ。
4. **一致。** 2 つの実行は同じ EM の道筋をたどるが別の点で止まるので、一致は `tol` 程度（同じ線形収束の 2 つの停止点の
   距離）で、ビット単位ではない。V59: V11 と V14 の mirt 照合はウォームアップありでも通常の許容誤差で通る。純粋な
   `float64` とは `tol=1e-7` で推定値 $10^{-5}$ 以内、対数尤度 相対 $10^{-8}$、Oakes SE 相対 $10^{-4}$。注意（docstring
   に記載）: 極大が複数ある場合（`NormalMixture`、3PL）は初期値が変わると別の極大に着きうる。平らな尾根（EH と
   SQUAREM）では停止点が `tol` より大きく動く（純粋な EM と純粋な SQUAREM の差 0.19 に対して 0.018）。
5. **ウォームアップの許容誤差。** `2pl_n20000_j40` / `3pl_n5000_j30` での測定（試作、ウォーム、通常の EM）:
   `warmup_tol` 1e-3 → 19+9 / 32+19 反復、3e-4 → 25+3 / 45+8、1e-4 → 28+2 / 54+2（ウォームアップ + `float64`）。
   厳しくしても時間は減らず（CPU では `float32` の 1 反復は `float64` の約 70%）、`float32` の雑音の床で止まる。issue
   の $\max(10\,\mathtt{tol},10^{-3})$ をそのまま使い、オプションにはしない。
6. **ベンチマーク（CPU、共有の 16 コア Linux マシンの 2 コア、`taskset -c 12,13`、61 点、`tol=1e-4`、ウォームは 3 回の
   中央値）。** base は #153 WIP の先端 `738120b`、new はこのブランチの既定、warmup はこのブランチで
   `--warmup-dtype float32`。

   | ケース | SQUAREM | SE | base | new | warmup | 反復 new → warmup + f64 |
   |---|---|---|---|---|---|---|
   | 2PL 1000×20 | なし | なし | 0.106 | 0.096 | 0.125 | 18 → 13+5 |
   | 2PL 5000×40 | なし | なし | 0.489 | 0.464 | 0.580 | 32 → 21+11 |
   | 2PL 20000×40 | なし | なし | 1.468 | 1.440 | 1.227 | 28 → 19+9 |
   | 2PL 20000×40 | あり | なし | 1.219 | 1.109 | 1.101 | 5 → 4+2 |
   | 2PL 20000×40 | なし | oakes | 1.972 | 2.034 | 1.810 | 28 → 19+9 |
   | GRM 2000×20 | なし | oakes | 0.334 | 0.383 | 0.294 | 24 → 16+8 |
   | 3PL 5000×30 | なし | なし | 0.693 | 0.698 | 0.661 | 51 → 32+19 |
   | 3PL 5000×30 | あり | なし | 0.533 | 0.474 | 0.513 | 8 → 7+3 |
   | 2 母集団 6000×30 | なし | なし | 0.889 | 0.955 | 0.777 | 105 → 61+44 |
   | 2 母集団 6000×30 | あり | なし | 0.527 | 0.560 | 0.623 | 11 → 12+5 |

   単位は秒。base と new の差は雑音だけ（既定の経路は変わらない。マシンは共有で、実行ごとのばらつきは ±10% 程度）。
   ウォームアップは最大の通常 EM のケースでウォームを 15–19% 減らし、SQUAREM では効果がなく（もともと反復が少なく、
   `float64` の段階で加速をやり直す）、小さな問題では遅くなり、プログラムをもう 1 つコンパイルする（コールドはどのケースも
   5–15 秒増えた）。`tol=1e-4` で $|\Delta\log L|\le4.5\times10^{-5}$。そこで CPU では既定は `None` のまま。このオプションは
   GPU 向けで、GPU では測っていない（このマシンにはない）。
7. **不採用: パターン軸の SPMD シャーディング。** 試作: $P$ をデバイス数の倍数にパディング（度数 0、全欠測）し、`y`、
   `counts`、`group` を `NamedSharding(Mesh(devices, ("p",)), PartitionSpec("p"))` で `device_put` する。GSPMD が平らな
   E-step の einsum を $P$ で分割し、all-reduce を入れる。正しさ: 強制した 2 つのホストデバイス
   （`--xla_force_host_platform_device_count=2`）で、EM の結果は単一デバイスと対数尤度が相対 $1.6\times10^{-15}$、Oakes の
   情報行列が相対 $7\times10^{-10}$ で一致した。しかし同じ 2 コアで、ウォームの EM は `2pl_n20000_j40` で 1.146 → 0.969 秒
   （−15%、雑音に近い）、`2pl_n5000_j40` で 0.333 → 0.316 秒、`information_oakes` は 0.52 → 0.99 秒になった。パターンの
   チャンク（$P$ を形を変えて `lax.map`）が再シャーディングを強いるため。群ブロックの E-step（§26）は任意の行で
   `y_pad[rows]` を集めるので `y` 全体を all-gather することになり、二因子・二層モデルの経路は確かめていない。採用するには
   Oakes のチャンク配置をシャーディングに合わせ、多群のブロックをデバイスごとに並べ、複数デバイスのテストを書く必要があり、
   CPU ではそれに見合う効果がない。複数 GPU のハードウェアでの後続に回す。平らな E-step に要るのは上のパディングと
   `device_put` だけ。

## 30. 多数のモデルのバッチ推定（#157）

1. **範囲.** 1 つの設計（同じデータ・項目・カーネル・格子で、制約・初期値・パターン度数だけが異なる）の多数のモデルを推定する
   ワークフローは、それらを 1 つのコンパイル済みカーネルで実行する: `FitResult.dif()` と `dif_screen()` の各ラウンドの尤度比検定の
   再推定、多初期値推定（`fit(n_starts=...)`）。リサンプリングしたパターン度数（パラメトリック・ノンパラメトリックブートストラップ）は
   カーネルが扱える（`counts` を積む。テスト済み）が、公開 API はまだない。ブートストラップ SE にはそれ自身の検証が要る（10 項）。
2. **コア（`_batch.py`）.** `stack_problems` は $M$ 個のモデルの `CompiledProblem` と初期値を受け取り、どのモデルの目的関数も変えずに
   形を揃える: (a) $\eta$ を最長の $n_{\max}$ までゼロで埋める。埋めた座標はどの `free_index` からも読まれないので M-step が書かず、
   パラメタ変化量と SQUAREM のノルムに 0 を加えるだけで、事前分布ブロックは「事前分布なし」で埋める。(b) 各族の局所スロットを最大の
   スロット数まで未使用スロット（`slot_free_index = -1`、範囲 $\pm\infty$）で埋める。マスク付き Newton はこれを固定のままにする（§14.2）。
   (c) 項目を群について合算する（§26.9、静的なフラグ）のは、すべてのモデルで不変なときだけ。M-step は和の順序だけが変わる。
   全モデルで等しい葉（反応・節点・群・ブロック。DIF では添字以外のすべて、多初期値ではすべて）は積まずに共有し（メモリ $1\times$）、
   それ以外の葉にはモデル軸を先頭に付ける。揃えても木構造が異なるモデル（項目間の等値制約の成分が異なるなど、§16.1）は `None` を
   返し、シェルが 1 つずつ推定する。`run_batch` は 1 つの `jit`（木構造と静的な設定がキー）の中でモデルにわたって `em` / `squarem` を
   実行するので、DIF 分析全体のコンパイルは項目ごとではなく 1 回になる（各項目が自分の静的な `invariant` タプルを持つため、項目ごとの
   `fit()` のループは項目ごとにコンパイルし直していた）。
3. **モデルごとの凍結（vmap）.** 述語がバッチ化された状態に依存する `lax.while_loop` を `jax.vmap` すると、未収束のモデルが **1 つでも**
   ある間は本体を実行し、収束したモデルの状態は自分の述語による `select` で保たれる。したがって収束したモデルのパラメタ・反復回数・
   履歴は、そのモデル自身のループが残したとおりになる（テスト: 不動点から始めたモデルは自分の 1–2 回で止まり、もう一方は 10 回を超えて
   続く）。代償が 2 つある: 最も遅いモデルが収束するまで全モデルを進める（$\sum_m T_m$ ではなく $M\max_m T_m$ モデル反復）ことと、
   本体の中の `lax.cond`（SQUAREM の安全装置の分岐）が両方の分岐を評価する `select` になること。
4. **CPU とアクセラレータ（決定）.** `run_batch(parallel=None)` は GPU / TPU では `vmap` を使い、E-step の作業領域が `BATCH_BYTES`
   （256 MiB。モデルあたり、平坦な E-step の対数同時確率と事後確率 $2PQ$ と度数 $G\sum_fJ_fK_fQ$、またはブロック化 E-step 自身の
   32 MiB、§26.10）に収まるチャンクに分ける。チャンクの大きさは均等にし、最後のチャンクはモデルを繰り返して埋めるので、どのチャンクも
   同じカーネルを使う。CPU では同じカーネルの中で全モデルに `lax.map` を使う: コンパイルは 1 回で、各モデルが自分の `while_loop` を
   自分の収束まで回す（凍結した分の計算も両分岐の評価もない）。CPU には `vmap` が埋めるべき空きレーンがない（コアは 1 つのモデルの
   行列積ですでに使われている）ので、そろえて進めると計算が増えるだけ: 下の測定では CPU 上の `vmap` の暖機後の時間は
   ループの 0.94–1.28 倍とばらつき（DIF で 1.28 倍）、`lax.map` はループの暖機後の時間（1.00–1.02 倍）と 1 回のコンパイルを両立する。
5. **単独の推定との一致.** バッチの各モデルは、自分の `fit()` の不動点に収束許容誤差の範囲で到達するが、ビット単位では一致しない:
   バッチ化（またはスキャン）したカーネルは丸めが異なり、バッチで合算されない項目（2c）は群ごとの M-step の経路をとり、その収束した
   Newton ステップは $\sqrt\varepsilon$ 程度でしか一致しない（§26.9）。EM はこの差を増幅する（25 反復で約 $10^{10}$ 倍）ので、停止時の
   変化量が `tol` を 1 反復早く・遅く越えることがあり（通常の EM: テストで $|\Delta T|\le1$）、収束付近で $\sim10^{-12}$ しか違わない
   対数事後を比べる SQUAREM の安全装置は、異なる反復で発動しうる（21 回と 17 回の例。$\eta$ は $10^{-8}$ まで一致）。6 つの DIF の
   再推定（2 群 2PL、`tol=1e-6`）での測定: EM は反復回数が一致し、$\max|\Delta\eta|\le3\times10^{-10}$、$|\Delta\ell|\le2\times10^{-12}$。
   SQUAREM は $\max|\Delta\eta|\le3\times10^{-7}$。バッチで推定したモデルの Oakes SE は $10^{-10}$ まで一致（EM）。issue の「全スライスで
   $10^{-14}$」は実装の性質ではないので、テストは収束許容誤差での一致を確かめ（`tests/test_batched_fits.py`）、`dif()` / `dif_screen()` /
   混合の既存の mirt 照合テストもそのまま通る。
6. **シェル.** `fit._fit_tables(spec, data, tables=..., se=...)` は推定をバッチにした `[fit(..., table=t) ...]`。各テーブルを `fit()` と同じく
   準備・コンパイルし、各結果は `fit()` と同じ `_finish`（警告、モデルごとの SE、表）を通る。`se` は `"oakes"`・`"hessian"`・`None` だけ
   （バッチを使う呼び出し側に必要な分）。`dif_tests`（LRT）はまず全テーブルを作り、1 つのバッチで推定する。`dif_screen` は各ラウンドに
   必要な推定（`_Screen.prefetch`: LRT では $F\cup\{i\}$ と $F\setminus\{i\}$、Wald では SE 付きの $F\cup\{i\}$）を、項目ごとの検定の前に
   キャッシュへまとめて入れる。テーブルと初期値は以前と同じ。
7. **多初期値の API（決定）.** `fit(..., n_starts=1, start_scale=0.5, key=None)`。初期値 1 は通常の初期値。初期値 $m\ge2$ は各自由
   パラメタを範囲の制約が消える尺度（§15.47 の変換: 恒等、$\log(x-l)$、$\log(u-x)$、$\operatorname{logit}((x-l)/(u-l))$）で摂動する:
   $z^{(m)}=z(\eta^{(0)})+s\,\varepsilon^{(m)}$、$\varepsilon\sim N(0,I)$。どの初期値も範囲の厳密に内側にある（EH の重みは摂動しない）。
   $n_{\text{starts}}>1$ では `key`（JAX の PRNG キー）が必須で、推算値（§8）と同じく結果は構成上再現できる。報告する解は、収束した
   初期値のうち対数事後が最大のもの（どれも収束しなければ全初期値から）。最良から $\max(10^{-6}, 10^{-10}|\ell|)$ 以内の初期値は同点とし、
   番号の小さいものを採るので、ほかの初期値が本当によいときだけ初期値 1 以外になる。SE はその初期値だけで計算する。`FitResult.starts`
   （start, loglik, log_posterior, converged, n_iter, best）は JSON に保存しないので、形式は変わらない（`schema_version` はそのまま）。
   不採用: `BAEM` の選択肢にする（`BAEM` は保存され、初期値は EM の設定ではない）、別の関数にする（検証・コンパイル・結果はすでに
   `fit()` が持つ）。
8. **加速とウォームアップ.** バッチは `BAEM` が選ぶ関数（`_core.em`、`_core.squarem`、`_core.anderson`（§15.50））を回し、
   §15.49 の `mixture` M-step もそのまま渡す。各モデルは自分の安全装置と停止規則を持つ（Anderson は `vmap` と `lax.map` の
   両方でテスト済み）。§29 の `float32` ウォームアップはモデルごとの 2 段階の推定なのでバッチにしない。`warmup_dtype` を
   指定した `fit(n_starts > 1)` は `SpecificationError`、`_fit_tables`（DIF の再推定）は 1 つずつ推定する。
9. **測定**（16 コアの Linux、`taskset -c 14,15`、CPU、`benchmarks/run_batched.py`。cold = コンパイルを含む新しいプロセス、warm =
   続く 2 回の中央値。マシンは共有なので、約 10 % 未満の warm の差はノイズ）:

   | 作業 | 基準（1 つずつ）cold / warm | `vmap` バッチ cold / warm | `lax.map` バッチ（CPU で採用）cold / warm |
   |---|---|---|---|
   | `dif30`: `dif(scheme="drop")`、30 項目、2×2000、2PL | 199.1 / 7.63 s | 16.7 / 9.74 s | 13.3 / 7.63 s |
   | `mix16`: 16 初期値、`NormalMixture(2)` 2PL、2000×20 | 12.9 / 4.53 s | 15.1 / 5.41 s | 13.2 / 4.59 s |

   `vmap` の `mix16` は別の実行で 4.23 秒（warm）だった。`vmap` の暖機後の時間は反復回数のばらつきと負荷に左右され、`lax.map`
   は常にループと同じ。単独の推定（`benchmarks/run_flexpyirt.py`、基準とこのブランチ）はノイズの範囲で変わらない:
   `twogroup_2pl_n6000_j30` の SE なし通常 EM の warm は基準 0.98 / 0.91 秒（2 回）に対し新 0.91 / 0.90 秒、
   `grm4_n2000_j20` は 0.34 / 0.23 秒に対し 0.24 / 0.26 秒。全スイートのほかのケースは、反復回数と対数尤度が同一のまま
   −29 %〜+31 % の両方向にばらつき、負荷平均 30–45 のマシンでのノイズ（単独の推定の経路自体は変わらない: `fit()` は同じ
   jit 済みの `em` / `squarem` を呼び、結果を作るコードが `_finish` に移っただけ）。
10. **不採用・先送り.** (a) CPU での `vmap`（4 項）。(b) バッチの圧縮（収束したモデルを除いて残りをバッチし直す）: 実行中に形が変わるので
   ホストとの往復と大きさごとの再コンパイルが要り、1 回のコンパイルという目的に反する。CPU では `lax.map` がすでに凍結した分の計算を
   避けている。(c) 静的な `invariant` タプルの代わりに動的な合算マスク: 合算は項目の静的な分割（§26.9）で、動的なマスクでは両方の経路を
   評価することになる。2 群なら、一部のモデルでだけ自由にした項目の合算しない M-step は、合算するときの約 2 倍のコスト。(d) 公開の
   ブートストラップ（リサンプリングした `counts`）: カーネルは扱える（テスト済み）が、SE の推定量、反復数、収束しなかった反復の扱いに
   先に設計と検証の対象が要る。(e) `se="sandwich"` / `"crossprod"` のバッチ化: パターンごとのスコアの経路はバッチの対象外で、バッチを
   使う呼び出し側はこれらを使わない。

## 31. 準モンテカルロ求積と 4〜6 因子のモデル（#164、#283）

1. **範囲。** `Quadrature.qmc(n_points=5000, *, mean=None, cov=None)` は、等間隔と Gauss–Hermite の直積格子に並ぶ
   3 つ目の求積で、$D=2,\dots,6$ 因子の多次元 `Normal` モデル用（`MAX_QMC_FACTORS = 6`。10 項までは 5）。`with_factors()` は
   ここでは 5 因子まで受け付けた（§41.11 からは 9）。直積格子は $D\le3$ のままで、$D\ge4$ で求積を指定せずに `fit()` すると `Quadrature.qmc()` を案内する
   `SpecificationError` になる。1 因子（したがって 1 次元専用の EH・Davidian 曲線・混合）と、E-step が低次元の直積格子を
   使う双因子・二層モデル（§17.1、§17.2）では QMC を受け付けない。Smolyak の検討（§12 の 6）で、3 次元を超える道として
   重みが正の QMC を選んだことを受けたもの。
2. **節点。** Halton 点（Halton, 1960）。点 $q=1,\dots,Q$ の成分 $m$ は、$m$ 番目の素数（2, 3, 5, 7, 11）での $q$ の基数逆数。
   $q=0$（立方体の原点）は $-\infty$ に写るので除く。標準節点は $\mathbf z_q=\Phi^{-1}(\mathbf u_q)$（`scipy.special.ndtri`）で、
   固定・決定論的。Sobol ではなく Halton にしたのは、点数が 2 のべきに縛られず、構成が数行でテストで厳密に検査できるから。
   素の Halton 点は高次元で質が落ちる（大きな基数で座標が相関する）ので、それも最初に上限を 5 にした理由の一つ。
   $D=6$ ではスクランブルした列と同じ精度だった（10 項）。
3. **重み。** 提案分布 $N(\mathbf m,\mathbf C)$、$\mathbf C=\mathbf L\mathbf L^\top$ のもとで、節点は
   $\boldsymbol\theta_q=\mathbf m+\mathbf L\mathbf z_q$、固定の対数基底重みは
   $$b_q=-\log Q+\tfrac12\lVert\mathbf z_q\rVert^2+\log|\mathbf L|
   =-\log Q-\log\phi(\boldsymbol\theta_q;\mathbf m,\mathbf C)+\text{定数}$$
   で、群 $g$ の潜在重みは
   $w_{gq}=\operatorname{softmax}_q\big(b_q+\log\phi(\boldsymbol\theta_q;\boldsymbol\mu_g,\Sigma_g)\big)$、つまり
   $N(\boldsymbol\mu_g,\Sigma_g)$ に対する重要度再重み付きの QMC である。§15.44 の Gauss–Hermite の構成で直積則を QMC 点に
   置き換えたもので、同じ `CompiledProblem.node_log_base` を通る。重みは正なので、E-step、潜在分布の厳密な M-step、
   EM の単調性、SQUAREM、Oakes の恒等式は変わらず、コアには手を入れない。提案分布がなければ $\mathbf m=\mathbf 0$、
   $\mathbf C=\mathbf I$。
4. **2 段階（決定）。** 重要度比 $\phi(\cdot;\boldsymbol\mu,\Sigma)/\phi(\cdot;\mathbf m,\mathbf C)$ の分散が有限なのは、
   $\mathbf C^{-1}\Sigma$ の固有値がすべて 2 未満のときだけである。標準の提案分布で因子が等相関なら最大固有値は
   $1+(D-1)\rho$ で、$\rho=0.5$ では 3 次元でちょうど 2、4 次元で 2.5 になる。実測（3 次元、$\rho=0.5$）: $N(\mathbf 0,\mathbf I)$
   の節点での 1 段階では、5,000 点で項目パラメタが $5.3\times10^{-2}$、20,000 点でも $3.4\times10^{-2}$ ずれる。そこで、
   提案分布のない qmc 求積で `fit()` すると、標準節点で EM を 1 回回し、提案分布を推定された潜在分布の平均と共分散
   （群の平均）にして再コンパイルし、1 段目の推定値から EM をもう一度回す。各段階の中では節点が固定なので、
   各段階はそれ自身の離散化尤度に対する厳密な EM である。報告する推定値・SE・対数尤度・反復履歴は 2 段目のもの。
   `FitResult` は移した求積を保持するので、採点と JSON
   （`{"type": "qmc", "sequence": "halton", "n_points": Q, "mean": [...], "cov": [[...]]}`）は同じ節点を使う。利用者が
   提案分布を与える（`mean=`・`cov=`、または `with_proposal()`）と 1 段目は省く。潜在分布を $N(\mathbf 0,\mathbf I)$ に
   固定したモデルでも省く予定（探索的モデル、§41.5）。mirt の `QMCEM` は毎サイクル節点を
   $\boldsymbol\mu+\operatorname{chol}(\Sigma)\mathbf z_q$ に動かす。比は 1 に保たれるが、EM が上っていく固定の離散化尤度が
   なくなる。共分散が平均から大きく離れた群が複数あると、外れた群の精度が落ちる。
5. **$D\ge4$ の正規潜在分布。** `latent_param_names` は 5 因子まで（パラメタ数は $2D+D(D-1)/2$、$D=4$ で 14、$D=5$ で 20）。
   正定値性は相関行列の Cholesky 分解で調べる（Compile 層では NumPy。`mvn_log_weights` では勾配を止めた行列の分解で判定し、
   二重の `where` で正定値でない側を単位行列に置き換えるので、微分は有限で、正定値でない候補は NaN を返す。$D=2,3$ と同じ）。
   $D=2,3$ の経路は変えていない。
6. **$D=4,5$ での機能。** Oakes・ヘッセ行列・サンドイッチの SE つきの当てはめ、EAP・MAP・ML・WLE の採点、`item_fit()`
   （S-X2）、`m2()`、`local_dependence()`、`link()`、`information_matrix()`、`test_information(direction=)`、
   `simulate_responses()`、JSON は QMC 節点の上で動く（4 因子の当てはめで動くことを確認。参照値との一致を確かめたのは
   $D\le3$ だけ）。推算値は $D>3$ で `SpecificationError`（パターンごとの格子が $n^D$ で増える。推算値の格子の範囲は
   節点の最小値と最大値を使うようにした。直積格子では最初と最後の節点に等しい）。1 次元専用だった機能は引き続き例外を出す。
7. **精度（実測）。** 2PL、因子あたり 5 項目、$N=2{,}000$、`BAEM(tol=1e-8)`、2 コア。項目パラメタ（と相関）の差の最大絶対値:

   | ケース | 参照値 | 求積 | max\|Δ 項目\| | max\|Δ 相関\| | 時間 |
   |---|---|---|---|---|---|
   | 3 次元、$\rho=0.5$ | Gauss–Hermite $21^3$（64 秒） | QMC 1,000 | 0.021 | 0.0065 | 32 秒 |
   | | | QMC 5,000 | 0.0051 | 0.0012 | 58 秒 |
   | | | QMC 5,000、1 段階 | 0.053 | 0.027 | 41 秒 |
   | | | 等間隔 $15^3$（既定） | 0.0036 | 0.0002 | 36 秒 |
   | 4 次元、$\rho=0$ | 1 次元の個別の当てはめ（厳密な分解） | QMC 1,000 | 0.013 | – | 11 秒 |
   | | | QMC 2,000 | 0.015 | – | 15 秒 |
   | | | QMC 5,000 | 0.0070 | – | 47 秒 |
   | | | QMC 10,000 | 0.0023 | – | 79 秒 |

   この大きさでは QMC の誤差は $Q$ について単調ではない。既定の 5,000 点（mirt の `QMCEM` と同じ）で参照値との差は
   およそ $10^{-2}$ 以内で、3 次元の既定の直積格子と同程度。
8. **検証の状況。** 厳密な恒等式、細かい直積格子、厳密に分解した尤度と照合し（`tests/test_quadrature_qmc.py`）、mirt とも
   照合した（V60）。`Quadrature.qmc(10_000)` で当てはめた 4 因子の確認的 2PL は、$13^4$ の直積格子での mirt の通常の EM と、
   項目パラメタで 5.3e-3、相関で 2.0e-3、対数尤度で 0.48、Oakes の SE で 0.55% 以内で一致する。参照値に予定していた mirt
   自身の `QMCEM` はこのケースで失敗する（相関が 0.91〜0.97 へずれ、対数尤度が下がる。VALIDATION.md V60）。これも節点を
   固定する理由の一つ。V60 が夜間の CI で通るまで、QMC は README と利用者ガイドに載せない（ROADMAP）。
9. **コスト。** EM の 1 反復は直積格子と同じく $O(PJKQ)$。5,000 点の E-step は 3 次元の既定格子の 1.5 倍で、1 段目でおよそ
   倍の仕事になる。$\boldsymbol\theta$ に線形な項目モデルでは項目についての積がなくなり（#152、#283。§4.2）、$O(PQD)$ と $PQ$ 回の
   指数関数が残る: 5 次元、2PL 50 項目、2,000 パターンの 1 反復は 5,000 点で 0.14 秒、20,000 点で 0.48 秒、一時メモリは
   38 MiB と 131 MiB。
10. **6 因子（#283、2026-12-23 計測。決定: `MAX_QMC_FACTORS = 6`、ただし 16,384 点以上）。**
    `studies/shared_qmc_six_factors.py`、2PL、$N=1500$、潜在分布は $N(\mathbf 0,\mathbf I)$。
    - *厳密な推定値での対数尤度。* 独立クラスター（V78a の設計で因子あたり 4〜15 項目）では、厳密な値が 1 次元の積分の
      積になる。Halton 点と、スクランブルした Sobol 点（3〜5 シードの範囲）の合計の誤差、有効節点数
      $1/\sum_qh_{pq}^2$ の受検者についての中央値:

      | 項目数 | $Q$ | Halton | Sobol | 1 人あたりの RMS（Halton） | 有効節点数 |
      |---|---|---|---|---|---|
      | 24 | 16,384 | −0.62 | −0.95〜+0.40 | 0.020 | 422 |
      | | 65,536 | −0.05 | −0.33〜+0.16 | 0.006 | 1,674 |
      | | 196,608 | −0.02 | ±0.07 | 0.003 | 5,055 |
      | 36 | 16,384 | −2.74 | −2.70〜+0.80 | 0.044 | |
      | | 65,536 | −0.73 | −1.56〜+1.24 | 0.015 | |
      | | 196,608 | −0.03 | −0.02〜+0.18 | 0.006 | |
      | 60 | 16,384 | −8.45 | −11.35〜−4.60 | 0.10 | 67 |
      | | 65,536 | −0.65 | −4.10〜−0.97 | 0.034 | 258 |
      | | 196,608 | +0.43 | −0.83〜+0.05 | 0.030 | 757 |
      | 90 | 16,384 | −20.9 | −35.5〜−23.4 | 0.21 | 27 |
      | | 65,536 | −3.1 | −7.3〜−1.0 | 0.08 | 98 |
      | | 196,608 | −1.9 | −3.0〜+0.2 | 0.046 | 287 |

      スクランブルした Halton 点も同程度だったので、素の列のままにする。誤差は §41.11 の議論のとおり項目数とともに増え、
      90 項目では最も不利な受検者の有効節点数が 1.5〜5.6 しかない。
    - *推定値。* 1 次元の個別の推定 6 つ（厳密な最大値）と比べた最大の誤差（標準誤差を単位とする。Halton / Sobol 1 シード）と、
      失われた厳密な対数尤度:

      | 項目数 | $Q$ | 傾き | 切片 | 失われた対数尤度 |
      |---|---|---|---|---|
      | 24 | 4,096 | 0.34 / 0.23 | | |
      | | 16,384 | 0.07 / 0.05 | 0.04 / 0.06 | 0.01 / 0.01 |
      | | 65,536 | 0.02 / 0.02 | 0.02 / 0.01 | 0.00 / 0.00 |
      | 60 | 16,384 | 0.22 / 0.16 | 0.30 / 0.23 | 0.35 / 0.21 |
      | | 65,536 | 0.10 / 0.06 | 0.08 / 0.05 | 0.05 / 0.02 |
      | | 196,608 | 0.06 / 0.04 | 0.04 / 0.03 | 0.01 / 0.01 |
      | 90 | 16,384 | 0.40 / 0.24 | 0.41 / 0.60 | 0.83 / 0.90 |
      | | 65,536 | 0.15 / 0.12 | 0.19 / 0.22 | 0.20 / 0.14 |
      | | 196,608 | 0.06 / 0.04 | 0.09 / 0.11 | 0.05 / 0.04 |

    - *V78c の探索的モデル*（24 項目、自由パラメタ 153）を 16,384 点で推定し、mirt の MH-RM と比べた: 切片 0.050（Halton）と
      0.045（Sobol。許容誤差 0.077）、共通性 0.037 と 0.035（0.045）、負荷量 0.049 と 0.043（0.060）。固定した適応節点で
      起きた推定値の暴走（§41.11、短い段）は起きず、最大の傾きは 1.9、この推定値での適応型の対数尤度と節点上の値の差は
      5 以内。EM 写像は 426〜573 回。
    - *推定全体。* `fit()` で Oakes の SE まで、24 項目、8 コア固定、共用のマシンで実行した（負荷は 14〜55 で、時間に添えた。
      時間は順位の目安）:

      | 因子 | 節点 | 項目の最大誤差 | 相関 | SE | 時間 | 最大メモリ |
      |---|---|---|---|---|---|---|
      | 無相関、厳密な推定と比較 | 共通、16,384 | 0.07 SE | – | 1.5% | 57 秒（負荷 14） | 1.2 GiB |
      | | 共通、65,536 | 0.02 SE | – | 0.5% | 222 秒（26） | 3.2 GiB |
      | | 適応、2,048 | 0.07 SE | – | 1.1% | 543 秒（34） | 1.5 GiB |
      | 相関あり（$\rho=0.4$）、共通 65,536 点（363 秒、3.2 GiB）と比較 | 共通、16,384 | 0.05 SE | 0.009 | 1.6% | 135 秒（46） | 1.2 GiB |
      | | 適応、2,048 | 0.56 SE | 0.012 | 2.4% | 1,257 秒（55） | 1.7 GiB |

      相関のある場合には厳密な参照がない。4 項の 2 段階が 6 因子でも働くことは示すが、どちらの節点が真の値に近いかは示さない。
      Oakes の情報行列はパターン $\times$ 節点の配列を持つので、メモリは $PQ$ に比例して増える（65,536 点、1,500 パターンで 3.2 GiB）。
    - *決定。* 16,384 点なら 24 項目・6 因子のモデルは適応節点に課している許容誤差（V78a、V78c）を満たすので、6 因子を認める
      （V105）。それより少ない点は `SpecificationError` にする: 既定の 5,000 点では、何も言わずに許容誤差を外れるため。
      項目数による警告は出さない。65,536 点での誤差は 60 項目で 0.1 SE、90 項目で 0.2 SE 程度で、適応節点が代わりになる
      （長いテストほど事後分布は正規に近づくので向いているはずだが、ここでは計測していない）。7 因子は調べておらず、適応節点のまま。`MHRM` と `SOMALA` の結果の既定は、
      6 因子以上では適応節点のまま。

## 32. 射影 IRT（`project()`）

1. **概要.** 射影 IRT（Ip, 2010）は、多次元モデルの項目を 1 つの因子の上で記述する。各項目の反応関数から局外因子
   $\boldsymbol\theta_{-f}$ を積分で消し、
   $$\bar P_j(y\mid\theta_f)=\int P_j(y\mid\theta_f,\boldsymbol\theta_{-f})\,
   g(\boldsymbol\theta_{-f}\mid\theta_f)\,d\boldsymbol\theta_{-f},$$
   その周辺トレースを同じ型の 1 次元項目モデル $P_j(y\mid\theta_f;\xi^*_j)$ で近似する。射影したパラメタ $\xi^*_j$ は
   射影先の因子（双因子モデルでは一般因子）の尺度のままで、局外因子による局所依存を取り込むので、多次元モデルを使わずに
   1 次元モデルで $\theta_f$ を推定できる（短縮版、リンキング、CAT の項目バンク。Stucky, Thissen & Edelen, 2013）。
   **項目モデル（決定、#173）.** どの項目モデルをどの方法で射影できるかは、各方法が何を計算するかで決まる。
   - *閉じた式: 2PL、GRM、3PL、4PL.* 閉じた式（4 項）は、周辺ロジスティック曲線
     $\bar\sigma_j(\theta_f)=\int\sigma(\mathbf a^\top\boldsymbol\theta+d)\,g(\boldsymbol\theta_{-f}\mid\theta_f)\,
     d\boldsymbol\theta_{-f}$ をロジスティック曲線で近似する。Ip (2010)、Stucky et al. (2013)、Chalmers et al. (2026) が
     導き、示しているのは M2PL→2PL と MGRM→GRM（GRM の累積曲線 $P(y\ge k)$ はそれぞれこの形の曲線）。反応関数が、
     $\boldsymbol\theta$ によらない係数でこの曲線のアフィン関数になっている項目ならどれにも当てはまり、3PL・4PL はそうなっている。
   - *3PL・4PL: 漸近線はそのまま引き継ぐ.* $P_j(1\mid\boldsymbol\theta)=g+(u-g)\sigma(\mathbf a^\top\boldsymbol\theta+d)$
     はロジスティックのアフィン関数なので、積分はそのまま通り、$\bar P_j(1\mid\theta_f)=g+(u-g)\,\bar\sigma_j(\theta_f)$ が
     厳密に成り立つ。$\mathbf a^\top\boldsymbol\Phi_{\cdot f}>0$ なら、線形予測子の条件付き平均は $\theta_f$ とともに $\mp\infty$
     に向かい、条件付き分散 $v$ は一定（4 項）なので、両端で $\bar\sigma_j\to0$、$\bar\sigma_j\to1$ となり、周辺トレースの漸近線は
     $g$ と $u$ そのもの。下側・上側の漸近線は意味（射影先の因子の低い端・高い端で正答する確率）を保ち、近似されない。近似するのは
     2PL の部分だけ。3PL・4PL の項目の射影は 2PL 部分の射影で、$a^*$ と $d^*$ は 4 項のとおり、$g^*=g$、$u^*=u$。引用した論文は
     漸近線を扱っていないが、必要なのは上の恒等式と $\bar\sigma_j$ の射影だけで、論文以上の近似はいらない。mirt の
     `Ip2010()`・`FA.projection()` も同じ列（`a1` と名前が `d*` の列）を変換し、`g` と `u` は出力しない。
   - *MML でも $g$ と $u$ は親モデルの値のまま.* mirt の `pirt()` は 3PL を既定の表で推定し直すので、$g$ も推定し直す。
     ここでは $g$ と $u$ をどの方法でも射影後の表の固定行（親モデルの推定値）にし、MML は $a^*$ と $d^*$ だけを推定する。
     理由: (i) 周辺トレースの漸近線は（上のとおり）厳密に分かっていて、自由な $g$ はかわりにロジスティック部分の近似誤差を
     吸収してしまう。$\theta_f\to-\infty$ で $\bar\sigma_j(\theta_f)\approx\exp\big((\mathbf a^\top\boldsymbol\Phi_{\cdot f})
     \theta_f+d+v/2\big)$ は速さ $\mathbf a^\top\boldsymbol\Phi_{\cdot f}$ で減衰し、$a^*<\mathbf a^\top\boldsymbol\Phi_{\cdot f}$
     の近似ロジスティックより速いので、自由に推定すると $g$ が漸近線から離れてその差を吸収する（シミュレーションした双因子 3PL の
     mirt での確認で、自由な $g$ は親モデルの値から最大 0.012 ずれた）。(ii) 事前分布がないと（射影では事前分布を外す）$g$ の識別は
     弱く、$\mathbf a^\top\boldsymbol\Phi_{\cdot f}\approx0$ の項目では周辺トレースが平らなので識別されない。(iii) 閉じた式と MML が
     同じ漸近線を報告し、射影した項目バンクも親モデルの漸近線を保つ。$g$、$u$ の標準誤差は（固定行なので）報告しない。親モデルの
     ものがそれにあたる。mirt では、`pars = "values"` で得た `sv` の `g`・`u` を親モデルの推定値、`est = FALSE` にして
     `pirt(m, pars = sv)` とすると同じになる。
   - *GPCM・名義・ユーザー定義の項目: MML だけ.* 定数を除くと、MML-PIRT の目的関数は
     $-\sum_q\bar n_j(\theta_q)\,\mathrm{KL}\big(\bar p_j(\cdot\mid\theta_q)\,\big\|\,P_j(\cdot\mid\theta_q;\xi^*_j)\big)$
     （$\bar p_j=\bar r_j/\bar n_j$ はノード $q$ での親モデルの周辺トレース）: 射影した項目は、受検者のいる場所で重み付けて、
     周辺トレースに最も近い同じ型の項目である。これは M-step で推定できるどの項目モデルでも定義でき、そのため Chalmers et al.
     (2026) は MML-PIRT を一般的な方法とし、mirt の `pirt()` はどの `itemtype`（`customItem` も）でも推定し直す。型によって
     変わるのは近似の近さだけで、これは 2PL でも同じこと。閉じた式は当てはまらない: GPCM と名義モデルの隣接カテゴリのロジット
     $\log P_k/P_{k-1}$ は $y\in\{k-1,k\}$ を与えたときだけロジスティックで、その事象の確率は $\boldsymbol\theta$ による。
     そのため $\boldsymbol\theta_{-f}$ を積分で消す操作は、GRM の累積曲線のように各ロジットに別々には働かない（mirt の
     `"LKA"`・`"FA"` は名前が `d*` の列をすべて縮めるが、ここではそれに従わない）。ユーザー定義の核は形が分からない。
     これらの項目は閉じた式では `SpecificationError`。
   - *Rasch と PCM: どの方法でも拒否.* 傾きが 1 に固定されているが、射影後の傾き $a^*$ は
     $\mathbf a^\top\boldsymbol\Phi_{\cdot f}$ より小さい（4 項）。1 のままでは射影にならず、自由にすると項目モデルが変わる
     （2PL・GPCM になり、それはそのモデルとして推定できる）。
2. **API.** `flexpyirt.projection` の `project(result, data, *, method="MML", factor=None, item_names=None,
   se="oakes") -> FitResult`。`flexpyirt` から再公開する。`method` は `"MML"`（Chalmers, Falk & Reise, 2026。mirt
   `pirt(estimator = "MML")`）、`"logistic_kernel"`（Ip, 2010。mirt `"LKA"`）、`"normal_ogive"`（Stucky et al., 2013。
   mirt `"FA"`）。`factor` は射影先の因子名（mirt `project`。既定は最初の因子）。戻り値は通常の 1 次元 `FitResult`
   （$N(0,1)$、親モデルの 1 次元 `Quadrature`）なので、得点推定、情報量、図、`to_json()` がそのまま使える。`data` はすべての
   方法で必須: `"MML"` は E-step に必要で、射影後の表は `prepare()` で作る（閉じた式は本来データなしで計算できるが、
   シグネチャを 1 つにし、どの方法でも射影モデルの対数尤度を報告するため）。
   **親モデル.** `Normal` 潜在分布の 1 群の多次元モデル: 双因子・2 層モデル（射影先は主因子。特殊因子は §17.1 の
   ブロックグリッドが自分の項目にしかその座標を持たないので拒否）と、積グリッドの確認的モデル（`with_factors()`、任意の
   因子）。射影先の因子は平均 0・分散 1（射影後の尺度）でなければならない。
   **ウェイト付きの親モデル**（`fit(..., weights=)`、#173）: `project(..., weights=)` に同じウェイトを渡す。ウェイト付きの
   親モデルでは必須、ウェイトなしの親モデルでは拒否。`FitResult` にはウェイトの合計だけが保存され、それが相対 $10^{-10}$ で
   一致しなければならない。2 つのコンパイル済み問題がウェイトを持つので、親モデルの E-step とそれによる周辺表 $\bar r$ は
   ウェイト付きになり、MML はウェイト付きの $Q^*$ を最大化し、`loglik` もウェイト付き（結果に `_sum_weights` を設定する）。
   閉じた式はウェイト付きの推定値と共分散をそのまま使う。MML の SE はウェイト付き目的関数の情報量の逆行列（3 項）で、
   `fit(..., weights=)`（§17.4）と同じく度数ウェイトでだけ分散の推定になるので、`se=` では `FlexpyirtWarning` を出す。
   射影のデザインベースのサンドイッチは用意しない。mirt も同じ: `pirt()` はウェイト付きの親モデルの E 表を使い、
   `pirt(m, survey.weights = w)` はウェイトを内部の `mirt()` 呼び出しに渡す（V61f）。1 次元、多群、EH・Davidian・混合の推定、傾きが固定の項目（Rasch、PCM）、閉じた式では 2PL・3PL・4PL・GRM 以外の
   項目（1 項）は `SpecificationError`。
   **射影後の表.** 項目と項目モデルは同じで、`Normal()` は $N(0,1)$ に固定。3PL・4PL の漸近線（親モデルの推定値に固定、
   1 項）を除くすべてのパラメタは、親で固定されていても、射影モデルの既定の表と同じ自由・固定にする:
   すべてのパラメタを固定した親モデル（項目バンクの双因子較正を `fit(..., table=)` で読み込んだもの）も射影でき、射影先の因子に
   負荷しない項目も傾きは自由になる（相関を通じて射影先とつながるため）。項目間でパラメタを共有せず、事前分布は外す。`loglik` は
   射影モデルでのデータの周辺対数尤度で、最大化した値ではないので、親モデルとの尤度比検定には使えない（Chalmers et al., 2026、
   注 3）。`se_method` は `"projection_oakes"`、`"projection_complete"`、`"projection_hessian"`（MML）、`"projection_delta"`
   （閉じた式）。JSON で有効な値として追加した（保存される名前は変えていないのでスキーマは変えない）。`se` は `"oakes"`（既定）、
   `"complete"`、`"hessian"`、`None`。閉じた式では `None` 以外はデルタ法を意味する。
3. **MML-PIRT**（Chalmers, Falk & Reise, 2026）. 親モデルの推定値 $\hat\eta$ での E-step（§4.2、§17.1）が各項目の
   グリッド（共有の積グリッド、または縮約モデルでは項目のブロックグリッド）上の $\bar r_{jk}(\boldsymbol\theta_m;\hat\eta)$ を
   与える。射影先の座標が $\theta_q$ のノードについて合計すると、1 次元グリッド上の周辺期待度数表
   $$\bar r_{jk}(\theta_q)=\sum_{m:\ \theta_{mf}=\theta_q}\bar r_{jk}(\boldsymbol\theta_m;\hat\eta)$$
   になり（双因子モデルでは項目のブロックの特殊ノード $t$ についての和）、各項目は
   $$Q^*_j(\xi^*_j)=\sum_q\sum_k\bar r_{jk}(\theta_q)\log P_{jk}(\theta_q;\xi^*_j)$$
   を 1 回だけ最大化する。表は 1 回計算するだけで更新しない。これは度数を固定した §4.3 の項目 M-step なので、
   `_core._m_step_items` をそのまま使い（親モデルの型ごとの表は、項目の列番号で射影モデルの型の並びに並べ替える）、最大変化が
   $10^{-10}$ 未満になるまで繰り返す（1 回に 5 ニュートンステップ、最大 500 回）。初期値: ロジスティック核の
   閉じた式。ノードの射影先座標は最も近い 1 次元ノードに対応させる
   （`_projection.node_map`）。ブロックグリッドも積グリッドもその 1 次元グリッドから作るので、この対応は正確。
   **推定値での E-table.** mirt は最後の E-step の表、つまり最後の反復に入るときのパラメタで計算した表を保持する。ここでは
   $\hat\eta$ で E-step を実行する。両者の差は収束判定の許容誤差の程度（V61 は `TOL = 1e-10`）。
   **共分散**（`se=`）. $I_{\bar r}=-\nabla^2\sum_jQ^*_j$（$\hat\xi^*$ で、周辺表を固定。項目間でブロック対角）、
   $I_c=-\nabla^2Q(\xi\mid\xi)$（射影モデル自身の E-step で同じもの）、$I_o$ を射影モデルの観測情報量（Oakes, 1999;
   `_core.information_oakes`）とする。`"complete"` は $I_{\bar r}$ の逆行列（mirt `SE.type = "complete"`）で、表を既知の
   データとして扱うので最も小さい。`"hessian"` は $I_o$ の逆行列（mirt `"Richardson"`）。`"oakes"`（既定）は
   $I_{\bar r}-(I_c-I_o)$ の逆行列: Oakes の恒等式 $-\partial^2Q/\partial\xi^2-\partial^2Q/\partial\xi\,\partial\xi'$ で、第 1 項を
   周辺表から、交差項（欠測情報量 $I_c-I_o$）を射影モデルの E-step から取ったもの。これが mirt の `pirt()` の既定の計算:
   その `mirt()` 呼び出しは 2 階微分の項では表を固定する（`technical = list(fixedEtable = )`）が、Oakes の交差項では 1 次元
   モデルの E-step を計算し直す（`"Louis"` も同じ値）。双因子 2PL で mirt の `"complete"`、`"Richardson"`、`"Oakes"` の SE を
   相対 $10^{-6}$ で再現して確かめた。論文は $\Sigma=I^{-1}(\hat\xi^*)$ とだけ書いている。射影モデルが周辺表に完全に当てはまる
   ときは $I_{\bar r}=I_c$ で、`"oakes"` は `"hessian"` に一致する。どれも親モデルの共分散を使わないので、表そのものの不確かさは
   伝播しない。
4. **閉じた式**（Ip, 2010; Stucky et al., 2013）. $\boldsymbol\theta\sim N(\mathbf 0,\boldsymbol\Phi)$、$\Phi_{ff}=1$ のとき、
   $\theta_f$ を与えた線形予測子は正規分布: $\mathbf a^\top\boldsymbol\theta\mid\theta_f\sim
   N\big((\mathbf a^\top\boldsymbol\Phi_{\cdot f})\theta_f,\ v\big)$、$v=\mathbf a^\top\boldsymbol\Phi\mathbf a-(\mathbf a^\top
   \boldsymbol\Phi_{\cdot f})^2$。ロジスティックを $\Phi(c\,x)$ で近似して積分すると
   $$a^*=s\,\mathbf a^\top\boldsymbol\Phi_{\cdot f},\qquad d^*_k=s\,d_k,\qquad s=(1+c^2v)^{-1/2}$$
   で、$c=16\sqrt3/(15\pi)$（Ip のロジスティック核）または $c=1/1.702$（Stucky et al. の正規オージャイブ: 標準化負荷
   $\lambda=(\mathbf a/1.702)/\sqrt{1+\lVert\mathbf a/1.702\rVert^2}$ による $a^*=1.702\,\lambda_f/\sqrt{1-\lambda_f^2}$ と
   $d^*=d\,a^*/a_f$ は、直交因子でのこの式）。**相関のある因子.**
   mirt の `"LKA"`（`Ip2010`）は $\rho=0$ と射影先以外の傾きの和を、`"FA"` は `summary()` のパターン負荷を使う。どちらも
   双因子モデル（項目ごとに局外因子 1 つ、直交）では上の式に一致し、因子が相関すると異なる。そのときは上の条件付き分散が
   正しい。**共分散.** デルタ法 $J\,\widehat{\mathrm{Cov}}(\hat\eta)\,J^\top$、$J=\partial\xi^*/\partial\eta$ は閉じた式を
   通した `jax.jacfwd`（潜在相関も含む）。親モデルに共分散がなければ `None`（mirt `FA.projection_SE`）。
5. **（まだ）含めないもの.** Rasch と PCM の項目、GPCM・名義・ユーザー定義の項目の閉じた式（1 項）、別の型への射影（mirt `itemtype`）、複数因子への射影（mirt の `model` > 1 と長さ 2 以上の
   `project`）、多群（mirt `invariance`）、`shortform` オプション（代わりに `project()` の結果から一部の項目を使う）。
6. **検証（V61）.** `bfactor()` の推定に対する mirt `pirt()`: `"MML"` の推定値と 3 種類の SE、`"LKA"`・`"FA"` の推定値
   （と `FA` のデルタ法 SE）。双因子 2PL（Ip, 2010 の表 3 の設計、3% 欠測）と一般因子だけの項目を含む双因子 GRM で、mirt の
   親モデル推定値での比較と、推定から通しの比較の両方。単体テスト: 特殊因子 1 つの双因子モデルと、同じモデルを直交 2 因子の
   確認的モデルとして推定したものが同じ射影を与える（ブロックグリッドと積グリッド）、周辺表の合計が観測したカテゴリ度数に
   一致する、相関のある因子で閉じた式が正規オージャイブ核に対して厳密（数値積分）、Ip の数値例（$a=2.63$、$a_s=3.07$、
   $d=-1.49$ から $a^*=1.274$、$d^*=-0.721$）、2 層モデルの各主因子への射影、エラー。**他の項目モデル（V61c–e）.** 双因子 3PL（`pirt(pars = )` で `g` を固定した MML、
   `"LKA"`、`"FA"`）、双因子 GPCM、双因子名義モデル（MML）を、mirt の親モデル推定値と通しで、V61 と同じ許容誤差で照合。
   単体テスト: $g=0$、$u=1$ の 3PL・4PL の親モデルは同じ値の 2PL の射影を与える（どの方法でも）、漸近線は親モデルの値の固定行、
   ユーザー定義の 2PL は組み込みと同じ射影になる、閉じた式は GPCM とユーザー定義の項目を、どの方法も Rasch を拒否する。

## 33. 進捗表示（`progress=True`）

1. **問題。** EM、DIF の再推定、モデルに基づく平行分析の反復は数分かかることがあり、終わるまで何も表示されなかった。
   EM は全体が `lax.while_loop` の中で走る（§4.6）ので、Python のループから反復を報告できない。
2. **決定: キーワード引数 `progress: bool`** を `fit()`、`dif()`、`dif_screen()`、
   `model_parallel_analysis()`、`dimensionality()`、`m2()`、`item_fit()`、`person_fit()`、`bootstrap()`、`jsi()`、`screen_common_items()`、
   `FitResult.score()`、実験的な Gibbs サンプラー（7 項）に足す。既定は `False` だったが、8 項で `True` にした。`BAEM` のフィールドにはしない。表示だけを変えて推定値は変えず、
   `BAEM` は結果と JSON に保存されるため。出力先は `sys.stderr`（書き込むたびに参照するので、pytest の `capsys` や
   Jupyter のストリーム捕捉でも見える）。処理ごとに 1 行の状態表示を `\r` で上書きし、最後に要約行で終える。
   更新は 0.1 秒に 1 回に間引き、最後の状態は必ず書く。依存は増やさない（tqdm は使わない）。
3. **EM。** `em()`、`squarem()`、`anderson()` は静的引数 `on_iteration`（既定 `None`）を取る。`None` ならトレースされるプログラムは
   従来と同じで、`progress=False` の負担はない。関数を渡すと、各反復の後に
   `jax.debug.callback(on_iteration, it, loglik, log_posterior, change, n_em_evaluations, ordered=True)`
   を呼ぶ（値は履歴に入れるものと同じ）。段階に分けた SQUAREM のループ（§28.1）と Anderson の棄却された候補（§15.50）では
   ループの 1 回が反復を終えるとは限らない。そのときは直前の反復番号を繰り返し、ホスト側の表示器が重複を捨てる。
   `float32` のウォームアップ（§29）があると、2 回の実行がそれぞれ 1 行を使う。渡す関数はモジュール直下の関数（`_progress.em_iteration`）にする。`jax.jit` は
   静的引数でコンパイル結果をキャッシュするので、呼び出しごとのクロージャだと最初の呼び出しのものがキャッシュに残る。この関数は
   `fit()` が呼び出しの間だけ登録した表示器に転送する（XLA はホストコールバックを別スレッドで実行するので、`ContextVar`
   ではなくモジュール直下のスタック）。表示器が登録されていなければ何もしない。
4. **再推定する関数とバッチ推定。** バッチ推定（§30）は EM のループを vmap し、コールバックを渡さない。そのため
   `fit(n_starts > 1)` はすべての初期値で 1 行とその要約、`dif()` はまとめて走る再推定の間 1 行、`dif_screen()` は
   ラウンドと、まとめてまたは 1 つずつ推定する推定の番号（と項目）を表示する。`model_parallel_analysis()` は反復の回数、
   `dimensionality()` は実行中の診断名を表示し、`progress` を `model_parallel_analysis()` に渡す。
   内側の `fit()` は `progress=False` で呼ぶので、同時に 1 つの処理だけが行を使う。
5. **1 回で終わる計算。** `m2()`、`item_fit()`、`person_fit()` には数えるループがないので、行には段階を表示する。`m2()` は周辺とヤコビ行列、
   群ごとの周辺の共分散、2 次形式、帰無モデル。`item_fit()` は期待表、続いて S-X2 を項目（と群）ごとに、最後に infit / outfit の
   ための推定。`person_fit()` は推定、続いて統計量。`bootstrap()` は段階（各複製の作成かシミュレーション、まとめて・1 つずつの推定、
   `statistic` の評価）と反復の数、`jsi()` は除く項目、`screen_common_items()` は除外の段階と残った項目数を表示する。
   `bootstrap()` は表示行の中で本体 `_bootstrap_impl` を呼ぶので、出す警告のスタックレベルが 1 つ深くなる。`_m2.m2_statistic` は表示行を受け取る（`None` なら何も表示しない）。
6. **テスト。** `tests/test_progress.py`: 進捗の有無で推定値が同じこと、状態行と要約行が出ること（通常の EM、SQUAREM、
   EH の SQUAREM、DIF、平行分析、得点の推定、Gibbs）、表示器なしのコールバックが何もしないこと、`progress` を持つ公開関数の既定が
   すべて `True` であること、環境変数で止まること、端末でなければ要約行だけを書くこと（8 項）。このモジュールは conftest の
   `FLEXPYIRT_PROGRESS=0` を戻し、pytest の捕捉を端末として扱う。
7. **得点の推定と Gibbs サンプリング。** `FitResult.score()` には数えるループがない。各方法は異なる反応パターン全体への 1 回の
   コンパイル済み呼び出しで（§8、§15.52）、表示のためだけに Python のバッチに分けると、コンパイルとメモリの使い方が変わる。
   そこで 5 項と同じく行には段階を表示する。回答の符号化、続いて `"<method> on P response patterns (N respondents)"`
   （適応的な節点では `"with adaptive nodes"`、§41.11）、最後に要約 `N respondents`。計算の後半は
   `FitResult._score_compute(..., line)` に移した。`score()` を内部で呼ぶもの（`person_fit()`、それを通じた `item_fit()`、
   `curves`、`classification`、`information`、`dif`）は `progress=False` を渡すので、同時に 1 つの処理だけが行を使う。
   Gibbs サンプラー（§43）はすべてのチェーンを `lax.scan` の `vmap` の 1 つの `jit` として走らせる。4 つの実行関数
   （`_gibbs`、`_gibbs_hierarchical`、`_gibbs_hmc`、`_gibbs_joint_hmc`）は静的引数 `on_sweep`（既定 `None`）を取り、
   ウォームアップと抽出の scan を `_gibbs.scan_reporting` で回す。`None` なら `lax.scan` そのものなので、`progress=False` は
   同じプログラムをトレースする。そうでなければ scan はカウンタも回し、各段階で約 100 回（と最後の 1 回）、`lax.cond` の中で
   `jax.debug.callback(on_sweep, phase, done)` を呼ぶ。カウンタはチェーンに依存しないので、`vmap` の下でも条件は `cond` のままで、
   コールバックはすべてのチェーンについて 1 回だけ呼ばれる（`debug_callback` のバッチ規則が展開するのはバッチ化された引数だけ）。
   HMC のウォームアップの 2 つの scan（§43.5、§43.23）はオフセット付きで 1 つの段階として報告する。EM と同じく `on_sweep` は
   モジュール直下の `_progress.gibbs_sweep` で、`gibbs.py` の `_sampling_line` が登録した表示器に転送する。行には
   `warm-up k/W sweeps`、続いて `draws k/D (thin t)` とチェーン数を、要約には
   `C x (W warm-up + D*t sweeps), D draws kept per chain` を表示する。抽出は進捗の有無でビット単位で同じ（テスト済み）。
8. **既定で表示する。** 長い実行がふつうで、mirt の `verbose` も既定は `TRUE` なので、`progress` の既定はすべて `True` にする。
   うるさくならないように 2 つの規則を置く。
   - **端末でなければ要約だけ。** `ProgressLine` は、作成時に `sys.stderr` が端末（`isatty()`）か Jupyter のストリーム
     （`ipykernel`）なら *live* である。live でない行（ログファイル、CI のジョブ、pytest の捕捉）は状態の更新を捨て、
     `close()` の要約だけを `\r` なしで書く。処理ごとに 1 行である。このとき `fit()` と Gibbs サンプラーはホストコールバックなしで
     コンパイルする（`on_iteration` / `on_sweep` は `None` のまま）ので、バッチ処理に負担はない。
   - **全体を止めるスイッチ。** 環境変数 `FLEXPYIRT_PROGRESS` を `0`、`false`、`no`、`off` にすると、`progress=True` を含めて
     すべての表示が止まる（`_progress.active()`。`TQDM_DISABLE` と同様）。テストは `conftest.py` でこれを設定する。
     呼び出しごとの `progress=False` は環境変数がなくても効く。
   ライブラリの中で `progress` を持つ公開関数を呼ぶときは値を明示する（内側の推定は `progress=False`）ので、既定値から
   2 本目の行が出ることはない。非公開のヘルパー（`_run_em`、`_finish`、`fit_mhrm`、`fit_somala`、`dif_tests`）の既定は `False` のまま。
9. **詳細な報告。** `verbose=`（§50）は反復ごとの行に同じコールバックを使い、記録は状態行を画面から外して書く
   （`_progress.suspended()`）。

## 34. 潜在回帰（#179）

1. **モデル。** 受験者の共変量 $\mathbf x_i\in\mathbb R^C$ について
   $\theta_i\sim N(\mu+\mathbf x_i^\top\boldsymbol\beta,\ \sigma^2)$（Mislevy, 1985。mirt の
   `mirt(..., covdata =, formula =)`）。潜在分布の `mean` 行を切片 $\mu$、`var` 行を残差分散 $\sigma^2$ とし、
   どちらも既定のまま（0 と 1 に固定。全項目が Rasch / PCM なら分散は自由）。mirt も切片を 0、`COV_11` を 1 に
   固定するので同じ。共変量ごとにパラメタ表に `beta_<名前>` の行（項目 `__latent__`、モデル `Normal`、自由、
   初期値 0）を足す。共変量は与えられたまま使う。中心化はせず、式の展開もしない（ダミー変数や積の列は利用者が作る）。
2. **範囲。** `Normal` の潜在分布で、群は 1 つでも複数でもよい（多母集団は第 2 段階から。項目 11）。因子は 1 つか、
   直積格子の上の確認的な 2〜3 因子（第 3 段階。項目 12。`Model._check_latent_regression`）。扱わないのは、
   bifactor・two-tier・探索的モデル、QMC の格子、EH・Davidian・混合。推定後の統計量は項目 14 で受験者ごとの事前分布から
   定義する。$\theta$ の母集団分布を 1 つ必要とするもの（`reliability()`、`summed_score_table()`、観測得点等化、
   `score_distribution()`、`scale_table()`）と `project()`、`dif()` は `SpecificationError` を出す（理由は項目 14）。
   `compile_problem()` は共変量のない潜在回帰モデルを引き続き拒否し、項目だけを使う計算は `item_side()` をコンパイルする
   （項目 14）。
3. **コンパイル。** `fit(..., covariates=)` と `FitResult.score(..., covariates=)` は、宣言した列を持つ
   DataFrame（またはマッピング）か、その順の `(N, C)` 配列を受け取る（`coerce_covariates`。数値・有限・反応データと
   同じ行数。ウェイト 0 の行は反応と一緒に除く）。定数の共変量は `IdentificationError`（係数が切片と重なる）。
   パターン圧縮（§4.1）は (群, 共変量の行のコード, 反応) をキーにするので、共変量も等しい行だけがまとまる。
   `CompiledProblem` に `covariates (P, C)`（パディング行は 0）、`LatentBlock` に静的な `n_covariates` を足し、
   群の潜在ベクトルは `(mean, var, beta_1..C)` になる。共変量があるときは群ブロック化した経路（§26。群ごとに
   事前分布が 1 つであることを前提にしている）を使わない。
4. **E-step。** 各パターンが自分の事前分布を持ち、群の場合と同じく格子上で正規化する（§15.44）:
   $\log w_{pq}=\log\operatorname{softmax}_q(b_q+\log\phi(\theta_q;\mu+\mathbf x_p^\top
   \boldsymbol\beta,\sigma^2))$（`_regression_log_weights`）。これを `_log_joint` で項目の部分に足すので、
   `marginal_loglik`、`eap`、推算値（細かい格子上）、Hessian による SE はほかに変更が要らない。
   `ExpectedCounts.n` は群ごとの和 `(G, Q)` ではなく `(P, Q)` の $c_ph_{pq}$ になる。項目の $\bar r$ は変わらない。
5. **M-step。** 項目はこれまでどおり。潜在の部分
   $\sum_p\sum_qc_ph_{pq}\log w_{pq}(\mu,\sigma^2,\boldsymbol\beta)$ は、すべての群の自由な潜在パラメタ
   （重複しないスロット）について §13.1 のマスク付き Newton でまとめて最大化する（`_m_step_regression`。スロットと
   その範囲は `compile_problem` が作る `LatentBlock.regression_slots`）。群で共有する係数は 1 つの座標になる（項目 11）。格子上の正規化がなければ Mislevy (1985) の重み付き最小二乗の
   更新そのもの。正規化を含めると $Q$ の潜在の部分そのものなので EM は単調で、不動点は報告する対数尤度（離散化した
   周辺尤度）の最大点になる。
6. **標準誤差。** `information_hessian` は `marginal_loglik` を直接微分する。`information_oakes` は Oakes の恒等式を
   全微分の形（`_information_oakes_total`、§17.1）で使う。構造化した交差項（`_oakes_cross_hessian`）は群ごとに
   事前分布が 1 つであることを前提にしているため。両者は丸め誤差の範囲で一致する（テスト済み）。
7. **スコアリング。** EAP と PV は `_log_joint` を通じて各受験者の事前分布を使う。MAP は
   $N(\mu+\mathbf x_i^\top\boldsymbol\beta,\sigma^2)$ を連続の事前分布にする（`latent_means`）。ML と WLE は事前分布を
   使わない。したがって推算値は共変量で条件付けられ、これから計算した群平均や回帰係数が偏らない（Mislevy, 1991;
   von Davier, Gonzalez & Mislevy, 2009）。`EAPsum` はエラー。
8. **JSON。** スキーマ版 13 でモデルのキー `latent_regression`（共変量名のリスト）を足した。古いファイルは潜在回帰
   なしとして読む。共変量の値は保存しない。スコアリングのときに改めて渡す。
9. **mirt の標準誤差（V62）。** 推定値・対数尤度・EAP / MAP は mirt と一致するが、潜在回帰の SE は一致しない。
   V62 の 2PL では、$\beta_1,\beta_2$ の SE が mirt の `SE.type = "Oakes"` で 0.0262 と 0.0378（"complete" も同程度）、
   `"Richardson"` と `"forward"` で 0.0357 と 0.0677、対数尤度の Hessian の逆行列で 0.0371 と 0.0681。
   推定値のまわりのパラメタで flexpyirt の対数尤度は mirt と $4\times10^{-12}$ 以内で一致するので同じ関数であり、
   flexpyirt の SE はその有限差分 Hessian による SE と一致する。そこで V62 は SE を mirt の SE とではなく、関数を通じて
   （mirt でずらした点の対数尤度、有限差分 Hessian）確かめる。
10. **Rubin の規則（`pool_plausible_values()`、第 2 段階）。** $M$ 組の推算値で同じ分析を繰り返すと、推定値
    $\hat Q_m$ と標本共分散 $U_m$ が得られる。`flexpyirt.plausible.pool_plausible_values(estimates, variances, *,
    df_complete=None)` は `PooledEstimate` を返す: $\bar Q$、$\bar U$、$B$（$\hat Q_m$ の共分散、除数 $M-1$）、
    $T=\bar U+(1+1/M)B$、分散の相対増加 $r=(1+1/M)B_{kk}/\bar U_{kk}$、欠測情報の割合
    $\gamma=(r+2/(\nu+3))/(r+1)$（Rubin, 1987, §3.1）。`variances` は SE の 2 乗（`(M,)`、`(M, K)`）か共分散行列
    （`(M, K, K)`）。**自由度（決定）:** 既定は Rubin の $\nu_{\mathrm{old}}=(M-1)/\lambda^2$、
    $\lambda=(1+1/M)B_{kk}/T_{kk}$。`df_complete` $=\nu_{\mathrm{com}}$ を渡すと Barnard–Rubin (1999) の
    $\nu=(1/\nu_{\mathrm{old}}+1/\nu_{\mathrm{obs}})^{-1}$、
    $\nu_{\mathrm{obs}}=\frac{\nu_{\mathrm{com}}+1}{\nu_{\mathrm{com}}+3}\nu_{\mathrm{com}}(1-\lambda)$。
    既定を大標本の規則にしたのは、推算値でよく行う分析（群平均、割合、数千人の回帰）では $\nu_{\mathrm{com}}$ が数百以上で
    両者がほぼ一致し、また $\nu_{\mathrm{com}}$ は分析（調査設計なら反復法）によって決まり、この関数には分からないため。
    人数が少ないときは利用者が渡す。$B_{kk}=0$ なら $\nu=\infty$（`df_complete` があれば $\nu_{\mathrm{obs}}$）、
    $\gamma=0$。`PooledEstimate.summary(level=)` は $t_\nu$ による検定と区間を付ける。モジュールは NumPy / SciPy だけで
    （`FitResult` を使わない）、統合する推算値と同じ flexpyirt に置く。mitools の `MIcombine(df.complete =)` は
    Barnard と Rubin の $1-\lambda=\bar U/(\bar U+(1+1/M)B)$ の代わりに $\bar U/(\bar U+B)$ を使うので、小標本の自由度の
    参照は mice の `pool.scalar(dfcom =)` だけにした（V69a）。多変量の $D_1$ / $D_2$ 検定は作らない。
11. **多母集団（第 2 段階）。** `with_groups()` と組み合わせると、群 $g$ では
    $\theta_i\sim N(\mu_g+\mathbf x_i^\top\boldsymbol\beta_g,\sigma^2_g)$。切片と残差分散はその群の `mean` と `var`
    で、共変量がないときと同じく群の `Normal` で決まる（参照群は 0 と 1 に固定、`Normal.free()` で自由）。したがって
    多母集団モデルの識別の規則（§14）がそのまま使える。すべての群が `Normal` であること（EH・Davidian・混合はエラー）。
    **共有。** `build_table` は各 `beta_<名前>` 行を群をまたいで 1 つの `free_id` にまとめる（`equal_across_groups` と
    同じ union-find）。したがって既定では $\boldsymbol\beta_g=\boldsymbol\beta$。大規模調査の条件付けモデルは係数が共通で
    平均が群ごとなのがふつうのため。群ごとの係数はパラメタ表で指定する（その群の `beta_<名前>` 行に別の `free_id`、
    または `-1` を入れて `fit(..., table=)` に渡す）。モデルにフラグは足さないので JSON スキーマは変わらない（保存した
    推定結果は `free_id` を含むパラメタ表を持つ）。**識別の検査。** `check_regression_identified`（`prepare` の中、表の
    検証のあと）は、自由な `mean` と `beta_*` のスロットについて $\partial m_i/\partial\eta_s$ の $N\times S$ 行列
    （$m_i=\mu_{g(i)}+\mathbf x_i^\top\boldsymbol\beta_{g(i)}$。群の指示変数か、スロットの群の中での共変量）を作り、
    階数が $S$ より小さければ `IdentificationError` を出す。たとえば群の平均が自由なのに、どの群の中でも定数の共変量。
    **コア。** E-step は変わらない（各パターンはもともと自分の群の `(mean, var, beta)` を使う）。M-step は自由な潜在
    スロットをまとめて解く（項目 5）。Oakes の SE は全微分の形（項目 6）で、Hessian と一致する（テスト済み）。
    **照合（V69b）。** mirt の `multipleGroup()` は `formula =` を渡すと止まる（"latent regression models not supported
    for multiple group yet"）。焦点群の分散を 1 に固定すると、係数を共有する 2 群のモデルは、群のダミー $g_B$ を共変量に
    加えた単一群のモデルと同じ（その係数が $\mu_B$）で、群ごとの係数は交互作用 $g_Bx_c$ を加えたモデルと同じ。この 2 つは
    mirt と比べる。焦点群の分散が自由なモデルは単一群では表せないので、R で書いた周辺対数尤度（解析的な勾配、nlminb の
    あと Newton 法）の最大点を参照にする。この R の関数は、ダミーのモデルについて mirt の推定値とずらした点で mirt の
    対数尤度と $2\times10^{-12}$ 以内で一致する。SE は V62 と同じく中心差分の Hessian で確かめる（項目 9）。
12. **多次元（第 3 段階）。** 確認的な 2〜3 因子では
    $\boldsymbol\theta_i\sim N(\boldsymbol\mu_g+B_g^\top\mathbf x_i,\ \Sigma_g)$、$B_g\in\mathbb R^{C\times D}$。
    `mean_m` の行が切片、`var_m` と `cor_ij` が残差の共分散 $\Sigma_g$（既定は変わらない。平均 0、分散 1、
    `correlated=True` なら相関は自由）。共変量ごとに因子ごとの行 `beta_<name>_<m>`（自由、初期値 0）を因子の順に足す。
    群の潜在ベクトルは `(mean_1..D, var_1..D, cor_ij..., beta_<c>_1..., beta_<c>_D...)` で、最後の $DC$ 個を
    $(D, C)$ に並べ直すと $B^\top$ になる。名前の最後に因子番号を置くのは `mean_m` に合わせた。ある因子の回帰から
    共変量を外す（mirt の `formula = list(F1 = ~ x1, F2 = ~ x1 + x2)`）には、表で `beta_<name>_<m>` を 0 に固定する。
    群間の共有は行ごと（項目 11）。**コア。** `latent_means` は `(P, D)` の事前平均
    $\boldsymbol\mu_{g(p)}+B_{g(p)}^\top\mathbf x_p$ を返し、`_regression_log_weights` はパターンごとに格子で正規化した
    $\log\phi_D(\boldsymbol\theta_q;\cdot,\Sigma_{g(p)})$ を `mvn_log_weights`（正定値の検査を含む）で計算する。
    **M ステップ（決定）。** 閉じた形 $\hat B=(X^\top W X)^{-1}X^\top W\bar{\boldsymbol\theta}$ と事後モーメントによる
    $\hat\Sigma$ ではなく、項目 5 のマスクつき Newton 法を自由な潜在パラメタすべてに使う。閉じた形は $Q$ の潜在部分の
    連続な正規版を最大化するので、対数尤度が使う格子正規化版とは格子の離散化誤差の分だけずれた点に収束し、固定した分散や
    相関の範囲も守れない。Newton 法の目的関数は正確で、EM の単調性を保ち、共有・固定した係数も扱える。
    **識別。** `check_regression_identified` は因子ごとに（自由な `mean_m` と `beta_<name>_<m>` の列で）階数を調べる。
    残差の共分散は、共変量がないときと同じく項目の側で識別される。**採点。** EAP と PV はパターンごとの重みを使い、
    MAP は $N(\boldsymbol\mu+B^\top\mathbf x_p,\Sigma)$ を連続な事前分布に使う（`_map_scores_multidim`）。
    **扱わないもの：** `Quadrature.qmc()`（節点を推定した提案分布に動かすが、人ごとの事前分布にはそれがない。`fit()` が
    エラーを出す）と `adaptive_qmc()`、bifactor・two-tier（次元の縮約は群ごとに事前分布が 1 つだと仮定する）、
    探索的モデル。**JSON。** 変更なし（係数の行は保存される表にあり、モデルのキー `latent_regression` が名前を持つ）。
    **照合（V85）。** 因子相関を自由にした 2 因子 2PL で、mirt `mirt(..., covdata =, formula = list(F1 = ~ x1 + x2,
    F2 = ~ x1 + x2))` と推定値、対数尤度、EAP・MAP を照合し、SE は V62 と同じく対数尤度（ずらした点で mirt と一致する）の
    中心差分 Hessian と照合する。
13. **クロス積 SE とサンドイッチ SE（第 3 段階）。** `se="crossprod"` と `se="sandwich"`（`weights=`・`cluster=` つきも）は
    共変量がないときと同じ式を使う（§17.5、§17.6）。$B=\sum_p c_ps_ps_p^\top$、$H^{-1}MH^{-1}$ で
    $M=\sum_i w_i^2s_is_i^\top$ または $\frac{G}{G-1}\sum_cu_cu_c^\top$。変わるのはスコアだけで、
    $s_p=\nabla_\eta\log\sum_q w_{pq}(\eta)\prod_jP_j(y_{pj}\mid\boldsymbol\theta_q)$ は本人の事前分布を使う。
    チャンクに分けたスコアの計算（`_robust_se._fold_pattern_scores`）では、線形化する潜在の表を `(G, Q)` の対数重みでは
    なく群の潜在ベクトルの `(G, L)` 行列にし、各パターンが群の行と自分の共変量から $\log w_{pq}$ を微分する関数の中で
    計算する（`pattern_regression_log_weights`、E ステップと共通）。パターンごとの余接ベクトルは `(P, Q)` ではなく
    `(G, L)` で済む。パン（bread）は全微分形の Oakes の情報行列（項目 6）なので、`information_oakes_and_cross_product`
    は別々に計算する。ウェイトやクラスタがあるとき、中身（meat）は行をコンパイルし直さず（共変量が落ちる）、
    コンパイル済みのパターン（群・共変量・反応で決まる）に対応づける（`_sandwich_meat_by_pattern`）。
    **照合（V86）。** mirt の SE は使えず（項目 9）、`covdata` とウェイト・クラスタを組み合わせられないので、項目 4 の
    離散化した周辺対数尤度を R で実装したものを参照にする。nlminb と Newton 法で推定し、受験者ごとのスコアを
    `numDeriv::jacobian`、Hessian を `numDeriv::hessian` で求めて、クロス積・サンドイッチ・クラスタつきサンドイッチを
    組み立てる。共通係数の 2 群（ウェイトなし、ウェイトと 40 クラスタつき）と、相関のある 2 因子で照合する。
14. **推定後の統計量（第 3 段階）。** 推定した潜在回帰には、母集団の分布が 1 つではなく、受験者ごとの事前分布
    $g_i(\boldsymbol\theta)=\phi(\boldsymbol\theta;\boldsymbol\mu_g+B_g^\top\mathbf x_i,\Sigma_g)$ がある。各統計量はこれから定義する（決定）。
    - **項目だけで決まる量**（項目・テスト情報量、`information_matrix()`、`expected_score()`、IRT 真値等化、`link()`）は
      項目パラメタだけに依存するので変わらない。`item_side(model, table)`（回帰を除いたモデルと、`beta_*` の行を除いた表。
      `free_id` は保つので推定の `eta` で引ける）をコンパイルする。その潜在部分は残差の分布で、これらの関数は使わない。
      $\theta$ で積分する関数は、潜在回帰の推定を拒否するか、受験者ごとの事前分布を使う。
    - **点推定値での統計量**（`person_fit()`、`item_fit()` の infit / outfit）は `covariates=` を取り、各受験者を本人の
      事前分布で採点する（EAP / MAP。ML と WLE は使わないが、共変量が等しいときだけパターンをまとめるために必要）。
    - **モデルが含意する表を使う統計量**（S-X2、LD の $X^2$ / $G^2$、M2）: 期待値は受験者についての和
      $\sum_i\int f(\boldsymbol\theta)g_i(\boldsymbol\theta)\,d\boldsymbol\theta$ で、これは `data` の受験者の事前分布の混合
      $\bar w_{gq}=\sum_{p\in g}c_pw_{pq}/\sum_{p\in g}c_p$ を使った $N_g\int f\,\bar g_g$ に等しい
      （`_core.population_log_weights`。事前分布について線形な $f$ なら近似ではなく厳密）。S-X2（Orlando & Thissen, 2000）は
      $E(\text{セル})=n_s\,P(y_j=k,S=s)/P(S=s)$ に、LD（Chen & Thissen, 1997）は対の表に $\bar w$ を使う。S-X2 の自由度は
      mirt と同じく係数を引かない（mirt は係数を、数える群パラメタとは別の `lrPars` に持つ）。欠測があるとき、LD の期待値は
      標本全体の混合を使う。これは共変量と独立な MCAR のもとで厳密（MCAR の補正がすでに置いている仮定）。
    - **M2**（Maydeu-Olivares & Joe, 2005）: $\bar\pi=N^{-1}\sum_i\pi_i$ は $\bar w$ で計算し、
      $\Delta=\partial\bar\pi/\partial\eta$ は $\bar w(\eta)$ を通した自動微分なので係数の列も持ち、$q$ は係数も数える。
      受験者は独立だが同一分布ではないので、共変量を与えたときの $\sqrt N(\hat p-\bar\pi)$ の共分散は
      $\Gamma=N^{-1}\sum_i\Xi_{2,i}=\Xi_2(\bar w)-N^{-1}\sum_i(\pi_i-\bar\pi)(\pi_i-\bar\pi)^\top$
      （`_m2._between_person_covariance`）。$\Xi_2(\bar w)$ のままでは共変量を確率変数として扱うことになり、M2 は保守的になる。
      射影が $\Delta$ を取り除くので、$\sqrt N$ 一致推定量なら $M_2$ は漸近的に $\chi^2_{s-q}$ のまま。欠測があると、ある
      項目に答えた受験者の期待周辺は誰が答えたかに依存し、$\Gamma$ の MCAR の補正（§16.23）では扱えないので、欠測のある
      潜在回帰の推定では `m2()` はエラーを出す。
    - **JSI**（Edwards, Houts & Cai, 2018）: 項目 $j$ を除いた再推定でも回帰を保つ。`jsi()` は `covariates=` を取り、
      共変量つきでデータをコンパイルする。これまでどおり単一群のみ。
    - **EAPsum**: 合計得点の表は 1 つにならない（人ごとに違う）ので、`score(method="EAPsum", covariates=)` は合計得点と
      本人の事前分布を与えたときの事後分布、$\hat\theta_i=\sum_q\theta_qL(s_i\mid\theta_q)w_{iq}/\sum_qL(s_i\mid\theta_q)w_{iq}$
      （`summed_score_eap_by_pattern`）を返す。mirt の `fscores(method = "EAPsum")` は共変量を無視して全員に残差の
      $N(\mu,\sigma^2)$ を使う（VALIDATION.md の既知の違い）。
    - **シミュレーション**: `simulate_responses(fit, covariates=, group=, key=)` は行ごとに 1 人
      $\boldsymbol\theta_i=\boldsymbol\mu_g+B_g^\top\mathbf x_i+L_g\mathbf z_i$ を引く。鍵の分け方は共変量がないときと同じ
      （$B=0$ なら共変量のないモデルと同じ値）。`Model` から作るときは `theta=` が必要。
    - **エラーのまま残すもの:** `reliability()`（周辺信頼性は $\sigma^2I/(\sigma^2I+1)$ を 1 つの $N(\mu,\sigma^2)$ で積分する。
      人ごとの事前分布では、残差分散でも混合の分散でも通常の意味にならない。mirt の `marginal_rxx()` は共変量を無視して残差の
      $N(0,1)$ を使っているだけ）、`summed_score_table()`（人ごとに表が違う）、観測得点等化・`score_distribution()`・
      `scale_table()`（母集団は共変量の標本になるが、これらの関数はそれを受け取らない。共変量なしの推定なら通常の母集団になる）、
      `project()`（射影した項目パラメタは、目的の因子を与えたときの他の因子の条件付き分布で積分するが、それが人ごとに違うので
      射影したパラメタが 1 組に決まらない）、`dif()`（回帰のない多母集団モデルを推定し直す）。
    - **照合（V87）。** mirt の infit / outfit（`itemfit()`）、`personfit()`、`testinfo()` は各受験者の事前分布を使うので、
      直接比べる。S-X2 と EAPsum は共変量を無視し（残差の $N(0,1)$ を使う）、`M2()` と `residuals(type = "LD")` は潜在回帰で
      止まるので、S-X2（期待される表は R の Lord–Wingersky の再帰で、セルの併合は mirt 自身の `collapseCells()`）、EAPsum、
      LD の $X^2$ / $G^2$、M2 は mirt の推定値から上の定義で R で計算し直す（M2 の $\Gamma$ は
      $N^{-1}\sum_i(E_i[\mathbf m\mathbf m^\top]-\pi_i\pi_i^\top)$ を直接書いた、ここでの引き算とは独立な形。$\Delta$ は
      `numDeriv`）。JSI の傾きは項目を除いた mirt の再推定、その SE は R の周辺尤度（mirt と一致）の `numDeriv::hessian`。
      シミュレーションは厳密に確かめる（共変量のないモデルと同じ $\mathbf z$）。
15. **次の段階。** 共変量つきの bifactor・two-tier と QMC の格子、コピュラ・項目デザイン・適応型 QMC・MH-RM との組み合わせ。

## 35. 等化得点の標準誤差、リンクの連鎖・逆リンク・同時リンキング（#180）

1. **問題。** `irt_equate()`（§23）は標準誤差を出さず、途中のフォームを介したリンクは手で合成するしかなく、標準誤差も
   なかった。
2. **パラメタの関数としての等化得点。** 推定結果の自由パラメタ $\eta_X$（新フォーム）、$\eta_Y$（旧フォーム）とリンク係数
   $c=(A,B)$ について、等化得点は $e(x)=e(x;\eta_X,\eta_Y,c)$ で、$c=c(\eta_s,\eta_t)$ は $\nabla_cF=0$ を通じてリンクの
   2 つの推定結果の共通項目パラメタに依存する（§16.5; Ogasawara, 2001）: $\partial c/\partial\eta=-H_{cc}^{-1}H_{c\eta}$
   （`_linking.linking_jacobians`。`linking_vcov` から切り出した）。`LinkResult._sensitivity` はこの微分を
   `(fit, free_ids, J)` の組で持ち（標準誤差のあるリンク。$D$ 因子では $J$ は
   $\kappa=(\operatorname{vec}\mathbf A,\boldsymbol\beta)$ の微分、項目 15）、`LinkResult._fits` は 2 つの推定結果を持つ。
3. **推定結果ごとのデルタ法。** `linking.delta_vcov(contributions, n)` は、同じ `FitResult` オブジェクト（等価ではなく
   同一性）への微分をすべてその推定結果の $\eta$ 全体の勾配 $G_f$ に足し合わせ、$\sum_fG_fV_fG_f^\top$（$V_f$ は
   `fit.vcov`）を返す。したがって同時推定（`new is old`）、1 つの推定結果の 2 群の間のリンク、連鎖の 2 つのリンクに
   入るフォームは相関を保ち、異なる推定結果は独立な推定として扱う（`link()` と同じ、§16.5）。微分が 0 でない推定結果に
   `vcov` がなければ `None`。
4. **真値等化**（Lord, 1982; Ogasawara, 2001）。フォームを $\eta$ の JAX 関数として組み直す（`equating._form_maker`:
   自由パラメタは `free_id` で $\eta$ から読む）。解 $\hat\theta_x$ を固定した 1 回の Newton の補正
   $\theta_x=\hat\theta_x-(\tau_X(\hat\theta_x)-x)/\tau_X'(\hat\theta_x)$ は陰関数の解と同じ微分を持ち、
   $e(x)=\tau_Y(\theta_x)$。境界の得点（漸近線の間の Kolen–Brennan の補間）は漸近線（$|\theta|=10^8$ で評価）を通じて
   微分するので、当て推量のないフォームでは最低点の SE は 0、最高点の SE も 0。
5. **観測得点等化**（Ogasawara, 2003）。合成分布は Lord–Wingersky 再帰を通じて微分する。新しい母集団の節点はリンクと
   ともに動き（自分の尺度の節点の $A\theta+B$）、その重みと古い母集団の格子は固定する。等パーセンタイルの段階は
   `_equating.equipercentile_at` で、推定値で見つけた区間（`equipercentile_indices`）を固定した同じ式なので、その中では
   等化得点は分布の有理関数になる。
6. **組み合わせ。** `irt_equate(..., se=True)` は等化得点の $(\eta_X,\eta_Y,c)$ についての `jax.jacrev` をとり、$c$ の
   部分をリンクの $J$ で写して `delta_vcov` を呼ぶ。表に `equated_se` が加わる。リンクに微分がない（手で作った
   `LinkResult`、標準誤差のないリンク）か、推定結果に `vcov` がなければ `SpecificationError`。
7. **求積の重みは固定。** `link()` の標準誤差や equateIRT と同じく、母集団の潜在分布の重みは既知として扱う。推定した
   潜在分布の平均・分散があるとき、そのばらつきを含めない（正しいモデルのもとでリンク係数には 1 次まで厳密、§16.5。
   観測得点等化では一般にはそうでない）。後の版で重みを潜在パラメタを通じて微分するかもしれない。
8. **連鎖**（`link_chain(links)`; Kolen & Brennan, 2014, §6.4; Battauz, 2013）。リンクはつながっていなければならない
   （あるリンクの目標の推定結果オブジェクトと群が次のリンクの元）。まとめた $(A,B)$ は `_linking.compose_constants`
   （$(A,B)\leftarrow(A_kA,\,A_kB+B_k)$ の `lax.scan`。$D$ 因子で書いてある、項目 15）、各リンクの係数についてのその微分は
   `jax.jacobian` から求め、
   連鎖の `_sensitivity` は各リンクの $J$ にそれを左から掛けたもの。`delta_vcov` で `vcov` を得る。結果は
   `criterion` が NaN、`converged` が論理積、`n_iter` が和、`grad_norm` が最大、`items` が最初のフォームの項目を最後の
   尺度に変換したもの、要約用に `_n_links` を持つ `LinkResult`。
9. **逆リンク**（`LinkResult.inverse()`）: $(1/A,-B/A)$（`_linking.inverse_constants`）。その微分
   $\begin{pmatrix}-1/A^2&0\\B/A^2&-1/A\end{pmatrix}$（`jax.jacobian`）を `vcov` と各 $J$ に掛ける。目的関数を逆向きに最小化する
   `link(target, source)` と違い、ちょうど逆になる。equateIRT との比較に要る（リンク `test1.test2` についての
   `score()` は test2 の得点を test1 の得点に変換する。V63）。
10. **ここではしないこと。** 多次元のリンクは #206 に回した。済んだことは項目 15 に書く。
11. **照合（V63）。** equateIRT の `est2pl` のフォーム test1〜test3 と共分散行列: 30 点 Gauss–Hermite 格子上の直接の
    Haebara と Stocking–Lord のリンク、連鎖 test1 → test3、TSE と OSE の `score(se = TRUE)`。係数と共分散は
    $\sim10^{-9}$、等化得点は $\sim10^{-9}$、SE は相対 $\sim4\times10^{-9}$ で一致（TSE の最高点は 0 に対し equateIRT は
    $4\times10^{-15}$）。内部では、SE が全体（推定結果 → リンク → 等化）の中心差分と $10^{-4}$ で一致する
    （`tests/test_equating_se.py`）。
12. **同時リンキング**（`link_multiple(results, *, base=0, method="haebara", items=None, groups=None, nodes=None,
    weights=None, tol=1e-10, max_iter=200)`; Haberman, 2009; Battauz, 2017）。全フォームの係数 $(A_t,B_t)$
    （$\theta_{\text{base}}=A_t\theta_t+B_t$）を、2 つ以上のフォームにある項目すべて（名前で対応づける）から同時に推定する。
    つながっていればどんなリンク計画でもよく、循環も含む（union–find で、つながっていないフォームを拒む）。方法は
    `equateMultiple::multiec()` のうち、共分散行列のある別々の推定に合う 4 つで、尤度に基づく `lik` / `indlik` は項目 18。
    - **目的関数の方法** `"haebara"` / `"stocking_lord"`（equateMultiple の `irf` / `trf`）。各フォームの共通項目パラメタを
      IRT の形 $a_{jt}$、$b_{jt}=-d_{jt}/a_{jt}$ で基準尺度に移し、その項目を含むフォームについて平均した合成パラメタ
      $a_j^*=\operatorname{mean}_t(a_{jt}/A_t)$、$b_j^*=\operatorname{mean}_t(A_tb_{jt}+B_t)$ を作る。各フォームの曲線を、
      合成パラメタをそのフォームの尺度に戻したもの（$a_j^*A_t$、$(b_j^*-B_t)/A_t$、漸近線 $g,u$ はそのフォーム自身のもの）と
      自分の節点で比べ、フォームについての和を $c=(A_{-\text{base}},B_{-\text{base}})$ について、平均-幾何平均の解から
      `_linking.newton_minimize`（§19 の Newton 反復を `solve_multidim_linking` から切り出したもの）で最小化する。
      Haebara は `link()` と同じく両カテゴリを足し（equateMultiple の値の 4 倍）、Stocking–Lord は ½ をつけない。既定の
      求積は各フォームの自分の尺度上の推定した潜在分布で、`nodes=` はすべてのフォームに使う。微分は全フォームの共通項目の
      自由パラメタをつないだものについての $\partial c/\partial\eta=-H_{cc}^{-1}H_{c\eta}$（Ogasawara, 2001）。
    - **積率の方法**（`_linking.moment_constants`）。`"mean_geometric_mean"`（Haberman, 2009）: $\log|a_{jt}|=\log\alpha_j
      +\log A_t$ の最小二乗。`"mean_mean"`（Battauz, 2017）: 比例当てはめの方程式 $\sum_t\delta_{jt}(|a_{jt}|-\alpha_jA_t)=0$
      （各項目）、$\sum_j\delta_{jt}(|a_{jt}|-\alpha_jA_t)=0$（各フォーム）を IPF（`proportional_fit`）で丸め誤差まで解き、
      解からの方程式の 1 回の Newton ステップで微分する。どちらも続けて $A_tb_{jt}=b_j-B_t$ の最小二乗。`eta` の閉じた
      関数なので `jax.jacrev` で直接微分できる。`criterion` と `grad_norm` は NaN。
    - **共通項目**は 2 値（2PL、Rasch、3PL、4PL。項目ごとに 1 つのカーネル）。合成パラメタは equateMultiple と同じく
      $a$ と $b$ を平均する。多値項目では位置パラメタの取り方がいくつもあり、どれも照合していないので拒む。フォームの
      ほかの項目はどの組み込みモデルでもよい。
    - **結果。** `MultipleLinkResult`（`forms`、`base`、`method`、`links`、`constants`、equateMultiple と同じ順の
      $(A_{-\text{base}},B_{-\text{base}})$ の `vcov`、`criterion`、`converged`、`n_iter`、`grad_norm`、`common_items`、
      `between()`、要約）。`links[t]` はフォーム $t$ から基準へのふつうの `LinkResult` で、その `_sensitivity` は
      **すべての**フォームについての微分の $(A_t,B_t)$ の行を持つ。したがって `irt_equate()`、`inverse()`、`link_chain()` は
      そのまま動き、1 つの結果のリンクどうしの相関を保つ: `between(s, t)` は
      `link_chain([links[s], links[t].inverse()])`。`LinkResult.method` は `MultipleLinkMethod` に広げ、`_n_forms` を要約の
      表示に使う。
13. **`scale_table()` の標準誤差**（`scale_table(..., link=None, se=False)`）。リンク（元が `res`）があると、$\theta(x)$ は
    リンクの目標の尺度上になる: フォームは $(\theta-B)/A$ で評価し、EAPsum では母集団の節点を $A\theta_q+B$ に移す
    （重みは固定）。`se=True` で `theta_conversion_se` と `scale_score_conversion_se`（$\text{slope}\cdot$
    `theta_conversion_se`）が加わる。変換 $\theta(x)$ の、項目パラメタ（とリンク）の推定によるデルタ法の誤差で、真値では
    項目 4 と同じ Newton の補正、EAPsum では EAP の項目パラメタへの依存を通じて微分する。$\theta$ が無限大の得点は NaN。
    既存の `theta_se` / `scale_score_se`（受検者の測定誤差）の意味は変えない。2 つは種類の違う誤差なので、
    `scale_score_se` にまとめず別に出す。`irt_equate()` の `equated_se` を旧フォームの変換に通すやり方はとらない: 真値では
    $e(x)=\tau_Y(\theta_x)$ の旧フォームでの変換は $\theta_x$ そのものであり、その変換を固定とみなすと $e(x)$ との相関
    （どちらも $\eta_Y$ に依存する）が落ちる。全体（推定結果 → リンク → `scale_table()`）の中心差分で確かめる。R の参照は
    ない。
14. **照合（V70）。** equateIRT の `est2pl` と `est3pl`（20 項目のフォームが 5 つ、共通項目は循環）を `modIRT()` で変換し、
    `multiec()`（equateMultiple 1.2.0）の 4 つの方法を基準フォーム 1 で、`irf` を基準フォーム 3 でも求め、2PL の `irf` の
    結果の `score(se = TRUE)`（TSE、OSE）を求める。目的関数の方法と平均-幾何平均では係数は $3\times10^{-10}$、共分散は
    最大成分の $3\times10^{-10}$ 以内、等化得点と SE は $10^{-6}$ 以内。equateMultiple の平均-平均は比例当てはめを変化
    $10^{-7}$ で止め（係数が $2.3\times10^{-7}$ ずれる）、それを止める規則 $10^{-5}$ で数値微分する（共分散が最大成分の
    $3.4\times10^{-4}$ ずれる）。flexpyirt の平均-平均の SE は、ほかの方法と同じく中心差分と $10^{-4}$ で一致する
    （`tests/test_link_multiple.py`）。
15. **連鎖と逆リンクの多次元化**（#206）。確認的なリンク $\boldsymbol\theta^*=\mathbf A\boldsymbol\theta+\boldsymbol\beta$
    （§19）を、`vcov` の並びと同じ $\kappa=(\operatorname{vec}\mathbf A\text{（行優先）},\boldsymbol\beta)$ で扱う。$D=1$ では
    $(A,B)$ なので、1 つのコードがどの $D$ にも使える。
    - **感度。** `link()` は $\partial\hat\kappa/\partial\eta=GJ$ を保存する。$J=-H_{cc}^{-1}H_{c\eta}$ は変換パラメタ $c$
      （対角・直交・斜交、§19）について、$G=\partial\kappa/\partial c^\top$（`_linking.multidim_linking_jacobians`。
      `multidim_linking_vcov` も同じ $J$ を使う）なので、`delta_vcov` は `vcov` を再現する。
    - **連鎖。** `compose_constants`: $(\mathbf I,\mathbf 0)$ から $(\mathbf A,\boldsymbol\beta)\leftarrow(\mathbf A_k\mathbf A,\,
      \mathbf A_k\boldsymbol\beta+\boldsymbol\beta_k)$、つまり $\mathbf A=\mathbf A_K\cdots\mathbf A_1$。リンクの $D$ は
      同じでなければならない。連鎖の `transformation` は、リンクが共通ならそれ、そうでなければ `"oblique"`（対角と回転の積は
      どちらでもない）。因子名は最初の元のもの。
    - **逆リンク。** `inverse_constants`: $(\mathbf A^{-1},-\mathbf A^{-1}\boldsymbol\beta)$（`jnp.linalg.solve`）。リンクと
      同じ族（$(k\mathbf R)^{-1}=k^{-1}\mathbf R^\top$）。因子名は目標のもの。
    - **照合**（多次元の連鎖の R 実装は見当たらない。VALIDATION.md「照合以外の検証」）。$D=1$ では 2 つの閉じた式とその
      微分が 1 次元の式と相対 $4\times10^{-16}$ で一致し、V63 と V70（連鎖、逆リンク、`between()`）はこれを通る。$D=2,3$
      では `jax.jacobian` の微分が閉じた式の中心差分と一致する。2 因子 2PL のフォームで、`link()` の `vcov`（対角・直交・
      斜交）、連鎖と逆リンクの `vcov` が、全体（推定結果 → リンク → 連鎖）の中心差分による共分散と相対 $10^{-4}$ で一致し、
      リンクとその逆の連鎖は共分散 0 の恒等変換になる（`tests/test_link_multidim_chain.py`）。
    - **#206 の残り**: $D>1$ の `link_multiple()`（項目 16）と、多次元の観測得点の `irt_equate()`（項目 17）。
      `scale_table()` は多次元の推定結果を拒む。
16. **多次元のフォームの同時リンキング**（#206、段階 2。`link_multiple(..., transformation="diagonal")`）。基準以外の
    各フォームに §19 のいずれかの族の $\boldsymbol\theta_{\text{base}}=\mathbf A_t\boldsymbol\theta_t+\boldsymbol\beta_t$ を
    与える（$\mathbf A_{\text{base}}=\mathbf I$、$\boldsymbol\beta_{\text{base}}=\mathbf 0$）。パラメタは各フォームの
    `unpack_transformation` の $c_t$ をつないだもの。
    - **参照実装の調査。** 多次元の同時リンキングの R 実装は見つからなかった: equateMultiple と sirt の
      `linking.haberman()` は 1 次元。plink の多次元の方法（Oshima, Davey & Lee; Li & Lissitz; Min）は群を 2 つずつリンクして
      基準群へ連鎖する（"chain link all of the tests together"）。これは 2 つずつの `link()` の `link_chain()` で、全フォーム
      についての 1 つの目的関数ではない。
    - **合成パラメタ。** Battauz（2017）の $a_{jt}/A_t$ と $A_tb_{jt}+B_t$ の平均には、困難度の多次元版が要る。傾きは基準
      尺度で平均する: $\mathbf a_j^*=\operatorname{mean}_t\mathbf A_t^{-\top}\mathbf a_{jt}$。位置は、フォーム $t$ の尺度で
      超平面 $\mathbf a_{jt}^\top\boldsymbol\theta+d_{jt}=0$ の原点にいちばん近い点
      $\mathbf p_{jt}=-d_{jt}\mathbf a_{jt}/\|\mathbf a_{jt}\|^2$（Reckase の多次元困難度の点）を基準尺度に移し
      $\mathbf q_{jt}=\mathbf A_t\mathbf p_{jt}+\boldsymbol\beta_t$（アフィン写像なので、点は項目の変換後の超平面上にある）、
      平均する: $\mathbf q_j^*=\operatorname{mean}_t\mathbf q_{jt}$、$d_j^*=-\mathbf a_j^{*\top}\mathbf q_j^*$。フォーム $t$ の
      尺度に戻した合成項目は、傾き $\mathbf A_t^\top\mathbf a_j^*$、切片 $d_j^*+\mathbf a_j^{*\top}\boldsymbol\beta_t$、漸近線は
      そのフォーム自身のもの。$D=1$ では $p=b$ で、Battauz の $a^*$、$b^*$ そのものなので、目的関数は 1 次元のものに帰着
      する。フォームの項目が変換を除いて一致すれば、$\mathbf q_{jt}$ はすべて 1 つの超平面上にあり、合成項目はその項目に
      なる（目的関数 0）。共通項目は 1 次元と同じく 2 値（$D$ 個の傾きを持つ 2PL、3PL、4PL）。
    - **目的関数と解法。** 項目 12 の Haebara と Stocking–Lord の和を、各フォームの $(Q,D)$ 格子（既定は推定した潜在分布、
      または全フォームに使う形 $(Q,D)$ の `nodes=`）でとり、`newton_minimize` で最小化する。初期値: 交互最小二乗
      $\boldsymbol\alpha_j=\operatorname{mean}_t\mathbf A_t^{-\top}\mathbf a_{jt}$、
      $\mathbf A_t^\top=\arg\min\sum_j\|\mathbf a_{jt}-\mathbf A_t^\top\boldsymbol\alpha_j\|^2$（族への射影: 対角部分、または
      極分解の直交因子と特異値の平均）、続けて切片の最小二乗で $\boldsymbol\beta_t$。積率の方法（`"mean_mean"`、
      `"mean_geometric_mean"`）はここでは多次元版がないので、$D>1$ では拒む。
    - **結果。** `links[t]` は多次元の `LinkResult` で、その `_sensitivity` は全フォームのパラメタについての $\kappa_t$ の
      行を持つ。したがって `between()`、`inverse()`、`link_chain()`（項目 15）はそのまま動く。`vcov` は基準以外のフォームの
      $\kappa_t$ を（入力順に）並べたものの共分散。`constants` の列は `form`、`constant`（`A[i,j]`、`B[i]`）、`estimate`、`se`。
    - **照合の方針**（参照実装なし）: (a) $D=1$ への帰着: 一般の $D$ で書いた多次元の目的関数を V70 のフォームで $D=1$ と
      して評価すると、1 次元の目的関数とその勾配に丸め誤差まで一致し、その解が V70 の equateMultiple の係数を再現する。
      (b) 正確な復元: 既知の変換で作った誤差のない 2・3 因子のフォーム（3 つの族、共通項目は循環）から、目的関数 0 で
      変換を $10^{-8}$ まで復元する。(c) 基準の不変性: 目的関数は基準の取り替えについて同変なので、`between(s, t)` は
      どの基準でも一致しなければならない（1 次元の方法も同じ性質を持つ）。(d) デルタ法の SE が、全体（推定結果 →
      `link_multiple()`）の中心差分による共分散と相対 $10^{-4}$ で一致する。偏りと被覆率のシミュレーションは入れない:
      (a)〜(d) で式と微分を確かめ、推定量の統計的性質は、帰着先の公刊された 1 次元の方法のものである。
17. **多次元の観測得点の `irt_equate()`**（#206、段階 3。$D>1$ の `irt_equate(..., method="observed_score")` と
    `score_distribution()`）。
    - **真値等化は $D>1$ では定義できない**: $\tau_X(\boldsymbol\theta)=x$ は $(D-1)$ 次元の集合で、その上で $\tau_Y$ は一定で
      ないので、等化した真値が 1 つに決まらない。`method="true_score"`（既定）は多次元の推定結果を拒み、エラーで
      `"observed_score"` を案内する（合成方向、たとえば Reckase の参照合成を使うなら、別に定める別の方法になる）。
    - **観測得点等化**に要るのは合計得点の分布 $f_X(x)=\sum_qw_q\,P(X=x\mid\boldsymbol\theta_q)$ だけで、母集団の $(Q,D)$ 格子
      （`_fitted_grid`）の各節点での Lord–Wingersky 再帰で求まる。合成母集団は項目 5 と同じ: 新しい母集団の格子を
      $\mathbf A\boldsymbol\theta_q+\boldsymbol\beta$ で旧尺度に移し（重みは固定）、旧母集団の格子はそのまま使う。新フォームの
      項目は $\mathbf A^{-1}(\boldsymbol\theta-\boldsymbol\beta)$ で評価する（`_equating.form_probs`、`jnp.linalg.solve`）。
      等パーセンタイルの段階は変わらない。
    - **表し方。** `Form.slope` は 1 因子ならスカラー、それ以外は $(D,D)$ 行列で、その階数で経路を選ぶ。スカラーの経路は
      残したので、1 次元の結果は変わらない。真値等化と `scale_table()` はスカラーの経路だけを使う。
    - **標準誤差。** 項目 6 で $c=\kappa=(\operatorname{vec}\mathbf A,\boldsymbol\beta)$ とする:
      $(\eta_X,\eta_Y,\kappa)$ についての `jax.jacrev` をとり、最後の部分をリンクが持つ $\partial\kappa/\partial\eta$（項目 15）に
      通す。したがって `link()`、`inverse()`、`link_chain()`、`link_multiple()` のどのリンクも使える。潜在分布の重みは固定する
      （項目 7）。$D>1$ では、推定した因子間相関の標本変動もこれに含まれない。
    - **検査。** 2 つの推定結果の $D$ は同じでなければならない。リンクがあれば、その因子名は新しい推定結果のものと一致する
      こと（`link()` は因子を位置で対応させるので、旧い推定結果の因子名は違ってよい）。リンクがなければ、軸の対応を示すものが
      ほかにないので、両者の因子名が順序も含めて同じこと。双因子・two-tier モデルは `link()` と同じく拒む: `_fitted_grid` が
      作るのは縮約した格子ではなく直積格子の全体である。テスト特性曲線は曲面になり、この方法は漸近値を使わないので、
      `new_range` / `old_range` は NaN。
    - **回転した探索的モデル。** `rotate()`（§41.7）は傾きを固定扱いにして `vcov` から除くので、デルタ法がその誤差を黙って
      落としてしまう。どちらかのフォームか、リンクの元の推定結果が回転済みなら、`se=True` はエラーにする。回転前の推定結果でも、
      求積誤差を除いて分布は同じである。
    - **`scale_table()` は 1 次元のまま**: その $\theta(x)$ の変換には多次元版がない（EAPsum は得点ごとに $D$ 次元のベクトルに
      なる）。
    - **照合（V103）。** 多次元 IRT の観測得点等化の R 実装は見当たらない。(a) 行列の経路を $D=1$ で通し、V51 の等化得点と
      V63 の等化得点・SE に、それぞれの許容誤差で一致、(b) 斜交のリンクと合成母集団での合計得点の分布が、NumPy で書いた
      全反応パターンの総当たりと $10^{-12}$ で一致、(c) 独立な 2 因子の一方だけに負荷するフォームが、その因子での 1 次元の
      計算と $10^{-11}$ で一致、(d) リンクと逆リンクのそれぞれで、SE が全体（推定結果 → リンク → 等化）の中心差分と相対
      $10^{-4}$ で一致（`tests/test_equating_multidim.py`）。
18. **尤度に基づく同時リンキング: 推定値の共分散で重み付けする**
    （`link_multiple(method="likelihood" | "independent_likelihood")`。Battauz, 2017。equateMultiple の `lik` / `indlik`）。
    - **課題。** 項目 12 の目的関数による方法とモーメント法は、パラメタの推定精度にかかわらず、どの共通項目にも同じ重みを
      与える。共分散行列を使うのは、あとで標準誤差を求めるときだけである。そのため、標準誤差の大きい項目（困難度が母集団から
      離れている、傾きが境界に近い、受検者の少ないフォームにある）も、精度よく推定された項目と同じだけ定数を動かす。
    - **モデル。** フォーム $t$ の共通項目を IRT の表し方 $\gamma_{jt}=(a_{jt},\,b_{jt}=-d_{jt}/a_{jt})$ で書き、推定値は、基準尺度上の
      項目パラメタ $(\alpha_j,\beta_j)$ から決まる値のまわりに正規分布すると考える。
      $$a_{jt}=A_t\alpha_j,\qquad b_{jt}=\frac{\beta_j-B_t}{A_t},\qquad
      \hat\gamma\sim N\big(\gamma(\alpha,\beta,c),\mathbf V\big)$$
      $\mathbf V$ は推定値の共分散行列で、固定して扱う。$c=(A_{-\text{base}},B_{-\text{base}})$ を決めると平均は $(\alpha,\beta)$ について
      線形 $\gamma=\mathbf X(c)(\alpha,\beta)+\mathbf o(c)$ になる（$a$ の行: 列 $\alpha_j$ に $A_t$。$b$ の行: 列 $\beta_j$ に $1/A_t$、
      定数項 $-B_t/A_t$）。そこで $(\alpha,\beta)$ は一般化最小二乗で消去し、定数は次を最小にする
      （`_linking.likelihood_linking_criterion`）。
      $$F(c)=\mathbf r^\top\mathbf W\mathbf r,\qquad\mathbf r=\hat\gamma-\mathbf o-\mathbf X
      (\mathbf X^\top\mathbf W\mathbf X)^{-1}\mathbf X^\top\mathbf W(\hat\gamma-\mathbf o)$$
      `"likelihood"` は $\mathbf W=\mathbf V^{-1}$ で、$F$ は定数を除いてプロファイル対数尤度の $-2$ 倍になる。同じフォームの
      相関のある推定値を二重に数えない。`"independent_likelihood"` は $\mathbf W=\operatorname{diag}(\mathbf V)^{-1}$ で、
      分散だけを使う（$\mathbf V$ が特異でも使える）。`criterion` は解での $F$（equateMultiple の `indlik` の目的関数と同じ。
      `lik` の目的関数とは、$\log\det\mathbf V$ を含む定数を除いて 2 倍の関係）。
    - **重み行列**（`linking._likelihood_precision`）。$\mathbf V=\mathbf G\mathbf V_\eta\mathbf G^\top$、
      $\mathbf G=\partial\gamma/\partial\eta^\top$（`jax.jacfwd`）。$\mathbf V_\eta$ は各推定の `vcov` のうち、共通項目の自由
      パラメタの部分。漸近線 $g,u$ は自由パラメタだが $\mathbf G$ の行は 0 なので、積分して消したことになる（equateMultiple は
      その行を削除する。同じこと）。1 つのフォームにしかない項目の項は要らない: それぞれ自分の $(\alpha_j,\beta_j)$ を持つので、
      正規尤度から消去すると共通項目の周辺共分散が残る（equateMultiple は計画行列に入れている。両者が一致することは V100 で
      確かめた）。$\mathbf V_\eta$ は、別々の推定の間では 0（項目 7 の規則）、1 つの推定の 2 つのグループの間では交差ブロックを保つ。
    - **条件。** 1 因子。共通項目は 2 値（項目 12 と同じ）で、どのフォームでも傾きと切片が自由。どのフォームにも `vcov` がある。
      満たさなければ `SpecificationError`（傾きを固定した Rasch 項目は $a$ の分散がない。equateMultiple はそういうフォームで
      $A=1$ に固定するが、潜在分散が自由な 2 つの Rasch 推定の間のリンクはそうならない。推測で決めずに拒む）。`"likelihood"` は
      さらに $\mathbf V$ が正定値であること（コレスキー分解）。共通項目の間に等値制約があると満たさない。
    - **最適化。** 平均・幾何平均の定数から `newton_minimize`。`tol` がほかの目的関数と同じ尺度になるよう、
      $F/\max_iW_{ii}$ を最小にする（`grad_norm` はこの尺度での値）。求積は使わない。`nodes` と `weights` は無視する。
    - **標準誤差。** $\mathbf W$ を固定して $\partial c/\partial\eta=-H_{cc}^{-1}H_{c\eta}$
      （`_linking.likelihood_linking_jacobian`）。あとはほかの方法と同じく `delta_vcov` と `_sensitivity` に渡すので、
      `between()`、`inverse()`、`link_chain()`、`irt_equate(se=True)` はそのまま動く。equateMultiple の `obsinf = FALSE` と同じ。
      $\mathbf W$ は（$\mathbf G$ を通して）$\hat\eta$ にも、推定された $\mathbf V_\eta$ にも依存する。どちらの影響も残差
      $\mathbf r$ に比例し、モデルが正しければ残差は確率収束で 0 になるので、$\mathbf W$ を固定する扱いは 1 次まで正しい
      （§16.5 で求積の重みを固定するのと同じ）。ただし小標本では無視できない: `tests/test_equating_se.py` の 800 人の
      3 フォームでは、$\mathbf G$ も動かした中心差分と報告する SE が最大 14% ずれる。equateMultiple の既定
      （`obsinf = TRUE`。プロファイル対数尤度のヘッセ行列の逆）は入れない: `"likelihood"` でしか成り立たず、下流の SE に要る
      微分も得られない。V100 のフォームでは、その SE はデルタ法の 0.89〜1.00 倍。
    - **やっていないこと。** 多値の共通項目と $D>1$（項目 12・16 の制限）。2 フォーム用の `link(method="likelihood")`
      （`link_multiple()` に 2 フォームを渡せばよい）。$F$ を $\chi^2$ と比べて共通項目の不変性を調べる検定。equateMultiple の
      罰則付き DIF 効果（`multiDIF`）。
    - **照合（V100）。** V70 のフォームで、`multiec(method = "lik")` を基準フォーム 1 と 3、`"indlik"` を基準フォーム 1。
      `multiec()` の BFGS は目的関数の相対変化 $10^{-8}$ で止まるので、参照値には、パッケージ自身の目的関数をその解から
      `nlminb()` で最小化した解も入れた。定数はその最小解と $3.2\times10^{-8}$ 以内、`multiec()` そのものとは
      $5.9\times10^{-5}$ 以内。共分散は最大要素の $3.6\times10^{-4}$ 以内（equateMultiple は自分の解で前進差分により微分する）。
      `indlik` の目的関数は `criterion` と相対 $10^{-9}$ で一致。内部の検査: 厳密な復元、どの基準でも同じ目的関数値と
      `between()`、$\mathbf W$ を固定した全体の中心差分と SE が $10^{-4}$ で一致（`tests/test_link_multiple.py`）。

## 36. パラメトリック・ノンパラメトリックなブートストラップ（#181）

1. **目的。** 漸近共分散に頼らない標準誤差と区間、派生量（効果量、分類の指標）のブートストラップ分布、参照分布が
   分からないか実装していない適合度統計量（双因子・Davidian・混合モデルの M2、Q3 など）の $p$ 値。
2. **API。** `FitResult.bootstrap(data, *, n_replicates=200, key, kind="parametric", group=None,
   item_names=None, statistic=None, level=0.95, batch_size=None)` → `BootstrapResult`（`flexpyirt.bootstrap`）。
   `data` は推定に使ったデータ（同じ行数）で、群の大きさ、欠測、ノンパラメトリックでは再抽出する行を決める。
   `key` は必須（推算値と同じく、大域的な乱数状態を使わない）。
3. **反復データ。**
   - `"parametric"`: `simulate_responses(res, n_obs=<群の大きさ>, key=k_b)`。各群の生成値をその群の行に元の順で
     入れ、元の欠測のセルを NaN にする。したがって潜在分布の族や多次元モデルは `simulate_responses` と同じく扱える。
   - `"nonparametric"`: 各群の中で行を復元抽出する（群の大きさは固定。`boot.mirt()` がすべての群があることを確かめる
     のと同じ趣旨）。元のデータを一度だけコンパイルし、反復はパターンの度数だけを変える
     （`counts[p] = 再抽出した行のうちパターン p のものの数`）。反復は `CompiledProblem` のほかの葉をすべて共有する。
4. **推定。** 推定結果のパラメタ表を `value = estimate` にして使い（固定値・等値・事前分布・範囲はそのまま、初期値は
   推定値）、`BAEM` も推定結果のもの。パラメトリックの反復は別々にコンパイルし、度数 0 の行で共通の行数まで埋める
   （`_pad_problem`。`pad_patterns` と同じ、§4.1）。そのうえで `_batch.stack_problems` と `run_batch` でまとめて推定する
   （§30）。積み重ねられない場合（群ブロック化した問題、§26、または `float32` のウォームアップ）は 1 つずつ `_run_em`
   で推定する。あるカテゴリがまったく出ない（または全員欠測の項目がある）パラメトリックの反復は `prepare()` で
   `SpecificationError` になり、収束しなかった反復と同じく未収束として記録する。その数は `FlexpyirtWarning` で知らせ、
   すべての要約から除く。
5. **統計量。** `statistic(fit, data)`。反復を標準誤差なしの `FitResult`（`fit._finish(..., se=None)`、警告は抑える）
   と、反復の反応（欠測は NaN の DataFrame）で呼ぶ。データの引数があるので、データに基づく統計量（M2、Q3、S-X2、
   受験者適合度）が使える。`FitResult` はデータを持たない。
6. **要約。** `replicates`（B × 自由パラメタ。ラベルは `item.param`、`latent.param`、多母集団では群が先頭）、
   `parameters`（推定結果の `estimate` と `se`、`boot_mean`、収束した反復の標準偏差（ddof 1）の `boot_se`、`bias`、
   パーセンタイル区間の `lower` / `upper`）、`interval(level)`、`p_value(alternative)`:
   $p=(1+\#\{T^*_b\ge T\})/(1+B)$（Davison & Hinkley, 1997, 式 4.11）、`"less"`、`"two_sided"` は
   $\min(1,2\min(p_\ge,p_\le))$。
7. **未対応。** 双因子・two-tier モデル（まだ）と、ウェイトやクラスタのある設計のパラメトリック・ブートストラップ
   （項目 8）。偏り補正（BCa）区間とジャックナイフは追加の候補。
8. **標本ウェイトとクラスタ：デザインベースのブートストラップ（#217、V91）。**
   - **API。** `bootstrap(..., weights=None, cluster=None)`。`weights=` で推定した結果には同じウェイトが要る
     （合計が `FitResult._sum_weights` と相対 $10^{-10}$ 以内で一致し、正のウェイトの行数が `n_obs` と一致する
     こと）。ウェイトのない推定結果は `weights` を受け付けない。`cluster` は一次抽出単位（PSU）で、クラスタ付きの
     推定結果ならその数を `_n_clusters` と照らす。どちらも `kind="nonparametric"` が必要。パラメトリック・
     ブートストラップはモデルから生成するので、従うべき標本設計がない。クラスタ付きの推定結果を `cluster=` なしで
     ノンパラメトリックにブートストラップすると、回答者を再標本化し、警告（`FlexpyirtWarning`）を出す。
   - **反復：リスケーリング・ブートストラップ**（Rao & Wu, 1988; Rao, Wu & Yue, 1992）。PSU はクラスタ、
     `cluster` がなければ回答者。層は、どの PSU も 1 つの群に収まるならモデルの群、そうでなければ（群をまたぐ
     クラスタ）1 層。PSU が $n_h\ge2$ 個の層 $h$ で $n_h-1$ 個の PSU を復元抽出し、PSU $c$ が選ばれた回数を
     $r^{(b)}_{hc}$ として、PSU $c$ の回答者 $i$ の反復ウェイトを
     $$w^{(b)}_i=w_i\,\frac{n_h}{n_h-1}\,r^{(b)}_{hc}$$
     とする（クラスタ付きでウェイトのない推定結果では $w_i=1$）。モデルは
     $\max_\eta\sum_iw_i^{(b)}\log L_i(\eta)$（と事前分布）で推定し直す。これは R の survey パッケージの
     「subbootstrap」（`as.svrepdesign(type = "subbootstrap")`、`subbootweights()`）で、Rao, Wu & Yue の
     尺度係数 $\lambda=1$（復元抽出、または第 1 段の抽出率が無視できる場合）にあたる。
   - **$n_h-1$ の理由。** $m_h=n_h-1$ 個を抽出すると、線形統計量のブートストラップ分散は、どの $n_h$ でも
     復元抽出のデザインベースの分散推定量 $\frac{n_h}{n_h-1}\sum_c(u_c-\bar u)^2$ にちょうど等しい（Rao &
     Wu, 1988）。ウェイト付きの推定量はウェイト付きスコアの合計の滑らかな関数なので、`boot_se` は同じ `weights` /
     `cluster` での `fit(..., se="sandwich")`（§17.6。クラスタ付きでは $\frac{G}{G-1}\sum_cu_cu_c^\top$）と同じ
     分散を推定する。違うのは、サンドイッチが層内でスコアを中心化しないことと、クラスタなしでは
     $\frac{n}{n-1}$ がないことだけ。ウェイトもクラスタもない推定結果は項目 3 の通常のブートストラップ（$n_g$ 行を
     すべて抽出）のままで、結果は変わらない。
   - **計算。** データはその推定結果のウェイトで 1 回だけコンパイルする。反復 $b$ で変わるのはパターンの度数
     $c^{(b)}_p=\sum_{i:\,y_i=p}w^{(b)}_i$ だけなので、ウェイトのない場合と同じく `run_batch` 用に積み重ねられる。
     ウェイト 0 の行は `fit()` と同じく最初に除く。
   - **要約。** 項目 6 と同じ。`boot_se` は収束した反復の SD（ddof 1）で、survey の反復分散（`scale`
     $=1/(B-1)$、反復の平均を中心とする `mse = FALSE`）に等しい。`statistic` を与えると、反復の推定結果は
     ウェイト付き（`_sum_weights` は反復の合計なので、データに基づく適合度統計は受け付けない。§17.4）で、`data`
     には抽出した行が入る（各 PSU の行を $r^{(b)}_{hc}$ 回繰り返す）。反復ウェイトは渡さない。
   - **照合（V91）。** (a) R での再計算（`validation/r/v91_weighted_bootstrap_reference.R`）：survey の
     `subbootweights()` で 30 組の反復ウェイトを作り、それぞれ mirt を `survey.weights` で推定し直す。flexpyirt の
     反復は自前の抽出の代わりに survey の乗数を使う（層と係数 $n_h/(n_h-1)$ の確認にもなる）。40 校の 2PL（1 層、
     PSU は学校、欠測 3%）と 2 群の 2PL（層は群、PSU は回答者）：反復の推定値は $10^{-6}$ 以内（実測
     $1.0\times10^{-9}$ と $5.1\times10^{-7}$）、ブートストラップ SE は相対 $10^{-5}$。2 群のケースでは焦点群の分散を
     1 に固定した。自由にすると、mirt の EM はウェイト付きの最大値より対数尤度で $4\times10^{-4}$〜$6\times10^{-2}$
     手前で止まった。(b) 繰り返し標本（`validation/simulation/weighted_bootstrap.py`。1000 校の母集団から 40 校を選ぶ
     情報のある 2 段抽出を 200 回、$B=200$）：ブートストラップ SE と経験的 SD の比は 16 パラメタ中 14 個で 0.97〜1.10。
     $d=2.7$ の項目は 1.78 と 1.93。少数の反復で推定値が非常に大きくなり、SD がそれに敏感なため（サンドイッチは
     0.92〜0.94）。パーセンタイル区間の被覆率は平均 0.932（0.905〜0.960、二項 SE 0.015）、サンドイッチの Wald 区間は
     0.950。(c) 単体テスト：抽出、層、反復が反復ウェイトでの `fit()` と一致すること、クラスタ・サンドイッチとの SE の
     比較、エラー。
9. **照合（V64）。** (a) mirt の `boot.mirt()`（2000 反復）と flexpyirt のノンパラメトリック・ブートストラップ
   （2000 反復）（欠測のある 2PL、GRM）。どちらも乱数によるので、許容誤差はモンテカルロ誤差から決める。
   (b) パラメトリック・ブートストラップによる M2 検定の第 1 種の誤りのシミュレーション研究
   （`validation/simulation/bootstrap_type1.py`）。(c) 単体テスト: 同じキーで同じ反復、ノンパラメトリックの反復が
   再抽出したデータへの `fit()` と一致、パラメトリックの反復が欠測のセルを保つ、反復の頑健なばらつきが Oakes SE と
   一致。結果: (a) SE の最大差は 6.3% と 4.7%、比の平均は 1.005 と 0.991。(b) 棄却率は 0.05 で 0.050、0.10 で 0.065
   （200 データ）。0.05 より上ではやや保守的（VALIDATION.md V64）。

## 37. 一般の Wald 検定とプロファイル尤度区間（#182）

1. **名前。** `FitResult.free_parameter_names` は自由パラメタを `free_id` の順（`vcov` の行）に名付ける: `item.param`、
   `latent.param`。多母集団では群を先頭に付ける。複数の行が共有するパラメタは最初の行の名前で呼び、どの行の名前も
   受け付ける（`inference.free_parameter_labels`）。
2. **Wald**（`FitResult.wald(hypothesis, *, rhs=None)`。Wald, 1943。mirt の `wald(object, L, C)`）。
   $H_0:g(\boldsymbol\eta)=\mathbf c$、$W=(g-\mathbf c)^\top(\mathbf G\mathbf V\mathbf G^\top)^{-1}(g-\mathbf c)\sim\chi^2_r$。
   - 仮説は、マッピング `{名前: 係数}`（1 行）、そのリスト、`free_parameter_names` の順の `(r, n_free)` 行列、または名前から
     JAX のスカラーへのマッピングを受け取る呼び出し可能 `g(params)`。
   - 呼び出し可能なら $\mathbf G$ は `jax.jacobian`（デルタ法）、それ以外は $\mathbf G=\mathbf L$。
   - 戻り値は 1 行の DataFrame `W`、`df`、`p`。
   - 次の場合は受け付けない: `vcov` がない推定結果、未知の名前、一次従属な行（一般化逆行列は使わず、
     $\mathbf G\mathbf V\mathbf G^\top$ の階数が $r$ 未満ならエラー）、有限でない値。
3. **プロファイル区間**（`FitResult.profile_ci(data, *, params=None, level=0.95)`。Venzon & Moolgavkar, 1988;
   Chalmers, Pek & Liu, 2017。mirt の `PLCI.mirt`）。
   - **プロファイル。** $\{v:2[\ell(\hat\eta)-\ell_p(v)]\le\chi^2_{1,\text{level}}\}$。事前分布があれば対数事後。
     $\ell_p(v)$ はパラメタを $v$ に固定して推定し直す。その `free_id` の行を固定にし、後の id を詰め直すので
     （`_fixed_table`）、等値制約では共有するすべての行が固定される。固定したパラメタ自身の $v$ での対数事前分布は
     足し戻す（項目 9）。
   - **推定し直し。** 推定値から、推定結果の `BAEM` を `tol = 1e-9`、反復数を 2000 以上にして（`float32` の
     ウォームアップなし）始める。最大値もまず推定値からこの許容誤差で推定し直す。推定し直しは収束しなければ
     ならない（項目 9）。
   - **探索**（`_end_point`）。推定値から Wald の半幅の半分 $\tfrac12\sqrt{\chi^2}\,\mathrm{SE}$ の歩幅で離れていき
     （8 歩のあとは倍々）、逸脱度がはじめて切断点に達した点まで進む。そのうえで最後の 1 歩の中を Brent 法
     （`xtol = 1e-7`）で解く。
   - **最初の交点。** 区間は推定値を含む連結な領域なので、端点は最初の交点。プロファイルは単調とは限らない。
     V65 の 3PL の項目 t07 では、切片を推定値から遠ざけると傾きが限りなく大きくなり、逸脱度がまた下がる
     （$d=3$ で 96、$d=5$ で 42）。最初の 1 歩を Wald の半幅全体にすると、1.79 の交点を飛び越えてこの領域に入った。
4. **境界。** パラメタの境界（分散 0、漸近線 0 / 1）まで逸脱度が切断点を下回るなら、端点は境界で、
   `lower_at_bound` / `upper_at_bound` が真になる。探索は境界の $10^{-8}(1+|b|)$ 内側で止める。
5. **最大値を上回る推定し直し。**
   - **小さな超過。** 制約した推定し直しが最大値を上回ることがある。境界上の最大値の手前で EM が止まった場合で、
     EM はそこへゆっくり進む（最大値が 0 にある Rasch の分散は、既定の許容誤差では 0.028、1e-10 でも 0.0009 で
     止まる）。超過が逸脱度で 0.01 以下なら、最大値をその推定し直しに移して探索をやり直す（5 回まで。以降の
     パラメタも新しい最大値を使う）。
   - **大きな超過。** ほかの局所最大か、極端な値での数値の問題（#193: 傾き $10^{25}$ 程度での完全ファミリーの
     E-step の桁落ち）を意味する。その端点は NaN にし、`ConvergenceWarning` を出す。
6. **未対応。** `EmpiricalHistogram`（固定できるパラメトリックな潜在分布がない）。標本ウェイトは項目 8。推定し直しのバッチ化は
   まだで、1 パラメタに 20〜40 回の推定し直しがかかる。
7. **照合（V65）。** LSAT7 の 2PL、分散自由の LSAT7 Rasch、シミュレーションの 3PL で mirt と比べる。
   - **Wald。** 3 つの検定（2 行の検定と C が 0 でない検定を含む）が相対 $10^{-7}$ 以内。
   - **2PL と Rasch の PLCI。** $2\times10^{-5}$ 以内（mirt の探索の許容誤差）。
   - **3PL の PLCI。** mirt の `PLCI.mirt` は当て推量パラメタで失敗する（`search_bound = TRUE` はエラーで止まり、
     `FALSE` は [0, 1] を未収束で返す）。上端 1 つ（t07.a: 30）は収束しない。当て推量パラメタが境界にある t04.a では
     早く止まる（mirt の端点での逸脱度は 0.59）。
   - **3PL の比較。** mirt が収束したところでは flexpyirt の端点を $10^{-2}$ 以内で比べる（t04.a は除く）。flexpyirt の
     各端点は直接も確かめる: そこにパラメタを固定して推定し直すと、逸脱度が切断点に $2\times10^{-3}$ 以内で一致する。
8. **標本ウェイトとクラスタ（#217、V92）。** `profile_ci(..., weights=, cluster=)`。ウェイト付きの推定結果には同じ
   ウェイト（合計と正の行数が同じ）が要り、ウェイトのない推定結果は受け付けない。クラスタ付きの推定結果を `cluster=`
   なしで使うと警告する。
   - **擬似尤度。** プロファイルする関数はウェイト付きの対数擬似尤度 $\ell_w=\sum_iw_i\log L_i$（と事前分布）で、
     ウェイト付きで推定し直す。標本設計のもとでは逸脱度は $\chi^2_1$ に従わない。スカラーのパラメタでは
     $D_w(\eta_{k0})\to\delta_k\chi^2_1$、
     $$\delta_k=\frac{[\mathbf H_w^{-1}\mathbf B_w\mathbf H_w^{-1}]_{kk}}{[\mathbf H_w^{-1}]_{kk}}$$
     で、`se="sandwich"`（§17.6、同じウェイトとクラスタ）のデザインベースの分散をウェイト付き情報量の逆で割った
     もの。1 次の Rao–Scott 補正（Rao & Scott, 1984; Lumley & Scott, 2014）で、1 パラメタなら漸近的に正確
     （推定値の近くで $D_w(v)\approx(v-\hat\eta_k)^2/[\mathbf H_w^{-1}]_{kk}$、$\operatorname{Var}\hat\eta_k=
     [\mathbf V]_{kk}$）。
   - **区間。** $\{v:D_w(v)\le\delta_k\chi^2_{1,\text{level}}\}$。探索は同じで、閾値を $\delta_k\chi^2$、刻みを
     $\sqrt{[\mathbf H_w^{-1}]_{kk}}$ から取る。1 次ではサンドイッチ SE の Wald 区間と同じで、推定値から離れると尤度の
     形とパラメタの境界を保つ。$\mathbf H_w$（Oakes）と $\mathbf B_w$ は、厳しく推定し直した最大値で 1 回だけ評価する。
     結果には `design_effect`（$\delta_k$）の列が付く。ウェイトもクラスタもなければ何も変わらない。
   - **照合（V92）。** R での再計算と比べる：推定とすべての制約付き再推定は mirt の `survey.weights`、$\delta_k$ は
     R で書いた対数尤度の numDeriv による個人スコアとウェイト付き対数尤度のヘッセ行列、端点は尺度調整した逸脱度の
     `uniroot`。デザイン効果（1.54〜6.40）は相対 $1.6\times10^{-7}$ 以内、端点は $4.3\times10^{-8}$ 以内、§38.8 の
     スコア統計量は $1.1\times10^{-7}$ 以内。

9. **プロファイルするパラメタの事前分布と、収束しない推定し直し（#286、#289）。**
   - **事前分布。** パラメタを固定すると、その座標が事前分布ごと制約付きの問題から外れる。そのため制約付きの
     対数事後に $\log\pi_k(v)$ がなく、プロファイルするパラメタの事前分布は区間に効いていなかった。これを
     `free_id` ごとに 1 回足し戻す（共有パラメタの事前分布は 1 つ）。評価は制約なしの問題の事前分布の符号を使った
     `eval_log_prior` で、つまり制約なしの対数事後がそれを持つ $\boldsymbol\eta$ の座標で行う。最大値との比較
     （項目 5）も同じ和を使う。ウェイトがあってもこの項は尺度調整しない: プロファイルする関数 $\ell_w+\log\pi$ の
     一部で、$\delta_k$ が掛かるのは切断点だけである（項目 8）。
   - **確認。** 傾き 1 の 2 項目、各パターン 3 件、一方の切片に SD $1/\sqrt{2\pi}$ の正規事前分布（対数密度
     $-\pi v^2$）: 端点 ±0.679053（監査の R の計算）。事前分布がなければ ±1.384804 で、以前はこちらを返していた。
   - **収束**（`_converged_em`、#296）。最大の手前で止まった推定し直しは対数事後が低すぎる。制約付きの推定し直しなら
     逸脱度が大きくなり、区間が狭くなる。推定し直しは `max_iter = max(推定結果の値, 2000)` で走らせ、受け入れられない
     実行は止まった点から続ける（4 回まで）。次のすべてを満たす実行を受け入れる。
     - **有限で、下がらない。** 対数事後とパラメタが有限で、対数事後が実行の中でも、続ける前の実行からも、
       $64\,\varepsilon(1+|f|)$（丸め）を超えて下がらない。満たさなければ、その推定し直しはすぐに失敗とする。
     - **射影スコア。** 箱 $l\le\eta\le u$ の上で $f=\ell+\log\pi$ が最大になる点では、スコア $g=\nabla f$ は
       境界の内側のパラメタで 0、下限で $\le0$、上限で $\ge0$ である（Karush–Kuhn–Tucker 条件。Bertsekas, 1982）
       。$s_i=1+|\eta_i|$、$x_i=\eta_i/s_i$、$v_i=s_ig_i/N$（$N$ は（ウェイト付きの）度数の合計）として、
       残差 $r_i=\operatorname{clip}(x_i+v_i,\,l_i/s_i,\,u_i/s_i)-x_i$ はこの条件のもとでちょうど 0 になる。
       $\max_i|r_i|\le10^{-6}$ を求める（`_projected_score`。$g$ は `jax.grad`）。$N$ で割ると 1 観測あたりのスコアに
       なるので、条件はウェイトの尺度によらない。この許容値は数値上の方針で、EM の許容誤差とは別である。
     - **`tol` か、続きの実行。** 実行が `tol` を満たすか、前の実行の続きである。境界上の最大へ這い寄る EM
       （項目 5）は `tol` を満たさないが、続きの実行は射影スコアが消える点に着く（項目 5 の Rasch の分散:
       受け入れられ、端点は小数 6 桁まで同じ）。
   - **これが置き換えたもの。** #292 は、続きの 1 回分で逸脱度が $10^{-4}$ 未満しか上がらない実行を受け入れていた。
     これは対数事後が下がった実行も受け入れ、非有限の値を見ず、目的関数が上がらなくなったことを最大の証拠と
     していた（M. T. Eser による #292 のレビュー。この修正はそのパッチに従う）。
   - **限界。** 射影スコアは 1 階の必要条件で、鞍点、最大でないごく平らな点、ほかのパラメタについての別の
     局所最大を除外しない。尺度 $s_i$ はパラメタ化に依存する。
   - **失敗。** 制約付きの推定し直しがそれでも受け入れられなければ、その端は NaN で、パラメタと端を名指しした
     `ConvergenceWarning` を出す（最大値を上回る推定し直しと同じ扱い）。最大値の推定し直しが受け入れられなければ、
     すべての区間が NaN で、警告は 1 つ。例外は投げない: ほかのパラメタの区間は返す。
   - **確認。** 同じ 2 項目で傾き 3、`tol = 1e-10`、`max_iter = 1`: 推定は対称性から最大にあるが、推定し直しは
     そうでない。以前は ±2.275757 を返した（そこでの逸脱度は 3.60）。今は ±2.350978 で、監査の R の値。

## 38. Lagrange 乗数（スコア）検定（#183）

1. **目的。** 制約を外すと適合がよくなるかを、制約したままの推定結果だけで検定する: 全項目の DIF の候補（群間の等値）、
   Rasch 項目の自由な傾き、自由な当て推量。尤度比検定や Wald 検定と漸近的に同等だが、候補ごとに推定し直さない
   （Rao, 1948; Glas, 1998, 1999）。
2. **API。** `FitResult.lagrange(data, free, *, group=None, item_names=None, p_adjust="none")`（`flexpyirt.lagrange`）。
   `free` は検定の並びで、各検定は行の名前か、まとめて検定する名前のリスト。名前はパラメタ表のすべての行（固定でも
   自由でも）に付く: `item.param`、`latent.param`。多母集団では群が先頭（`parameter_row_labels`）。戻り値は検定ごとに
   1 行: `parameters`、`X2`、`df`、`p`、`p_adjusted`（Holm / BH。DIF と同じ）。`data` は推定に使ったデータ。
3. **解放**（`_release`）。固定の行は新しい `free_id` で自由にする。`free_id` を他の行と共有する自由な行（群間や項目間の
   等値）には自分だけの新しい `free_id` を与える。すでに単独で自由な行はエラー。解放したパラメタは今の値から始まるので、
   解放したモデルのパラメタ $\tilde{\boldsymbol\eta}$ は制約したモデルの推定値と同じ。
4. **統計量。** スコア $\mathbf s=\nabla_\eta\log p(\mathbf y\mid\tilde\eta)$（事前分布があれば対数事後。`jax.grad`）と、
   $\tilde\eta$ での解放したモデルの Oakes 情報量 $\mathbf I$（Oakes の恒等式はどの点でも成り立つので、そこでの観測情報量）で
   $$LM=\mathbf s^\top\mathbf I^{-1}\mathbf s\sim\chi^2_{df},\qquad df=\text{解放した数}.$$
   **スコア全体を使う。** 固定のパラメタを解放したときは、ほかのスコアは 0（制約したモデルの推定値がそれらを最大化する）
   なので $LM=s_r^2[\mathbf I^{-1}]_{rr}$ になる。等値を分けたときはそうならない: まだ共有しているパラメタはほかの群の寄与
   だけを持ち、そのスコアは解放したものの符号反転になる（V66 の DIF のケースで −13.77 と +13.77）。全体を使う形は
   パラメタの付け替えに対して不変で、$d_A$ のスコアが 0 になる付け方 $(d_A,\ \delta=d_B-d_A)$ での解放分だけの形と一致する。
5. **特異な情報量。** $\mathbf I$ が特異なら（識別できない解放。アンカーのない自由な潜在平均など）`X2` は NaN。
6. **未対応。** `EmpiricalHistogram`（`SpecificationError`）。標本ウェイトは項目 8。
7. **mirt の `lagrange()`（V66）。** 2 つの点で誤っている（1 つ目は mirt 1.49 で直った）。
   - **違うモデルの情報量。** 情報量を `mirt(dat, model, sv = ...)` で、項目の型も制約も渡さずに求めるので、LSAT7 の
     Rasch では、潜在分散を固定した 2PL の行列になる（$[\mathbf I^{-1}]_{11}$ が 0.0366 でなく 0.0289）。
   - **解放分だけのスコア。** 解放したパラメタの勾配だけを使う（$g_r^\top[\mathbf I^{-1}]_{rr}g_r$）。
   - **使わない写し。** `const = "none"` を、推定し直しに使わないパラメタ値の写しに設定する。
   - **代わりの参照値。** mirt 自身の部品から正しく組み立てた統計量: 解放したモデルのすべての自由パラメタについての
     mirt の対数尤度の Richardson 勾配（制約した組はまとめて動かす）と、そのモデルの mirt の Oakes 情報量（項目の型を
     保ち、解放した行を `const = "none"` で推定し、1 つだけ残った組は外す）。
8. **標本ウェイトとクラスタ（#217、V92）。** `lagrange(..., weights=, cluster=)`。検査は §37.8 と同じ。ウェイト付き
   擬似尤度のスコアの分散はデザインベースの $\mathbf B_w$（§17.6）で $\mathbf H_w$ ではないので、$LM$ は $\chi^2$ に
   従わない。そこで一般化（頑健）スコア統計量を使う（Boos, 1992; Rao, Scott & Skinner, 1998）:
   $$X^2=\mathbf s^\top\mathbf H^{-1}\mathbf C^\top\big(\mathbf C\mathbf H^{-1}\mathbf B
   \mathbf H^{-1}\mathbf C^\top\big)^{-1}\mathbf C\mathbf H^{-1}\mathbf s\sim\chi^2_{df}$$
   $\mathbf s$、$\mathbf H$（Oakes）、$\mathbf B$ は制約付き推定値での解放モデルのもの、$\mathbf C$ は解放モデルの
   パラメタでの制約：解放した固定パラメタには $\mathbf e_k$、共有パラメタ $j$ から分けたパラメタ $k$ には
   $\mathbf e_k-\mathbf e_j$（`_release`）。$\mathbf C\mathbf H^{-1}\mathbf s$ は
   $\mathbf C(\hat{\boldsymbol\eta}-\tilde{\boldsymbol\eta})$（制約付き推定値からの 1 回の Newton ステップ）の
   推定で、$\mathbf C\mathbf V\mathbf C^\top$ はそのデザインベースの分散。$\mathbf B=\mathbf H$ で制約付きの
   スコア方程式が成り立てば、$X^2$ は項目 4 の $\mathbf s^\top\mathbf H^{-1}\mathbf s$ に一致する。V92 で照合
   （mirt のウェイト付き制約付き推定値で、R の対数尤度の numDeriv によるスコアとヘッセ行列）。

## 39. 項目デザイン: LLTM と構造化した項目パラメタ（#184）

1. **モデル。** 構造化した項目パラメタ $(j,p)$ ごとに（それぞれデザイン行列 $\mathbf Q$ の 1 行）
   $\xi_{j,p}=\mathbf q_{(j,p)}^\top\boldsymbol\beta$。Rasch の切片なら線形ロジスティックテストモデル（Fischer, 1973）、
   2PL ならその形（Embretson, 1999）、PCM / GPCM のカテゴリ切片 $d_{jk}$ なら線形部分得点モデル（Fischer & Ponocny,
   1994。GRM の閾値も同様）、項目の共変量を使う説明的項目モデル（De Boeck & Wilson, 2004）。1 つのデザインで項目の
   複数のパラメタ（閾値、または傾きと切片）を構造化できる。$\mathbf Q$ にないパラメタは自分の値を持つ。項目の残差効果はない（そのランダム項目モデルには MHRM か変量効果の
   推定法が要る）。
2. **API。** `Model.with_item_design(design, *, param=None)`。`design` は特徴を列とする DataFrame で、索引は項目
   （どの行もパラメタ `param`。省略時は `"d"`）か、2 段の `(item, param)`（行ごとにパラメタを名指す。このとき `param` は
   省略する）。`item_design`（行 `(item, param, values)`）と `design_features` として持ち、`design_params` は構造化した
   パラメタの一覧。`_check_item_design` が確かめる: 同じ行が 2 度ないこと、既知の項目、パラメタがあること、有限、
   潜在回帰がないこと。`FitResult.item_design` は `feature`、`estimate`、`se`。
   - *第 2 段階での変更。* 第 1 段階（v0.2.0）は行 `(item, values)` とフィールド `design_param` を持っていた。どちらも
     行 `(item, param, values)` になった。`with_item_design(design)` と `with_item_design(design, param="a")` の
     呼び方は変わらない。
3. **コアを変えない推定**（`flexpyirt.item_design`）。
   - **付け替え。** いつものパラメタベクトル $\boldsymbol\psi$（`free_id` ごとに 1 つ）を $\mathbf D\boldsymbol\eta$ と
     書く。$\mathbf D$ の構造化した行は $\boldsymbol\beta$ の列の上の $\mathbf q_j$、ほかの行は単位列 1 つ、
     $\boldsymbol\eta=(\boldsymbol\psi_{\text{plain}},\boldsymbol\beta)$（`_design_matrix`）。
   - **EM**（`design_em`。jit した `lax.while_loop`）。E-step は `e_step(prob, Dη)`。M-step は
     $Q(\mathbf D\boldsymbol\eta)+\log\pi(\mathbf D\boldsymbol\eta)$ について $\boldsymbol\eta$ 全体のマスク付き
     Newton を `n_newton` 歩。目的関数は減らないので EM は単調。
   - **初期値と範囲。** $\boldsymbol\beta$ の初期値は既定の初期値への最小二乗。範囲はそのままの座標のもので、
     $\boldsymbol\beta$ には範囲がない。GRM の閾値は順序を保つ必要がある: 順序を崩す Newton の歩は目的関数が NaN に
     なり、構造化しない M-step と同じく直線探索で縮める。
   - **識別性。** $\mathbf Q$ は列について最大階数でなければならない（`IdentificationError`）。構造化したパラメタは
     パラメタ表で単独で自由、かつ事前分布なしであること。
4. **標準誤差。** $\mathbf I_\eta=\mathbf D^\top\mathbf I_\psi\mathbf D$。$\mathbf I_\psi$ は
   $\mathbf D\hat{\boldsymbol\eta}$ でのいつもの問題の Oakes または Hessian の情報量（$\mathbf D$ が線形なので厳密）。
5. **結果。**
   - `parameters` の構造化した行は派生値: `free` は偽、`estimate` は $\mathbf q_j^\top\hat{\boldsymbol\beta}$、`se` は
     $\mathbf D\mathbf V_\eta\mathbf D^\top$ から。
   - ほかの自由な行は $\boldsymbol\eta$ の順に番号を付け直す。`_eta` と `vcov` はそれらだけで、共分散全体は
     `_design_vcov`。したがって後段のメソッド（スコアリング、適合度、情報量、リンキング）は派生したパラメタを
     固定として扱う。
   - `n_params` は $\boldsymbol\beta$ を数える。
   - **JSON（スキーマ 14、§15.26）。** モデルのキー `item_design`（`{"item", "param", "values"}` のリスト）と
     `design_features`（デザインがなければどちらも空）、トップレベルの `item_design`（`estimate`、`se`、`vcov`。
     $\boldsymbol\eta$ 全体の共分散 `_design_vcov`）。トップレベルのキーはデザインのある推定でだけ書く。読み込みでは
     派生した行は NaN でない `se` を持ってよく（ほかの固定した行はだめ）、その推定値は
     $\mathbf q^\top\hat{\boldsymbol\beta}$ に等しく（$10^{-10}$）、`vcov` は `item_design.vcov` の左上のブロックで
     なければならない。スキーマ 13 以前のファイルはデザインなしとして読む。
6. **未対応。** 同じモデルでの潜在回帰（§34）、経験ヒストグラム、Anderson 加速、`float32` のウォームアップ。
7. **照合（V67）。** TAM と比べる（分散自由の Rasch LLTM は `tam.mml(A = )`、2PL の切片のデザインは
   `tam.mml.2pl(A = , irtmodel = "2PL")`）。
   - **一致。** 推定値・傾き・分散・対数尤度は $10^{-8}$ 程度で一致する。
   - **TAM の SE。** TAM の `se.xsi` は観測情報量の逆行列ではない（0.040 に対し 0.017 で、$1/\sqrt{I_{kk}}$ = 0.034
     よりも小さい）。
   - **flexpyirt の SE** は $\boldsymbol\eta$ での周辺対数尤度の中心差分 Hessian と比べる（$10^{-4}$）。
   - **単位デザイン。** $\mathbf Q=\mathbf I$ は構造化しない Rasch の推定と一致する（対数尤度 $5\times10^{-12}$、
     推定値 $4\times10^{-9}$、SE $3\times10^{-11}$）。
8. **照合（V68）。** LPCM と 2 つのパラメタへのデザインを TAM と比べる。
   - **ケース。** 分散自由の PCM の LPCM（`tam.mml(A = )`、4 カテゴリ。
     $d_{jk}=k\,\mathbf q_j^\top\boldsymbol\beta_{\text{loc}}+\sum_{h=2}^k\tau_h$）。傾きが自由で切片をデザインで与えた
     GPCM（`tam.mml.2pl(A = , irtmodel = "GPCM")`）。切片がデザインに従い、傾きを 2 つの群で共有する 2PL を、`a` と
     `d` への 1 つのデザインとして書いたもの（`tam.mml.2pl(irtmodel = "2PL.groups", est.slopegroups = )`）。
   - **対応。** TAM の $P(X=k)\propto\exp(b_{ik}\theta+\mathbf a_{ik}^\top\boldsymbol\xi)$ から
     $d_{jk}=\mathbf a_{j,k+1}^\top\boldsymbol\xi$ なので、$(j, d_k)$ の行は `A[j, k + 1, ]`。
   - **確認。** 推定値・傾き・分散・対数尤度は TAM と、SE は V67 と同じく中心差分 Hessian と比べる。
   - **GRM**（TAM に対応するものがない）: `d1`、または `a` と `d1` への指示変数の列のデザインは
     `equal_across_items()` を再現する（単体テスト）。PCM の全閾値への $\mathbf Q=\mathbf I$ は構造化しない PCM の
     推定を再現する。
9. **多母集団と多因子（第 3 段階）。**
   - **多母集団。** $\boldsymbol\beta$ は群に共通。構造化した $(j,p)$ は群ごとに 1 行あり、既定の表はそれらの行に
     1 つの `free_id` を与える（`build_table` での併合。潜在回帰の係数と同じ、§34.11）。そのため構造化したパラメタは
     群の間で等しく、アンカー項目と同じく群の尺度をつなぐ。群ごとの係数は用意しない（TAM にも mirt にもない。
     構造化した行を群ごとに自由にした表は `IdentificationError`）。構造化しないパラメタはモデル自身の等値制約に従い、
     それらには今までどおり `equal_across_groups()` が要る。
   - **多因子。** 変更はない。$\mathbf Q$ はどの項目パラメタ（`d`、`d1`..、`a1`..）にも使え、E ステップ、
     $Q(\mathbf D\boldsymbol\eta)+\log\pi$ の同時 M ステップ、Oakes / Hessian の情報量はコアのものなので、多次元・
     bifactor・two-tier（縮約した E ステップ、§17）をすでに扱える。潜在の分散・共分散は
     $\boldsymbol\eta_{\text{plain}}$ に入る。
   - **識別**（`_check_identification` とその多次元版の `_design_fixes_location`）。因子を $c$ だけずらすと、
     構造化した切片の行はそれぞれ $-v_rc$ だけ動く。$v_r=m_ra_j$（$a_j$ は項目のその因子への傾きで、自由なら 1。
     $m_r$ は PCM / GPCM 項目の $d_k$ なら $k$、それ以外は 1）。共通の $\boldsymbol\beta$ がこれを吸収できるのは
     $\mathbf v\in\operatorname{col}(\mathbf Q_r)$ のときだけ。そうでなければデザインは固定した切片と同じく
     すべての群の位置を固定し、潜在平均を自由にできる（たとえば切片の列がなく、行がすべて 0 の項目があるデザイン）。
     名義項目と独自の項目は「固定しない」とする（保守的）。傾きへのデザインは尺度を固定しない
     （$s\mathbf Q\boldsymbol\beta=\mathbf Q(s\boldsymbol\beta)$）。
   - **照合（V79）。** TAM と比べる: 2 群の Rasch LLTM（`tam.mml(A = , group = )`）、2 群で切片をデザインで与えた
     2PL（`tam.mml.2pl(A = , group = )`）、項目間 2 次元の Rasch LLTM（`tam.mml(A = , Q = )`）。潜在平均はすべて
     自由で切片の列はない。平均を固定すると TAM の共分散の更新は最尤推定にならないため（VALIDATION.md V79）。SE は
     V67 と同じく中心差分 Hessian と比べる。指示変数の列のデザインは、2 群・相関のある 2 因子・bifactor で
     `equal_across_items()`（と `equal_across_groups()`）を機械精度で再現する（単体テスト）。
10. **ウェイトと頑健な SE（第 4 段階）。** ウェイトはコンパイルした度数に入るので、デザインの EM はそのままで重み付き
    対数尤度を最大化する。$\boldsymbol\eta$ でのパターンごとのスコアは $\mathbf D^\top\mathbf s_p$ なので、
    §17.5〜§17.6 の行列はどれも $\mathbf D^\top\mathbf M\mathbf D$ に移る（`_design_information`）: 外積の情報量、
    Oakes のパン、`se="sandwich"` の（重み付き・クラスタ頑健な）中央の行列。照合（V80）は TAM の `pweights` と
    （Rasch LLTM と、切片をデザインで与えた 2PL。TAM はウェイトの和を $N$ にそろえるので、対数尤度は
    $N/\sum w$ 倍になる）。指示変数のデザインのサンドイッチ・外積・クラスタの SE は `equal_across_items()` のものと
    機械精度で一致する（単体テスト）。
11. **複数の初期値と SQUAREM（第 5 段階）。**
    - **SQUAREM**（`design_squarem`）: Varadhan & Roland (2008) のスキーム S3 を $\boldsymbol\eta$ でのデザインの EM
      写像に当てる。§4.6 と同じ安全策（候補が開いた境界の外に出るか、対数事後が $\boldsymbol\eta_1$ より低い間は
      $\alpha\leftarrow(\alpha-1)/2$ と最大 10 回戻す。受け入れた候補のあとに安定化の EM を 1 回、そうでなければ
      $\boldsymbol\eta_2$）。単調。`history` に反復ごとの EM の評価回数（2 か 3）と安全策を記録する。
    - **複数の初期値。** 通常の問題の初期値（`_batch.perturbed_starts`。初期値 1 は既定値）を $\boldsymbol\eta$ に
      移し（そのままの座標と、最小二乗の $\boldsymbol\beta$）、`vmap` でまとめて推定し（そのままの EM か SQUAREM）、
      `fit()` と同じ規則（収束したものを優先し、同点は早い初期値）で最良のものを選ぶ。`FitResult.starts` も同じ。
    - **確認**（単体テスト。外部の参照値はない。そのままの EM は V67〜V80 で照合済み）。SQUAREM はそのままの EM の
      最適値（対数尤度 $10^{-8}$、係数 $10^{-6}$）に、少ない反復で単調に達する。複数の初期値では初期値 1 が
      1 つの初期値での推定を再現する。
    - Anderson 加速と `float32` のウォームアップは未対応のまま。

## 40. コピュラ IRT: 残差依存コピュラと因子コピュラ

コピュラを使うモデルを 2 つ入れる。互いに独立で、別のブランチで実装する。

- **A. 残差依存コピュラ**（Braeken, Tuerlinckx & De Boeck, 2007; Braeken, 2011）。周辺の項目反応関数は変えず、
  テストレット内の局所依存を $\theta$ を与えたときのコピュラで表す。コアに新しいブロックが要る（§40.1〜40.7）。
- **B. 因子コピュラ**（Nikoloulopoulos & Joe, 2015）。局所独立はそのまま、項目と潜在変数を結ぶ関数をコピュラの
  条件付き分布に置き換える。新しい項目カーネルだけで、コアは変えない（§40.8）。

### 40.1 A のモデル

テストレット $c$ は項目 $j=1..m$（カテゴリ数 $K_j$）を持つ。$F_j(k\mid\theta)=\sum_{l\le k}P_{jl}(\theta)$、
$F_j(-1)=0$、$F_j(K_j-1)=1$ とおき、$m$ 次元のコピュラ $C_c(\cdot;\delta_c)$ で
$$P(\mathbf Y_c\le\mathbf y\mid\theta)=C_c\big(F_1(y_1\mid\theta),\dots,F_m(y_m\mid\theta);\delta_c\big)$$
と定める。同時確率は長方形の確率（各軸の 1 階差分）:
$$P(\mathbf Y_c=\mathbf y\mid\theta)=\sum_{\mathbf s\in\{0,1\}^m}(-1)^{|\mathbf s|}\,
C_c\big(F_1(y_1-s_1\mid\theta),\dots,F_m(y_m-s_m\mid\theta);\delta_c\big).$$
- 周辺は $P_{jk}(\theta)$ のまま（$u_i=1$ でコピュラは 1 次元低いコピュラになる）。項目パラメタの意味は局所独立の
  モデルと同じで、リンキングにそのまま使える。
- 離散の周辺ではコピュラは一意でないが、モデル（同時確率）は一意に決まる。
- コピュラは累積確率 $F_j$（$y\le k$ の向き）に当てる。sirt の `rasch.copula2` と同じ向き
  （2 値では $F_j(0)=1-P_j$）。非対称なコピュラ（Cook–Johnson）ではこの向きで結果が変わる。
- 欠測のある項目は $F_j=1$ と置く。これは同時確率の表をその軸で足し上げることと同じ。
- テストレットに入らない項目は §4.2 のまま。項目が入れるテストレットは高々 1 つ、テストレットは 2 項目以上。
- 名義項目（`Nominal`、$K>2$）はテストレットに入れられない（`SpecificationError`）。コピュラは累積確率に当てるので、
  カテゴリの順序が要る。順序のないカテゴリでは、符号化の順で尤度が変わってしまう。

### 40.2 コピュラの族

| クラス | $C(u_1..u_m;\delta)$ | 範囲 | 独立 |
|---|---|---|---|
| `Frank` | $-\frac1\delta\log\Big(1+\frac{\prod_i(e^{-\delta u_i}-1)}{(e^{-\delta}-1)^{m-1}}\Big)$ | $\delta>0$ | $\delta\to0$ |
| `CookJohnson` | $\big(\sum_iu_i^{-\delta}-m+1\big)^{-1/\delta}$ | $\delta>0$ | $\delta\to0$ |
| `BoundaryMixture` | $(1-\delta)\prod_iu_i+\delta\min_iu_i$ | $0\le\delta\le1$ | $\delta=0$ |
| `GumbelHougaard` | $\exp\{-(\sum_i(-\log u_i)^\delta)^{1/\delta}\}$ | $\delta\ge1$ | $\delta=1$ |

- $m\ge3$ の Frank は $\delta>0$ でしかコピュラにならない。$m=2$ でも正の依存に限る（sirt と同じ）。
- `Frank` は `expm1` / `log1p` で計算する。$\delta$ の下限は小さい正の値（既定 $10^{-4}$）にして $0/0$ を避ける。
- `BoundaryMixture`（Braeken, 2011）の同時確率は閉じた式
  $(1-\delta)\prod_jP_j(y_j)+\delta\,\big[\min_jF_j(y_j)-\max_jF_j(y_j-1)\big]_+$ で、$O(m)$。$\min$ / $\max$ は
  滑らかでないので、自動微分は劣勾配になる。Newton が不安定なら、この族だけ $\delta_c$ を黄金分割探索にする
  （実装時に測って決める）。
- 表示用に Kendall の $\tau$ を出す（`CookJohnson` は $\delta/(\delta+2)$、`GumbelHougaard` は $1-1/\delta$、`Frank` は
  Debye 関数。SE はデルタ法）。$m=2$ の連続な周辺での値で、離散データの $\tau$ ではないと docstring に書く。

### 40.3 A の API

```python
spec = Model.uniform(TwoPL(), items=df.columns).with_copula(
    testlets={"passage1": ["q01", "q02", "q03"], "passage2": ["q07", "q08"]},
    copula=Frank(),  # または {"passage1": Frank(), "passage2": BoundaryMixture()}
)
res = fit(spec, df)
res.copulas  # DataFrame: testlet, copula, delta, delta_se, kendall_tau, kendall_tau_se
```
- コピュラのクラスは新しいモジュール `flexpyirt.copulas`（不変の dataclass。`cdf(u, delta)` の純粋関数を持つ）。
- パラメタ表の行: `item = "__latent__"`、`param = "delta_<testlet>"`、`model` はコピュラの名前（`"frank"` など）。
  既存のコードは「`__latent__` 以外の行は項目」として表を分けているので、新しい予約名（`__copula__`）は作らない。
  値・固定・範囲は他の行と同じに編集できる。事前分布は未対応（潜在分布の行と同じ扱い）。
- 多母集団では群ごとに `delta_<testlet>` の行を持つ。群間で等しくするには、パラメタ表でその行に同じ `free_id` を与える
  （`equal_across_groups()` は項目の行だけを扱う）。
- **潜在分布。** どの潜在分布でも使える（`Normal`、`EmpiricalHistogram`、`DavidianCurve`、`NormalMixture`）。
  コピュラが変えるのは対数同時確率の項目の部分 $\ell_{pq}$ だけで、潜在分布の M-step はテストレットを
  $\bar n_{gq}$ を通してしか見ないので、変更はない。`delta_<testlet>` の行はどの潜在分布でも表に入る。
  `EmpiricalHistogram` では、表の `__latent__` の行はこの行だけになる（ヒストグラムの重みは表の行ではない）。
- **パラメタの共有。** `equal_across_items()` にテストレットの項目を含めてよい。`free_id` は、別のテストレットの
  項目どうし、テストレットの項目とテストレットの外の項目、別のテストレットの `delta` の行どうし（共通の依存
  パラメタ）で共有できる。`delta` の行が `free_id` を共有できる相手は `delta` の行だけで、潜在分布のパラメタとの
  共有は `SpecificationError`（項目の行との共有は、`__latent__` の行すべてについて表の検査がすでに拒否する）。
  M-step は §40.5。
- **多次元モデル。** コピュラはベクトル $\boldsymbol\theta$ 全体を与えた条件つきで定義する。
  $F_j(k\mid\boldsymbol\theta)$ は項目の多次元の反応関数の累積確率で、§40.1 は $\theta$ を
  $\boldsymbol\theta$ に置き換えてそのまま成り立つ。
  - `with_factors()`: 制限なし。1 つのテストレットに別の因子の項目が入ってよい。
  - `with_bifactor()` / `with_two_tier()`: **テストレットは 1 つの特殊因子の中に収まっていなければならない。**
    次元縮約（§17.1、§17.2）は、主因子を与えたときの尤度が特殊因子ごとの積になることを使う:
    $L_p(\boldsymbol\theta_g)=\prod_s\sum_tw^{(s)}_t\prod_{j\in s}P_j(y_{pj}\mid\boldsymbol\theta_g,\theta_t)$。
    特殊因子 $s$ と $s'$ の項目を含むテストレットの同時確率
    $P_c(\mathbf y\mid\boldsymbol\theta_g,\theta_s,\theta_{s'})$ は積に分かれないので、縮約が誤りになる。
    このようなテストレットは `SpecificationError`（同じモデルは `with_factors()` で縮約なしに推定できる。
    3 因子まで）。許すのは、テストレットの項目が負荷する特殊因子が全体で高々 1 つの場合。特殊因子を持たない
    項目はテストレットに入ってよい（主因子だけに依存するので、テストレットの確率は
    $(\boldsymbol\theta_g,\theta_s)$ の関数になり、ブロック $s$ の積に入る）。全項目が特殊因子を持たない
    テストレットは、特殊因子を持たない項目のブロックに入る。
- 未対応（`SpecificationError`）: 潜在回帰、項目デザイン、探索的モデル（`with_exploratory_factors()`、§41.3）、
  `MHRM()` と `SOMALA()` による推定（完全データ尤度が局所独立を仮定するため。#420）。`check_mhrm()` はこれを最初に
  検査するので、MH-RM がもともと拒否する 1 次元・双因子・two-tier のモデルでも、メッセージは `BAEM()` を案内する（#421）。
  `FactorCopula`（§40.8）はテストレットのコピュラではなく項目モデルなので、項目モデルの検査が拒否する。

### 40.4 A の E-step と期待度数

テストレットを、セルが同時反応 $\prod_jK_j$ 個の 1 つの擬似項目として扱う。

1. 節点ごとに、累積確率 $F_j(0),\dots,F_j(K_j-1)=1$ の直積格子 $\prod_jK_j$ 上で $C_c$ を評価し、各軸の先頭に 0 の層を
   足して（引数が $F_j(-1)=0$ ならコピュラは 0）、各軸の 1 階差分で
   全セルの確率表 $\pi_{c}(\theta_q)$（`(Q, cells)`）を一度に得る。差分は桁落ちで負になりうるので、小さい正の値で切る。
2. コンパイル時に、テストレット $c$ の観測された部分パターン（欠測を含む）をユニーク化し、0/1 の接続行列
   $\mathbf M_c$（`(U_c, cells)`。欠測の軸は全カテゴリに 1）とパターンから部分パターンへの添字を作る。
   $\log P_c(u\mid\theta_q)=\log(\pi_c(\theta_q)\mathbf M_c^\top)_{u}$ をパターンへギャザーして $\ell_{pq}$ に足す。
3. family 側の `y` では、テストレットの項目の列を欠測（`-1`）にする。family の対数確率と期待度数からその項目が落ち、
   既存の E-step は変わらない（`complete` フラグは立たない）。
4. 期待度数は部分パターンごとの $\bar r_{g,c,u,q}=\sum_pc_ph_{pq}\mathbf 1[u_c(p)=u]$。
5. 双因子・2 層の縮約（§17.1）があるとき、テストレットはそのブロック $b(c)$ の格子の上に置く
   （`CopulaBlock.grid_block`。§40.3）。部分パターンの対数確率をブロックの $(Q_pn)$ 個の節点で評価して
   $\ell^{(b(c))}_{pgt}$ に足し、期待度数にはブロックの事後分布を使う:
   $\bar r_{g,c,u,(g',t)}=\sum_pc_ph^{(b(c))}_{pg't}\mathbf 1[u_c(p)=u]$。縮約のほかの部分は変わらない。
   縮約のない多次元モデルは共通の $(Q, D)$ の格子を使い、1〜4 はそのまま。

セル数に上限を置く（既定 $\prod_jK_j\le4096$。2 値で 12 項目）。`BoundaryMixture` も今は同じ経路で同じ上限
（閉じた式を部分パターンごとに使って上限を外すのは後の段階）。欠測のないテストレットは全セルを部分パターンにする
（$\mathbf M_c=\mathbf I$。形がモデルだけで決まる）。新しい pytree `CopulaBlock`（`CompiledProblem.copulas`、静的な形は
テストレットごと）と `ExpectedCounts.c`。

### 40.5 A の M-step、標準誤差、スコアリング

- **M-step。** テストレットごとに、所属項目の自由パラメタと $\delta_c$ をまとめたベクトルについて
  $\sum_{g,q,u}\bar r_{g,c,u,q}\log P_c(u\mid\theta_q)+\log\pi$ をマスク付き Newton（§4.3 の直線探索、§15.2 の範囲）で
  解く。`CoupledBlock`（§16.1）と同じ形で、所属項目は family の項目ごとの Newton から外す。
- **パラメタを共有するときの M-step。** $Q$ は、テストレットの外の項目ごとの項と、テストレットごとの項
  $Q_c=\sum_{g,q,u}\bar r_{g,c,u,q}\log P_c(u\mid\theta_q)$ の和。`free_id` を共有する 2 つの項は別々に最大化できない。
  コンパイル時に、テストレットの外の項目とテストレット（項目と $\delta$ をまとめて 1 つの頂点）を頂点、共有される
  `free_id` を辺とするグラフを作り、連結成分をとる（§16.1 が項目について行うのと同じ）。項目 1 つだけ、または
  テストレット 1 つだけの成分は、それぞれの Newton のまま。それ以外の成分は `CoupledBlock` になり、成分の自由
  パラメタの和集合について、項の和
  $Q_{\mathcal C}(u)=\sum_{j\in\mathcal C}Q_j(u)+\sum_{c\in\mathcal C}Q_c(u)+\sum_s\log\pi(u_s)$
  をマスク付き Newton で解く（`CoupledBlock.testlets` が成分のテストレットを持つ。事前分布は 1 回だけ数える）。
  共有されるパラメタの勾配と Hessian は、それが現れるすべての項の寄与の和になる。例: 全項目に共通の識別力
  （`equal_across_items(items=None, params=["a"])`）は、全項目と全テストレットを含む 1 つの成分。`delta` の行が同じ
  `free_id` を持つ 2 つのテストレットは、テストレット 2 つの成分。
- **パラメタを共有するときの標準誤差。** `"hessian"`、`"oakes"`（全微分の経路）、`"sandwich"` / `"crossprod"` の
  パターンごとのスコアは、`free_id` ごとに 1 要素を持つ $\eta$ で対数尤度を微分するので、寄与は自動的に足し合わされる。
  成分には依存しない。
- **標準誤差。** `"hessian"` は周辺対数尤度の Hessian。`"oakes"` は全微分の経路（`_information_oakes_total`、§17.1）。
  構造化した交差項（§15.20）は使わない。
- **スコアリング。** EAP は同じ対数同時確率を使う。テストレットの中の反応は独立な情報ではないので、
  SE は局所独立のモデルより大きくなる。MAP / ML / WLE / PV / EAPsum は項目ごとの計算を使うので未対応（エラー）。
- **識別性。** $\delta_c$ は、$\theta$ で説明されないテストレット内の連関から決まる。全項目が 1 つのテストレットに入る
  モデルは `IdentificationError`（依存と潜在分散を分けられない）。双因子・2 層モデルでは、同じ項目にかかる
  特殊因子とコピュラが、同じ残差の連関を 2 通りに説明する。モデルは関数形の違いだけで識別され、特殊因子の項目の
  大半を含むテストレットの $\delta_c$ はほとんど決まらない（3 項目の特殊因子とそのうち 2 項目のテストレット、
  $N=500$ の試行では、$\delta_c$ の SE が推定値の約 40 倍になった）。エラーにはしない（SE に表れる）。コピュラは
  特殊因子を超える依存（長い課題文の中の 1 組など）に使うか、特殊因子のほうを外す。
- **検定。** 独立（`with_copula` なし）との尤度比検定は、$\delta$ が境界にあるので帰無分布が $\chi^2_1$ ではない
  （1 テストレットなら $\tfrac12\chi^2_0+\tfrac12\chi^2_1$）。`compare_fits()` は、隣り合うモデルでテストレットの数が違うときに警告を出す（Self & Liang, 1987）。

### 40.6 A の下流の機能

テストレットは、$\theta$ を与えて他の項目や他のテストレットと独立な 1 つの擬似項目として扱う。対応済みの機能
（1 次元モデル。潜在分布は、テストレットなしでその機能が対応しているものすべて。多次元はこの節の最後）:

- **スコア。** EAP と PV は対数同時確率を使う。MAP / ML / WLE は、パターンの対数尤度にテストレットの部分パターンの
  $\log P_c(u\mid\theta)$ を足す。ML の「全部最低 / 全部最高」の判定はテストレットの項目も含めた反応で行う。
- **情報量。** テストレットの情報量は、同時反応を 1 つのカテゴリ観測とみた Fisher 情報量
  $I_c(\theta)=\sum_{\mathbf y}\pi_{c\mathbf y}(\theta)\,(\partial\log\pi_{c\mathbf y}/\partial\theta)^2$。
  `test_information()` と `reliability()` は、テストレットの項目の情報量の和をこれに置き換える。WLE（Warm, 1989）の
  $I(\theta)$ は、欠測の項目を足し上げた表の情報量を使う。テストレットの中の項目の `item_information()` は、その項目の
  反応だけの情報量 $I_j(\theta)=\sum_kP_{jk}(\partial\log P_{jk}/\partial\theta)^2$。コピュラは周辺 $P_{jk}(\theta)$
  を変えず、1 項目の周辺コピュラはその周辺そのものなので、これは同じテストレットの他の項目を含まないフォームでの
  その項目の情報量になる。テストレットの項目の情報量は足し合わない（一般に $I_c\ne\sum_{j\in c}I_j$）ので、
  `item_information()` の列の和は `test_information()` にならない（局所独立のときだけ一致する）。
  `information_matrix(item=j)` は同じ値の $1\times1$ 行列。`item` を省いた `information_matrix()` はテストレットを
  入れたテスト情報量（`test_information()` の行列）。`BoundaryMixture` では、テストレットの項目の累積確率の 2 つが
  等しくなる $\theta$（$\min$ / $\max$ の折れ目。左右の微分が違う）で $I_c$ が定義されない。自動微分はそこで劣勾配の 1 つを返す。
- **合計得点。** Lord–Wingersky の再帰は、テストレットをその合計得点の分布
  $P(\sum_{j\in c}Y_j=s\mid\theta)$ を持つ擬似項目に置き換えて走らせる（`summed_score_table()`、`"EAPsum"`）。
- **シミュレーションとブートストラップ。** `simulate_responses()` は推定結果からなら使える: テストレットの同時反応を
  セル確率表から 1 回引く（最初の項目の一様乱数の逆変換）。`Model` と項目バンクからのときは、依存パラメタを
  `dependence=`（テストレット名から $\delta_c$。全群で同じ値。モデルにテストレットがあるときだけ必須で、族の範囲内）で
  与える。同じ値の推定結果からと同じ乱数になる。ブートストラップは反復を 1 つずつ推定する（部分パターンの表が反復ごとに違うので
  まとめて推定できない）。
- **適合度。** S-X2: テストレットの項目 $j$ の期待比率は、項目の反応とテストレットの合計得点 $T_c$ の同時分布を、
  テストレットを除いた再帰 $L_{-c}$ と畳み込む:
  $E_j[s,k]\propto\sum_qw_q\sum_tP(Y_j=k,T_c=t\mid\theta_q)L_{-c}(s-t\mid\theta_q)$。自由度では、依存パラメタを
  そのテストレットの項目にだけ数える。項目の infit / outfit は項目の周辺だけを使うのでそのまま。受験者適合度の $l_z$ と
  $l_z^*$ は、テストレットを 1 つのカテゴリ観測（答えた項目の同時反応）として平均・分散・共分散・情報量に入れる。
  受験者の infit / outfit の $z$ 値はテストレット内の依存を無視した近似。
- **M2。** 同じテストレットの 2 項目の積の期待値と、周辺の共分散行列 $\Xi_2$ のうち積に同じテストレットの項目が
  2 つ以上入る要素を、セル確率表のモーメント $E[\prod_jY_j^{p_j}\mid\theta]$ で計算し直す。
- **局所依存。** LD $X^2$ / $G^2$ の期待表は、同じテストレットのペアではセル確率表の 2 元周辺。コピュラが吸収しきれ
  なかった依存を見る診断になる。Q3 は EAP の残差の相関のまま。
- **等化と分類。** フォームがテストレット（項目の位置、コピュラ、$\delta$）を持ち、得点分布は独立なブロックの再帰で
  計算する（`score_distribution()`、`scale_table()`、`irt_equate()`、`classification_accuracy()`）。フォームに
  テストレットの一部の項目だけが入るときは、同じ族・同じ $\delta$ の周辺コピュラになる。Rudner の方法はテストレットの
  情報量を使う。等化得点の標準誤差（`se=True`、§35）は、依存パラメタも項目パラメタと一緒にデルタ法に入れる:
  フォームを推定結果の自由パラメタの関数とし、フォームの群の $\delta_c$ を `free_id` で `eta` から読む（フォームに
  2 項目以上入らないテストレットは落ちるので、その $\delta_c$ の微分は 0）。IRT 真値等化は周辺だけを使うので
  $\delta_c$ での微分は 0。観測得点等化は得点分布を通して $\delta_c$ に依存する。
- **JSI。** 項目 $j$ を除くのはその反応を欠測にすること（§16.17）で、テストレットの項目ならセル確率表のその軸を
  周辺化する: テストレットは同じ族・同じ $\delta_c$ の $c\setminus\{j\}$ になる（§40.2 の 4 つの族はどれも、引数の
  1 つを 1 にすると $m-1$ 次元の同じ族になる）。コンパイル済みの問題では、接続行列 $\mathbf M_c$ のその項目の軸を
  全カテゴリにする（形を変えないので、どの項目を除くときも 1 回のコンパイルで済む）。$c\setminus\{j\}$ に 1 項目しか
  残らないときは $\delta_c$ が尤度に入らなくなるので、推定値に固定する（Newton の対象から外す）。JSI はコピュラで
  説明しきれない依存を示す（LD $X^2$ と同じ）。
- **検定と SE。** プロファイル尤度区間、Lagrange 乗数検定、DIF の尤度比検定は汎用の経路でそのまま動く。
  `se="sandwich"` / `"crossprod"` は、パターンごとのスコアにテストレットの部分パターンの項を入れる。ウェイトや
  クラスタつきのサンドイッチは、行をコンパイル済みのパターンに対応づけて中央の行列を作る（部分パターンの表を保つため。
  `_core.take_patterns`）。
- **JSON。** スキーマ 15 のモデルのキー `copulas`（`name`、`items`、`family`）で保存する。
- `link()` と共通項目の点検は周辺のパラメタだけを使うので、そのまま使える。モデルに基づく平行分析のシミュレーションは
  セル確率表から引く。

- **拒否するもの（決定、2026-12-28、#421）。** 次の 2 つは黙って誤った結果や欠けた結果を返していたので、テストレットの
  あるモデルでは `SpecificationError` にする。
  - `project()`（§32）。射影モデルはテストレットを持たないので、`loglik` から依存が抜けていた。`"MML"` は項目の期待度数を
    読むが、テストレットの項目では 0 なので（度数は `ExpectedCounts.c` にある）、その項目は当てはめられていなかった。
  - `dif_effect_sizes(data=)`（§16.22）。RMSD が同じ度数を読むので、テストレットの項目では NaN だった。`data` を渡さない
    ときは周辺だけを使うので、そのまま使える。

この節でほかにエラーを出すものはない。§40.3 の組み合わせはまだエラー。

**テストレットのある多次元モデル**（`with_factors`、`with_bifactor`、`with_two_tier`。§40.3）。対応済み:

- 推定、`"hessian"` / `"oakes"` の SE（`with_factors()` では `"sandwich"` / `"crossprod"` も。縮約モデルは
  テストレットがなくてもこの 2 つを持たない）、`FitResult.copulas`、JSON、
  `compare_fits()`、再推定で動くもの（ブートストラップ、プロファイル尤度区間、Lagrange 乗数検定、DIF の尤度比検定）。
- **スコア。** EAP と事後 SD は対数同時確率を使う（縮約モデルでは §17.1 のブロックの事後分布）。`with_factors()` の
  モデルでは、MAP / ML / WLE がパターンの対数尤度に $\sum_c\log P_c(u\mid\boldsymbol\theta)$ を足し、WLE は
  $\mathbf I(\boldsymbol\theta)$ にテストレットの情報行列
  $\mathbf I_c(\boldsymbol\theta)=\sum_{\mathbf y}\pi_{c\mathbf y}\nabla\log\pi_{c\mathbf y}\nabla\log\pi_{c\mathbf y}^\top$
  （答えた項目の表）を足す。PV は格子の上で同じ対数事後を使う。双因子・2 層モデルは、テストレットなしのときと同じく
  EAP だけ。
- **情報量。** `test_information(direction=)` は
  $\mathbf I(\boldsymbol\theta)=\sum_{j\notin\text{テストレット}}\mathbf I_j+\sum_c\mathbf I_c$ を使う。
- 推定結果からの**シミュレーション**（各受験者の $\boldsymbol\theta$ でのセル確率表）。

テストレットのある多次元モデルで `SpecificationError` を出すもの（テストレットの項を 1 因子でしか書いておらず、
照合もしていない）: S-X2（`item_fit()`）、`m2()`、`local_dependence()`。（受験者適合度、合計得点表と `"EAPsum"`、
信頼性、等化と分類は、テストレットがなくても 1 次元だけの機能。）

### 40.7 A の段階

1. コピュラの純粋関数とセル確率表（単体テスト、R の `copula::pCopula` と照合）。
2. コンパイル（`CopulaBlock`）と対数尤度。固定したパラメタで総当たりの計算と比べる。
3. M-step と EM（単一群、1 因子、`Normal`、`Frank` / `CookJohnson` / `BoundaryMixture`、2 値）。
4. SE、スコアリング、`FitResult.copulas`。
5. sirt との照合（V71）。
6. 多値項目、`GumbelHougaard`、多母集団、JSON（`schema_version` を上げる）、シミュレーション（済み。§40.9）。
7. EAP 以外のスコア、合計得点表、テスト情報量と信頼性、ブートストラップ（済み。§40.9）。
8. 適合度（S-X2、受験者適合度、M2、局所依存）、得点分布を使う等化と分類、プロファイル尤度区間、Lagrange 乗数検定、
   頑健 SE（済み。§40.9）。
9. 項目情報量、JSI、等化得点の標準誤差、`Model` からのシミュレーション（済み。§40.9、V82）。
10. `Normal` 以外の潜在分布、項目やテストレットをまたぐパラメタの共有、多次元モデル（`with_factors`、
    `with_bifactor`、`with_two_tier`）（済み。§40.9、V83）。
11. 残り: 境界混合の閉じた式による大きいテストレット、$\delta$ への事前分布、潜在回帰、項目デザイン、
    多次元モデルでの S-X2・M2・局所依存。

### 40.8 B. 因子コピュラ

**モデル**（Nikoloulopoulos & Joe, 2015）。$V\sim U(0,1)$ を潜在変数、$a_{jk}$ を項目 $j$ の周辺の累積確率
（$0<a_{j0}<\dots<a_{j,K-2}<1$）、$C_j(\cdot,\cdot;\delta_j)$ を 2 変量のコピュラとして
$$P(Y_j\le k\mid V=v)=C_{j|V}(a_{jk}\mid v;\delta_j)=\frac{\partial C_j(a_{jk},v;\delta_j)}{\partial v},$$
項目は $V$ を与えて独立。flexpyirt では $\theta\sim N(0,1)$、$v=\Phi(\theta)$ とし、既存の求積格子を使う。
- **クラス。** `flexpyirt.factor_copula` の `FactorCopula(n_categories, link=...)` と `FactorCopulaKernel`。パラメタは
  `delta`（依存パラメタ。カーネルの契約では傾きの位置）と正規尺度の閾値 `tau1 < ... < tau{K-1}`
  （$\tau_k=\Phi^{-1}(a_{k-1})$）。`log_prob` は条件付き分布の差分。E-step・M-step・SE・EAP・JSON は §6、§20 の契約
  どおり変更なしで動く。
- **リンク（`link`）。** `"normal"`（2 変量正規、$\delta=\rho\in(-1,1)$）、`"frank"`（$0<\delta\le50$）、`"gumbel"` と
  `"survival_gumbel"`（$1\le\delta\le50$）。2 変量正規は $\Phi\big((\tau_k-\rho\theta)/\sqrt{1-\rho^2}\big)$ で、正規
  オージャイブの GRM と同じ（単体テストで確かめる）。Gumbel は上側（高いカテゴリと高い $\theta$）、生存 Gumbel は下側の
  裾に依存が集まる。`"t"`（2 変量 $t_\nu$、$\delta=\rho\in(-1,1)$、$\nu$ は利用者が `nu` で固定）は下に書く。BB 族は後。
- **数値計算。** 下側 $\log C_{1|2}$ と上側 $\log(1-C_{1|2})$ を両方返し、中間のカテゴリは小さい方の裾の差で計算する。
  Frank は分母を同符号の 3 項の和に書き直して桁落ちを避ける（$D=e_1e^{-\delta}+e_1g_v+g_ue_v$、
  $e_x=e^{-\delta x}-1$、$g_x=e^{-\delta x}-e^{-\delta}$）。Gumbel は対数で $-y\,\mathrm{expm1}(t/\delta)-(1-1/\delta)t$（$t=\log(1+(x/y)^\delta)$、$x=-\log u$、$y=-\log v$）と
  計算する（非正の 2 項の和。教科書の式は $10^{-10}$ 未満の確率を失う）。上側は補数。閾値の順序が正しくても
  極端な節点で隣り合う裾が同じ値に丸まることがあるので、差に下限を置く。順序が崩れた閾値は NaN（直線探索が退ける）。
- **識別性。** `"normal"` 以外は正の依存のみ（Frank も $\delta>0$ に限った。分母の書き直しが $\delta>0$ を使う）。逆転項目は
  先に反転する。`"normal"` は $\theta\to-\theta$ で $\rho\to-\rho$ になるので、傾きと同じく項目-残余相関から初期値を取り、
  符号は固定しない。
- **周辺の意味。** $a_{jk}$ は母集団でのカテゴリの累積比率そのもの（$\int_0^1C_{1|2}(a\mid v)\,dv=a$。単体テストで確かめる）。
  FactorCopula の `mle1factor()` は $a_{jk}$ を標本比率（`cuts()`）で固定して $\delta$ だけを `nlm()` で最尤推定する
  2 段階推定（実物で確認済み）。flexpyirt の既定は同時最尤で、初期値は標本比率。パラメタ表で `tau` の行を固定すれば
  2 段階推定になる。
- **置き場所。** 本体のモジュール（`flexpyirt.factor_copula`）だが、公開の拡張の契約（§20）だけで書き、
  `register_item_model` で登録する。`BUILTIN_ITEM_MODELS` には入れず、コアも変えない。利用者向けの文書には
  載せている（ガイド、API リファレンス、理論、機能一覧、精度のページ。API.md §6.4）。トップレベル（`flexpyirt.`）からは
  再公開していない。再公開するかは未決（オーナーが決める）。
- **2 因子（#216 の段階 3）。** Krupskii & Joe（2013）。$V_1,V_2\sim U(0,1)$ は独立で、項目は $(V_1,V_2)$ を与えて独立。
  $$P(Y_j\le k\mid v_1,v_2)=C_{j|2;1}\big(C_{j|1}(a_{jk}\mid v_1;\delta_{j1})\mid v_2;\delta_{j2}\big),$$
  1 つ目のコピュラの条件付き分布の値に 2 つ目のコピュラの条件付き分布を重ねる。$V_1$ はすべての項目が最初に結ばれる
  因子、$V_2$ は 2 段目で、役割は入れ替えられない。したがって正規以外のリンクには回転の不定性がない（正規の $\rho$ の
  符号だけは 1 因子と同じ）。決めたこと:
  (1) カーネルの `n_factors` は 1 か 2。契約の入口は `FactorCopulaKernel.with_factors(2)` なので、モデルは
  `Model.with_factors({"f1": items, "f2": items}, correlated=False)` で作る。コアの積の求積格子と独立な $N(0,1)$ の因子が
  そのまま $V_m=\Phi(\theta_m)$ になる。傾きは `a1`、`a2`（コアの多次元のレイアウトが要求する名前。`param_names = (a1, a2, tau1, ...)`。依存パラメタ $\delta_1,\delta_2$ のこと）。
  コアの変更は 1 つだけ: カーネルの任意のメンバー `rotational_indeterminacy`（既定 `True`、ここでは `False`）。`fit()` の回転の識別性の検査
  （§15.31。自由な傾きのパターンが同じ 2 因子を退ける）は線形の負荷行列を前提にしているためで、全項目が `False` を宣言したモデルはこの検査を
  飛ばす。尺度と位置の検査は残る。
  (2) 1 項目の 2 因子に同じ `link` を使う。契約は全部の傾きに同じ上下限を適用し、族ごとに依存パラメタの範囲が違う。
  FactorCopula は因子ごとにコピュラ（`copF1`、`copF2`）を変えられるが、それは扱わない（将来の選択肢: 契約に傾きごとの上下限を足す）。
  (3) すべての項目が両方の因子に載る。`with_factors` は載らない因子の傾きを 0 に固定する。これは*正規*リンクでは独立を
  意味するが、他のリンクでは範囲の外になる。
  (4) `log_prob` は 1 段目を $(Q,K-1)$ で計算し、その結果（下側と上側）を対数のまま 2 段目に渡す。2 段目の引数は閾値の
  格子ではなく要素ごとの組なので、各リンクの条件付き分布は $(\log u,\log\bar u,\log v,\log\bar v)$ と正規分位点
  $z_u=\Phi^{-1}(u)$ の要素ごとの関数として書く。$z_u$ は 1 段目では閾値そのもので厳密、2 段目では小さい方の裾から計算する。
  2 変量正規は順序プロビット $\tau_k=\rho_1\theta_1+\sqrt{1-\rho_1^2}\big(\rho_2\theta_2+\sqrt{1-\rho_2^2}\,\varepsilon\big)$ になる
  （単体テスト）。FactorCopula の `mle2factor()` は同じ尤度（`dfcopula_f2`: $V_1$ が内側、両因子に同じ節点）で、V96 の参照になる。
- **$t_\nu$ リンク（#216 の段階 3）。** $x=t_\nu^{-1}(v)$、$y=t_\nu^{-1}(u)$、$\rho\in(-1,1)$ に対して
  $$C_{1|2}(u\mid v;\rho)=T_{\nu+1}\!\left(\frac{y-\rho x}{\sqrt{(\nu+x^2)(1-\rho^2)/(\nu+1)}}\right)$$
  （Joe, 2014, §4.12。FactorCopula の `pcond.t<nu>` と同じ）。決めたこと: (1) $\nu>0$ は項目モデルの固定の属性（`nu`、
  既定 5）で、推定しない。FactorCopula も $\nu=1,\dots,9$ だけで、$\nu$ は識別されにくい。$\nu\to\infty$ が正規リンク。
  (2) JAX には $t$ の分位関数がない。$t_\nu^{-1}(\Phi(z))$ は SciPy の `stdtrit` を `jax.pure_callback`（CPU、要素ごと、
  小さい方の裾から計算して精度を落とさない）で呼び、`jax.custom_jvp` で厳密な導関数 $\phi(z)/f_\nu(y)$ を与える。
  2 階微分（Hessian の SE、Oakes）もこれで動く。(3) $t_{\nu+1}$ の分布関数は `jax.scipy.special.betainc` の不完全ベータ
  関数で、これにも `custom_jvp`（$d\log T/dz=f/T$）を付ける。`betainc` の自動微分は $z=0$ で導関数が無限大、連鎖律の因子が 0 で
  NaN になる。確率の両側（$\log T(z)$ と $\log T(-z)$）は小さい方の裾から計算する。(4) $\rho$ の上下限と符号の扱いは
  正規リンクと同じ。$t_\nu$ コピュラは両側の裾に依存があり、2 つの Gumbel リンクはそれを片側ずつに分ける。
- **2 因子の初期値（#425）。** $r$ を項目-残余相関（$\pm0.9$ で切る）として、2 段とも、正規と $t$ のリンクは $\rho=r/\sqrt2$ から、
  そのほかのリンクは同じ Kendall の $\tau=(2/\pi)\arcsin\rho$（最大 0.44）に当たる値から始める。Gumbel 系は $\delta=1/(1-\tau)$、Frank は Debye 関数の式の根。
  根拠は §15.31 の $1/\sqrt n$ と同じで、因子が説明する分散を $r^2$ とみなして等分する。
  この規則は、項目モデルの任意のメソッド `factor_slope_start(item, rest, n_loaded)` でコアに渡る。このメソッドのないモデルは §15.31 の
  ロジスティックの規則のままなので、ほかのモデルは変わらない。以前はロジスティックの傾きを使っていたが、尺度が合わない。$r<0.64$ では
  Gumbel 系の下限の 1 を下回って範囲の中央（25.5、$\tau=0.96$）に置き換わり、正規と $t$ のリンクでは $r>0.64$ で 1 を超えて範囲の中央の 0（独立。
  全項目がそうなるモデルは `fit()` が拒否していた）に置き換わっていた。FactorCopula は全項目を独立に近い定数から始める（`initPar()`: Gumbel は 1.1、
  正規と $t$ は 0.1、Frank は 1）。Gumbel と生存 Gumbel のリンクで作った 12 個のシミュレーションデータ（6 項目、4 カテゴリ、$N=600$、EM は最大 600 回）では、新しい初期値から
  達した対数尤度は、以前の初期値からのものより 9 個で 1 を超えて高く（最大 28）、1 個で 1 を超えて低かった（2.0）。 全項目で同じ値の初期値は階数 1 の負荷行列に近く、正規リンクではそれが EM の停留点になる。ここでの
  値は項目ごとに違う。尤度に極大が複数あることと、2 つの因子の役割は、この規則では扱わない。
- **未対応。** 1 項目の 2 因子で族を変えること、$\nu$ の推定、3 因子以上、`link()`（組み込みの項目モデルだけを
  受け付ける。§20）、多母集団での照合、情報関数などの下流の機能の照合（契約どおりには動くが、このモデルでは
  確かめていない）。
- **警告。** `delta` は傾きの位置にあるので、傾きが 20 を超えたときの Heywood 警告は Frank の `delta` が 20 を超えた
  とき（Kendall の $\tau\approx0.82$）にも出る。Frank や Gumbel で逆転項目を推定すると `delta` が下限に張り付き、
  一般的な境界の警告が出る。クラスの docstring に、そういう項目は反転するよう書いてある。
### 40.9 照合（V71、V72、V82）

- **V71（A）。** (a) コピュラの値: R の `copula::pCopula`（Frank、Clayton、2〜4 次元）。(b) sirt の推定値・sirt の格子
  （`theta.k` と正規化した正規密度の重み）での受験者ごとの尤度: `IRT.likelihood(rasch.copula2(...))`。
  `copula.type = "bound.mixt" / "cook.johnson" / "frank"`、Rasch と `est.a` で傾きを推定した場合。sirt は負の差分を
  $10^{-14}$ で切る。(c) 推定から通し: sirt は数値微分の Newton と緩い収束基準（`glob.conv = 1e-4`）なので、
  flexpyirt の対数尤度が sirt 以上であることと、推定値の緩い一致を見る。許容誤差は測ってから決めて VALIDATION に書く。
  (d) 単体テスト: 確率表の和が 1、周辺の一致、$\delta$ が下限のとき独立モデルと一致、SE と中心差分 Hessian、
  パラメタ回復のシミュレーション。多値項目は R に参照がないので、(a) と総当たりで確かめる。
- **V72（B）。** FactorCopula（CRAN 0.9.3）の `mle1factor()`: 2 変量正規・Frank・Gumbel・生存 Gumbel（`"bvn"`、`"frk"`、
  `"gum"`、`"rgum"`）、$K=2$ と $K=4$。閾値を標本比率に固定して $\delta_j$ と対数尤度を比べる。`mle1factor()` は求積の
  節点と重みを引数 `gl` で受け取るので、flexpyirt の既定の格子を一様尺度に移して渡す（節点 $\Phi(\theta_q)$、重みは
  正規化した $\phi(\theta_q)$）。両者は同じ和を計算し、求積誤差は比較に入らない。
- **V96（B、#216 の段階 3）。** FactorCopula 0.9.3 の `mle1factor()`（`"bvt1"`、`"bvt3"`、`"bvt5"`、`"bvt9"` で $\nu=1,3,5,9$ の
  $t_\nu$）と、全項目の 2 因子に同じコピュラを当てた `mle2factor()`（`"bvn"`、`"bvt3"`、`"frk"`、`"gum"`、`"rgum"`）。
  `gl` は flexpyirt の既定の格子（1 因子は $[-6,6]$ に 61 点、2 因子は 31 点）で、2 因子に同じ節点を使うので求積誤差は入らない。
  参照の JSON は `tests/reference/factorcopula/` に置く（mirt を使わないので `meta` に `mirt_version` がなく、
  `test_reference_meta.py` の mirt 参照の検査は対象外）。`validation/r/v96_factor_copula_two_factors_reference.R` が R 4.5.2 で作った
  （この段階を開発した機械には gfortran がなく、GitHub 版の mirt をビルドできなかった）。
- **V96 の結果（2026-12-10）。** $N=800$、6 項目、すべての負荷が正の 2 因子の正規モデルから作ったデータ。1 因子の $t_\nu$: 対数尤度は
  FactorCopula と $4\times10^{-8}$ 以内、$\delta$ は $6\times10^{-6}$ 以内（flexpyirt 自前の初期値から 41〜62 回、FactorCopula の値から 11〜18 回の
  EM）。2 因子: このサイズのデータでは 2 因子の尤度は複数の極大と境界解を持つ（第 2 因子が弱い、2 段は入れ替えられない。
  FactorCopula の最適解には相関がちょうど 1 のものや 0 未満の Frank の $\delta$ があり、flexpyirt の範囲の外）。既定の初期値からの
  EM は、最初の試行で FactorCopula より対数尤度が 23 低いところに着いた。そこでテストは FactorCopula の推定値から始め、同じ尤度と
  同じ停留点を要求する: 対数尤度は FactorCopula より下に $10^{-6}$・上に $10^{-5}$ 以内（正規・Frank・Gumbel・$t_3$ は $3\times10^{-8}$〜
  $1.4\times10^{-7}$、$\delta=1$ に向けて尤度が平らな生存 Gumbel は $2\times10^{-3}$）、$\delta$ は $10^{-3}$ 以内（生存 Gumbel は
  $2\times10^{-2}$）。1 ケースは除いた: $K=2$ の $t_3$ の最適解は相関がちょうど 1 で、上限 0.999 に切られる（対数尤度が 0.075 低い）。
  最初の試行で、正規リンクの 2 段の計算では 1 段目の正規分位点をそのまま 2 段目に渡す必要があることも分かった（$10^{-308}$ 未満の
  確率は分位点に戻せない）。直して単体テストで確かめた。費用: $N=800$、31×31 の格子で 2 因子の EM は 1 回約 0.4 秒。$t_3$ は
  1100 回（85 秒）かかる。
- **段階 1 の結果（2026-12-01）。** `flexpyirt.copulas`（`Frank`、`CookJohnson`、`BoundaryMixture`）と
  `_copula.cell_probabilities`。(b) を固定パラメタで先に行った: 2 値 9 項目（テストレット 3・2・3 項目と単独の 1 項目）の
  全 $2^9$ パターンの尤度を `rasch.copula2(mmliter = 1, est.b = est.a = est.delta = 0)` の `IRT.likelihood()` と比べ、
  3 族とも絶対差 $5\times10^{-15}$ 以下（`tests/reference/v71_copula.json`、許容誤差は相対 $10^{-10}$ と絶対 $10^{-14}$）。
  sirt は 1 反復の最後に困難度を定数だけずらすが、保存される尤度はずらす前（渡した `b.init`）のもの。返ってきた
  `m$item$b` で計算すると 0.1 ずれる。(a) の `copula::pCopula` は未実施: R の `copula` は `gsl` パッケージ経由で
  システムの GSL を要し、開発機にない。代わりに、Frank と Cook–Johnson の値を 60 桁の `decimal` で計算した定義式と
  比べた（$\delta$ は下限から上限まで、相対 $10^{-11}$）。
- **段階 2〜4 の結果（2026-12-01）。** `Model.with_copula()`、`CopulaBlock`、対数尤度・E-step・テストレットごとの同時
  Newton、Oakes / Hessian の SE、EAP、`FitResult.copulas`（単一群・1 因子・`Normal`）。`tests/test_copula_fit.py`
  （2 値 8 項目、テストレット 3 項目と 2 項目、$N=1500$、8% の MCAR あり・なし）: 対数尤度は行ごとの直接計算と相対
  $10^{-11}$、$Q$ の勾配は周辺対数尤度の勾配と $10^{-8}$（Fisher の恒等式）、EM は単調、Oakes と Hessian の SE は相対
  $10^{-6}$、勾配の中心差分から作った SE と $10^{-4}$ で一致。3 族とも真の $\delta$ を 3.5 SE 以内で回復し、$\delta$ を
  下限に固定すると独立モデルに一致する（対数尤度 0.05 以内）。`BoundaryMixture` も Newton のままで収束した
  （$\delta$ の黄金分割探索は要らなかった）。
- **段階 5 の結果（V71 (c)、2026-12-01）。** 2 値 8 項目、$N=2000$、テストレット 3 項目と 2 項目のシミュレーション。sirt は
  `rasch.copula2(theta.k = seq(-6, 6, len = 61), glob.conv = conv1 = dev.crit = 1e-9, numdiff.parm = 1e-5)`、3 族 ×
  （$a=1$ に固定、項目ごとの傾き）の 6 ケース。flexpyirt は `BAEM(tol=1e-10)`。対数尤度の差は $8\times10^{-12}$ 以下、
  $a$・$d=-ab$・$\delta$ の差は $6\times10^{-9}$ 以下（許容誤差は対数尤度 $10^{-8}$、推定値 $10^{-6}$）。収束基準を
  締めれば sirt の数値微分の Newton も同じ点に着くので、当初想定した「緩い一致」は要らなかった。
- **段階 6 の結果（2026-12-01）。** (1) `GumbelHougaard`: 値は 60 桁の `decimal` の定義式と相対 $10^{-11}$、$\delta=1$ で
  独立と一致。sirt に対応するものがないので、推定は直接計算とパラメタ回復で確かめる。(2) 多値項目と、異なる family の
  項目が混ざるテストレット（GRM $K=3$ と $K=4$、2PL。24 セル。6% の MCAR）: 対数尤度は行ごとの直接計算と相対
  $10^{-11}$、Fisher の恒等式 $10^{-8}$、$\delta$ を 3.5 SE 以内で回復。(3) 多母集団: `CopulaBlock` は群ごとの $\delta$ と
  項目パラメタを持ち、群ブロック化した E-step（§26）ではなく平坦な多群の経路を使う。何も共有しない 2 群のフィットは、
  群ごとの単独フィットと対数尤度が相対 $10^{-11}$、$\delta$ が $10^{-5}$ で一致する。項目を群間で等しくしたモデルは
  潜在平均・分散と群ごとの $\delta$ を回復し、$\delta$ を `free_id` で共有するとパラメタが 1 つ減る。(4) JSON はスキーマ 15。
  (5) シミュレーションしたデータに推定し直すと $\delta$ と傾きを 3.5〜4 SE 以内で回復し、周辺の比率はモデルの値と 0.03
  以内で一致する。R に参照があるのは 2 値・単一群（V71）だけで、(1)〜(3) は自前の計算との比較である。
- **段階 7 の結果（2026-12-01）。** `tests/test_copula_scores.py`（2 値 8 項目、Frank、8% の MCAR）。全 $2^8$ パターンを
  列挙した直接計算と比べる: テスト情報量は全パターンの Fisher 情報量と相対 $10^{-6}$（数値微分の精度）、合計得点表の
  確率・EAP・SD は相対 $10^{-9}$ 以下、`"EAPsum"` は表と一致。MAP と ML は行ごとの対数尤度を `scipy` で 1 次元最適化した
  値と $10^{-5}$、$10^{-4}$、MAP の SE は数値 2 階微分と相対 $10^{-4}$、WLE は $\log L+\tfrac12\log I$（$I$ は観測した
  項目の全パターンの Fisher 情報量）の最大と $2\times10^{-4}$ で一致。PV の平均と SD は EAP とその SE に一致する
  （4000 回、0.06 と 8%）。ブートストラップ 40 回は 2 種類とも全反復が収束し、$\delta$ のブートストラップ SE は Oakes の
  SE の 0.6〜1.6 倍。これらも R の参照はなく、自前の列挙との比較である。
- **段階 8 の結果（2026-12-01）。** いずれも全 $2^8$ パターンの列挙、または独立な計算と比べる
  （`tests/test_copula_scores.py`）。S-X2 は列挙から作った期待比率での統計量と相対 $10^{-8}$。M2 は周辺の平均と共分散
  行列が列挙と $10^{-12}$、統計量は列挙の値から組み立てたものと相対 $10^{-8}$（局所独立の $\Xi_2$ は $10^{-3}$ 以上
  ずれる）。LD $X^2$ は列挙からの期待表と相対 $10^{-8}$。$l_z$ は答えた項目の全パターンの列挙と相対 $10^{-7}$、$l_z^*$
  は $10^{-5}$。得点分布（全項目と、テストレットの一部だけを含む部分フォーム）は列挙と相対 $10^{-10}$、同じフォーム
  同士の等化は恒等写像（$10^{-6}$）、Lee の分類の正確さは列挙と相対 $10^{-9}$。プロファイル尤度区間の端点は、推定し直した
  尤度比が $\chi^2_{1,0.95}$ と $5\times10^{-3}$ で一致。Lagrange 乗数検定は制約下の推定値でのスコアと情報量から直接
  計算した値と相対 $10^{-4}$。パターンごとのスコアの和は勾配と一致し、クロス積は 1 行ずつの問題のスコアの外積の和と
  相対 $10^{-8}$。DIF の尤度比は手で推定し直した値と一致する。ウェイトつき・クラスタつきのサンドイッチ SE は、
  単位ウェイト（と全員 2 のウェイト）で通常のサンドイッチに、1 行 1 クラスタで $\sqrt{N/(N-1)}$ 倍に一致する（相対 $10^{-6}$）。
- **段階 9 の結果（V83、2026-12-02、#216）。** `with_copula()` の組み合わせ（§40.3）。
  (1) **R（V83）。** これらのモデルを推定できる R パッケージはないので、参照値は §40.1 の定義を R で独立に実装したもの
  （`validation/r/v83_copula_combinations_reference.R`）: カテゴリ確率は全パラメタを固定したオブジェクトの
  `mirt::probtrace()`、Frank コピュラ・長方形の頂点についての包除和・直積格子全体の和（重みは正規化した多変量正規密度）は
  スクリプトに書いた。全反応パターンと欠測のある 40 パターンの対数尤度: 相関のある 2 因子（$15^2$ 節点。因子の中の
  テストレットと 2 因子にまたがるテストレット）、双因子（$11^3$ 節点。特殊因子の中、特殊因子の項目と特殊因子を持たない
  項目、特殊因子を持たない項目どうしのテストレット）、2 層（$7^4$ 節点）。どれも 3 カテゴリの段階反応項目がテストレットに
  入る。flexpyirt（後の 2 つは次元縮約を使う）は相対 $5\times10^{-15}$ で一致（許容誤差 $10^{-10}$）。R 側では、欠測のない
  パターンの確率の和が $10^{-15}$ 以内で 1。
  (2) **自前の計算との比較**（`tests/test_copula_combinations.py`・`tests/test_copula_combinations_factors.py`・`tests/test_copula_combinations_bifactor.py`）。直接計算（`tests/_copula_direct.py`）は、Frank の式と
  包除和を NumPy で 1 行ずつ、`flexpyirt._copula` を使わず、格子全体で評価する。潜在分布（2 値 8 項目、3 項目と 2 項目の
  テストレット、$N=1500$、2 成分の特性値、6% の MCAR。`EmpiricalHistogram`、`DavidianCurve(2)`、`NormalMixture(2)`）:
  対数尤度は初期値で相対 $10^{-11}$、推定値で $10^{-10}$ で一致、Fisher の恒等式は $10^{-8}$、SE は勾配の中心差分と
  相対 $2\times10^{-3}$ で一致（`EmpiricalHistogram` は、テストレットなしのときと同じく重みを与えた条件つき）、$\delta$ は
  3.5 SE 以内で復元、JSON と推定結果からのシミュレーションも動く。パラメタの共有（$N=2000$、8 項目に共通の識別力と
  両テストレットに共通の $\delta$、自由パラメタ 10 個が 1 つの成分）: 対数尤度 $10^{-11}$、Fisher の恒等式、推定値での
  勾配 $10^{-3}$ 未満（同時 M-step が停留点に達する）、Oakes と Hessian は相対 $10^{-6}$、中心差分とは $10^{-4}$、識別力と
  $\delta$ は 3.5 SE 以内、制約のないモデルとの尤度比統計量は $\chi^2_8$ の 0.9999 分位点未満。テストレットの項目が外の
  項目と識別力を共有するモデル、群間と項目間の両方で等値にした 2 群のモデルは、Fisher の恒等式と EM の単調性を満たす。
  相関のある 2 因子（$N=2000$、8 項目、各次元 31 点）: 対数尤度 $10^{-11}$、勾配 $10^{-3}$ 未満、SE は中心差分と
  $10^{-4}$、2 つの $\delta$ と因子間相関は 3.5 SE 以内。EAP は直接計算の尤度の事後平均と相対 $10^{-8}$、MAP と ML は
  その Nelder–Mead による最大化と $10^{-4}$・$10^{-3}$、PV の平均は EAP と 0.08、方向つきのテスト情報量はセル確率の
  対数の中心差分と相対 $10^{-6}$ で一致。双因子（$N=2500$、10 項目、4 項目の特殊因子が 2 つ、特殊因子の中のテストレットと、
  特殊因子の項目と特殊因子を持たない項目のテストレット、各次元 11 点）: $11^3$ の格子全体の対数尤度と $10^{-11}$、SE は
  中心差分と $10^{-4}$、Hessian と $10^{-6}$、$\delta$ は 3.5 SE 以内。3 項目の特殊因子とそのうち 2 項目のテストレットの
  試行では、$\delta$ の SE が推定値の約 40 倍になった（§40.5 の識別性）。
- **B の結果（V72、2026-12-01）。** $N=1500$、6 項目、1 因子の正規モデルを切って作った $K=4$ と $K=2$ のデータ。4 つの
  リンクを全項目に当てた 8 ケースと、$K=4$ でリンクを混ぜた 1 ケース。閾値を固定した flexpyirt（`BAEM(tol=1e-10)`）と
  `mle1factor()` の対数尤度の差は $-10^{-9}$ から $10^{-7}$（flexpyirt が常に同じか上。`nlm()` が最大の少し手前で止まる）、
  $\delta_j$ の差は $6\times10^{-5}$ 以下（許容誤差は対数尤度 $10^{-6}$、$\delta$ は $2\times10^{-4}$）。`"rgum"` が生存
  Gumbel であることもこの一致で確かめた。同時最尤は 2 段階推定より対数尤度が 0.005〜5.4 高い。Oakes と Hessian の SE は
  相対 $10^{-5}$ で一致し、JSON の保存と読み込みで推定値が変わらない。
- **段階 9 の結果（V82、2026-12-02）。** (1) 固定したパラメタでの項目情報量とテスト情報量
  （`tests/reference/v82_copula_information.json`。7 項目、2PL と $K=3,4$ の段階反応、3 項目と 2 項目のテストレット、
  4 つの族）: `item_information()` は mirt の `iteminfo()` と相対 $4\times10^{-15}$、`test_information()` は R での
  独立な計算（`probtrace()` からの包除原理によるセル確率表、Richardson 補外した中心差分、$h=10^{-5}$）と相対
  $5\times10^{-10}$（許容 $10^{-8}$）、段階反応の項目と `GumbelHougaard` のセル確率表は R と $10^{-12}$ で一致。最初の格子は
  境界混合の折れ目 2 つ（$\theta=1$ で $F_{q5}(1)=F_{q6}(0)$）に当たり、2 つのプログラムが違う片側の値を返した
  （$5\times10^{-5}$）ので、格子を 0.1 ずらした。(2) JSI: 3 項目のテストレットの項目、2 項目のテストレットの項目
  （テストレットが解ける）、テストレット外の項目を除いた再推定が、縮めたモデルを別に `fit()` して Hessian の SE を
  使った値と JSI の尺度で $2\times10^{-5}$ で一致。(3) 等化得点の SE（観測得点と真値、コピュラの推定結果 2 つ）は、
  推定結果を動かして公開の `irt_equate()` から取った中心差分と相対 $10^{-4}$ で一致。真値等化の $\delta$ での微分は
  $10^{-8}$ 未満、観測得点等化では $10^{-3}$ より大きい。(4) `dependence=` を与えた `Model` からのシミュレーションは、
  同じ値・同じ鍵の推定結果からと同じデータになり、$\theta=0$ でのテストレットの同時反応（$N=20000$）はセル確率表に
  対する $\chi^2$ 検定を通る。

## 41. 探索的 MIRT と解析的回転

1. **範囲（決定、2026-12-01）。** BA-EM による探索的項目因子分析（Bock, Gibbons & Muraki, 1988）。$D\le3$ は直積格子
   （§4.9）、$D=4,5$ は節点固定の QMC（§31）、$D\ge6$ は適応型 QMC（11 項）で行い、§1 の非目的は外す。6 因子以上にも
   MH-RM（Cai, 2010, *Psychometrika* 75(1)）のような確率的アルゴリズムは要らない。そこで破綻するのは EM ではなく、
   全パターンを共通の節点で積分することである（MH-RM は別の理由で、後に 2 つ目の推定法として加えた。§42）。
   回転は flexpyirt に JAX で実装する（flexpyctt には置かず、Python の回転ライブラリにも頼らない）。statsmodels の
   `factor_rotation` には geomin と promax がなく微分もできない。`factor_analyzer` は保守が止まっている（§16.8）。
   基準関数を JAX で書けば、GPA の勾配は自動微分で、回転後の負荷量の標準誤差は陰関数微分で得られる（7 項）。
   `flexpyctt.efa()` は回転しないままとし、その負荷量は `flexpyirt.rotate()` に渡せる。
2. **モデルと識別。** $P_j(y\mid\boldsymbol\theta)$ は線形予測子 $\mathbf a_j^\top\boldsymbol\theta+d_{jk}$ を持つ任意の
   項目モデルで、$\boldsymbol\theta\sim N(\mathbf 0,\mathbf I_D)$（潜在の平均・分散・相関は固定）。尤度は直交行列
   $\mathbf R$ による $\mathbf A\mapsto\mathbf A\mathbf R$ で不変なので、$D(D-1)/2$ 個の傾きを階段形に 0 に固定する。
   アンカー項目 $i=1,\dots,D-1$ で $m>i$ の $a_{im}=0$。これは mirt の `mirt(data, D)` の識別で、mirt のアンカーは
   最後の項目である。項目 $J$ は $m\ge2$ で $a_{Jm}=0$、項目 $J-1$ は $m\ge3$ で $a_{J-1,m}=0$、以下同様（mirt 1.48 で
   `mod2values()` により確認、2026-12-01）。階段形の 0 は制約ではなく
   パラメタ化にすぎない。対数尤度、回転後の解とその SE は、どの項目をアンカーにしても変わらない（別のアンカーで
   推定し直す単体テストを置く）。鏡映は推定後に $\hat{\mathbf A}$ の列和を正にして決める。アンカー自身の傾き
   $|\hat a_{ii}|$ が 0 に近いと向きの識別が弱く EM も遅くなるので、警告を出す。
3. **API。** `Model.with_exploratory_factors(n_factors, *, anchors=None)`。`anchors` は順序付きの $D-1$ 個のアンカー
   項目（既定は mirt と同じく最後の項目、その 1 つ前の項目、…）。返すのは `with_factors` 型のモデル（因子 `F1`, …, `FD`、全項目が
   全因子に負荷し、`correlated_factors=False`）で、階段形の 0 を固定し、フラグ `exploratory=True` を持つ。したがって
   Compile 層、E ステップ、M ステップ、Oakes の SE は変えない。§4.5 / §15.31 の回転の識別検査は階段形のパターンで
   通る。項目モデルは 2PL、GRM、GPCM と、第 2 段階（#215、2026-12-02）の 3PL、4PL、名義反応。漸近線と得点関数は
   確認的モデルと同じく推定する（初期値は 4 項の EFA の傾きで §4.10 の確認的モデルの規則に従う）。V88 で照合。多母集団、バイファクター / 2 層、
   正規でない潜在分布、FIPC、項目デザイン（§39）、潜在回帰（§34）とは組み合わせず、どれも `SpecificationError`。
4. **初期値。** 局所解が多いので、初期値はデータから作る。ポリコリック相関（`flexpyctt.polychoric`。JAX 版の `flexpyirt.polychoric` はデータの形ごとに
   約 10 秒コンパイルする（2026-12-01 計測）ため NumPy 版を使う）→
   `flexpyctt.efa(n_factors=D, method="uls")` → 負荷量 $\mathbf L$（$J\times D$）。$D-1$ 行のアンカー行の完全な QR 分解
   $\mathbf L_{\text{anchors}}^\top=\mathbf Q\mathbf R$ から $\mathbf L_{\text{anchors}}\mathbf Q=\mathbf R^\top$ が下三角に
   なるので、$\mathbf L\mathbf Q$ は階段形になる（$\mathbf Q$ の列は対角が正、最後の列は和が正になるよう鏡映する）。
   そのうえで $a_{jm}=1.702\,\lambda_{jm}/\sqrt{1-h_j^2}$（Heywood ケースに備え $h_j^2$ は 0.95 で頭打ち）とし、切片は
   この傾きで §4.10 / §15.31 の確認的モデルの規則に従う。EFA が失敗したら（正定値でない行列）、警告を出して確認的
   モデルの既定の初期値を使う。`fit(n_starts=...)`（§30.7）は他のモデルと同じくこの初期値を摂動する。
5. **求積。** $D\le3$ は既定の直積格子。$D=4,5$ は `Quadrature.qmc()`。$D\ge6$ は `Quadrature.adaptive_qmc()`
   （11 項）。潜在分布を $N(\mathbf 0,\mathbf I)$ に固定する
   ので、標準の QMC 節点で重要度比がすでに 1 であり、§31.4 の 1 段目は省く（標準節点で EM を 1 回だけ回す）。
6. **回転。** 基準関数は回転前の解の標準化負荷量
   $\boldsymbol\lambda_j=(\mathbf a_j/1.702)/\sqrt{1+\lVert\mathbf a_j/1.702\rVert^2}$（mirt の `summary()` と同じ）に
   かけ、共通性は $h_j^2=\lVert\boldsymbol\lambda_j\rVert^2$。$K>2$ カテゴリの GPCM 項目では、mirt の `Lambdas()` が先に
   傾きに $\sqrt{(K-1)\,1.702}$ をかける（GPCM の固定した得点では得点関数の再尺度化は 1）。flexpyirt も同じにする
   （V75 を実行して判明、2026-12-02）。$K>2$ の名義反応の項目では、再尺度化は mirt の `nominal_rescale_d`、すなわち
   固定した $\mathrm{ak}_0=0$ と $\mathrm{ak}_{K-1}=K-1$ を含む得点係数の $\max_k\mathrm{ak}_k/(K-1)$ なので、乗数は
   $c_j=\sqrt{(K-1)\,1.702}\,\max_k\mathrm{ak}_k/(K-1)$ で推定値に依存する。7 項のデルタ法はこれを $\mathrm{ak}$ を通して
   微分する（mirt 1.48.5 の `mirt:::Lambdas` を読んで確認、2026-12-02）。3PL と 4PL の項目は 2PL と同じく傾きだけを使う。
   mirt はさらに GPCM と名義反応の項目の行を最初の傾きの符号で鏡映するが、表示の符号が変わるだけなので（基準は
   負荷量の 2 乗を使う）まねない。
   - **GPA。** 直交（Jennrich, 2001）: $\boldsymbol\Lambda^*=\boldsymbol\Lambda\mathbf T$、$\mathbf T^\top\mathbf T=\mathbf I$。
     斜交（Jennrich, 2002）: $\boldsymbol\Lambda^*=\boldsymbol\Lambda\mathbf T^{-\top}$、$\boldsymbol\Phi=\mathbf T^\top\mathbf T$
     （$\mathbf T$ の列は単位長）。$f(\mathbf T)=Q(\boldsymbol\Lambda^*(\mathbf T))$ の勾配 $\mathbf G=\partial f/\partial\mathbf T$
     は `jax.grad` で求める（基準ごとに勾配を手で書かない）。勾配は接空間に射影し（直交では $\mathbf G-\mathbf T
     \operatorname{sym}(\mathbf T^\top\mathbf G)$、斜交では $\mathbf G-\mathbf T\operatorname{diag}(\mathbf T^\top\mathbf G)$）、
     $\mathbf T-\alpha\mathbf G_p$ を戻し（極分解の直交因子、または列の正規化）、$f$ が減るまで刻みを半分にする
     （Bernaards & Jennrich, 2005）。ループは jit した `lax.while_loop`。
   - **Newton による仕上げ（2026-12-01 実装）。** GPA の十分減少の判定は、減少が丸め誤差の水準になると進まなくなる。
     Harman の 24 検査では、varimax・quartimax・geomin で射影勾配が反復回数によらず $2$〜$3\times10^{-8}$ で止まる。
     そこで GPA は $\lVert\mathbf G_p\rVert_F<10^{-7}$ で止め、7 項の局所座標での Newton 法（勾配とヘッセ行列は JAX。
     射影勾配を下げるときだけ採る）で、指定の `tol`（既定 $10^{-8}$。GPA は `max_iter=10_000` 反復まで）まで仕上げる。
     届かなければ `ConvergenceWarning`。回転後の負荷量は `eps = 1e-10` で回した GPArotation と $10^{-12}$ 以内で一致する。
   - **基準（決定）。** 直交: `"varimax"`（Kaiser, 1958）、`"quartimax"`。斜交: `"oblimin"`（`gamma=0` で
     `"quartimin"` と同じ。Jennrich & Sampson, 1966）、`"geomin"`（`delta=0.01`。Yates, 1987。`oblique=False` も可）、
     `"promax"`（べき `kappa=4`。Hendrickson & White, 1964。varimax のあと `stats::promax` の閉形式の Procrustes）、
     `"target"`（`oblique=True/False`。目標行列の NaN は指定なし＝部分指定目標。Browne, 1972）。各 $Q$ は mirt が
     呼んでいる GPArotation の `vgQ.*`（Bernaards & Jennrich, 2005）のとおりに書く。Kaiser の行の正規化は既定で
     行わない（`normalize=False`）。mirt は GPArotation を既定のまま呼ぶため（varimax も `stats::varimax` ではなく
     `GPArotation::Varimax`）。promax は mirt 自身の `promax` に従う。`stats::varimax`（Kaiser 正規化あり）のあと
     べき 4 の Procrustes を行い、その回転行列 $\mathbf U$ から $\boldsymbol\Phi=\mathbf U^{-1}\mathbf U^{-\top}$（mirt 1.48 の
     `Rotate()` を読んで確認）。バイファクター回転（Jennrich & Bentler, 2011）は後。
   - **局所解。** `n_starts=1`（GPArotation と同じく単位行列から始める）。`n_starts>1` では残りの始点を `key` から
     作る Haar 分布の直交行列とし、基準値が最小のものを採り、異なる極小の数を報告する。geomin は極小が複数あることが
     知られており、docstring にそう書く。
   - **順序と符号。** 因子は並べ替えない（列は $\mathbf T$ に対応したまま）。回転後の各列は、絶対値が最大の負荷量が
     正になるよう鏡映する（$\boldsymbol\Phi$ と $\mathbf T$ も合わせて直す）。mirt の `Rotate()` と同じ。
7. **同値な IRT モデル、得点と標準誤差。** $\boldsymbol\theta^*=\mathbf T^\top\boldsymbol\theta$ とすると（直交では
   $\mathbf T$ が直交行列で $\boldsymbol\Phi=\mathbf I$）、回転後のモデルは傾き $\mathbf A^*=\mathbf A\mathbf T^{-\top}$、
   同じ切片と漸近線、潜在 $N(\mathbf 0,\boldsymbol\Phi)$ を持つ。尤度は同じで、標準化負荷量は $\boldsymbol\Lambda^*$
   になる（行の尺度 $1+\mathbf a^{*\top}\boldsymbol\Phi\mathbf a^*/1.702^2$ は変わらない）。
   - **回転した推定結果（実装済み）。** `FitResult.rotate(method, *, se=True, ...)` はこの同値なモデルの `FitResult`
     を返し、回転を記録する（`_rotation`）。そこでは全項目が全因子に負荷するので、$\mathbf A^*$ と $\boldsymbol\Phi$ は
     自由パラメタとしては識別されない。そのためパラメタ表では固定とし（`se` 列にデルタ法の SE を入れる）、切片は
     推定値と共分散をそのまま持ち、`n_params`・AIC・BIC は回転前の推定のものとする。得点（EAP / MAP / ML / WLE と
     推算値）、情報量、局所依存、図、シミュレーションはそのまま動く。EAP は回転前の EAP に $\mathbf T^\top$ を
     かけたものに等しい（単体テスト）。推定し直すもの、識別されたパラメタ化が要るもの、SE を持つ固定行を保存して
     しまうもの（`lagrange()`、`bootstrap()`、`profile_ci()`、`project()`、`to_json()`、`loadings()`、`rotate()`）は、回転した結果
     に対して `SpecificationError`。回転前の推定を保存し、読み込んでから回転する。回転前の探索的モデルの
     `lagrange()` は階段形の 0 を対象にしない（制約ではないため）。
   - **自由パラメタを数える、または自由パラメタで微分する統計量（決定、2026-12-22、#351）。** 回転した推定結果の
     パラメタ表と `_eta` には切片しかないので、それを読む統計量は誤る。S-X2 は 2PL の項目あたりの自由パラメタを
     $D+1$ でなく 1 と数え（8 項目 2 因子の 2PL、$N=600$ で df が 4 でなく 6、$p$ が 0.26 でなく 0.51）、$M_2$ の
     ヤコビ行列には、df では数えている傾きの列がなかった。$M_2$ の誤差は求積誤差ではない。別の同様のデータでは、1 次元
     あたり 31 点でも 45 点でも 20.663 でなく 20.681 だった。`item_fit()` と `m2()` は、回転の記録が
     持つ回転前の推定結果（`RotationRecord.unrotated`。`n_params` もここから読む）から計算するので、値は推定時の
     格子の上で完全に一致する。どちらの統計量も因子の軸を参照しない。ただし S-X2 の df には識別の仕方が残る。アンカー
     項目は 1〜$D-1$ 個の傾きを 0 に固定しており、それは数えないので、df がその数だけ大きい（項目の自由パラメタを数える
     §15.40 の約束）。$M_2$ とその df はアンカーによらない（単体テスト）。回転前の推定結果を使うよう促すエラーにはしない。
     答えは 1 つで、回転と関係しないからである。答えがパラメタ化に依存するもの（`lagrange()`、`profile_ci()`、`bootstrap()`）は引き続きエラーにする。ほかの統計量:
     - `compare_fits()` の `n_params` は正しかったが、*回転した*探索的モデルを因子数の違うモデルと比べたときに警告
       （§41.8）を出していなかった。出すようにした。
     - `project()` は回転した推定結果ではもともと動かなかった。パラメタ表が確認的モデルの識別検査に通らず、固定した
       負荷量についてのエラーになっていた。上のメソッドと同じ `SpecificationError` に変えた。回転後の因子への射影には、
       この検査を省くことと、閉じた式では回転を通したデルタ法が必要になる。
     - `local_dependence()` はパラメタを数えない。回転前との差は求積誤差だけである（回転した軸に同じ格子を
       使うため）。`wald()` が検定するのは切片で、その共分散は正しい。`person_fit()`、infit / outfit、`jsi()`、`dif()` は
       多次元モデルまたは単一群モデルに対応せず、どちらの推定結果でもエラーになる。
   - **回転した推定結果の `vcov` にデルタ法を使わない（決定、2026-12-22、#348）。** 回転した推定結果の `vcov` は切片の
     周辺共分散である。自由パラメタだけで微分するデルタ法は $\mathbf A^*$ を既知とみなす。8 項目の 2PL（$N=600$）を
     自分自身のコピーに `"oblique"` でリンクすると、`A_se` は回転前で 0.10〜0.18、oblimin のあとでは 0.002〜0.010 だった。
     そこで `link()`、`link_multiple()` と、それらを合成したもの（`link_chain()`、`between()`、`inverse()`）は、回転した
     推定結果では NaN と `vcov=None` を返し、最初の 2 つは `FlexpyirtWarning` を出す。`delta_vcov()` は `None` を返す。
     エラーでなく警告にするのは、標準誤差は引数で求めたものではなく、係数は正しいからである。
     `item_parameter_covariance()` は回転後の傾きではエラーにする（分散 0 を返していた）。`wald()` には影響しない。
     そこで自由パラメタなのは切片だけで、その共分散は正しい。別の案は、下のヤコビ行列による
     $(\mathbf A^*,\boldsymbol\Phi,\mathbf d)$ の共分散 $\mathbf J\,\widehat{\mathrm{Cov}}(\hat{\boldsymbol\eta})
     \mathbf J^\top$ をリンクに通すことで、可能だが実装しない。ヤコビ行列全体を回転後の結果に持たせ、
     `vcov` を使うすべての箇所に別の経路を作り、独自に検証する必要がある（参照実装はない）。回転前の推定結果をリンクすれば、
     その軸での標準誤差はすでに得られる。
   - **負荷量。** `FitResult.loadings(*, rotation="oblimin", se=False, **options)` はパターン負荷量と構造負荷量
     （$\boldsymbol\Lambda^*\boldsymbol\Phi$）、$\boldsymbol\Phi$、共通性、負荷量の平方和、$\mathbf T$、基準値を返す。
     `rotation="none"` は回転前の標準化負荷量。`summary(rotation=)` は探索的モデルでこれを表示し、既定は mirt の
     `summary()` と同じ `"oblimin"`、見出しに回転の名前を出す。確認的モデルの回転は `SpecificationError`。
     `flexpyirt.rotate(loadings, *, method, ...)` は任意の負荷量行列に対する同じ回転で、`Rotation`（負荷量、
     $\boldsymbol\Phi$、$\mathbf T$、基準値、収束、始点ごとの異なる極小の数）を返す。mirt の `rotate = "geominQ"` /
     `"geominT"` は `"geomin"` の `oblique=True` / `False`、`"targetQ"` / `"pstQ"` は `"target"`。
   - **標準誤差。** $\mathbf T$ の局所座標 $\mathbf c$（直交では $\hat{\mathbf T}\exp(\mathbf S)$、$\mathbf S$ は歪対称で
     $D(D-1)/2$ 座標。斜交では各列を単位球面上で動かす $D(D-1)$ 座標）で、$\hat{\mathbf c}$ は
     $f(\mathbf c;\boldsymbol\eta)$ を最小にするので、$\partial\hat{\mathbf c}/\partial\boldsymbol\eta=
     -\mathbf H_{cc}^{-1}\mathbf H_{c\eta}$（両ブロックとも `jax.hessian`。因子分析での同じデルタ法は Jennrich, 1973）。
     $(\boldsymbol\Lambda^*,\boldsymbol\Phi,\mathbf A^*)$ の共分散は $\mathbf J\,\widehat{\mathrm{Cov}}(\hat{\boldsymbol\eta})
     \mathbf J^\top$ で、$\widehat{\mathrm{Cov}}$ は回転前の推定の Oakes 共分散。promax は閉形式と varimax の陰関数の
     段を通して微分する。$\mathbf H_{cc}$ が特異（厳密な極小でない）なら SE は NaN とし警告する。mirt は回転後の
     負荷量の SE を出さない。oblimin・varimax・geomin・promax の SE は、推定値を動かすたびに回転を最初からやり直す
     中心差分に Oakes 共分散をかけたものと、相対 $10^{-4}$ 以内で一致する（単体テスト）。
8. **因子数。** $D$ 因子と $D+1$ 因子の探索的モデルは入れ子だが、小さいモデルが正しいとき尤度比統計量は $\chi^2$ に
   従わない（境界で情報行列が特異になる。Hayashi, Bentler & Yuan, 2007）。そこで既存のモデル比較はこの組に警告を出し、
   AIC / BIC、$M_2$ / RMSEA、§16.8 (A) の次元性診断を案内する。一連の $D$ をまとめて推定する補助関数は、必要が
   出るまで加えない。
9. **照合**（計画。実行したケースと結果は VALIDATION.md の V75〜V78 にある。すべて通り、途中で見つかった mirt との
   違いもそこに挙げた）。
   - **V75（推定）** mirt `mirt(data, D, itemtype = )` と同じ求積で比べる。2PL の $D=2,3$、GRM と GPCM の $D=2$。
     回転前の傾きと切片、対数尤度、Oakes の SE。$D=4$ は `Quadrature.qmc()` を、V60 と同じく細かい直積格子での
     mirt の EM と比べる。
   - **V76（回転）** `rotate()` を、固定した負荷量行列で GPArotation（各基準で `GPForth` / `GPFoblq`、厳しい
     `eps`）と `stats::varimax` / `stats::promax` と比べ、テストでは独立な 2 つ目の確認として statsmodels の
     `factor_rotation`（開発用の依存のみ）とも比べる（実装時に取りやめ。GPArotation とすべての基準で $10^{-12}$ 以内
     で一致し、statsmodels には geomin と promax がない）。`loadings()`、`rotate()`、`summary(rotation=)`、回転後の EAP を
     mirt の `summary(rotate = )`、`coef(rotate = )`、`fscores(rotate = )` と比べる。
   - **V77（回転後の SE）** R のデルタ法と比べる。収束した $\mathbf T$ から始めた GPArotation の解の、回転前の
     パラメタに関する中心差分ヤコビアン（numDeriv）に mirt の Oakes 共分散をかけたもの。SE がアンカーによらない
     ことの単体テストも置く。
10. **作業順。** (1) モデル指定、識別、初期値。(2) 回転前の推定と $D=2,3$ の V75。(3) GPA のカーネル、基準、
    `rotate()` と行列での V76。(4) `loadings()`、`FitResult.rotate()`、`summary(rotation=)` と V76 の mirt 部分。
    (5) 1 段の QMC による $D=4,5$。(6) 回転後の SE と V77。(7) 11 項の適応型 QMC の検討。
    (8) `Quadrature.adaptive_qmc()` と V78。各段は ROADMAP と同じく、照合が通ったら受け入れる。
11. **6 因子以上: 適応型 QMC（2026-12-01 実装）。**
    - **共通の節点が早く行き詰まる理由。** E ステップは各パターンの事後分布 $L_p(\boldsymbol\theta)\,g(\boldsymbol\theta)$
      を全パターン共通の節点で積分する。直積格子は $q^D$ で増え、スパース格子は負の重みを持つ（§12.6）。固定した
      QMC 節点は事前分布全体に散らばるが、項目が多いと各事後分布は狭い範囲に集中し、そこに入る共通節点の割合は
      $D$ について指数的に減る。そのため一定の精度に要る節点数が急に増える（$D=6$ での計測は §31 の 10 項。
      16,384 点以上なら共通の節点でも足りるので、上限は 5 ではなく 6）。
    - **節点**（`flexpyirt._adaptive`）。`Quadrature.adaptive_qmc(n_points=2048, *, sequence="sobol", max_stages=100,
      stage_tol=1e-2, stage_iterations=10, proposal_scale=1.2)` はパターン $p$ ごとに節点
      $\boldsymbol\theta_{pq}=\hat{\boldsymbol\mu}_p+s\hat{\mathbf L}_p\mathbf z_q$ を置く。$\mathbf z_q=\Phi^{-1}(\mathbf u_q)$ は
      スクランブルした Sobol 点（scipy、シード固定なので推定は決定的）、$s$ は尺度。重要度重みは
      $$\log w_{pq}=-\log Q+\tfrac D2\log2\pi+\tfrac12\lVert\mathbf z_q\rVert^2+\log|s\hat{\mathbf
      L}_p|+\log\phi(\boldsymbol\theta_{pq};\boldsymbol\mu,\Sigma)$$
      で正。$\tilde L_p=\sum_q w_{pq}L_p(\boldsymbol\theta_{pq})$ が $p$ の周辺尤度の推定値（Schilling & Bock, 2005。
      Gauss–Hermite の直積の代わりに QMC 点を使う）。$\tfrac D2\log2\pi$ の項は §31 の正規化した重みでは消えるが、
      ここでは消えない。
    - **中心（決定、変更）。** 各段で、すべてのパターンを現在のパラメタのもとでの MAP 推定値と負のヘッセ行列の逆行列
      （Laplace）に置く（パターンごとの Newton 法、`lax.map`）。当初は重要度標本による事後モーメントに置き直す予定
      だったが、検討（下）でそのほうが悪かった。点が少ないと共分散が小さく偏り、提案分布が狭くなる。$s=1.2$ は
      提案分布を広げる。広げないと、裾がロジスティックの事後分布より軽い。
    - **段と最大化（決定、変更）。** §31.4 と同じく（mirt の `QMCEM` とは違い）段の中では節点を固定するので、各段は
      固定した滑らかな離散化尤度を最大化する。EM ではなく、JAX の勾配による L-BFGS（scipy）で最大化する。共通の
      節点がないと項目ごとの M ステップは尤度の計算およそ 20 回分かかり（6 因子・24 項目・$N=1500$・256 点で計測:
      EM 1 反復 1.7 秒、尤度 1 回 0.08 秒）、EM は数百反復を要する。パターンのブロックは `jax.checkpoint` し、
      逆モード微分のメモリを 1 ブロック分にする。
    - **短い段（決定、2026-12-02）。** 1 つの段は L-BFGS を最大 `stage_iterations=10` 反復だけ行い、そのあと節点を
      現在の推定値で置き直す。置き直した節点での段の上昇が `stage_tol` 未満なら落ち着いたとする（探索的モデルのほぼ平らな回転
      の方向では L-BFGS だけでは収束が遅い）（最大 `max_stages=100` 段、超えたら `ConvergenceWarning`）。そのあと最後の段をヘッセ行列による Newton
      法で、ステップのどの座標も `BAEM.tol` を下回るまで仕上げる。段を収束まで回す方式は、V78c の 6 因子の探索的 2PL
      （24 項目、自由パラメタ 153）で失敗した。節点を置いたときのパラメタから離れると重要度重みが退化し（有効点数の
      最小値が 2048 点中 1.0）、固定節点での目的関数は $-28{,}215$ と mirt の MH-RM の対数尤度より約 930 高くなり、切片は
      最大 $\pm14$ になった。最適化が各パターンを少数の節点で当てはめた、同時最尤に近い解である。確認的な V78a
      （パラメタ 48）では起きなかった。
    - **標準誤差。** 最後の段の離散化対数尤度の負のヘッセ行列の逆行列（観測情報量。最大点では、この固定節点に対する
      Oakes の恒等式と同じ）。列ごと（勾配の JVP）に計算する。`jax.hessian` はすべての接ベクトルを一度に流すため
      メモリが足りなくなった（1024 点で 43 GB）。適応の過程は微分しない（§12.6 の懸念）。
    - **診断。** パターンの有効点数 $(\sum_q w_{pq})^2/\sum_q w_{pq}^2$ の最小値が $Q$ の 5% を下回ると警告する。
    - **範囲（第 1 段階、2026-12-01）。** 単一群。自由パラメタのない潜在分布。事前分布、項目間で共有するパラメタ、
      ウェイト・クラスター、複数の初期値は不可。`se` は `"oakes"`、`"hessian"` か `None`。得点は EAP のみ。第 2 段階
      （下）で外した。
    - **第 2 段階（決定と実装、2026-12-02、#215。V89 で照合）。** 各段階は離散化した尤度を直接（EM ではなく L-BFGS で）最大化する
      ので、潜在の M ステップは要らない。
      - *多母集団と自由な潜在モーメント。* パターンを（群、パターン）ごとに圧縮し、各ブロックが 1 つの群のパターンだけを
        持つよう分ける。段階に保存するのは提案分布の項 $-\log Q+\tfrac D2\log2\pi+\tfrac12\lVert\mathbf z_q\rVert^2+
        \log|s\hat{\mathbf L}_p|$ だけで、$\log\phi(\boldsymbol\theta_{pq};\boldsymbol\mu_g,\boldsymbol\Sigma_g)$ は目的関数の中で
        パターンの群の現在の潜在パラメタで評価する。したがって自由な平均・分散・相関（どの群でも）を項目パラメタと
        一緒に推定する。正定値でない共分散は非有限値になり、直線探索が退ける。Laplace の中心は群の潜在分布を使う。
      - *自由な分散があるときの提案分布の幅。* 潜在分散のスコアは事後分布の裾を $(\theta-\mu)^2$ で重み付ける。V89a の
        2 群の例で、格子の最尤推定値での焦点群 `var_1` の固定節点スコアは $s=1.2$、2048 点で 0.84（8192 点で 0.18）で、
        推定値を 0.15 SE ずらし、SE を 17% 大きくした。$s=1.5$ では $-0.05$ で、潜在の SE はすべて格子の 0.1% 以内だった
        （2026-12-02 計測）。そこで `proposal_scale=None`（既定）は 1.2、潜在の分散か相関が自由なら 1.5 とし、推定結果には
        その数値を保存する。
      - *事前分布・境界・共有パラメタ。* 目的関数は対数事後 $\tilde\ell+\log\pi$（§4.7）。L-BFGS-B には表の境界を渡し
        （有限の境界は $10^{-8}(1+|b|)$ だけ内側に寄せる。$g=0$ や分散 0 では尤度が有限でないため）、Newton の刻みは
        内側に入るまで半分にする。複数の項目や群が共有する自由パラメタの番号は 1 つの値に写るので、等値制約に
        ほかの手当ては要らない。
      - *複数の初期値。* §30.7 の各初期値（BA-EM と同じく境界のない尺度で摂動）から順に段階を回し、対数事後が最大のものを
        採る。同点の規則と `FitResult.starts` は BA-EM と同じ。
      - *ウェイト・クラスター・共分散。* パターンの度数はウェイトの和。`"crossprod"` と `"sandwich"` は最後の段階の節点での
        パターンごとのスコア $\mathbf s_p=\nabla\log\tilde L_p$（ブロックごとに前進モード）を行に戻し、BA-EM と同じ meat
        （§17.5–§17.6: $\sum_iw_i^2\mathbf s_i\mathbf s_i^\top$、またはクラスターの和と $G/(G-1)$）に事前分布の曲率を加え、
        bread は負のヘッセ行列の逆行列。
      - *得点。* MAP・ML・WLE は求積が要らないので、固定節点の採点（§15.39、§15.41）と同じ目的関数・Newton 反復・SE の
        規則を、適応 EAP から始めて使う。PV は各行の適応節点での sampling–importance resampling（Rubin, 1987; Smith &
        Gelfand, 1992）で、節点 $q$ を確率 $w_{pq}L_p/\tilde L_p$ で選ぶ。したがって引いた値は、モーメントが適応 EAP と SD に
        なる重み付き節点の事後分布に従う。2048 点なら少数の draw で同じ点が出ることはまれ。EAPsum は 1 次元のまま。
      - *まだ不可。* 正規でない潜在分布、バイファクター / 2 層、テストレットのコピュラ、項目デザイン、潜在回帰は
        `SpecificationError` のまま。
    - **両段階で共通。** $D=2,\dots,9$（潜在の相関の名前
      `cor_ij` が因子ごとに 1 桁なので、`with_factors()` と `with_exploratory_factors()` は 9 因子まで受け付け、
      `Quadrature.qmc()` は 6 因子まで、§31）。全パターン共通の節点が要る機能（項目適合度、$M_2$、格子上の情報量）は `Quadrature.grid()` を通して `SpecificationError`。負荷量・回転・回転後の SE は動く（パラメタと
      共分散だけを使うため）。JSON は求積を保存する（スキーマ 15）。
    - **検討**（`studies/adaptive_qmc_study.py`、2026-12-01）。生成パラメタでの対数尤度の、32,768 点に対する誤差
      （2PL、因子あたり 4 項目、$N=1500$）:
      | $D$ | 規則 | 256 | 512 | 1024 | 2048 |
      |---|---|---|---|---|---|
      | 2 | Sobol、$s=1.2$ | $-0.01$ | $+0.07$ | $-0.05$ | $+0.03$ |
      | 2 | Halton、$s=1.2$ | $-1.8$ | $-2.2$ | $-0.01$ | $+0.08$ |
      | 6 | Sobol、$s=1.2$、Laplace の中心 | $-0.8$ | $-3.3$ | $-1.3$ | $-0.6$ |
      | 6 | Sobol、$s=1.2$、モーメントで 2 回置き直し | $-6.4$ | $-7.6$ | $-2.4$ | $-0.7$ |
      | 6 | Sobol、$s=1.5$、Laplace の中心 | $+14.4$ | $-9.1$ | $-2.7$ | $-1.3$ |
      尺度 1.0 はより悪い（重い裾を取りこぼす。6 因子・256 点で $-20$）。6 因子では次の 3 つも改善しなかった:
      対称点（$\mathbf z$ と $-\mathbf z$）、多変量 $t$ の提案分布（$\nu=4,8,16$）、次元あたり 2〜4 点の適応
      Gauss–Hermite の直積（729 点で $-46$、4,096 点で $-2.4$）。推定（下の V78a）: 512 点では 6 因子の推定値が最大
      0.07 ずれ、段が落ち着かなかった。2048 点では $8.9\times10^{-3}$（6 分）なので、これを既定にした。因子あたり
      4 項目の事後分布は広く歪んでいるので、当初の見込み（数百点）より多くの点が要る。
    - **照合（V78）。** (a) 厳密な分解: 4 項目ずつの無相関な 6 因子の確認的モデルを、1 次元の個別の推定 6 つ
      （Gauss–Hermite 61 点）と比べる。推定値 $8.9\times10^{-3}$ 以内、SE 1.1% 以内、対数尤度 $-1.09$
      （`tests/test_adaptive_qmc.py`）。(b) 2 因子の探索的モデルを Gauss–Hermite 41 点の直積と比べる（対数尤度、切片、
      oblimin 負荷量、EAP）。(c) 6 因子の探索的 2PL を、3 つのシードでの mirt `method = "MHRM"` と回転によらない量で
      比べる。切片はシード平均から 0.049、共通性は 0.035 以内（シードの SD は 0.02 と 0.01）、列をそろえた oblimin 負荷量は 0.056
      以内。短い段が必要だとわかったのはこのケースである。(d) 母数の回復は、データをシミュレーションした (a) で兼ねる。
    - ここでは精度のために **MH-RM** は要らない。MH-RM は後に別の推定法として加えた（§42）。適応型 QMC が扱わない、
      相関が自由な確認的モデルも扱える。

## 42. Metropolis–Hastings Robbins–Monro 推定（MH-RM）

1. **範囲（決定、2026-12-02）。** MH-RM（Cai, 2010, *Psychometrika* 75(1)。確認的モデルは Cai, 2010, *JEBS* 35(3)）を
   BA-EM と並ぶ 2 つ目の推定法として加え、`fit(..., method=MHRM(...))` で選ぶ。§31 と §41.11 の決定論的な経路を
   置き換えるものではない。加える理由は、(a) 同じ最尤推定値に別のアルゴリズムで達するので、求積の経路を独立に
   確かめられる、(b) 節点を使わず、計算量が $N$, $J$, $D$ に線形なので、適応型 QMC が扱わない（§41.11）多因子で
   相関が*自由*な確認的モデルを推定できる、(c) mirt の利用者になじみがある、の 3 つ。第 1 段階: 1 群、多次元
   （$D\ge2$）の正規潜在分布、探索的（§41）と確認的（`with_factors`）のモデルで、潜在の平均・分散・相関はどれも
   自由でも固定でもよい。項目モデルは 2PL、GRM、GPCM。項目間で共有するパラメタも可。多母集団、bifactor / two-tier、
   正規でない潜在分布、重み、クラスター、事前分布、項目デザイン、潜在回帰、テストレットのコピュラ（§40、#420）、`n_starts > 1` はそれぞれ
   `SpecificationError`。**第 2 段階（2026-12-02、#215。V90 で照合）: 多母集団。** 群ごとに項目パラメタ（BA-EM の
   `equal_across_groups` と同じく自由パラメタの番号を共有して群間で等しくする）と正規の潜在分布を持ち、平均・分散・
   相関はどれも自由にできる。受検者ごとの完全データ尤度は受検者の群を使う。項目の項はすべての群のパラメタで評価して
   受検者の群のものを残し（群の one-hot との積。gather より速い）、群 $g$ の項目 $j$ の微分はその群の受検者だけで和を
   とり（所属のマスク）、群の one-hot の選択で $\boldsymbol\eta$ に写す。したがって群間で共有するパラメタには和が
   入る。項目の項の計算量は $G$ 倍になるが、ふつうの少数の群なら小さい。QMC 求積での結果の対数尤度は BA-EM と同じく
   群で平均した提案分布（§31）を使う。**正規でない潜在分布は対象外のまま:** mirt の MH-RM は `dentype = "EH"`、`"EHW"`、
   `"Davidian-k"`、`"mixture-k"` を受け付けず（"only applicable when method = 'EM'"、mirt 1.48.5 で確認、2026-12-02）、
   照合する参照がない。調査ウェイトも受け付けない（`method %in% c("EM", "QMCEM", "MCEM")`）。
2. **完全データ尤度。** 受検者の特性 $\boldsymbol\Theta=(\boldsymbol\theta_1,\dots,\boldsymbol\theta_N)$ を欠測データと
   みなし、
   $$\ell(\boldsymbol\eta;\mathbf Y,\boldsymbol\Theta)=\sum_{i=1}^N\Big[\sum_j\log P_j(y_{ij}\mid
   \boldsymbol\theta_i;\boldsymbol\eta)+\log\phi(\boldsymbol\theta_i;\boldsymbol\mu(\boldsymbol\eta),
   \boldsymbol\Sigma(\boldsymbol\eta))\Big]$$
   とする（欠測の反応は寄与しない）。Fisher の恒等式により観測データのスコアは $E[\nabla\ell\mid\mathbf Y]$ で、MH-RM は
   これを確率的に近似する。勾配と負のヘッセ行列 $\mathbf H=-\nabla^2\ell$ は項目ごとに求める。項目のパラメタ行に
   関する $\sum_i\log P_j(y_{ij}\mid\boldsymbol\theta_i)$ の `jax.grad` / `jax.hessian` を同じカーネルの項目で `vmap` し、
   自由パラメタへの one-hot の対応表で $\boldsymbol\eta$ に足し込む（複数の項目が共有するパラメタは和を受け取り、
   そうでなければ $\mathbf H$ は項目ごとのブロック対角）。潜在のブロックは $\sum_i\log\phi$ の自動微分のヘッセ行列。
   足し込みは散布（CPU では遅い）ではなく定数の one-hot 行列との積で行う。単体テストで両方を $\ell$ 全体の
   `jax.hessian` と比べる。
3. **アルゴリズム（Cai, 2010, *Psychometrika*。段の構成と既定値は mirt の 3 段に合わせる）。**
   - **サンプラー。** 各サイクルで $p(\boldsymbol\Theta\mid\mathbf Y,\boldsymbol\eta_k)$ から $\boldsymbol\Theta$ をランダム
     ウォーク Metropolis（Metropolis et al., 1953; Hastings, 1970）で受検者ごとに独立に（受検者についてベクトル化して）
     引く。$\boldsymbol\theta^*=\boldsymbol\theta+c\,\boldsymbol\varepsilon$、$\boldsymbol\varepsilon\sim
     N(\mathbf 0,\mathbf I_D)$ を確率 $\min\{1,\exp(\ell_i(\boldsymbol\theta^*)-\ell_i(\boldsymbol\theta))\}$ で受理する。
     連鎖はサイクルをまたいで続け、各サイクルで `n_mh_steps` 歩（既定 5、mirt `MHDRAWS`）進めて最後の状態を使う
     （サイクルあたり 1 回の代入、mirt `KDRAWS = 1`）。連鎖は $\boldsymbol\theta_i=\mathbf 0$ から始め、まず初期値の
     もとで 50 歩進める。
   - **提案の幅。** $c$ は 1 から始め、この 50 歩と第 I 段で $c\leftarrow c\exp(a-a^*)$ により調整する。$a$ は直前の
     1 歩またはサイクルの受検者全体の受理率、$a^*$ は `target_acceptance`（既定 0.3。mirt は受理率を 0.3〜0.4 に
     保つ）。第 II 段からは固定するので、第 II・III 段のマルコフ核は一定。
   - **第 I 段**（`n_burn_in`、既定 150、mirt `BURNIN`）: $\boldsymbol\eta_{k+1}=\boldsymbol\eta_k+\gamma_0\,
     \operatorname{clip}(\mathbf H_k^{-1}\mathbf s_k,\pm1)$、$\gamma_0=0.2$。$\mathbf s_k=\nabla\ell$ と $\mathbf H_k$ は
     その時点の代入値で求める（完全データ対数尤度の Newton 1 歩を、mirt と同じく要素ごとに切り詰める）。mirt は
     代わりに $\ell$ を BFGS で（15 反復）最大化する。不動点は同じ。
   - **第 II 段**（`n_sem_cycles`、既定 100、mirt `SEMCYCLES`）: 同じ更新。最後に $\boldsymbol\eta$ を第 II 段の反復の
     平均に、$\boldsymbol\Gamma_0$ を第 II 段の $\mathbf H_k$ の平均にする。
   - **第 III 段**（最大 `max_cycles`、既定 2000、mirt `NCYCLES`）: ゲイン $\gamma_k=(g_1/k)^{g_2}$、
     $(g_1,g_2)=$ `gain` $=(0.1,0.75)$（mirt の `gain`。指数が $(\tfrac12,1]$ にあれば Robbins–Monro の条件
     $\sum\gamma_k=\infty$, $\sum\gamma_k^2<\infty$ を満たす。Robbins & Monro, 1951）で
     $$\boldsymbol\Gamma_k=\boldsymbol\Gamma_{k-1}+\gamma_k(\mathbf H_k-\boldsymbol\Gamma_{k-1}),
     \qquad\boldsymbol\eta_k=\boldsymbol\eta_{k-1}+\gamma_k\boldsymbol\Gamma_k^{-1}\mathbf s_k.$$
     **収束**の規則は `stopping` で選ぶ。届かなければ、到達した値を示す `ConvergenceWarning`。JSON のキーは `stopping`
     （スキーマ 21）で、古いファイルは `"absolute"` と読む。
     `"absolute"` は mirt の規則で、2026-12-23 まではこれだけだった: $\boldsymbol\eta$ の変化の絶対値の最大が 3 サイクル
     続けて `tol`（既定 $10^{-3}$、mirt の MH-RM の `TOL`）未満。`"relative"` が既定（決定、2026-12-23）。第 III 段の
     $K=100,150,\dots$ サイクルの後に、$h=\lfloor K/2\rfloor$ として
     $$u_k=\frac{\eta_{K,k}-\eta_{h,k}}{s_k\sum_{j=h+1}^{K}\gamma_j},\qquad
     s_k=\sqrt{[\boldsymbol\Gamma_K^{-1}]_{kk}}$$
     を求め、$u_k$ のパラメタについての二乗平均平方根（RMS）が `tol`（既定 0.25）未満、かつ $\max_k|u_k|$ が $3\,$`tol`
     未満なら止める。$\boldsymbol\Gamma_K$ が正定値でなければ、$s_k$ はその対角から求める。$\boldsymbol\eta_j-
     \boldsymbol\eta_{j-1}=\gamma_j\boldsymbol\Gamma_j^{-1}\mathbf s_j$ なので、$u_k$ は第 III 段の後半の Newton ステップを
     ゲインで重みづけた平均を、完全データの標準誤差で割ったものになる。最大点での期待値は 0 で、尺度は $N$ にもゲインの
     減衰にもよらない。
     *理由。* 1 回の変化はゲインと雑音の積である。ゲインは減衰するので、どの推定もいずれは絶対値の規則を満たし、雑音は
     $N$ とともに小さくなるので、大きな標本ではすぐに満たす。相関 0.95 の 2 因子、各 6 項目の 2PL、傾きは $(0.5,1)$
     （`validation/simulation/mhrm_stopping/hard.py`。誤差は BA-EM との差で、単位は Oakes の標準誤差）:

     | $N$ | サンプラー | 規則 | サイクル | 収束 | 相関（BA-EM） | その誤差 | 誤差の RMS |
     |---|---|---|---|---|---|---|---|
     | 20,000 | ランダムウォーク | absolute | 262 | はい | 0.796（0.962） | 10.0 | 2.2 |
     | 20,000 | ランダムウォーク | relative | 1,250 | いいえ | 0.802 | 9.6 | 2.1 |
     | 20,000 | MALA | absolute | 260 | はい | 0.798 | 9.9 | 2.1 |
     | 20,000 | MALA | relative | 1,250 | いいえ | 0.804 | 9.5 | 2.1 |
     | 200 | ランダムウォーク | absolute | 432 | はい | 0.908（0.996） | 0.7 | 0.23 |
     | 200 | ランダムウォーク | relative | 350 | はい | 0.908 | 0.7 | 0.25 |
     | 200 | MALA | absolute | 408 | はい | 0.889 | 0.8 | 0.27 |
     | 200 | MALA | relative | 350 | はい | 0.889 | 0.8 | 0.28 |

     （`max_cycles` は 1,000。）相対的な規則は、終わっていない推定をそう報告するが、終わらせるわけではない。第 III 段のゲインの和は 100 サイクルで
     1.6、1,000 サイクルでも 3.4 にしかならないためである。どの推定も最大点の近くで終わる §46.10 (g) のデータ（シード 2 つ、
     両方のサンプラー）では、相対的な規則は 350 サイクル（$D=8$ のランダムウォークでは 400）で止まり、絶対値の規則は 267〜371。誤差は 0.07〜0.20 と
     0.08〜0.24。そこでの最初の判定の値は RMS で 0.08〜0.27、最大で 0.21〜0.77、終わっていない $N=20{,}000$ の推定では
     0.8〜1.0 と 4.0〜5.0 である。3 倍の条件は、パラメタの多いモデルで、動いている少数のパラメタが RMS に隠れる場合の
     ためにある。
     **mirt との違い:** `MHRM(stopping="absolute")` が mirt の規則。これまでの規則のために与えた `tol`（`1e-4` など）は、
     新しい既定の規則には小さすぎる。そのため、`stopping` なしの `MHRM(tol=...)` は `FlexpyirtWarning` を出す。
     どちらかの規則を明示すれば出ない。
   - **実行可能性。** 表の上下限を出る、$\boldsymbol\Sigma$ が正定値でなくなる、その時点の代入値で $\ell$ が有限で
     なくなる（例: GRM の閾値の順序が崩れる）ステップは最大 10 回半分にし、それでもだめなら反復を据え置く（mirt は
     境界に向かって半分にする）。
   - **決定性。** `fit(..., method=MHRM(), key=jax.random.key(s))` で JAX の PRNG キーが必須。乱数はすべてその分割から
     作るので、推定はデータ・設定・キーの決定的な関数になる（同じプラットフォーム上で）。初期値は BA-EM と同じ
     （§4.10、§41.4）。
   - **実装。** 第 I〜III 段に共通の jit 済みのサイクルのカーネル 1 つ（サンプラー、微分、更新）を、収束を判定する
     Python のループで回す（§41.11 の適応段と同じ形）。問題の構造（項目ブロック、対応表、データ、上下限）は pytree
     として渡すので、形の同じ問題を何度推定してもコンパイルは 1 回。カーネル内に形に依存する Python の分岐はない。
4. **標準誤差（`se="louis"`。MH-RM の既定。または `None`）。** 収束後、推定値 $\hat{\boldsymbol\eta}$ に固定したまま連鎖を
   さらに `n_se_cycles`（既定 1000、mirt `MHRM_SE_draws` は 2000）サイクル進め、観測情報量を Louis（1982）の恒等式
   $\mathbf I=E[\mathbf H\mid\mathbf Y]-\operatorname{Cov}(\nabla\ell\mid\mathbf Y)$ のモンテカルロ平均で求める。
   $\mathbf Y$ のもとで受検者は独立なので、総スコアの共分散は受検者ごとの共分散の和になる:
   $$\hat{\mathbf I}=\frac1K\sum_{k=1}^K\mathbf H_k-\sum_{i=1}^N\Big[\frac1K\sum_k\mathbf s_{ik}
   \mathbf s_{ik}^\top-\bar{\mathbf s}_i\bar{\mathbf s}_i^\top\Big],\qquad
   \bar{\mathbf s}_i=\frac1K\sum_k\mathbf s_{ik}.$$
   Cai（2010、両論文。Gu & Kong, 1998 に従う）は同じ恒等式を第 III 段の Robbins–Monro 漸化式で回す（mirt
   `SE.type = "MHRM"` は推定値に固定してゲイン $(0.1/t)^{0.75}$ で回し直す）。$\boldsymbol\eta$ が固定なら単純平均
   （ゲイン $1/k$）が効率的で、受検者ごとの形にすると、総スコアの受検者間の $N(N-1)$ 個の積（期待値 0 だが
   モンテカルロの雑音を足す）が消える。自己相関のある $K$ 個の代入値から求める受検者ごとの共分散は、およそ
   $\tau/K$（$\tau$ はサイクル単位の積分自己相関時間）だけ小さめに偏る。$\hat{\mathbf I}$ が正定値でなければ SE は
   NaN にして警告する。MH-RM では求積上の Oakes やヘッセ行列の SE は出さない。SE は MH-RM の推定値で評価するので、
   推定値のモンテカルロ誤差を受け継ぐ（V74a）。
5. **結果の対数尤度と求積。** MH-RM は周辺対数尤度を出さない。結果は求積を持つ。`quadrature` 引数で、既定は
   $D\le3$ で直積格子、$D=4,5$ で `Quadrature.qmc()`（探索的モデル以外では §31 の第 2 段と同じく推定した
   $N(\hat{\boldsymbol\mu},\hat{\boldsymbol\Sigma})$ に移す）、$D\ge6$ で `Quadrature.adaptive_qmc()`。`loglik` は
   その求積上の $\hat{\boldsymbol\eta}$ での周辺対数尤度で、決定的な 1 回の評価（適応型では、$\hat{\boldsymbol\eta}$ の
   もとで各パターンをラプラス近似の位置に置いた 1 段）。AIC / BIC、モデル比較、採点（固定節点では EAP / MAP /
   ML / WLE / PV、適応節点では EAP）、項目適合度、$M_2$、情報量、図、シミュレーションはそのまま動き、制限はその
   求積のものと同じ。適応型の採点は、潜在のモーメントが自由パラメタでも推定値を使う。mirt の MH-RM の対数尤度は
   重点サンプリングによる推定（`draws`）なので、それ自体が乱数で揺れる。
6. **結果。** `_method` は `MHRM` オブジェクト（JSON では型 `"MHRM"`、スキーマ 17）。`n_iter` は第 I〜III 段の
   サイクル数（`n_em_evaluations` も同じ）。`history` は通常の列（サイクルごとの周辺尤度は計算しないので `loglik` と
   `log_posterior` は NaN。`safeguard` はステップを半分にしたサイクル）に加えて `stage`、`gain`、`acceptance`、
   `proposal_scale`、`complete_loglik` を持つ（JSON には保存しない）。探索的モデルは SE の段の前に §41.2 の鏡映を
   行う（連鎖も一緒に）ので、`loadings()`、Louis の共分散からの回転後の SE を伴う `rotate()`（§41.7）、
   `summary(rotation=)` が動く。`summary()` は収束の行に MH-RM と書く。`bootstrap()` と
   `profile_ci()` は項目 9 のとおり。
7. **照合（V74）。** (a) $D=2$ で直積格子上の BA-EM との一致: 相関が自由な確認的 2PL、探索的 GRM（$K=4$）と
   GPCM（$K=3$）。推定値はシード間のモンテカルロのばらつきから決めた許容誤差で、Louis の SE は Oakes の SE と、
   MH-RM の推定値での対数尤度は BA-EM の最大値と比べる。(b) 厳密な分解: V78a の 6 因子の独立クラスター 2PL を
   1 次元の個別の推定と比べる。(c) mirt: V78c の 6 因子の探索的 2PL（`tests/reference/v78_mhrm.json`。切片、共通性、
   列をそろえた oblimin 負荷量）と、新しい相関のある 3 因子の確認的 GRM（`validation/r/v74_mhrm_reference.R`: 3 つの
   シードの mirt MH-RM と `SE.type = "MHRM"`、Oakes の SE 付きの mirt EM）。(d) 単体テスト: 足し込んだ微分を
   `jax.hessian` と比べる、同じキーなら同じ推定、設定の誤りの検出。
   **既定値でのモンテカルロ誤差（2026-12-02 測定）。** mirt のゲインと停止規則では第 III 段は 50〜150 サイクルで止まるので、
   推定値には、よく決まるパラメタで約 0.1〜0.3 SE、決まりにくいものでは最大約 0.9 SE のモンテカルロ誤差が残る
   （V74a/b）。`tol=2e-4` にすると V74a の 2PL の RMS 誤差は 0.014 から 0.009 に下がり、サイクルは 2 倍になる。
   Cai の元のゲイン $1/k$（`gain=(1, 1)`）は同じ停止規則のもとでより正確ではなかった（V74b: 最大誤差 0.13〜0.29 と
   0.16〜0.35）ので、mirt の既定値のままにする。SE は推定値で評価するので、その誤差を受け継ぐ。
8. **作業順。** (1) カーネルと微分の確認、(2) 第 I〜III 段と V74a の推定値、(3) Louis の SE、(4) 結果（求積上の
   対数尤度、鏡映、JSON、summary）、(5) V74b と V74c。
9. **MH-RM の推定結果のブートストラップとプロファイル区間（#217、V93）。**
   - **`bootstrap()`** は各反復を MH-RM で推定し直す。反復のデータは BA-EM の推定結果と同じように作り（群の中での行の再標本化、
     またはデータの欠測を保った反応の生成）、推定結果の `MHRM` の設定、推定値を初期値、SE なし、反復ごとのキーで
     `_mhrm.fit_mhrm` を実行する。反復 $b$ は `split(split(key, B)[b])` を使い、前半でデータを作り、後半で MH-RM を
     走らせるので、キーで全反復が再現する。反復は 1 つずつ推定する（MH-RM にはバッチの経路がない）。`statistic` には
     `fit_mhrm` が返す `FitResult`（対数尤度は結果の求積上）を渡す。反復の推定値には元の推定値と同じく MH-RM の
     モンテカルロ誤差が入るので、`boot_se` は MH-RM 推定量の SD。BA-EM で推定し直すと別の推定量のブートストラップに
     なり、BA-EM で推定できる（固定した節点の）モデルでしか使えず、それは MH-RM の目的（§42.1）ではない。
     2026-12-23 から、`group=` が反復に渡る（それまで多母集団の推定結果はブートストラップできなかった）。`cluster=` は
     `SpecificationError`（それまでは何も言わずに無視していた。デザインベースの反復にはウェイトが要り、MH-RM は
     ウェイトを受け付けない）。反復の対数尤度は `statistic` があるときだけ評価する。
   - **`profile_ci()`** は結果の求積上の周辺尤度（`loglik` が報告するのと同じ関数）をプロファイルし、BA-EM
     （`BAEM()`、`tol = 1e-9`、MH-RM の推定値から開始。最大値はまず推定し直す、§37.3）で最大化する。プロファイルには
     決定的な制約付きの最大値が要り、確率的な MH-RM の再推定では得られない。したがって区間はその求積上の BA-EM の
     推定結果の区間に等しい。`Quadrature.adaptive_qmc()`（6 因子以上）では節点が推定値に依存するので
     `SpecificationError`。
   - **照合（V93）。** (a) MH-RM の推定結果の `profile_ci()` が、同じ求積上の BA-EM の推定結果の `profile_ci()` と
     $10^{-6}$ 以内で一致する（2 因子の確認的 2PL、相関を含む 3 パラメタ）。(b) `validation/simulation/mhrm_bootstrap.py`：
     200 個のノンパラメトリックな MH-RM の反復を、同じ行で BA-EM でも推定する。反復の差は最大でブートストラップ SE の
     0.21 倍（RMS）、MH-RM のブートストラップ SE は BA-EM のブートストラップ SE の 0.992〜1.042 倍、Oakes SE の
     0.94〜1.15 倍。
     (c) 単体テスト：反復がその行とキーでの `fit_mhrm` に等しいこと、同じキーで同じ反復、統計量付きのパラメトリック・
     ブートストラップが動くこと。

## 43. ギブスサンプリングによるベイズ推定（試験的）

1. **範囲（決定、2026-12-03）。** データ拡大のギブスサンプラーで、受検者と項目のパラメタの同時事後分布から抽出する。
   BA-EM と MH-RM（§42）に続く 3 つ目の推定法だが、結果は標準誤差つきの点推定ではなく事後分布の標本なので、
   `fit(..., method=)` ではなく専用の入口と結果の型を持つ。まず **`flexpyirt.experimental`** 名前空間に置く。API は
   非推奨期間なしに変わりうる、README と利用者向けサイトに載せない、呼ぶと `flexpyirt.experimental.ExperimentalWarning`
   （`FlexpyirtWarning`。`flexpyirt.errors` には置かないので、利用者向けリファレンスに載せなくてよい）を出す。項目 9 の検査と外部の参照（V95）が CI で通ってから `flexpyirt.experimental` の外に出す。置く理由は、(a) MAP
   （§4.7）や固定した項目較正での推算値では得られない、受検者と項目を合わせた事後の不確かさがわかる、(b) 条件付き
   抽出は要素ごとか項目ごとなので、受検者・項目・チェーンについてベクトル化でき、アクセラレータに向く、(c) 周辺尤度の
   計算が重いモデル（MH-RM と同じく多因子）にもデータ拡大の枠組みが広がる、の 3 つ。
2. **モデル（この順に進める）。**
   - **段階 A — プロビット 2PL**（正規累積モデル、傾き・切片、1 因子、1 群）:
     $P(y_{ij}=1\mid\theta_i)=\Phi(a_j\theta_i+d_j)$。Albert（1992）のデータ拡大
     $Z_{ij}\sim N(a_j\theta_i+d_j,1)$、$y_{ij}=\mathbf 1\{Z_{ij}>0\}$ で、完全条件付き分布はすべて標準的な分布になる。
     これを試作とし、サンプラー、項目 5 の混合の工夫、診断、照合をまずここで作って確かめる。
   - **段階 B — ロジスティック 2PL / Rasch**（`TwoPL` / `Rasch` と同じモデル）。Pólya–Gamma のデータ拡大（Polson, Scott &
     Windle, 2013）: $\omega_{ij}\sim\mathrm{PG}(1,\eta_{ij})$、$\eta_{ij}=a_j\theta_i+d_j$ を与えると尤度は
     $\kappa_{ij}=y_{ij}-\tfrac12$ を使って $\eta_{ij}$ の正規型になり、受検者と項目の条件付き分布は再び正規になる。
     PG(1, c) は Polson らと同じ Devroye の交代級数による棄却法（受理率 0.999 超）を `lax.while_loop` で書く。
     級数を打ち切る近似は使わない。2PL は実装済み（`gibbs_logistic_2pl`、2026-12-03。項目 10）。Rasch も実装済み
     （`gibbs_logistic_rasch`、2026-12-04。項目 11）。
   - **段階 C** — 多因子（$\boldsymbol\theta_i\sim N(\mathbf 0,\boldsymbol\Sigma)$、確認的なパターン。相関は LKJ 事前分布と
     Metropolis で更新）、多母集団、3PL（Béguin & Glas, 2001: 当て推量の潜在指示変数で $g_j$ がベータ共役になる）、
     段階反応モデル（Albert & Chib, 1993。閾値のギブスはほとんど動かないので、閾値は Cowles, 1996 の Metropolis で
     まとめて更新）。計画は項目 12。多群（項目 13）、段階反応モデル（項目 14）、3PL（項目 15）は実装済み。
3. **事前分布と識別（段階 A）。** $\theta_i\sim N(0,1)$ で位置と尺度を固定する。$a_j\sim N(\mu_a,\sigma_a^2)$ を $a_j>0$ に
   切断（既定 $\mu_a=1$、$\sigma_a=1$）して反転 $(\theta,a)\to(-\theta,-a)$ を除く。$d_j\sim N(\mu_d,\sigma_d^2)$（既定 0、2）、
   それぞれ独立。当面はサンプラー専用の事前分布クラスを使い、`priors.py` に合わせるのは `experimental` を出る条件に含める。
4. **1 回の掃引の完全条件付き分布（段階 A）。** 観測された反応で $m_{ij}=1$、欠測で $0$ とする（欠測はどの和からも
   落ちる。その $Z_{ij}$ も抽出して捨てるので、パターンによって shape は変わらない）。
   1. $Z_{ij}\mid\cdot\sim N(\eta_{ij},1)$ を、$y_{ij}=1$ なら $(0,\infty)$、$y_{ij}=0$ なら $(-\infty,0)$ に切断。
   2. $\theta_i\mid\cdot\sim N\!\big(v_i\sum_j m_{ij}a_j(Z_{ij}-d_j),\,v_i\big)$、
      $v_i=(1+\sum_j m_{ij}a_j^2)^{-1}$。
   3. $(a_j,d_j)\mid\cdot$: 観測のある受検者での $Z_{\cdot j}$ の $(\theta_i,1)$ へのベイズ回帰で、2 変量正規
      $N(\mathbf b_j,\mathbf V_j)$、
      $\mathbf V_j^{-1}=\boldsymbol\Lambda_0+\sum_i m_{ij}\mathbf x_i\mathbf x_i^\top$、
      $\mathbf b_j=\mathbf V_j(\boldsymbol\Lambda_0\boldsymbol\beta_0+\sum_i m_{ij}\mathbf x_iZ_{ij})$、
      $\mathbf x_i=(\theta_i,1)^\top$ を $a_j>0$ に切断したもの。$a_j$ を周辺の切断正規から引き、次に $d_j\mid a_j$ を条件付き
      正規から引く。これは組の厳密な抽出である（2 回のギブスではなく 1 ブロック）。
   4. 項目 5 の混合のための移動。

   **切断正規。** `jax.random.truncated_normal` は一様乱数を $\Phi$ で写すので、遠い裾で精度がなくなる。サンプラーは
   $X\sim N(0,1)\mid X>l$ を精度が残る側の逆関数法で引く: $l<0$ なら $X=\Phi^{-1}(\Phi(l)+U\Phi(-l))$、$l\ge0$ なら
   $X=-\Phi^{-1}(U\Phi(-l))$（$U\sim\mathrm{U}(0,1)$）。どちらも float64 で $|l|\approx37$ まで正確で、$l$ はそこで切る
   （プロビットの線形予測子が 37 を超えると確率は $1-10^{-300}$）。
5. **混合（決定、2026-12-03）。** 項目 4 の素朴な掃引は 2 つの理由で混合が遅い。(i) 尤度は $(\theta,a,d)$ に
   $a_j\theta_i+d_j$ を通してだけ依存するので、$\boldsymbol\theta$ の位置と尺度は $(\mathbf a,\mathbf d)$ と打ち消し合い、
   事前分布 $\theta_i\sim N(0,1)$ でしか決まらない。掃引はこの尾根を小さな歩幅でしか進まない（長いテストでは傾きの
   自己相関が 1 に近い）。(ii) $Z$ を与えるとパラメタがほぼ決まる（情報量の多いデータ拡大。van Dyk & Meng, 2001）。
   そこで、事後分布を不変に保ちつつ尾根を一度に動く移動を加える。
   - **尾根に沿った群移動**（パラメタ拡大。Liu & Wu, 1999; Liu & Sabatti, 2000）。変換
     $$T_{\mu,s}:\ \theta_i\mapsto(\theta_i-\mu)/s,\quad a_j\mapsto a_js,\quad d_j\mapsto d_j+a_j\mu$$
     はすべての $a_j\theta_i+d_j$、したがって $Z$ と尤度を変えず、$a_j>0$ も保つ。Liu & Sabatti（2000）により、
     $g$ を $\pi(g)\propto p(T_g x)\,|J_g|\,H(dg)$（$H$ は Haar 測度）から引いて $T_gx$ に移ると $p$ は不変。1 パラメタの
     部分群を 2 つ使う。どちらも可換なので左右の Haar 測度は一致する。
     - *位置*（$s=1$。$J=1$、$H=d\mu$）:
       $\pi(\mu)\propto\prod_i\phi(\theta_i-\mu)\prod_j\phi\big((d_j+a_j\mu-\mu_d)/\sigma_d\big)$ は、精度
       $N+\sum_ja_j^2/\sigma_d^2$、平均 $\big(\sum_i\theta_i-\sum_ja_j(d_j-\mu_d)/\sigma_d^2\big)/\text{精度}$ の正規分布。
       厳密に抽出できる。
     - *尺度*（$\mu=0$。$|J|=s^{J-N}$、$H=ds/s$）:
       $\pi(s)\propto s^{J-N-1}\exp\!\big(-\tfrac{S}{2s^2}\big)\prod_j\pi_a(a_js)$、$S=\sum_i\theta_i^2$。傾きの事前分布が
       なければ $w=s^{-2}$ は $\mathrm{Gamma}\big((N-J)/2,\ S/2\big)$。これを提案分布とする独立型 Metropolis で、受理比は
       傾きの事前分布の比 $\prod_j\pi_a(a_js')/\pi_a(a_js)$ になり、傾きの事前分布がきつくなければ 1 に近い。$N>J$ が必要。
     尤度が打ち消すので移動の計算量は $O(N+J)$ で、掃引に比べればほぼ無料。
   - **部分的に周辺化した項目の更新**（van Dyk & Park, 2008）。既定（`item_step="collapsed"`）。各 $(a_j,d_j)$ を $Z$ を
     積分消去した $p(a_j,d_j\mid\boldsymbol\theta,\mathbf y)$ から引き、原因 (ii) を除く。合成した核は正しい:
     「$Z$ を引き、$\boldsymbol\theta\mid Z$ を引き、$Z$ を捨てる」と「$\boldsymbol\theta$ を与えて $Z$ について周辺化した
     分布から項目を引く」は、どちらも $p(\boldsymbol\theta,\mathbf a,\mathbf d\mid\mathbf y)$ を不変に保つ。抽出は項目ごとの
     独立型 Metropolis で、提案分布は Laplace 近似 $N(\hat{\mathbf b}_j,(-\nabla^2\ell_j)^{-1})$、
     $\ell_j=\sum_i m_{ij}\log\Phi(s_{ij}\eta_{ij})+\log\pi(a_j,d_j)$、$s_{ij}=2y_{ij}-1$。$\hat{\mathbf b}_j$ は事前分布の平均から
     始めた Newton 8 回（歩幅は長さ 1 まで）で求め、現在の値からは始めない。したがって提案分布は
     $(\boldsymbol\theta,\mathbf y)$ だけに依存し、独立型の提案分布の条件を満たす。$\ell_j$ は凹（正規事前分布つきの
     プロビット回帰）で、微分は対数尺度で計算した $\lambda=s\phi(\eta)/\Phi(s\eta)$ を使う: $\partial_\eta=\lambda$、
     $\partial^2_\eta=-\lambda(\lambda+\eta)$。$a_j\le0$ の提案は棄却する。2026-12-15 から、提案はこの正規分布と $t_4$ の防御的混合である（項目 24）。`item_step="augmented"` は項目 4.3 の厳密な抽出を使う。

     **測定（2026-12-03。`studies/gibbs_mixing.py` の既定: $N=2000$、$J=10$、傾き 0.6〜1.8、4 チェーン × ウォーム
     アップ 1,000 回の後 2,000 抽出、CPU、コンパイル済みの実行で計測）。** 傾き / 切片の bulk ESS の最小、$\hat R$ の最大、
     秒あたり ESS の最小:

     | 項目の更新 | 位置 | 尺度 | ESS $a$ | ESS $d$ | $\hat R$ | 秒 | ESS/秒 |
     |---|---|---|---|---|---|---|---|
     | augmented | – | – | 54 | 51 | 1.067 | 14.2 | 3.6 |
     | augmented | ✓ | – | 53 | 54 | 1.068 | 13.9 | 3.8 |
     | augmented | – | ✓ | 56 | 51 | 1.065 | 14.0 | 3.7 |
     | augmented | ✓ | ✓ | 55 | 54 | 1.064 | 14.0 | 3.9 |
     | asis | – | – | 48 | 45 | 1.085 | 16.1 | 2.8 |
     | asis | ✓ | ✓ | 49 | 48 | 1.066 | 15.6 | 3.1 |
     | collapsed | – | – | 7 | 5 | 2.315 | 45.9 | 0.1 |
     | collapsed | ✓ | ✓ | 1,005 | 1,267 | 1.003 | 46.0 | 21.8 |

     拡大掃引では、最悪の項目（傾き 1.7 付近）は移動の有無にかかわらず ESS 55 前後にとどまる。そこでは原因 (ii) が
     支配的である（位置の移動で切片の ESS の中央値は約 3 倍になる）。群移動*なし*の周辺化した項目の更新はずっと悪い。
     (ii) がなくなると尾根 (i) が律速になり、$\boldsymbol\theta$ を与えた項目の抽出では尾根に沿って動けないため。両方を
     合わせると、素朴な掃引に比べて抽出あたりの ESS で約 20 倍、秒あたりで 6 倍になる（Newton のため 1 回の掃引は
     3.2 倍かかる。項目の受理率 0.98、尺度の受理率 0.97）。2 つの工夫は補い合うので、既定で両方を使う。
   - **織り込み（ASIS; Yu & Meng, 2011）**、`item_step="asis"`（2026-12-03 実装）。拡大した項目の抽出（十分なデータ拡大
     $Z$）の後に、項目パラメタにかかわらず $N(0,1)$ に従う補助的なデータ拡大 $\varepsilon_{ij}=Z_{ij}-a_j\theta_i-d_j$ を
     与えて項目をもう一度引く。$\varepsilon$ と $\boldsymbol\theta$ を与えると
     $p(a_j,d_j\mid\varepsilon,\boldsymbol\theta,\mathbf y)\propto\pi(a_j,d_j)\prod_i
     \mathbf 1\{s_{ij}(a_j\theta_i+d_j+\varepsilon_{ij})>0\}$ で、現在の値を含む凸多角形に制限した事前分布になる。1 回の
     ギブスで $a_j\mid d_j$ と $d_j\mid a_j$ を、実行可能な区間に切断した事前分布から引く（両側切断正規は精度が残る側の
     逆関数法）。項目を与えると $(Z,\varepsilon)$ は全単射で、$p(\varepsilon\mid a,d)$ は項目に依存しないので、
     $\varepsilon$ を固定した $(a_j,d_j)$ の更新は同時事後分布を不変に保つ。同時分布の検定は移動の有無どちらでも通る。
     **予想した限界を確認:** 多角形の幅は観測のある $N$ 人の余白 $|a_j\theta_i+d_j+\varepsilon_{ij}|$ の最小で決まり
     $O(1/N)$、事後分布の幅は $O(1/\sqrt N)$ なので、$N$ が大きいほど補助的な更新は動かない。
     `studies/gibbs_mixing.py` での測定（傾きの ESS の最小。両方の移動つき）:

     | $N$ | augmented | asis | collapsed | ESS/秒 augmented / asis / collapsed |
     |---|---|---|---|---|
     | 50 | 221 | 518 | 1,359 | 176 / **382** / 302 |
     | 200 | 119 | 220 | 1,588 | 49 / 79 / **163** |
     | 2,000 | 55 | 49 | 1,005 | 3.9 / 3.1 / **21.8** |

     ASIS は小さな $N$ で傾きの ESS を 2 倍にし、$N=50$ では秒あたりで最も速い（1 回の掃引は拡大掃引とほぼ同じで、
     周辺化した更新の 3 分の 1）が、大きな $N$ では役に立たない。既定は `"collapsed"` のまま。位置・尺度の尾根に沿った
     受検者と項目の織り込みは、群移動がすでに行っている（Yu & Meng, 2011 は、群から作った補助的なデータ拡大による
     ASIS を PX-DA や Liu & Sabatti の移動と関係づけている）。
   - **項目ブロックの HMC**（決定、2026-12-04）、`item_step="hmc"`、比較用。受検者は共役の抽出のままにし、続いて各項目の組を、
     周辺化した更新と同じ条件付き分布の上での 1 回のハミルトニアン・モンテカルロ（HMC）の遷移（Neal, 2011）で更新する。
     1 群・1 因子の 2PL（`gibbs_probit_2pl`、`gibbs_logistic_2pl`）だけで、`item_step="hmc"` に `group=` か `factors=` を
     渡すと `SpecificationError`。
     - *目標分布。* データ拡大（$Z$ または $\omega$）を積分消去した $p(a_j,d_j\mid\boldsymbol\theta,\mathbf y)\propto
       \exp\ell_j(a_j,d_j)$。$\ell_j=\sum_im_{ij}\log F(s_{ij}\eta_{ij})+\log\pi(a_j,d_j)$、$F=\Phi$ またはロジスティック関数で、
       周辺化した更新がすでに評価している関数である。そこと同じく、「データ拡大と $\boldsymbol\theta$ を引き、データ拡大を捨てる」
       と「$\boldsymbol\theta$ を与えてデータ拡大について周辺化した分布から項目を更新する」がそれぞれ事後分布を不変に保つので、
       核は正しい。
     - *変換。* HMC は $u_j=\log a_j$ とした $x_j=(u_j,d_j)$ の上で動かすので、切断 $a_j>0$ は消える。目標は
       $\ell_j(e^{u_j},d_j)+u_j$ で、最後の項は対数ヤコビアン（切断した傾きの事前分布の正規化定数はパラメタによらない）。
       勾配は $\ell_j$ の自動微分による（$\sum_j$ の `jax.grad`。$\boldsymbol\theta$ を与えると項目は独立なので、1 回の逆伝播で
       $J$ 個の勾配がすべて得られる）。
     - *変種: NUTS ではなく軌道長固定の HMC。* 各項目の目標は 2 次元でほぼ正規（$\ell_j$ は $(a_j,d_j)$ について凹）なので、
       相関を消す軌道長は前もって分かる。4 分の 1 周期、白色化した単位で $\pi/2$ である。NUTS（Hoffman & Gelman, 2014）は
       その長さを見つけるのに木の倍増を費やし、`vmap` の下ではすべての項目が最も深い木を待つことになる。リープフロッグの
       ステップ数は $L_j=\mathrm{clip}(\mathrm{round}((\pi/2)/\epsilon_j),1,32)$ とし、各掃引で状態と独立に引いた係数
       $\mathrm U(0.9,1.1)$ でステップ幅を揺らして、厳密な周期性を壊す（Neal, 2011）。掃引ごとに項目あたり
       1 回の HMC 遷移を行い、項目は足並みをそろえて進める（$\max_jL_j$ までの `while_loop` で、$L_j$ を過ぎた項目はマスクで
       止める）。エネルギーが有限でなければ棄却する。これは flexpyirt の中で JAX で書く（BlackJAX と NumPyro は実行時の
       依存関係ではない）。
     - *計量。* 運動エネルギーには項目ごとに密な $2\times2$ の計量を使い、白色化で適用する。$x_j=\mathbf L_jz_j$、
       $\mathbf L_j\mathbf L_j^\top$ が計量の逆行列で、運動量は $N(0,\mathbf I)$。この更新が目標とするのは
       $\boldsymbol\theta$ を与えた*条件付き*分布だが、ウォームアップの抽出の標本共分散（Stan の選択。Betancourt, 2017）が
       推定するのは*周辺*事後分布で、位置・尺度の尾根に沿って、移動の有無で変わる分だけ広い。そこで計量の逆行列は曲率から
       適応させる。現在の状態での $\mathbf P_j=\mathbf D_j(-\nabla^2\ell_j)\mathbf D_j$、$\mathbf D_j=\mathrm{diag}(a_j,1)$
       （周辺化した更新の $(a,d)$ でのヘッセ行列を、1 階微分の項を除いて $(u,d)$ に写したもので、常に正定値）の、遅い窓での
       平均の逆行列である。
     - *適応はウォームアップ中だけ。* 項目ごと・チェーンごとに行う。掃引 $[0,0.75W)$（$W$ = `n_warmup`）は、現在の状態での
       $\mathbf P_j$ を掃引ごとに計算し直して白色化する。掃引 $[0.15W,0.75W)$ ではそれを累積もする。$0.75W$ で計量を
       累積した平均の逆行列に固定し、双対平均化をやり直す。全体を通して、ステップ幅は Hoffman & Gelman（2014, Algorithm 5。
       目標の受理率 $\delta=0.8$、$\gamma=0.05$、$t_0=10$、$\kappa=0.75$、$\mu=\log(10\epsilon_0)$、$\epsilon_0=1$）の
       双対平均化に従い、受理確率 $\min(1,e^{-\Delta H})$（エネルギーが有限でなければ 0）を使う。ウォームアップの後は、
       ステップ幅を平均した反復 $\exp\bar x$ に、計量を累積したものに固定する。**適応はウォームアップの後で止めなければ
       ならない。** ステップ幅や計量がチェーンの履歴に依存する核はマルコフでなく、事後分布を不変に保つとは限らない
       （特に、ウォームアップでの掃引ごとの曲率による計量は現在の $(a_j,d_j)$ に依存し、正しい固定の計量ではない）。
       残すのはウォームアップ後の抽出だけなので、残るチェーンは調整を固定した正しい MCMC である。`GibbsResult.settings` は、
       適応したステップ幅（`hmc_step_size`、チェーン × 項目）とリープフロッグのステップ数（`hmc_leapfrog_steps`）を報告する。
       適応にはウォームアップが要るので、`item_step="hmc"` は `n_warmup >= 20` を要求する。
     - *群移動。* 周辺化した更新と同じく、$\boldsymbol\theta$ を与えた項目の更新の後に位置と尺度の移動を行う。移動は HMC の
       遷移の間で $(a_j,d_j)$ を変えるが、それ自体で事後分布を不変に保つので問題ない。ウォームアップの後の調整は移動に依存しない。
     - *見込み。* HMC が目標とするのは周辺化した更新と同じ条件付き分布で、それはほぼ正規であり、ラプラス近似の独立提案が
       すでに受理率約 0.98 で引いている。したがって HMC は掃引あたりで周辺化した更新より良く混合することはない。尾根 (i) は
       $(\boldsymbol\theta,\mathbf a,\mathbf d)$ の同時の空間にあり、$\boldsymbol\theta$ を与えた項目の更新はそれを越えられない。
       群移動がなければ、HMC は移動なしの周辺化した更新と同じくらい遅いはずで、ESS の向上はすべて移動から来るはずである。
     - *検証。* ステップ幅と計量を固定した（適応後と同じ形の）同時分布の検定を、両方のリンクで、両方の移動の有無について行う
       （2026-12-04: $|z|$ の最大 1.8）。対数ヤコビアンを落とすと失敗する（$a$ の平均で $z=-104$）。事後平均と事後 SD が、
       周辺化した更新と差の 4 MCSE 以内で一致する。既存の項目の更新は、どのリンク・項目の更新・移動の組でもビット単位で
       同じ抽出を与える（HMC の掃引は `_gibbs_hmc.py` の別の関数）。

     **測定（2026-12-04、`studies/gibbs_mixing.py --item-steps collapsed,hmc`、ほかは既定値: $J=10$、1,000 回の
     ウォームアップの後 4 チェーン × 2,000 抽出、CPU）。** この共有 VM での時間は実行ごとに約 ±20% ばらつき、さらにこれらは
     ほかのセッションの処理でロードアベレージが約 8（プロビット $N=2000$）、17–23（ロジット $N=2000$）、9–17（$N=200$）の
     ときに走った。掃引あたりの ESS は負荷によらないが、秒は負荷による。ロジット $N=2000$ の秒は行どうしで比べられない
     （同じ HMC の核が移動なしで 274 秒、移動ありで 427 秒かかった）。

     | リンク | $N$ | 項目の更新 | 位置 | 尺度 | ESS $a$ | ESS $d$ | $\hat R$ | 秒 | ESS/秒 |
     |---|---|---|---|---|---|---|---|---|---|
     | probit | 2,000 | collapsed | – | – | 7 | 5 | 2.315 | 52.0 | 0.1 |
     | probit | 2,000 | collapsed | ✓ | ✓ | 1,005 | 1,267 | 1.003 | 59.7 | 16.8 |
     | probit | 2,000 | hmc | – | – | 959 | 761 | 1.011 | 32.8 | 23.2 |
     | probit | 2,000 | hmc | ✓ | ✓ | 1,018 | 1,451 | 1.004 | 33.7 | 30.2 |
     | logit | 2,000 | collapsed | – | – | 1,479 | 1,018 | 1.007 | 256.7 | 4.0 |
     | logit | 2,000 | collapsed | ✓ | ✓ | 1,618 | 2,246 | 1.002 | 228.8 | 7.1 |
     | logit | 2,000 | hmc | – | – | 1,516 | 1,175 | 1.006 | 274.2 | 4.3 |
     | logit | 2,000 | hmc | ✓ | ✓ | 1,628 | 2,247 | 1.005 | 426.9 | 3.8 |
     | probit | 200 | collapsed | – | – | 1,278 | 445 | 1.012 | 18.5 | 24.0 |
     | probit | 200 | collapsed | ✓ | ✓ | 1,588 | 3,281 | 1.005 | 19.1 | 83.2 |
     | probit | 200 | hmc | – | – | 1,612 | 461 | 1.010 | 10.2 | 45.2 |
     | probit | 200 | hmc | ✓ | ✓ | 1,668 | 4,408 | 1.004 | 10.7 | 155.8 |
     | logit | 200 | collapsed | – | – | 2,180 | 975 | 1.005 | 40.1 | 24.3 |
     | logit | 200 | collapsed | ✓ | ✓ | 2,262 | 4,453 | 1.002 | 43.8 | 51.6 |
     | logit | 200 | hmc | – | – | 3,006 | 1,382 | 1.003 | 39.4 | 35.1 |
     | logit | 200 | hmc | ✓ | ✓ | 2,860 | 5,277 | 1.001 | 34.5 | 82.8 |

     適応した調整: ステップ幅は白色化した単位で約 0.9–1.0、項目あたりのリープフロッグは 1–2 ステップ、項目の受理率 0.88。
     **上の見込みはプロビットの $N=2000$ では外れた。** 群移動なしで、周辺化した更新が ESS 7 で止まるところ、HMC は ESS 959
     に達する。$\boldsymbol\theta$ を保存すると、HMC は尾根に沿って自分で動いている（$\bar\theta$ の bulk ESS 90、
     $\mathrm{sd}(\theta)$ の bulk ESS 298 に対し、周辺化した更新は 5 と 6。周辺化した更新のチェーンは一致せず、$\bar\theta$ の
     チェーン平均は $-0.25$ から $0.00$）。軌道を長くすると良くなる（リープフロッグ 1 ステップ、約 1.0 rad: ESS $a$ 546。
     1.8 rad: 827。2.4 rad: 1,029）ので、4 分の 1 周期を越える軌道の負に相関した提案（過緩和。Neal, 1998）を示唆するが、
     1 ステップ（正の相関）でも周辺化した更新よりはるかに良いので、それだけでは説明がつかない。ここでは解決していない。
     ロジットと $N=200$ では、移動なしの周辺化した更新も止まらず、2 つの更新の差は実行ごとのばらつきの範囲にある。
     両方の移動つき（既定）では、2 つの掃引あたりの ESS はほぼ同じ。プロビットでは HMC の方が掃引が安い（勾配 1–2 回に対し
     ニュートン 8 ステップ）ので、プロビットではどちらの $N$ でも秒あたり ESS が約 1.8 倍になる。ロジットでは掃引の時間の
     大半は Pólya–Gamma の抽出で、上の時間からは結論が出ない。

     **判定。** HMC は正しい代替だが、置き換えではない。既定の移動つきでは `"collapsed"` と同じ掃引あたりの ESS を与え、
     秒あたりで得をするのは、項目の更新が掃引の大きな部分を占めるプロビットだけである。既定は `"collapsed"` のまま。
     `"hmc"` は、ラプラス近似を必要としない（条件付き分布が正規から遠い項目モデルにも広げられる）ことと、移動なしでより
     頑健であることから、試験的な選択肢として残す。移動なしの周辺化したプロビットの更新が $N=2000$ で止まる理由は未解決とする。

   効果は仮定せずに測る。`studies/gibbs_mixing.py` が、傾き・切片・$\theta$ の bulk / tail ESS を秒あたりと掃引あたりで、
   各移動の有無について報告する。どの変種も、ベンチマークに数える前に項目 9 の同時分布の検定を通すこと。
6. **JAX での実装。** 1 回の掃引は純粋関数 `(key, state, data, prior) -> state`、`state = (theta, a, d)`（$Z$ は各掃引の
   最初に引き、持ち越さない）。ウォームアップと抽出は 2 つの `lax.scan`。チェーンは分割したキーと散らした初期値
   （$d_j$ は観測された正答率から、$a_j=1$、$\theta_i=0$ をチェーンごとに揺らす）について `vmap` する。scan は
   `thin` 回の掃引ごとに $(\mathbf a,\mathbf d)$ を出力する。$\boldsymbol\theta$（チェーンあたり $N\times$ 抽出数）は carry に
   Welford 法の平均と分散を持ち、全抽出は `store_theta=True` のときだけ保存する。データは欠測をマスクした反応行列で、
   shape は固定。同じプラットフォームでは、推定はデータ・設定・キーの決定的な関数になる。
7. **結果（`GibbsResult`）。** 形 (チェーン, 抽出, 項目) の抽出 `a`・`d`、$\theta$ の事後平均と事後 SD、任意で $\theta$ の
   抽出、尺度移動と周辺化した項目の更新の受理率、設定とキー。`summary()` はパラメタごとの DataFrame で、平均、SD、2.5/50/97.5% 分位点、
   平均の MCSE、順位正規化した分割 $\hat R$、bulk / tail ESS を返す。
   **ArviZ（決定、2026-12-04）。** `GibbsResult.to_inference_data()` が抽出を ArviZ に変換する。
   - *依存。* ArviZ は任意依存 `flexpyirt[arviz]`（`arviz>=0.20`）で、`polars`・`plot` と並べる。CI でテストが走るよう
     `dev` グループにも入れる。uv では `uv add "flexpyirt[arviz]"`。メソッドの中でだけ import するので
     `import flexpyirt` には要らない。ないときは `MissingDependencyError`（`flexpyirt.plotting` と同じ形）を投げ、
     任意依存の名前を示す。
   - *入れ物。* ArviZ 1.0 は `az.InferenceData` を同じグループを持つ `xarray.DataTree` に置き換えた。メソッドは
     グループごとの `xarray.Dataset` を自分で作り（xarray はどの ArviZ にも付いてくる）、ArviZ 0.x では
     `az.InferenceData(...)`、1.x では `xarray.DataTree.from_dict(...)` を返す。版で変わるのは包む 1 行だけで、
     `az.from_dict` は 2 つの版でシグネチャが違うので使わない。名前は 1.x も使っている ArviZ の「InferenceData schema」に従う。
   - *`posterior`*。どの変数も先頭の次元は `("chain", "draw")`（座標 `0..`）。`a` は `("item",)`、因子があれば
     `("item", "factor")`（Rasch モデルでは傾きが 1 に固定なので入れない）。`d` は `("item",)`、段階反応モデルでは
     `("item", "threshold")`。3PL の `g` は `("item",)`（因子つきでも同じ。§43.18）。Rasch モデルの `latent_sd` は `()`。`group_mean`・`group_sd` は
     `("group",)`、因子があれば `("group", "factor")`。`factor_correlation` は `("factor", "factor_other")`、相関のある因子と
     多群では `("group", "factor", "factor_other")`（§43.19）。探索的モデルの `loadings` は `("item", "factor")`、
     `communality` は `("item",)`（§43.17）。`theta` は
     `("person",)` か `("person", "factor")` で、保存したとき（`store_theta=True`）だけ（$\theta$ のプールした平均と SD は
     抽出ではないので結果に残す）。座標: `item` は項目名、`factor` と `factor_other` は因子名、`group` は群のラベルを文字列にした
     もの（`summary()` と同じく基準群が先頭）、`threshold` は `1..max K - 1`（mirt の `d1`、`d2`、...）、`person` は
     `0..N-1`（回答行列の行）。変換はフィールド名から、軸の数ごとに 1 つずつある後ろの次元の候補（合うものを使う）への 1 つの表で決まるので、
     `GibbsResult` の新しいフィールドは 1 行で足せる。この決定の後に入った探索的モデル、当て推量つきの因子、相関のある因子の
     多群に要ったのは、`loadings`・`communality` と群つきの `factor_correlation` の項目だけだった。
   - *パディングと固定値。* 項目の最後の閾値より先の閾値は結果と同じく NaN にする。存在しない値であり、NaN なら長方形の
     `("item", "threshold")` 変数のままにできる（長さの揃わない別々の変数 `d1`、`d2`、... では項目ごとに引けない）。
     ArviZ の要約ではその行が NaN になり、利用者は `dropna()` で落とせる。モデルが固定した値は NaN にせず値のまま残す:
     確認的パターンで 0 に固定した傾きと、基準群の平均 0・SD 1。`a`・`theta` や群のパラメタを配列として使えるようにするため。
     ArviZ でのその $\hat R$ は NaN になる。パターンとカテゴリ数は `constant_data` に入れる: `slope_mask`
     `("item", "factor")`（bool）と `n_categories` `("item",)`。
   - *`sample_stats`*。チェーンごとの値しかない（抽出ごとの統計量はない）ので、変数の次元は `("chain", "draw")` ではなく
     `("chain",)`: `scale_acceptance`、`item_acceptance`、あれば `group_sd_acceptance` と `correlation_acceptance`。
     `item_step="hmc"` ではさらに `hmc_step_size` と `hmc_leapfrog_steps`（`("chain", "item")`）。ArviZ がこのグループから
     読むのは名前の決まった抽出ごとの変数（`diverging`、`energy`）だけなので、ほかの変数は害にならない。
   - *`attrs`*（すべてのグループ）: `created_at`（UTC、ISO 8601）、`inference_library` `"flexpyirt"`、
     `inference_library_version`、スカラーの設定（`model`、`link`、`n_warmup`、`n_draws`、`thin`、`item_step`、
     `location_move`、`scale_move`、`n_groups`、`n_factors`、`correlated`、あれば `guessing_step`。netCDF には真偽値の
     属性がないので真偽値は 0/1）、事前分布を `prior_<フィールド>`（`prior_slope_mean`、...）。キーは結果が持たないので入れない。
   - *確認。* テストは変種ごとに往復した値を結果の配列と比べ、`az.rhat`・`az.ess`・`az.summary` を項目 8 の診断と比べる
     （相対 1e-6）。ArviZ がなければスキップする（`pytest.importorskip`）。ここで見つけた ArviZ の tail ESS の 2 つの違いは、
     どちらの側の誤りでもない: (a) ArviZ 1.x は tail の分位点を `rcParams["stats.ci_prob"]`（既定 0.89、つまり 11% と 89%
     の分位点）から取る。Vehtari et al.（2021）、R `posterior` 1.8、ArviZ 0.x と `summary()` は 5% と 95%。`stats.ci_prob`
     を 0.95 にする（または `az.ess(..., method="tail", prob=(0.05, 0.95))`）と一致する。(b) 上側の分位点で ArviZ は
     $x\le q$、`posterior`（と項目 8）は $x\ge q$ を数える。抽出に同じ値が繰り返されるとき、つまりメトロポリスの提案が
     棄却された後（周辺化した項目の更新・HMC の項目の更新・尺度移動）に違いが出る。そのため一致のテストは項目にメトロポリスの
     更新を使わない実行で比べる。項目 8 は外部の参照である `posterior` の約束に従ったままにする。
8. **診断。** Vehtari, Gelman, Simpson, Carpenter & Bürkner（2021）の順位正規化した分割 $\hat R$（bulk と折り返しの
   大きいほう）と bulk / tail ESS。ESS は FFT による自己相関と Geyer（1992）の初期単調列から、jit の外の NumPy で
   計算する。R の参照は `posterior` パッケージ（`rhat`、`ess_bulk`、`ess_tail`）に固定した配列を渡したもの。
9. **照合（V95）。** mirt に MCMC はないので、正しさを 3 通りで示す。
   - **同時分布の検定**（Geweke, 2004, "getting it right"）: パラメタを与えてモデルから $\mathbf y$ を引くことと、
     $\mathbf y$ を与えて 1 回掃引することを交互に繰り返すと、パラメタは事前分布に従うはずである。$a_1$、$d_1$、
     $\theta_1$ の平均と分散を事前分布のものと（ESS から求めた）モンテカルロ標準誤差の 4 倍以内で比べ、間引いた抽出で
     Kolmogorov–Smirnov 検定もする。回収の研究では見つからない条件付き分布の誤りや、群移動のヤコビアンの誤りを
     見つけられる。素朴な掃引と、混合の移動それぞれについて行う。
   - **外部の事後分布。** 段階 A は `MCMCpack::MCMCirt1d`（Albert のサンプラー。その $z=-\alpha_j+\beta_j\theta_i+e$ は
     $a_j=\beta_j$、$d_j=-\alpha_j$ に対応し、事前分布 $N_2((0,1),\operatorname{diag}(4,1))$ は切断 $a_j>0$ を除いてこちらと同じ。
     データが切断から遠いので影響しない。傾きの抽出の最小は 0.27）と比べる。R の 4 チェーン × 200,000 反復と、こちらの
     4 × 5,000 抽出で、すべての項目の事後平均と事後 SD が差の MCSE の 4 倍以内、すべての受検者が 4.5 倍以内（2026-12-03:
     項目の最大 2.0、500 人で最大 3.0。$|z|$ の平均 0.8 は標準正規と同じ）。段階 B のうち Rasch は NumPyro の NUTS と比べ（V95g、項目 11）、
     ロジスティック 2PL も NumPyro の NUTS と比べる（V95i、項目 10）。
     項目 8 の診断は固定した配列で R の `posterior` と一致する（V95b）。
   - **回収と確認**: シミュレーションデータで生成パラメタを回収すること、$N$ が大きいときロジスティックモデルの事後
     平均が `fit()` の MML 推定値に近づくこと（項目 20: `fit()` にあるモデルごとに、平均と SD を `fit()` の推定値と
     SE と比べる）。
10. **段階 B: ロジスティック 2PL（2026-12-03 実装）。** `gibbs_logistic_2pl(responses, *, key, ...,
    item_step="collapsed" | "augmented")` は `gibbs_probit_2pl` と同じ引数を取り（`"asis"` はない。下記）、
    `settings["link"] == "logit"` の `GibbsResult` を返す。事前分布と識別はロジットの尺度で項目 3 と同じ。
    - **両リンクで 1 つのカーネル。** どちらのデータ拡大でも $\eta_{ij}$ の尤度は、重み $w_{ij}$ と擬似応答 $u_{ij}$ を
      持つ正規型になる。プロビットは $w=1$、$wu=Z$、ロジットは $w=\omega_{ij}\sim\mathrm{PG}(1,\eta_{ij})$、
      $wu=\kappa_{ij}=y_{ij}-\tfrac12$。すべての和に $m_{ij}$ を掛けて、$\theta_i\mid\cdot\sim N\big(v_i\sum_jm_{ij}a_j
      (\kappa_{ij}-\omega_{ij}d_j),v_i\big)$、$v_i=(1+\sum_jm_{ij}\omega_{ij}a_j^2)^{-1}$。項目のブロックは項目 4.3 の
      重み付き回帰で、$\mathbf V_j^{-1}=\boldsymbol\Lambda_0+\sum_im_{ij}\omega_{ij}\mathbf x_i\mathbf x_i^\top$、
      $\mathbf b_j=\mathbf V_j(\boldsymbol\Lambda_0\boldsymbol\beta_0+\sum_im_{ij}\kappa_{ij}\mathbf x_i)$。プロビットの
      サンプラーは $w=1$ の場合にあたり、1 つの掃引関数を静的なフラグで切り替えて両方に使う。
    - **混合の工夫。** 項目 5 の群移動は事前分布の項にしか触れない（尤度は打ち消し合う）ので、そのまま使える。周辺化した
      項目の更新はロジスティックの対数尤度 $\ell_j=\sum_im_{ij}\log\sigma(s_{ij}\eta_{ij})+\log\pi(a_j,d_j)$（凹）を使い、
      $\partial_\eta=y-\sigma(\eta)$、$\partial^2_\eta=-\sigma(\eta)(1-\sigma(\eta))$。残り（事前平均からの Newton 法、
      独立 Metropolis）は項目 5 と同じ。ASIS は提供しない。$\omega$ には項目の更新を簡単に保つ補助的な対応物がない
      （プロビットの補助的な残差に当たるものが PG の表現にはない）。
    - **PG(1, c) のサンプラー**（`experimental/_polya_gamma.py`）。BayesLogit と同じ Devroye の方法（`draw_like_devroye`、
      `rtigauss`、`mass_texpon`、`a(n, x)`、$t=0.64$）: $z=|c|/2$ として、$(t,\infty)$ の指数の裾（確率 `mass_texpon`）か
      $(0,t)$ に切断した $\mathrm{IG}(1/z,1)$ から $X$ を提案し、交代級数で受理し、$X/4$ を返す。要素ごとのループは
      `vmap` と相性が悪い（入れ子の `while_loop` は最も遅い要素が終わるまで全分岐を回す）ので、サンプラーは
      **要素ごとに段階（提案 / 切断 IG / 級数の判定 / 完了）を持つ、配列上の 1 つの `lax.while_loop`** にした。各反復で
      全要素の一様乱数を 1 ブロック引き、提案中の要素は指数の裾か切断 IG を選ぶ。切断 IG は 4 回の試行を同時に行って
      最初に受理されたものを取り（マスク `ok & (cumsum(ok) == 1)` で選ぶ。`argmax` と gather より速い）、級数の判定は
      6 項を同時に評価して最初に決まった項で止まる。切断 IG の試行がすべて失敗した要素は**切断 IG の段階に留まる**。
      最初の版は 2 つの提案の選択に戻っていたため、混合が指数の裾に偏り、抽出に偏りが出た（$c=2.5$ で平均の
      $z=8.6$）。BayesLogit は `rtigauss` の中でループする。2〜3 反復で全要素が終わり、20,000 個の抽出は CPU 2 コアで
      17 ms（`vmap` 下の入れ子のループでは 97 ms）。
    - **照合。** PG の抽出は BayesLogit 2.4 の `rpg` と一致する（V95d: $c\in\{0,0.5,1.5,3,6,15\}$ で $10^6$ 個の参照の
      抽出の 11 分位点における経験分布関数が $|z|<4$。最大 2.8）。厳密な平均、分散、ラプラス変換
      $E e^{-s\omega}=\cosh(c/2)/\cosh\sqrt{c^2/4+s/2}$ とも、$c$ が 0〜40 で MCSE の 4.5 倍以内。同時分布の検定（項目 9）は
      素朴なロジスティックの掃引と、両方の移動を付けた周辺化した更新で通り、シミュレーションデータを回収し、2 つの
      項目の更新は事後平均で一致する。事後分布を NumPyro の NUTS と比べる（V95i、2026-12-04。R でなく NumPyro を使う理由は
      項目 11）: 同じモデルと事前分布、500 人、生成した傾きが 0.8〜2.5 の 8 項目、欠測 5%。NUTS は 4 チェーン × 25,000 抽出
      （発散なし、$\hat R$ の最大 1.0002、bulk ESS の最小 52,000。傾きの抽出の最小は 0.04 で、両方のサンプラーが 0 での
      切断に届く）、ギブスは 4 × 5,000 抽出（周辺化した更新、両方の移動）。すべての $a_j$ と $d_j$ の平均と SD が差の
      MCSE の 4 倍以内（最大 2.4）、すべての受検者が 4.5 倍以内（最大 3.5）、受検者の $z$ の二乗平均は 1.09。
    - **実測**（`studies/gibbs_mixing.py --link logit`。項目 5 のプロビットの設定で、生成した傾きと切片を 1.7 倍）:

      2026-12-04 に測定。$J=10$、4 チェーン × ウォームアップ 1,000 回の後 2,000 抽出、コンパイル済みの実行で計測。CPU は
      Linux ホスト（Intel Xeon 2.80 GHz、16 vCPU）で、プロビットの表とは別の機械なので、秒はこの表の中でだけ比べられる。
      ホストは共有の VM で、同じ変種を繰り返し実行すると秒は約 ±20% ばらついた（ESS と $\hat R$ はシードで決まる）。
      傾き / 切片の bulk ESS の最小、$\hat R$ の最大、秒あたり ESS の最小。$N=2000$:

      | 項目の更新 | 位置 | 尺度 | ESS $a$ | ESS $d$ | $\hat R$ | 秒 | ESS/秒 |
      |---|---|---|---|---|---|---|---|
      | augmented | – | – | 242 | 243 | 1.020 | 216.8 | 1.1 |
      | augmented | ✓ | – | 244 | 269 | 1.021 | 226.1 | 1.1 |
      | augmented | – | ✓ | 254 | 244 | 1.020 | 266.1 | 0.9 |
      | augmented | ✓ | ✓ | 252 | 268 | 1.019 | 241.2 | 1.0 |
      | collapsed | – | – | 1,479 | 1,018 | 1.007 | 246.3 | 4.1 |
      | collapsed | ✓ | ✓ | 1,618 | 2,246 | 1.002 | 246.6 | 6.6 |

      $N=200$（設定は同じ）:

      | 項目の更新 | 位置 | 尺度 | ESS $a$ | ESS $d$ | $\hat R$ | 秒 | ESS/秒 |
      |---|---|---|---|---|---|---|---|
      | augmented | – | – | 734 | 955 | 1.006 | 28.0 | 26.2 |
      | augmented | ✓ | – | 718 | 1,640 | 1.007 | 28.3 | 25.4 |
      | augmented | – | ✓ | 825 | 956 | 1.007 | 28.4 | 29.1 |
      | augmented | ✓ | ✓ | 771 | 1,673 | 1.006 | 28.4 | 27.1 |
      | collapsed | – | – | 2,180 | 975 | 1.005 | 31.6 | 30.8 |
      | collapsed | ✓ | ✓ | 2,262 | 4,453 | 1.002 | 32.1 | 70.4 |

      周辺化した更新の項目の受理率は 0.973（$N=2000$）と 0.928（$N=200$）、尺度の受理率は 0.80 と 0.50。$N=2000$ で
      プロビットのサンプラー（項目 5: 両方の移動つきの周辺化した更新で ESS 1,005 / 1,267、$\hat R$ 1.003、21.8 ESS/秒）と
      比べると、ロジスティックは抽出あたりの ESS が多い（1,618 / 2,246、$\hat R$ 1.002）が、秒あたりでは少ない（6.6。
      別のホスト）。PG の抽出が掃引の費用の大半を占めるため、ここでは拡大掃引と周辺化した更新の掃引がほぼ同じ時間で、
      プロビットの表の 3.2 倍の差がない。プロビットの表との違いは 2 つ。素朴な拡大掃引の混合が約 4.5 倍よい（ESS 242 と
      54）ことと、群移動なしの周辺化した更新が収束する（$\hat R$ 1.007 と 2.315）こと。それでも移動は切片の ESS を
      $N=2000$ で 2 倍、$N=200$ で 4 倍にするので、既定はプロビットのサンプラーと同じにする。

11. **段階 B: Rasch（決定と実装、2026-12-04）。** `gibbs_logistic_rasch(responses, *, key, ...,
    item_step="collapsed" | "augmented")` は `gibbs_logistic_2pl` と同じ引数を取り、`settings["model"] == "rasch"` の
    `GibbsResult` を返す。
    - **パラメタ化（決定）。** §4.5 の識別による `Rasch` のモデル: $P(y_{ij}=1\mid\theta_i)=\sigma(\theta_i+d_j)$、傾きは 1 に
      固定、$\theta_i\sim N(0,\tau^2)$ で潜在 SD $\tau$ は自由、平均は 0 に固定。このモデルを与えるベイズのパラメタ化は 2 つ
      ある。(a) *中心化*: $\theta_i\mid\tau\sim N(0,\tau^2)$ とし、$\tau^2$ を逆ガンマの条件付き分布から抽出する。
      (b) *非中心化（共通の傾き）*: $\theta_i=\tau z_i$、$z_i\sim N(0,1)$ とすると $P=\sigma(\tau z_i+d_j)$ は傾きがすべて
      $\tau$ の 2PL になる。$\tau$ の事前分布が同じなら事後分布も同じ。**(b) を採る。** サンプラーは共通の傾き $a=\tau$
      を 1 つ持つ 2PL を回し、各抽出を Rasch のパラメタ化で返す: $\tau=a$、$\theta_i=a z_i$、$d_j$ はそのまま
      （$a z_i+d_j=\theta_i+d_j$）なので、返す抽出は Rasch の事後分布からの厳密な抽出になる。理由: (1) 共通の掃引に
      そのまま乗る。状態は $J$ 個の等しい要素を持つ傾きのベクトルを保つので、PG の抽出、$z_i\mid\cdot$（項目 10）、
      位置の移動、周辺化した対数尤度は 2PL のコードのままで、変わるのは項目のブロックと尺度の移動のヤコビアンだけ
      （下記）。(2) 項目 5 の尺度の移動に意味が残る。$T_s$ に沿って積 $\theta=az$ は変わらないので、この移動は $\tau$ を
      中心化した条件付き分布 $p(\tau\mid\boldsymbol\theta,\mathbf d,\mathbf y)$ から抽出し、項目のブロックは $\mathbf z$ を
      与えて $a$ を抽出する（非中心化）。掃引は 2 つのパラメタ化を交互に使うことになり、各受検者の項目数が少ないときの
      中心化したサンプラーの $\tau$ と $\boldsymbol\theta$ の遅い結合を取り除く（Papaspiliopoulos, Roberts & Sköld, 2007;
      Yu & Meng, 2011）。一方 (a) で傾きを 1 に固定すると、尤度を保つ尺度の変換がない。(3) $\tau$ の事前分布は項目 3 の
      傾きの事前分布 $N(\mu_a,\sigma_a^2)$ を $\tau>0$ に切断したもの（既定 $N^+(1,1)$）で、Gelman（2006）が分散の
      逆ガンマに代えて勧める、SD への半正規型の事前分布にあたる（「漠然とした」$\mathrm{IG}(\epsilon,\epsilon)$ は
      $\tau$ が小さいとき $\epsilon$ に敏感）。したがってこのサンプラーでは `GibbsPriors.slope_mean` / `slope_sd` は
      $\tau$ の事前分布の $\mu_a$、$\sigma_a$ を意味する。
    - **API（決定）。** `gibbs_logistic_2pl` のオプションではなく別の関数にする。公開するサンプラーはモデルごとに 1 つ
      （項目モデルのクラスと同じ）で、結果の意味も違う（自由な傾きがなく、潜在 SD がある）。`GibbsResult` に
      `latent_sd`（$\tau$ の抽出、形 (chains, draws)。2PL では `None`）を加える。`a` は固定した傾き（すべて 1）を持ち、
      `summary()` は項目ごとの `d` と `latent_sd` を並べる。カーネルでは `Moves(common_slope=True)` が共通の掃引の
      静的なフラグ（公開 API ではロジスティックのみ。項目 10 と同じく ASIS は提供しない）。
    - **$\omega$ と $\mathbf z$ を与えた項目のブロック（`item_step="augmented"`、厳密）。** $(a,d_1,\dots,d_J)$ は矢じり型の
      精度行列を持つ同時正規分布に従う: $P_{aa}=\lambda_a+\sum_{ij}m_{ij}\omega_{ij}z_i^2$、$P_{ad_j}=\sum_im_{ij}
      \omega_{ij}z_i$、$P_{d_jd_j}=\lambda_d+\sum_im_{ij}\omega_{ij}$、$r_a=\lambda_a\mu_a+\sum_{ij}m_{ij}\kappa_{ij}z_i$、
      $r_{d_j}=\lambda_d\mu_d+\sum_im_{ij}\kappa_{ij}$（$\lambda_a=\sigma_a^{-2}$、$\lambda_d=\sigma_d^{-2}$）。$a$ を与えると
      $d_j$ は独立なので、それらを積分すると $a\sim N(\tilde r/\tilde P,1/\tilde P)$ を $a>0$ に切断したもの
      （$\tilde P=P_{aa}-\sum_jP_{ad_j}^2/P_{d_jd_j}$、$\tilde r=r_a-\sum_jP_{ad_j}r_{d_j}/P_{d_jd_j}$）になり、続いて
      $d_j\mid a\sim N\big((r_{d_j}-P_{ad_j}a)/P_{d_jd_j},1/P_{d_jd_j}\big)$。項目 4.3 と同じく 1 つのブロックの厳密な
      抽出で、項目ごとの和も同じものを使う。
    - **周辺化した項目の更新（`item_step="collapsed"`、既定）。** $\omega$ を積分して、まず各 $d_j\mid\mathbf z,a,\mathbf y$ を
      1 次元のラプラス提案（$\mu_d$ からの Newton 法）による独立 Metropolis で、次に $a\mid\mathbf z,\mathbf d,\mathbf y$ を
      $\ell(a)=\sum_{ij}m_{ij}\log\sigma(s_{ij}(az_i+d_j))+\log\pi_a(a)$ で同様に更新する（$\mu_a$ からの Newton 法。
      $a\le0$ の提案は棄却）。どちらも $p(\mathbf z,a,\mathbf d\mid\mathbf y)$ の条件付き分布なので、項目 5 と同じく合成した
      核は正しい（van Dyk & Park, 2008）。報告する受理率は $J$ 個の切片の更新と傾きの更新の平均。
    - **群移動。** *位置*: $T_\mu: z_i\mapsto z_i-\mu$、$d_j\mapsto d_j+a\mu$。$a_j=a$ とした項目 5 の厳密な抽出（精度
      $N+Ja^2/\sigma_d^2$）。*尺度*: $T_s: z_i\mapsto z_i/s$、$a\mapsto as$。傾きは 1 つなので $|J_s|=s^{1-N}$、
      $\pi(s)\propto s^{-N}\exp(-S/(2s^2))\,\pi_a(as)$、$S=\sum_iz_i^2$。提案は $s^{-2}\sim\mathrm{Gamma}((N-1)/2,\,S/2)$、
      受理比は $\pi_a(as')/\pi_a(as)$。この移動に要るのは $N>J$ ではなく $N>1$。
    - **照合。** 同時分布の検定（項目 9。$a$、$d_1$、$z_1$ を事前分布と比べる）を、素朴な掃引、各群移動、周辺化した更新、
      すべてを合わせたものについて行う。シミュレーションデータで、両方の項目の更新について $\mathbf d$ と $\tau$ を回収する。
      生成した傾きがすべて 1 で $\tau=1$ のとき、$d_j$ と $\tau$ の事後平均が `gibbs_logistic_2pl` の $d_j$ と傾きの平均に
      近い（モデルが違うので、確認の目安にとどまる）。
    - **外部の参照（V95g、決定 2026-12-04）: NumPyro の NUTS。** 合わせられる事前分布でこのモデルを抽出する R の
      パッケージはない。MCMCpack と sirt はプロビットの IRT モデルしか抽出せず、`MCMCpack::MCMChlogit`（ランダム切片の
      ロジット）は分散に逆ウィシャートの事前分布を置くので $\tau$ の事前分布に合わせられない。Stan なら使えるが、入って
      おらず、ビルドが重い。NumPyro（Phan, Pradhan & Jankowiak, 2019）はモデルと事前分布をここと全く同じに書け
      （$\tau\sim N^+(1,1)$、$d_j\sim N(0,2^2)$、$z_i\sim N(0,1)$、観測されたセルのベルヌーイ・ロジット）、NUTS
      （Hoffman & Gelman, 2014）で抽出する。ギブスサンプラーと共有するのは JAX だけで、データ拡大も条件付き抽出も
      群移動もないので、段階 A の MCMCirt1d と同じく、この 3 つすべての独立な検査になる。参照は R から作るという決まりから
      外れるが、合う R のパッケージがないのが理由で、スクリプトの形は同じ: `validation/numpyro/v95_nuts_references.py`
      （依存グループ `validation`。CI には入れない）が `tests/reference/gibbs/v95g_rasch_numpyro.json` を書き、テストは
      JSON だけを読む。ケース: 500 人、8 項目、$\tau=1.3$、欠測 5%。NUTS は 4 チェーン × 25,000 抽出（発散なし、
      $\hat R$ の最大 1.0002、bulk ESS の最小 33,000）、ギブスは 4 × 5,000 抽出。$\tau$ とすべての $d_j$ の事後平均と事後
      SD が差の MCSE の 4 倍以内、すべての受検者が 4.5 倍以内、受検者の $z$ の二乗平均が $(0.75,1.3)$
      （2026-12-04: $\tau$ で最大 2.0、切片で 1.9、500 人で 3.2、$z^2$ の平均 1.05）。

12. **段階 C: 計画（決定、2026-12-04）。** 4 つの部分に分け、それぞれ前のものの上に積む別の PR にする。順序は
    **(1) 多群、(2) 段階反応モデル、(3) 3PL、(4) 多因子。** どの部分も共通の掃引（`_gibbs.sweep`、静的な `Moves` の
    フラグ）を使い続け、何より先に、素朴な掃引と各移動について項目 9 の同時分布の検定を通す。
    1. **多群**（項目 13。最初）。$\theta_i\sim N(\mu_{g(i)},\sigma_{g(i)}^2)$ で、基準群を $N(0,1)$ に置く。BA-EM の
       経路と同じ識別（§4.5、`Model.with_groups`。Mislevy, 1984）。受検者の条件付き分布は項目 4.2 のもので、事前分布の
       平均と精度が受検者ごとになる。$\mu_g\mid\cdot$ は正規分布、$\sigma_g\mid\cdot$ は独立 Metropolis で、その提案は
       $\sigma_g$ の事前分布がなければ厳密（項目 5 の尺度の移動と同じ。Fox & Glas, 2001 も多水準 IRT モデルの母集団
       パラメタに同じ共役の構造を使う）。**引き継ぐもの:** データ拡大（両方のリンク）、3 つの項目の更新（augmented、
       collapsed、ASIS。$\boldsymbol\theta$ を与えた項目の条件付き分布に群は現れない）、両方の群移動（$\mu_g$ と
       $\sigma_g$ を受検者と一緒に動かすよう拡張する。項目 13）。共通の傾き（Rasch）では
       $\theta=\tau z$ で、群のパラメタは $z$ の尺度に置かれる。そのパラメタ化は項目 21 で決める。
    2. **段階反応モデル**（プロビット。Albert & Chib, 1993）。`GRM` の傾き・切片の形
       $P(y_{ij}\ge k\mid\theta_i)=\Phi(a_j\theta_i+d_{jk})$、$d_{j1}>\dots>d_{j,K_j-1}$ では、
       $Z_{ij}\sim N(a_j\theta_i,1)$ とし、$-d_{jk}<Z_{ij}\le-d_{j,k+1}$ のとき $y_{ij}=k$
       （$d_{j0}=+\infty$、$d_{jK_j}=-\infty$）。$Z$ は両側を切断した正規分布（`std_normal_between`）、
       $\theta_i\mid Z$ は項目 4.2 で $(wu)_{ij}=Z_{ij}$ とし切片を除いたもの、$a_j\mid Z,\boldsymbol\theta$ は切断正規分布。
       $Z$ を与えた閾値のギブス（各閾値は下の $Z$ の最大と上の $Z$ の最小の間の一様分布）は $N$ が大きいとほとんど
       動かない（Cowles, 1996）。区間が $O(1/N)$ で縮むためで、項目 5 の原因 (ii) の極端な形にあたる。Cowles の対処は
       $Z$ を積分した閾値を Metropolis で抽出し、続けてそれを与えて $Z$ を抽出すること。ここでは項目 5 の周辺化した
       項目の更新をベクトル $(a_j,d_{j1},\dots,d_{j,K_j-1})$ に広げる: 順序プロビットの対数尤度
       $\sum_im_{ij}\log\{\Phi(\eta_{ij}+d_{jy})-\Phi(\eta_{ij}+d_{j,y+1})\}$（順序づいた集合の上で $(a_j,\mathbf d_j)$ に
       ついて凹）のラプラス提案による独立 Metropolis で、順序の崩れた提案は棄却する。カテゴリ数は項目ごとに違うので、
       閾値は $K_{\max}-1$ までパディングしてマスクする（DESIGN §5）。**引き継ぐもの:** 両方の群移動。位置の移動は
       すべての閾値をずらす: $d_{jk}\mapsto d_{jk}+a_j\mu$（精度 $N+\sum_j(K_j-1)a_j^2/\sigma_d^2$）。多群はそのまま。
       **提供しないもの:** ロジスティックの段階反応モデル（PG のデータ拡大では累積ロジットの閾値の条件付き分布が
       正規にならない）と ASIS（閾値の実行可能集合が同じ $O(1/N)$ の区間になる）。
    3. **3PL**（Béguin & Glas, 2001; Sahu, 2002）。$P(y_{ij}=1)=g_j+(1-g_j)F(\eta_{ij})$。潜在的な指示変数 $W_{ij}$
       （1: 答えを知っている。確率 $F(\eta_{ij})$。0: 当て推量で、確率 $g_j$ で正答）を置くと、$y_{ij}=0$ なら $W_{ij}=0$、
       $P(W_{ij}=1\mid y_{ij}=1,\cdot)=F(\eta_{ij})/\{g_j+(1-g_j)F(\eta_{ij})\}$。$W$ を与えると、2PL の掃引を $y$ の代わりに
       $W$ で回し（Albert の $Z$ または PG の $\omega$）、$\mathrm{Beta}(\alpha,\beta)$ の事前分布のもとで
       $g_j\mid W,\mathbf y\sim\mathrm{Beta}(\alpha+\sum_im_{ij}(1-W_{ij})y_{ij},\
       \beta+\sum_im_{ij}(1-W_{ij})(1-y_{ij}))$。**引き継ぐもの:** 群移動（$g_j$ は変換されず、尤度も変わらない）と
       多群。周辺化した項目の更新では $W$ も積分することになり、$\ell_j$ が $(a_j,d_j)$ について凹でなくなる。そのラプラス
       提案がなお十分に受理されるかはその段階で測り、だめなら augmented の更新に戻す。$g_j$ の事前分布もそこで決める
       （事前分布なしでは 3PL の識別は弱い）。
    4. **多因子**（Béguin & Glas, 2001; Edwards, 2010）。$\boldsymbol\theta_i\sim N(\mathbf 0,\boldsymbol\Sigma)$ で
       $\boldsymbol\Sigma$ は相関行列、自由な傾きは確認的なパターン（$\mathbf a_j$ へのマスク。形は固定）。
       $\boldsymbol\theta_i\mid\cdot$ は精度 $\boldsymbol\Sigma^{-1}+\sum_jm_{ij}w_{ij}\mathbf a_j\mathbf a_j^\top$ の多変量正規分布、
       $(\mathbf a_j,d_j)$ は自由な座標の上での項目 4.3 の回帰。各因子の符号は因子ごとに 1 つの自由な傾きを（あるいは今と
       同じくすべてを）正に切断して固定する。$\boldsymbol\Sigma\mid\boldsymbol\theta$ は LKJ 事前分布（Lewandowski,
       Kurowicka & Joe, 2009）のもとで Metropolis。**引き継ぐもの:** データ拡大と項目ごとの更新、因子ごとの位置の移動
       （ベクトル $\boldsymbol\mu$）。尺度の移動は**そのままでは引き継げない**: 1 つの因子の尺度を変えると
       $\boldsymbol\Sigma$ が相関行列の集合から外れるので、相関の制約に対するヤコビアンを持つ共分散の上の移動にするか、
       自由な共分散によるパラメタ拡大にする必要がある。これがこの段階の未決の設計問題で、そこで決める。
       $\boldsymbol\Sigma$ の更新は部分 1 の $(\mu_g,\sigma_g)$ の更新の多変量版にあたる。項目 16 で決定して実装した。

    **多群を最初にする理由。** (a) 最も多くを再利用する。両方のリンク、3 つの項目の更新、両方の群移動が、そのまま
    あるいは項を 1 つ足すだけで動くので、段階 A と B の同時分布の検定が共通のコードを引き続き覆う。(b) BA-EM の経路の
    多群の較正（§4.5、`Model.with_groups`）にあたり、リンキング・DIF・等化に使われる。ギブスの事後分布を、焦点群の平均と
    SD の MML 推定値と比べられる。(c) その母集団の更新は部分 4 の $\boldsymbol\Sigma$ の更新の 1 次元の場合で、尺度の
    移動を母集団パラメタに広げること（項目 13）は部分 4 の未決の問題の前半にあたる。段階反応モデルは 2 番目。最も使われる
    多値モデルだが、新しいデータ拡大、新しい項目のブロック、それ専用の混合の工夫が要る。
13. **段階 C: 多群（決定と実装、2026-12-04）。** `gibbs_probit_2pl` と `gibbs_logistic_2pl` は `group=`（受検者ごとに
    1 つのラベル。`fit(..., group=)` と同じ）と `reference_group=`（既定: 現れた順で最初のラベル）を取る。
    - **モデルと事前分布。** 群 $g=1,\dots,G$、$g=1$ が基準: $\theta_i\sim N(\mu_{g(i)},\sigma_{g(i)}^2)$、$\mu_1=0$、
      $\sigma_1=1$（項目 3 と §4.5 と同じく位置と尺度を固定する）。$g\ge2$ では $\mu_g\sim N(m_\mu,s_\mu^2)$（既定 0、2）、
      $\sigma_g\sim N(m_\sigma,s_\sigma^2)$ を $\sigma_g>0$ に切断したもの（既定 1、1。項目 11 の $\tau$ と同じく、SD への
      半正規型の事前分布。Gelman, 2006）。互いに独立。項目の事前分布は項目 3 のもの。`GibbsPriors` に
      `group_mean_mean`、`group_mean_sd`、`group_sd_mean`、`group_sd_sd` を加える。
    - **完全条件付き分布。** 群 $g$ の受検者数を $n_g$ とする:
      1. $\theta_i\mid\cdot\sim N\big(v_i(\mu_g/\sigma_g^2+\sum_jm_{ij}a_j((wu)_{ij}-w_{ij}d_j)),v_i\big)$、
         $v_i=(1/\sigma_g^2+\sum_jm_{ij}w_{ij}a_j^2)^{-1}$、$g=g(i)$（項目 10 を受検者自身の事前分布にしたもの）。
      2. 項目: 変わらない（augmented、collapsed、ASIS）。$\boldsymbol\theta$ にしかよらないため。
      3. $g\ge2$ について $\mu_g\mid\boldsymbol\theta,\sigma_g\sim N\big((\sum_{i\in g}\theta_i/\sigma_g^2+m_\mu/s_\mu^2)/P,\ 1/P\big)$、
         $P=n_g/\sigma_g^2+1/s_\mu^2$。
      4. $\sigma_g\mid\boldsymbol\theta,\mu_g$: 目標は $\propto\sigma_g^{-n_g}\exp(-S_g/(2\sigma_g^2))\,\pi_\sigma(\sigma_g)$、
         $S_g=\sum_{i\in g}(\theta_i-\mu_g)^2$。$\sigma_g^{-2}\sim\mathrm{Gamma}((n_g-1)/2,\,S_g/2)$ を提案すると最初の 2 つの
         因子が厳密に再現される（変数変換 $w=\sigma^{-2}$ が $w^{-3/2}$ を与える）ので、独立 Metropolis の比は
         $\pi_\sigma(\sigma_g')/\pi_\sigma(\sigma_g)$ で 1 に近い。$n_g\ge2$ が要る。報告する `group_sd_acceptance` は焦点群に
         わたる平均。
      3–4 は項目の後、群移動の前に行う。乱数は受検者の鍵の `fold_in` から取るので、1 群のサンプラーの乱数の流れは
      変わらず、1 群の実行は新しいコードの有無でビット単位で同じ抽出を返す。
    - **多群での群移動。** 項目 5 の移動は母集団パラメタも一緒に動かさなければならない。そうしないと焦点群の受検者の
      事前分布を壊す。$\mathbf x=(\boldsymbol\theta,\mathbf a,\mathbf d,\mu_{2..G},\sigma_{2..G})$ とする:
      - *位置* $T_\mu$: $\theta_i\mapsto\theta_i-\mu$、$d_j\mapsto d_j+a_j\mu$、$\mu_g\mapsto\mu_g-\mu$（$g\ge2$）。尤度と
        焦点群の受検者の事前分布（$\theta_i-\mu_g$）は変わらず $J=1$ なので、$\pi(\mu)$ には基準群の受検者、切片の
        事前分布、$\mu_g$ の事前分布が集まる: 精度 $n_1+\sum_ja_j^2/\sigma_d^2+(G-1)/s_\mu^2$、平均
        $\big(\sum_{i\in1}\theta_i-\sum_ja_j(d_j-\mu_d)/\sigma_d^2+\sum_{g\ge2}(\mu_g-m_\mu)/s_\mu^2\big)/\text{精度}$ の
        正規分布で、厳密に抽出する。
      - *尺度* $T_s$: $\theta_i\mapsto\theta_i/s$、$a_j\mapsto a_js$、$\mu_g\mapsto\mu_g/s$、$\sigma_g\mapsto\sigma_g/s$
        （$g\ge2$）。$|J_s|=s^{K-N-2(G-1)}$（$K$ は自由な傾きの数）。焦点群の各受検者の事前密度は正規化定数
        $1/\sigma_g$ から因子 $s$ を得て、合わせて $s^{\sum_{g\ge2}n_g}$ になるので、$H=ds/s$ として
        $$\pi(s)\propto s^{K-n_1-2(G-1)-1}\exp\!\big(-\tfrac{S_1}{2s^2}\big)\prod_k\pi_a(a_ks)
        \prod_{g\ge2}\pi_\mu(\mu_g/s)\,\pi_\sigma(\sigma_g/s),$$
        $S_1=\sum_{i\in1}\theta_i^2$。提案 $s^{-2}\sim\mathrm{Gamma}\big((n_1+2(G-1)-K)/2,\ S_1/2\big)$ は傾きと母集団
        パラメタの事前分布がなければ厳密で、それらが受理比になる。$G=1$ では項目 5 に戻る。この移動には
        $n_1+2(G-1)>K$（全受検者ではなく基準群の受検者）が要り、公開関数が検査する。
      尺度を固定するのは基準群だけなので、移動の効果は $n_1$ 人の 1 群の実行のものと同じで、焦点群は
      $(\mu_g,\sigma_g)$ を通じてついてくる。
    - **カーネル。** `Data` に `group`（受検者 → 群の番号。基準群が先頭）と `group_size` を、`State` に形 $(G,)$ の
      `group_mean` と `group_sd`（要素 0 は $(0,1)$ に固定）を、`Prior` に母集団の事前分布の 4 つのパラメタを加える。
      どれも既定は `None` で、`None` ならトレース時に 1 群のコードを選ぶので、Rasch のサンプラーと既存の呼び出しは
      変わらない。`Moves(common_slope=True)` と多群の組み合わせはここでは拒否していたが、項目 21（Rasch）からは許す。`run_chains` は
      `group_mean` と `group_sd` の抽出を返す。
    - **結果。** `GibbsResult` に `group_names`（基準群が先頭）、`group_mean` と `group_sd`（抽出。形
      (chains, draws, $G$)、基準群の列は 0 と 1 に固定）、`group_sd_acceptance` を加える。`summary()` は焦点群について
      行 `("group_mean", g)` と `("group_sd", g)` を加える。`theta_mean`/`theta_sd` は受検者ごとのままで、基準群の尺度。
    - **照合。** 3 群での同時分布の検定（項目 9。$\mu_g$、$\sigma_g$ を事前分布から抽出し、続けて受検者を各群から
      抽出する）を、素朴な掃引、各移動、周辺化した更新、ASIS、すべてを合わせたもの（プロビット。ロジスティックの掃引は
      すべての移動つきで、slow）について行う: $a_1$、$d_1$、基準群と焦点群の $\theta$、$\mu_2$、$\sigma_2$ の平均と分散が
      事前分布のものと MCSE の 4 倍以内。1 群の形の尺度の移動（オフセット $-(G-1)$）と、$\mu_g$ を動かさない位置の
      移動は、どちらもこの検定に落ちなければならない。両方のリンクでシミュレーションデータから焦点群の平均と SD を
      回収する。1 群の実行は群のないコードと抽出ごとに一致する。決定性と欠測は段階 A と同じ。
    - **外部の参照（V95h）。** Rasch（項目 11）と同じく、合う事前分布でこのモデルを抽出する R のパッケージはない
      （MCMCpack の `MCMCirt1d` は $N(0,1)$ の母集団が 1 つ、`MCMCirtHier1d` は共通の分散で $\theta$ を共変量に回帰する）。
      同じモデルと事前分布（プロビット 2PL、3 群）の NumPyro の NUTS: `validation/numpyro/v95h_groups_reference.py` →
      `tests/reference/gibbs/v95h_groups_numpyro.json`。V95g と同じく比べる（すべての $a_j$、$d_j$、$\mu_g$、$\sigma_g$ の
      平均と SD が差の MCSE の 4 倍以内）。
14. **段階 C: 段階反応モデル（決定と実装、2026-12-04）。**
    `gibbs_probit_graded(responses, *, key, n_categories=None, ...)`。引数は `gibbs_probit_2pl` と同じ
    （`item_step="asis"` を除く）で、`group=` と `reference_group=` も取る。
    - **モデル。** 項目 $j$ は $K_j\ge2$ 個の順序つきカテゴリ $0,\dots,K_j-1$ を持つ。`GRM(n_categories)` と
      `GradedKernel` の傾き・切片の形で、ロジスティック関数の代わりに正規累積分布を使う:
      $P(y_{ij}\ge k\mid\theta_i)=\Phi(a_j\theta_i+d_{jk})$、$k=1,\dots,K_j-1$、$d_{j1}>\dots>d_{j,K_j-1}$。
      したがって $P(y_{ij}=k)=\Phi(a_j\theta_i+d_{jk})-\Phi(a_j\theta_i+d_{j,k+1})$、$d_{j0}=+\infty$、
      $d_{jK_j}=-\infty$（Samejima, 1969）。$K_j=2$ のときは $d_j=d_{j1}$ のプロビット 2PL なので、2 値の項目と
      多値の項目を 1 回の実行に自由に混ぜられる（混合形式）。$K_j$ の既定は、その項目で観測された最大の
      コード + 1（2 以上）。`n_categories=`（整数、または項目ごと）で指定でき、たとえば最上位のカテゴリが
      たまたま観測されなかったときに使う。
    - **事前分布。** $a_j$ は項目 3 と同じ。1 項目の閾値は独立な $N(\mu_d,\sigma_d^2)$ を順序つきの集合に
      制限したもの: $\pi(\mathbf d_j)\propto\prod_k\phi((d_{jk}-\mu_d)/\sigma_d)\,
      \mathbf 1\{d_{j1}>\dots>d_{j,K_j-1}\}$。`GibbsPriors` の欄は 2PL の切片と同じ。正規化定数は
      $1/(K_j-1)!$（独立同分布の正規の順序統計量）でパラメータによらないので、同時分布の検定では独立な
      正規を並べ替えて $\mathbf d_j$ を抽出できる。$\theta$ と群は項目 3 と 13 と同じ。
    - **データ拡大（Albert & Chib, 1993）。** $Z_{ij}=a_j\theta_i+\varepsilon_{ij}$、
      $\varepsilon_{ij}\sim N(0,1)$ とし、$y_{ij}=k$ となるのは $-d_{jk}<Z_{ij}\le-d_{j,k+1}$ のとき。切片は
      $Z$ の平均ではなく切断点 $-d_{jk}$ に入るので、受検者と傾きからは切片のない回帰に見える。
    - **素朴な掃引の完全条件付き分布**（`item_step="augmented"`）。
      1. $Z_{ij}\mid\cdot$: $N(a_j\theta_i,1)$ を $(-d_{j,y_{ij}},-d_{j,y_{ij}+1}]$ に切断した両側切断正規
         （`std_normal_between`）。欠測の反応では抽出するが使わない。
      2. $\theta_i\mid Z,\mathbf a$: 項目 4.2 で $(wu)_{ij}=Z_{ij}$、$w=1$、切片なし（群があるときは受検者
         自身の群の事前分布。項目 13）。
      3. $a_j\mid Z,\boldsymbol\theta\sim N\big((\mu_a/\sigma_a^2+\sum_im_{ij}\theta_iZ_{ij})/P,\ 1/P\big)$、
         $P=1/\sigma_a^2+\sum_im_{ij}\theta_i^2$ を $a_j>0$ に切断。閾値は $p(Z,y\mid a,\theta,\mathbf d)$ に
         指示関数を通してしか入らないので、$Z$ のもとで $a_j$ と $\mathbf d_j$ は独立。
      4. $k=1,\dots,K_j-1$ の順に $d_{jk}\mid Z,d_{j,-k}$: 事前分布 $N(\mu_d,\sigma_d^2)$ を $(L,U)$ に切断した
         もの。$L=\max(d_{j,k+1},\max_{i:y_{ij}\ge k}-Z_{ij})$、$U=\min(d_{j,k-1},\min_{i:y_{ij}<k}-Z_{ij})$
         （観測された反応について。Albert & Chib, 1993 を正則な事前分布で）。
      手順 4 は厳密だが、区間 $(L,U)$ は $O(1/N)$ で縮む: $N$ が大きいと閾値はほとんど動かない
      （Cowles, 1996）。テストの基準の掃引として残す。
    - **周辺化した項目の更新（既定、`item_step="collapsed"`）。** Cowles (1996) の対策は、$Z$ を積分消去した
      閾値をメトロポリス・ヘイスティングスで抽出し、そのもとで $Z$ を抽出すること。ここでは
      $\mathbf b_j=(a_j,d_{j1},\dots,d_{j,K_j-1})$ を、$Z$ を積分消去した $p(\mathbf b_j\mid\boldsymbol\theta,
      \mathbf y)$ から一緒に抽出する。項目 5 の周辺化した更新をベクトルに広げたもの（van Dyk & Park, 2008）で、
      $Z$ は次の掃引の始めに抽出し直す。目標
      $$\ell_j(\mathbf b_j)=\sum_im_{ij}\log\{\Phi(a_j\theta_i+d_{j,y_{ij}})-
      \Phi(a_j\theta_i+d_{j,y_{ij}+1})\}+\log\pi(\mathbf b_j)$$
      は順序つきの集合の上で凹（順序プロビットの対数尤度は傾きと切断点について凹。Pratt, 1981。事前分布は
      対数凹）なので、ニュートン法が確実に働く。提案はデータだけによる出発点から 8 回のニュートン法のあとの
      ラプラス近似 $N(\hat{\mathbf b}_j,(-\nabla^2\ell_j)^{-1})$。出発点は $a=\mu_a$、
      $d_{jk}=\sqrt2\,\Phi^{-1}(\tilde p_{jk})$、$\tilde p_{jk}=(n_{j,\ge k}+(K_j-k)/K_j)/(n_j+1)$ で、カテゴリが
      空でも $k$ について狭義に減少する。ニュートン法の各ステップは長さを 1 で抑え、順序つきの集合の境界までの
      ステップの 0.95 倍に縮める（境界までの割合）ので、反復は順序を保ち、対数の項は有限のまま。順序のない
      提案と $a_j\le0$ の提案は棄却する（目標が 0）。独立メトロポリスの比は
      $\ell_j(\mathbf b')-\ell_j(\mathbf b)-\log q(\mathbf b')+\log q(\mathbf b)$。
      $\log\{\Phi(h)-\Phi(l)\}$ は $\log\Phi(h)+\log(-\mathrm{expm1}(\log\Phi(l)-\log\Phi(h)))$ として計算し、
      両方の裾で正確。微分は JAX の自動微分で、項目について `vmap`。
    - **形。** 閾値は項目ごとに $K_{\max}-1$ までマスクつきで埋める（§5）。埋めた要素は状態では 0、すべての和から
      マスクで除き、提案でも 0 に保ち（その乱数をマスクする）、結果では NaN。1 つのコンパイル済みカーネルで
      どんな $K_j$ の組み合わせも扱う。
    - **移動。** *位置* $T_\mu$: $\theta_i\mapsto\theta_i-\mu$、すべての閾値で $d_{jk}\mapsto d_{jk}+a_j\mu$。
      順序と尤度は変わらない。$\pi(\mu)$ は正規で、精度 $N+\sum_j(K_j-1)a_j^2/\sigma_d^2$、平均
      $(\sum_i\theta_i-\sum_ja_j\sum_k(d_{jk}-\mu_d)/\sigma_d^2)/\text{精度}$（群があるときは同じ閾値の和で
      項目 13）。*尺度* $T_s$: 項目 5 のまま（$\theta/s$、$as$。閾値は動かず、傾きは $K=J$ 個）。*多群*:
      項目 13 のまま。**提供しないもの:** ASIS（閾値の補助的な実行可能集合は手順 4 と同じ $O(1/N)$ の区間）、
      ロジスティックの段階反応モデル（Pólya–Gamma のデータ拡大はロジスティックの項の積を扱うが、累積ロジットの
      カテゴリ確率は差 $\sigma(\eta+d_k)-\sigma(\eta+d_{k+1})$ なので、$\theta_i$ に条件付き正規の抽出がない。
      逐次ロジットや隣接カテゴリロジットは別のモデル）、Rasch（共通の傾き）の形。
    - **欠測と空のカテゴリ。** 欠測の反応はこれまでどおりすべての和からマスクで除く。項目 $j$ のあるカテゴリが
      一度も観測されないとき（たとえば小さな標本で）、その両側の閾値は事前分布と順序だけで識別される: 事後分布は
      正則なので、サンプラーは動く。最尤法では推定値がない BA-EM の経路（§14.7）のようには拒否しない。データだけの
      ニュートン法の出発点は狭義に順序を保ち、周辺化した更新も正しいまま（そのときモードが境界の近くにあることが
      あり、下がるのは受容率だけ）。
    - **カーネル。** `Data` に `threshold_mask`（形 $(J,K_{\max}-1)$。2 値のモデルでは `None`）を加える。
      `State.d` の形は $(J,K_{\max}-1)$。`Moves(graded=True)` が `_gibbs.sweep` の中で段階反応の掃引を選び、
      受検者の抽出、母集団の更新、両方の移動を 2PL と共有する。`Moves(graded=True)` に `logistic`、
      `interweave`、`common_slope` を合わせると `SpecificationError`。テスト専用の 2 つのフラグで掃引をわざと
      壊す: `threshold_proposal_ratio=False` は周辺化した更新の比から $-\log q(\mathbf b')+\log q(\mathbf b)$ を
      落とし、`count_thresholds=False` は位置の移動に、2PL の切片のように各項目の最初の閾値だけを
      動かして数えさせる。
    - **結果。** `GibbsResult.d` の形は (チェーン, 抽出, 項目, $K_{\max}-1$) で、閾値の少ない項目では NaN。
      `n_categories` に $K_j$ を持つ。`settings["model"]` は `"graded"`。`summary()` の行は `("a", 項目)` と
      `("d1", 項目)`、`("d2", 項目)`、...（mirt の `d1`、`d2`、...）。
    - **照合。** 2、3、4 カテゴリの項目で、$\mathbf d_j$ を並べ替えで抽出した同時分布の検定（項目 9）を、素朴な
      掃引、各移動、周辺化した更新、すべてを合わせたもの、3 群について行う: $a_1$、4 カテゴリの項目の各閾値
      （正規の順序統計量の厳密なモーメント: 3 つでは両端が $\pm\sigma_d\cdot3/(2\sqrt\pi)$ と
      $\sigma_d^2(1+\sqrt3/(2\pi)-9/(4\pi))$、中央が $0$ と $\sigma_d^2(1-\sqrt3/\pi)$。$\mu_d$ だけずらす）、
      2 値の項目の $d$、1 つの $\theta$ の平均と分散が MCSE の 4 倍以内。壊した 2 つのフラグはどちらもこの検定に
      落ちなければならない（MCSE の 8 倍超）。シミュレーションデータでの回収。すべての項目が 2 値のとき事後分布が
      `gibbs_probit_2pl` と一致。欠測、空のカテゴリ、決定性、指定の誤り。
    - **外部の参照（V95j）。** この事前分布でこのモデルを抽出する R のパッケージはない: MCMCpack の
      `MCMCordfactanal`（1 因子）は切断点に平坦な事前分布を置き、最初の切断点を 0 に固定して項目の切片を足す。
      `MCMCoprobit` は潜在的な受検者のない回帰。同じモデルと事前分布の NumPyro の NUTS（順序つきの閾値は
      `ordered_vector` の制約で、独立同分布の正規の密度を factor で加える）、2〜5 カテゴリの項目:
      `validation/numpyro/v95j_graded_reference.py` → `tests/reference/gibbs/v95j_graded_numpyro.json`
      （項目の要約と受検者の一部）。V95g と同じく比べる。
15. **段階 C: 3PL（決定と実装、2026-12-04）。** `gibbs_probit_3pl(responses, *, key, ...)` と
    `gibbs_logistic_3pl(responses, *, key, ...)`。引数は 2PL のサンプラーと同じ（`group=` と `reference_group=` を
    含む）で、`guessing_step="joint"` または `"conditional"` を加える。
    - **モデル。** $P(y_{ij}=1\mid\theta_i)=g_j+(1-g_j)F(a_j\theta_i+d_j)$、$F=\Phi$ またはロジスティック関数。
      `ThreePL` の傾き・切片の形と名前 `g`（Birnbaum, 1968。BA-EM の 3PL はロジスティックで、上側の漸近線は 1 に
      固定）。
    - **事前分布。** $a_j$、$d_j$、$\theta$、群は項目 3 と 13 と同じ。$g_j\sim\mathrm{Beta}(\alpha_g,\beta_g)$ を独立に置く。
      BA-EM の経路の `BetaPrior(a, b)` と同じく自然な尺度で（§4.7）。`GibbsPriors` に `guessing_alpha` と
      `guessing_beta` を加え、既定は $\mathrm{Beta}(5,17)$: 平均 0.23、中央 95% はおよそ $(0.08,0.43)$ で、
      4 択の項目の $1/4$ のまわりに弱い情報を置く。$g_j$ に事前分布がないと 3PL は弱くしか識別されない（能力の低い
      反応が少ない項目では $g_j$ と $d_j$ を分けられない）ので、事前分布は省けない。
    - **データ拡大（Béguin & Glas, 2001; Sahu, 2002）。** 潜在指示変数 $W_{ij}$: 受検者が答えを知っていれば 1
      （確率 $F(\eta_{ij})$）、当て推量なら 0 で、そのとき確率 $g_j$ で正答する。したがって
      $y_{ij}=0\Rightarrow W_{ij}=0$ で、
      $$P(W_{ij}=1\mid y_{ij}=1,\cdot)=\frac{F(\eta_{ij})}{g_j+(1-g_j)F(\eta_{ij})}.$$
      $W$ のもとで $P(W_{ij}\mid\eta_{ij})=F(\eta_{ij})^{W_{ij}}(1-F(\eta_{ij}))^{1-W_{ij}}$ は $W$ を反応とする 2PL で、
      $g_j$ は当て推量を通してしか入らない:
      $$g_j\mid W,y\sim\mathrm{Beta}\Big(\alpha_g+\sum_im_{ij}(1-W_{ij})y_{ij},\
      \beta_g+\sum_im_{ij}(1-W_{ij})(1-y_{ij})\Big).$$
    - **リンク。** 両方。$W$ のもとで 2PL の部分は成功確率 $F(\eta)$ のベルヌーイなので、Albert の $Z$（プロビット）と
      Pólya–Gamma の $\omega$（ロジット。Polson, Scott & Windle, 2013）が、$y$ の代わりに $W$ でそのまま使える。
      ロジスティックの 3PL は BA-EM の経路のモデル。
    - **掃引。** $W\mid y,\eta,g$。続いて項目 4（または項目 10）の 2PL の掃引を $W$ について: データ拡大、$\theta$、
      項目。続いて $g\mid W,y$。続いて母集団の更新と群の移動。$W$ と $g$ の乱数はデータ拡大の鍵の `fold_in` から
      取るので、ほかのモデルの乱数の流れは変わらず、その抽出はビット単位で一致する。
    - **混合の工夫。** 2PL の掃引の各更新は $W$ を条件にするので、$W$ をデータとしてそのまま使える: 周辺化した項目の
      更新（$p(a_j,d_j\mid\theta,W)$ で、$Z$ または $\omega$ を積分消去し $W$ は残す。凹なプロビット/ロジット回帰の
      まま）、ASIS（プロビット。$W$ のもとでの補助的な $\varepsilon$）、多群。位置と尺度の移動はすべての
      $\eta_{ij}$ を変えないので、$P(y\mid\eta,g)$ は不変で、これまでどおり $p(\theta,\mathbf a,\mathbf d\mid g,y)$ を
      目標にする。$g$ は動かさず、その事前分布は入らない。$W$ は $Z$ と同じく次の掃引の始めに抽出し直す。
    - **$g_j$ の混合（測定）。** $g_j$ の更新は $W$ を条件にする: $W$ のもとで $g_j$ に見えるのは当て推量だけで、
      $g_j$ と $d_j$ のもとでの $W$ がどの正答を当て推量とするかを決めるので、$g_j$ と $d_j$ は一緒にゆっくり動く
      （項目 5 のデータ拡大による結合が別の場所に出たもの）。シミュレーションデータで測った（1,000 人、20 項目、
      $a\in[0.8,2]$、$d\sim N(0,1)$、$g\in[0.1,0.3]$。4 チェーン × 1,000 抽出、ウォームアップ 1,000。周辺化した
      項目の更新、両方の移動。項目にわたる $g_j$ の bulk ESS の中央値 / 最小と、最大の $\hat R$）:

      | リンク | `guessing_step` | $g_j$ の ESS | $\hat R$ | 時間 |
      |---|---|---|---|---|
      | ロジット | conditional | 83 / 32 | 1.10 | 190 秒 |
      | ロジット | joint | 674 / 389 | 1.013 | 255 秒 |
      | プロビット | conditional | 120 / 27 | 1.15 | 29 秒 |
      | プロビット | joint | 442 / 71 | 1.056 | 85 秒 |

      $a_j$ と $d_j$ も同じ傾向。**同時の更新**は $(a_j,d_j,\lambda_j)$、$\lambda_j=\mathrm{logit}\,g_j$ を、$W$ と
      $Z$（または $\omega$）を積分消去した $p(a_j,d_j,g_j\mid\boldsymbol\theta,\mathbf y)$ から独立メトロポリスで
      抽出する（van Dyk & Park, 2008）: 目標は 3PL の対数尤度に、正規の事前分布と、ロジットのヤコビアンつきの
      ベータの事前分布 $\alpha_g\log g+\beta_g\log(1-g)$ を足したもの。凹ではないので、ニュートン法（データだけによる
      出発点: $a=\mu_a$、$\lambda$ は事前分布の平均、$d$ は事前分布の平均の当て推量を除いた正答率から）と提案には、
      固有値を $10^{-2}$ で下から抑えた負のヘッセ行列を使う。単独で使うと一部の項目で止まる（プロビット: 最小の ESS が
      19 で、条件付きの抽出より悪い）ので、条件付きの抽出を置き換えずにその**あとに**置く: $W$ のもとでの項目と
      $g_j\mid W$ のあとに同時の更新を行い、そこから先 $W$ は古くなるので次の掃引で抽出し直す。受容率は 0.74
      （ロジット）と 0.82（プロビット）。同時の更新が既定で、`"conditional"` は $W$ のもとでの抽出だけを残す。
    - **提供しないもの。** 同じ実行での多値の項目（多値の項目には下側の漸近線がなく、混ぜるには掃引の中で項目ごとの
      モデルが要る）、当て推量つきの Rasch の形、4PL。
    - **カーネル。** `State` に `g`（形 $(J,)$。当て推量がなければ `None`）、`Prior` に `guessing_alpha` と
      `guessing_beta` を加える。`None` はトレースの時点で当て推量のないコードを選ぶ。`Moves(joint_guessing=True)` が
      同時の更新を加える。`Moves(graded=True)` または `common_slope` と当て推量を合わせると `SpecificationError`。
      テスト専用の 2 つのフラグで掃引をわざと壊す: `guessing_complement=False` は分母の $(1-g_j)$ を落とした
      $F/(g+F)$ で $W$ を抽出し、`guessing_jacobian=False` は同時の更新の目標からロジットのヤコビアンを落とす。
    - **結果。** `GibbsResult.g`（抽出、形 (チェーン, 抽出, 項目)。ほかのモデルでは `None`）。`summary()` に
      `("g", 項目)` の行を加える。`settings["model"]` は `"3pl"` で、`settings["guessing_step"]` に更新の種類を
      記録する。同時の更新のとき `item_acceptance` はその受容率。
    - **照合。** $g_j$ を事前分布から抽出した同時分布の検定（項目 9）を、素朴な掃引、各移動、周辺化した更新、ASIS、
      同時の更新、すべてを合わせたもの、すべての移動つきのロジスティックの掃引、3 群について行う: $a_1$、$d_1$、
      $g_1$、1 つの $\theta$ の平均と分散が MCSE の 4 倍以内。壊した 2 つのフラグはどちらもこの検定に落ちなければ
      ならない（MCSE の 8 倍超）。両方のリンクで回収。$g_j$ を 0 の近くに抑える事前分布では事後分布が 2PL と一致。
      欠測、決定性、指定の誤り。
    - **外部の参照（V95k）。** この事前分布で 3PL を抽出する R のパッケージはない（MCMCpack に 3PL はなく、sirt の
      `mcmc.3pno.testlet` は独自の事前分布とテストレットの構造でプロビットの 3PL を抽出する）。同じモデルと事前分布
      （ロジスティックの 3PL）の NumPyro の NUTS: `validation/numpyro/v95k_3pl_reference.py` →
      `tests/reference/gibbs/v95k_3pl_numpyro.json`（項目の要約と 5 人ごとの受検者）。V95g と同じく比べる。
16. **段階 C: 多因子（決定と実装、2026-12-04）。** 項目 15 の 3PL（項目 12 の部分 3）に続く。
    `gibbs_probit_2pl`、`gibbs_logistic_2pl`、`gibbs_probit_graded` は `factors=`（因子名から、その因子に負荷する
    項目への対応。順序つき。`Model.with_factors` と同じ）と `correlated=`（既定 `True`。`with_factors(correlated=)`
    と同じ）を受け取る。
    - **モデル。** 因子は $K\ge1$ 個、$\boldsymbol\theta_i\sim N(\mathbf 0,\boldsymbol\Phi)$ で $\boldsymbol\Phi$ は
      相関行列（分散 1）。線形予測子は $\eta_{ij}=\mathbf a_j^\top\boldsymbol\theta_i+d_j$（段階反応では
      $\mathbf a_j^\top\boldsymbol\theta_i+d_{jk}$）、$P(y_{ij}=1)=F(\eta_{ij})$、$F=\Phi$ またはロジスティック関数。
      固定した $J\times K$ のマスク $\mathbf Q$ でどの傾きが自由かを決め（$q_{jk}=1$: 項目 $j$ が因子 $k$ に負荷する）、
      それ以外は 0。$K=1$ ですべての項目がその因子に負荷するとき、項目 3〜14 の 1 因子モデルになる。
    - **識別（決定）。** BA-EM の確認的な識別（§15.29、§15.31）: 各因子の位置と尺度は事前分布（平均 0、分散 1）で
      固定する。回転は $\mathbf Q$ のゼロで固定し、`_compile` の必要条件（すべての因子に項目があり、すべての項目に
      因子がある。`correlated=True` では各因子に固定したゼロの傾きが $K-1$ 個以上ある。2 つの因子が同じ項目の
      集合を持たない）を Python の層で検査して `IdentificationError` を出す。各因子の反転は、項目 3 の 1 因子の
      事前分布と同じく、**自由な傾きをすべて**正に切断して除く。`correlated=False` は $\boldsymbol\Phi=\mathbf I$
      に固定する（直交因子。`with_factors` の `correlated=False`。回転の条件は項目の集合が異なることだけ）。
      自由な傾きをすべて切断すると負の交差負荷は表せない。これはモデルの制約だが、後処理なしにすべての反転を
      除けること、$K=1$ にはどのみち必要なことから受け入れる。**最初は扱わないもの: 探索的モデル**
      （§41.2: $D(D-1)/2$ 個の階段状のゼロ、$\boldsymbol\Phi=\mathbf I$）。そこではすべての傾きを正にすることが
      実際の制約になる（回転した解は負の負荷を持つ）ので、アンカーの対角だけを正にして他の傾きは符号を問わず、
      抽出後に回転と符号で揃える処理が要る（項目 17）。
    - **事前分布。** 自由な傾きはそれぞれ $a_{jk}\sim N(\mu_a,\sigma_a^2)$ を $a_{jk}>0$ に切断、$d_j$（または各閾値）は
      項目 3 と 14 のとおりで、すべて独立。$\boldsymbol\Phi\sim\mathrm{LKJ}(\eta)$（Lewandowski, Kurowicka & Joe,
      2009）、$p(\boldsymbol\Phi)\propto|\boldsymbol\Phi|^{\eta-1}$、既定 $\eta=1$（相関行列の上で一様。このとき
      各相関は $(\rho+1)/2\sim\mathrm{Beta}(\eta-1+K/2,\eta-1+K/2)$ なので $\operatorname{Var}\rho=1/(2\eta+K-1)$）。
      `GibbsPriors.correlation_concentration` が $\eta$。
    - **受検者。** 項目 10 の重み $w_{ij}$ と疑似反応 $(wu)_{ij}$ を使って
      $\boldsymbol\theta_i\mid\cdot\sim N(\mathbf P_i^{-1}\mathbf r_i,\mathbf P_i^{-1})$、
      $\mathbf P_i=\boldsymbol\Phi^{-1}+\sum_jm_{ij}w_{ij}\mathbf a_j\mathbf a_j^\top$、
      $\mathbf r_i=\sum_jm_{ij}\mathbf a_j((wu)_{ij}-w_{ij}d_j)$（段階反応では $(wu)_{ij}=Z_{ij}$ で切片なし）。
      $\mathbf P_i=\mathbf L_i\mathbf L_i^\top$ として $\mathbf P_i^{-1}\mathbf r_i+\mathbf L_i^{-\top}\boldsymbol\epsilon$
      で抽出する。受検者ごとに $K\times K$ のコレスキー分解が 1 つ。
    - **項目、拡大データ**（`item_step="augmented"`）。拡大データを与えると $(\mathbf a_j,d_j)$ は
      $\mathbf x_i=(\boldsymbol\theta_i,1)$ への項目 4.3 の重みつきベイズ回帰で、係数は $K+1$ 個、自由な傾きについて
      正の象限に切断される。自由な傾きが 1 つなら項目 4.3 が厳密に抽出する（周辺の切断正規、次に $d_j$）。
      複数あると切断多変量正規を直接は抽出できないので、自由な傾きを 1 つずつ、$d_j$ を積分消去した
      $a_{jk}\mid\mathbf a_{j,-k}$（シューア補行列 $\mathbf P_{aa}-\mathbf p_{ad}\mathbf p_{ad}^\top/P_{dd}$ からの 1 変量の
      切断正規）として抽出し、最後に $d_j\mid\mathbf a_j$ を抽出する。傾きの更新は $d_j$ を周辺化した
      $p(\mathbf a_j\mid\cdot)$ のギブスの走査で、最後の抽出は $p(d_j\mid\mathbf a_j,\cdot)$ からなので、このブロックは
      $p(\mathbf a_j,d_j\mid\cdot)$ を不変にする。$K=1$ では項目 4.3 そのもの。固定した傾きは 0 のまま（$k$ について
      静的なループ、マスク）。段階反応では $\mathbf a_j\mid Z,\boldsymbol\theta$ を切片なしで同じように抽出し、閾値は
      項目 14 のとおり。
    - **項目、周辺化**（既定）。項目 5（2 値）または項目 14（段階反応）の独立 Metropolis を
      $\mathbf b_j=(\mathbf a_j,d_j)$ または $(\mathbf a_j,d_{j1},\dots)$ に対して、$\eta_{ij}=
      \mathbf a_j^\top\boldsymbol\theta_i+\dots$ で行う。対数事後密度は凹のまま。固定した傾きは項目 14 の埋めた閾値と
      同じく埋めた座標として扱う: その行の勾配は 0、ヘッセ行列は $-\mathbf I$（2 値）、または標準正規の代わりの項
      （段階反応）、ノイズはマスクする。したがって 0 のままで、比の中で打ち消す。ニュートン法はすべての自由な傾きを
      $\mu_a$ から、切片は項目 5 と 14 のデータだけによる初期値から始める。
    - **相関の更新（決定）。** 項目の後で
      $p(\boldsymbol\Phi\mid\boldsymbol\theta)\propto|\boldsymbol\Phi|^{\eta-1-N/2}
      \exp(-\tfrac12\operatorname{tr}\boldsymbol\Phi^{-1}\mathbf S)$、$\mathbf S=\sum_i\boldsymbol\theta_i
      \boldsymbol\theta_i^\top$ から抽出する。方法は**制約のない座標でのラプラス提案による独立 Metropolis**:
      C-vine の $K(K-1)/2$ 個の正準偏相関 $z_{kl}\in(-1,1)$（Joe, 2006; Lewandowski et al., 2009）、
      $z_{kl}=\tanh y_{kl}$ を $\boldsymbol\Phi$ のコレスキー因子に写す（$L_{l1}=z_{1l}$、
      $L_{lk}=z_{kl}(1-\sum_{m<k}L_{lm}^2)^{1/2}$、$L_{ll}=(1-\sum_{m<l}L_{lm}^2)^{1/2}$）。この座標で
      $|\boldsymbol\Phi|=\prod_{k<l}(1-z_{kl}^2)$、$\mathbf z\mapsto\boldsymbol\Phi$ のヤコビアンは
      $\prod_{k<l}(1-z_{kl}^2)^{(K-k-1)/2}$（Joe, 2006）なので、$dz=(1-z^2)dy$ とあわせて
      $$\log p(\mathbf y\mid\boldsymbol\theta)=\sum_{k<l}\big(\eta-\tfrac N2+\tfrac{K-k-1}2\big)
      \log(1-z_{kl}^2)-\tfrac12\operatorname{tr}(\boldsymbol\Phi^{-1}\mathbf S)+\text{const}.$$
      提案 $N(\hat{\mathbf y},(-\nabla^2\log p)^{-1})$ は、$\boldsymbol\theta$ の標本相関を変換した点（条件づける変数
      だけの関数）から始めた 8 回のニュートン法（長さを 1 で打ち切る）から作る。負のヘッセ行列の固有値は
      $10^{-8}$ で下から抑え、提案が必ず存在するようにする。微分は JAX の自動微分。
      **パラメータ拡大を使わない理由。** (a) LKJ 事前分布は正則でパラメータが 1 つ、NumPyro の NUTS が使うもの
      （`LKJCholesky`）なので、V95l で事前分布を厳密に揃えられる。(b) 相関行列のパラメータ拡大による抽出
      （Imai & van Dyk, 2005; Liu & Daniels, 2006）が厳密になるのは、拡大した共分散に置いた逆ウィシャートが誘導する
      事前分布（Barnard, McCulloch & Meng, 2000）のときだけで、他の事前分布には Metropolis の補正が要り、
      $\boldsymbol\theta$ と傾きを一緒に尺度変換するので、切断した傾きの事前分布も比に入る。(c) 周辺化した項目の
      更新と同じ道具で、調整がいらない: $\boldsymbol\theta$ を与えると $\operatorname{atanh}\rho$ の事後 SD は $\rho$ に
      よらずおよそ $1/\sqrt N$（Fisher）なので、ラプラス提案は正確で、受理率は報告する（`correlation_acceptance`）。
      ランダムウォークでは歩幅が要る。
    - **位置の移動**（全因子を一度に）: $T_{\boldsymbol\mu}:\boldsymbol\theta_i\mapsto\boldsymbol\theta_i-\boldsymbol\mu$、
      $d_j\mapsto d_j+\mathbf a_j^\top\boldsymbol\mu$（段階反応の項目ではすべての閾値）、多群では
      $\boldsymbol\mu_g\mapsto\boldsymbol\mu_g-\boldsymbol\mu$。$J=1$ で、$\pi(\boldsymbol\mu)$ は精度
      $n_1\boldsymbol\Phi^{-1}+\sum_jn_j\mathbf a_j\mathbf a_j^\top/\sigma_d^2+(G-1)\mathbf I/s_\mu^2$、1 次の項
      $\boldsymbol\Phi^{-1}\sum_{i\in1}\boldsymbol\theta_i-\sum_j\mathbf a_j\sum_k(d_{jk}-\mu_d)/\sigma_d^2+
      \sum_{g\ge2}(\boldsymbol\mu_g-m_\mu)/s_\mu^2$ の正規（$n_j$ は項目 $j$ の閾値の数。多群でなければ $n_1=N$）:
      厳密な抽出。$K=1$ では項目 5、13、14 になる。
    - **尺度の移動（項目 12 の未決の問いへの決定）。** 因子ごとに 1 つずつ順に:
      $T_{s}^{(k)}:\theta_{ik}\mapsto\theta_{ik}/s$、$a_{jk}\mapsto a_{jk}s$、**$\boldsymbol\Phi$ は固定**。尤度は変わらず、
      $\mathbf Q$ のゼロはゼロのまま、$\boldsymbol\Phi$ は変換しないので、相関の制約のためのヤコビアンは生じない:
      移動は $(\boldsymbol\theta_{\cdot k},\mathbf a_{\cdot k})$ だけに作用し、受検者の事前分布
      $N(\mathbf 0,\boldsymbol\Phi)$ を移動先で評価するだけ。因子 $k$ の自由な傾きが $J_k$ 個のとき $|J|=s^{J_k-N}$、
      $v=-\log s$（ハール測度 $dv$）と $\mathbf P=\boldsymbol\Phi^{-1}$ で
      $$\log\pi(v)=(N-J_k)v-\tfrac12A_ke^{2v}-B_ke^{v}+\sum_j\log\pi_a(a_{jk}e^{-v}),\quad
      A_k=P_{kk}\sum_i\theta_{ik}^2,\ B_k=\sum_i\theta_{ik}\sum_{l\ne k}P_{kl}\theta_{il}.$$
      直交因子（と $K=1$）では $B_k=0$ で、因子ごとに項目 5 の移動になる: $e^{2v}=s^{-2}\sim
      \mathrm{Gamma}((N-J_k)/2,A_k/2)$ を提案し、比は傾きの事前分布（多群では因子ごとに項目 13、焦点群の
      $\mu_{gk}$、$\sigma_{gk}$ が因子 $k$ とともに動く）。相関のある因子では $B_k$ が $\rho N$ の大きさで、その提案は
      これを無視する（受理率がほぼ 0）ので、提案は最初の 3 項の $v$ でのラプラス近似にする: モードは
      $e^{\hat v}=(-B_k+\sqrt{B_k^2+4A_k(N-J_k)})/(2A_k)$、曲率は $-e^{\hat v}\sqrt{B_k^2+4A_k(N-J_k)}$（負）。
      独立 Metropolis は項目 5 と同じく $v=0$（恒等変換）から始める。移動にはすべての因子で $N>J_k$ が要る
      （多群では基準群の受検者数に $2(G-1)$ を足したもの）。
    - **多群。** 直交因子（$\boldsymbol\Phi=\mathbf I$、したがって $K=1$ も）では引き継ぐ:
      $\boldsymbol\theta_i\sim N(\boldsymbol\mu_g,\operatorname{diag}\boldsymbol\sigma_g^2)$、基準群は
      $N(\mathbf 0,\mathbf I)$。母集団パラメータを与えると因子は独立なので、項目 13 の母集団の更新を因子ごとに行う。
      BA-EM の `correlated=False` の多群モデル（§15.43）と同じ。相関のある因子の多群は項目 19（焦点群ごとに
      自分の平均、SD、相関行列を持つ）。
    - **引き継ぐもの:** 両方のリンク（ロジットでは Pólya–Gamma: 受検者の精度と項目の回帰が重み $\omega_{ij}$ を取り、
      周辺化した更新はロジスティックの対数尤度を使う。他は変わらないので新しいコードはいらない）、両方の項目の
      更新、段階反応モデル（プロビット）、位置の移動と尺度の移動。**扱わないもの:** ASIS（効果は小さい $N$ だけ
      （項目 5）で、実行可能集合が $(K+1)$ 次元の多面体になる）、Rasch（共通傾き）の形（多次元 Rasch は傾きを固定して
      因子の分散を自由にする別のパラメータ化）と探索的モデル（項目 17）。**当て推量と多因子の組み合わせ**（項目 15 の 3PL）は
      最初は拒否した。3PL の混合をよくする $(a_j,d_j,\operatorname{logit}g_j)$ の同時の更新が傾きをマスクした更新になり、
      それ自身の同時分布の検定と参照値が要ったため。項目 18 で加える。
    - **カーネル。** `Moves(factors=True)` が `_gibbs.sweep` の中で `_sweep_factors` を選ぶ。`State.theta` は
      $(N,K)$、`State.a` は $(J,K)$、`State.correlation` は $K\times K$ の行列（直交因子では `None`）、
      `Data.slope_mask` が $\mathbf Q$、`Prior.correlation_concentration` が $\eta$。乱数の流れは 1 因子の掃引に従う
      （増えた座標と相関の更新は `fold_in` を使う）ので、**$K=1$ の因子の掃引は 1 因子の掃引と同じ抽出を返す**
      （丸め誤差まで。2 チェーン × 60 掃引で相対 $10^{-9}$）。すべての移動の組、多群、段階反応の項目で確かめる。
      テスト専用の 2 つのフラグで壊す: `correlation_jacobian=False` は相関の更新からヤコビアンの項
      $\sum(\tfrac{K-k-1}2+1)\log(1-z^2)$ を落とし、`scale_cross_term=False` は尺度の移動で $B_k$ を無視する
      （$\boldsymbol\Phi$ を $\mathbf I$ として扱う）。
    - **結果。** `factors=` を渡すと `GibbsResult.a` の形は (チェーン, 抽出, 項目, $K$)（固定した傾きは 0）、
      `theta_mean`/`theta_sd` は (受検者, $K$)、`theta` は (チェーン, 抽出, 受検者, $K$)。`factor_names` と
      `slope_mask` がパターンを記録し、`factor_correlation` が $\boldsymbol\Phi$ の抽出（チェーン, 抽出, $K$, $K$。
      直交では `None`）、`correlation_acceptance` がその受理率を持つ。`summary()` の行は自由な傾きの
      `("a1", 項目)`、`("a2", 項目)`、...（mirt の名前）と、組ごとの `("cor", "F1~F2")`。多群（直交因子）では
      `group_mean`/`group_sd` に因子の軸が付き、行は焦点群と因子ごとの `("group_mean", "g:F1")`。
    - **照合。** $K=2$（因子ごとに 2 項目と交差負荷の項目 1 つ）で、$\boldsymbol\Phi$ を C-vine 法
      （$(z_{kl}+1)/2\sim\mathrm{Beta}(\eta+(K-1-k)/2,\cdot)$。Lewandowski et al., 2009）で LKJ 事前分布から抽出した
      同時分布の検定（項目 9）: 素朴な掃引、各移動、周辺化した更新、すべてを合わせたもの、ロジスティックの
      リンク、段階反応の項目、3 群の直交因子。相関の更新だけを $K=3$ で。傾き、切片、$\theta$ の 1 座標、相関の
      平均と分散が MCSE の 4 倍以内。壊した 2 つのフラグはどちらもこの検定に落ちなければならない（MCSE の 8 倍超）。
      負荷と相関の回収。$K=1$ で 1 因子のカーネルと抽出ごとに一致し、`factors=` なしの公開関数とも一致する。
      閉じた形のヤコビアンと自動微分の一致。欠測、決定性、指定の誤り。
    - **外部の参照（V95l）。** この事前分布でこのモデルを抽出する R のパッケージはない（MCMCpack の
      `MCMCirtKd` は相関のない独立な正規の因子、`MCMCordfactanal` も同じ。Edwards, 2010 のサンプラーは
      パッケージになっていない）。同じモデルと事前分布の NumPyro の NUTS（`LKJCholesky(K, η)`、
      $\boldsymbol\theta_i=\mathbf L\mathbf z_i$、自由な傾きは `TruncatedNormal`）:
      `validation/numpyro/v95l_factors_reference.py` → `tests/reference/gibbs/v95l_factors_numpyro.json`
      （項目の要約、相関、受検者の一部）。V95g と同じく比べる。
17. **段階 C: 探索的モデル（決定と実装、2026-12-04）。** 項目 16 が除いたものを補う。`gibbs_probit_2pl`、
    `gibbs_logistic_2pl`、`gibbs_probit_graded` は `factors=K`（整数 $K\ge2$）を取る。すべての項目がすべての因子に
    負荷し、抽出は後から回転する（`rotation=`、`rotation_options=`）。
    - **API（決定）。** `factors=` に整数を渡す形は BA-EM に合わせた。BA-EM では
      `Model.with_exploratory_factors(n_factors)` が数を、`with_factors` が対応を取る。対応はパターンを名指し、数は
      次元だけを言うので取り違えようがなく、モデルのために新しい引数も要らない。因子の名前は BA-EM と同じく
      `F1`、…、`FK`。BA-EM と同じく $K\ge2$ で、項目は $K+1$ 個以上（§41.3）。整数と `correlated=False` を
      合わせると `SpecificationError`。抽出はいつも直交で、報告する解が斜交かどうかは `FitResult.loadings()` と
      同じく回転が決める。`rotation=` は `flexpyirt.rotate()` の方法（`"varimax"`、`"quartimax"`、`"oblimin"`、
      `"quartimin"`、`"geomin"`、`"promax"`、`"target"`）か `"none"` を取り、既定は `"oblimin"`（`FitResult.loadings()`
      と `summary()`、mirt の `summary()` の既定）。`rotation_options` は `rotate()` に渡す（たとえば
      `{"gamma": 0.5}`、`{"target": B}`）。確認的なパターンや `factors=None` と合わせると例外を投げる。
    - **モデルと事前分布。** $\boldsymbol\theta_i\sim N(\mathbf 0,\mathbf I_K)$、$\eta_{ij}=\mathbf a_j^\top
      \boldsymbol\theta_i+d_j$（段階反応では $+d_{jk}$）。すべての項目で $\mathbf a_j\sim N(\mathbf 0,
      \sigma_a^2\mathbf I_K)$（切断なし、平均 0。$\sigma_a$ は `GibbsPriors.slope_sd` で、`slope_mean` は使わない）、
      切片と閾値はこれまでどおり。この事前分布と尤度はすべての直交行列 $\mathbf R$ について
      $\mathbf A\mapsto\mathbf A\mathbf R$、$\boldsymbol\theta_i\mapsto\mathbf R^\top\boldsymbol\theta_i$ で
      不変なので、事後分布も不変。
    - **抽出中の識別（決定）: 制約を置かず、各抽出を後から回転して揃える**（課題の選択肢 (b)。Aßmann,
      Boysen-Hogrefe & Pape, 2016; Erosheva & Curtis, 2017; Papastamoulis & Ntzoufras, 2022）。もう一つの (a)、
      対角が正の下三角の負荷行列（Geweke & Zhou, 1996; Lopes & West, 2004）は BA-EM の階段状のゼロと見た目が
      同じだが、ここでは同等ではない。BA-EM ではゼロはパラメータ化にすぎず、尤度の最大点も回転した解もどの項目を
      アンカーにするかによらない（§41.2。単体テストが別のアンカーで当てはめ直す）。事前分布の下ではそうならない。
      制約した負荷の事前分布は回転不変な事前分布の像ではないので、回転した負荷の事後分布がアンカーに依存する。
      アンカー自身の負荷が 0 に近いと、事後分布は正の境界をまたいで多峰になり、混合が悪い（Carvalho et al.,
      2008。「リーダーの選び方」）。(b) は事後分布を不変に保つので、回転した要約の事後分布は BA-EM の回転と同じく
      データと基準だけで決まる。サンプラーに制約は要らない。拡大データの傾きの更新は多変量正規からの厳密な抽出に
      なり（項目 16 の切断した走査より単純）、周辺化した更新は正の棄却を外す。抽出は回転の軌道に沿って動き回るが、
      回転した要約はどれも軌道の関数なので影響しない。
    - **抽出の回転と揃え（決定）。** 抽出 $s$ ごとに標準化負荷 $\boldsymbol\lambda_{js}=(\mathbf a_{js}/c)/
      \sqrt{1+\lVert\mathbf a_{js}/c\rVert^2}$（ロジットでは $c=1.702$。§41.6、mirt の `summary()`。プロビットと
      段階反応モデルでは $c=1$ で、正規累積の尺度そのもの）を作り、次を行う。
      1. **基準の向き。** $\bar{\mathbf M}=S^{-1}\sum_s\boldsymbol\Lambda_s\boldsymbol\Lambda_s^\top$ は不変で、
         その上位 $K$ 個の固有ベクトルと固有値から $\mathbf L_0=\mathbf V_K\mathbf E_K^{1/2}$（主軸）を作る。
      2. **プロクラステス。** SVD $\boldsymbol\Lambda_s^\top\mathbf L_0=\mathbf U\mathbf D\mathbf V^\top$ から
         $\mathbf R_s=\mathbf U\mathbf V^\top$ として $\boldsymbol\Lambda_s\mathbf R_s$（Schönemann, 1966）。軌道に
         沿ったずれを除き、すべての抽出が同じ谷から回転を始めるようにする。これがないと、局所最小が複数ある基準
         （geomin）では抽出ごとに違う最小に落ちる。
      3. **回転。** 単位行列から始めて `flexpyirt.rotate(Λ_s R_s, method=rotation, **rotation_options)`。
         `FitResult.loadings()` と同じコード、基準、既定、ニュートンでの仕上げ、列の反転（§41.6）。これで
         $\boldsymbol\Lambda_s^*$、$\boldsymbol\Phi_s$、$\mathbf T_s$ を得る。1 回の呼び出しは抽出あたり oblimin で約 10 ms、
         geomin で約 40 ms（8 項目、2 因子。2026-12-04 に測定）。`jax.vmap` で GPA を抽出についてベクトル化すると遅く
         （ベクトル化した `while_loop` は最も遅い抽出が止まるまで回る）、ニュートンでの仕上げがないと geomin の一部の
         抽出が収束しなかったので、使わない。
      4. **符号と順序。** 回転の基準は列の符号つき置換で不変なので、各抽出を基準に合わせる。列の置換
         $\mathbf P_s$ と符号 $\mathbf S_s$ は $\operatorname{tr}(\mathbf S_s\mathbf P_s^\top\boldsymbol\Lambda_s^{*\top}
         \boldsymbol\Lambda_{\text{ref}})$ を最大にするもので、$|\boldsymbol\Lambda_s^{*\top}
         \boldsymbol\Lambda_{\text{ref}}|$ の線形割り当て（Kuhn, 1955。`scipy.optimize.linear_sum_assignment`）と、
         対応した要素の符号で決める。最初の基準は $\mathbf L_0$ を回転したもので、その後は揃えた抽出の平均を基準にして、
         どの抽出も変わらなくなるまで繰り返す（最大 20 回）。これは Papastamoulis & Ntzoufras（2022）の回転・符号・
         置換のアルゴリズムの符号と置換の段階。
      $\mathbf G_s=\mathbf R_s\mathbf T_s^{-\top}\mathbf P_s\mathbf S_s$（斜交。直交回転では $\mathbf T_s$）とし、
      報告する傾きは $\mathbf A_s\mathbf G_s$（§41.7 の BA-EM の $\mathbf A^*$）、受検者は
      $\mathbf S_s\mathbf P_s^\top\mathbf T_s^\top\mathbf R_s^\top\boldsymbol\theta_{is}$ で、これはすべての
      $\eta_{ij}$ を保つ。$\boldsymbol\Phi_s$ も同じく置換して反転する。`rotation="none"` は手順 2 と 4 だけを行う
      （主軸の向き）。BA-EM の `"none"` と違い、アンカーの項目によらない。
    - **要約。** $\hat R$、bulk と tail の ESS、MCSE、分位点は、揃えた抽出で計算した `summary()` のもの。揃えは
      基準を通してすべての抽出を使うが、これはラベルを付け直すどの方法でも同じ（Papastamoulis & Ntzoufras,
      2022）。共通性 $h_{js}^2=\lVert\boldsymbol\lambda_{js}\rVert^2$、切片、閾値は不変で、揃える必要はない
      （$\boldsymbol\theta\sim N(\mathbf 0,\mathbf I)$ なので $d_j$ は $\mathbf R$ で変わらない）。
      `GibbsResult.loadings` は $\boldsymbol\Lambda^*_s$（連鎖、抽出、項目、$K$）、`communality` は $h^2_s$、`a` は
      回転した傾き $\mathbf A_s\mathbf G_s$、`factor_correlation` は $\boldsymbol\Phi_s$（直交回転では `None`）を持つ。
      `summary()` の行は負荷の `("F1", item)`、…、`("h2", item)`、`("a1", item)`、…、`("cor", "F1~F2")`。カーネルが
      累積する受検者のモーメントは抽出時の向きなので、`theta_mean`/`theta_sd` は回転した受検者の抽出から作り、
      `store_theta=True` が要る（そうでなければ NaN）。
    - **移動。** 残すもの: 両方のリンク、両方の項目の更新、段階反応モデル、位置の移動（厳密。$\mathbf a_j$ の
      事前平均は入らない）、$\boldsymbol\Phi=\mathbf I$ での項目 16 の因子ごとの尺度の移動。尺度の移動は
      $\mathbf A$ の列を $s>0$ 倍してすべての符号を保つので、ガンマの提案と傾きの事前分布の比は $\mu_a=0$、切断なしの
      項目 16 のものになる。$(\mathbf A,\boldsymbol\theta)$ を一様に無作為に回転する移動は確率 1 で受理され、回転した
      要約を何も変えないので加えない。**扱わないもの:** 多群（拒否。BA-EM も探索的モデルでは多群を拒否する、
      §41.3。焦点群の因子ごとの平均と SD は回転で不変ではないので、後処理に要る不変性を事後分布が失う）、
      当て推量（項目 16 と同じ）、Rasch の形（回転する自由な傾きがない）、ASIS（項目 16 と同じ）。
    - **カーネル。** 静的なフラグ 1 つ、`Moves(unconstrained_slopes=True)` で、`factors=True` とだけ使う。拡大データの
      更新（2 値と段階反応）では $\mathbf a_j$ を $N(\mathbf Q_j^{-1}\mathbf t_j,\mathbf Q_j^{-1})$ から（コレスキー
      分解で）まとめて抽出し、両方の周辺化した更新では正の棄却を外す。データはすべて 1 の `slope_mask` を、事前分布は
      $\mu_a=0$ を持つ。確認的なパターンと 1 因子の抽出はこのフラグを通らないので、ビット単位で変わらない。回転と
      揃えは Python の外側の層の NumPy と SciPy（`_gibbs_exploratory.py`）で、jit の外で行う。
    - **検証。** $K=2$ での同時分布の検定（項目 9）を回転不変な統計量で行う。$\mathbf A\mathbf A^\top$ の要素、
      $\lVert\boldsymbol\theta_i\rVert^2$、$\mathbf a_j^\top\boldsymbol\theta_i$、切片または閾値を、素朴な掃引、各移動、
      すべての移動、ロジスティックのリンク、段階反応の項目で調べ、壊した版が失敗する（MCSE の 8 倍超）ことも確かめる。
      回転を除いた負荷行列の回収: 真値へのプロクラステスの後、因子ごとのタッカーの一致係数が 0.95 を超える。回転した
      負荷の事後平均が `with_exploratory_factors` の `fit()` と `loadings()` に一致する（ロジスティック 2PL、中程度の
      $N$）。既知の置換と符号の反転を入れた合成の抽出での揃え。決定性と指定の誤り。
    - **外部の参照値（V95m）。** 同じモデルと事前分布（制約のない $\mathbf a_j\sim N(\mathbf 0,\sigma_a^2\mathbf I)$、
      $\boldsymbol\theta_i\sim N(\mathbf 0,\mathbf I)$）の NumPyro の NUTS:
      `validation/numpyro/v95m_exploratory_reference.py` → `tests/reference/gibbs/v95m_exploratory_numpyro.json`。
      回転不変な量、すなわち共通性、切片、$\boldsymbol\Lambda\boldsymbol\Lambda^\top$ の非対角要素、受検者の一部の
      $\lVert\boldsymbol\theta_i\rVert^2$ を V95g と同じく比べる。両方のサンプラーの回転した負荷も、それぞれ上の手順で
      揃えて比べる。
18. **段階 C: 多因子と当て推量（決定と実装、2026-12-04）。** 項目 16 は `factors=` つきの 3PL を拒否した。この
    項目でそれを加える。`gibbs_probit_3pl` と `gibbs_logistic_3pl` は、項目 16 の 2PL のサンプラーと同じく
    `factors=` と `correlated=` を取る。
    - **モデル。** $P(y_{ij}=1\mid\boldsymbol\theta_i)=g_j+(1-g_j)F(\mathbf a_j^\top\boldsymbol\theta_i+d_j)$
      （$F=\Phi$ またはロジスティック関数）。パターン $\mathbf Q$、$\boldsymbol\theta_i\sim N(\mathbf 0,\boldsymbol\Phi)$
      と事前分布は項目 16、$g_j\sim\mathrm{Beta}(\alpha_g,\beta_g)$ は項目 15 のもの。Béguin & Glas (2001) が同じ
      2 つの拡大（$W$ と Albert の $Z$、正規累積）で抽出した補償型の多次元 3PL である。
    - **$W$ を与えたとき（決定）。** $W_{ij}$ は項目 15 と同じく、すべての因子を使う線形予測子
      $\eta_{ij}=\mathbf a_j^\top\boldsymbol\theta_i+d_j$ で抽出する。$W$ を与えると
      $P(W\mid\boldsymbol\theta,\mathbf a,\mathbf d)=\prod F(\eta_{ij})^{W_{ij}}(1-F(\eta_{ij}))^{1-W_{ij}}$ は $W$ を応答と
      する項目 16 の多次元 2PL で、$g$ はそのベータの条件付き分布にしか入らない。したがって項目 16 のすべての更新が、
      $y$ の代わりに $W$ を使ってそのまま使える: 拡大（$Z$ または $\omega$）、受検者の多変量正規、両方の項目の更新
      （座標ごとに切断した傾きを持つ拡大した更新と、$Z$ または $\omega$ を周辺化して $W$ を残す周辺化した更新）、
      そして $\boldsymbol\theta$ だけに依存する相関の更新。両方のリンク。
    - **傾きをマスクした同時の更新（決定）。** 項目 15 と同じく、$W$ を与えた抽出のあとに、$W$ と拡大を周辺化した
      $p(\mathbf a_j,d_j,g_j\mid\boldsymbol\theta,\mathbf y)$ の独立 Metropolis を行う（van Dyk & Park, 2008）。座標は
      $\mathbf b_j=(\mathbf a_j,d_j,\lambda_j)$、$\lambda_j=\operatorname{logit}g_j$ の $K+2$ 個。目標は
      $\sum_im_{ij}\{y_{ij}\log(g_j+(1-g_j)F(\eta_{ij}))+(1-y_{ij})\log((1-g_j)F(-\eta_{ij}))\}$
      （$\eta_{ij}=(\mathbf q_j\odot\mathbf a_j)^\top\boldsymbol\theta_i+d_j$）に、自由な傾きと $d_j$ の正規の事前分布と、
      $\alpha_g\log g_j+\beta_g\log(1-g_j)$（ベータ事前分布とロジットのヤコビアン $g_j(1-g_j)$ の積）を足したもの。
      固定した傾きは項目 16 の周辺化した更新と同じく詰め物の座標: $\eta$ は $\mathbf q_j\odot\mathbf a_j$ を見るので
      その勾配とヘッセ行列の成分は 0 で、ヘッセ行列の対角に $-1$ を置き、結合はない。固有値の下限
      （$K+2$ 座標すべての負のヘッセ行列に $10^{-2}$）はそれらに触れず（固有値 1、不変部分空間）、自由なブロック
      だけに働く。これは項目 15 の下限を自由な座標に制限したものである。開始点（自由な傾きはすべて $\mu_a$、
      $d_j$ は事前分布の平均の当て推量を除いた正答率から項目 15 と同じく $\sqrt2\,\Phi^{-1}(p_j)$、$\lambda_j$ は
      事前分布の平均）、ニュートン法の歩み、提案の雑音はマスクするので、固定した傾きは開始点、モード、提案で
      0 のままで、比では打ち消し合う。下限を付けた精度はブロック対角なので、自由な座標の提案は精度の自由な
      ブロックを持つ正規分布になる。**ロジットのもの以外にヤコビアンはない**: マスクは座標の部分空間を選ぶだけで、
      自由な座標がそのままパラメータである。自由な傾きのどれかが $\le0$ の提案は棄却する（自由な傾きはそれぞれ
      正に切断した事前分布を持つ）。$K=1$ ですべての項目がその因子に負荷するとき、これは項目 15 の更新になる。
    - **移動（決定: 変えない）。** 位置の移動（$\boldsymbol\theta_i\mapsto\boldsymbol\theta_i-\boldsymbol\mu$、
      $d_j\mapsto d_j+\mathbf a_j^\top\boldsymbol\mu$）と各尺度の移動（$\boldsymbol\Phi$ を固定して
      $\theta_{ik}\mapsto\theta_{ik}/s$、$a_{jk}\mapsto a_{jk}s$）はすべての $\eta_{ij}$ を変えない。尺度の移動の交差項
      $B_k$ は受検者の事前分布 $N(\mathbf 0,\boldsymbol\Phi)$ から来るもので、尤度から来るものではない。相関の更新は
      尤度に入らない $\boldsymbol\Phi$ だけを変える。どれも $g$ を動かさない。したがって
      $P(\mathbf y\mid\boldsymbol\eta,\mathbf g)$ はどの移動でも不変で、どれも項目 16 の比で
      $p(\boldsymbol\theta,\mathbf a,\mathbf d,\boldsymbol\Phi\mid\mathbf g,\mathbf y)$ を目標にする。ベータ事前分布は
      入らない。$W$ はそのあと古くなり、項目 15 と同じく次の掃引で抽出し直す。
    - **掃引。** $W$、拡大、受検者、$W$ を与えた項目、$g\mid W$、同時の更新（`guessing_step="joint"`、既定）、
      相関の更新、母集団の更新（多群の直交因子）、位置の移動、尺度の移動。$W$、$g$、同時の更新は項目 15 と同じく
      拡大の鍵の `fold_in` から乱数を取るので、**$K=1$ の因子の掃引は項目 15 の 3PL の抽出を返す**（2 チェーン × 60 掃引で相対差の最大
      $1.3\times10^{-11}$。両方のリンク、`guessing_step` の両方の値、両方の項目の更新、多群）。
    - **識別（決定）。** 項目 16 の条件はそのまま成り立ち、そのまま検査する: 位置と尺度は事前分布、回転は
      $\mathbf Q$ のゼロ、反転は正の傾き。$g_j$ は 1 つの項目のもので、尤度は $\eta$ を通してしか
      $\boldsymbol\theta$ に依存しないので、当て推量は回転の自由度を増やさない。しかし $g_j$ は
      $\mathbf a_j^\top\boldsymbol\theta$ に沿った項目 $j$ の曲線の下端、つまりその項目が負荷する因子で低い受検者から
      学ばれ、その受検者の位置がどれだけよく決まるかは、各因子を測る項目の数による。ある因子の項目が 2 つで、
      どちらにも下側漸近線があると、$g_j$、$d_j$ とその因子の傾きが互いに置き換わり、因子の位置は主に
      $\boldsymbol\Phi$ を通して決まる。**決定:** 当て推量があり $K\ge2$ のとき、どの因子にも自由な傾きを持つ項目が
      3 つ以上要る（3 指標の規則。Bollen, 1989）。満たさなければ `IdentificationError`。これは保守的な規則で、
      必要条件ではない（ベータ事前分布が事後分布を正則に保つ）。$K=1$ には適用しない。それは項目 15 で、
      このような検査はない。
    - **引き続き拒否するもの。** 当て推量つきの段階反応の項目と当て推量つきの Rasch の形（項目 15）。相関のある
      因子の多群、因子つきの ASIS と HMC の項目の更新（項目 16）。当て推量つきの探索的因子（項目 17、並行して
      開発中。2 つのうち後にマージされる方が、`sweep` で `State.g` のある `Moves(unconstrained_slopes=True)` を
      拒否する）。4PL。
    - **カーネル。** 新しいフィールドはない。`State.g` のある `_sweep_factors` は、多因子の線形予測子で
      `_draw_indicators` により $W$ を抽出し、$W$ に項目 16 の更新を行い、続いて `_draw_guessing` と新しい
      `_joint_guessing_items_factors` を行う。`sweep` は `State.g` のある `Moves(factors=True)` をもう拒否せず、
      段階反応の項目や `common_slope` との組み合わせは引き続き拒否する。テスト専用の新しい 2 つのフラグで
      わざと壊す: `guessing_all_factors=False` は 1 つ目の因子の線形予測子 $\theta_{i1}a_{j1}+d_j$ だけで $W$ を
      抽出し、`joint_guessing_all_slopes=False` は 1 因子の更新と同じく、同時の更新で 1 つ目の傾きの符号だけを
      検査する。
    - **結果。** 項目 16 と同じで、`g` と項目 15 の行 `("g", 項目)` が加わる。`settings["model"]` は `"3pl"`、
      `settings["n_factors"]` は $K$。
    - **照合。** 項目 16 の 2 因子のパターン（因子ごとに 2 項目と交差負荷の項目 1 つ、したがってどの因子にも
      3 項目）で、$g_j$ を Beta(2, 5) 事前分布から抽出した同時分布の検定（項目 9）: $W$ を与えた更新だけ
      （`guessing_step="conditional"`）、各移動、周辺化した更新、同時の更新、すべてを合わせたもの。プロビットと
      ロジット、相関のある因子と直交因子、3 群の直交因子。傾き（交差負荷を含む）、切片、2 つの当て推量、
      $\theta$ の両方の座標、相関の平均と分散が MCSE の 4 倍以内。壊した 2 つのフラグはどちらもこの検定に
      落ちなければならない（MCSE の 8 倍超）。$K=1$ で項目 15 の 3PL のカーネルと抽出ごとに一致。負荷、相関、
      $g$ の回収。決定性と指定の誤り。
    - **外部の参照（V95n）。** この事前分布でこのモデルを抽出する R のパッケージはない（MCMCpack には 3PL が
      なく、sirt の `mcmc.3pno.testlet` は独自の事前分布を持つプロビットのテストレットモデル）。同じモデルと
      事前分布の NumPyro の NUTS（ロジスティック、交差負荷のある相関した 2 因子）:
      `validation/numpyro/v95n_factors_3pl_reference.py` → `tests/reference/gibbs/v95n_factors_3pl_numpyro.json`。
      V95g と同じく比べる。$g$ と相関の ESS と $\hat R$ を両方のサンプラーについて報告する。
    - **混合（V95n で測った）。** 600 人、10 項目、ロジスティック、同時の更新、ウォームアップ 1,000 のあと
      4 チェーン × 5,000 抽出（292 秒）: $g_j$ のバルク ESS は 2,393 から 4,322（中央値 3,225）、最大の
      $\hat R$ 1.0020。相関は 1,057、$\hat R$ 1.0025。傾きと切片は 1,906 から 3,963。受理率: 同時の更新 0.78、
      相関の更新 0.98、尺度の移動 0.88。ESS がもっとも小さいのは相関（ここでは 2PL と比べていない）。
      プロビットの模擬データで 4 × 500 抽出では $\hat R$ が 1.11 になったので、短いプロビットの実行にはもっと抽出が要る。
19. **段階 C: 相関のある因子の多群（決定と実装、2026-12-04）。** 項目 16 は `factors=` の `correlated=True` と
    `group=` の組み合わせを拒否していた。この項目は `gibbs_probit_2pl`、`gibbs_logistic_2pl`、`gibbs_probit_graded`
    でその拒否をなくす。（項目 17 と 18 は探索的モデルと当て推量のある多因子で、
    この項目はそれらに依存しない。当て推量と相関のある因子と多群の 3 つの組み合わせは、当面拒否する（`_run` の
    `SpecificationError`）。検定したのは 2 つずつの組み合わせで、3 つ同時ではない。）
    - **BA-EM がすること（§15.43、`Model.with_groups`）。** 各群の `Normal` はすべての因子に当てはまり、`cor_ij` は
      **基準群を含むすべての群で** `with_factors(correlated=...)` に従い、`Normal.free()` は焦点群の因子の平均と分散を
      自由にする（mirt の `multipleGroup(..., invariance = c(anchors, "free_means", "free_var"))` と `COV = F1*F2`）。
      基準群の平均は 0、分散は 1 で、各因子の位置と尺度を固定する。相関は自由のまま。
    - **モデルと識別（決定）。** 同じものをベイズモデルとして: 基準群（$g=1$）は
      $\boldsymbol\theta_i\sim N(\mathbf 0,\boldsymbol\Phi_1)$、各焦点群 $g\ge2$ は
      $\boldsymbol\theta_i\sim N(\boldsymbol\mu_g,\boldsymbol\Sigma_g)$、$\boldsymbol\Sigma_g=\mathbf D_g
      \boldsymbol\Phi_g\mathbf D_g$、$\mathbf D_g=\operatorname{diag}(\sigma_{g1},\dots,\sigma_{gK})$: 自分の平均ベクトル、
      因子ごとの自分の SD、自分の相関行列を持つ。各因子の位置と尺度は基準群（平均 0、SD 1。§4.5、Mislevy, 1984）、
      回転は $\mathbf Q$ のゼロ、反転は正の傾きで固定する（項目 16 と同じ）。項目パラメータはすべて群に共通
      （すべての項目がアンカー）で、これが焦点群の尺度をつなぐ。BA-EM との違いと理由: (a) 焦点群の平均と SD は
      項目 13 と同じくすべて自由（BA-EM は焦点群を `Normal.standard()` にできる。Gibbs のサンプラーにはまだ群ごとの
      潜在分布の指定がない）。(b) 分散ではなく SD。事前分布を項目 13 の SD への半正規型の事前分布にするため
      （Gelman, 2006）。(c) そもそも事前分布がある。共分散は逆ウィシャートの事前分布を置かずに SD と相関行列に
      分ける（Barnard, McCulloch & Meng, 2000）。そうすればどの群の相関にも項目 16 の LKJ 事前分布を置いて同じ
      偏相関の更新で抽出でき、SD は項目 13 の事前分布のままで、NumPyro でも同じ事前分布を書ける（V95o）。
    - **事前分布。** $\mu_{gk}\sim N(m_\mu,s_\mu^2)$、$\sigma_{gk}\sim N(m_\sigma,s_\sigma^2)$ を $\sigma_{gk}>0$ に
      切断（項目 13 の `GibbsPriors` のフィールドで、どの因子も同じ）、基準群を含むすべての群で
      $\boldsymbol\Phi_g\sim\mathrm{LKJ}(\eta)$（`correlation_concentration`）、項目は項目 16 のとおり。すべて独立。
    - **完全条件付き分布。** 群 $g$ の受検者数を $n_g$、$\mathbf r_i=\boldsymbol\theta_i-\boldsymbol\mu_g$、
      $\mathbf u_i=\mathbf D_g^{-1}\mathbf r_i$、$\boldsymbol\Psi_g=\boldsymbol\Phi_g^{-1}$ として:
      1. 受検者: 受検者自身の事前分布を使う項目 16。$\mathbf P_i=\boldsymbol\Sigma_g^{-1}+
         \sum_jm_{ij}w_{ij}\mathbf a_j\mathbf a_j^\top$ とし、項目 16 の $\mathbf r_i$ に
         $\boldsymbol\Sigma_g^{-1}\boldsymbol\mu_g$ を足す（$g=g(i)$）。
      2. 項目: 変わらない（$\boldsymbol\theta$ にしか依存しない）。
      3. 各焦点群で $\boldsymbol\mu_g\mid\boldsymbol\Sigma_g,\boldsymbol\theta\sim
         N(\mathbf P^{-1}\mathbf t,\mathbf P^{-1})$、$\mathbf P=n_g\boldsymbol\Sigma_g^{-1}+\mathbf I/s_\mu^2$、
         $\mathbf t=\boldsymbol\Sigma_g^{-1}\sum_{i\in g}\boldsymbol\theta_i+m_\mu\mathbf 1/s_\mu^2$: 厳密な抽出。
      4. 各焦点群で $k=1,\dots,K$ の順に、残りを与えた $\sigma_{gk}$。$x=-\log\sigma_{gk}$ で（$\sigma$ の密度は
         $\sigma^{-n_g}e^{-\frac12\sum_i\mathbf u_i^\top\boldsymbol\Psi_g\mathbf u_i}\pi_\sigma(\sigma)$、
         $d\sigma=\sigma\,dx$）
         $$\log\pi(x)=(n_g-1)x-\tfrac12A_{gk}e^{2x}-B_{gk}e^{x}+\log\pi_\sigma(e^{-x}),\quad
         A_{gk}=\Psi_{g,kk}\sum_{i\in g}r_{ik}^2,\ B_{gk}=\sum_{i\in g}r_{ik}\sum_{l\ne k}\Psi_{g,kl}u_{il}.$$
         項目 16 の相関のある尺度の移動と同じ形で、$N-J_k$ の代わりに $n_g-1$。提案の中心と尺度は最初の 3 項の
         $x$ でのラプラス近似（モード $e^{\hat x}=(-B+\sqrt{B^2+4A(n_g-1)})/(2A)$、曲率
         $-e^{\hat x}\sqrt{B^2+4A(n_g-1)}$）で、独立 Metropolis の比に SD の事前分布と提案密度を加える。
         **提案はラプラスの正規分布だけではなく防御的混合**（Hesterberg, 1995）
         $0.9\,N(\hat x,s^2)+0.1\,t_4(\hat x,s^2)$ にする: モードより下では目標が $e^{(n_g-1)x}$ と指数的に
         減衰し、これは正規分布の裾より重いので、モードより遠く下にある現在値（事後分布が 0.7 付近なのに
         $\sigma=1$ から始めたチェーン）からの独立な更新では $q(x)$ が $\pi(x)$ より数十ナット小さく、すべての提案を
         棄却する。シミュレーションのデータで見つけた（4 チェーンすべてが数百掃引のあいだ止まった）。$t$ の成分が
         その裾での重要度比を抑える。モードの近くでは受理率は約 0.98。
         $\boldsymbol\Phi_g=\mathbf I$ では最初の 3 項は項目 13 のガンマの目標
         （$e^{2x}=\sigma^{-2}\sim\mathrm{Gamma}((n_g-1)/2,A/2)$）で、ここではそのラプラスの提案で近似する。
         直交因子では項目 13 のコードをそのまま使う。
      5. 基準群を含むすべての群で $\boldsymbol\Phi_g\mid\boldsymbol\mu_g,\mathbf D_g,\boldsymbol\theta$:
         $p(\boldsymbol\theta_{g}\mid\cdot)\propto|\mathbf D_g|^{-n_g}|\boldsymbol\Phi_g|^{-n_g/2}
         \exp(-\frac12\operatorname{tr}\boldsymbol\Phi_g^{-1}\mathbf S_g)$、
         $\mathbf S_g=\sum_{i\in g}\mathbf u_i\mathbf u_i^\top$（基準群では $\mathbf u_i=\boldsymbol\theta_i$）。
         これは $N$ を $n_g$ に置き換えた項目 16 と同じ $\boldsymbol\Phi_g$ の関数なので、項目 16 の偏相関の更新を
         群ごとに $(\mathbf S_g,n_g)$ で行い、群について `vmap` する。$n_g<K$ では散布行列が特異になるが、事後分布は
         （LKJ 事前分布が正則なので）正則。更新の開始点にはすでにリッジがある。焦点群は同じ防御的混合
         （ラプラスの位置と尺度の多変量 $t_4$ を 0.1 の成分とする）から提案する: その相関は焦点群の SD に従い、SD が
         大きくずれているあいだは $\operatorname{atanh}z$ での目標が凹でさえないので、ラプラスの正規分布だけでは
         ここでも止まった。基準群は項目 16 の更新をそのまま使う（SD は 1 に固定）。これで $G=1$ が項目 16 と一致する。
      手順 3–5 は項目の後に行い、項目 16 の相関の更新と母集団の更新に代わる。$n_g\ge2$ が要る（項目 13 と同じ）。
    - **位置の移動。** 項目 16 の $T_{\boldsymbol\mu}$（$\boldsymbol\theta_i-\boldsymbol\mu$、切片または閾値に
      $+\mathbf a_j^\top\boldsymbol\mu$、$\boldsymbol\mu_g-\boldsymbol\mu$）。焦点群の受検者の事前分布は
      $\boldsymbol\theta_i-\boldsymbol\mu_g$ にしか依存せず $\boldsymbol\Sigma_g$ は動かないので、$\pi(\boldsymbol\mu)$ は
      $\boldsymbol\Phi=\boldsymbol\Phi_1$ とした項目 16 の正規分布: 精度 $n_1\boldsymbol\Phi_1^{-1}+\sum_jn_j\mathbf a_j
      \mathbf a_j^\top/\sigma_d^2+(G-1)\mathbf I/s_\mu^2$ の厳密な抽出。
    - **尺度の移動**、因子ごとに 1 つ: $\theta_{ik}/s$（すべての受検者）、$a_{jk}s$、焦点群の $\mu_{gk}/s$ と
      $\sigma_{gk}/s$。**どの $\boldsymbol\Phi_g$ も固定する。** すると焦点群の受検者の $\mathbf u_i$ は変わらず、
      その事前密度は $1/\sigma_{gk}$ からの因子 $s$ だけ変わり、$s^{\sum_{g\ge2}n_g}$ になる。$|J|=s^{J_k-N-2(G-1)}$、
      $v=-\log s$ として
      $$\log\pi(v)=(n_1+2(G-1)-J_k)v-\tfrac12A_ke^{2v}-B_ke^{v}+\sum_j\log\pi_a(a_{jk}e^{-v})+
      \sum_{g\ge2}\big(\log\pi_\mu(\mu_{gk}e^{v})+\log\pi_\sigma(\sigma_{gk}e^{v})\big)$$
      で、$A_k$、$B_k$ は基準群の受検者と $\boldsymbol\Psi_1$ による項目 16 のもの。提案は $N-J_k$ の代わりに
      $n_1+2(G-1)-J_k$ とした項目 16 の最初の 3 項のラプラス近似で、比に傾きと母集団の事前分布を加える。$G=1$ では
      項目 16、$\boldsymbol\Phi_g=\mathbf I$ では項目 16 の多群の直交の移動になる。移動には $n_1+2(G-1)>J_k$ が要り、
      これまでと同じく確かめる。
    - **カーネル。** 新しいフィールドはない: 多群では `State.correlation` の形が $(G,K,K)$（0 番が基準群）で、
      `State.group_mean` と `State.correlation` の両方がある `_sweep_factors` が手順 3–5
      （`_population_correlated`）を選び、移動に $\boldsymbol\Phi_1$ を渡す。この組み合わせは以前は
      `SpecificationError` を投げたので、**既存のどの設定も新しいコードに届かず**、その抽出はビット単位で同じ。
      乱数の流れ: 母集団の更新は受検者の鍵の `fold_in(key, 1)`、相関の更新は項目 16 と同じく `fold_in(key, 2)` を
      使い、基準群の抽出はその鍵そのもの、焦点群 $g$ はその `fold_in(·, g)` を使う。したがって
      **新しいコードの 1 群のカーネル実行**（$G=1$、`State.correlation` の形 $(1,K,K)$）は項目 16 の相関のある
      サンプラーと抽出ごとに（丸め誤差まで）一致する。テスト専用のフラグ 1 つで壊す:
      `population_cross_term=False` は手順 4 から $B_{gk}$ を落とす（そこで $\boldsymbol\Phi_g$ を $\mathbf I$ として
      扱う）。尺度の移動は既存の `scale_cross_term=False` と `scale_shape_offset` で壊す。
    - **結果。** 相関のある因子の多群では `GibbsResult.factor_correlation` の形が
      (チェーン, 抽出, $G$, $K$, $K$)（基準群が先）。`group_mean`/`group_sd` は直交の場合と同じく因子の軸を持つ。
      `correlation_acceptance` は群の平均、`group_sd_acceptance` は焦点群と因子の平均。`summary()` は直交の場合の
      `("group_mean", "g:F1")` と `("group_sd", "g:F1")` に加え、群（基準群を含む）と組ごとに
      `("cor", "g:F1~F2")` を持つ。
    - **照合。** 項目 16 の 2 因子のパターンと 3 群（基準群 8 人、焦点群 4 人ずつ）で、すべての
      $\boldsymbol\Phi_g$ を LKJ 事前分布から、焦点群の $\boldsymbol\mu_g$、$\boldsymbol\sigma_g$ をその事前分布から
      抽出した同時分布の検定（項目 9）: 素朴な掃引、各移動、周辺化した更新、すべてを合わせたもの、ロジスティックの
      リンク、段階反応の項目。2 つの傾き、基準群と焦点群の $\theta$ の 1 座標、焦点群の平均、焦点群の SD、基準群と
      焦点群の相関の平均と分散が MCSE の 4 倍以内。`population_cross_term=False` と 1 群の形の尺度の移動はこの検定に
      落ちなければならない（MCSE の 8 倍超）。シミュレーションのデータで焦点群の平均、SD、相関を回収する。$G=1$ の
      カーネルと項目 16 の一致、決定性、要約の行。**測定（2026-12-04）:** すべて通る。素朴な掃引の最大の $|z|$ は 1.5。
      $B$ を落とした SD の更新は MCSE の 17.2 倍（焦点群の SD、LKJ(0.5)、80,000 掃引）、1 群の形の尺度の移動は 26.0 倍
      （焦点群の平均の分散）で落ちる。既存の設定は変更前のコードとビット単位で一致する。
    - **外部の参照（V95o）。** このモデルを抽出する R のパッケージはない（項目 16）。同じモデルと事前分布の
      NumPyro の NUTS（群ごとの `LKJCholesky(K, η)`、焦点群の平均は `Normal`、SD は `TruncatedNormal`、
      $\boldsymbol\theta_i=\boldsymbol\mu_g+\boldsymbol\sigma_g\circ\mathbf L_g\mathbf z_i$）:
      `validation/numpyro/v95o_factors_groups_reference.py` →
      `tests/reference/gibbs/v95o_factors_groups_numpyro.json`。V95g と同じく比べる（自由な傾き、切片、焦点群の
      平均と SD、各群の相関の平均と SD が差の MCSE の 4 倍以内、受検者の一部は 4.5 倍以内）。2026-12-04: 300/150/150 人、
      10 項目、相関 0.4/0.7/0.0。NUTS 4 × 25,000、発散なし、最大の $\hat R$ 1.0003。最大の $|z|$ は 2.8（相関）、受検者は
      2.9、受検者の $z^2$ の平均 1.09 / 1.02。焦点群の SD と相関の更新の受理率 0.97、尺度の移動 0.94。
    - **多群でまだ扱わないもの:** 項目 16 が扱わないものすべて（ASIS、Rasch の形、当て推量）と、群ごとの潜在分布の
      指定（$N(\mathbf 0,\boldsymbol\Phi)$ に固定した焦点群や、群に共通の相関）。
20. **大きな $N$ での BA-EM `fit()` との一致（決定、2026-12-04）。** サンプラーが `experimental` を出る前に
    残っていた段階（項目 1）。項目 9 の同時分布の検定と NUTS の参照値は、小さな $N$ で各サンプラーを自分の事後分布と
    照合するが、ライブラリの他の部分の照合の基準である MML 推定量とは一度も比べていない。Bernstein–von Mises の
    定理により、受検者が多く、事前分布が $N$ とともに変わらなければ、項目と母集団のパラメータの事後分布は MML 推定値
    $\hat{\boldsymbol\xi}$ のまわりの $N(\hat{\boldsymbol\xi},\hat{\mathbf V})$（$\hat{\mathbf V}$ は観測情報の逆行列）に
    近い。したがって各パラメータの事後平均は `fit()` の推定値から SE のわずかな割合以内、事後 SD は SE に近くなければ
    ならない。追加するのはテストと文書だけ（サンプラーのコードは変えない）: `tests/test_experimental_gibbs_vs_fit.py`、
    ケースごとに `slow` のテスト 1 つ。
    - **ケース。** それぞれ自分のデータを（NumPy の固定したシードで）生成し、ギブスを 1 回（2 チェーン、ウォームアップ
      200、保存 500。項目の更新と移動は既定、事前分布は断りのない限り項目 3 / 11 / 13 / 15 / 16 の既定）と `fit()` を
      1 回（BA-EM、既定の求積、Oakes の SE）走らせる。

      | ケース | サンプラー | `fit()` のモデル | $N$ | 項目 | 比べるもの |
      |---|---|---|---|---|---|
      | ロジスティック 2PL | `gibbs_logistic_2pl` | `TwoPL`、MLE | 5,000 | 10 | $a_j$、$d_j$ |
      | Rasch | `gibbs_logistic_rasch` | `Rasch`（潜在分散は自由）、MLE | 5,000 | 10、$\tau=1.3$ | $d_j$、$\tau$ |
      | ロジスティック 3PL | `gibbs_logistic_3pl` | サンプラーと同じ事前分布の `ThreePL`、MAP | 5,000 | 10 | $a_j$、$d_j$、$g_j$ |
      | 多群 | `gibbs_probit_2pl(group=)` | 正規累積 2PL、3 群、項目は群間で等しい、MLE | 4,000 + 3,000 + 3,000 | 10 | $a_j$、$d_j$、焦点群の $\mu_g$、$\sigma_g$ |
      | 相関のある因子 | `gibbs_probit_2pl(factors=)` | 正規累積 2PL、`with_factors`（相関あり）、MLE | 5,000 | 6 + 6、交差負荷 1 つ | 自由な $a_{jk}$、$d_j$、$\rho_{12}$ |
      | 段階反応 | `gibbs_probit_graded` | 正規累積の段階反応、MLE | 5,000 | 4 カテゴリ 6 項目、2 値 2 項目 | $a_j$、$d_{jk}$ |

      $N$ を一致がより鋭くなる 20,000 ではなく 5,000〜10,000 にしたのは、Pólya–Gamma のサンプラーがこの CPU で
      反応 1 つ・掃引 1 回あたり約 2〜4 µs かかる（プロビットは約 0.5 µs）ため: 10,000 人 × 20 項目 × 6,000 チェーン掃引
      は 15 分を超えた。多群が 10,000 人なのは、焦点群のパラメータが自分の群の情報しか持たないため。
    - **プロビットとロジット（決定）。** `fit()` に正規累積のモデルはなく、プロビットの事後分布をロジスティックの MLE と
      $D=1.702$ で比べても検定にならない: 2 つの累積曲線は確率で最大 0.01 違い、この $N$ では推定値を SE の数倍動かす。
      代わりにテストファイルで `NormalOgiveGraded` を定義する。公開の項目モデルの契約（§20）で書いた正規累積の段階反応の
      項目モデルで、カーネルは組み込みの段階反応のカーネルの `log_sigmoid` を `log_ndtr` に替えたもの、2 カテゴリでは
      プロビット 2PL（$d=d_1$）。`fit()` の EM、SE、多群、多因子はカーネルによらない（§20。`test_custom_items.py` で
      再実装した 2PL と GRM は組み込みと機械精度で一致する）。カーネルのカテゴリ確率は単体テストで $\Phi$ と直接照合する。
      こうして多群、相関のある因子、段階反応のケースはプロビットのサンプラーで走らせる（5〜8 倍安くもある）。
      ロジットのリンクは 2PL、Rasch、3PL のケースで扱う。ロジスティックの段階反応モデルにはサンプラーがない（項目 14）。
    - **事前分布（決定）。** 3PL 以外はすべて MLE。サンプラーは既定の事前分布のまま
      （$a_j\sim N^+(1,1)$、$d_j\sim N(0,2^2)$、$\tau\sim N^+(1,1)$、$\mu_g\sim N(0,2^2)$、$\sigma_g\sim N^+(1,1)$、
      LKJ(1)）。これらは $N$ とともに変わらないので、事後平均を $O(1/N)$、つまり SE の $O(N^{-1/2})$ 倍だけ動かす:
      1 次ではずれは $\hat V\,\partial\log\pi(\hat\xi)$、SE を単位にすると $\mathrm{SE}\cdot|\partial\log\pi|$。ここでは
      SE が 0.06 未満、傾きが $(0.5,2.2)$（$|\partial\log\pi|=|a-1|\le1.2$）、切片が $(-3,3)$（$|d|/4\le0.75$）なので、
      ずれは最大でも約 0.07 SE（典型的な項目では 0.03）。$\mu_g$、$\sigma_g$、$\tau$ では 0.02 SE 未満。LKJ(1) は平坦。
      3PL は違う: $g_j$ は実際的などの $N$ でも識別が弱く（その MLE はしばしば境界にあるか大きく外れる）、事前分布は
      弱くない。そこで `fit()` にサンプラーと同じ事前分布を与える（$a$ に `NormalPrior(1, 1)`——0 での切断は $a>0$
      では定数——、$d$ に `NormalPrior(0, 2)`、$g$ に `BetaPrior(5, 17)`。`fit()` はこれらを自然な尺度でヤコビアンなしに
      扱い（§4.7）、サンプラーの事後分布と同じ）。すると `fit()` は事後最頻値で、SE は対数事後分布の曲率から来るので、
      BvM は同じ事後分布の平均と最頻値を比べることになる。`fit()` には潜在のパラメータの事前分布を与えられないので、
      他のケースは MLE にする: どのみちその潜在の事前分布はそろえられない。
    - **許容誤差（決定）。** 各パラメータ $x$ について、`fit()` の $\hat x$ と $\widehat{\mathrm{SE}}$、全抽出での事後平均
      $\bar x$ と SD $s_x$ で
      $$z=\frac{|\bar x-\hat x|}{\widehat{\mathrm{SE}}}<0.2+4\,
      \frac{\mathrm{MCSE}(\bar x)}{\widehat{\mathrm{SE}}},\qquad
      \Big|\frac{s_x}{\widehat{\mathrm{SE}}}-1\Big|<0.1+4\,\frac{\mathrm{MCSE}(s_x)}{s_x}.$$
      MCSE は bulk ESS から（項目 8）。系統的な部分の内訳: 平均は MLE から、上の事前分布によるずれ（0.07 SE 以下）、
      歪度が $O(N^{-1/2})$ の事後分布の平均と最頻値の差（SD の約 $\gamma/2$ 倍。この $N$ の 2PL 型のパラメータで
      0.05 SE 以下）、求積の誤差（$[-6,6]$ に 61 点、2 因子では $31^2$。無視できる）だけずれるので、0.2 はその和の約 2 倍。
      SD では、事後 SD と観測情報の逆行列は相対で $O(N^{-1/2})$（ここでは数パーセント）まで一致し、事前分布の曲率が
      $O(1/N)$ を加える。0.1 はその分。モンテカルロの部分: 2 × 500 の抽出で bulk ESS がおよそ 300〜1,000 なら
      $\mathrm{MCSE}/s\approx0.03$〜$0.06$ なので、MCSE の 4 倍はケースあたり 30〜40 個の標準化した誤差の最大より大きく
      （MCSE 自体の誤差も含む）、項目 9 と同じ。これらは結果を見る前に決めたもので、外れたパラメータは許容誤差を
      緩めて吸収せず、発見として報告する。
    - **扱わないもの。** 多群でも多因子でもないプロビット 2PL とプロビット 3PL（プロビットのリンクは多群、多因子、
      段階反応のケースで、3PL の当て推量の更新はロジスティック 3PL で扱う）、`item_step="hmc"` と ASIS（同じ事後分布の
      別の項目の更新）、多群の直交因子、未マージの PR の探索的モデル（項目 17）、当て推量つきの多因子（項目 18）、
      相関のある因子の多群（項目 19）。これらはマージされたらここにケースを足せる。受検者の事後分布は比べない:
      テストの長さが固定なのでどの $N$ でも広いままで、BvM が当てはまらない。
    - **ESS の下限（最初の実行のあとの決定、2026-12-04）。** モンテカルロの許容は MCSE の良さに依存し、MCSE には
      それなりの ESS が要る。最初の 3PL の実行（8,000 人）は 1,000 抽出あたり ESS 11〜112 で、許容が 1.2 SE に達し、
      照合はほとんど空だった。そこでテストは、比べるすべてのパラメータで `ess_basic`（`mcse_mean` の ESS）が 50 以上で
      あることも求める（このとき許容は最大 $4/\sqrt{50}=0.57$ SE）。他のケースは 89 以上。3PL はテストの費用（10 倍
      長い実行）ではこれを満たせないので下限を 10 とし、照合は弱くなる。これは許容誤差ではなく、下に発見として
      報告する。3PL のケースは 8,000 人から 5,000 人にした: 8,000 人でも ESS は良くならず、費用は 1.6 倍だった。
    - **結果（2026-12-04）。** 2 チェーン × 500 抽出、共有の高負荷の VM の 4 コアで（時間はそこでの実時間。ほぼすべてが
      ギブスで、`fit()` は 10〜35 秒）。$z$ と SD の比は上の定義のとおり。「上限」は最大値をとったパラメータ自身の
      許容。ESS は `ess_basic`。すべてのパラメータが上限の内にある。

      | ケース | パラメータ数 | $z$ の平均 | $z$ の最大（上限） | SD の比の範囲 | $\lvert$比 $-1\rvert$ の最大（上限） | ESS の最小 | 時間 |
      |---|---|---|---|---|---|---|---|
      | ロジスティック 2PL | 20 | 0.035 | 0.10 (0.42) | 0.95〜1.05 | 0.054 (0.21) | 246 | 6.5 分 |
      | Rasch | 11 | 0.039 | 0.10 (0.32) | 0.97〜1.02 | 0.027 (0.20) | 527 | 5.4 分 |
      | ロジスティック 3PL | 30 | 0.223 | 0.63 (0.84) | 0.92〜1.17 | 0.171 (0.34) | 25 | 7.0 分 |
      | 多群 | 24 | 0.064 | 0.15 (0.42) | 0.95〜1.07 | 0.065 (0.27) | 114 | 4.5〜17 分 |
      | 相関のある因子 | 26 | 0.059 | 0.21 (0.52) | 0.90〜1.06 | 0.096 (0.21) | 89 | 1.8 分 |
      | プロビットの段階反応 | 28 | 0.049 | 0.17 (0.45) | 0.94〜1.05 | 0.062 (0.19) | 281 | 3.4 分 |

      焦点群（多群）: $\mu_{\text{high}}$ 0.477 に対して 0.477（$z=0.01$）、$\sigma_{\text{high}}$ 1.191 に対して 1.193
      （0.06）、$\mu_{\text{low}}$ −0.330 に対して −0.333（0.09）、$\sigma_{\text{low}}$ 0.799 に対して 0.801（0.11）。
      因子相関 0.398 に対して 0.397（0.07）。Rasch の $\tau$ 1.318 に対して 1.317（0.06）。2PL 型の 5 つのケースの
      $z$ の平均 0.035〜0.064 はモンテカルロの誤差だけで生じる大きさ（MCSE 0.03〜0.06 SE）なので、系統的な差は
      0.2 の予算よりはるかに小さく、SD の比は MCSE の範囲で 1 のまわりに散らばる。多群の時間は VM の負荷で 4 倍
      変わった。同じ VM が空いていたとき（16 コアすべて）、`pytest -n 0` でモジュールは 8.5 分: ケースあたり 40〜130 秒
      （ロジスティックのケースが最も遅い）、メモリの最大 1.8 GB。
    - **発見（3PL）。** (1) **3PL の項目ブロックは大きな $N$ で混合が遅い**: ロジスティックのリンクで 5,000 人のとき
      1,000 抽出あたり ESS 25〜120、8,000 人で 11〜112、プロビット（`gibbs_probit_3pl`、同じ設定）で 8,000 人のとき
      9〜124、下の長い実行で 8,000 抽出あたり 256〜811。つまり抽出の 3〜12% で、他のモデルの 9〜90% に対して低い。
      原因はここでは調べていない（この項目ではサンプラーのコードを変えない。項目の更新は項目 15 のもの）。これにより
      3PL のケースは最も費用がかかり、照合は最も弱い（許容は最大 0.97 SE）。
      (2) **3PL の事後平均は MAP から系統的に、最大で SE の 4 分の 1 ずれる。** 短いテストの実行では $z$ が最大 0.63
      （項目 9）で、上限の内にあるのはモンテカルロの許容のおかげだけだったので、同じケースを手元で 2 チェーン ×
      4,000 抽出（ウォームアップ 500）で走らせ直した（ESS 256〜811。8 コアで 28 分）: $z$ の平均 0.14、最大 0.25
      （項目 9 の $a$、上限 0.39）、SD の比 0.92〜1.07。0.63 はモンテカルロの誤差だった。残るものは雑音ではない:
      10 項目すべてで $a_j$ の事後平均は MAP より上（0.12〜0.26 SE）、$d_j$ は下（0.10〜0.23 SE）で、$g_j$ は一致する
      （0.00〜0.12 SE）。符号と大きさは、歪んだ事後分布の平均と最頻値のずれ、抽出の周辺の歪度 $\gamma$ から SE を
      単位にした $\gamma s/2$ と合う: $a_j$ で 0.15〜0.31（$\gamma\approx0.3$〜$0.6$）、$d_j$ で −0.07〜−0.19。
      （この目安は $g_j$ には合わない。周辺の歪度は約 −0.4 で MAP より下へのずれを予測する。$g_j$ は有界でベータの
      事前分布を持ち、`fit()` が求めるのは同時の最頻値なので、周辺の歪度でその位置は決まらなくてよい。）5,000 人での
      3PL の事後分布は目に見えて正規でなく、2PL 型のモデル（$z$ の平均 0.04〜0.06 で、モンテカルロの誤差を超える
      系統的なずれの余地がない）より強いので、その系統的な差は許容誤差の 0.2 SE の予算をわずかに超える（最悪の
      パラメータで 0.25）。これはサンプラーではなく事後分布の性質: 事後平均と事後最頻値は別の推定値で、BvM が両者を
      一致させるのは $N$ が大きくなるにつれてだけ（8,000 人の実行の最大 0.37 は ESS 約 50 なので判断できない）。
      許容誤差は変えない。短いテストはモンテカルロの許容の内で通り、長い実行の値をここに記録する。
    - **項目 22 の後の再測定（2026-12-14）。** 上の結果と発見は、項目 22（#263）の周辺化した受検者
      ステップより前に測った。このステップは 1 因子の 3PL の掃引を変えた。同じロジスティック 3PL の
      ケースを今のサンプラーで測った（データ、キー、設定は同じ。16 コアで別のジョブと並行して
      4.2 分）: $z$ の平均 0.160、最大 0.44（限界 0.65）、SD の比 0.86〜1.13、$\lvert$比 $-1\rvert$ の
      最大 0.141（限界 0.34）、ESS は 1,000 抽出あたり 30〜147（以前は 25〜120）。すべての
      パラメータが限界内。発見 (1) はこの $N$ で変わらない: ESS は抽出の 3〜15% なので、下限 10 と
      弱い照合はそのままにする。8,000 人の実行、プロビットの実行、発見 (2) の長い実行は繰り返して
      いない。発見 (2) は事後分布の性質で、掃引によらない。他の 5 ケースは 3PL の掃引を使わない。
21. **段階 C: Rasch の多群（決定と実装、2026-12-04）。** `gibbs_logistic_rasch` は 2PL のサンプラーと同じく
    `group=` と `reference_group=` を取る（項目 13）。これで項目 12 の部分 1 に残した点が決まる。
    - **モデル（`fit()` と同じもの）。** BA-EM の経路の多群 Rasch モデル（§4.5）: 傾きは 1 に固定、
      $\theta_i\sim N(\mu_{g(i)},\sigma_{g(i)}^2)$。基準群は平均 $\mu_1=0$ で **SD $\sigma_1=\tau$ は自由**（項目 11
      と同じく、傾きが尺度を決める）、焦点群の平均と SD はどれも自由。`fit()` では
      `Model.uniform(Rasch()).with_groups(ref=Normal(free_var=True), focal=Normal.free())` で、どの項目も群の間で
      等しい（`equal_across_groups(items=None)`。ギブスのサンプラーには群ごとの項目はない）。`fit()` には事前分布が
      ないので、$N$ が大きければ事後平均は $\tau^2$（基準群の `var`）、$\mu_g$、$\sigma_g^2$ の推定値に近づく。
    - **パラメタ化（決定）: 群のパラメタは $z$ の尺度に置く。** 項目 11 は Rasch モデルを共通の傾きを 1 つ持つ
      2PL として回す（$\theta_i=\tau z_i$）。多群では受検者を $z_i\sim N(m_{g(i)},s_{g(i)}^2)$、$m_1=0$、$s_1=1$
      とする。こうすると $m_g=\mu_g/\tau$（焦点群の平均の差を基準群の SD を単位として測ったもの。標準化した
      平均の差）、$s_g=\sigma_g/\tau$（SD の比）になる。事前分布はこれらに置く: $m_g\sim N(m_\mu,s_\mu^2)$、
      $s_g\sim N(m_\sigma,s_\sigma^2)$ を $s_g>0$ に切断したもの（`GibbsPriors` の `group_*`。既定は項目 13 と同じ
      $N(0,2^2)$ と $N^+(1,1)$）。$\tau\sim N^+(\mu_a,\sigma_a^2)$ は項目 11 と同じで、どれも独立。代わりの案は
      事前分布を $\theta$ の尺度に置くこと（ロジットで測った $\mu_g$、$\sigma_g$ を $\tau$ と独立にする）。これは 3 つの
      理由で採らない。(1) サンプラーの座標 $(m_g,s_g)$ では、$\theta$ の尺度の事前分布の密度は
      $\pi_\mu(\tau m_g)\,\pi_\sigma(\tau s_g)\,\tau^2$ になり、$\tau$ が項目のブロックの条件付き分布に入ってくる。
      項目 11 の厳密なブロックはメトロポリスの更新になり、周辺化した傾きの更新には $2(G-1)$ 個の項が加わる。
      $z$ の尺度の事前分布なら、項目のブロックには群がまったく現れない。(2) $z$ の尺度の事前分布なら、どの更新も
      $a_j=\tau$、自由な傾き $K=1$ とした項目 13 の更新になる（下記）。項目 11 と 13 の同時分布の検定がそのまま
      共通のコードを覆う。(3) Rasch モデルの尺度はそれ自体がパラメタ（$\tau$）である。基準群の SD に対する
      事前分布はその尺度によらず、群の差の事前分布のふつうの書き方（標準化した効果量）にあたる。代わりに、
      ロジットで測った $\mu_g$ の事前分布は $\tau$ とともに伸び縮みする（SD は $s_\mu\tau$）。このことは docstring に
      書く。
    - **完全条件付き分布。** $z$ の尺度に置いた項目 13 の更新を、項目 11 の共通の傾きで行う。
      $z_i\mid\cdot$ は項目 13.1 で $a_j=\tau$、事前分布を $N(m_g,s_g^2)$ としたもの。項目は項目 11 のまま
      （augmented または collapsed。$\mathbf z$ だけを条件とする）。$m_g$ と $s_g$ は、項目 13.3–4 の $\mu_g$ と
      $\sigma_g$ と同じく、$\theta$ の代わりに $z$ を使って抽出する: 正規分布からの厳密な抽出と、ガンマ分布の提案を
      使う独立メトロポリスの更新で、受理比は $\pi_\sigma(s_g')/\pi_\sigma(s_g)$。
    - **群移動。** どちらも、項目 13 と同じく $z$ の尺度の母集団パラメタを一緒に動かす。
      *位置* $T_\mu$: $z_i\mapsto z_i-\mu$、$d_j\mapsto d_j+\tau\mu$、$m_g\mapsto m_g-\mu$。$\pi(\mu)$ は精度
      $n_1+J\tau^2/\sigma_d^2+(G-1)/s_\mu^2$ の正規分布で、厳密に抽出する。
      *尺度* $T_s$: $z_i\mapsto z_i/s$、$\tau\mapsto\tau s$、$m_g\mapsto m_g/s$、$s_g\mapsto s_g/s$。傾きが 1 つなので
      $|J_s|=s^{1-N-2(G-1)}$。焦点群の受検者の正規化定数から $s^{\sum_{g\ge2}n_g}$ が出るので
      $$\pi(s)\propto s^{-n_1-2(G-1)}\exp\!\big(-\tfrac{S_1}{2s^2}\big)\,\pi_a(\tau s)
      \prod_{g\ge2}\pi_\mu(m_g/s)\,\pi_\sigma(s_g/s),\qquad S_1=\sum_{i\in1}z_i^2.$$
      提案は $s^{-2}\sim\mathrm{Gamma}\big((n_1+2(G-1)-1)/2,\ S_1/2\big)$ で、受理比には $\tau$、$m_g$、$s_g$ の
      事前分布が集まる。これは $K=1$ の項目 13 で、$G=1$ なら項目 11 になる。この移動には $n_1+2(G-1)>1$ が
      要るが、2 群以上なら常に成り立つ。$T_s$ に沿って $\theta_i=\tau z_i$、$\mu_g=\tau m_g$、$\sigma_g=\tau s_g$ は
      変わらないので、この移動は $\theta$ の尺度の量を与えて $\tau$ を抽出する（項目 11 の理由 (2) の中心化した側）。
      項目のブロックは $\mathbf z$ を与えて $\tau$ を抽出し、$\mu_g$ と $\sigma_g$ を $\tau$ と一緒に動かす。
    - **返す量。** 項目 11 の $\theta_i=\tau z_i$ と同じく、どの抽出も $\theta$ の尺度に写す: `latent_sd` は $\tau$
      （基準群の SD）、`group_mean` と `group_sd` は $\mu_g=\tau m_g$ と $\sigma_g=\tau s_g$。基準群の列は $0$ と
      $\tau$ なので、2PL の固定値 1 とは違い、`group_sd[..., 0]` は `latent_sd` に等しい。これらは $\theta$ の尺度の
      事後分布からの厳密な抽出で、`fit()` の潜在パラメタ（`var` $=\tau^2$、$\sigma_g^2$）と行ごとに対応する。
      $z$ の尺度の比は `group_mean / latent_sd` と `group_sd / latent_sd`。`summary()` は `d`、`latent_sd`、
      焦点群ごとの `group_mean` と `group_sd` を並べる。
    - **カーネル。** `sweep` は `Moves(common_slope=True)` と多群の組み合わせを拒否しなくなる。上の更新は、
      既存の関数を共通の傾きで使ったものである。`run_chains` は、`common_slope` で多群のとき、$\theta$ と
      同じく `group_mean` と `group_sd` に $\tau$ を掛ける。どちらもトレース時の分岐で、既存のどの設定もこの 2 つの
      フラグを同時には立てないので、既存の設定はすべてビット単位で同じ抽出を返す（固定した鍵で develop と比べて
      確かめた）。
    - **照合。** 項目 9 の同時分布の検定を 3 群（共通の傾き、ロジスティック）で、素朴な掃引、各移動、周辺化した
      更新、すべてを合わせたものについて行う。$\tau$、$d_1$、基準群と焦点群の受検者 1 人ずつの $z$、$m_2$、
      $s_2$ の平均と分散が、事前分布の値と MCSE の 4 倍以内で一致することを確かめる。1 群の形
      （オフセット $-(G-1)$）の尺度の移動と、$m_g$ を動かさない位置の移動は、どちらもこの検定に落ちなければ
      ならない（MCSE の 8 倍超）。シミュレーションしたデータで、両方の項目の更新について $\tau$、$\mu_g$、
      $\sigma_g$ を回収する。1 群の実行は抽出ごとに一致し、決定性と欠測は項目 13 と同じく確かめる。
    - **外部の参照（V95p）。** 項目 11 と 13 と同じく、この事前分布でこのモデルを抽出する R のパッケージはないので、
      参照は同じモデルと事前分布の NumPyro の NUTS にする: $\tau\sim N^+(1,1)$、$d_j\sim N(0,2^2)$、
      $m_g\sim N(0,2^2)$、$s_g\sim N^+(1,1)$、$z_i=m_g+s_ge_i$、$e_i\sim N(0,1)$、Bernoulli-logit$(\tau z_i+d_j)$。
      スクリプト `validation/numpyro/v95p_rasch_groups_reference.py` が
      `tests/reference/gibbs/v95p_rasch_groups_numpyro.json` を書き出し、V95g と同じく比べる: $\tau$、すべての
      $d_j$、$\mu_g$、$\sigma_g$（$\theta$ の尺度）の事後平均と SD が差の MCSE の 4 倍以内、受検者はすべて 4.5 倍
      以内。ケース: 250/150/100 人、8 項目、$\tau=1.3$、欠測 5%。NUTS 4 × 20,000 抽出を 2 で間引き（発散なし、最大の
      $\hat R$ 1.0004）、ギブス 4 × 5,000 抽出（2026-12-04: $\tau$ は最大 1.2、切片は 2.5、$\mu_g$ と $\sigma_g$ は 1.8、
      受検者は 3.6、$z^2$ の平均 1.12）。同時分布の検定: 正しい掃引では最大 1.9、壊した位置と尺度の移動では MCSE の
      26 倍と 69 倍。

22. **易しい 3PL 項目の混合: 周辺化した受検者ステップ（決定と実装、2026-12-10、#263）。**
    - **問題（実測）。** #263 の設計（3,000 人、12 項目、$g_j=0.2$、プロビット、既定値、
      ウォームアップ 1,500 のあと 1,500 抽出 × 4 チェーン）で、最も悪い項目（項目 4、$a=0.99$、
      $d=0.70$）のバルク ESS は $d$ と $g$ が 28、$a$ が 57（最大 $\hat R$ 1.10）。難しい項目は
      問題ない。項目 15 の同時ステップは原因ではない: $\boldsymbol\theta$ を与えると
      $(a_j,d_j,g_j)$ のほぼ厳密な抽出（採択率 0.87）なので、遅いのは $\boldsymbol\theta$ を通した
      動きだけである。受検者は $W$（と $Z$）を与えて抽出し、$W$ は $\theta$ と項目を与えて抽出する。
      易しい項目では正答の多くが推測か知識か決めにくく、$d_j$ と $g_j$ を分けるのは $W$ である。
      数スイープ古いままの $W$ が $\theta_i$ を縛り、したがって $(a_j,d_j,g_j)$ を縛る。項目 5 の
      拡張データによる結合が 3 度目に現れたものである。採択率では見えない。
    - **選択肢。** (a) $(d_j,g_j)$ の再パラメータ化: 同時ステップがすでに尾根に沿って動くので、
      遅い方向は尾根ではない。(b) 1 スイープ内の同時ステップを増やす: 同じ $\boldsymbol\theta$ の
      もとでは、ほぼ独立な同じ抽出を繰り返すだけ。(c) **項目のあとに $W$ を積分消去して
      $\theta_i$ を抽出する。** これを採る。原因に直接効き、受検者についてベクトル化した 1 ステップが
      増えるだけで、調整パラメータも増えない。
    - **ステップ。** 受検者ごとに独立に、$(a,d,g)$ を新しい値として
      $\pi_{ij}=g_j+(1-g_j)F(a_j\theta_i+d_j)$ とおくと、
      $$p(\theta_i\mid\mathbf y_i,\cdot)\propto N(\theta_i;\mu_{g(i)},\sigma_{g(i)}^2)
      \prod_j\pi_{ij}^{m_{ij}y_{ij}}(1-\pi_{ij})^{m_{ij}(1-y_{ij})}.$$
      正規（ラプラス）提案の独立メトロポリス: 事前平均から最頻値まで減衰ニュートン法
      （1 歩の長さは 1 以下、`newton_steps` 回）、負の曲率の下限は事前の精度、提案は
      $N(\text{最頻値},1/\text{曲率})$。出発点は現在の $\theta_i$ にも $W$ にもよらないので、
      提案は状態に依存せず、ステップは事後分布を不変に保つ。多群では受検者自身の群の事前分布を使う。
      同時ステップのあと（最終の $a,d,g$ を使う）に置き、すでに古い $W$ は次のスイープで引き直す。
      1 因子の 3PL に、両方のリンクで働く。因子のスイープでも因子がちょうど 1 つのとき（因子 1 つの `factors=`）に
      同じ鍵で働き、因子なしの抽出と一致させる（2026-12-14 修正。当初は因子のスイープから漏れていた）。
      多因子の 3PL（項目 16 と 18）は変えない。
    - **カーネル。** `Moves(marginal_theta=True)`（既定）。`theta_proposal_ratio=False` は
      提案密度を比から外す試験専用のフラグ。乱数は `fold_in(key_z, 4)` から取るので、
      推測のないモデルの抽出はビット単位で変わらない。
    - **結果（実測）。** 同じ設計と鍵: 全パラメータのバルク ESS の最小値 28 → 165、最大
      $\hat R$ 1.10 → 1.02。項目 4 は $d$ 29 → 185、$g$ 28 → 165、$a$ 57 → 300 超。時間は
      170 秒 → 290 秒（+70%）。項目 4 の事後平均は $d$ 0.618 → 0.637、$g$ 0.228 → 0.216 で、
      古いチェーンの不確かさの範囲内（古いチェーンの MCSE は約 0.02）。
    - **検証。** 項目 9 の同時分布の検定を、新ステップ単独、すべての移動との組み合わせ、
      ロジスティック、3 群で行う（平均と分散が 4 MCSE 以内）。提案密度を外したステップは
      これに落ちる（> 8 MCSE）。#263 の設計での遅い試験は、ステップなしに比べて最小バルク ESS が
      3 倍以上、$a$ と $d$ の事後平均が古いサンプラーと合成 MCSE の 4 倍以内で一致、
      真値が 99% 区間に入ることを要求する。
    - **しないこと。** 多因子の 3PL。ESS は項目 18 で確かめてあり（$g$ と相関で > 200）、測った
      問題はない。このステップも他と同じく試験的で、README には載せない。
23. **3PL の混合: 診断と受検者・項目の同時 HMC 更新（決定、2026-12-04）。** 項目 20 の大きな $N$ での照合で、
    3PL の項目パラメータの ESS は抽出の 3–12% しかなく、ほかのモデルの 9–90% より低かった。この項目でその原因を
    突き止め、原因の大部分を取り除く、明示的に選ぶ更新を加える。
    - **測定（診断）。** 項目 20 の 3PL の事例のデータ（10 項目、ロジスティックの尺度で $a\in[1.2,2.2]$、プロビットでは
      1.702 で割る、$b\in[-0.5,1.5]$、$g\in[0.15,0.25]$、$\theta\sim N(0,1)$）に、既定（周辺化した項目の更新、
      当て推量の同時の更新、両方の移動）の `gibbs_probit_3pl` を使い、500 回の準備掃引のあと 2 チェーン × 1,000 抽出、
      `store_theta`。抽出あたりのバルク ESS（10 項目での最小 / 中央値）、$a_j$ のラグ 1 の自己相関の中央値、同時の
      更新の受容率、$d_j$ と $a_j$ の $\mathrm{logit}\,g_j$ との事後相関の項目での中央値:

      | $N$ | `guessing_step` | ESS $a$ | ESS $d$ | ESS $g$ | ラグ 1 $a$ | 受容率 | $r(d,g)$ | $r(a,g)$ |
      |---|---|---|---|---|---|---|---|---|
      | 1,000 | joint | 0.030 / 0.044 | 0.023 / 0.043 | 0.024 / 0.053 | 0.77 | 0.79 | −0.83 | 0.69 |
      | 3,000 | joint | 0.029 / 0.038 | 0.018 / 0.029 | 0.017 / 0.034 | 0.74 | 0.85 | −0.90 | 0.77 |
      | 8,000 | joint | 0.010 / 0.029 | 0.006 / 0.024 | 0.006 / 0.022 | 0.78 | 0.90 | −0.94 | 0.84 |
      | 1,000 | conditional | 0.005 / 0.013 | 0.004 / 0.011 | 0.005 / 0.013 | 0.91 | – | −0.84 | 0.67 |
      | 8,000 | conditional | 0.003 / 0.007 | 0.003 / 0.007 | 0.003 / 0.007 | 0.93 | – | −0.95 | 0.85 |

      抽出あたりの ESS は $N=1000$ ですでに低く、$N$ とともにゆっくりとしか下がらない。自己相関は大きくならない。
      $\boldsymbol\theta$ の位置と尺度は自由に混合する（$\bar\theta$ と $\mathrm{sd}(\theta)$ の ESS はどの $N$ でも抽出
      あたり 0.8–1.0）ので、項目 5 (i) の稜線は原因ではない。受検者ごとの混合は遅い: 1 人の $\theta_i$ の ESS は抽出
      あたり 0.06–0.17。原因の候補を 4 つの切り分けの実行（同じデータと設定での試作。断りがなければ $N=1000$）で分ける:
      1. *項目の更新だけ。* $\boldsymbol\theta$ を真値に固定すると、同時の更新は
         $p(a_j,d_j,g_j\mid\boldsymbol\theta,\mathbf y)$ からのほぼ独立な抽出になる: $a_j$ の ESS の中央値は抽出あたり
         $N=1000$ で 0.26、$N=8000$ で 0.69、受容率は 0.77 と 0.89（$N=1000$ では難しい項目がいくつか低いまま:
         最小の ESS 0.04）。ラプラスの提案は $N$ とともに良くなる（ベルンシュタイン–フォン・ミーゼス）ので、提案の
         悪さ（候補 ii）は大きな $N$ でチェーンが遅い理由ではない。
      2. *受検者の更新から $W$ を積分で消す。* 各 $\theta_i$ を $\theta_i\mid W$ の代わりに
         $p(\theta_i\mid\mathbf y_i,\mathbf a,\mathbf d,\mathbf g)$（細かい格子）から抽出し、そのあと同時の更新と移動を
         行う: 1 人の $\theta_i$ の ESS は抽出あたり約 0.1 から 0.75–1.0 に、項目の ESS は 0.027 / 0.042 から
         0.062 / 0.113 に上がるが、$a_j$ のラグ 1 の自己相関は 0.78 のまま。指標（候補 i）は受検者を通して約 2.5 倍の
         損失を生むが、混合の速さそのものは決めていない。
      3. *長いテスト。* 同じ設計の 30 項目、$N=1000$、既定の掃引: $a_j$ の ESS は抽出あたり 0.074 / 0.108、ラグ 1 の
         自己相関は 0.51（10 項目では 0.77）。
      4. *受検者と項目を同時に抽出。* $(\boldsymbol\theta,\mathbf a,\mathbf d,\mathrm{logit}\,\mathbf g)$ の NUTS
         （V95k: 600 人、10 項目）は、どの項目パラメータでも抽出あたり ESS 0.28–0.62 に達する。

      **原因。** 項目の更新が $\boldsymbol\theta$ のもとでほぼ正確になり、$W$ を積分で消すと、残るのは
      $\boldsymbol\theta\mid\text{項目}$、続いて $\text{項目}\mid\boldsymbol\theta$ という 2 ブロックのギブスサンプラーである。
      そのラグ 1 の自己相関は、$\boldsymbol\theta$ が潜在的であるために項目パラメータの情報のうち欠けている割合に
      等しい（Liu, Wong & Kong, 1994）。この割合は受検者の反応がどれだけ $\theta_i$ を決めるか、つまり項目数で決まり、
      $N$ にはよらない: 3PL の 10 項目で約 0.77、30 項目で 0.51。3PL が 2PL より悪いのは、当て推量のために反応 1 つが
      $\theta_i$ について持つ情報が少ないからである。欠けている情報は $(a_j,d_j,g_j)$ の稜線に沿っている（候補 iii。
      $r(d,g)$ は $N=8000$ で −0.94 に達する）: 低い得点を当て推量で説明された受検者の補完値は低い側の曲線を固め、
      それが $g_j$ を固める。この稜線は $\boldsymbol\theta$ の変換の軌道ではないので、アフィンな群の移動では進めない。
      潜在指標は受検者の側に 2 つ目の、さらに遅い層を加える（点 2）。$\boldsymbol\theta$ のもとで項目を更新する
      どんな更新も、提案が何であれ（$t$ 混合、項目の HMC、$\boldsymbol\theta$ のもとでの $(d_j,g_j)$ に沿った移動）
      点 2 の値を超えられない。超えるには受検者と項目を一緒に動かす必要がある。
    - **決定: `guessing_step="hmc"`。** 受検者と項目を同時に動かす静的な HMC の遷移（Neal, 2011）を、$W$ と $Z$
      （または $\omega$）を積分で消して行い、そのあと位置と尺度の移動を行う。1 群・1 因子の 3PL で、両方のリンクで
      明示的に選ぶ。
      - *目標。* $x=(\boldsymbol\theta,\mathbf u,\mathbf d,\boldsymbol\lambda)$、$u_j=\log a_j$、
        $\lambda_j=\mathrm{logit}\,g_j$ で、対数密度は
        $\sum_{ij}m_{ij}\log P(y_{ij}\mid\eta_{ij},g_j)-\tfrac12\sum_i\theta_i^2$ に項目の事前分布とヤコビアン
        $\log\pi_a(e^{u_j})+u_j$、$d_j$ の正規事前分布、$\alpha_g\log g_j+\beta_g\log(1-g_j)$ を加えたもの（項目 15 の
        同時の更新の目標を項目で足し、受検者を加えたもの）。勾配は自動微分で求め、1 回の逆伝播で $N+3J$ 個の座標の
        すべてを得る。
      - *計量。* ブロック対角: 受検者ごとに 1 つの分散、項目ごとに密な $3\times3$ の共分散で、白色化
        （$\theta_i=s_iz_i$、$x_j=\mathbf L_jz_j$）として使う。項目 5 の項目だけの HMC と違い、この更新は同時の事後分布
        そのものを目標にするので、準備期間の抽出の標本共分散が正しい推定である（Stan の選択。Betancourt, 2017）。
        Stan と同じく $\tfrac{n}{n+5}\hat{\boldsymbol\Sigma}+10^{-3}\tfrac{5}{n+5}\mathbf I$ で正則化する。最初の推定
        までは、現在の曲率の逆（受検者: ヘッセ行列の対角、項目: その $3\times3$ ブロック。どちらも同時の更新と同じく
        固有値に下限を置く）を毎掃引計算し直して使う。平均した曲率から作る計量も測ったが良くならない（ステップ幅
        0.20 対 0.16）。ステップ幅を決めるのは 3PL の条件付き分布の局所的な非正規性である: ある抽出で、白色化した
        座標で最も硬い方向は、共分散の計量では 1 つの項目のブロック、曲率の計量では $\theta_i$ の条件付き分布に鋭い
        縁がある低得点の受検者 1 人だった。
      - *軌道。* リープフロッグの回数を掃引ごとに $\{1,\dots,2\bar L\}$ から一様に抽出する。
        $\bar L=\mathrm{clip}(\mathrm{round}(\pi/\epsilon),1,64)$ で、状態とは独立なので、積分時間はほぼ $(0,2\pi)$ 上の
        一様になる。回数を固定した各遷移は目標を不変にする可逆な核であり、その無作為な混合も目標を不変にする
        （Neal, 2011; Bou-Rabee & Sanz-Serna, 2017）。ここで積分時間を固定するのは誤り: 白色化した尺度が 1 のほぼ
        正規な $\theta_i$ は $2\pi$ で出発点に戻る。$N=1000$ で $T=6.4$ に固定すると、追跡した 5 人のうち 4 人の
        $\theta_i$ の ESS が抽出あたり 0.09–0.25 で、回数を無作為にすると 0.5–0.8 だった。
      - *適応は準備期間だけ*（項目 5 の HMC と同じ）。チェーンごとに 1 つのステップ幅の双対平均化（Hoffman & Gelman,
        2014。目標 0.8、$\epsilon_0=0.1$）。掃引 $[0.15W,0.75W)$ で $\theta_i$ と $(u_j,d_j,\lambda_j)$ の標本積率を
        累積する（Welford）。$0.75W$ で計量を固定し、双対平均化をやり直す。$W$ でステップ幅を平均した反復値に固定する。
        保存する抽出は固定した調整で得るので、保存するチェーンは正しい MCMC である。`n_warmup >= 20` が必要。
      - *群の移動。* 項目 5 の位置と尺度の移動を各遷移のあとに行う。どちらもすべての $\eta_{ij}$、したがって 3PL の
        尤度を変えず、単独で正しい。
      - *試作（同じデータと設定。`ESS` は抽出あたりの $a_j$ の最小 / 中央値、秒はこの共有 VM でのコンパイル済みの
        実行）。*

        | リンク | $N$ | 更新 | ESS $a$ | ESS $d$ | ESS $g$ | 秒 | ESS/秒 $a$ 最小 / 中央値 |
        |---|---|---|---|---|---|---|---|
        | probit | 1,000 | joint | 0.027 / 0.042 | 0.024 / 0.035 | 0.024 / 0.045 | 65.5 | 0.8 / 1.3 |
        | probit | 1,000 | hmc | 0.223 / 0.283 | 0.175 / 0.257 | 0.171 / 0.281 | 58.5 | 7.6 / 9.7 |
        | probit | 3,000 | joint | 0.008 / 0.035 | 0.010 / 0.031 | 0.018 / 0.032 | 46.5 | 0.34 / 1.5 |
        | probit | 3,000 | hmc | 0.188 / 0.258 | 0.142 / 0.239 | 0.142 / 0.260 | 152.4 | 2.5 / 3.4 |
        | probit | 8,000 | joint | 0.007 / 0.025 | 0.006 / 0.023 | 0.005 / 0.022 | 124.1 | 0.11 / 0.40 |
        | probit | 8,000 | hmc | 0.077 / 0.195 | 0.095 / 0.181 | 0.096 / 0.185 | 415.5 | 0.37 / 0.94 |
        | logit | 1,000 | joint | 0.084 / 0.128 | 0.062 / 0.102 | 0.061 / 0.109 | 54.0 | 3.1 / 4.7 |
        | logit | 1,000 | hmc | 0.265 / 0.380 | 0.233 / 0.333 | 0.217 / 0.354 | 49.7 | 10.7 / 15.3 |

        ステップ幅はどの $N$ でも約 0.155、リープフロッグは平均 20 回、受容率 0.86–0.89。HMC は抽出あたりの ESS を
        3–20 倍、秒あたりの ESS を 2–9 倍にする。掃引の費用はどちらの更新でも $N$ に比例して増える。時間は負荷のある
        VM で測った（これらの実行の間の負荷平均は 3–30）ので、下の実装のベンチマークを基準とする。
      - *既定。* 既定は `"joint"` のまま。`"hmc"` は 1 群・1 因子だけ（`group=` と `factors=` は
        `SpecificationError`）で、`group=` によって変わる既定は、同じ呼び出しの混合の仕方を変えてしまう。既存の設定は
        ビット単位で変わらない: この更新は別のモジュール `_gibbs_joint_hmc.py` にある。
      - *検証。* ステップ幅と計量を固定した HMC の掃引の同時分布の検定（項目 9）を、両方のリンク、移動ありとなしで
        行う。$u_j$ または $\lambda_j$ の対数ヤコビアンを落とすと失敗しなければならない（MCSE の 8 倍超）。両方の
        リンクと欠測での回収。V95k: 項目と受検者の事後平均と SD が NUTS と MCSE の 4 倍以内（`"joint"` と同じ）。
        決定性。指定の誤り。

    - **周辺化した受検者ステップとの再測定（2026-12-14）。** 上の表は 2026-12-04 に測った。項目 22
      （#263）が既定の掃引に周辺化した受検者ステップを加える前である。そのステップは診断の 2 番
      （受検者の更新から $W$ を積分で消す）にあたるので、上の `"joint"` の行はそれより前の掃引の
      値である。今の既定との比較を `studies/gibbs_3pl_mixing.py` で測った（項目 20 の設計。500 回の
      準備のあと 4 連鎖 × 1,000 抽出。バルク ESS は抽出あたりで 10 項目の最小 / 中央値。秒は
      コンパイル済みの 2 回目の実行。秒あたり ESS はすべての項目パラメータの最小 / 中央値）:

      | リンク | $N$ | 更新 | ESS $a$ | ESS $d$ | ESS $g$ | 秒 | 秒あたり ESS 最小 / 中央値 |
      |---|---|---|---|---|---|---|---|
      | プロビット | 1,000 | joint | 0.053 / 0.092 | 0.050 / 0.085 | 0.050 / 0.089 | 65 | 3.1 / 5.4 |
      | プロビット | 1,000 | hmc | 0.148 / 0.261 | 0.128 / 0.259 | 0.141 / 0.341 | 100 | 5.1 / 10.5 |
      | ロジット | 1,000 | joint | 0.105 / 0.164 | 0.098 / 0.132 | 0.096 / 0.144 | 104 | 3.7 / 5.7 |
      | ロジット | 1,000 | hmc | 0.334 / 0.411 | 0.276 / 0.387 | 0.279 / 0.407 | 76 | 14.5 / 21.2 |
      | プロビット | 3,000 | joint | 0.068 / 0.085 | 0.055 / 0.079 | 0.055 / 0.077 | 160 | 1.4 / 2.1 |
      | プロビット | 3,000 | hmc | 0.218 / 0.274 | 0.182 / 0.256 | 0.177 / 0.259 | 250 | 2.8 / 4.3 |
      | ロジット | 5,000 | joint | 0.065 / 0.098 | 0.055 / 0.080 | 0.053 / 0.083 | 485 | 0.44 / 0.72 |
      | ロジット | 5,000 | hmc | 0.189 / 0.286 | 0.175 / 0.262 | 0.180 / 0.280 | 216 | 3.2 / 5.1 |
      | プロビット | 8,000 | joint | 0.037 / 0.072 | 0.029 / 0.065 | 0.028 / 0.068 | 303 | 0.37 / 0.90 |
      | プロビット | 8,000 | hmc | 0.165 / 0.244 | 0.145 / 0.240 | 0.147 / 0.257 | 606 | 0.96 / 1.6 |

      既定は 2 番の予測どおりになった（プロビット、$N=1000$ で抽出あたり 0.05〜0.10。以前は
      0.03〜0.04）。HMC の抽出あたり ESS は今も既定の 2.5〜5 倍ある（項目の最小値で比べる）。
      上の原因のとおり、受検者と項目が一緒に動くからである。秒あたりでは、プロビットで
      1.7〜2.6 倍（HMC の掃引は既定の 1.5〜2 倍の時間がかかる）、ロジットで 4〜7 倍（既定より
      短い）。最大の $\hat R$ は HMC で 1.006〜1.011、既定で 1.013〜1.034。VM は共有で（16 コアで
      負荷平均 5〜12）、秒は目安である。*既定* に書いた理由で `"joint"` を既定のままにする。

24. **周辺化した項目更新で項目が凍る問題: 診断と防御的な提案（決定と実装、2026-12-15）。**
    - **症状。** コンセンサス較正の研究（§47.20、PR #321）で、併合した多群の推定（`gibbs_logistic_2pl`、
      1,000 人の 3 群、30 項目のうち 12 がアンカー、各時期の独自項目 6 つはほかの群で欠測。
      `studies/consensus_calibration.py`、seed 1、key 7、4 チェーン）の 1 本のチェーンがほかの
      3 本と食い違い、ウォームアップ 1,000 回でも 3,000 回でも最大の $\hat R$ が 1.55 だった
      （アンカー A9: $a=1.135$ に対して 0.82。時期 3 の群平均 $-0.14$ に対して $-0.24$）。
      ウォームアップ 300 回の時期ごとの推定でも同じことが起きたと報告されたが、研究自身の鍵では
      再現しなかった（seed 1 と 101〜103 の時期ごとの推定 12 個は、ウォームアップ 300 回で最大の
      $\hat R$ がすべて 1.015 以下）。
    - **事後分布の峰ではない。** 同じデータと鍵で再現した（ウォームアップ 1,000 回、抽出 500 回:
      最大の $\hat R$ 1.554）。食い違うチェーンの最後の抽出で、そのチェーン自身の
      $\boldsymbol\theta$ を与えたとき、最悪の 3 項目（A9、U2_2、U2_4）は条件付き分布
      $p(a_j,d_j\mid\boldsymbol\theta,\mathbf y)$ の最頻値より 137、86、404 nat 低い位置にある。
      この条件付き分布は対数凹（事前平均からのニュートン法が 2〜4 回で最頻値に着く）なので、
      ほかの峰はない。ほかのチェーンは互いに一致する（食い違うチェーンを除くと最大の $\hat R$
      1.011）。
    - **仕組み。** これらの項目は項目更新を一度も受理していなかった。ウォームアップ 1,000 回の
      うち 0 回（実行と同じ鍵で追跡）、抽出 500 回のうち 0 回。抽出値は 500 個のうち 392 種類で、
      これは受理された尺度移動の数（受理率 0.784）に等しい。値を変えていたのは群移動だけである。
      周辺化した項目更新（項目 5）は独立メトロポリス法で、受理確率は
      $\min(1,w(\mathbf b')/w(\mathbf b))$、$w=p/q$、$q$ はラプラス近似の正規分布。凍った値での
      $w$ は最頻値での値の $e^{13}$、$e^{13}$、$e^{67}$ 倍で、最頻値付近の提案は $e^{-13}$ 未満の
      確率でしか受理されない。原因は条件付き分布の裾にある。ロジットでは、応答 1 つあたりの曲率
      $\sigma(\eta)(1-\sigma(\eta))$ は $\eta$ が極端な確率に向かうほど小さくなるので、その向きでは
      $\log p$ が正規分布の 2 次式よりゆっくり下がり、$w$ が際限なく大きくなる。確率 0.5 の向き
      では曲率が大きくなり、裾は正規分布より軽いので、そちらに始めた項目は捕まらない（単体テストで
      両方の向きを確かめる）。プロビットも同じように凍る（2026-12-16 訂正。この項目の以前の版では
      凍らないとしていた）。$-\log\Phi(s\eta)$ の曲率が 1 に近づくのは、確率が 0 に向かう応答
      （少数派）だけで、確率が 1 に向かう多数派の応答ではロジットと同じく 0 に近づく。そのため
      極端な確率の向きでは、曲率はまず最頻値での値より下がり、その後は少数派の応答数の近くに
      落ち着くが、それも最頻値での値を下回りうる。単体テストでは、最頻値より 1.0 プロビット
      （事後 SD の 17〜21 倍）外側の切片から始めると、3 つの更新のいずれも正規分布だけでは
      100 回の抽出で一度も動かない。同じテストの 3 項目を事後 SD の $k$ 倍外側から 2PL の更新で
      動かすと、200 回のうち動いた回数は、プロビットで $k=10$ のとき 75、4、28（ロジットは 26、
      2、18）、$k=15$ のとき 6、0、0（0、0、0）。プロビットは少し遠くから凍り始めるだけである。
    - **初期値のせいで、途中で迷い込んだのではない。** チェーンは項目 6 のとおりに始まる:
      $a_j=e^{0.2z}$、$d_j=d_j^{(0)}+0.5z$（$d_j^{(0)}$ は観測された正答率から）、$\theta_i=0$、
      焦点群の平均 $0.3z$、SD $e^{0.2z}$、$z\sim N(0,1)$ はチェーンごと。3 項目は最初の掃引から
      凍っていた。揺らした切片が 0 から遠ざかる向きにずれ（U2_2: $-1.87$、U2_4: $-1.88$ に対して
      条件付き最頻値は $-1.2$ と $-0.1$ 付近。A9: $1.21$ に対して $0.14$）、0.5 ロジットの揺らぎは
      1 項目 1,000 応答では事後 SD の 5〜10 倍にあたる。この状態は抜け出せない。受検者は凍った
      項目に少し合わせて動き、群移動はすべての項目を一緒に動かすので、凍った項目を自分の
      条件付き分布へ近づけない。
    - **検討した対策。**
      - *ウォームアップを延ばす*: 効かない。抜け出せない状態である（1,000 回でも 3,000 回でも
        $\hat R$ 1.55）。時期ごとの推定が 1,000 回で収束したのは鍵の巡り合わせである。
      - *位置と尺度の群移動*（パラメータ拡大。すでに有効）: 効かない。リッジに沿ってすべての
        項目を一度に動かすもので、凍った項目はこれによってしか動いていなかった。
      - *インターウィービング（ASIS）*: ロジットにはない（項目 10）。
      - *EM 推定からの初期値、または揺らさない初期値*: この初期値は避けられるが、$\hat R$ が
        意味を持つのは初期値をばらつかせるからであり、ウォームアップ中に $\boldsymbol\theta$ が
        落ち着くまでの間に項目が裾に取り残されることもありうる。採らない。
      - *警告*: `summary()` はすでに $\hat R$ を、`consensus_calibration()` は項目ごとの
        $\hat R$ を報告する。警告を出しても実行が使えるようにはならない。
      - **防御的な提案（採用）。** ラプラス近似の位置と尺度を使った混合
        $0.9\,N(\hat{\mathbf b}_j,\mathbf C_j)+0.1\,t_4(\hat{\mathbf b}_j,\mathbf C_j)$
        （Hesterberg, 1995）。項目 19 の焦点群の SD と相関と同じ。$t_4$ の密度は多項式的に、
        対数凹の $p$ は少なくとも指数的に減るので、$w$ は有界で、どの現在値からでも受理確率は
        0 から離れる。適用するのは 2 値の周辺化した項目更新: 1 因子の 2PL（群の有無を問わない）、
        多因子（$t$ は各項目の自由パラメータの次元で）、共通傾き（Rasch）サンプラーの 1 次元の
        更新。どちらのリンクでも凍りうるので、両方に適用する。周辺化したプロビットの段階反応の
        更新（1 因子と多因子。$t$ は各項目の傾きと閾値の自由な部分の次元で。段階反応の目標分布は
        順序のついた集合の上で対数凹、Pratt, 1981）も同じように凍るので適用する（下の*ほかの
        更新*）。$t$ 成分は正規の
        抽出を $\sqrt{\nu/\chi^2_\nu}$ 倍して再利用し、どちらの成分かと $\chi^2_\nu$ は提案の鍵の
        `fold_in` から取る。`Moves.defensive_items=False` でラプラスの正規分布だけに戻せる
        （テストと研究用）。
    - **計測（2026-12-15）。** 上の併合した推定（同じデータ、鍵、設定）: 最大の $\hat R$
      1.554 → 1.009、4 チェーンすべてが一致（時期 3 の群平均 $-0.241$〜$-0.243$）。食い違って
      いたチェーンの項目は最初の掃引で初期値を離れる。チェーンごとの項目の受理率は
      0.973〜0.975（食い違うチェーンは 0.874）→ 0.965〜0.971。掃引あたりの時間は変わらない
      （併合した推定の 1 チェーン 300 掃引: 共有 VM で 26 秒 → 27 秒）。何も凍らない場合の混合は
      `studies/gibbs_mixing.py --link logit --item-steps collapsed`（項目 10 の設定。両方の
      群移動ありで傾き / 切片のバルク ESS の最小値、最大の $\hat R$、項目の受理率）:

      | $N$ | 提案 | ESS $a$ | ESS $d$ | $\hat R$ | 項目の受理率 | 秒 |
      |---|---|---|---|---|---|---|
      | 200 | 正規 | 2,262 | 4,453 | 1.002 | 0.928 | 30.5 |
      | 200 | 混合 | 2,563 | 4,931 | 1.003 | 0.926 | 30.9 |
      | 2,000 | 正規 | 1,618 | 2,246 | 1.002 | 0.973 | 225.4 |
      | 2,000 | 混合 | 1,622 | 2,236 | 1.002 | 0.968 | 221.6 |

      「正規」の行は項目 10 の表と同じ（実行は seed の決定的な関数）。混合は受理率をわずかに
      下げるが、ESS と時間は変わらない。
    - **検証。** 項目 9 の同時分布テスト（両リンク、すべての項目更新と群移動の組み合わせ、
      多因子と Rasch のサンプラー）は防御的な提案でも通り、NUTS との事後分布の比較（V95）と、
      段階反応のテスト（1 因子と多因子の同時分布の検定）も通る。
      新しいテスト: 条件付き最頻値より 0 から 1.5 ロジット（プロビットでは 1.0）遠い切片から
      始めると、どちらのリンクでも 3 つの更新のいずれも、正規分布だけでは 100 回の抽出で一度も動かず、混合では 75 回を超えて動く。
      また通しのテストとして、切片 3 つを 2.5 ロジットずらして始めたチェーンは、正規分布だけ
      では 2 項目が凍り（最大の $\hat R$ 1.86）、混合ではもう 1 本のチェーンと一致する（slow）。
      段階反応の 2 つの更新では、閾値を最頻値から 1.0 ずらして始めると、正規分布だけでは 100 回の
      抽出で一度も動かず、混合では 75 回を超えて動く。
    - **ほかの更新（2026-12-16 に調査）。** ほかに 3 つの更新がラプラスの正規分布から提案する。
      - *プロビットの段階反応の項目*（項目 14、多因子は項目 16）: **凍る**。項目を動かす更新は
        これだけで、閾値の初期値も同じ $0.5z$ で揺らす。1,000 人、4 カテゴリで、閾値をすべて
        最頻値から極端な確率の向きに 0.75〜1.0 ずらす（共通のずれの事後 SD の 17〜28 倍）と、
        正規分布だけでは 200 回の抽出で 0〜26 回しか動かない。通常の初期値から（1,000 人、20 項目、
        4 カテゴリ、データ 3 つ × 鍵 3 つ、ウォームアップ 300 回と 300 抽出の 4 チェーン）9 回の
        うち 1 回が凍った: 最大の $\hat R$ 1.554、食い違うチェーンの項目の受理率 0.855（ほかは
        0.95）、その最後の抽出で 2 項目が条件付き分布の最頻値より 237 と 356 nats 低い（ほかの
        項目とチェーンは 0〜7 nats）。上のとおり防御的にした。下の単体テストが両方の更新を確かめる。
        同じ 9 回を混合で回すと、凍った回の最大の $\hat R$ は 1.554 → 1.014、バルク ESS の最小値は
        7 → 434。ほかの 8 回では最大の $\hat R$ 1.007〜1.016 → 1.007〜1.017、バルク ESS の最小値
        316〜485 → 396〜503、項目の受理率 0.95〜0.96 → 0.94〜0.95、時間は変わらない。
      - *3PL の同時項目更新*（項目 15 と 18）: **凍らない**。各掃引はまず $W$ を条件に 2 値の
        周辺化した更新（防御的）で項目を引き、同時更新はその後に続くだけなので、同時更新の提案が
        棄却されても項目は直前の更新が置いた値にある。1 本のチェーンの切片 3 つを 2.5 ずらして
        始めても、両方のリンクでチェーンは一致し、同時更新の受理率は正規分布だけでも混合でも
        同じ。通常の初期値から（リンクごとにデータ 3 つ × 鍵 3 つ）どのチェーンも受理率が同じ。
        変えない。
      - *周辺化した受検者更新*（項目 22）: **凍らない**。$\theta$ の低い側では尤度が $g_j$ で
        頭打ちになり、目標分布の裾は事前分布の裾で提案より重いが、$\theta$ は毎回の掃引の初めに
        拡大データを条件に厳密に引き直される。変えない。

## 44. 精度: JAX のフラグに従う float32、試験的な 16 ビット E ステップ、アクセラレータの警告

1. **決定（オーナー、2026-12-13）。** `float64` を必須でなくする。GPU のベンチマーク（T4・L4。`docs/performance.md`
   は別ブランチ）では、大きな問題で `float64` が CPU の 2.5〜12 倍速かったが、民生用 GPU と TPU は `float32` の方が
   `float64` よりはるかに速い。オーナーは実用上 `float32` で十分な精度があり、`float64` が要るのは R mirt との照合と判断した。
   オーナーと決めたこと:
   - **精度は JAX のフラグに従う。** flexpyirt は JAX の既定の浮動小数点型で計算する。`jax_enable_x64` が有効なら
     `float64`、無効（JAX 自体の既定）なら `float32`。`dtype` 引数は設けない。フラグをライブラリが変えないことは
     変わらない（CLAUDE.md 原則 4 を書き換えた）。したがってフラグを設定しない利用者は、これまで `fit()` が
     `PrecisionError` を出していたところで `float32` の推定を得る。`PrecisionError` はもう送出しないが、クラスは
     import できるよう残す。
   - **すべてを選んだ精度で計算する。** EM、対数尤度、標準誤差、あとで呼ぶ道具（`score`、`m2`、`item_fit`、情報量、
     リンキング、シミュレーション、ブートストラップ、JSON の読み込み）は、*呼んだ時点の*フラグの型で計算する。
     `FitResult.dtype` に推定の型を記録する（JSON schema 18: 最上位キー `dtype`。`"float32"` のときだけ書き、
     ないときは `"float64"`。`float64` のファイルは変わらない）。
   - **`PrecisionWarning`**（`FlexpyirtWarning` の派生）を、すべての公開関数の入口で `check_x64()` に代わる
     `check_precision()` が**プロセスごとに 1 回**出す。(a) 32 ビットモードのとき、`float32` で計算すること、mirt との
     照合は `float64` のものであることを伝える。(b) 64 ビットモードで CPU 以外のバックエンド
     （`jax.default_backend() != "cpu"`。A100/H100 を含む GPU と TPU）のとき、`float32` を勧める。デバイスでは
     絞らない（オーナーがすべてのアクセラレータで 1 回出すことを選んだ）。
   - **16 ビットは試験的な選択肢**として `BAEM(e_step_dtype="bfloat16" | "float16")`（項目 4）。
2. **`float32` で動かすために変えたこと。** コアはもともと入力の型で配列を作る（§29.3）。外側の層は 116 か所で
   `dtype=jnp.float64` を渡していた（主に `_compile.py`、`linking.py`）。これを `dtype=float`（JAX の既定の浮動小数点型。
   フラグが有効なら `float64` なので `float64` の結果はビット単位で変わらない。無効なら `float32` で、JAX の切り詰め警告も
   出ない）にした。`float32` の範囲や分解能を下回る定数は型に合わせる。`1e-300` の log の下限（因子コピュラ、
   ポリコリック）は `_precision.tiny_floor(dtype)`（`float64` では `1e-300`、それ以外は最小の正規化数）、`1 - 1e-16` は
   `1 - epsneg`、EH の双対ニュートン法の許容誤差（`1e-13`、§15.34）と推定後の EH モーメントの検査（`1e-8`）は、
   型の機械イプシロンの 100 倍・1000 倍の方が大きいときはそれに上げる（`float64` では起きない）。SQUAREM の EH
   モーメント検査（`< 1e-10`）は `float32` では従来どおり EM ステップに戻る（§29.3）。jit されたループ内のほかの絶対
   許容誤差は反復が増えるだけ。`BAEM(warmup_dtype="float32")` はフラグが必要（32 ビットモードでは両段とも `float32`
   になる）。無効なら `SpecificationError`。
3. **`float32` と `float64` の一致**（CPU、`tol=1e-4`、1200〜2000 人、手元の試行）。2PL、事前分布つき 3PL、GRM、
   GPCM、2 群、EH、Davidian、SQUAREM、サンドイッチは `float64` と同じ反復で止まり、推定値が $2\times10^{-6}$ 以内、
   SE が相対 $5\times10^{-6}$ 以内、対数尤度が相対 $2\times10^{-7}$ 以内で一致した。2 因子モデルは 1 反復ずれて
   （170 と 169）止まり、$10^{-4}$ 以内、SE は相対 $3\times10^{-3}$ 以内。`tests/test_precision.py` は 6 つのモデルで推定値
   $10^{-3}$ 以内、SE 相対 1% 以内、対数尤度相対 $10^{-6}$ 以内を確かめ、もとの `PrecisionError` のテストだった
   スコア・JSI・ポリコリック相関は $10^{-4}$〜$10^{-3}$ 以内を確かめる。対数尤度の合計は有効数字約 7 桁
   （$-4.5\times10^5$ で $\pm0.03$、§29.1）で、対数尤度の差が約 0.1 より大きいモデル間の尤度比検定には足りる。
   それより小さい差や、mirt を多くの桁まで再現するときは `float64` を使う。
4. **16 ビットの E ステップ（試験的）。** 問題全体を `bfloat16` / `float16` に変換すると失敗する。ニュートン法の
   M ステップの `jnp.linalg.solve`（LU）は `float32`/`float64` しか受け付けず、`float16` の和は 65504 を超えると
   あふれる（対数尤度は約 $-10^5$）。そこで計算の大部分を占める「パターン × 項目 × 節点」の積だけを下げる。
   `CompiledProblem.e_step_dtype`（静的）があると、`_core._contract` が対数同時確率の項目部分（`_item_part`。一般の
   経路と階数 $D$ の経路）と期待度数（`_e_step_details`、ブロック化した E ステップ）の被演算子を 16 ビットに丸め、
   問題の型で累積する（`preferred_element_type`）。`float16` では、最大の絶対値 $m$ が $2^{10}$ を超える被演算子
   （パターンの度数）を先に $m/2^{10}$ で割り、結果に掛け戻す。M ステップ、潜在分布、softmax ほかはすべて推定の型の
   まま。EM のあと、`loglik` と `log_posterior` を推定値（と EH の重み）で全精度の問題について計算し直す。標準誤差も
   全精度の問題で通常どおり計算する（オーナーへの案では「SE なし」としたが、ここでは全精度なので残した）。2PL、
   5000 × 20、`tol=1e-4` での測定: `float16` は 28 反復（`float64` は 24）で推定値 $1.3\times10^{-3}$ 以内、SE 相対
   $5\times10^{-4}$ 以内。`bfloat16` は 77 反復で $1.7\times10^{-3}$ 以内（`float32` の上では 435 反復、
   $6\times10^{-3}$）。既定の `tol` で EM が収束するので、案の `tol` の下限（$10^{-2}$）は設けない。docstring には
   `tol` によらず精度は約 $10^{-3}$（`float16`）・$10^{-2}$（`bfloat16`）と書き、収束しなければ通常の
   `ConvergenceWarning` が出る。`ExperimentalWarning` を出す。`warmup_dtype`、`n_starts > 1`、項目デザイン、
   双因子・two-tier モデル（E ステップの積が別）、適応 QMC とは組み合わせない（`SpecificationError`）。まとめて推定する
   経路（`_fit_tables`、ブートストラップのスタック）はこの設定を 1 つずつ推定し、プロファイル尤度はこの設定を外す。
   JSON schema 18: 推定法のキー `e_step_dtype`（設定したときだけ書く）。CPU では遅くなる。GPU/TPU での効果は未測定。
5. **検証。** mirt の参照値のテストは `float64` で走り（テストは `conftest.py` でフラグを有効にする）、変わらない。
   `float32` のテストは推定の前後でフラグを切り替える。
6. **積和を最高精度で（2026-12-13）。** Colab で、`float32` の推定が NVIDIA L4 と TPU v5e では誤り、T4 では正しかった。
   例を挙げる。2PL（20,000 × 40）の対数尤度が `float64` から L4 で 14〜18、TPU で 38 ずれた（T4 では 0.03）。
   2PL の反復が 6 回から 35〜39 回に増えた。2 因子と 3 因子のモデルが `max_iter` に達した。同じ推定を繰り返すと結果が違った。
   原因は、JAX の `float32` の `dot`・`matmul`・`einsum` の既定の精度である。Ampere 以降の GPU では仮数 10 ビットの TF32、
   TPU では bfloat16 の積を使う。相対誤差は約 $10^{-3}$ で、EM の許容誤差よりずっと大きい。T4（Turing）には TF32 がなく、
   CPU は常に最高精度で計算する。直し方は、`check_precision()` を呼ぶすべての関数に付けたデコレータ
   `_precision.full_precision` である。これは関数を `jax.default_matmul_precision("highest")`（`MATMUL_PRECISION`）の
   中で実行する。この設定は jit のキャッシュキーに入るので、呼び出しの中でコンパイルまたは再利用されるカーネルはすべて
   `HIGHEST` になる。戻るときにユーザーのグローバル設定は元に戻る。`float64` と CPU には効かないので、`float64` の結果は
   変わらない。16 ビット E ステップでは被演算子がもともと 16 ビットで、`HIGHEST` は累積を問題の dtype に保つだけである。
   積和ごとに `precision=` を渡すのではなくデコレータを 1 つにしたのは、新しいカーネルで付け忘れないためである。CPU の
   CI では TF32 を再現できないので、`tests/test_precision.py` は 3 つのことを確かめる。すべての入口にデコレータがあること、
   その中で lower した `float32` のカーネルが `precision = [HIGHEST, HIGHEST]` になること、`fit()` の EM がその中で走る
   ことである。ハードウェアでの確認は、このあと Colab のベンチマーク（L4、A100、TPU）を走らせ直して行う。

7. **警告が指す位置（#412、#414）。** `full_precision` のラッパーは、公開関数と呼び出し元の間に 1 段増やす。これを数えていない
   `stacklevel` の警告は、`_precision.py` の中で起きたと報告されていた。`_warnings.warn_user(message, category)` は、
   `skip_file_prefixes` にパッケージのディレクトリを渡して `warnings.warn` を呼ぶ。そのため、間にデコレータや補助関数が
   いくつあっても、flexpyirt の外でいちばん近いフレームの行が報告される。すべてのモジュールがこれを使い、新しいコードでも
   `stacklevel` の代わりにこれを使う（`tests/test_warning_locations.py` が検査する）。例外は `method.py` である。
   `MHRM` と `SOMALA` の警告は、dataclass が生成した `__init__` を通る。そのフレームのファイル名は `<string>` で、
   パッケージのディレクトリでは飛ばせない。`<string>` も飛ばすと、`python -c` で実行した利用者のコードまで飛ばして
   しまう。そのため、ここだけは段数を数える。

## 45. 利用者向け文書の翻訳: PO ファイルと機械翻訳の下訳

1. **目的。** `docs/` には英語だけを置く。日本語サイトは英語のページと翻訳メモリから作り、翻訳したページの
   `X.ja.md` はコミットしない。英語を直すと、変わった段落だけが翻訳し直しになり、手で直した訳は残る。
2. **翻訳メモリ**（`locale/ja/<ページ名>.po`、ページごとに 1 つ、GNU gettext 形式）。ページのブロック
   （見出し、段落、リスト項目、引用の段落）と表のセルごとに 1 エントリ。`msgid` は英語のブロックで、改行は空白 1 つに
   畳む（英語を折り返し直しても訳し直しにならない）。`msgstr` は日本語を、そのまま描画される形で持つ。
   コードブロック、別行立ての数式、HTML コメント、空行、語を含まないセル（数値、`✓`、コード）は
   そのまま写す。admonition と front matter はまだ扱わない。英語が残った日本語ページを作らないよう、
   抽出が `UnsupportedConstructError` で止まる。形式の限界は次のとおり。
   - コードブロック内のコメントはそのまま写すので、英語のままになる。
   - `msgid` ごとに、ページ内の訳は 1 つである。既存の日本語ページで同じ英文が 2 通りに訳されている箇所
     （たとえば `optional`）は 1 つに揃う。`import-ja` は最初の訳を残し、そのたびに警告を出す。
   - 数式と句読点だけのセルや別行立ての数式はそのまま写すので、2 つの式の間の読点は日本語でも `, ` のままである。
   - 表のセルは 1 つずつ、1 行で、エスケープしていない `|` を含めずに訳す。これを破る下訳は、プレースホルダを
     落とした下訳と同じように受け付けない。
   - 空行は英語のページに合わせる。
3. **保護する部分。** 翻訳器に渡す前に、インラインコード、`$...$` の数式、リンク先 `](...)`、エスケープした
   パイプ、URL をプレースホルダ `<xN/>` に置き換え、訳したあとで戻す。プレースホルダが原文と合わない訳は
   受け付けず、そのエントリは未訳のままにする。サイト内の別ページへのリンク（たとえば `theory.md` へのもの）は、
   ページを作るときに日本語ページ（`theory.ja.md`）へ書き換える。
4. **機械翻訳の下訳**（`scripts/docs_i18n.py translate`）。訳のないエントリを Gemini API（無料枠）に
   まとめて送る。訳語集（`locale/glossary.ja.toml`: 固定する訳語と英語のまま残す語）、前後のブロック
   （文脈）、似た古いエントリがあればその訳（英語の小さな修正が日本語の小さな修正になるように）を
   一緒に渡す。そのために、英語がページから消えたエントリは、ページの全エントリに訳が付くまで、PO ファイルに
   obsolete エントリ（`#~`）として残す。下訳が受け付けられなかったときや、API の呼び出しが失敗したときも、
   次の実行で同じ訳を渡せる。obsolete エントリはページの生成には使わない。結果は `fuzzy` を付けて書き込む。実行は書く人の手元で、`GEMINI_API_KEY` を環境変数に置く。
   CI は翻訳せず、キーも持たない。
5. **レビュー。** fuzzy のエントリは PR で人が読み、直して印を外す。サイトは fuzzy のエントリも使って
   作る（下訳が英語だけの状態より悪くなることはない）。`check` が fuzzy を列挙し、`tests/test_docs_i18n.py` は
   訳が全くないエントリがあると失敗する。
6. **ビルド。** `scripts/mkdocs_hooks.py` が、PO ファイルがあり、`X.ja.md` がコミットされていない
   ページごとに、生成した `X.ja.md` をファイル一覧へ足す。ページの移行は、PO ファイルを足して `.ja.md` を消す
   だけ（既存の日本語ページとブロックが 1 対 1 で対応するなら、`import-ja` が PO を作る）。
   ビルドは、生成したページも入れた `docs/` の写し（`build/docs_site`）を読む。写しはビルドのたびに
   書き直すので、`mkdocs serve` が監視するのは写しではなく `docs/` と `locale/ja/`。
7. **今は対象外。** README、CONTRIBUTING、`docs/dev/` は手書きの対のまま（日本語版は、ビルドが走らない
   GitHub で読む）。英語ページの言語切り替えの行は、まだ `X.ja.md` へリンクしている。

## 46. MALA とミニバッチによる確率的最適化（SOMALA / D-SOMALA）

1. **範囲（決定、2026-12-14）。** Oka, Chen & Moustaki（2025, arXiv:2406.09311v3）の 2 つの工夫を、MH-RM（§42）と同じ
   周辺最尤推定値に達する確率的な推定法として加える。(a) 受検者の特性のサンプラーを、ランダムウォーク Metropolis から
   Metropolis-adjusted Langevin algorithm（MALA。Roberts & Tweedie, 1996）に替える。(b) パラメタの更新に受検者の
   ミニバッチの確率的勾配を使う（論文の D-SOMALA。doubly stochastic）。加える理由は、(i) MALA は提案に事後分布の
   勾配を使うので、因子数が多いほどランダムウォークより混合がよい（Roberts & Rosenthal, 1998）、(ii) ミニバッチでは
   1 回の更新のコストが $N$ ではなく $n$ に比例し、$N$ が大きいときに同じ計算量で多く更新できる、の 2 つ。対象は
   MH-RM が既に扱う、節点を使わない多因子のモデル（§42.1 の (b)）で、BA-EM と §41.11 の決定論的な経路は変えない
   （BA-EM にミニバッチは入れない。項目 11）。段階は 3 つ。
   - **段階 1:** MH-RM のサンプラーの選択肢 `MHRM(sampler="mala")`。更新則は §42.3 のままなので不動点も照合も
     §42 と同じで、サンプラーだけを切り分けて確かめられる。
   - **段階 2:** 新しい推定法 `fit(..., method=SOMALA(...), key=)`。対角の前処理つきの確率的勾配の更新、
     ミニバッチ、Polyak–Ruppert 平均。`batch_size=None` は全受検者（論文の SOMALA）、整数は D-SOMALA。
   - **段階 3:** Louis の SE、結果（求積上の対数尤度、鏡映、JSON、summary）、照合（V97）。
   モデルの範囲は §42.1 と同じ（正規の潜在分布、2PL・GRM・GPCM、確認的・探索的、多母集団）で、テストレットのコピュラ（§40.3）も含めて同じ設定を
   `SpecificationError` にする（`check_mhrm` を共用）。SOMALA の推定結果の `bootstrap()` と `profile_ci()` は
   項目 15。
2. **MALA のカーネル。** 受検者 $i$ の完全データ対数尤度を $\ell_i(\boldsymbol\theta)=\sum_j\log P_j(y_{ij}\mid
   \boldsymbol\theta;\boldsymbol\eta)+\log\phi(\boldsymbol\theta;\boldsymbol\mu,\boldsymbol\Sigma)$（§42.2 の和の 1 項）と
   する。Langevin 拡散 $d\boldsymbol\theta=\nabla\ell_i\,ds+\sqrt2\,d\mathbf B$ の Euler–Maruyama 離散化を提案に使う:
   $$\boldsymbol\theta^*=\boldsymbol\theta+h\,\nabla\ell_i(\boldsymbol\theta)+\sqrt{2h}\,\mathbf z,\qquad
   \mathbf z\sim N(\mathbf 0,\mathbf I_D),$$
   $$\log\alpha=\ell_i(\boldsymbol\theta^*)-\ell_i(\boldsymbol\theta)
   -\frac{\lVert\boldsymbol\theta-\boldsymbol\theta^*-h\nabla\ell_i(\boldsymbol\theta^*)\rVert^2}{4h}
   +\frac{\lVert\boldsymbol\theta^*-\boldsymbol\theta-h\nabla\ell_i(\boldsymbol\theta)\rVert^2}{4h},$$
   確率 $\min(1,\alpha)$ で受理する（論文の式 14〜17。$U_i=-\ell_i$）。提案が非対称なので、提案密度の比が要る。
   受検者は $\boldsymbol\eta$ のもとで独立なので、$\nabla_{\boldsymbol\theta}\sum_i\ell_i$ の行 $i$ が
   $\nabla\ell_i(\boldsymbol\theta_i)$ で、`jax.value_and_grad` 1 回で全員分が得られる。1 歩あたり提案点で 1 回
   評価する（現在点の値と勾配は持ち越す）。$\ell_i(\boldsymbol\theta^*)$ か勾配が有限でない提案は棄却する。
   `_metropolis` と同じ引数と返り値にするので、§42 のサイクルと Louis の段にそのまま入る。
3. **ステップ幅 $h$。** 全受検者で共通の 1 つの値。初期値 0.1 から、ウォームアップ（初期値のもとでの 50 歩）と
   バーンインの間 $h\leftarrow h\exp(a-a^*)$ で調整し（§42.3 の提案幅と同じ規則）、本段では減衰するゲインで
   $h\leftarrow h\exp\{\gamma_t(a-a^*)\}$ と調整を続ける（適応が消えていく形）。$a^*$ は `target_acceptance` で、
   MALA の既定は 0.574（Roberts & Rosenthal, 1998 の漸近的に最適な受理率）。`step_size=` を渡せば調整せずその値で
   固定する。本段でも調整するのは、バーンインの後に負荷量が育つと事後分布が狭くなり、固定した $h$ では受理率が
   落ち続けたため（IPIP-NEO-300 の 30 因子、30,000 人: 0.574 → エポック 300 で 0.32 → 650 で 0.24）。
   **論文との違い:** 論文は候補 $\{0.01,0.05,0.1,0.2\}$ のそれぞれで 500 エポック試走し、最後の 50 エポックの
   完全データ対数尤度で選んで固定する（IPIP では 0.01。棄却率 0.8 未満が条件）。これは推定 4 回分の計算で、選択の
   基準も推定値の精度と直接は結びつかないので採らない。
4. **ミニバッチの確率的勾配と更新（段階 2）。** サイズ $n$ のバッチ $S$ について、$S$ の受検者だけを MALA で
   `n_steps` 歩（既定 1。論文と同じ）進め、ほかの受検者の $\boldsymbol\theta_i$ は据え置く。Fisher の恒等式
   （§42.2）により、厳密な事後標本のもとで
   $$\mathbf g_S=\frac1n\sum_{i\in S}\nabla_{\boldsymbol\eta}\ell_i(\boldsymbol\theta_i;\boldsymbol\eta)$$
   は受検者あたりの周辺スコア $N^{-1}\nabla\ell(\boldsymbol\eta)$ の不偏推定量になる。1 エポックのバッチ数を
   $B=\lfloor N/n\rfloor$ として、更新は
   $$\boldsymbol\eta\leftarrow\boldsymbol\eta+\frac{\gamma_t}{B}\operatorname{clip}\big(\mathbf g_S\oslash
   \mathbf c,\pm1\big),\qquad\gamma_t=g_1\,t^{-g_2},$$
   $(g_1,g_2)=$ `gain` $=(1,0.51)$（Zhang & Chen, 2022 に従う論文の値。指数が $(\tfrac12,1]$ にあるので
   Robbins–Monro の条件を満たす）。$t$ は**エポック**の番号で、1 エポックの間 $\gamma_t$ は一定（論文と同じ）。
   $\mathbf c$ は受検者あたりの完全データ情報量の対角（$c_k=-n^{-1}\sum_i\partial^2\ell_i/\partial\eta_k^2$。
   §42.2 の `complete_derivatives` の対角）の移動平均で、下限は $10^{-2}$。ウォームアップの後に全受検者で 1 回
   求め、各エポックの終わりにその最後のバッチの値 $\mathbf c_S$ へ
   $\mathbf c\leftarrow\mathbf c+\gamma_t(\mathbf c_S-\mathbf c)$ で寄せる（エポックの間は一定。追加の計算は
   1 エポックに 1 バッチ分のヘッセ行列だけ）。要素ごとの切り詰めは §42.3 の第 I 段と同じ。項目パラメタには行列の
   ヘッセ行列を使わない。潜在分布のパラメタはブロック全体で割る（下の最後の項）。**論文との違い（3 つ。どれも 2026-12-14 の測定で決めた。V74a の 2 因子 2PL、$N=2000$）:**
   - *和ではなく平均。* 論文の擬似コードは和の勾配 $\frac Nn\sum_{i\in S}$ に $\gamma_t$ を掛けるので、ステップが $N$ に
     比例する。論文の Julia コード（OSF）は、少なくとも共分散の更新では平均を使っている（項目 14）。
   - *対角の前処理。* 論文の D-SOMALA は $\mathbf D=\mathbf I$。前処理なしの平均勾配では遅すぎた: 全受検者
     （$B=1$）では 1000 エポック後も最尤推定値から最大 0.19、$n=500$ でも 0.025 に入るのに約 400 エポック。
     $\mathbf c$ で割ると、$\gamma_t=1$ が完全データ尤度の対角ニュートン法の 1 歩になり、最初の窓（50 エポック）で
     0.03〜0.05 に入る。論文が不安定とした準ニュートン（Zhang & Chen の周辺ヘッセ行列の対角近似をバッチごとに
     更新）とは違い、$\mathbf c$ は完全データの情報量（2PL・GRM・GPCM では正）で、エポックに 1 回しか動かない。
   - *ゲインを $B$ で割る。* 前処理つきで各更新に $\gamma_t$ をそのまま使うと、1 エポックの移動がニュートン法の
     $B\gamma_t$ 歩分になるのに、各受検者の $\boldsymbol\theta_i$ はエポックに 1 歩しか進まず、反復が現在の標本を
     追いかけて雑音が増える（$n=100$ で 50 エポックの窓平均の誤差が最大 0.04〜0.13）。$B$ で割ると 1 エポックの
     ゲインの合計が $\gamma_t$ になり、100 エポックの平均の誤差は $n$ によらず SE の 0.1〜0.2 倍（RMS）になった。
     したがってこの実装では、ミニバッチは 1 エポックあたりの収束を速めない（各更新が新しい標本を使うだけ）。
     論文の「同じ計算量で $N/n$ 回更新できる」利点は前処理なしの 1 次更新についてのもので、大きな $N$ での
     速さは (g) で測る。
   - *潜在分布のブロック全体（決定、2026-12-15、#313）。* 前処理は行列 $\mathbf C$ とする。項目パラメタは対角、
     潜在分布の自由パラメタ（各群の平均・分散・相関）はブロック全体 $-n^{-1}\sum_i\nabla^2\ell_i$、それ以外は 0。
     ステップは $\operatorname{clip}(\mathbf C^{-1}\mathbf g_S,\pm1)$（コレスキー分解はエポックに 1 回。移動平均と
     項目の対角の下限は上と同じ）。ブロックが正定値でないエポックでは、全パラメタを下限つきの対角で割る。
     不動点は変わらない。理由: 因子が多いと相関は $\boldsymbol\Sigma^{-1}$ を通して $\ell_i$ の中で互いに強く
     結びつき、対角だけでは、相関がまとまって動く方向のステップを桁違いに小さく見積もる。対角のままだと、
     30 因子の IPIP-NEO-300 のモデルで相関が初期値（0）の側に縮んだまま残り、負荷量はその相関のもとでの
     最適値（論文の表 6 より約 7% 小さい）に落ち着き、それでも収束と判定された。著者のデータの最初の 3,000 人
     （$n=250$）での測定。比べる相手は、著者のアルゴリズムを NumPy で独立に書いたもの（著者の 30,000 人で
     表 6 を再現する: 比 1.000、相関 0.9996、$h=0.01$ でも $0.05$ でも。長い連鎖で求めた負荷量の尺度方向の
     周辺スコアは、その推定値で 1 人あたり $+0.03$、負荷量を 0.95 倍した点で $+0.80$）:

     | 相関の前処理 | エポック | 負荷量の比（中央値） | 相関の傾き | 事後分布のもとでの $\theta^2$ の平均（最大点で 1） |
     |---|---|---|---|---|
     | 対角 | 650 | 0.924 | 0.685 | 1.21 |
     | 対角 | 2050 | 0.942 | | |
     | 対角、`n_steps=10` | 650 | 0.926 | | |
     | 対角、`gain=(3, 0.51)` | 1050 | 0.948 | | |
     | ブロック | 650 | 0.972 | 0.956 | 1.07 |
     | ブロック | 2050 | 1.002 | 0.999 | 1.01 |
     | ブロック、`gain=(3, 0.51)` | 1050 | 0.994 | 1.009 | 1.02 |

     サンプラーは先に除外した: `_mala` と NumPy の MALA は、同じパラメタとステップ幅で一致する（採択率は
     どちらも 0.676、モーメントも同じ）。データも論文のもの（著者のファイル。同じ出典から取ったこちらの
     標本とは、項目間の関連が 0.2% 以内で一致）。残っている点: ブロックにすると推定値は正しいが、エポック数では
     遅い（650 エポックで 0.97）。$N=3000$ ではどの実行も当時の停止規則を満たさなかった（項目 7）。

     30,000 人（2026-12-15、16 コア。比は表 6 に対する負荷量の比の中央値）:

     | 実行 | データ | エポック | 秒 | 規則で停止 | 比 | 表 6 との相関 | 因子間相関 |
     |---|---|---|---|---|---|---|---|
     | 対角、$n=250$ | こちらの標本 | 1000 | 1247 | はい | 0.931 | 0.991 | −0.65〜0.81 |
     | ブロック、$n=250$ | こちらの標本 | 1000 | 1272 | はい | 0.986 | 0.997 | −0.76〜0.87 |
     | ブロック、$n=250$ | 著者 | 1100 | 1390 | はい | 0.989 | 0.999 | −0.77〜0.87 |
     | ブロック、$n=250$、`tol=0.01` | 著者 | 2050 | 2525 | いいえ（上限） | 0.998 | 0.999 | −0.78〜0.88 |
     | ブロック、$n=1000$、`"independent"` | 著者 | 1000 | 1110 | はい | 0.988 | 0.999 | −0.77〜0.87 |

     （独立実装の因子間相関は −0.78〜0.89。）ブロックの実行はどれも採択率 0.57、半減は 0 回。つまり
     ブロックで 7% の差はなくなる。残るのは停止規則で、既定の `tol=0.05` は約 1% 手前で止まり、
     `tol=0.01` は推定値が届いていても上限まで止まらない（規則は 2026-12-22 に替えた。項目 7）。
5. **エポックのカーネル。** 1 エポック = 受検者の無作為な置換を $B=\lfloor N/n\rfloor$ 個のバッチに切ったもの
   （余りの $N\bmod n$ 人はそのエポックでは使わない。置換は毎エポック引き直す）。置換を $(B,n)$ の配列にして
   `lax.scan` で回すので形は静的で、jit 済みのカーネル 1 つが 1 エポックを進める。バッチは `_Static` の `y` と
   `group` を行で取り出して差し替えたもの（`dataclasses.replace`）で、§42 の `_person_logjoint` をそのまま使う。
   $\mathbf g_S$ はバッチの平均の $\boldsymbol\eta$ についての `jax.grad` 1 回。更新した $\boldsymbol\theta_S$ は
   全体の配列に書き戻す。カーネルは最後の $\boldsymbol\eta$ に加えて、エポック内の $B$ 個の更新後の値の平均を返す
   （項目 7 の平均に使う）。`batch_size=None` は $n=N$ で、1 エポック 1 更新になる。Python のループはエポック
   単位で、収束を判定する（§42.3 の実装と同じ形）。
   - **バッチの取り方（決定、2026-12-14）。** $(B,n)$ の添字を作る部分は関数 `draw_batches` に分け、設定
     `batch_sampling` で選ぶ。`"permutation"`（既定）は上の置換の分割。`"independent"` は論文のコードと同じく、
     バッチごとに全 $N$ 人から $n$ 人を非復元で引き直す（バッチ内に重複はない。1 エポックの中で複数のバッチに
     入る受検者も、一度も入らない受検者もいる。$B=\lfloor N/n\rfloor$ とゲイン $\gamma_t/B$ は同じ）。
     `"independent"` では各更新の勾配がそれまでの履歴を条件として不偏（雑音がマルチンゲール差分）で、
     Robbins–Monro 型の理論にそのまま乗る。置換の分割はエポックの中では不偏でない（収束は random reshuffling の
     結果による）が、全員の鎖が毎エポック 1 歩進む。既定を置換のままにするのは、これまでの照合（V97）がすべて
     置換で測ってあるため。測定（2 因子 2PL、$N=2000$、$n=250$、同じ鍵）: 2 つの推定値の差は最大 0.015、
     対数尤度の差は 0.04。高次元での比較はまだ（項目 10）。JSON のキーは `batch_sampling`（スキーマ 19）。
   - **受検者をかたまりに分けた微分（2026-12-15）。** 完全データの微分（§42 の `complete_derivatives`、
     `person_scores`）は受検者についての和（または行）である。(人数) × (1 人あたりの微分値の数: 全項目の
     パラメータの枠の数 + 潜在分布の値の数 × $D$) が $2^{26}$ を超えるときは、受検者を同じ大きさのかたまりに
     分けて計算し、足し合わせる（`_person_chunks`。最後のかたまりは、何も寄与しない受検者（全項目が欠測で、
     どの群にも属さない）で埋める）。理由: 全受検者を一度に微分すると人数に比例したメモリが要り、項目 4 の
     前処理は開始時に全受検者で計算するので、ミニバッチの推定でもそのメモリが要った。30 因子・2PL 300 項目・
     30,000 人では、バッチの大きさによらず約 21 GB（1 人あたり 0.7 MB）だった。小さい問題は 1 回で計算する
     ので結果はビット単位で同じ。分けた場合の和の差は丸めの水準（相対 $10^{-16}$ 程度）。MH-RM（§42）も同じ
     関数を使うので、サイクルと Louis 情報量のメモリも同じように抑えられる。
     測定（30 因子、300 項目、30,000 人。16 コア、31 GB、CPU）。1 段階 1 プロセスでの常駐メモリの最大:

     | 段階 | 修正前 | 修正後 |
     |---|---|---|
     | 前処理（`_curvature`） | 約 21 GB（3,000 人で 2.1 GB） | 3.1 GB |
     | MH-RM の 1 サイクル（どちらのサンプラーでも） | 約 29 GB（3,000 人で 2.9 GB） | 3.3 GB |
     | Louis 情報量、2 サイクル | 約 40 GB（3,000 人で 4.0 GB） | 4.3 GB |
     | 受検者別スコア | 約 17 GB（3,000 人で 1.7 GB） | 2.6 GB |
     | SOMALA の 1 エポック、$n=250$ | | 1.1 GB |
     | 重点サンプリングの対数尤度（10 点） | | 1.9 GB |

     （30,000 人の「修正前」は、3,000 人で測った増分の 10 倍。直接観測したのは前処理だけで、推定全体の
     21.8 GB として見えていた。）30,000 人の推定全体（上限 24 GB）: SOMALA $n=250$ を収束まで（1000 エポック、
     重点サンプリングの対数尤度つき）1159 秒・3.3 GB。修正前は 1247 秒・21.8 GB で、推定値は同じ（保存した値
     での最大の差は 0）、対数尤度も同じ。SOMALA $n=N$ は 70 エポックで 470 秒・3.4 GB。MH-RM（ランダム
     ウォーク）は 255 サイクルで 2053 秒・3.7 GB。MH-RM（MALA）は 255 サイクルで 2092 秒・3.7 GB（あとの 3 つは
     反復の下限で止めたもので、収束していない）。
6. **制約。** $\boldsymbol\eta$ は §42 と同じ（平均・分散・相関。表の上下限つき）。
   - **相関（決定、2026-12-14。論文の方法に合わせる）。** 相関がすべて自由な群では、提案された変化
     $\boldsymbol\Delta=\mathbf R^{\text{target}}-\mathbf R$ をコレスキー因子（$\mathbf R=\mathbf B\mathbf B^\top$、
     $\mathbf B$ は下三角で各行が単位ノルム）に移し、行を正規化し直す:
     $$\mathbf B^*=\mathbf B+\mathbf B\,\Phi(\mathbf B^{-1}\boldsymbol\Delta\mathbf B^{-\top}),\qquad
     \mathbf R^{\text{new}}=\tilde{\mathbf B}\tilde{\mathbf B}^\top .$$
     $\Phi$ は厳密な下三角と対角の半分を残す写像（$\mathbf B\Phi(\cdot)$ は $\mathrm d\mathbf B\,\mathbf B^\top+
     \mathbf B\,\mathrm d\mathbf B^\top=\boldsymbol\Delta$ の下三角の解）、$\tilde{\mathbf B}$ は $\mathbf B^*$ の各行を
     単位ノルムにしたもの。$\mathbf R^{\text{new}}$ はステップの大きさによらず相関行列で、1 次では
     $\mathbf R+\boldsymbol\Delta$ に一致する（誤差はステップの 2 乗）。論文とそのコード（OSF の
     `DSOMALA_CONFM2PL.jl`）は $\mathbf B$ の勾配で直接更新して行を正規化する。ここでは $\boldsymbol\eta$ の
     パラメタ化・前処理・Louis の SE を §42 と共有するために、相関の空間で決めたステップを $\mathbf B$ に移す。
     固定された相関がある群（探索的モデル、`correlated=False`、個別に固定した相関）は対象外で、ステップは
     そのまま。
   - **それ以外。** 上下限、分散の正値性、バッチの $\sum_{i\in S}\ell_i$ が有限であることはバッチの上で判定し、
     満たさないステップは §42.3 と同じく最大 10 回半分にして、だめなら据え置く。V97 のケースでは半減は 1 回も
     起きていない。
7. **段と最終推定値。**
   - **線形因子モデルからの初期値（2026-12-22 に決定、#323。2026-12-15 からそれまでは単純構造の和得点）。**
     ライブラリの初期値（§4.10。相関は 0）からだと、最初のエポックは負荷量の尺度と相関に費やされる。この 2 つは連動して、
     ゆっくり動く。確認的モデルで `fit` に表が渡されていないときは、負荷のパターンによらず、次のように始める。
     1. *抽出。* 応答を、項目ごとに観測された受検者で標準化して $z_{ij}$ とする。その相関行列（観測された応答の対ごと）に、
        対角の独自分散 $\boldsymbol\Psi$ を持つ線形モデル
        $\mathbf z_i=\boldsymbol\Lambda\boldsymbol\theta_i+\boldsymbol\varepsilon_i$、
        $\boldsymbol\theta_i\sim N(\mathbf 0,\boldsymbol\Phi)$ を EM（Rubin & Thayer, 1982）500 回で当てはめる。
        $\boldsymbol\Lambda$ は、自由または 0 でない値に固定された傾きの位置だけを持つ。$\boldsymbol\Phi$ は相関行列で、
        モデルで自由な成分を推定し、ほかは固定値のまま。1 回の反復は $J\times J$ の行列の上で済み、$N$ によらない。独自分散の
        下限は 0.05。負荷量の和が負の因子は反転する（§15.31）。0 でない固定された相関があるときは反転しない。次に、
        各受検者の特性を
        $N(\mathbf V_i\sum_j\boldsymbol\lambda_jz_{ij}/\psi_j,\mathbf V_i)$、
        $\mathbf V_i=(\boldsymbol\Phi^{-1}+\sum_j\boldsymbol\lambda_j\boldsymbol\lambda_j^\top/\psi_j)^{-1}$
        （和は観測された項目について）から抽出し、全受検者で標準化する。平均（回帰得点）ではなく抽出値を使う。
        平均からの初期値は推定値から遠かった（下の表）。
     2. *パラメータ。* $\boldsymbol\theta_i$ を抽出値に固定する。まず、潜在分布の自由なパラメータを、群ごとの抽出値の
        モーメント（平均、$n_g$ で割った共分散の分散と相関）に置く（複数の群が共有するパラメータは群の値の平均。
        上下限の内側に収める。結果が実行可能でなければ置かない）。1 群で平均 0、分散 1 なら、これが完全データの
        推定値。下の歩みだけでは、因子が多いとここに届かなかった。著者のデータ（30 因子、相関 435 個）では 25 歩の
        あとも相関が最大 0.33 ずれ、当てはめは因子ごとに負荷量が 0.9〜1.7 倍ずれたまま進み、1,300 エポックで収束と
        判定して止まったときの表 6 との相関は 0.909 だった（8 因子のテストでは $10^{-15}$ まで一致していた）。
        そのあと、全受検者で
        $\boldsymbol\eta\leftarrow\boldsymbol\eta+\operatorname{clip}(\mathbf C^{-1}\mathbf g,\pm1)$ を 25 歩。
        $\mathbf g$、$\mathbf C$、引き戻し、半減は項目 4 と 6 のもの。抽出値を所与とした完全データの最尤推定値で、
        項目パラメータも潜在分布も同じ扱い（相関は抽出値の相関になる）。25 歩は収束までは回さない。8 因子・500 人で
        次のステップは最大 0.005（切片が 3 を超える項目）で、5 歩ごとに半分になる。初期値としてはこれで足りる。
     3. 連鎖は抽出値から始める。線形モデルを当てはめられないとき、または結果が有限でないか実行可能でないときは、
        ライブラリの初期値と $\boldsymbol\theta_i=\mathbf 0$ を使う。

     探索的モデルはライブラリの初期値のまま。すでにポリコリック相関の因子分析から来ていて（§41.4）、この初期値より
     近かった（下の表）。2026-12-22 の測定（`validation/simulation/somala_starts/`）: 初期値と、あるエポック（バーンインの
     最初から数える）で終わる 50 エポックの平均が推定値からどれだけ離れているかを、完全データの標準誤差を単位とする
     全パラメータの RMS で示す。基準は比べた推定の最後の 500 エポックの平均（$N=4000$ では 300。30 因子では、ライブラリの
     初期値からの 2,000 エポックの推定 2 本）。

     | モデル | 初期値 | 開始時 | 50 | 100 | 200 | 600 |
     |---|---|---|---|---|---|---|
     | 4 因子、32 項目、うち 8 項目が 2 因子に負荷、相関 0.5、$N=2000$ | ライブラリ | 10.5 | 2.14 | 0.51 | 0.29 | 0.13 |
     | | 線形、抽出 | 1.6 | 0.38 | 0.25 | 0.25 | 0.13 |
     | | 線形、平均 | 4.0 | 1.25 | 0.27 | 0.23 | 0.13 |
     | 8 因子、48 項目、うち 12 項目が 2 因子に負荷、相関 0.5、$N=2000$ | ライブラリ | 18.6 | 5.84 | 1.76 | 0.56 | 0.26 |
     | | 線形、抽出 | 1.0 | 0.69 | 0.72 | 0.41 | 0.24 |
     | 一般因子と特殊因子 4 つ、32 項目、$N=2000$ | ライブラリ | 9.4 | 3.40 | 1.45 | 0.62 | 0.30 |
     | | 線形、抽出 | 1.6 | 0.80 | 0.64 | 0.54 | 0.30 |
     | | 線形、平均 | 3.4 | 1.35 | 0.94 | 0.66 | 0.31 |
     | 8 因子、48 項目、単純構造、相関 0.6、$N=4000$ | 和得点 | 15.7 | 2.70 | 0.73 | 0.35 | 0.27 |
     | | 線形、抽出 | 1.1 | 0.60 | 0.46 | 0.36 | 0.27 |
     | 探索的 4 因子、$N=2000$ | ライブラリ | 1.2 | 0.88 | 0.77 | 0.53 | 0.25 |
     | | 線形、抽出 | 1.5 | 1.11 | 1.01 | 0.71 | 0.29 |
     | 30 因子、著者の IPIP-NEO-300、$N=30{,}000$ | 和得点 | 23.7 | 10.3 | 5.69 | 3.38 | – |
     | | 線形、抽出 | 7.4 | 4.81 | 3.57 | 2.36 | – |

     確認的なパターンでは、単純構造も含めてすべてこの初期値のほうが近いので、和得点を置き換える。数百エポックの後は
     どの初期値も同じになる。短くなるのは最初のエポックだけで、`n_average` が既定の 500 なら、小さいモデルが止まるエポックは
     変わらない。線形モデルは近似で、その誤差は $N$ とともに小さくならないので、30,000 人では標準誤差を単位とすると大きい。
     抽出そのものは 2,000 人で 2〜3 秒（混んだ計算機で。全受検者での 25 歩のほうが長い）。

     30 因子では、この表の基準そのものが収束していなかった。周辺尤度の最大点（項目 7 の「30 因子の収束先」）を基準にすると、
     2 つの行は 50 / 100 / 200 エポックで 11.3 / 6.8 / 4.6 と 5.7 / 4.5 / 3.2、500 エポックで 2.7 と 2.1。相対的な規則が
     止めるのは 1,200 でなく 1,150 エポックなので、推定はほとんど短くならないが、そこで報告する推定値はより近い
     （RMS 1.1 と 1.6、最大の誤差 9 と 22）。

     *2026-12-15 の初期値。* $\boldsymbol\theta_i$ は、因子ごとに標準化した項目の平均を標準化したもので、項目の符号は因子の
     項目の相関行列の第 1 固有ベクトルから決め、単純構造だけに使った。以下はその測定。
     論文のコードは和得点とその相関から始めるが、負荷量は 1、切片は 0 のまま（項目 14）。それだけでは、ここでは効かなかった。
     著者の IPIP-NEO-300 データ（30,000 人、30 因子、$n=1000$。外から差し替えた実験で、得点は素点の和。負荷量の論文の
     表 6 に対する比の中央値。そのエポックで終わる 500 エポックの平均）での測定:

     | 初期値 | 500 | 750 | 1000 |
     |---|---|---|---|
     | ライブラリのもの | 0.958 | 0.981 | 0.989 |
     | 得点とその相関だけ | – | – | 0.993（最後の 50 エポック。ライブラリのものも 0.993） |
     | 得点と、それに当てはめたパラメータ | 0.988 | 0.993 | 0.996 |
     | 実装したこの初期値（潜在分布はモーメント、そのあと 25 歩） | 0.988 | 0.993 | 0.996 |

     実装した初期値は、外から差し替えた実験と窓ごとに一致する（比の中央値の差 0.0006 以内、相関パラメタの差 0.001
     以内）。既定の設定（`SOMALA(batch_size=1000)`）では 1,050 エポックで収束と判定して止まり（ライブラリの初期値、
     $n=250$ では 1,100）、比の中央値 0.996、表 6 との相関 0.9993 だった（同 0.989、0.999）。

     バーンイン後の最初の 50 エポックは 0.902 ではなく 0.981 にある。項目パラメータだけゲインを上げる（3 倍と 6 倍、
     潜在分布は 1 倍）と 0.002〜0.003 の上乗せで、採用しない。全パラメータのゲインを上げる（3 倍以上）と、3,000 人では
     どちらの初期値からも相関が崩れた。
   - **ウォームアップ:** 初期値のもとで全受検者を 50 歩（§42.3 と同じ）。抽出値から始め、抽出値がなければ
     $\boldsymbol\theta_i=\mathbf 0$ から。
   - **バーンイン**（`n_burn_in` エポック、既定 50）: $h$ を調整しながら更新する。平均には入れない。
   - **本段**（最大 `max_epochs`、既定 2000）: $h$ は減衰するゲインで調整（項目 3）。$\gamma_t$ の $t$ はバーンインから通しで数える。
   - **最終推定値**は Polyak–Ruppert 平均（Polyak & Juditsky, 1992; Ruppert, 1988）: 直近 `n_average` エポック
     （既定 500。論文と同じ）の**すべての更新**の後の $\boldsymbol\eta$ の平均（エポックごとの平均の平均）。
     指数 0.51 の遅い減衰は平均と組にして使う（最後の反復だけでは雑音が大きい）。$\boldsymbol\eta$ の実行可能な
     集合（上下限、相関行列、GRM の閾値の順序）は凸なので、平均も実行可能。
   - **収束（決定、2026-12-22、#322）。** バーンインの後、`window` エポック（既定 50）ごとに判定する。規則は
     `stopping` で選ぶ。
     - `"relative"`（既定）。推定値に平均する直近 `n_average` エポック（既定 500）の前半と後半の平均を
       $\bar{\boldsymbol\eta}_1$、$\bar{\boldsymbol\eta}_2$ として、
       $$\Big\{\frac1p\sum_{k=1}^p\Big(\frac{\bar\eta_{2k}-\bar\eta_{1k}}{s_k}\Big)^2\Big\}^{1/2}
       <\texttt{tol},\qquad\max_k\Big|\frac{\bar\eta_{2k}-\bar\eta_{1k}}{s_k}\Big|<3\,\texttt{tol},
       \qquad s_k=\sqrt{[\mathbf C^{-1}]_{kk}/N}$$
       が `n_consecutive` 回（既定 1）続いたら止める。`tol` の既定は 0.5。$s_k$ は項目 4 の前処理から得る完全データの
       標準誤差（下限も同じ。潜在分布のブロックが正定値でなければ下限つきの対角だけ）なので、追加の計算は要らない。
       $\boldsymbol\theta$ とともに失われる情報を数えないので、推定値の標準誤差より小さい。`n_average` エポックより前には
       判定しない。
     - `"absolute"`。論文の補遺 A.4 の規則で、2026-12-22 まではこれだけだった。幅 `window` エポックの重ならない窓ごとに
       平均をとり、隣り合う窓の平均の差の絶対値の最大が `tol`（既定 0.05。論文の実データの値）未満になることが
       `n_consecutive`（既定 10。論文と同じ）回続いたら止める。このとき `n_average` の既定は `window * n_consecutive`。
     - 届かなければ、最後の判定での値を示す `ConvergenceWarning`。JSON のキーは `stopping`（スキーマ 20）で、スキーマ
       19 のファイルは `"absolute"` と読む。`stopping` なしの `SOMALA(tol=...)` は、既定の規則とともに `tol` の単位が
       変わったので、`FlexpyirtWarning` を出す（`MHRM` と同じ。§42.3）。

     *理由。* 窓平均のモンテカルロ雑音は、モデルが同じなら $N$ によらず $s_k$ の一定の割合になる。2 因子で、推定の後半の
     （隣り合う窓平均の差）$/s_k$ のパラメタについての二乗平均平方根（RMS）は、$N$ = 200、500、2,000、10,000 で
     0.061、0.063、0.062、0.065。したがって絶対値の `tol` は、$N$ が小さいと雑音より厳しい要求になり（$N=200$ では
     一度も満たされない）、$N$ が大きいとほとんど何も要求しない。
     *測定（2026-12-22。`validation/simulation/somala_stopping/`）。* 規則が止めるエポック（バーンインの後から数える）と、
     そこで報告する推定値の誤差（$s_k$ 単位、RMS / 最大）。基準は、確認的 2 因子では BA-EM、探索的モデルと 8 因子では
     より長い推定の最後の 1,000 エポックの平均、30,000 人では SOMALA を使わずに求めた周辺尤度の最大点
     （下で述べる）。

     | データ | `"absolute"`、0.05 | `"relative"`、0.5 |
     |---|---|---|
     | 2 因子、2PL 20 項目、$N=200$（シード 2 つ） | 3,000 まで止まらない | 500: 0.10 / 0.2、0.06 / 0.1 |
     | $N=500$ | 1,200: 0.10 / 0.2、1,150: 0.09 / 0.3 | 500: 0.07 / 0.2、0.08 / 0.3 |
     | $N=2000$ | 550: 0.06 / 0.1、600: 0.07 / 0.2 | 500: 0.05 / 0.1、0.08 / 0.2 |
     | $N=10{,}000$ | 550: 0.07 / 0.2、550: 0.09 / 0.2 | 500: 0.08 / 0.2、0.11 / 0.2 |
     | 2 因子、GRM 20 項目、$N=500$ | 600: 0.07 / 0.2、700: 0.06 / 0.2 | 500: 0.07 / 0.2、0.07 / 0.2 |
     | 同、$N=5000$ | 550: 0.06 / 0.2 | 500: 0.07 / 0.2 |
     | 探索的 2 因子、$N=1000$（ライブラリの初期値） | 650: 0.19 / 0.4 | 500: 0.25 / 0.7 |
     | 8 因子、2PL 48 項目、$N=500$ | 2,000 まで止まらない | 500: 0.21 / 0.8 |
     | 同、$N=2000$ | 1,350: 0.13 / 0.4 | 500: 0.16 / 0.4 |
     | 30 因子、著者の IPIP-NEO-300、$N=30{,}000$、ライブラリの初期値、$n=250$ | 1,050: 2.66 / 29.6 | 1,500: 1.73 / 22.0 |
     | 同、$n=1000$ | 1,050: 2.60 / 28.7 | 1,500: 1.75 / 20.8 |
     | 同、和得点の初期値、$n=1000$（1,000 エポックの推定） | 1,000: 1.84 / 25.2 | 1,000 ではまだ（差 0.53、誤差 1.84 / 25.2） |
     | 同、別の推定（1,200 エポック） | – | 1,200: 1.59 / 22.3 |
     | 同、線形モデルの初期値（項目 5）、$n=1000$ | – | 1,150: 1.14 / 9.2 |

     30 因子では、前半と後半の差が 0.5 のとき、誤差は RMS で 1.1〜1.8 残る。絶対値の規則が止まるときは 1.8〜2.7。最大の誤差は
     まだ動いている個々のパラメタのもので、RMS では抑えられない。周辺尤度の標準誤差（$s_k$ より大きく、中央値で 1.5 倍）を
     単位にすると、相対的な規則が報告する推定値の誤差は、RMS で、線形モデルの初期値から 0.65、和得点から 0.81、ライブラリの
     初期値から 0.89〜0.90。最大の誤差は、線形モデルで 3.4、ほかは 7.5〜8.2。
     *30 因子の収束先（2026-12-22。`validation/simulation/somala_starts/newton.py`）。* 上の誤差は、はじめ、ライブラリの初期値
     からの 2,000 エポックの推定 2 本の、最後の 500 エポックの平均を基準に測った。その基準では線形モデルの初期値のほうが悪く
     見えた（1,150 エポックで 0.72 / 14.9、和得点は 1,200 エポックで 0.52 / 5.4）。原因は 1 つの相関、因子 9 と 20
     （`../somala_stopping/record.py` の `F09` と `F20`）で、0.873 と 0.858 に分かれていた。ほかの初期値からの推定では、
     2,000 エポックの後もこの相関がまだ上がっていて（0.8583 と 0.8598）、新しい初期値からは 0.872〜0.873 で横ばいだった。
     そこで、SOMALA を使わずに最大点を求めた。特性値を独立に近い形で抽出し（Laplace 近似を提案分布とする独立サンプラー、
     1 人 200 個）、Fisher の恒等式で周辺スコアを求め、受検者ごとのスコアの外積（Berndt et al., 1974）で刻みを決めて、
     全幅で 4 回、半分の幅で 3 回進める。出発点はその基準と新しい推定値の 2 つで、乱数も別にした。この相関は 0.8747 と
     0.8750 に着く（標準誤差 0.003）。全パラメタでは、2 つの結果の差は RMS で標準誤差の 0.17 倍、$s_k$ の 0.30 倍で、その平均を
     基準とした。はじめの基準はそこから 1.27 / 16.9 $s_k$ 離れている。ライブラリの初期値からは、2,000 エポックの後も、
     $\pm1$ に近い相関が最大点に着いていない。残る問題: 相対的な規則は 1,035 個のパラメタ全体の動きを平均するので、これを
     見つけられない（次の段落の変更まで）。
     *最大のずれ（2026-12-23 に追加）。* どのパラメタのずれも $3\,$`tol` $=1.5\,s_k$ 未満であることを条件に加えた。この値は
     手元の推定を分ける。2〜8 因子（項目 10 の (g) の推定、500〜1,000 エポックの判定）では、落ち着いた推定の最大のずれは
     約 1.2 以下で、止まるエポックは変わらなかった（既定の初期値からの 16 個の推定がすべて 500）。30 因子では、前の規則は
     1 つのパラメタがまだ 2〜3.4 動いているうちに満たされていた。線形因子モデルの初期値からの 3,000 エポックの推定（別のシード、
     $n=1000$）。誤差は最大点との差で、単位は周辺の標準誤差:

     | 規則 | 停止 | ずれ、RMS / 最大 | 誤差、RMS / 最大 |
     |---|---|---|---|
     | RMS だけ | 950 | 0.47 / 2.67 | 0.75 / 3.12 |
     | RMS と最大 | 1,550 | 0.39 / 1.48 | 0.51 / 2.18 |
     | （推定の終わり） | 3,000 | 0.32 / 1.64 | 0.36 / 1.63 |

     ライブラリの初期値からは、2,000 エポックの後も最大のずれが 1.8 で、着いていない相関があった。この推定は警告つきで
     終わるようになり、それが正しい。この規則が抑えるのはずれであって誤差ではない。情報の多くが $\boldsymbol\theta$ とともに
     失われるパラメタは、残りの距離のごく一部ずつしか動かないので、1,035 個のうち最も悪いパラメタには標準誤差の約 2 倍の
     誤差が残る。これだけパラメタが多いと、推定の終わりでも最大のずれはおそらく雑音だけで 1.5 前後になるので、3 より小さい倍率では
     満たされない。
     *採らなかった規則。* 同じ窓平均の差を $s_k$ で割り、最大が 0.5 未満、または RMS が 0.2 未満になることが 10 回続く
     規則。30 因子では 50 エポックの窓の雑音が RMS で 0.2 $s_k$、最大で約 0.9 あるので、2,000 エポックではどちらも満たされない。
     雑音より大きい許容値にすると、遅い動きを見逃す（推定値が 1.8 ずれているとき、隣り合う窓の差は 0.27 だった）。250 エポック
     ずつの半分なら、雑音は平均され、動きは積み上がる。最大のずれへの上限は、ライブラリの初期値から
     2,000 エポックの後も 1.8 だったので 2026-12-22 には採らず、翌日に採用した（上）。その推定は着いていなかったため。
     `tol` 0.3 は 30 因子では 2,000 エポックで満たされず（0.33〜0.37）、0.7 は 250〜400 エポック早く、誤差 1.0〜1.3 で止まる。
     **MH-RM にも同じ問題がある**（§42.3、mirt の規則。2026-12-23 に既定を置き換えた）。絶対値の規則で、1 回の更新だけを見る。更新の
     大きさはゲインと雑音の積なので、$N$ と、減衰するゲイン $\gamma_k$ に依存し、どの推定もいずれは
     満たす。上の 2 因子のデータ、シード 2〜3 個ずつ: $N=200$ で段階 III の 235〜238 サイクル、$N=500$ で
     123〜139、$N=2000$ で 45〜55、$N=10{,}000$ で 22 サイクルで止まり、誤差は RMS で 0.12〜0.25 $s_k$。この 2 因子の
     データでは、段階 I と II の終わりで推定値の近くにいるので、早く止まる害は小さい。因子が多い場合は測っていない。
   - **決定性**は §42.3 と同じ（`key=` が必須。置換、提案、受理の乱数はすべてその分割から作る）。
8. **標準誤差、対数尤度、結果（段階 3）。** §42.4〜42.6 をそのまま使う（`_mhrm.finish` を共用）。
   - `se="louis"`: 推定値に固定し、全受検者を MALA で進めて §42.4 の式で求める（1 サイクル 5 歩）。平均した
     推定値は最後の反復と異なり、バッチに入らなかった受検者の $\boldsymbol\theta_i$ は古いパラメタのもとの標本
     なので、先に推定値のもとで全員を 50 歩進める。**論文との違い:** 論文の式 (31) は 1 回の抽出のスコアの外積
     $\nabla\log f_i\,\nabla\log f_i^\top$ を $E[\nabla\log f_i]E[\nabla\log f_i]^\top$ の代わりに平均する。
     これは事後分布のもとでのスコアの共分散の分だけ大きく偏る（SE が小さく出る）ので採らない。
   - `loglik` は設定で選ぶ（項目 13）: 評価しない（`SOMALA` の既定）、結果の求積上の決定的な 1 回の評価（§42.5）、
     重点サンプリング。
   - `_method` は `SOMALA` オブジェクト（JSON の型 `"SOMALA"`、スキーマ 19。旧ファイルも読める）。`MHRM` には
     `sampler` が加わる（スキーマ 18 までのファイルは `"random_walk"` として読む）。`history` はエポック単位で、
     `stage`（1 バーンイン、2 本段）、`gain`、`acceptance`、`step_size`、`complete_loglik`（受検者あたり、バッチの
     平均）、`safeguard` を持つ。探索的モデルの鏡映は §42.6 と同じ。`summary()` は収束の行に SOMALA と書く。
9. **照合（V97）。** mirt に MALA もミニバッチもないので、アルゴリズムではなく**推定値**を照合する（最尤推定値は
   同じ。§42.7 と同じ組み立て）。数値は VALIDATION.md の V97（2026-12-14 測定）。
   - (a) カーネル: 1 歩が式どおりであること（提案と、scipy の正規密度で書いた $\log\alpha$。$h\to0$ で必ず受理）。
     $\boldsymbol\eta$ を固定した MALA の $\boldsymbol\theta_i$ の事後平均と事後 SD が、直積格子上の EAP とその SE に
     モンテカルロ誤差の範囲で一致する（2 因子の 2PL と GRM）。
   - (b) 段階 1: V74a のモデルで `MHRM(sampler="mala")` が直積格子上の BA-EM と V74a の許容誤差で一致する。Louis の
     SE を Oakes の SE と比べる。
   - (c) 段階 2: 2 因子の確認的 2PL と GRM で `SOMALA()` と `SOMALA(batch_size=500)` が BA-EM と一致する。
   - (d) 厳密な分解: V78a の 6 因子の独立クラスター 2PL を 1 次元の個別の推定と比べる（V74b の許容誤差）。
   - (e) mirt: V74c（相関のある 3 因子の確認的 GRM、mirt EM と Oakes の SE）と V78c（6 因子の探索的 2PL）の既存の
     参照値と、その許容誤差。新しい R のスクリプトは要らない。
   - (f) 単体テスト: バッチの勾配が受検者ごとのスコアの平均と一致、1 エポックが手で組んだ更新の列と一致、
     実行可能でないステップの半減、同じキーなら同じ推定、JSON の往復と旧スキーマ、設定の誤りの検出。
   - (g) 速さ（`validation/simulation/`。照合ではなく測定。2026-12-23 に実施、結果は項目 10）: 因子数と $N$ を変え、経過時間あたりの誤差を
     MH-RM、`MHRM(sampler="mala")`、SOMALA、D-SOMALA で比べる。論文の主張（高次元ほど MALA が速い、低次元の
     M2PL ではミニバッチの最終精度がやや悪い）が再現するかを見る。利用者向けの文書に速さを書くのはこの測定の
     あと。
10. **測ってから決めること（未決）。**
    - *2026-12-22 に決定（#324）: ゲインは $B$ で割ったまま、`batch_sampling` の既定も `"permutation"` のまま。* 未決だったのは、
      ゲインを $B$ で割ってもミニバッチに利点が残るかと、どちらの抽出がよいか。推定値からの距離（項目 7 と同じ。2PL、単純構造、
      相関 0.6、$N=4000$、$n=200$、つまり $B=20$。3 因子（各 8 項目）は BA-EM と、8 因子（各 6 項目）は長い推定の平均と
      比べる。初期値は和得点。値が 2 つある欄はシード 2 つ。`validation/simulation/somala_starts/`）:

      | 因子 | 1 回の更新のゲイン | 50 | 100 | 200 | 400 | 600 |
      |---|---|---|---|---|---|---|
      | 3 | $\gamma_t/B$（この実装） | 1.10, 1.21 | 0.26, 0.32 | 0.27, 0.22 | 0.15, 0.18 | 0.19, 0.14 |
      | 3 | $3\gamma_t/B$ | 0.47 | 0.23 | 0.35 | 0.22 | 0.25 |
      | 3 | $\gamma_t$（著者のコード） | 0.51 | 0.25 | 0.34 | 0.31 | 0.37 |
      | 3 | バーンインだけ $\gamma_t$、あとは $\gamma_t/B$ | 0.51 | 0.49 | 0.28 | 0.15 | 0.19 |
      | 3 | 全受検者を 1 バッチ | 1.06 | 0.36 | 0.22 | 0.13 | 0.15 |
      | 3 | $\gamma_t/B$、独立な抽出 | 0.98, 1.19 | 0.35, 0.33 | 0.22, 0.26 | 0.22, 0.22 | 0.22, 0.15 |
      | 8 | $\gamma_t/B$ | 2.70, 2.57 | 0.73, 0.65 | 0.35, 0.39 | 0.32, 0.28 | 0.27, 0.27 |
      | 8 | $3\gamma_t/B$ | 1.25 | 0.52 | 0.45 | 0.48 | 0.39 |
      | 8 | $\gamma_t$ | 14.9 | 0.94 | 0.60 | 0.64 | 0.56 |
      | 8 | バーンインだけ $\gamma_t$、あとは $\gamma_t/B$ | 14.9 | 0.67 | 0.34 | 0.34 | 0.26 |
      | 8 | 全受検者を 1 バッチ | 2.42 | 0.69 | 0.31 | 0.24 | 0.26 |
      | 8 | $\gamma_t/B$、独立な抽出 | 2.77, 2.60 | 0.77, 0.66 | 0.38, 0.43 | 0.30, 0.31 | 0.26, 0.23 |

      大きなゲインが役に立つのは 3 因子の最初の 50 エポックだけで、そのあとの誤差は 2 倍になる。8 因子で $\gamma_t$ を
      そのまま使うと、バーンインの間にパラメータが大きく外れる。項目 7 の初期値があれば、得るものは残らない。
      ミニバッチの 1 エポックの精度は全受検者の 1 エポックと同じで、それより良くはない。このゲインでは、ミニバッチの利点は
      1 エポックの時間だけになる。4,000 人では差がなく（8 因子でどちらも 0.3〜0.5 秒、混んだ計算機で）、30,000 人・30 因子では
      $n=1000$ で 1.2 秒、全受検者で 6.9 秒だった。したがって `batch_size` は大きな $N$ のための選択肢として残す。2 つの抽出の
      差はここでも 30 因子でも雑音の範囲（表 6 に対する比の中央値は、置換の分割の $n=250$ で 0.989、独立な抽出の
      $n=1000$ で 0.988。バッチの大きさが違うので、条件をそろえた比較ではない）。測定していないもの: ゲインの別の指数、
      120 を超える $B$。
    - *MH-RM との速さの比較 (g)（2026-12-23 に測定、`validation/simulation/somala_speed/`）。* 2PL、単純構造、1 因子 6 項目、
      相関はすべて 0.5。条件ごとに 1 つのデータで、アルゴリズムのシードを 2 つ。CPU（16 コア）、float64。誤差は全パラメータの
      二乗平均平方根で、単位は推定値の標準誤差。基準は、4 つの方法と何も共有しない方法（独立サンプラー、Fisher の恒等式、外積の
      ステップ）で求めた周辺尤度の最大点（それ自身の誤差は約 0.03。$D=2$、$N=1000$ で BA-EM との差は 0.02）。「停止」は
      その日の既定の停止規則（MH-RM は mirt の規則。§42.3 の相対的な規則なら、ここでは 350〜400 サイクル）。「0.25 まで」は、誤差がそれ以降ずっと 0.25 を下回る時間で、MH-RM は最後の反復値、SOMALA は後半の
      エポックの平均で測る。秒は、反復数 × 1 反復の時間 + 反復の外の時間で、コンパイルと標準誤差の計算は含まない。「最後」は
      段階 III の 1,000 サイクル後、または 1,000 エポック後。

      | $D$ | $N$ | 方法 | 1 反復の ms | 停止 | 秒 | そのときの誤差 | 0.25 までの秒 | 最後の誤差 |
      |---|---|---|---|---|---|---|---|---|
      | 2 | 4,000 | MH-RM | 9 | 281, 297 | 2.7, 2.8 | 0.17, 0.13 | 2.4, 2.4 | 0.07, 0.08 |
      | 2 | 4,000 | MH-RM（MALA） | 12 | 283, 276 | 3.3, 3.2 | 0.17, 0.12 | 2.7, 3.0 | 0.10, 0.05 |
      | 2 | 4,000 | SOMALA | 6 | 550, 550 | 3.7, 3.7 | 0.08, 0.05 | 0.7, 0.8 | 0.07, 0.10 |
      | 2 | 4,000 | SOMALA（$n=200$） | 10 | 550, 550 | 5.9, 5.9 | 0.09, 0.06 | 0.9, 0.9 | 0.07, 0.05 |
      | 4 | 1,000 | MH-RM | 6 | 371, 321 | 2.5, 2.1 | 0.13, 0.13 | 1.7, 1.7 | 0.08, 0.07 |
      | 4 | 1,000 | MH-RM（MALA） | 7 | 343, 344 | 2.6, 2.6 | 0.11, 0.08 | 1.6, 1.7 | 0.07, 0.05 |
      | 4 | 1,000 | SOMALA | 5 | 550, 550 | 2.9, 2.9 | 0.08, 0.14 | 0.8, 0.8 | 0.06, 0.08 |
      | 4 | 1,000 | SOMALA（$n=200$） | 5 | 550, 550 | 3.1, 3.1 | 0.07, 0.08 | 0.8, 1.3 | 0.07, 0.08 |
      | 4 | 4,000 | MH-RM | 17 | 295, 292 | 5.1, 5.1 | 0.19, 0.20 | 4.4, 4.4 | 0.11, 0.11 |
      | 4 | 4,000 | MH-RM（MALA） | 19 | 292, 294 | 5.7, 5.8 | 0.12, 0.08 | 4.8, 3.2 | 0.07, 0.05 |
      | 4 | 4,000 | SOMALA | 12 | 550, 550 | 7.0, 7.0 | 0.10, 0.08 | 2.4, 2.4 | 0.08, 0.11 |
      | 4 | 4,000 | SOMALA（$n=200$） | 18 | 550, 550 | 10.6, 10.6 | 0.08, 0.07 | 1.6, 1.9 | 0.09, 0.08 |
      | 4 | 16,000 | MH-RM | 56 | 268, 273 | 15.1, 15.4 | 0.24, 0.15 | 14.2, 14.2 | 0.13, 0.07 |
      | 4 | 16,000 | MH-RM（MALA） | 68 | 267, 271 | 18.3, 18.5 | 0.12, 0.10 | 14.9, 17.2 | 0.06, 0.06 |
      | 4 | 16,000 | SOMALA | 45 | 550, 550 | 26.2, 26.2 | 0.11, 0.08 | 5.2, 5.6 | 0.08, 0.10 |
      | 4 | 16,000 | SOMALA（$n=200$） | 71 | 550, 550 | 40.2, 40.2 | 0.07, 0.08 | 6.5, 5.1 | 0.08, 0.08 |
      | 8 | 4,000 | MH-RM | 135 | 291, 304 | 39.6, 41.4 | 0.23, 0.18 | 37.2, 34.2 | 0.12, 0.09 |
      | 8 | 4,000 | MH-RM（MALA） | 136 | 306, 299 | 41.8, 40.8 | 0.20, 0.15 | 34.0, 34.3 | 0.13, 0.11 |
      | 8 | 4,000 | SOMALA | 116 | 550, 550 | 66.4, 66.4 | 0.09, 0.12 | 11.8, 14.7 | 0.15, 0.10 |
      | 8 | 4,000 | SOMALA（$n=200$） | 92 | 550, 550 | 53.5, 53.5 | 0.10, 0.11 | 11.5, 9.7 | 0.10, 0.11 |
      | 8 | 4,000 | SOMALA（MH-RM の初期値） | 116 | 600, 600 | 72.2, 72.2 | 0.11, 0.11 | 30.3, 23.5 | 0.15, 0.10 |
      | 8 | 4,000 | SOMALA（$n=200$、MH-RM の初期値） | 92 | 550, 550 | 53.5, 53.5 | 0.16, 0.17 | 20.4, 21.5 | 0.10, 0.11 |

      (1) *既定の設定では、MH-RM のほうが速く、SOMALA のほうが正確。* SOMALA の時間は MH-RM の 1.2〜1.7 倍（$n=200$ では
      最大 2.7 倍）。規則が 550 エポックより前に止まれないため。そのときの誤差は 0.05〜0.14 で、MH-RM は 0.13〜0.24。
      (2) *同じ誤差 0.25 までなら SOMALA のほうが速い。* $D\le4$ で 2〜3 倍、$D=8$ で約 3 倍。理由は 2 つ。線形因子モデルからの初期値（MH-RM の
      初期値から始めると、$D=8$ の比は 1.1〜1.8）と、MH-RM の固定長の段階。MH-RM の誤差が 0.25 を下回るのは、多くは段階 II が
      終わって平均をとるとき（250 サイクル目）である。段階を短くした MH-RM は測っていないので、それについては何も言えない。
      (3) *同じくらい長く回せば誤差は同程度*（0.05〜0.15）で、行き着く精度に差はない。(4) *MALA にしても MH-RM は速くならない。*
      1 サイクルの時間は同じか、最大で 4 分の 1 ほど長い。停止時の誤差は $D\ge4$ のほとんどの推定で小さい（0.08〜0.20 に対し
      0.13〜0.24）。高次元ほど MALA が有利という論文の主張は、1 サイクル 5 歩のランダムウォークが相手では、$D=8$ までは
      再現しない。(5) *200 人のミニバッチに利点はない*（$N=16000$ まで）。1 エポックは、$D\le4$、$N\ge4000$ では全受検者より遅く、
      $D=8$ では 2 割ほど速い。誤差は同程度で、悪くはならない。使いどころは項目 10 の最初の点の規模（$N=30000$、30 因子）。
      (6) MH-RM が止まるサイクルは $N$ とともに減り（$D=4$ で 321〜371、292〜295、268〜273）、標準誤差を単位とした誤差は
      減らない。`tol` が変化の絶対値なので、大きな標本ほど相対的に早く止まる。

      測定の前に無駄を 1 つ除いた。MH-RM は情報行列の擬似逆行列を毎サイクル計算し、行列が特異なときだけ使っていた（1 サイクル
      170〜280 ms で、$D\le4$ では残り全部より長い）。いまは必要なときだけ計算し、反復値はビット単位で同じ。1,035 パラメータ（30 因子）では
      1 サイクル約 1.4 秒の節約になるので、項目 5 の 2053 秒と 2092 秒は約 370 秒短くなるはずである。$D=8$ では、どちらの
      アルゴリズムも、1 反復の大半が潜在分布の 2 階微分（全受検者についての自動微分）である。十分統計量を使えば $N$ に依存しなく
      なる（未実施）。測っていないもの: GRM などほかのモデル、9 因子以上、GPU、ほかのバッチの大きさ、条件ごとに 2 つ以上のデータ。
    - *ファセット A5 の最大の負荷量 2 つ（#325、2026-12-22 に確認）。* 著者の IPIP-NEO-300 のデータで、ここの 30 因子の推定は
      項目 i174 と i204 が 6.2 と 7.5、論文の表 6 は 6.10 と 6.92。ほかは一致する。差は、登りきっていないことによる。
      (a) ライブラリの初期値からの 2,000 エポックの推定 2 本で、i204 の平均は 251〜500 エポックで 7.0、751〜1,000 エポックで
      7.4、最後は 7.5 で、まだ上がっている。論文の値はその途中で通る。(b) ほかのパラメータを 30 因子の推定値に
      固定したときの、2 つの負荷量の周辺対数尤度のスコアを、Fisher の恒等式により全受検者の 60 回の掃引から求めると
      （`validation/simulation/somala_a5/`）、ここの 6.26 と 7.50 では $-2.0$（モンテカルロ SE 2.4）と 1.4（1.3）、論文の
      6.10 と 6.92 では 4.3（1.9）と 12.9（2.1）。論文の値では、i204 とともに尤度がまだ上がる。(c) A5 の 10 項目だけに
      1 因子の BA-EM を当てはめると 6.44（SE 0.20）と 8.54（0.41）で、節点 61 と 121 で同じ。残りの 8 つの負荷量は
      0.61〜1.52。別のファセットを相関する因子として加えると（2 つで試した。相関 $-0.08$ と 0.55）、i204 は 8.6 と 9.2。
      (d) 30 因子の周辺尤度の最大点（項目 7）では 6.4（標準誤差 0.15）と 7.8（0.24）で、ここの推定も登りきっていなかった。
      この 2 項目が因子をほぼ決めていて（受検者の 90% が同じ回答）、尤度はそこで平坦なので、
      決まった数のエポックを回して最後の反復を書き出す推定（項目 14）は手前で止まりうる。ここでは何も変えない。
      **確かめていないこと:** 著者のプログラムがこのデータでどう動くか。印刷された表のほかの推定値も、Julia の環境も
      手に入らなかったので、論文の推定が手前で止まったというのは (a) と (b) からの推論。
    - *2026-12-23 に決定: MH-RM の停止規則の既定を相対的な規則にする*（§42.3）。$N$ と減衰するゲインに依存する mirt の規則は
      `stopping="absolute"` として残す。
    - `n_steps` と、`MHRM(sampler="mala")` の `n_mh_steps` の既定（ランダムウォークは 5。MALA は 1 歩のコストが
      約 2 倍。V74a では 2 歩でも 5 歩と同程度の精度）。`batch_size` に既定の整数は置かない。
    - $\mathbf c$ が正にならないパラメタ（最適値から遠い分散・相関）での下限 $10^{-2}$ の妥当性。
11. **BA-EM にミニバッチを入れない（決定、2026-12-14）。** BA-EM で $N$ に比例するのは E ステップだけで、
    ボトルネックは節点数である。確率的なミニバッチ EM は尤度の単調増加、厳密な収束判定、SQUAREM / Anderson 加速、
    Oakes の SE、mirt との桁の多い照合を失う。SOMALA では推定値にもともとモンテカルロ誤差があるので、同じ交換が
    得になる。
12. **作業順。** (1) MALA のカーネルと (a)、(2) `MHRM(sampler="mala")` と (b)、(3) エポックのカーネルと (f)、
    (4) 推定のループと (c)、(5) Louis の SE と結果、(6) (d)、(e)、(g)。
13. **結果の対数尤度（決定、2026-12-14）。** §42.5 の求積上の評価は、因子数と受検者数が大きいと推定そのものより
    ずっと重い。IPIP-NEO-300（30 因子、30,000 人。上限を外した実験）では最適化が 320 秒で終わったあと、適応型
    QMC の評価が 10 分待っても終わらなかった（受検者ごとの Newton 法に加えて、ノード $N\times Q\times D$ が
    2048 点で約 15 GB になる）。そこで設定 `loglik`（`MHRM` と `SOMALA` の両方）で選ぶ。
    - `None`: 評価しない。`loglik`・`aic`・`bic` は NaN、`summary()` は「not evaluated」、`compare_fits()` は
      `SpecificationError`。結果の求積は解決して持つので、採点などは動く。**`SOMALA` の既定**（大きな問題が
      対象なので）。
    - `"quadrature"`: §42.5 のまま。**`MHRM` の既定**（mirt と同じく対数尤度を報告する。V74 の照合はこの値）。
    - `"importance"`: 重点サンプリング（`n_loglik_points` 点、既定 1000）。受検者 $i$ の提案分布は
      $q_i=N(\mathbf m_i,s^2\mathbf S_i)$。$\mathbf m_i$ は推定値に固定した連鎖をさらに 100 サイクル回した平均、
      $\mathbf S_i=[-\nabla^2_{\boldsymbol\theta}\ell_i(\mathbf m_i)]^{-1}$ はそこでの Laplace の共分散（$D$ 方向の
      ヘッセ行列ベクトル積。正定値でなければ潜在分布の共分散）、$s=1.1$。受検者ごとに独立な $Q$ 個の抽出の重み
      $w_{iq}=\exp\ell_i(\boldsymbol\theta_{iq})/q_i(\boldsymbol\theta_{iq})$ から
      $$\log\hat L=\sum_i\Big[\log\bar w_i+\frac{\widehat{cv}_i^2}{2Q}\Big],\qquad
      \widehat{se}^2=\sum_i\frac{\widehat{cv}_i^2}{Q},\qquad
      \widehat{cv}_i^2=\frac{\overline{w_i^2}}{\bar w_i^2}-1 .$$
      $\bar w_i$ は提案分布によらず $L_i$ の不偏推定量（Geweke, 1989）で、第 2 項は対数の 1 次の偏り
      $-cv_i^2/(2Q)$ を消す（受検者の数だけ足すので、補正しないと $N/Q$ に比例して下に偏る）。連鎖は提案分布の
      位置を決めるだけなので、そのモンテカルロ誤差は効率を変えても目標は変えない。点は 1 つずつ全受検者で評価する
      ので、メモリは $N\times D$ で済む。$\widehat{se}>1$ なら有効標本サイズの最小値（$Q/(1+\widehat{cv}_i^2)$、
      Kong, 1992）とともに `FlexpyirtWarning` を出す。
    - **はじめの案との違い:** 提案分布の共分散は連鎖の標本共分散ではなく Laplace の共分散にした。30 次元の
      共分散を 100 個の自己相関のある標本から推定すると小さい固有値が過小になり、重みの裾が重くなる。平均は
      連鎖から取るので、受検者ごとの Newton 法は要らない。
    - **測定（2026-12-14）:** 2 因子（$N=2000$、直積格子の BA-EM との差、$Q=1000$）: 2PL で $-0.55$〜$+0.07$
      （$\widehat{se}$ 0.37）、GRM で $-0.55$〜$-0.01$（0.32）、有効標本サイズの最小値 545〜801。30 因子
      （IPIP-NEO-300 の 3,000 人、$Q=1000$）: $\widehat{se}$ 2.7、有効標本サイズの最小値 75、連鎖を含めて約 13 秒
      （8 コア）。$s$ は 1.0・1.05・1.1・1.2 で $\widehat{se}$ が 2.6・2.4・2.7・4.4、有効標本サイズの最小値が
      10・30・75・32。連鎖を 400 サイクルにすると $\widehat{se}$ は 1.9。30 次元での正しさを確かめる参照値は
      ない（求積が動かない）ので、30 因子の数値は精度ではなく推定量自身の報告する誤差である。
    - 遅延評価（結果に最初に触れたときに計算）は採らない。`FitResult` は凍結されたデータクラスでデータを持たず、
      `"importance"` には連鎖が要る。単純構造の項目だけ内積を省く最適化も入れない（オーナーの決定）。
14. **論文のコードとの比較（2026-12-14 に OSF の `DSOMALA_CONFM2PL.jl` と `real data analysis.jl` を読んだ）。**
    勾配やゲインを定義する `M2PL_functions.jl` は OSF にない。
    - *勾配のスケール。* 共分散の更新はバッチの平均 $n^{-1}\sum_{i\in S}\boldsymbol\theta_i\boldsymbol\theta_i^\top$ を
      使うので、擬似コードの $N/n$ 倍は入っていないと読める（項目側は未確認）。項目 4 の「平均」と同じ向き。
    - *前処理とゲイン。* 前処理なし、相関だけステップを 0.1 倍、エポック内の全バッチで $\gamma_t$ をそのまま使う。
      30,000 人・$n=1000$ で 1 エポック 30 回、調整 500 + 推定 1000 エポックで 45,000 回の更新。受検者が少ないと
      更新回数が足りない（項目 4 の測定）ので、ここでは採らない。
    - *バッチ。* 更新ごとに全受検者から $n$ 人を引き直す（1 エポックに一度も選ばれない受検者が約 $e^{-1}$）。
      雑音がマルチンゲール差分になり、Robbins–Monro 型の理論にそのまま乗る。ここでは置換を分割する（項目 5。
      全員が毎エポック 1 歩進む。収束は random reshuffling の結果による）。`batch_sampling` で選べる（項目 5）。
    - *$h$。* 4 つの候補から選んで固定（項目 3）。
    - *初期値。* $\boldsymbol\theta_i$ は因子ごとの和得点の標準化、負荷量 1、切片 0、相関は $\boldsymbol\theta$ の相関。
      ここでは $\boldsymbol\theta_i=\mathbf 0$ からライブラリの初期値のもとで 50 歩。2026-12-22 からは
      線形因子モデルのもとでの抽出値と、それに当てはめたパラメータ（項目 7）。
    - *収束。* 窓 50、差 0.05 以下が 10 回連続（ここも 2026-12-14 から 2026-12-22 まで 10 回、いまは `stopping="absolute"`。平均は
      500 エポック。項目 7）。
      ただし OSF の実データのスクリプトは判定を使わず 1500 エポックを固定で回して最後の反復を書き出しており、
      引数名も関数の定義と合わない（論文の本文と同じ版ではなさそう）。
    - *対数尤度。* 直近 50 個の標本に当てはめた正規分布を提案分布とする自己正規化の重点サンプリング、20,000 点
      （項目 13 との違いは提案分布の共分散と偏りの補正）。
15. **ブートストラップとプロファイル区間（2026-12-23、V97 (g)）。** §42.9 と同じ形で、コードも共用する
    （`bootstrap._stochastic_bootstrap` と、`profile_ci()` の BA-EM でプロファイルする分岐）。
    - **`bootstrap()`** は各反復を、推定結果の `SOMALA` の設定、反復ごとのキー、SE なしで `fit_somala` により推定し直す。
      初期値はほかの推定法と同じく推定値で、項目 7 の線形因子モデルではない（`data_start=False`）。
    - **初期値の影響は反復に残るか。** SOMALA は平均の中の動きで止まるので、早く止まりすぎた反復は元の推定値と
      その反復の最大点の間にあり、ブートストラップ SE が小さくなりすぎる。`validation/simulation/somala_bootstrap.py` は、
      同じ行の最大点に対する反復の推定値の傾き（初期値を忘れていれば 1）でこれを測る。2 因子（V93 のデータ、$N=1000$、
      200 反復、最大点は BA-EM。範囲は 21 個のパラメタにわたるもの）:

      | | 全受検者 | `batch_size=200` |
      |---|---|---|
      | 収束 | 200 / 200 | 200 / 200 |
      | BA-EM との差の RMS（ブートストラップ SE 単位、最大） | 0.12 | 0.13 |
      | ブートストラップ SE / BA-EM のブートストラップ SE | 0.984〜1.008 | 0.974〜1.004 |
      | BA-EM に対する傾き | 0.980〜1.006 | 0.967〜1.002 |

      8 因子（48 項目、相関 0.5、$N=1000$、16 反復ですべて収束）。BA-EM では最大点を求められないので、同じ行を、データから
      始めて 1000 エポックの後の 2000 エポックを平均した SOMALA の推定と比べる（パラメタの種類ごとにまとめた値）:

      | | 傾き | 切片 | 相関 |
      |---|---|---|---|
      | 差の RMS（ブートストラップ SE 単位） | 0.13 | 0.24 | 0.16 |
      | ブートストラップ SE / 長い推定の SE | 0.992 | 0.972 | 0.986 |
      | 長い推定に対する傾き | 0.982 | 0.946 | 0.971 |

      初期値はほぼ忘れられている。SE は 1〜3% 小さく、その一部は長い推定の雑音による。200 反復のモンテカルロ誤差は 5%
      なので、推定結果の設定をそのまま使う。動きがもっと遅い 8 因子より多い場合（項目 7）は測っていない。1 反復の時間は
      2 因子、2 コアで 2.4 秒（全受検者）と 3.1 秒（`batch_size=200`）。
    - **`profile_ci()`** は §42.9 と同じく、結果の求積上の BA-EM の推定結果の区間。6 因子以上では既定の求積が適応型なので
      `SpecificationError`。固定した節点で推定した結果（`fit(..., quadrature=Quadrature.qmc(...))`）ならプロファイルできる。

## 47. ロバストな特性曲線リンキング（`link(..., loss=)`）

1. **範囲（決定、2026-12-15）。** Jewsbury, Nydick, Liao & Chen（2026, arXiv:2609.13590）は、時期ごとに別々に較正した
   項目バンクを 3 つの部品でまとめる。(a) ロバストな損失の Haebara 型リンキング（少数の共通項目がドリフトしても
   リンクが動かない）。(b) そのリンキングを事後分布のドローごとに行う。(c) 項目の事後分布の正規近似を掛け合わせ、
   事前分布を 1 回だけ数える。ここで設計するのは (a) だけで、今の `link()` の選択肢にする。理由: 単独で役に立つ
   （He, Cui & Osterlind, 2015; Robitzsch, 2020）。微分可能なリンキングのカーネルにそのまま乗る。R と照合できる。
   (b) と (c) は事後分布のドローが要り（出せるのは `flexpyirt.experimental` だけ）、参照実装もない（論文はコードを
   公開しておらず、損失の尺度、節点の重み、ハイパー事前分布の値を書いていない）。これらは未決（項目 10）。
2. **基準。** リンク $\theta^*=A\theta+B$ と、§16.5 のカテゴリ曲線の差
   $d_{jkq}(A,B)=P^{\mathrm{tgt}}_{jk}(\theta_q)-P^{\mathrm{src}}_{jk}\big((\theta_q-B)/A\big)$ について

   $$H_\rho(A,B)=\sum_{q}w_q\sum_{j\in\mathcal C}\sum_{k=0}^{K_j-1}\rho\big(d_{jkq}(A,B)\big)$$

   とする。`symmetric=True` は同じ $\rho$ で逆方向を足す。損失は 3 つ:
   - `"squared"`（既定）: $\rho(d)=d^2$。今の Haebara 基準そのもの。
   - `"power"`: $\rho(d)=(d^2+\varepsilon)^{p/2}$、$0<p\le2$、$\varepsilon>0$。$|d|^p$ を滑らかにした形で、sirt の
     `linking.haebara` と同じ（$p=1$ は He et al., 2015 の最小絶対値法、$p<1$ は Robitzsch, 2020）。
   - `"pseudo_huber"`: $\rho(d)=2\delta^2\big(\sqrt{1+(d/\delta)^2}-1\big)$（Huber, 1964 の損失を滑らかにした形。
     Charbonnier et al., 1997）。Jewsbury et al. の損失。係数 2 により $\delta\to\infty$ で $\rho(d)\to d^2$、
     $|d|\gg\delta$ で $\rho(d)\approx2\delta|d|$ となるので、`"squared"` はその極限であり、別の尺度ではない。

   どちらのロバストな損失も $d$ について 2 回連続微分可能なので、ニュートン法と §35 のデルタ法がそのまま使える
   （項目 5、6）。2 つは同じ族である:
   $\rho_{\mathrm{PH}}(d;\delta)=2\delta\,\rho_{\mathrm{power}}(d;p=1,\varepsilon=\delta^2)-2\delta^2$。
   したがって $\delta$ の `"pseudo_huber"` は、$p=1$、$\varepsilon=\delta^2$ の `"power"` と同じリンクと同じ標準誤差を
   与える（実装中に判明。テストで確かめている）。`"pseudo_huber"` を残すのは、論文の損失であり、尺度を確率の差として
   読めるから。
3. **損失はカテゴリ曲線に、項目ごとに掛ける。** $\rho$ は各項目のカテゴリ曲線の差に節点ごとに掛ける。Kim & Lee（2006）の
   二乗の Haebara 基準がすでにこの単位で足しているのと同じ。Jewsbury et al. は項目の期待得点の差に $\rho$ を掛ける。
   2 値項目では両者は係数 2 を除いて同じ基準（2 つのカテゴリの $|d|$ が等しい。sirt の値も flexpyirt の半分）。
   多値項目では異なり、期待得点の形は加えない（項目 10）。
4. **Haebara だけ。** ロバストな損失が守るのは「和の中の外れた項」である。Haebara では項が項目なので、ドリフトした
   共通項目の重みが下がる。Stocking–Lord では損失の前に項目をテスト特性曲線に足し込むので、ロバストな損失が下げるのは
   項目ではなく $\theta$ の領域の重みになる。`method="stocking_lord"`（既定の方法）で `loss != "squared"` を指定すると、
   `method="haebara"` を示す `SpecificationError` を出す。
5. **解法: 二乗の解からの継続法。** $p\le1$ で $\varepsilon$ が小さいと基準は $d=0$ の近くで曲率が鋭く、$p<1$ では $d$ に
   ついて凸でない。段数を固定して解く（jit した `solve_linking` を Python のループで回す。損失のパラメータはトレースされるので、
   コンパイルは 1 回）。まず既存の mean–mean の
   初期値から `"squared"` を解き、次にロバストな損失を、平滑化を緩めたところから指定値まで等比で締めながら解く。
   各段は前の段の解から始める（`"power"` は $\varepsilon_s$ を $\max(\varepsilon,10^{-1})$ から $\varepsilon$ へ、
   `"pseudo_huber"` は $\delta_s$ を $\max(\delta,1)$ から $\delta$ へ。5 段）。`converged`・`n_iter`・`grad_norm` は
   最後の段のもの。$p<1$ の結果は二乗の解から到達した局所最小であり、docstring にそう書く。
6. **標準誤差。** $(\hat A,\hat B)$ は 2 回微分可能な基準の停留点のままなので、§16.5 のヤコビアン
   $-H_{cc}^{-1}H_{c\eta}$ と、それを使うもの（`vcov`、`LinkResult.inverse()`、`link_chain()`、
   `irt_equate(..., se=True)`、`scale_table(..., link=, se=True)`）に新しい式は要らない。カーネルが損失を同じ自動微分に
   渡すだけである。これは**平滑化した**推定量の標準誤差である。$p\le1$ で $\varepsilon\to0$ とすると、推定量は項目
   パラメータについて微分できないものに近づき、デルタ法はその推定量を表さなくなる。**決定（2026-12-15）: 下限は
   設けない。** 項目 8 (d) の検査（2PL、共通項目 20 個、項目パラメータの SD 0.03）で、計算し直したリンク 2,000 個の
   SD とデルタ法の SE の比（$A$、$B$）は、$\varepsilon=10^{-2}$: 0.97、1.00、$10^{-3}$: 0.96、0.99、$10^{-4}$:
   0.92、0.95、$10^{-5}$: 0.77、0.89、$10^{-6}$: 0.62、0.73（$p=1$。$\delta=\sqrt\varepsilon$ でも同じ）。
   平滑化が 0 に近づくとデルタ法は広がりを過大に見積もるが、どこで崩れるかは項目パラメータの誤差の大きさによる。
   それは `link()` が決めるものではないので、固定の下限は恣意的になる。docstring にこの数値を書き、
   $\varepsilon=10^{-4}$（$\delta=0.01$）より小さいときはブートストラップを勧める。
7. **API。** `link(..., loss="squared", power=1.0, smoothing=1e-3, huber_scale=0.03)`。
   - `loss: Literal["squared", "power", "pseudo_huber"]`。
   - `power` は $p$（sirt の `pow`）、`smoothing` は $\varepsilon$（sirt の `eps`。確率の差の 2 乗の単位なので、
     $\sqrt\varepsilon\approx0.03$ より小さい差はほぼ二乗で扱われる）、`huber_scale` は $\delta$（確率の差）。
     それぞれ自分の損失だけが読む。別の損失で既定値以外を渡すと `SpecificationError`。
   - `LinkResult` に `loss` と `loss_parameters`（dict）を加え、`summary()` に出す。`LinkResult` は JSON に保存
     しないので、スキーマのバージョンは変わらない。
   - 対象は、`link()` がすでに扱うすべての項目の族と `transformation`。因子は 1 つでも複数でもよい（$D>1$ は項目 8 (f)
     から）。`link_multiple()` には、設計するまで `loss` の引数を設けない（項目 10）。`screen_common_items()` は同じ引数を
     受け取り、`link()` に渡す（項目 8 (g)）。`link_chain()` は、方法と同じく最初のリンクの損失を報告する。
   - 既定値: $p=1$ は He et al. の最小絶対値法、$\varepsilon=10^{-3}$ は sirt の既定値。$\delta$ の既定値を示す
     文献はない（論文は値を書いていない）。**決定（2026-12-15）: $\delta=0.03\approx\sqrt{10^{-3}}$**。2 つの既定値が
     ほぼ同じリンクを与える（項目 2）。項目 8 (e) のシミュレーションで、$\delta=0.1$（$\varepsilon=10^{-2}$ と同じ）は、
     共通項目の 10〜20% のドリフトが二乗のリンクに持ち込む誤差の半分ほどしか除けなかった。$\varepsilon=10^{-3}$ は
     大部分を除き、ドリフトがないときにも損をしなかった。
8. **検証（V98）。**
   - (a) *退化。* `loss="power", power=2` と `loss="pseudo_huber", huber_scale=1e3` は `loss="squared"` の定数を
     返す（$10^{-8}$ まで）。固定した $(A,B)$ での基準の値は、項目 2 を NumPy で計算した値に等しい。
   - (b) *R で作る参照値。* `validation/r/v98_robust_haebara.R` が項目 2 の基準を式から書き、`nlminb` で最小化する。
     2PL、共通項目 20 個のうち 3 個がドリフト、$p\in\{1,0.5\}$、$\varepsilon\in\{10^{-3},10^{-4}\}$、
     $\delta\in\{0.05,0.1\}$、`symmetric` あり・なし。3PL と段階反応の項目でも同じ。比べるのは、参照側の定数での
     基準の値（相対 $10^{-12}$ まで。どちらの最適化にもよらない）、定数（$10^{-8}$ まで）、最小化した基準の値（相対
     $10^{-10}$ まで）。**結果:** 42 個のリンク（3 モデル × 7 損失 × 2 方向）すべてで、定数は $4\times10^{-11}$、
     基準の値は相対 $6\times10^{-15}$ まで一致した。$p=0.5$ も含むので、継続法と、二乗の解から始めた R の最適化は
     同じ最小に着く。
   - (c) *sirt。* `sirt::linking.haebara` は、共通の項目パラメータを各研究の平均・SD と同時に推定する。対のリンキング
     とは別の推定量である。ソース側の研究に重み $W$ を掛けると、共通パラメータはソースのものに近づき、基準は
     $A=1/\sigma$、$B=-\mu/\sigma$ で flexpyirt のものに近づく。試作のデータ（2PL、共通項目 20 個、うち 3 個が
     ドリフト）と sirt 4.2.133 で試した結果: $W=10^4$ で定数の差は $5\times10^{-6}$（$p=2$）、$9\times10^{-6}$
     （$p=1$、$\varepsilon=10^{-3}$）、$8\times10^{-6}$（$p=1$、$\varepsilon=10^{-4}$）、$4\times10^{-5}$
     （$p=0.5$）。$W=10^6$ では $p<2$ のとき sirt の最適化が初期値の近くで止まる。したがって sirt は方向と
     パラメータ化を $10^{-4}$ で確かめる検査で、精密な照合は (b)。sirt に pseudo-Huber の損失はない。**結果**（(b) の 2PL のデータ）: L2 と
     $p\in\{1,0.5\}$ で $6\times10^{-6}$〜$3\times10^{-5}$。
   - (d) *標準誤差。* ヤコビアンをソルバーの中心差分と比べる。`vcov` を、$N(\hat\eta,\hat V)$ から引いた項目
     パラメータ 2,000 組でリンクを計算し直したときの共分散と比べる。$\varepsilon$ と $\delta$ の格子の上で行う。
     **結果:** ヤコビアンはどの損失でも相対 $10^{-8}$ まで一致。SE は項目 6 のとおり。テストには比が 6% 以内の損失
     （$\varepsilon\ge10^{-3}$、$\delta\ge0.03$）を残す。
   - (e) *照合以外。* 共通項目の 0%・10%・20% がドリフトするときの $(A,B)$ の偏りと RMSE を、`"squared"`、および
     `screen_common_items()` のあとの `"squared"` と比べる。**結果**（反復 400 回、2PL の共通項目 20 個、$A=1.2$、$B=0.4$、
     両フォームの項目パラメータに SD 0.05 または 0.15 の雑音、ドリフトする項目の困難度を $\pm U(0.5,1)$ ずらす。
     $A$ / $B$ の RMSE）:

     | 雑音、ドリフト | 二乗 | $p=1$、$\varepsilon=10^{-2}$ | $p=1$、$\varepsilon=10^{-3}$ | $p=1$、$\varepsilon=10^{-4}$ | $p=0.5$、$\varepsilon=10^{-3}$ |
     |---|---|---|---|---|---|
     | 0.05、0% | .019 / .021 | .019 / .021 | .019 / .021 | .020 / .022 | .019 / .021 |
     | 0.05、10% | .056 / .069 | .031 / .039 | .022 / .027 | .021 / .025 | .020 / .024 |
     | 0.05、20% | .089 / .099 | .050 / .058 | .031 / .036 | .026 / .031 | .024 / .028 |
     | 0.15、0% | .056 / .059 | .054 / .059 | .055 / .063 | .057 / .067 | .058 / .069 |
     | 0.15、10% | .076 / .096 | .064 / .080 | .063 / .077 | .065 / .077 | .066 / .077 |
     | 0.15、20% | .108 / .116 | .084 / .093 | .077 / .088 | .078 / .088 | .075 / .087 |

     テストでは、雑音 0.05、20 個中 4 個がドリフトする条件を反復 200 回で行い、$p=1$、$\varepsilon=10^{-3}$ の RMSE が
     二乗の 0.6 倍より小さいことを求める。

     **スクリーニングとの比較（2026-12-24、** `validation/simulation/robust_linking/drift.py` → `drift.json`**）。** 同じ設計で、
     20 個の共通項目の 0〜40% を $U(0.5,1)$（「小」は $U(0.2,0.5)$）だけ、符号を無作為に（「両方向」）、またはすべて難しくなる
     向きに（「一方向」）ずらす。反復 400 回。「推定」は両フォームを 1,000 人ずつで発生させ `fit()` で較正したもの（反復 200 回）。
     スクリーニングは `screen_common_items(method="haebara")` を各統計量の既定のしきい値で使い、残った項目で二乗のリンクを求める。
     「正解既知」は、ドリフトしていない項目だけの二乗のリンク。リンクは同じ規則を配列で書いたもので計算し、各条件の 2 反復で
     `link()`・`screen_common_items()` と比べた（定数は $2\times10^{-9}$ まで、残る項目は同じ）。$A$ / $B$ の RMSE:

     | 雑音、ドリフト | 二乗 | $\delta=0.03$ | $\delta=0.01$ | $p=0.5$ | robust z | displacement | RMSD | 正解既知 |
     |---|---|---|---|---|---|---|---|---|
     | 0.05、0% | .016 / .020 | .016 / .020 | .017 / .020 | .016 / .020 | .022 / .025 | .016 / .020 | .016 / .020 | .016 / .020 |
     | 0.05、10%、両方向 | .057 / .071 | .020 / .026 | .019 / .024 | .018 / .023 | .022 / .026 | .017 / .022 | .019 / .024 | .017 / .022 |
     | 0.05、20%、両方向 | .087 / .100 | .028 / .033 | .024 / .028 | .021 / .026 | .022 / .027 | .018 / .023 | .024 / .028 | .018 / .023 |
     | 0.05、30%、両方向 | .121 / .118 | .041 / .043 | .032 / .035 | .027 / .031 | .034 / .047 | .020 / .025 | .031 / .035 | .020 / .025 |
     | 0.05、40%、両方向 | .147 / .142 | .060 / .061 | .044 / .046 | .034 / .038 | .089 / .105 | .024 / .039 | .039 / .046 | .021 / .027 |
     | 0.05、10%、一方向 | .055 / .101 | .021 / .035 | .020 / .030 | .018 / .027 | .023 / .028 | .017 / .022 | .019 / .026 | .017 / .022 |
     | 0.05、20%、一方向 | .085 / .191 | .031 / .063 | .026 / .048 | .022 / .039 | .022 / .029 | .018 / .023 | .024 / .032 | .018 / .023 |
     | 0.05、30%、一方向 | .104 / .276 | .051 / .107 | .037 / .077 | .029 / .059 | .087 / .176 | .020 / .025 | .030 / .045 | .020 / .025 |
     | 0.05、40%、一方向 | .114 / .363 | .103 / .203 | .074 / .141 | .044 / .093 | .119 / .321 | .046 / .130 | .043 / .096 | .021 / .027 |
     | 0.05、20%、両方向、小 | .038 / .053 | .022 / .032 | .021 / .028 | .021 / .028 | .022 / .027 | .023 / .033 | .031 / .046 | .018 / .023 |
     | 0.05、20%、一方向、小 | .039 / .096 | .026 / .058 | .024 / .047 | .023 / .046 | .024 / .032 | .025 / .042 | .034 / .077 | .018 / .023 |
     | 0.15、0% | .049 / .061 | .051 / .061 | .054 / .064 | .055 / .066 | .065 / .075 | .065 / .097 | .051 / .070 | .049 / .061 |
     | 0.15、10%、両方向 | .076 / .090 | .060 / .073 | .062 / .074 | .061 / .076 | .065 / .080 | .071 / .112 | .057 / .081 | .052 / .066 |
     | 0.15、20%、両方向 | .104 / .112 | .072 / .082 | .072 / .082 | .070 / .082 | .072 / .088 | .079 / .118 | .064 / .088 | .055 / .071 |
     | 0.15、30%、両方向 | .136 / .130 | .094 / .098 | .091 / .098 | .085 / .095 | .096 / .112 | .088 / .135 | .073 / .107 | .060 / .076 |
     | 0.15、40%、両方向 | .161 / .152 | .119 / .122 | .114 / .121 | .105 / .119 | .134 / .156 | .103 / .182 | .086 / .143 | .064 / .083 |
     | 0.15、10%、一方向 | .075 / .119 | .060 / .088 | .062 / .089 | .062 / .086 | .070 / .088 | .071 / .108 | .056 / .082 | .052 / .066 |
     | 0.15、20%、一方向 | .101 / .204 | .077 / .136 | .077 / .131 | .074 / .117 | .077 / .106 | .079 / .119 | .064 / .095 | .055 / .071 |
     | 0.15、30%、一方向 | .117 / .286 | .100 / .204 | .098 / .195 | .093 / .170 | .107 / .201 | .090 / .150 | .076 / .131 | .060 / .076 |
     | 0.15、40%、一方向 | .127 / .371 | .132 / .304 | .132 / .292 | .129 / .266 | .128 / .334 | .115 / .280 | .095 / .238 | .064 / .083 |
     | 0.15、20%、両方向、小 | .061 / .076 | .058 / .072 | .060 / .074 | .062 / .076 | .069 / .087 | .076 / .126 | .058 / .089 | .055 / .071 |
     | 0.15、20%、一方向、小 | .063 / .116 | .060 / .107 | .062 / .107 | .064 / .106 | .070 / .110 | .080 / .135 | .060 / .110 | .055 / .071 |
     | 推定、0% | .057 / .056 | .058 / .057 | .059 / .058 | .058 / .057 | .062 / .059 | .058 / .058 | .057 / .056 | .057 / .056 |
     | 推定、20%、両方向 | .095 / .114 | .065 / .067 | .066 / .065 | .065 / .062 | .067 / .061 | .065 / .060 | .062 / .062 | .062 / .058 |
     | 推定、40%、両方向 | .146 / .145 | .092 / .085 | .085 / .077 | .079 / .070 | .117 / .119 | .069 / .061 | .073 / .069 | .066 / .060 |
     | 推定、20%、一方向 | .092 / .200 | .066 / .089 | .066 / .080 | .065 / .071 | .068 / .066 | .066 / .060 | .062 / .060 | .062 / .058 |
     | 推定、40%、一方向 | .119 / .367 | .114 / .224 | .102 / .180 | .084 / .129 | .134 / .335 | .081 / .100 | .074 / .091 | .066 / .060 |

     - *ドリフトなし。* $\delta=0.03$ の損は RMSE の 2% 以下。robust z の損のほうが大きい（雑音 0.05 の $A$ で 0.016 に対し
       0.022）。しきい値が項目自身のばらつきに対する相対値なので、精度によらず健全な項目の約 24% を外すためである。displacement と
       RMSD は、パラメータが精密なら損をしないが、雑音 0.15 では displacement が健全な項目の 19% を外し、誤差は $\delta=0.03$ の
       1.5 倍になる。
     - *大きなドリフトで、パラメータが精密なとき*（雑音 0.05 と「推定」）。displacement によるスクリーニングが最もよく、30% までは
       正解既知と等しい（一方向 40% では RMSD のほうがよい）。項目を取り除くからで、ロバストな損失では各項目が有限の力で引き続ける。ロバストな損失に残る偏りは割合と
       ともに増え、一方向のとき最も大きい（30%、$\delta=0.03$ で $B$ が 0.10 ずれる。二乗では 0.27）。
     - *robust z は、* 多くの項目が一方向に動くと*破綻する*。中央値と IQR が動かされ、外れるのは 30% で半分、40% で 4 分の 1 だけに
       なり、40% ではリンクが二乗とほとんど変わらない。パラメータが精密なら、そこでは $\delta=0.03$ のほうがよい。
     - *小さなドリフト*（0.2〜0.5、共通項目の 20%）。パラメータが精密なら robust z が項目を見つけ、最もよい。displacement は約 30%、
       RMSD は 80% 以上を残す（RMSD は $\delta=0.03$ より悪い）。雑音 0.15 では、どのスクリーニングも確実には見つけられず、どれも
       $\delta=0.03$ より良くはない（$\delta=0.03$ も二乗より 5〜8% よいだけ）。
     - *パラメータが粗く*（雑音 0.15）*、ドリフトが大きいとき。* 両方向なら $\delta=0.03$ は robust z・displacement と同等以上で、RMSD との
       差は 5% 以内。一方向なら RMSD のスクリーニングが最もよい（誤差が 7〜33% 小さい）。
     - したがって、どちらかで置き換えられるものではない。大きなドリフトが予想され、項目がよく推定されているならスクリーニング（多くの
       項目が同じ向きに動きうるなら robust z ではなく displacement か RMSD）。ドリフトに比べて推定の雑音が大きいとき、しきい値の
       根拠を示せないときはロバストな損失。どの条件でもよい統計量はなかった。$\delta=0.03$ が二乗より 2% を超えて悪い条件はなかった。
     - *既定値 $\delta=0.03$。* $\delta=0.01$ は、雑音 0.05 でドリフトがある条件すべて（6〜30%）と「推定」（1〜17%）で、$A$ と $B$ を合わせた
       誤差が小さく、雑音 0.15 ではほとんど変わらない（$-4$〜$+3$%）。ドリフトがないときは 2〜5% 悪い。$p=0.5$ の改善はもっと大きく
       （最大 55%）、ドリフトがないときの損は最大 8%。小さい $\delta$ の欠点は、$\delta=0.01$ でデルタ法の SE がばらつきを 5〜8% 過大に
       見積もること（項目 6）。定数そのものについては、結果は $\delta=0.01$ を支持する。既定値は変えておらず、変えるかどうかは
       オーナーが決める（項目 10）。
   - (f) *複数因子。* $\theta^*=\mathbf A\theta+\beta$（§19）のとき、基準は項目 2 で
     $d_{jkq}(\mathbf A,\beta)=P^{\mathrm{tgt}}_{jk}(\theta_q)-P^{\mathrm{src}}_{jk}\big(\mathbf A^{-1}(\theta_q-\beta)\big)$
     とし、積の格子で足したもの。損失、項目 5 の継続法、§35.16 の陰関数によるヤコビアンは変わらない。参照実装が
     ないので、次で確かめる。(i) 応答関数から NumPy で計算し直した基準の値（2PL・3PL・4PL・段階反応・GPCM・名義の
     項目、$D=2,3$、3 種類の変換、`symmetric` あり・なし）と相対 $10^{-12}$ まで。(ii) その計算を SciPy の
     Nelder–Mead で、二乗の解から最小化する。$\mathbf A$ と $\beta$ のパラメータが $10^{-5}$ まで同じ最小に着き、より
     低い値は見つからない。(iii) 退化: $p=2$ と大きな $\delta$ で二乗損失（$10^{-8}$）、(b) の 42 個のリンクを多次元の
     コードの $D=1$ で解いたもの（$10^{-8}$）、各項目が 1 つの因子だけに負荷するときの因子ごとの 1 次元のリンク
     （$10^{-9}$）。(iv) ヤコビアンとソルバーの中心差分（最大の要素の $2\times10^{-6}$）。$D>1$ での SE の被覆と、
     ドリフトのもとでの回復はシミュレーションしていない。
   - (g) *ロバストなリンクの上での点検*（`screen_common_items(method="haebara", loss=...)`、2026-12-24）。(e) の設計と
     スクリプトで、最後のリンクも含むすべての段階に `loss="pseudo_huber"`、$\delta=0.03$ を使う。$A$ / $B$ の RMSE を、
     二乗のリンクの上での点検、ロバストなリンクの上での点検の順に示す:

     | 雑音、ドリフト | displacement: 二乗 | ロバスト | RMSD: 二乗 | ロバスト | robust z: 二乗 | ロバスト | oracle |
     |---|---|---|---|---|---|---|---|
     | 0.05、0% | .016 / .020 | .016 / .020 | .016 / .020 | .016 / .020 | .022 / .025 | .022 / .025 | .016 / .020 |
     | 0.05、20%、一方向 | .018 / .023 | .018 / .023 | .024 / .032 | .019 / .025 | .022 / .029 | .021 / .029 | .018 / .023 |
     | 0.05、30%、一方向 | .020 / .025 | .020 / .025 | .030 / .045 | .021 / .029 | .087 / .176 | .034 / .066 | .020 / .025 |
     | 0.05、40%、両方向 | .024 / .039 | .021 / .027 | .039 / .046 | .024 / .031 | .089 / .105 | .037 / .049 | .021 / .027 |
     | 0.05、40%、一方向 | .046 / .130 | .022 / .028 | .043 / .096 | .023 / .035 | .119 / .321 | .095 / .187 | .021 / .027 |
     | 0.15、0% | .065 / .097 | .067 / .102 | .051 / .070 | .054 / .074 | .065 / .075 | .067 / .078 | .049 / .061 |
     | 0.15、20%、一方向 | .079 / .119 | .079 / .121 | .064 / .095 | .065 / .097 | .077 / .106 | .071 / .099 | .055 / .071 |
     | 0.15、40%、一方向 | .115 / .280 | .102 / .228 | .095 / .238 | .090 / .204 | .128 / .334 | .125 / .278 | .064 / .083 |
     | 推定、0% | .058 / .058 | .060 / .058 | .057 / .056 | .058 / .057 | .062 / .059 | .063 / .060 | .057 / .056 |
     | 推定、40%、一方向 | .081 / .100 | .070 / .063 | .074 / .091 | .068 / .066 | .134 / .335 | .110 / .216 | .066 / .060 |

     ドリフトに動かされにくい定数から項目のずれを測るので、ドリフトする項目が多いとき、見落としも健全な項目の除外も減る。
     40%・一方向（雑音 0.05）で、displacement が残すドリフト項目は 3% から 0.06% に、外す健全な項目は 3% から 0.06% に減り、
     誤差は oracle に近い。robust z もよくなるが、中央値と IQR が全項目のものなので、30%・一方向では依然として半分を
     見落とす。ドリフトがないときの損は、雑音 0.15 で最大約 6%、0.05 ではない。ロバストな点検で残した項目に二乗のリンクを
     当てても全体としてはよくならないので、すべての段階で同じ損失を使う。テスト: 各段階が同じ損失の `link()` に等しく、ずれを
     そこから計算し直した値と一致する（`tests/test_screening.py`）。
9. **カーネルの変更。** `_haebara_direction` が、損失（静的な引数）とそのパラメータの pytree（トレースされるので、
   継続法で再コンパイルしない）を受け取る。`linking_criterion`、`solve_linking`、`linking_jacobians`、`linking_vcov` は
   それを渡すだけ。`"squared"` は今のコードの経路のままなので、既存の結果は最後の桁まで変わらない。テストは
   `tests/test_robust_linking.py`。参照値は `validation/r/v98_robust_haebara_reference.R` →
   `tests/reference/sirt/v98_robust_haebara.json`（mirt を使わないので、`factorcopula/` と同じく mirt のメタデータの
   検査の外）。
10. **未決。**
    - 項目パラメータの雑音に合わせた `huber_scale`（`"auto"`。この節の終わりに設計案）は保留。代わりに、人数ごとの目安の表をガイドに書いた。既定値は 0.03 のまま
      （決定、オーナー 2026-12-24。V98i のあと）。
    - ロバストな `link_multiple()`（2026-12-24 に追加）: `method="joint_haebara"` と、`link()` と同じ `loss`・`power`・
      `smoothing`・`huber_scale`（決定、オーナー 2026-12-24: 独立した方法にする）。1 因子のみ。ほかの方法はロバストな損失を
      受け付けない。`MultipleLinkResult` とそのリンクに `loss` と `loss_parameters` を加えた。
      - *今の基準を使わない理由。* `"haebara"` は各フォームを変換後のパラメータの**平均**と比べる（Battauz, 2017）。
        平均そのものがドリフトした項目に動かされる。代わりに、基準尺度の共通項目パラメータを自由にする
        （Robitzsch, 2020。sirt の `linking.haebara`）。ロバストな損失のもとで、ある 1 フォームのドリフトした項目だけが
        それと食い違ってよい。
      - *基準。* $\theta_{\text{base}}=A_t\theta_t+B_t$、フォーム $t$、自由な $(a_j,d_j)$ をもつ共通項目 $j$、
        フォームごとの漸近線をもつ $P(\theta;a,d)=g_{jt}+(u_{jt}-g_{jt})\,\sigma(a\theta+d)$（§35 と同じ）について
        $$H_\rho=\sum_t\sum_q w_{tq}\sum_{j\in t}\omega_{jt}\sum_{k=0}^1\rho\big(P_{jk}(\theta_{tq};
        \hat a_{jt},\hat d_{jt})-P_{jk}(\theta_{tq};a_jA_t,\,d_j+a_jB_t)\big).$$
        各フォームをそれ自身の尺度と節点で比べるので、フォーム間のリンクは基準フォームによらない。
      - *識別。* 基準フォームの $(A,B)=(1,0)$。フォームは共通項目でつながり、各項目は 2 つ以上のフォームで正の重みを
        もつ。1 つのフォームにしかない項目は完全に当てはまるので除く。
      - *重み。* 既定は $\omega_{jt}=1$ で、どのフォームのどの項目も 1 回数える。sirt は項目の中で、それを含む
        フォームにわたる和が 1 になるよう重みを直すので、4 フォームにある項目と 2 フォームにある項目が同じ重みになる。
        $\omega_{jt}=1/n_j$ とすれば再現できる。
      - *最適化。* $2(T-1)+2I$ 個のパラメータすべてのニュートン法。mean–geometric mean の定数と平均した項目
        パラメータから、まず二乗損失、次に項目 5 の段階で解く。$p<1$ では項目パラメータについて凸でない。食い違う 2 つの
        フォームにある項目は、それぞれの近くに最小をもち、平均した初期値がその間の鞍点になりうる。それはヘッセ行列が
        正定値でないことで分かり、そのときは `FlexpyirtWarning` を出し、標準誤差を出さない。
      - *標準誤差。* $\hat z=(A,B,a,d)$ は停留点なので、全フォームの項目パラメータについて
        $\partial\hat z/\partial\eta^\top=-H_{zz}^{-1}H_{z\eta}$。定数の行を、ほかの方法と同じく §35 のデルタ法に使う。
      - *結果（V107）。* 2PL の 4 フォーム、2〜4 フォームにある 24 項目、うち 3 個がドリフト: 二乗損失と
        $p\in\{1,0.5\}$、重みあり・なしで、定数は sirt（4.2.133）と $10^{-8}$ まで一致した。二乗損失でも今の `"haebara"` とは
        一致しないので、`"haebara"` にロバストな損失を付けても、これを極限にもたない。だから 2 つに別の名前を
        付ける。公開関数を通した検査は、正確な復元と、全体の中心差分と比べた SE（`tests/test_link_multiple.py`）。
    - 共通項目の重み（2026-12-24 に追加）: `link(method="haebara")` の `item_weights=` は
      $\sum_j\omega_j\sum_q w_q\sum_k\rho(\cdot)$ で、両方向、どの損失、$D\ge1$ でも使える。
      `link_multiple(method="joint_haebara")` では、項目ごと、またはフォームと項目ごとの $\omega_{jt}$（名前は決定、
      オーナー 2026-12-24）。`LinkingFamily.item_weights` は省略できるので、それなしで作った問題は変わらない。
      - *与えたまま使う。* 既定は 1。全体の定数倍ではリンクが変わらないので、いちばん大きい重みを単位として最小化し
        （`tol`、`grad_norm`）、基準の値は利用者の単位で返す。sirt のように項目の中で和を 1 に直すことはしない。直した重みを
        渡せば再現できる（V107）。
      - *既知の数とみなす。* 標準誤差は、重みの決め方の不確かさを含まない。回答数による重み（Jewsbury et al., 2026）は
        利用者が計算する。
      - *受け付けないもの。* ほかの方法（Stocking–Lord は先に項目を足す。モーメント法と尤度に基づく方法は自分の重みを
        もつ）、未知の項目、すべて 0 の重み。複数フォームでは、正の重みが 2 フォーム未満の項目と、つながらなくなるフォーム。
      - *結果（V98h）。* 2 フォーム: base R と $10^{-8}$（2PL・3PL・段階反応、両方向）、sirt と $10^{-4}$ まで一致した。sirt は
        項目の中で重みを直すので、ソース側の重みを $10^4/\omega_j$ とする。複数因子は、ロバストな
        損失と合わせたときも、帰着（重み 0、比）と、項目 8 (f) の検査を重みつきで繰り返して確かめた。参照実装はない。
    - 項目 3 の期待得点の形。
    - 項目 1 の (b) と (c)。全時期で同じ固定の事前分布なら、(c) は $\Lambda_c=\sum_m\Lambda_m-(M-1)\Omega$ に簡約され、
      今の Gibbs の事前分布で扱える。論文の母集団層には、項目共変量つきの階層モデルが要る（§49 で設計）。固定した事前分布での (b) と (c) は第 2 段階（項目 11〜19）、母集団層は §49。

**第 2 段階: 事後ドローごとのリンクとガウス合意（実験的）。** 項目 11〜19 は、項目 1 の (b) と (c) を、時期ごとに固定した
事前分布で設計する。論文の母集団層は第 3 段階（§49）。

11. **範囲（決定、2026-12-15）。** `flexpyirt.experimental.consensus_calibration()` は、別々に較正した複数の時期の事後
    ドローを受け取り、基準でない時期の残したドローそれぞれを項目 2〜5 のロバストな Haebara リンクで基準の時期に
    リンクし、リンク後の項目事後分布のガウス要約を、各事前分布を 1 回だけ数えて結合する（Jewsbury et al., 2026）。
    入力がそこにあるので `flexpyirt.experimental` に置き、`ExperimentalWarning` を出す。出られるのは早くても
    Gibbs サンプラーと同時。参照実装はないので、代数、1 ドローでの `link()`、全時期を 1 つにまとめた Gibbs 推定
    （論文自身の確認）と照合する（項目 19）。
12. **入力。** `results`: 時期のラベルから `GibbsResult` への対応（時間順）。どれも `gibbs_logistic_2pl` か
    `gibbs_probit_2pl` による 1 因子の 2PL（`settings["model"] == "2pl"`、`factor_names` なし）で、リンク関数が同じこと。それ以外は `SpecificationError`（項目 18）。`reference=` が基準の時期
    （既定は最初）。項目は名前（`item_names`）で対応づける。時期 $m$ のアンカーは基準と共有する項目、または
    `anchors=`（全時期に共通の名前の集合）との共通部分。基準にはないが基準でない 2 つの時期が共有する項目は、
    それぞれの時期のリンクでつないで、ほかと同じく結合する。スクリーニング（項目 15）のあとにアンカーが 2 個未満の
    時期は `IdentificationError`。途中の時期を経由するリンクは項目 25。
13. **どのドローを何にリンクするか（決定）。**
    - *目標は基準の事後平均で、対にしたドローではない。* 時期 $m$ の各ドローのリンクの目標は、基準の時期での
      アンカーの事後平均 $(\bar a_j,\bar d_j)$（全チェーン・全ドロー）。基準の尺度はどのドローでも
      $\theta\sim N(0,1)$ で固定されているので、基準の*ドロー*を目標にしても、基準のアンカー推定の雑音を各リンクに
      足すだけになる。しかも時期 $m$ のリンク後のドローが基準のデータに依存し、項目 16 がそれを
      $\Lambda_{\mathrm{ref}}$ でもう一度数える。平均にする代わりに、リンクは基準のアンカー推定の不確かさを無視する
      （アンカー 1 個の事後分散をアンカー数で割った程度）。項目 21 で結合のあとに足す。
      対にしたドローでは直らない。
    - *間引き。* `n_link_draws=200`（論文の数）個のドローを、$C$ 本のチェーン（各 $T$ ドロー）を順につないだ列の
      等間隔の位置 $\mathrm{round}(\mathrm{linspace}(0,CT-1,S))$ から取る。`None` なら全部。決定的なので鍵は
      要らない。基準の時期はリンクせず、そのモーメントは全ドローから計算する。
14. **ドローごとのリンク。** 時期 $m$ のドロー $s$ について、$(A_s,B_s)$ は基準の平均のアンカー曲線とそのドローの
    アンカー曲線の間の項目 2 の Haebara 基準を最小にする。一方向（基準の尺度上で曲線を比べる）で、損失は
    `loss=`（既定は論文の `"pseudo_huber"`。`huber_scale=0.03`、`power=`、`smoothing=` は `link()` と同じ既定値と
    検査）。第 1 段階のカーネル `solve_linking` をそのまま $S$ 個のドローに `jax.vmap` する（各ドローのアンカーの
    パラメータがその `eta_s`、目標は固定）。項目 5 の継続法も同じ（各段が vmap した 1 回の呼び出し。問題の形
    ごとに 1 回のコンパイル）。各ドローの初期値はその平均–平均の定数（`link()` と同じ式を JAX で計算）。ノードと
    重み（論文にない。**決定**）: 潜在分布が $N(0,1)$ の推定に対する `link()` の既定の格子、つまり $[-6,6]$ の
    等間隔の 61 点を標準正規密度で重みづけて正規化したもの。基準の母集団はサンプラーの識別により $N(0,1)$ だから。
    `nodes=` と `weights=` は `link()` と同じ。プロビット 2PL の曲線は $\Phi(a\theta+d)$（§16.5 のパラメータ変換が
    受け付ける非公開のカーネル）。各ドローのリンク後のパラメータは $a^*=a/A_s$、$d^*=d-aB_s/A_s$
    （`transform_kernel_params`）で、アンカーも固有の項目も、その時期の全項目に適用する。リンクが収束しなかった
    ドローも残し、その数を時期ごとに `ConvergenceWarning` で知らせる。
15. **アンカーのスクリーニング（リンクの前、基準でない時期ごと）。**
    - *R-hat。* $a_j$ か $d_j$ の順位正規化 split $\hat R$（§43.7）が時期 $m$ か基準で `rhat_threshold=1.05` を超える
      アンカーは、時期 $m$ のリンクに使わない（論文の規則）。結合（項目 16）には使い、結果にその $\hat R$ を残す。
    - *平均–シグマ法による純化（Marco, 1977。Candell & Drasgow, 1988 の意味で反復）。* 残った $n$ 個のアンカーの
      困難度の事後平均 $b_j=-\bar d_j/\bar a_j$ について、全アンカーから始め、残す集合 $K$ の平均–シグマ定数
      $A=\mathrm{sd}(b^{\mathrm{ref}}_K)/\mathrm{sd}(b^{(m)}_K)$、
      $B=\overline{b^{\mathrm{ref}}_K}-A\,\overline{b^{(m)}_K}$ から $n$ 個全部の残差
      $r_j=|A b^{(m)}_j+B-b^{\mathrm{ref}}_j|$ を求め、次の $K$ を残差の小さい $n-\lfloor fn\rfloor$ 個とする
      （$f$ は `purification_fraction=0.1`、論文の上位 10%）。$K$ が変わらなくなるか、`purification_iterations=5`
      回で止める。**解釈（決定）:** 「上位 10% を落とす」は、$\lfloor fn\rfloor$ 個を除く大きさ一定の不動点と読み、
      反復ごとにさらに 10% を落とすとは読まない（そう読むと、ドリフトの有無によらず 5 回で 41% が落ちる）。
      アンカーが 10 個未満なら何も落とさない。`purification_fraction=0` で無効。落としたアンカーも結合には使う。
16. **ガウス要約（決定: $(a,d)$ の同時）。** 時期 $m$ の項目 $j$ について、リンク後のドローから平均 $\mu_{mj}$ と
    標本共分散 $\Sigma_{mj}$（分母 $S-1$）、$\Lambda_{mj}=\Sigma_{mj}^{-1}$ を、傾き–切片の組 $(a_j,d_j)$ の
    $2\times2$ ブロックとして同時に求める。このパラメータ化の理由: (i) サンプラーの項目事前分布は $(a,d)$ で
    ガウス（$a>0$ への切断を除く）なので、それを割り戻す（項目 17）のがここでは正確で、$(\log a,d)$ や $(a,b)$ では
    そうならない。(ii) $(A,B)$ を与えればリンクは $(a,d)$ について線形なので、ガウスの事後分布はリンク後もガウス。
    (iii) 組で要る。母集団の平均から遠い項目では $a_j$ と $d_j$ の事後相関が大きく、リンクがそれに加わる
    （$d^*=d-aB/A$）。代償は、小標本での $a_j$ の事後分布の歪みを $(a,d)$ のガウスが表せないこと。それに合わせた
    事前分布の近似を伴う $(\log a,d)$ は未決（項目 18）。
17. **事前分布を 1 回だけ数える結合。** 時期 $m$ の事前分布は、その時期の尺度で $N(\mathbf m_m,\Omega_m^{-1})$、
    $\mathbf m_m=(\mu_a,\mu_d)$、$\Omega_m=\mathrm{diag}(\sigma_a^{-2},\sigma_d^{-2})$（その `GibbsPriors`）。
    リンク後は $(a,d)\mapsto T_m(a,d)$、
    $T_m=\begin{pmatrix}1/\bar A_m&0\\-\bar B_m/\bar A_m&1\end{pmatrix}$（$(\bar A_m,\bar B_m)$ はドローごとのリンクの
    平均）による像 $\tilde{\mathbf m}_m=T_m\mathbf m_m$、$\tilde\Omega_m=T_m^{-\top}\Omega_mT_m^{-1}$ になる（基準の
    事前分布は変換しない）。合意の事前分布 $N(\mathbf m^*,\Omega^{*-1})$ は基準の時期の事前分布。項目 $j$ を含む
    時期の集合を $P_j$ として
    $$\Lambda_{cj}=\sum_{m\in P_j}\Lambda_{mj}-\sum_{m\in P_j}\tilde\Omega_m+\Omega^*,\quad
    \mathbf b_{cj}=\sum_{m\in P_j}\Lambda_{mj}\mu_{mj}-\sum_{m\in P_j}\tilde\Omega_m
    \tilde{\mathbf m}_m+\Omega^*\mathbf m^*,\quad\mu_{cj}=\Lambda_{cj}^{-1}\mathbf b_{cj}$$
    （Jewsbury et al., 2026。Tresp, 2000 のベイズ委員会マシン）。$A=1$、$B=0$ で全時期の事前分布が同じ $\Omega$ なら
    $\Lambda_c=\sum_m\Lambda_m-(|P_j|-1)\Omega$。**決定: 各時期の事前分布をそのリンクで変換する。** リンク後の
    事後分布が持っている事前分布は、その時期の事前分布を基準の尺度で見たもの。変換しない事前分布で割ると、
    $|A-1|$ と $|B|$ に応じて誤る。変換に平均のリンクを使うのは、事前分布の精度が事後分布の精度より小さく、
    $(A_s,B_s)$ のドロー間のばらつきが $\tilde\Omega_m$ を 2 次の量しか変えないから。$a>0$ の切断は共通の指示関数
    なので積から消える。1 つの時期にしかない項目は、その時期の事後分布の事前分布を合意の事前分布に置き換えた
    ものになる（基準にしかない項目はその事後分布そのもの）。**$\Lambda_{cj}$ が正定値でない**とき（最小固有値が
    $\le0$ か有限でない。情報の少ない時期の $\Lambda_{mj}$ がモンテカルロ誤差で事前分布より小さくなると起こる）:
    その項目に印をつけ、論文と同じく合意の事前分布に戻す。中核は純粋関数
    `flexpyirt.experimental._consensus.combine_gaussian(means, precisions, prior_means, prior_precisions,
    consensus_mean, consensus_precision, present)` で、$P$ 次元のパラメータと時期・項目ごとの事前分布を扱う。
    第 3 段階はこれを階層的な $\Omega^*$ で使う。
18. **結果と対象。** `ConsensusResult`（凍結した dataclass）: `item_names`、`period_names`、`reference`。$(a,d)$ の
    `mean` $(J,2)$、`cov` と `precision` $(J,2,2)$。`fallback` $(J,)$。`present` $(M,J)$。`period_mean` $(M,J,2)$ と
    `period_cov` $(M,J,2,2)$（ない所は NaN）。`links`（時期 → $(A_s,B_s)$ の $(S,2)$ 配列。基準にはない）、
    `link_converged`（時期 → $(S,)$）、`linked_draws`（時期 → $(S,J_m,2)$）、`anchors`（時期 → リンクに使った名前）、
    `screening`（時期と候補アンカーごとの DataFrame: $a$ と $d$ の $\hat R$、純化の残差、落とした理由）、`settings`。
    `summary()` は（`parameter` $\in\{a,d\}$、`item`）ごとに `mean`、`sd`、`q2.5`、`q97.5`（ガウス）、`n_periods`、
    `fallback`。JSON には書かない。**対象:** ロジスティックとプロビットの 2PL、プロビットの段階反応モデル（項目 23）、Rasch モデル（項目 24）、
    1 因子、1 群または多群（項目 22）、途中の時期を経由するリンク（項目 25）。**未決:** 3PL（$g$ の Beta 事前分布がガウスでない）、
    多因子、アンカーの重み、事前分布の変換でのリンクの不確かさ。$(\log a,d)$ のモーメントは行わない（項目 22）。`item_covariates=` を使った推定は受け付けない。その事前分布は階層的で、合意は第 3 段階の
    `consensus_population`（§49。#331）。
19. **照合（V102）。** `tests/test_consensus.py`。シミュレーションは slow。
    - (a) *代数。* `combine_gaussian` を、項目と時期についての NumPy のループ（ない時期、項目ごとの事前分布、
      $P=1,2,3$）、$\sum\Lambda_m-(M-1)\Omega$ への簡約、事前分布への退避、そして時期ごとの事後分布の積を事前分布で
      割ると全データの事後分布になる共役な線形ガウスモデルでの一致と比べる。
    - (b) *ドローごとのリンク。* 1 ドローの vmap したリンクを、パラメータをそのドローに固定した推定
      （`_make_fixed_fit`）に対する `link(..., method="haebara", loss=...)` と、二乗と擬似 Huber の損失で
      $10^{-8}$ まで比べる。プロビットの基準は NumPy と比べる。スクリーニングは作った事後平均で確かめる。
    - (c) *まとめた推定。* 共通の尺度の 1 つの 2PL 項目バンクから 3 時期をシミュレートし（全時期に 12 個のアンカー、
      時期ごとに固有の項目 6 個、時期ごとに 1,000 人、母集団 $N(0,1)$、$N(0.4,1.2^2)$、$N(-0.3,0.8^2)$。真のリンクは
      $(1.2,0.4)$ と $(0.8,-0.3)$）、それぞれを `gibbs_logistic_2pl`（4 チェーン、ウォームアップ 1,000 掃引、500 ドロー）
      で推定する。合意を、積み重ねたデータ（実施していない項目は欠測、基準の時期が基準群）の多群
      `gibbs_logistic_2pl` 1 回と比べる。`studies/consensus_calibration.py`。結果は項目 20。
    - (d) *ドリフト。* 同じ設計で、時期 2 のアンカー 12 個のうち 3 個の困難度を $+1,-1,+1$ ずらす。時期 2 のリンクと、
      その固有の項目の合意の生成値からの誤差を、スクリーニングつきの擬似 Huber と、純化なしの二乗損失とで比べる。
      結果は項目 20。
20. **結果（2026-12-16、ウォームアップ 500 掃引、チェーン 4 本）。** 時期ごとの推定はすべて収束した（最大の $\hat R$ は 1.015）。
    - (c) まとめた多群の推定は 4 本のチェーンすべてで収束した（最大の $\hat R$ 1.010）。#329 より前は、ウォームアップ
      3,000 でも収束せず（最大の $\hat R$ 1.55）、ウォームアップ 300 の時期ごとの推定も同じように失敗することがあった。
      これは事後分布の第 2 の峰ではなかった。1 本のチェーンでいくつかの項目が初期値のまま動かなかった。項目の更新の
      正規（ラプラス）提案は、峰から遠いところでロジスティックの事後分布より裾が軽く、提案がすべて棄却されたため（§43）。
      #329 で提案を正規と $t_4$ の混合にし、この研究はウォームアップ 500 掃引を使う。`consensus_calibration()` は引き続き
      全項目の $\hat R$ を報告する。擬似 Huber 損失で:

      | | $|\Delta\text{平均}|/\text{SD}_{\text{まとめ}}$、中央値（最大） | $\text{SD}/\text{SD}_{\text{まとめ}}$、中央値（範囲） |
      |---|---|---|
      | $a$、アンカー | 0.17（0.26） | 0.85（0.80〜0.93） |
      | $a$、固有 | 0.07（0.34） | 0.97（0.84〜1.15） |
      | $d$、アンカー | 0.07（0.23） | 0.74（0.63〜0.89） |
      | $d$、固有 | 0.04（0.27） | 0.93（0.78〜1.01） |

      平均のリンクは $(1.222,0.454)$ と $(0.772,-0.243)$、事前分布への退避はなし。生成値に対する RMSE は（2026-12-15 の実行、まとめた推定は
      チェーン 3 本）、合意が $0.095$（$a$）と $0.101$（$d$）、まとめた推定が $0.096$ と $0.096$。二乗損失も 0.15 SD 以内で同じ
      （アンカーの $a$: 中央値 0.28、最大 0.43）。つまり合意の平均はまとめた推定と事後 SD よりずっと小さい差で一致し、項目の回復も
      同程度で、固有の項目の SD も一致する。**アンカーの SD は 15〜25% 小さすぎる。** 原因は 2 つで、どちらも指定どおりの
      方法の性質: 各ドローのリンクはそのドローのアンカーに合わせるので、アンカーに共通のずれと尺度を吸収し、リンク後の
      アンカーのドローは基準の尺度でのアンカーの事後分布より動かない。またリンクの目標は基準の平均（項目 13）なので、
      基準のアンカーの不確かさがリンクに入らない。まとめた推定は、焦点群の平均と SD の不確かさを全アンカーに持ち込む。
      項目 21 で補正した。この表は `target_uncertainty=False` のもの。夜間のテストには
      しない。15 分ほどかかる。
    - (d) 反復 3 回（シード 101〜103）:

      | 方法 | 時期 2 の平均のリンク（真値 $(1.2,0.4)$） | 固有の項目の RMSE $a$ / $d$ | ドリフトしないアンカーの RMSE $a$ / $d$ |
      |---|---|---|---|
      | 擬似 Huber、スクリーニングあり | $(1.146,0.439)$ | 0.145 / 0.160 | 0.079 / 0.092 |
      | 擬似 Huber、純化なし | $(1.129,0.426)$ | 0.160 / 0.147 | 0.082 / 0.092 |
      | 二乗、純化なし | $(1.033,0.338)$ | 0.264 / 0.114 | 0.120 / 0.079 |

      ロバストなリンクは、ドリフトしたアンカーが $A$ に持ち込む尺度の誤差の大半を取り除き（誤差 0.05 対 0.17）、固有の
      項目の傾きの誤差を半分にする。切片は良くならない。$d^*=d-aB/A$ は $B/A$ で決まり、二乗のリンクの $A$ と $B$ の
      誤差がそこでたまたま打ち消し合う（$B/A=0.328$、真値 0.333。擬似 Huber は 0.383）。12 個のアンカーの平均–シグマ法の
      純化は $\lfloor1.2\rfloor=1$ 個を除くだけなので、ドリフトした 3 個を全部は除けず、ここではほとんど効かない。この
      大きさではロバストな損失が働く。夜間のテストは反復 1: $A$ の誤差が 0.1 未満で二乗損失より小さく、固有の項目の
      傾きの RMSE が二乗損失より小さいこと。
21. **リンクの目標の誤差（`target_uncertainty=True`、2026-12-24）。** 項目 20 でアンカーの SD が小さすぎるのは、
    すべてのリンクの目標である基準の事後平均に、リンクした項目を一緒に動かす誤差があり、項目ごとの独立な要約がそれを
    平均して消すため。仕組み、補正、厳密になる場合は §49.14。ここでは $(a,d)$ で使う。基準自身のドローを、各時期の
    アンカーで自分の平均にリンクし、そのリンクのあとで項目 17 に入れて、
    $\operatorname{Cov}(\boldsymbol\xi_j)=\boldsymbol\Lambda_{cj}^{-1}+\operatorname{Cov}_s
    (\mathbf u_{sj})-\mathbf W_{rj}\operatorname{Cov}_s(\boldsymbol\xi^{\mathrm L}_{rsj})
    \mathbf W_{rj}^\top$、$\mathbf W_{mj}=\boldsymbol\Lambda_{cj}^{-1}\Lambda_{mj}$ とする。
    - *候補の比較。* 項目 20 (c) のまとめた推定との比（シード 1、2,000 ドローをすべてリンク、擬似 Huber。
      $\text{SD}/\text{SD}_{\text{まとめ}}$ の中央値、$a$ / $d$）:

      | | アンカー | 固有、基準 | 固有、リンクした時期 |
      |---|---|---|---|
      | 項目 17 のまま | 0.85 / 0.74 | 1.01 / 0.99 | 0.95 / 0.89 |
      | 時期ごとのリンクの広がりを、その時期の共分散に足す | 0.91 / 0.82 | 1.01 / 0.99 | 1.02 / 1.01 |
      | 対にしたドローのリンク | 0.90 / 0.82 | 1.01 / 0.99 | 1.00 / 1.01 |
      | 結合のあとにアンカーに広がりを足す | 1.04 / 1.07 | 1.01 / 0.99 | 0.95 / 0.89 |
      | **この項目の方法** | 0.99 / 1.01 | 1.01 / 0.99 | 1.01 / 1.01 |

      項目 20 の候補のうち最初の 2 つはアンカーを直さない。共通の誤差を時期ごとに独立な誤差として扱うため。固有の
      項目も実は一致していなかった: 項目 20 の中央値は、正しい基準の項目とリンクした時期の項目（$d$ で 0.89）を
      混ぜている。
    - *実装した形*（`n_link_draws=200`）: アンカー 1.00 / 1.02（範囲 0.95–1.06）、固有の項目 1.01 / 1.00
      （0.90–1.20）。1,000 ドローでは 0.99 / 1.01（0.97–1.04）と 1.02 / 1.00（0.96–1.10）。200 ドローでの範囲は
      共分散のモンテカルロ誤差。平均（0.34 SD 以内）と RMSE（0.094 / 0.101。まとめた推定 0.096 / 0.096）は
      変わらない。
    - *決定: 既定で有効。* `target_uncertainty=False` が論文の結合。自己リンクは基準のドロー `n_link_draws` 個を
      使い、基準の平均と自身のドローの共分散は全ドローから求めるので、基準だけにある項目は自分の事後分布とちょうど
      一致する（テスト済み）。基準の `period_cov` は尺度の誤差を除いたものになる。事前分布に退避した項目は変えない。
    - *検証。* `tests/test_consensus.py` で、自由なリンクを持つ同時事後分布を $(a,d)$ で直接計算したもの
      （Gauss–Newton）と SD を比べる（比は 0.90–1.12。補正しないとアンカーの $d$ は 0.8 を下回る）。まとめた推定との
      比較は 1 つのデータで、研究スクリプトにある。

22. **多群の時期と、対象にしないもの（2026-12-24）。**
    - *多群の時期。* 項目は時期の群に共通で、サンプラーは基準群を $N(0,1)$ に固定するので、$(a,d)$ のドローは
      その群の尺度にあり、項目 13–21 がそのまま使える。時期の尺度はその基準群の尺度で、リンク $(A,B)$ はその群を表し、
      既定の節点と重み（基準の時期の $N(0,1)$）は基準の時期の基準群のものである。群の平均と SD は結合しない。ドローごとの
      $\mu^*=A\mu+B$、$\sigma^*=A\sigma$ で得られる。
      段階反応と Rasch のモデル（項目 23、24）、`link_through=`（項目 25）でも同じ。Rasch では基準群が $N(0,\tau^2)$。
      `link_periods()` もこのような時期を受け取る。
    - *検証（V102f）。* 作ったドローでは、3 つのモデルのどれでも群の有無で数値は変わらない。2 群（各 800 人）の時期 2 つを、4 群を
      まとめた推定 1 回と比べると、平均の差は 0.34 SD 以内。SD の比の中央値（$a$ / $d$）はアンカー 0.99 / 1.00、
      基準の固有の項目 1.02 / 1.00、リンクした時期の固有の項目 0.99 / 1.01（範囲 0.94–1.05）。項目 21 を使わないと
      0.85 / 0.74、1.02 / 1.00、0.88 / 0.78。リンクの平均は (1.19, 0.42) で、生成値は (1.2, 0.4)。データは 1 組。
    - *3PL: 今は行わない。* 事前分布 $g_j\sim\mathrm{Beta}$ は $g$ でも $\operatorname{logit}g$ でもガウスでなく、易しい項目の
      $g_j$ についてデータはほとんど何も語らない。事後分布はほぼ事前分布で、割ったあとに残るのは近似の誤差である。先に
      研究が要る（$\operatorname{logit}g$ にモーメントを合わせた正規分布を、易しい項目と難しい項目で、まとめた推定と比べる）。
    - *$(\log a,d)$ のモーメント: 行わない。* サンプラーの事前分布は $a$ で正規なので、$\log a$ では項目 17 の割り算が厳密で
      なくなる。得るのは、小標本での $a$ の歪みのよりよい記述だけ。事前分布が $\log a$ で正規のモデルはすでにある:
      `item_covariates=` と `consensus_population`（§49）。

23. **段階反応の時期（2026-12-24）。** `consensus_calibration()` は `gibbs_probit_graded()` の結果も受け取る。項目 $j$ の
    パラメータは $\boldsymbol\xi_j=(a_j,d_{j1},\dots,d_{j,K_j-1})$ の $K_j$ 個。
    - *項目 17 の扱いがそのまま使える理由。* 事前分布は、独立な正規分布を $a_j>0$ と $d_{j1}>\dots>d_{j,K_j-1}$ に制限した
      もの。リンク $a_j^*=a_j/A$、$d_{jk}^*=d_{jk}-a_jB/A$ は $\boldsymbol\xi_j$ について線形で、1 つの項目の閾値を同じだけ
      ずらすので、符号と順序を保つ。したがって制限は、どの時期でも合意の事前分布でも同じ指示関数であり、$a_j>0$ と同じく
      尤度の積から消える。事前分布の変換は
      $T_m=\begin{pmatrix}1/A&\mathbf 0^\top\\-(B/A)\mathbf 1&\mathbf I\end{pmatrix}$ で、項目 17 と 21 は 2 を $K_j$ に
      置き換えて成り立つ。
    - *リンク。* 項目 14 の Haebara 基準を全カテゴリで取り、正規累積の段階反応カーネル `_consensus.GradedProbitKernel` を
      使う。$K_j$ ごとにリンク問題の族を 1 つ置く。初期値は $b_j=-\bar d_j/a_j$ による平均–平均法。
    - *スクリーニング。* アンカーの $\hat R$ はパラメータの中の最大（`rhat_d` は閾値の中の最大）。平均–シグマ法は、残っている
      アンカーのすべての閾値 $b_{jk}=-d_{jk}/a_j$ を使う（Cohen & Kim, 1998）。項目の残差は閾値についての二乗平均平方根で、
      項目は丸ごと除く。$K_j=2$ なら項目 15 と同じ。
    - *カテゴリ。* 項目の $K_j$ はどの時期でも同じでなければならない。サンプラーの既定は観測された最大のコードなので、エラー
      メッセージで `n_categories=` を案内する。モデルが異なる時期の混在は受け付けない。段階反応サンプラーの 2 カテゴリの
      項目はプロビット 2PL である。
    - *結果。* `mean`、`cov`、`rhat` と時期ごとの配列の最後の軸は長さ $\max_jK_j$ で、項目の最後の閾値より先は NaN。
      `n_categories` と `parameter_names`（`a`、`d1`、`d2`、…）を加えた。2PL の結果は変わらない（合成データで、
      ロジスティックもプロビットも全配列がビット単位で一致）。`prior_precision` はカテゴリが最も多い項目のもので、少ない項目は
      その周辺分布（共分散の先頭のブロック）を使う。
    - *限界。* ガウスの要約は制限を知らない。ほとんど観測されないカテゴリがあると、隣の閾値のその時期の事後分布は順序の制限で
      形が決まり、その分が時期の数だけ数えられる。極端な場合、2 つの時期のどちらにもデータがない 3 カテゴリの項目では、合意の
      間隔 $d_1-d_2$ が 22% 大きすぎ、閾値の SD が 5% 小さすぎる（順序づけた 2 つの正規変数のモーメントから）。どのカテゴリにも
      データがあれば、制限は効かない。
    - `link_periods()` は 2PL のまま。`consensus_population()` の事前分布は $(\log a,b)$ だけのもの。
    - *検証（V102g）。* `tests/test_consensus_graded.py`: カーネルを NumPy と、2 カテゴリの項目をプロビット 2PL と、リンクを
      正確な回復で、SD を自由なリンクを持つ同時事後分布（比 0.88〜1.14、中央値は 1 から 4% 以内）と、全体をまとめた推定と
      照合する。まとめた推定との比較（1,000 人の時期 2 つ、アンカー 9 個、時期ごとに固有の項目 6 個、2〜4 カテゴリ）では、平均は
      0.24 SD 以内で一致し、SD の比の中央値はアンカー 1.01 / 1.01（$a$ / 閾値）、固有の項目 1.00 / 0.99（範囲 0.94〜1.07）。
      データは 1 つ。

24. **Rasch の時期（2026-12-24）。** `consensus_calibration()` は `gibbs_logistic_rasch()` の結果も受け取る。項目の
    パラメータは $d_j$ だけ。
    - *リンクの族: ずれ。* 傾きはどの時期も 1 なので、$A\ne1$ の $\theta^*=A\theta+B$ はモデルの外に出る。$A=1$ は推定値では
      なくモデルの一部で、$d_j^*=d_j-B$。`links` は $A_s=1$ とした組 $(A_s,B_s)$ のまま。潜在 SD は時期の間で異なるが、
      リンクには使わない。時期の間で傾きが本当に違うなら、当てはめるべきモデルは 2PL である。
    - *リンク。* 項目 14 の $\min_BH_\rho(1,B)$ を、ロジスティックのカーネルと傾き 1 で解く（`_consensus.shift_draws`）。
      初期値はアンカーの $d$ の平均の差。既定の節点と重みは、項目 14 と同じく基準の時期の母集団を表し、ここでは
      $N(0,\bar\tau^2)$（$\bar\tau$ は潜在 SD の事後平均）。
    - *スクリーニング。* 純化は $b_j=-d_j$ と $A=1$（平均法）を使い、`rhat_a` は NaN。ずれは 1 個のアンカーで決まるが、
      2 個以上を求めるのは変えない。
    - *結合。* スカラー $d_j$ の項目 17。時期 $m$ の事前分布 $N(\mu_d,\sigma_d^2)$ は $N(\mu_d-B_m,\sigma_d^2)$ になる。切断は
      ない。ずれだけなので、項目 21 の補正は、リンクがアンカーに与える重みを除いて厳密。
    - *結果。* `mean`、`cov`、`rhat` と時期ごとの配列の最後の軸は長さ 1、`parameter_names` は `("d",)`。
    - *検証（V102h）。* `tests/test_consensus_rasch.py`: ずれを SciPy と（$10^{-6}$）、SD をずれを自由にした厳密な同時事後分布と
      （5% 以内。項目 21 がなければアンカーは 0.85 未満）、全体をまとめた推定と照合する。まとめた推定との比較（800 人の時期 3 つ、
      アンカー 10 個、時期ごとに固有の項目 5 個）では、平均は 0.41 SD 以内で一致し、SD の比の中央値はアンカー 1.03、基準の
      固有の項目 1.00、ほかの固有の項目 1.02（範囲 0.97〜1.08）。項目 21 がなければ 0.70、1.00、0.86。データは 1 つ。

25. **途中の時期を経由するリンク（2026-12-24）。** 基準とのアンカーが 2 個未満の時期は、別の時期にリンクできる:
    `link_through={"2025": "2024"}`。リンクは基準 $r$ を根とする木になる。$p(m)$ は $m$ のリンク先の時期。
    - *自動にせず、明示する。* `link_through=` がなければ、そのような時期はこれまでどおり `IdentificationError` で、
      メッセージが引数の名前を示す。どの経路を通るかで、尺度を運ぶアンカーが決まるので、利用者が選ぶ。知らない時期、
      リンクされた基準、循環は `SpecificationError`。
    - *リンク。* 項目 14 で、目標を $p(m)$ のリンク後の事後平均（リンク後のドローの平均）、候補を $p(m)$ と共有する項目に
      する。$\hat R$ は 2 つの時期の大きいほう。節点は基準のもののまま。リンク先になる時期を先にリンクする。
    - *目標の誤差。* $m$ での項目 $j$ のリンク後の推定値を $\beta_j+\eta_{mj}$ と書く。ずれだけの場合、
      $\eta_{mj}=\varepsilon_{mj}-\bar\varepsilon_m(S_m)+\bar\eta_{p(m)}(S_m)$。$S_m$ は $m$ のアンカー、上線はリンクが取る
      平均。最初の 2 項は $m$ のリンク後のドローの広がりに入っていて、最後の項が目標の誤差である。経路に沿って展開すると、
      経路上の時期ごとに 1 項の和になり、各項はその時期のドローだけで決まる。そこで、目標になる時期 $q$ ごとに項目 21 を
      適用する。$q$ のリンク後のドローを、$q$ の下の枝ごとにその枝のアンカーで自分の平均にリンクし、枝にある時期はすべて
      そのリンクとともに動くとして、足りない共分散
      $\operatorname{Cov}_s(\mathbf u_{qsj})-\operatorname{Cov}_s(\mathbf W_{qj}\boldsymbol\xi^{\mathrm L}_{qsj})$ を加える。
      時期の事後分布は互いに独立なので、$q$ についての和に交差項はいらない。$q=r$ なら項目 21 そのもの。$q\ne r$ では
      リンク後のドローから自分の尺度の誤差がすでに除かれているので、$\boldsymbol\xi^{\mathrm L}_q$ はリンク後のドロー。
    - *事前分布。* 項目 17 と同じで、その時期自身の平均リンクを使う。このリンクは、すでに基準の尺度への変換である。
    - *限界。* 複数の時期にアンカーがあっても、リンク先は 1 つ。ほかの共通項目は結合には入る。`link_periods()` と、それを使う
      `consensus_population()` は、基準へのリンクだけ。
    - *検証（V102i）。* `tests/test_consensus_chain.py`。(1) 最長でリンク 3 本の経路を持つ 5 つの Rasch の時期の木とガウスの
      ドロー。ずれを自由にした同時事後分布が厳密にわかる。SD は 6% 以内で一致し、目標の誤差を入れないと最後の時期の SD の比は
      0.85 未満。(2) 2PL の時期 3 つの鎖（隣どうしのアンカー 10 個、最初と最後の時期に共通項目なし）を、まとめた Gibbs 推定と
      照合（時期ごとに 600 人）。平均は 0.69 SD 以内。SD の比の中央値（$a$ / $d$）は、1 本目のリンクのアンカー 1.03 / 1.00、
      2 本目のアンカー 1.08 / 1.07、最後の時期の固有の項目 1.09 / 1.03（範囲 0.95〜1.18）。目標の誤差を入れないと順に
      0.93 / 0.80、0.86 / 0.73、0.94 / 0.87。1,000 人の別のデータでは 1.03 / 1.01、1.05 / 1.06、1.06 / 1.04、平均は
      0.38 SD 以内。

**`huber_scale` の既定値の選び方（V98i）。** 既定の $\delta$ を決めるための検討。基準と条件はオーナーと合意し、
計算の前の 2026-12-24 にここに書いた（順序はこの節の `git log` で分かる）。ただし、何も見ていないわけではない。V98e
（2PL、共通項目 20 個）で $\delta=0.01$、$0.03$、$0.1$ をすでに比べている。オーナーが結果を見て決めるまで、既定は 0.03 のまま。

- *候補。* $\delta\in\{0.01,0.015,0.02,0.03,0.05\}$、`method="haebara"`、非対称。
- *基準。* RMSE は $A$ と $B$ を合わせたもの $\sqrt{\overline{(\hat A-A)^2+(\hat B-B)^2}}$。「SD」は、同じ項目・同じ
  ドリフトで推定を繰り返したときのリンクのばらつき。
  1. ドリフトなしで、RMSE の悪化が、どの条件でも二乗損失の 5% 以内。
  2. ドリフトの有無によらずどの条件でも、デルタ法の SE の二乗平均平方根が、$A$・$B$ のそれぞれで SD の $\pm5\%$ 以内。
  3. 1 と 2 を満たす値のうち、ドリフトのある条件での*後悔*（その条件で 5 つのうち最良の値と比べた RMSE の比から 1 を
     引いたもの）の最大値が最も小さいもの。
- *モンテカルロ誤差。* 限界をモンテカルロ標準誤差の 2 倍より大きく超えたら 1・2 を満たさないとする。2 倍以内なら「未決」とし、
  報告するが除外しない。標準誤差は項目セットについてのジャックナイフ。どの値も同じドローを使うので、値どうしの比は精度が
  高い。3 の安定性は、項目セットのブートストラップ標本のうち同じ値を選ぶ割合で示す。
- *条件。* フォームごとの受験者数 $N\in\{300,1000,5000\}$。40 項目のフォームのうち共通項目 $n\in\{10,20,40\}$ 個。2PL、3PL
  （$g$ に `BetaPrior(5, 17)`）、4 カテゴリの段階反応。ドリフトなし、または共通項目の 20% の困難度が $U(0.3,1)$ だけ
  動き、符号が交互（「両方向」）か、すべて難しくなる（「一方向」）。$A=1.2$、$B=0.4$。母集団はどちらも自分の尺度で $N(0,1)$。
  全部は組み合わせない。2PL は $N\times n$ のすべて、3PL と段階反応は $n=20$ で $N$ のすべてと、$N=1000$ で $n$ のすべて。
  19 の設計、57 条件。
- *第 1 段階、パラメータに雑音。* 条件ごとに 100 個の項目セット、それぞれ $N(\eta,V_N)$ から 40 ドロー。$V_N$ は 5,000 人への
  当てはめの `vcov` から、情報量を（事前分布の分を除いて）$N$ に合わせて作る。デルタ法にも同じ $V_N$ を使う。SE の比の
  モンテカルロ誤差は約 1.1%。1 と 2 を満たす値を 3 の順に、3 つまで次に進める。今の 0.03 は必ず進める。
- *第 2 段階、実際の推定。* 新しい乱数と新しい項目。両フォームのデータを作り `fit()` で推定する。100 個の項目セットで 20 反復
  （SE の比で 1.6%）。3 つの項目の型で $n=20$、$N$ のすべてと、2PL の $N=1000$ で $n=10,40$。11 の設計、33 条件。次に
  進んだ値のなかから、同じ 3 つの基準で決める。
- *1 つの値にならない場合。* 1 と 2 を満たす値がない、または最良の値が $N$ で大きく変わるなら、それが結果である。二乗損失
  自身が 2 を満たさない条件は、どの $\delta$ でも直せないので名前を挙げる。推定値の共分散から決める $\delta$（`"auto"`）は次の
  候補だが、この検討には含めない。

- *第 1 段階のあと、第 2 段階の前（2026-12-24）。* どの条件でも基準 2 を満たす値はなかったので、規則のうえで次に進むのは今の
  0.03 だけである。それでも第 2 段階は、5 つの値すべてについて、ほかは計画どおりに行い、この結果が実際の推定でも成り立つ
  （パラメータに加えた雑音のせいではない）ことを確かめる。

**結果（V98i、2026-12-24。** `validation/simulation/robust_linking/huber_scale.py` と `.json`**）。** 3 つの基準を
すべて満たす値は、どちらの段階にもなかった。規則に従って勧められる値はない。オーナーが決めるまで、既定値は 0.03 のまま。

| $\delta$ | 1: ドリフトなしでの二乗損失に対する RMSE の最悪値 | 2: 合格 / 判定保留 / 不合格、段階 1（57 条件） | 同、段階 2（33 条件） | 3: 最大の後悔、段階 1 | 段階 2 |
|---|---|---|---|---|---|
| 0.01 | +5.3%、+6.2%（不合格） | 9 / 6 / 42 | 4 / 8 / 21 | 3.3%（0.3） | 2.4%（0.4） |
| 0.015 | +4.4%、+5.5%（判定保留） | 18 / 5 / 34 | 9 / 11 / 13 | 7.9%（0.2） | 7.4%（0.2） |
| 0.02 | +3.7%、+4.8% | 22 / 8 / 27 | 13 / 7 / 13 | 16.9%（0.5） | 16.0%（0.4） |
| 0.03 | +2.7%、+3.8% | 31 / 10 / 16 | 16 / 9 / 8 | 36.7%（1.0） | 34.9%（0.9） |
| 0.05 | +1.6%、+2.5% | 46 / 7 / 4 | 23 / 9 / 1 | 76.1%（1.8） | 73.9%（1.6） |

1 の列は段階 1、段階 2 の順。括弧内はモンテカルロ標準誤差。二乗損失は、段階 1 の 57 条件のうち 56 で基準 2 に合格した
（1 つは判定保留）。

- *最もよい値は $N$ で変わる。* 段階 2 での、フォームあたりの人数ごとの後悔と SE の誤差（SE の誤差は、下に述べる反復を
  除いたもの）:

  | $N$ | 最大の後悔、$\delta=0.01$ / 0.03 / 0.05 | SE の最大の誤差、0.01 / 0.03 / 0.05 | 基準 2 で不合格のない値 |
  |---|---|---|---|
  | 300 | 2.5% / 2.1% / 4.9% | 42% / 22% / 15% | なし |
  | 1000 | 1.0% / 9.5% / 21.0% | 23% / 9% / 6.5% | 0.05 |
  | 5000 | 0% / 34.9% / 73.9% | 11% / 4% / 4% | 0.015、0.02、0.03、0.05 |

  人数が少ないと RMSE は $\delta$ にほとんどよらず、小さい $\delta$ は標準誤差を悪くする。人数が多いとドリフトの影響が
  主になり、小さい $\delta$ がはっきりよい。固定した $\delta$ では、どちらかをあきらめることになる。
- *SE の誤差の向き。* ほとんどが大きすぎる側（保守的）で、ロバストなリンクで最も小さすぎたものは 4.4%。デルタ法は、
  $\delta$ の幅で曲率が変わる損失を線形化するので、項目反応関数の誤差が $\delta$ に比べて小さいことを必要とする。
- *較正が発散した反復（段階 2 のあとに見つけた）。* 3PL の $N=300$ と、2PL の $n=40$、$N=1000$ の 1 反復で、傾きか位置が
  発散した項目（たとえば $a=307$。`fit()` は `HeywoodWarning` を出す）のあるフォームがあり、際限なく大きい `vcov` がそのまま
  リンクの標準誤差に入った。事前に決めた集計はこれを含む。見たあとで決めたもう 1 つの集計では、標準誤差が条件の
  中央値の 5 倍を超える反復を除いた（3PL は条件ごとに 2,000 のうち 12〜26、2PL は 1）。0.05 は 3PL、$N=300$ の 3 条件で
  不合格、二乗損失は不合格なしとなり、結論は変わらない。
- *調べていないこと。* 3PL の $N=300$ では、推定が収束しないか共分散行列がないために反復の 15〜16% が失われたので、この条件は
  うまくいった較正だけを表す。ドリフトはいつも共通項目の 20%。対称な基準、複数因子、フォームで違う $N$、べき乗の損失は
  調べていない。
- *次の候補。* 項目パラメータの不確かさに合わせて決まる $\delta$（`huber_scale="auto"`）が、この結果の指す候補である。
  ここでは設計も実装もしていない。

**設計案: `huber_scale="auto"`（2026-12-24。未実装）。** **保留（決定、オーナー 2026-12-24）: 項目 6 の表を
利用者向けガイドに書くところまでにする。** 検討の計算も実装も行わない。理由: 人数の等しいフォームでは、目安の表と比べて
明らかな利点が見えなかった（$N=300$ / 1000 / 5000 での最大の後悔は、下の試算の $c=1$ で 4% / 10% / 11%、V98i の段階 2 での
表の値で 5% / 10% / 7%。別のシミュレーションなので、比較は大まかなもの）。再開を考えるのは、表が当てはまらない場面、
つまり人数の違うフォーム、段階反応、人数だけでは雑音の大きさが決まらないテストの構成である。以下は設計の記録として残す。既定値は 0.03 のまま（オーナー、2026-12-24）。
最もよい $\delta$ が $N$ で変わるという V98i の結果を*見たあとで*作った設計である。以下の数値は設計のための試算で、
検証ではない（2PL・3PL・段階反応、共通項目 20 個、段階 1 と同じくパラメータに雑音、32 項目セット × 20 ドロー）。

1. *決め方。* $\delta=c\,\hat\sigma$。$\hat\sigma$ は、項目パラメータの誤差だけがカテゴリ曲線の差に与える雑音である。項目 $j$、
   節点 $q$、カテゴリ $k$ について、デルタ法から

   $$s_{jkq}^2=\nabla P^{\mathrm{tgt}}_{jk}(\theta_q)^\top\hat V^{\mathrm{tgt}}_j\nabla P^{\mathrm{tgt}}_{jk}(\theta_q)
     +\nabla P^{\mathrm{src}}_{jk}(\theta_q')^\top\hat V^{\mathrm{src}}_j\nabla P^{\mathrm{src}}_{jk}(\theta_q'),
     \qquad\theta_q'=(\theta_q-B)/A,$$

   $$\hat\sigma_j^2=\frac{\sum_qw_q\,K_j^{-1}\sum_ks_{jkq}^2}{\sum_qw_q},\qquad
     \hat\sigma=\operatorname{median}_j\hat\sigma_j.$$

   勾配は項目のパラメータについてとり、$(A,B)$ は二乗損失のリンクのものを使う。
   - *ドリフトに引きずられない。* $s_{jkq}$ は共分散行列だけを使い、観測された差 $d_{jkq}$ を使わない。残差から推定した
     尺度（MAD など）と違って、ドリフトした項目で膨らまない。ドリフトが入るのは、曲線を評価する位置と、二乗損失の
     リンクを通してだけである。試算では、項目の 20% が一方向にドリフトしても $\hat\sigma$ の変化は 1.5% 以内だった。
   - *$\delta$ は項目ごとでなく 1 つ。* 項目ごとにすると、ドリフトした項目が引く力 $\approx2\delta_j|d|$ が、その項目自身の不正確さと
     ともに大きくなり、結果を 1 つの数で書けなくなる。もともと $\hat\sigma_j$ は近い（10〜90% の範囲が中央値の、2PL と
     段階反応で 0.90〜1.08 倍、3PL で 0.82〜1.43 倍）。1 つなら項目 2 の基準は変わらず、`huber_scale=<使われた値>` で
     同じリンクになる。
   - *定数 $c$。* 標準偏差 $\sigma$ の正規分布に従う差 1 つ（位置の問題）について数値積分すると、

     | $c=\delta/\sigma$ | 0.5 | 1 | 1.5 | 2 | 3 |
     |---|---|---|---|---|---|
     | ドリフトなしでの、二乗損失に対する RMSE の増加 | 8.6% | 3.9% | 2.0% | 1.1% | 0.4% |
     | 真の SD に対するデルタ法の SE の超過 | 26.9% | 9.6% | 4.5% | 2.3% | 0.8% |

     試算の結果。比較のため固定の 0.03 も並べる（条件の中での最大値。括弧内はモンテカルロ標準誤差。後悔は、0.01・0.03・
     4 つの $c$ の中の最良との比較）:

     | $N$ | | 0.03 | $c=1$ | $c=1.5$ | $c=2$ | $c=3$ |
     |---|---|---|---|---|---|---|
     | 300 | 後悔 | 2.1%（0.3） | 3.9%（0.5） | 7.1%（1.0） | 10.3%（1.2） | 15.5%（1.6） |
     | | SE の超過 | 13.4%（1.5） | 4.6%（1.0） | 2.5%（0.5） | 1.6%（0.4） | 0.8%（0.3） |
     | 1000 | 後悔 | 8.9%（0.6） | 9.6%（1.2） | 17.4%（1.9） | 24.5%（2.5） | 37.3%（2.5） |
     | | SE の超過 | 6.9%（1.3） | 5.1%（1.2） | 2.5%（0.9） | 1.6%（0.4） | 0.9%（0.9） |
     | 5000 | 後悔 | 34.1%（1.6） | 11.2%（0.7） | 25.9%（1.6） | 41.0%（2.5） | 69.6%（4.1） |
     | | SE の超過 | 3.8%（1.8） | 6.6%（1.4） | 4.1%（1.1） | 3.0%（1.0） | 1.9%（0.7） |

     「SE の超過」は、同じドローでの二乗損失のリンクの SE の誤差を超えた分である。リンクどうしに共通のモンテカルロ
     誤差がほぼ消えるが、基準 2 そのものではない。ドリフトなしでの RMSE の悪化は、どの $c$ でも 0.5% 以内だった。2 つの目的は $c$ を
     反対の向きに引くので、候補を $c\in\{1,1.25,1.5\}$ とし、項目 5 の検討で決める。$c$ は文書に書く定数とし、引数にはしない。
   - *上限と下限。* $\delta$ を $[0.005,0.1]$ に収める。試算での $\hat\sigma$ は 0.011（段階反応、$N=5000$）〜0.063（3PL、$N=300$）
     なので、$c\le1.5$ なら限界にはめったに届かない。上限はロバストさを保つため（$\delta=0.1$ はドリフトによる誤差を半分ほど
     しか除かなかった。項目 7）。下限は標本がとても大きいときのためで、そこで残る差は標本誤差でなくモデルの不適合である。
     下限の値は判断で決めたもので、データの裏づけはない。
2. *使える共分散がない入力。* 黙って 0.03 に戻すことはしない。データに合わせた尺度を求めた利用者に、別のものを渡さない。

   | 入力 | 提案 |
   |---|---|
   | 共通項目に自由なパラメータがあるのに `vcov` が `None`（どちらのフォームでも） | `SpecificationError`: 共分散を計算するか、数を渡す |
   | 回転した推定結果（`vcov` に傾きがない。§41.7） | `SpecificationError` |
   | 片方のフォームの共通項目がすべて固定（項目バンク）で、もう片方に `vcov` がある | 使える。固定したパラメータの雑音は 0 |
   | 両方のフォームの共通項目がすべて固定 | `SpecificationError`。測る雑音がない |
   | $\hat\sigma_j$ が有限でないか、0.71 を超える項目がある | 項目名を挙げて `FlexpyirtWarning`。中央値では $+\infty$ とみなす |
   | そういう項目が半分以上 | `SpecificationError` |

   0.71 は、独立な 2 つの確率の差がとりうる最大の SD（$\sqrt{0.5^2+0.5^2}$）なので、それを超える $\hat\sigma_j$ は線形化が
   壊れたことを示す。V98i の発散した較正（$a=307$）がこれに当たり、中央値なら $\delta$ は引きずられない。ただし、リンクの
   標準誤差は、どの損失、どの $\delta$ でも、こうした `vcov` で壊れる。その警告は、ここでの決定によらず `link()` に要るもので、
   別の変更とする。
3. *標準誤差: 2 つの別の問題。*
   - *$\delta$ をデータから決めたことを無視できるか。試算では、できる。* $\hat\sigma$ のドロー間の変動は 0.3〜4% だった。$c=2$ で、
     ドローごとの $\hat\sigma$ を使っても、真のパラメータでの $\hat\sigma$ を使っても、SE の誤差の違いは 0.4 ポイント以内だった。
     SE は $\delta$ を既知の数とみなして出し、docstring にそう書く。試していないこと: 反復ごとに推定し直した $\hat V$
     （試算では $V$ を固定した）。
   - *デルタ法そのものは十分か。* 誤差には、$\delta$ で左右される原因がある。正規分布の $Z$ について
     $\operatorname{Var}\psi(Z)\le\sigma^2E[\psi'(Z)^2]$（Chernoff, 1981）で、等号は $\psi$ が線形のときだけである。デルタ法は右辺を
     使うので、ロバストな損失では大きすぎ、位置の問題なら、その程度は $\delta/\sigma$ だけで決まる。だから、V98i の 3PL、$N=300$、
     $\delta=0.05$ での 15% は、`"auto"` でも残る下限ではない。そこでは $\hat\sigma\approx0.062$ なので、0.05 は $c\approx0.8$、つまり
     そのデータには小さい尺度である。`"auto"` で除けないのは、二乗損失のリンクにもある誤差である（段階 2 で最大
     5.8%。損失でなく較正から来る）。
   - *再抽出ならよくなるか。* $\delta$ が雑音に比べて小さいときだけである。$N(\hat\eta,\hat V)$ からの 40 ドローでリンクを
     計算し直し、真のばらつきと比べた（20 項目セット、ドリフトなし、$A$ の SE の誤差。真のばらつきのモンテカルロ誤差
     約 4% は、行の中で共通）:

     | | SE | 二乗 | $\delta=0.01$ | $\delta=0.03$ | $c=1$ | $c=1.5$ | $c=2$ |
     |---|---|---|---|---|---|---|---|
     | 2PL、$N=300$ | デルタ法 | −5.1% | 17.9% | 3.4% | −1.3% | −3.1% | −3.9% |
     | | 再抽出 | −2.5% | 1.1% | −0.1% | −1.0% | −1.7% | −2.0% |
     | 3PL、$N=300$ | デルタ法 | 5.2% | 40.6% | 20.4% | 11.5% | 8.4% | 7.0% |
     | | 再抽出 | 13.5% | 21.2% | 19.0% | 16.4% | 15.1% | 14.3% |

     計算し直すリンクは、すでに雑音のある推定値から出発するので、差に雑音が 2 回入る。上の位置の問題では、$c=1$ で 6.6%、
     $c=1.5$ で 4.2% 大きすぎ、1.5 以上ではデルタ法と変わらないか悪い。3PL では、二乗損失でもデルタ法より悪い。回答を生成して
     較正し直すブートストラップも、同じ推定値から出発するので、1 つ目の問題を引き継ぐはずである（試していない）。
   - *提案。* `"auto"` でもデルタ法を使い、誤差の大きさを docstring に書く。ブートストラップは、選んだ $c$ で基準 2 が
     不合格になったときに初めて検討する。固定の $\delta$ にも役立つ、独立した設計になる。
4. *API。*
   - `huber_scale: float | Literal["auto"] = 0.03`。ほかの損失と `"auto"` を組み合わせると、数のときと同じくエラー。
   - `loss_parameters["huber_scale"]` には使われた数を入れるので、これを読むコードは変わらない。新しいフィールド
     `LinkResult.huber_scale_noise: float | None` に $\hat\sigma$ を残す（数を渡したときは `None`）。`summary()` は両方を表示する。
     `LinkResult` は JSON に保存されない。
   - *対象は段階に分ける。*
     1. `link(method="haebara", loss="pseudo_huber")`。`symmetric=True` では、$\hat\sigma_j^2$ を 2 方向の平均とする。$D>1$ では、直積
        格子の上で $\mathbf A,\beta$ を使った同じ式。人数の違うフォームは、それぞれの $\hat V$ が入るので何も要らない。両側が
        同じ推定結果なら、交差共分散も $s^2$ に入れる。`item_weights=` では重みつき中央値とし、重み 0 の項目は数えない。
     2. `screen_common_items(loss=)`: 候補の全項目から $\hat\sigma$ を 1 回だけ求め、段階を通して固定する。そうしないと、項目を
        除くたびに尺度が変わる。
     3. `link_multiple(method="joint_haebara")`: 各フォームを、推定した共通の曲線と比べるので、$s^2$ はそのフォーム自身の分散
        だけで、$n_j$ フォームにある項目では $1-1/n_j$ 倍になる（分散が等しければ正確）。$\delta$ は全フォームで 1 つ。別に試算が要る。
     - *含めないもの:* `consensus_calibration()`。リンクが事後ドローごとなので、雑音は推定値でなくドローのものであり、
       アンカーの点検もすでにある。`"power"` の損失: `smoothing` を同じように $\hat\sigma^2$ に合わせることはできるが、$p=1$ なら
       `"pseudo_huber"` と同じリンクになる。
5. *検証計画（基準と条件は、計算の前にコミットする）。*
   - V98i の 3 つの基準。比べる相手は固定の 0.03 と 0.01。後悔は、V98i の固定値と候補の $c$ の中でとる。`"auto"` を加える
     条件: 基準 1 の不合格がない、基準 2 の不合格が 0.03 より多くない、最大の後悔が 0.03 の半分以下。
   - 基準 2 は、前と同じ判定に加えて、二乗損失のリンクを超えた分でも見る。二乗損失が不合格になる条件は、$\delta$ では
     直せないからである。
   - *$c$ を選ぶ乱数と確かめる乱数を分ける。* 段階 1（パラメータに雑音）で 3 つの $c$ から 1 つを選ぶ。段階 2（`fit()` による
     較正。新しい項目と乱数で、V98i のものは使わない）では、その 1 つだけを 0.03 と比べる。
   - *条件。* V98i の条件と、そこになかったもの: ドリフトが項目の 10% と 40%、人数の違うフォーム（300 と 5,000、その逆）、
     `symmetric=True`、$D=2$ をいくつか、下限のために $N=5000$ でモデルが合わないデータ。
   - *発散した較正。* 印のついた項目のある反復は、結果を見てから作った規則でなく、2 の規則で分けて報告する。
   - 単体テスト: $s_{jkq}$ と、中央差分、引き直した曲線の SD との比較。同じ数を渡したリンクとの一致。2 の表のすべての行。
6. *やらないという選択肢。* ガイドに目安の表を書く: フォームあたり 300 人なら 0.05、1,000 人なら 0.03、5,000 人なら 0.015 ほど。
   費用もコードもかからず、人数の等しい 2 値項目のフォームなら効果の大半が得られる。段階反応（$\hat\sigma$ が同じ $N$ の 2PL の
   0.77 倍）、人数の違うフォーム、ほかのテストの構成には当てはまらない。また、リンクを見てから手で選んだ $\delta$ は、SE の
   知らない選択になる。

   **提案したときの推奨**（2 つ目の段階は保留）**。** 決定がどうなっても、まずガイドの表を書く。次に、5 の検討が条件を満たすことを*前提に*、4 の段階 1（`link()` だけ）を
   実装する。試算では、$c=1$ で最大の後悔が 34% から 11% に、SE の超過の最大が 13% から 7% に減り、$N=300$ での代償は
   0.03 に対して RMSE で最大 2.7% だった。どの場合も既定値は 0.03 のまま。
   **決定（オーナー、2026-12-24）:** (a) 表だけにする。**`"auto"` が保留なので、決めていないこと:** (b) $\hat\sigma$ の名前 `huber_scale_noise`。(c) 2 で、警告して 0.03 に戻す
   のでなくエラーにすること。(d) $c$ を選ぶときに優先するもの: 後悔（1 に近い）か標準誤差（1.5 に近い）か。

26. **共分散行列が使えない共通項目（#397）。**
    共通項目の推定が発散すると、`vcov` のその項目のブロック $\mathbf V_j$ は際限なく大きくなり、デルタ法（§47.6、§35）は
    それを黙って伝える。係数は普通に見え、標準誤差が数百になる。`link()` と `link_multiple()` は、そのような項目を
    `FlexpyirtWarning` で挙げる。係数・標準誤差・既定値は変えない。

    1. *曲線の規則.* $\sigma^2_{jk}(\theta)=\nabla P_{jk}(\theta)^\top\mathbf V_j\nabla P_{jk}(\theta)$ はカテゴリ曲線の
       デルタ法の分散である。$[0,1]$ の量の分散は $1/4$ を超えないので、あるカテゴリで
       $\sum_qw_q\sigma^2_{jk}(\theta_q)>1/4$ なら線形近似は破綻している。この限界は調整用の定数ではない。負の分散
       （項の絶対値の和に対して計算機イプシロンの平方根を超えるもの）と有限でない値も数える。
    2. *点ごとではなく潜在分布での平均.* 裾の点では、非常に易しい・難しいだけの普通の項目でも $\sigma>1/2$ になりうるが、
       そのような点は目的関数にも標準誤差にもほとんど効かない。
    3. *評価する点は、リンクが曲線を評価する点.* 発散した項目でも、自分の求積点での確率はデータで決まっている。決まらないのは
       急な曲線の点と点の間で、変換したもう一方のフォームの求積点はそこに落ちる。`link()` は source を
       $A^{-1}(\theta_q-B)$ で、target を $\theta_q$ で調べる（`symmetric=True` では source の求積点とその像でも）。
       `link_multiple()` は各フォームを全フォームの求積点で調べる。収束しないときは最後の反復の値を
       使う。点が正しい範囲に入ればよいからである（#397 のデータで `"joint_haebara"` は許容誤差に届かないが、反復の値は
       発散した項目を除いたリンクと $10^{-3}$ で一致する）。$(A,B)$ が有限でないか $A$ が正則でなければ、各フォーム自身の
       格子を使う。
    4. *項目にはどの方法でも同じ規則、リンクには別に 1 つ.* 最初の版では、$a$ と $b=-d/a$ を平均する方法で、傾きの標準誤差が傾きを超えた項目も
       挙げていた。シミュレーション（640 組のフォーム、2PL・3PL・GRM、12・20 項目、200〜1000 人）では、$g$ に事前分布の
       ある 3PL の `"mean_mean"` で 160 本中 64 本に警告が出た。多くは推定が不正確なだけの項目（傾きの中央値 1.7）で、
       除いても $A$ の標準誤差の変化は 2 倍未満だった。項目の不正確さは破綻ではなく、大きな標準誤差がそれを伝える。曲線の規則は
       GRM では警告を出さず、2PL では傾き 144 の項目にだけ出した。
       ただし曲線の規則だけでは `"mean_mean"` のリンクを見落とす。巨大な傾き 1 つで $A$ が壊れ、その $A$ で変換した点は、
       項目の曲線が決まらない場所に落ちなくなる（$A$ の標準誤差が 1 を超えて警告なしが 16 本。例: $A=10.7$、標準誤差
       $1.7\times10^6$）。そこで 1 因子では、$A$ の標準誤差が $A$ を超えたリンクにも警告を出す。$A$ は正の量なので、そこでは
       $1/A$ の線形近似が破綻している。この警告は、傾きの標準誤差が傾きを超える共通項目を挙げる。1280 組のフォーム（半分は新しい乱数）で
       44 本に出て、挙げた項目を除くと、$A$ の標準誤差はすべて 0.25 以下になった。
       残った 2 つの場合（新しい乱数の 640 組中 4 組）は 8 と 9 で扱う（#403）。
    5. *調べないもの.* `"precision_weighted"`、`"likelihood"`、`"independent_likelihood"` は項目を精度で重み付けする。
       #397 のデータ（シード 8 と 17）で発散した項目を除いても、`"precision_weighted"` と `"independent_likelihood"` は
       7 桁まで変わらない。`"likelihood"` は $A$ が標準誤差の 0.08 倍以内で変わり、標準誤差は普通の大きさである。負や有限でない分散は、そこではすでにエラーになる。`item_weights` が 0 の項目、
       回転した推定結果、`vcov` のない推定結果（8 の規則を除く）も調べない。`link_chain()` と `inverse()` は、すでに警告を出したリンクを引き継ぐ。
    6. *標準誤差がまったくない場合.* 推定の情報行列が正定値でないと、`vcov` 全体が NaN になる。項目を除いても解決しない
       ので、警告は全項目ではなく推定結果を挙げる。発散した項目がどちらを引き起こすかは丸め誤差、したがって環境による。
       ソルバーが収束しても目的関数のヘッセ行列が正定値でないとき（シミュレーションでは傾き $3\times10^{15}$、
       $A\approx10^{-14}$）は、標準誤差がないことと係数の確認が要ることを一般的な警告で伝える。
    7. *テスト:* `tests/test_link_unusable_items.py`。
    8. *段になった傾き（#403）.* $10^{14}$ のような傾きでは、標準誤差が相対的に小さいことがある。このとき `"mean_mean"` と
       `"mean_geometric_mean"` は、誤った $A$ を $A$ より小さい標準誤差とともに返す。この標準誤差は丸め誤差である。求積点の間で
       急に変わる曲線が変化するのは多くても 1 点で、そこでは傾きも切片も同じロジットを動かすだけなので、2 つの情報行列は
       特異になる。規則はこれを直接調べ、`vcov` は使わない。推定に使った求積点と潜在分布の重みでのスコアを $s$、$s_a$ のうち
       切片のスコアで説明できない部分を $r$ とし（内積は $\sum_qw_q\sum_kP_{jk}$）、
       $$\|r\|^2\le\epsilon\,\sigma^2$$
       のとき、その項目を段とみなす。$\epsilon$ は計算機イプシロン、$\sigma$ は潜在分布の標準偏差。$\|r\|^2$ は、能力と漸近線が
       既知のときの回答者 1 人の傾きについての情報量なので、上限にあたる。
       - *$|a|$ の限界は置かない.* 限界は求積点の間隔から決まり、既定の格子では約 150〜200、粗い格子ではもっと小さい。
         issue の $10^6$ はそのデータで選んだ値だった。
       - *採らなかった規則:* 標準誤差の下限 $1/\sqrt{N\|r\|^2}$ が傾きを超えること（0 に近い普通の傾きでも成り立つ）と、
         $\|r\|^2$ を傾きや切片の情報量に対する比で見ること（どちらも消える $\theta=0$ や 2 点の中央の段を見落とす）。
       - *積率の方法だけ.* これらは傾きの値そのものに依存し、その値を決めたのは EM の停止点にすぎない。曲線の方法が比べる
         確率は、求積点ではデータで決まっている。段があっても害がないことがあり、点の間は 1 の規則が見る。曲線の方法では、
         収束しないときと標準誤差がないとき（6）に、項目名を挙げるためだけに使う。
       - 標準誤差だけでなく係数が誤りなので、`vcov` のない推定結果も調べる。段の項目は共分散行列の警告からは外し、
         1 項目を 1 回だけ挙げる。
    9. *収束しないとき（#403）*、1 因子のリンクは `ConvergenceWarning` とは別に、段の項目（おそらく原因）と、傾きの標準誤差が
       傾きを超える共通項目を分けて挙げる。後者は普通の不正確な項目のこともあるので、原因とは書かない。尤度に基づく方法は
       調べない（5）。
    10. *8 と 9 の根拠*（`validation/simulation/link_diverged_slopes.py`、未使用の乱数、636 組のフォーム。2PL、$g$ の事前分布が
       ある・ない 3PL、GRM。12・20 項目、200〜1000 人）。段とされた傾きは、20 未満で 18,723 個中 1 個（$a=-3.3$、$b=-8.8$ で、格子全体で平ら）、20〜100 で 48 個中 0 個、
       100〜150 で 20 個中 3 個、150〜200 で 76 個中 74 個、それより上は 237 個すべて。段のないリンクで警告は増えなかった。
       収束しなかった曲線のリンク 56 本のうち 55 本に段があり、警告はそのすべてを挙げた。
       8 の場合が他の警告なしに起きた組は、この中にはなかった。別の 795 組（$g$ に事前分布のある 3PL、12 項目、300 人）を探すと、
       6 組の積率のリンク 9 本で起きた（例: $A=6\times10^{-14}$、標準誤差 $7\times10^{-15}$。$0.054$、標準誤差 $0.009$）。いまは
       どれにも、発散した項目 1 つを挙げる警告が出る。
    11. *`screen_common_items()`* は `link()` の警告を集め、同じ文面を 1 回だけ、利用者の呼び出し位置で、該当する段階の番号とともに出す。
       最後のリンクでは出なくなった警告には、そう書く。`ConvergenceWarning` は段階ごとに数値が違うだけなので、最後のもので
       代表させる。リンクがエラーになったときは、それまでに集めた警告を先に出す。

## 48. 精度加重リンキング（#315）

`link(source, target, method="precision_weighted")` は、共通項目 1 つずつからリンキングの定数を推定し、項目ごとの推定値を
その精度を重みにして平均する（van der Linden & Barrett, 2016, 式 44・45・61・62; Barrett & van der Linden, 2019）。
2019 年の論文の本文は、これを書いた時点（2026-12-15）では読めていない。推定量と下の数値例は、オープンアクセスの
2016 年の論文による。2019 年の論文は漸近標準誤差を導いて他の方法と比べたもので、その抄録（Crossref）は同じ推定量を
述べている。

1. **推定量。** source の尺度から target の尺度への $\theta^*=A\theta+B$ のもとで、共通項目 $j$ は
   $a^*_j=a_j/A$、$b^*_j=Ab_j+B$ なので、項目 1 つで 2 つの定数が決まる:
   $$\hat u_j=\frac{\hat a^{\mathrm{src}}_j}{\hat a^{\mathrm{tgt}}_j},\qquad
   \hat v_j=\hat b^{\mathrm{tgt}}_j-\hat u_j\hat b^{\mathrm{src}}_j
   =\frac{\hat d^{\mathrm{src}}_j-\hat d^{\mathrm{tgt}}_j}{\hat a^{\mathrm{tgt}}_j}$$
   （後の形は傾き・切片のパラメータで書いたもの。$b=-d/a$）。定数は精度で重み付けた平均
   $$\hat A=\frac{\sum_jw^u_j\hat u_j}{\sum_jw^u_j},\quad
   \hat B=\frac{\sum_jw^v_j\hat v_j}{\sum_jw^v_j},\qquad
   w^u_j=\hat\sigma_{u_j}^{-2},\ w^v_j=\hat\sigma_{v_j}^{-2}$$
   である。$\hat v_j$ には $\hat A$ ではなく項目自身の $\hat u_j$ を使う。こうすると論文の表 1 から表 3 が再現できる
   （最大の差 5e-4。表 1 の丸め）。
2. **項目の標準誤差。** $\hat\sigma^2_{u_j}$ と $\hat\sigma^2_{v_j}$ は 1 次のデルタ法で $g_j^\top V g_j$ として求める。
   $g_j=\partial(\hat u_j,\hat v_j)/\partial(\boldsymbol\eta_s,\boldsymbol\eta_t)$ は自動微分で、$V$ は 2 つの推定の
   共通項目の自由パラメータの共分散である。独立な推定では $V$ はブロック対角（§16.5 と同じ）。1 つの多母集団推定を
   `source` と `target` の両方に渡すと、交差ブロックと共有された `free_id` も入る。論文の表 2 の共分散からは、表 3 の
   $\hat\sigma_{u_j}$ を 3% 以内、$\hat\sigma_{v_j}$ を 11% 以内で再現する。差の原因は表 2 が小数 3 桁で印刷されている
   ことで、0.001 と印刷された $b$ の分散は 0.0005 から 0.0015 までのどれでもありうる。
3. **定数の標準誤差。** 論文の $\hat\sigma_A=(\sum_jw^u_j)^{-1/2}$（式 62）は、項目の推定値を独立とみなしている。
   1 回の推定の中では独立ではない（尺度の識別をすべての項目で共有している）。そこでライブラリは、共通項目のパラメータ
   すべてについてのデルタ法を報告する:
   $$J=\frac{\partial(\hat A,\hat B)}{\partial\boldsymbol\eta}
   =\begin{pmatrix}\sum_jw^u_jg^u_j/\sum_jw^u_j\\ \sum_jw^v_jg^v_j/\sum_jw^v_j\end{pmatrix},
   \qquad \operatorname{Cov}(\hat A,\hat B)=JVJ^\top$$
   重みは推定値の値に固定する。固定しても 1 次の近似として正確である。$\hat A$ の $w^u_j$ による微分は
   $(\hat u_j-\hat A)/\sum_kw^u_k$ で、どの $\hat u_j$ も同じ $A$ を推定しているので $O_p(N^{-1/2})$ である。そのため、
   重みの標本誤差は 2 次の項にしか入らない。$V$ が項目についてブロック対角なら、この共分散は式 62 に一致する。
   感度はほかの方法と同じく保存するので、`inverse()`・`link_chain()`・`irt_equate()` の標準誤差はそのまま使える。
4. **範囲。**
   - 1 次元の推定結果。
   - 共通項目はすべて 2 値（`TwoPL`・`ThreePL`・`FourPL`・`Rasch`）、段階反応（`GRM`）、一般化部分採点
     （`GPCM`・`PCM`）のどれか（8 を参照）。名義反応の項目とそのほかのカーネルは `SpecificationError`。
   - 共通項目に自由なパラメータがあるときは、重みがそれに依存するので、両方の推定に `vcov` が要る。なければ
     `SpecificationError`。
   - $\hat u_j$ の分散が 0 の項目（Rasch で傾きを 1 に固定した場合のように、両方の推定で傾きを固定した項目）:
     - 共通項目がすべてそうで、$\hat u_j$ が一致するなら、重みを等しくする。このとき $\hat A$ はその共通の値で、
       標準誤差は 0。
     - 一部の項目だけがそうなら、あるいは固定した比が一致しないなら、`SpecificationError`。分散 0 は重みが無限大を
       意味する。
     - $v$ にも同じ規則を使う。
   - $\hat A\le0$ は `SpecificationError`。2 つの推定で傾きの符号が逆なら、尺度が反転している。
   - `symmetric=True`・`nodes=`・`weights=` は拒否する。この推定量は曲線を比べない。また対称でもない（$1/\hat u_j$
     の平均は $1/\hat A$ ではない）。
5. **結果。**
   - `LinkResult.method == "precision_weighted"`。`criterion` と `grad_norm` は NaN、`n_iter` は 0、`converged` は
     `True`（`link_multiple` のモーメント法と同じ）。
   - 新しいフィールド `item_constants` は、この方法のときだけ（ほかは `None`）。位置の推定値 $\hat v_{jk}$（8）ごとに
     1 行で、`item`・`location`（$k$。2 値の項目は 1）・`u`・`u_se`・`v`・`v_se` と、正規化した重み `u_weight`・
     `v_weight` を持つ。2 値の項目は 1 行。`u` の列は項目についての値で、その項目の行すべてに同じ値が入る。`v_weight`
     はすべての行で、`u_weight` は項目ごとに（1 項目 1 行として）足すと 1 になる。項目の精度は足し合わさるので、この表で
     各アンカーの寄与がわかる。これが、リンキングの計画に使えるという 2019 年の論文の要点だった。
   - `inverse()` は、表が元の向きのものなので `item_constants` を `None` にする。
   - `LinkResult` は JSON に書かないので、`schema_version` は変わらない。
6. **照合（V99）。**
   - (a) 論文の数値例（表 1〜4）を単体テストにする。許容は表の丸めの範囲。
   - (b) `validation/r/v99_pw_linking_reference.R` が、$\hat u_j$、$\hat v_j$、その解析的なデルタ法の SE、
     $(\hat A,\hat B)$ と 2 つの標準誤差（共分散をすべて使う $JVJ^\top$ と、独立とみなす式 62）を base R で計算する。
     入力は V20a（2PL）・V20d（3PL）・V20b（GRM）・V20c（GPCM）・V20f（2PL + GPCM）の mirt の推定値と Oakes の
     共分散ブロックである。flexpyirt の JAX のコアを同じ入力で比べる。多値のケースでは、8 の項目内の重み
     $\hat\Sigma_j^{-1}\mathbf 1$ もスクリプトが `solve()` で作る。
   - (c) 両フォームを flexpyirt で推定して通す。
   - mirt にはリンキングがない。R スクリプトは mirt の関数を呼ばず、`v20_linking.json` を読んで、そのファイルの
     `mirt_version` と `mirt_sha` を写す。
7. **未了。** 名義反応・多次元の項目、`link_multiple()`、`screen_common_items()`。`screen_common_items()` は今も
   2 つの規準の方法しか受け付けない。
8. **多値項目（段階反応と一般化部分採点）。** どちらの論文も扱っていない。2016 年の論文と、2019 年の論文（抄録に
   よる）は、2 値のロジスティックモデルについて推定量を導いている。拡張では、尺度を担うパラメータ 1 つにつき定数の
   推定値を 1 つ作り、共分散の逆行列で合わせる、という原理を保つ。
   - **項目の定数。** 項目の傾きは 1 つなので、$\hat u_j=\hat a^{\mathrm{src}}_j/\hat a^{\mathrm{tgt}}_j$ も
     これまでどおり 1 つ。$K_j-1$ 個の位置パラメータはそれぞれ $b^*=Ab+B$ と変換され、$B$ の推定値を 1 つずつ与える:
     - GRM。カテゴリ境界 $b_{jk}=-d_{jk}/a_j$（§16.5 の変換 $d^*_k=d_k-a^*B$）:
       $\hat v_{jk}=(\hat d^{\mathrm{src}}_{jk}-\hat d^{\mathrm{tgt}}_{jk})/\hat a^{\mathrm{tgt}}_j$。
     - GPCM。ステップ困難度 $b_{jk}=-(d_{jk}-d_{j,k-1})/a_j$、$d_{j0}=0$（累積の切片は $d^*_k=d_k-k\,a^*B$ と
       変換される）: $\hat v_{jk}=(\Delta\hat d^{\mathrm{src}}_{jk}-\Delta\hat d^{\mathrm{tgt}}_{jk})/
       \hat a^{\mathrm{tgt}}_j$、$\Delta d_k=d_k-d_{k-1}$。累積の形 $(\hat d^{\mathrm{src}}_{jk}-
       \hat d^{\mathrm{tgt}}_{jk})/(k\hat a^{\mathrm{tgt}}_j)$ は最初の $k$ 個のステップの推定値の平均なので、
       前のほうのステップを何度も数えることになる。ステップの形なら、各パラメータを 1 回ずつ使う。
     - 2 値の項目は $K_j=2$ の場合で、式は 1 のとおり。
   - **項目内の重み。** 1 つの項目の $\hat v_{jk}$ は $\hat a^{\mathrm{tgt}}_j$ を共有し、GRM では正の相関を持つ
     （V20b で 0.2〜0.7）。それぞれを自身の $\hat\sigma^{-2}_{v_{jk}}$ で重み付けると、相関した閾値を多く持つ項目を、
     独立なアンカーいくつか分として数えてしまう。ライブラリは、項目ごとのブロック
     $\hat\Sigma_j=\operatorname{Cov}(\hat{\mathbf v}_j)$ からなるブロック対角の共分散で一般化最小 2 乗の平均を取る:
     $$\hat B=\frac{\sum_j\mathbf w_j^\top\hat{\mathbf v}_j}{\sum_j\mathbf 1^\top\mathbf w_j},
     \qquad \mathbf w_j=\hat\Sigma_j^{-1}\mathbf 1$$
     こうすると、項目 $j$ の寄与はカテゴリ数によらず $\mathbf 1^\top\hat\Sigma_j^{-1}\mathbf 1$、つまりその項目
     自身による $B$ の最良線形推定の精度になる。$K_j=2$ なら $\mathbf w_j=\hat\sigma^{-2}_{v_j}$ で、論文の推定量に
     一致する。位置どうしの相関が強いと、項目内の重みが負になりうる。$\hat\Sigma_j$ が正定値なので、項目全体の
     重みは正である。V99 では負の重みはない。GPCM のステップの推定値はほとんど相関せず（V20c で $-0.33$〜$0.20$）、
     GRM の境界は中程度に相関する（V20b で $0.2$〜$0.7$）。項目をまたぐ共分散まで使わずにブロック構造に留めるのは、
     論文の選択に合わせたもの: 重み付けでは項目を独立とみなし、共分散全体は標準誤差（3）にだけ入れる。
   - **標準誤差。** 3 のとおり。$J$ は重み $\mathbf w_j$ を固定した勾配の加重平均で、
     $\operatorname{Cov}(\hat A,\hat B)=JVJ^\top$。$\partial\hat B/\partial\mathbf w_j=
     (\hat{\mathbf v}_j-\hat B\mathbf 1)/\sum_k\mathbf 1^\top\mathbf w_k=O_p(N^{-1/2})$ なので、固定しても
     1 次の近似として正確なままである。
   - **分散 0。** 4 の規則を $\hat v_{jk}$ 1 つずつに当てはめる。すべて 0 で値が等しければ重みを等しくする。0 と正が
     混ざる場合と、0 のものの値が違う場合は `SpecificationError`。対角は正なのにブロック $\hat\Sigma_j$ が正定値でない
     場合（項目内の切片に等値制約がある場合）も `SpecificationError`。
   - **JAX のコア。** $K_j$ の違う項目は、位置の列を $L=\max_jK_j-1$ 個に埋めてマスクする（§5）。項目の定数は
     $(J,1+L)$ で、0 列目が $u$。埋めた要素は 0 で、微分も重みも 0。重みは上の検査を伴うので、これまでどおり外側の
     層で作る。

## 49. 項目共変量つきの階層的な項目事前分布と、時期をまたぐその合意（試験的）

1. **範囲（決定、2026-12-15）。** Jewsbury, Nydick, Liao & Chen（2026, arXiv:2609.13590。§47.1）の合意較正の段階 3。
   論文の各時期は SPICE（arXiv:2605.21782）で較正される。SPICE はベイズの説明的 IRT モデルで、項目パラメータが
   項目共変量 $\mathbf X_j$ をもつ母集団 $\boldsymbol\xi_j\sim N(\mathbf X_j\boldsymbol\beta,\boldsymbol\Sigma)$ に従う。
   論文は項目の要約より先に、各時期の母集団パラメータをまとめる。部品は 2 つで、どちらも `flexpyirt.experimental` に置く。
   - (a) 2PL の Gibbs サンプラーの階層的事前分布。`gibbs_probit_2pl(..., item_covariates=)` と
     `gibbs_logistic_2pl(..., item_covariates=)`（項目 2–6）。
   - (b)–(d) 事後分布のドローに対する NumPy の関数。母集団パラメータのリンク、時期をまたぐ結合、各時期の事前分布を
     1 回だけ数える項目のガウス結合（`flexpyirt.experimental.population`、項目 7–10）。
   §39 の項目デザインに残差の項目効果を加えたもののベイズ版で、§39.1 が対象外にしたもの。§39 と違い `fit()` は
   拡張しない。デザイン行列は同じ種類のもの（項目ごとに 1 行、特徴ごとに 1 列）。
2. **モデル（決定）。** 1 因子、1 群、2 値項目。
   $P(y_{ij}=1\mid\theta_i)=F\big(a_j(\theta_i-b_j)\big)$、$F=\Phi$ またはロジスティック関数、$\theta_i\sim N(0,1)$ で、

   $$\boldsymbol\xi_j=(\log a_j,\ b_j)^\top\sim N_2\big(\mathbf B^\top\mathbf x_j,\ \boldsymbol\Sigma\big),\qquad
   \operatorname{vec}\mathbf B\sim N(\mathbf 0,\tau^{-1}\mathbf I_{2p}),\qquad
   \boldsymbol\Sigma\sim\mathcal{IW}(\nu_0,\boldsymbol\Psi_0)$$

   とする。$\mathbf x_j\in\mathbb R^p$ は項目の共変量（$J\times p$ の $\mathbf X$ の第 $j$ 行）、$\mathbf B$（$p\times2$）は係数で、
   第 1 列が $\log a$、第 2 列が $b$ のもの。サンプラーの出力は従来どおり $a_j$ と切片 $d_j=-a_jb_j$ なので、
   `GibbsResult.a` と `.d` を使う下流の処理は変わらない。この座標にした理由:
   - *$a$ ではなく $\log a$。* $a_j$ に正規事前分布を置くと、鏡映を除くために $a_j>0$ の切断が要る（§43.3）。切断の
     正規化定数 $P(a_j>0\mid\mathbf B,\boldsymbol\Sigma)$ が超パラメータに依存するので、$\mathbf B$ と $\boldsymbol\Sigma$ の
     更新が共役でなくなる。$\log a$ なら厳密なドローになる（項目 4）。
   - *$d$ ではなく $b$。* リンク $\theta^*=A\theta+B$ のもとで、傾き–困難度の座標はアフィンに動く
     （$\log a^*=\log a-\log A$、$b^*=Ab+B$）。一方 $d^*=d-aB/A$ は $(\log a,d)$ について線形でない。正規の母集団が
     リンクのあとも正規のままで、リンク後の $\mathbf B$ と $\boldsymbol\Sigma$ が閉じた形になるのは $(\log a,b)$ のときだけ
     （項目 7）。説明的項目モデルも共変量を困難度に置く（Fischer, 1973; De Boeck & Wilson, 2004）。
   - *両座標で同じデザイン。* 同じ $\mathbf x_j$ が $\mathbf B$ の両列に入る。無いはずの係数は事前分布で縮小され、
     固定はしない。座標ごとに別のデザインは未決（項目 12）。
   - *切片。* `intercept=True`（既定）は `"(intercept)"` という名前の 1 の列を先頭に加える。$\mathbf X$ は列フルランクで
     なければならない（`IdentificationError`）。項目 7 のリンクには $\mathbf X$ の列空間に定数が要り、切片がそれを保証する。
   - *事前分布。* $\tau$ は論文と同じくすべての係数に共通の精度なので、利用者は共変量を中心化・標準化する。既定値は
     $\tau=1/4$（係数の SD 2）、$\nu_0=4$、$\boldsymbol\Psi_0=\operatorname{diag}(0.25,1)$ で、
     $E\boldsymbol\Sigma=\boldsymbol\Psi_0/(\nu_0-3)=\operatorname{diag}(0.5^2,1^2)$（$\log a$ の母集団 SD がおよそ 0.5、
     $b$ がおよそ 1）、相関の符号には一様、分散には右に裾の重い事前分布になる。LKJ と別々の SD ではなく逆 Wishart に
     したのは、共役（Metropolis のステップが増えず厳密なドロー）であることと、合意で事前分布を閉じた形で引くため
     （項目 9）。分散と相関が結びつくという既知の欠点（Gelman, 2006）は、$J$ が数十以上の $2\times2$ 行列では
     最も小さい。
   - *`GibbsPriors` のフィールド:* `coefficient_sd`（$\tau^{-1/2}$、2.0）、`covariance_df`（$\nu_0$、4.0、1 より大）、
     `covariance_scale_log_slope` と `covariance_scale_difficulty`（$\boldsymbol\Psi_0$ の対角、0.25 と 1.0）。
     `item_covariates=` のとき、傾きと切片の事前分布は使わない。
3. **範囲の制限。** `item_covariates=` を `group=`、`factors=`、`"collapsed"` 以外の `item_step` と一緒に渡すと
   `SpecificationError`。拡大した項目のドローは $(a,d)$ で共役だが $(\log a,b)$ ではそうでなく、HMC のステップ（§43.5）は
   $(\log a,d)$ で動く。どちらも直せる（項目 12）。共変量は項目名を索引にもつ DataFrame（回答の列と名前で対応させる。
   すべての項目に行が要り、値は有限）か、項目ごとに 1 行の配列。
4. **1 回のスイープ**（`_gibbs_hierarchical.sweep`）。状態は $(\boldsymbol\theta,\mathbf u,\mathbf b,\mathbf B,\boldsymbol\Sigma)$、
   $u_j=\log a_j$。
   1. 拡大と $\boldsymbol\theta$ は §43.4 / §43.10 のとおり。$a_j=e^{u_j}$、$d_j=-a_jb_j$（既存のカーネル）。
   2. *項目（周辺化）*（§43.5）: 項目ごとに独立 Metropolis のステップで、目標は
      $\ell_j(u,b)=\sum_im_{ij}\log F\big(s_{ij}e^u(\theta_i-b)\big)-\tfrac12\mathbf r_j^\top\boldsymbol\Omega\mathbf r_j$、
      $\mathbf r_j=\boldsymbol\xi_j-\mathbf B^\top\mathbf x_j$、$\boldsymbol\Omega=\boldsymbol\Sigma^{-1}$。$\ell_j$ は $(u,b)$ で
      凹でないので、Newton のステップには Gauss–Newton の曲率
      $\mathbf H_j=\sum_im_{ij}c_{ij}\mathbf g_{ij}\mathbf g_{ij}^\top-\boldsymbol\Omega$ を使う。
      $\mathbf g_{ij}=\partial\eta_{ij}/\partial(u,b)=(a_j(\theta_i-b_j),\,-a_j)$、$c_{ij}\le0$ は $\eta$ についての $\log F$ の
      2 階導関数（§43.10）で、$\mathbf H_j$ は負定値。事前平均 $\mathbf B^\top\mathbf x_j$ から長さ 1 以下のステップを
      8 回（現在値からは始めないので、提案は $\boldsymbol\theta,\mathbf y,\mathbf B,\boldsymbol\Sigma$ だけに依存する）。
      $\mathbf H_j$ が厳密なヘッセ行列かどうかは正しさに関係せず、受理率だけに効く。**提案は防御的混合**
      $0.9\,N(\hat{\boldsymbol\xi}_j,\mathbf C_j)+0.1\,t_4(\hat{\boldsymbol\xi}_j,\mathbf C_j)$、$\mathbf C_j=(-\mathbf H_j)^{-1}$
      （Hesterberg, 1995。§43.19 の提案）。*検証中にわかったこと（2026-12-15）:* ガウスの提案だけでは、プロビットの推定
      （$N=2000$、$J=40$）の 4 チェーンのうち 1 つが、3 項目を最後まで他のチェーンから事後 SD の約 10 倍離れた点に
      置いたままだった（最大の $\hat R$ 1.55、最小のバルク ESS 7）。独立サンプラーは、目標の質量が提案の裾より大きい
      点で動けなくなる。$(\log a,b)$ では条件つき分布がモードから離れるとガウスから遠く（データが決めるのは $(a,d)$
      で、$b=-d/a$ は曲がる）、ウォームアップ中に入った点がそのような罠になった。混合にすると同じ実行で
      $\hat R\le1.02$、バルク ESS は 1,600 ドロー中 306 以上、受理率 0.95（動けなくならなかったチェーンでは混合なしでも
      0.95）なので、混合は常に使う（`Moves.defensive_items` はテスト用のスイッチ）。
   3. *係数*: $\boldsymbol\Xi$ を $\boldsymbol\xi_j$ を並べた $J\times2$ 行列として
      $\operatorname{vec}\mathbf B\mid\cdot\sim N(\mathbf P^{-1}\operatorname{vec}(\mathbf X^\top\boldsymbol\Xi\boldsymbol\Omega),
      \ \mathbf P^{-1})$、$\mathbf P=\boldsymbol\Omega\otimes\mathbf X^\top\mathbf X+\tau\mathbf I_{2p}$（正規事前分布つきの
      多変量回帰）。
   4. *共分散*: $\boldsymbol\Sigma\mid\cdot\sim\mathcal{IW}\big(\nu_0+J,\ \boldsymbol\Psi_0+\sum_j\mathbf r_j\mathbf r_j^\top\big)$。
      $\boldsymbol\Omega$ の Wishart ドローを Bartlett 分解（対角に $\sqrt{\chi^2_{\nu-k+1}}$、$k=1,2$、その下に標準正規）で
      作り、その逆行列にする。
   5. *群移動*（§43.5）、$(\mathbf B,\boldsymbol\Sigma)$ を条件として。$(\log a,b)$ では変換
      $T_{\mu,s}:\theta\mapsto(\theta-\mu)/s$、$u\mapsto u+\log s$、$b\mapsto(b-\mu)/s$ がちょうど項目 7 のリンクで、
      すべての $a_j(\theta_i-b_j)$ を保つ。
      - *位置*（$s=1$、ヤコビアン 1）: $\pi(\mu)\propto\prod_i\phi(\theta_i-\mu)\prod_jN\big(\boldsymbol\xi_j-\mu\mathbf e_2;
        \mathbf B^\top\mathbf x_j,\boldsymbol\Sigma\big)$ は、精度 $N+J\Omega_{22}$、平均
        $\big(\sum_i\theta_i+\sum_j\boldsymbol\Omega_{2\cdot}\mathbf r_j\big)/\text{精度}$ の正規分布。
      - *尺度*（$\mu=0$）: 座標 $(\boldsymbol\theta,\mathbf u,\mathbf b)$ ではヤコビアンが $s^{-N-J}$、Haar 測度が $ds/s$ なので
        $\pi(s)\propto s^{-N-J-1}e^{-S/(2s^2)}\prod_jN\big((u_j+\log s,b_j/s);\mathbf B^\top\mathbf x_j,\boldsymbol\Sigma\big)$、
        $S=\sum_i\theta_i^2$。提案は $s^{-2}\sim\mathrm{Gamma}\big((N+J)/2,S/2\big)$ で、項目の事前分布の比で受理する。
        （$(\boldsymbol\theta,\mathbf a,\mathbf d)$ で書けば §43.5 の移動で、対数正規の密度の $1/a_j$ がそこでの $s^J$ を打ち消す。）
        $N>J$ の条件はない。
      - *条件つきにした理由。* $\mathbf B$ と $\boldsymbol\Sigma$ も一緒に動かす（$\mathbf B$ の切片の列がずれ、
        $\boldsymbol\Sigma\mapsto\mathbf D\boldsymbol\Sigma\mathbf D$）と、項目の事前分布が不変になり位置の移動が完全に
        自由になるが、移動に超事前分布の項が入る。条件つきの移動のほうが単純で、その精度 $N+J\Omega_{22}$ は
        $N\gg J/\Sigma_{22}$ なら $N$ が支配する。拡張した移動が要るかどうかは、測った $\mathbf B$ の ESS（項目 6）で
        決める（項目 12）。
   順序は拡大、$\boldsymbol\theta$、項目、$\mathbf B$、$\boldsymbol\Sigma$、位置、尺度。初期値は、$b_j=-d_j^{(0)}$ を正答率から
   （§43.6）、$u_j$ は 0 のまわりにばらつかせ、$\mathbf B$ は $\boldsymbol\Xi^{(0)}$ を $\mathbf X$ に最小二乗で回帰したもの、
   $\boldsymbol\Sigma=\boldsymbol\Psi_0/\max(\nu_0-3,1)$。
5. **結果。** `GibbsResult` に `covariate_names`（タプル）、`covariates`（使った $\mathbf X$、項目 × 共変量）、
   `coefficients`（チェーン、ドロー、$p$、2。最後の軸は `("log_a", "b")`）、`item_covariance`（チェーン、ドロー、2、2）を
   加える。`item_covariates=` がなければすべて `None`。`settings["item_covariates"]` は `True`。`summary()` は
   `("coef_log_a", 特徴)`、`("coef_b", 特徴)`、`("item_sd", "log_a")`、`("item_sd", "b")`、`("item_cor", "log_a~b")` を加える。
   `to_inference_data()` は `coefficients`（`covariate`、`item_parameter`）と `item_covariance`（`item_parameter`、
   `item_parameter_other`）を加える。
6. **(a) の検証（V101 a–c）。**
   - (a) スイープの*同時分布テスト*（Geweke, 2004。§43.9）。プロビットとロジット、移動ありとなし。$u_1=\log a_1$、$b_1$、
     $\theta_1$、$B_{11}$、$B_{22}$、$\Sigma_{11}$、$\Sigma_{22}$、$\Sigma_{12}$ の 1 次と 2 次のモーメントを事前分布と比べ、
     4 MCSE 以内（$\boldsymbol\Sigma$ の 2 次モーメントが存在するよう、テストでは $\nu_0=10$）。尺度移動を壊すと
     （形状のずらし）失敗しなければならない。
   - (b) *外部の事後分布*: NumPyro の NUTS（V95i と同じ）で同じモデル・事前分布。400 人、12 項目、共変量 2 つと切片、
     欠測 5%、ロジスティック。すべての $a_j$、$d_j$、係数、$\Sigma_{11},\Sigma_{22},\Sigma_{12}$ の平均と SD が差の 4 MCSE 以内、
     受検者は 4.5 以内。
   - (c) *再現*: 既知の $\mathbf B$ と $\boldsymbol\Sigma$ から生成した 2,000 人、40 項目。すべての係数が真値から事後 SD の
     3 倍以内で、$\boldsymbol\Sigma$ の各 SD の事後平均が真値の 30% 以内。
7. **母集団パラメータのリンク (b)。** $\theta^*=A\theta+B$（$A>0$）と、$\mathbf X\mathbf c=\mathbf 1$ となるベクトル $\mathbf c$
   （切片があれば $\mathbf c=\mathbf e_1$）について

   $$\mathbf B^*_{\cdot1}=\mathbf B_{\cdot1}-(\log A)\,\mathbf c,\qquad
   \mathbf B^*_{\cdot2}=A\,\mathbf B_{\cdot2}+B\,\mathbf c,\qquad
   \boldsymbol\Sigma^*=\mathbf D\boldsymbol\Sigma\mathbf D,\quad\mathbf D=\operatorname{diag}(1,A).$$

   $\boldsymbol\xi^*_j=\mathbf D\boldsymbol\xi_j+(-\log A,B)^\top$ で、$\mathbf B_\Delta=\mathbf c\,(-\log A,B)$ とおけば
   すべての項目で $(-\log A,B)^\top=\mathbf B_\Delta^\top\mathbf x_j$ だから。厳密で、リンクした項目の母集団はリンクした
   母集団に等しい。`link_population(coefficients, item_covariance, *, scale, shift, constant=None)` がドローに適用する。
   `scale` と `shift` はスカラー（リンク 1 つ）か、ドローごとに 1 つの値の配列（段階 2 のドローごとのリンク）。
   同じ写像を $(\log a,b)$ の項目のドローに適用するのが `link_items`。
8. **時期をまたぐ母集団パラメータの結合 (c)。** 時期 $m=1,\dots,M$ は、それぞれ自分のデータと項目 2 の事前分布
   （同じ共変量の定義）で推定され、項目 7 で基準の尺度にリンクされる。この項目は論文の結合（`population="periods"`）。
   複数の時期で較正した項目を時期ごとに 1 回ずつ数える（項目 13）ので、既定は項目 13 の「各項目 1 回」の母集団。
   $\boldsymbol\Sigma^*$ と項目のステップ（項目 9）は共通。
   - *係数。* 時期ごとに、リンクした $\operatorname{vec}\mathbf B$ のドローのガウス要約 $(\mathbf b_m,\mathbf V_m)$
     （標本平均と標本共分散。項目 10）。各時期の事後分布は、尤度と*基準の尺度に変換した自分の事前分布*の積である。
     事前分布 $N(\mathbf 0,\tau^{-1}\mathbf I)$ は項目 7 のアフィン写像
     $\operatorname{vec}\mathbf B^*=\mathbf T_m\operatorname{vec}\mathbf B+\mathbf t_m$ で $N(\mathbf t_m,\tau^{-1}\mathbf T_m\mathbf T_m^\top)$、
     精度 $\mathbf P_m=\tau\mathbf T_m^{-\top}\mathbf T_m^{-1}$ に移る。事前分布を 1 回だけ数えると

     $$\boldsymbol\Lambda_\beta^*=\sum_m\mathbf V_m^{-1}-\sum_m\mathbf P_m+\mathbf P_*,\qquad
     \boldsymbol\beta^*=\boldsymbol\Lambda_\beta^{*-1}\Big(\sum_m\mathbf V_m^{-1}\mathbf b_m-
     \sum_m\mathbf P_m\mathbf t_m+\mathbf P_*\mathbf t_*\Big).$$

     残す事前分布は既定で $(\mathbf t_*,\mathbf P_*)=(\mathbf 0,\tau\mathbf I)$（基準の尺度で述べた超事前分布）。恒等リンク
     （$\mathbf T_m=\mathbf I$、$\mathbf t_m=\mathbf 0$）なら論文の
     $\boldsymbol\beta^*=(\sum\mathbf V_m^{-1}-(M-1)\tau\mathbf I)^{-1}\sum\mathbf V_m^{-1}\mathbf b_m$ になる。
     **決定:** 一般形にする。論文の式は、ある時期を $A\ne1$ や $B\ne0$ でリンクすると、事前分布を違う尺度で引いてしまう。
     段階 2 のドローごとのリンクはドローで変わるので、$\mathbf T_m,\mathbf t_m$ には $(A_m,B_m)$ の事後平均を使う
     （近似であることを明記）。**$\tau$ は調整する定数ではない:** 時期の推定に使った超事前分布
     （`GibbsPriors.coefficient_sd`）で、各時期の結果から読む。時期ごとに違ってもよい。
   - *共分散。* $\boldsymbol\Sigma^*$ は、各時期の $\boldsymbol\Sigma_m$ の対数 Cholesky 計量（Lin, 2019）での重みつき
     Fréchet 平均。$\boldsymbol\Sigma_m=\mathbf L_m\mathbf L_m^\top$、重み $w_m=n_m/\sum n_m$（$n_m$ は時期 $m$ で較正した
     項目数）として
     $\mathbf L^*=\sum_mw_m\lfloor\mathbf L_m\rfloor+\exp\big(\sum_mw_m\log\mathbb D(\mathbf L_m)\big)$（狭義下三角を平均し、
     対角は対数で平均）、$\boldsymbol\Sigma^*=\mathbf L^*\mathbf L^{*\top}$。これは
     $d^2=\lVert\lfloor\mathbf L_1\rfloor-\lfloor\mathbf L_2\rfloor\rVert_F^2+\lVert\log\mathbb D(\mathbf L_1)-\log\mathbb D(\mathbf L_2)\rVert_F^2$
     として $\sum_mw_md^2(\boldsymbol\Sigma,\boldsymbol\Sigma_m)$ を最小にする（`log_cholesky_mean`）。時期ごとの
     $\boldsymbol\Sigma_m$ も、その時期のリンクしたドローの重みなしの対数 Cholesky 平均とし、両方の段で同じ規則を使う
     （決定。論文は $\boldsymbol\Sigma_m$ の推定法を述べていない）。対数 Cholesky 平均は座標の順序に依存する（Cholesky は
     置換について同変でない）。順序は $(\log a,b)$ に固定する。
   - $\boldsymbol\Omega^*=\boldsymbol\Sigma^{*-1}$、$\mathbf m^*_j=\mathbf B^{*\top}\mathbf x_j$。
9. **段階 2 とのインターフェース (d)。** 座標に依存しない 1 つの関数。段階 2 はこれを非公開で jit した
   `experimental._consensus.combine_gaussian` として持つ（§47。代数は同じだが、結合した精度が正定値でない項目は残す
   事前分布に戻し、フラグを返す）。段階 3 は `population._combine_gaussian` を通してこれを呼ぶ。この関数は入力をブロードキャストして検査する（ない欄は、段階 2 の `period_mean` と同じく NaN でよい。#331）:
   `_combine_gaussian(means, precisions, prior_means, prior_precisions, *, prior_mean, prior_precision, present=None)`。
   形は $(M,J,k)$、$(M,J,k,k)$（または項目で共通の $(M,k,k)$）、残す事前分布は $(J,k)$ / $(k,k)$。`present` $(M,J)$ は
   各時期がどの項目を較正したかを示す。返すのは

   $$\boldsymbol\Lambda_{c,j}=\sum_{m\ni j}(\boldsymbol\Lambda_{mj}-\boldsymbol\Omega_{mj})+\boldsymbol\Omega_{*j},\qquad
   \boldsymbol\mu_{c,j}=\boldsymbol\Lambda_{c,j}^{-1}\Big(\sum_{m\ni j}(\boldsymbol\Lambda_{mj}\boldsymbol\mu_{mj}-
   \boldsymbol\Omega_{mj}\mathbf m_{mj})+\boldsymbol\Omega_{*j}\mathbf m_{*j}\Big)$$

   で、$\boldsymbol\Lambda_{c,j}$ が正定値でなければ（モンテカルロ誤差や非ガウスの事後分布で起こりうる）
   `SpecificationError`。段階 2 の固定の事前分布は $\boldsymbol\Omega_{mj}=\boldsymbol\Omega_{*j}=\boldsymbol\Omega$、
   $\mathbf m_{mj}=\mathbf m_{*j}=\mathbf m$ の場合で、$\boldsymbol\Lambda_c=\sum\boldsymbol\Lambda_m-(M-1)\boldsymbol\Omega$。
   段階 3 は $\boldsymbol\Omega_{mj}=\boldsymbol\Sigma_m^{-1}$、$\mathbf m_{mj}=\mathbf B_m^\top\mathbf x_j$（基準の尺度での時期 $m$ の
   母集団）と $\boldsymbol\Omega_*=\boldsymbol\Omega^*$、$\mathbf m_{*j}=\mathbf m^*_j$ を渡す。項目 8 の係数の結合は同じ関数で
   $J=1$、$k=2p$。`consensus_population(periods, *, links=None, scales=None, shifts=None, coefficient_sd=None,
   population="items", n_iter=4000, seed=0)` が、時期ごとのドロー（項目と母集団のドロー、リンクの定数）から
   $(\boldsymbol\beta^*,\boldsymbol\Sigma^*)$ と項目の合意まで、項目 7–9 と 13 をつなぐ。項目の座標は、時期の事前分布が
   ガウスになる座標でなければならない（ここでは $(\log a,b)$）。段階 2 の独立な固定の事前分布は、$a$ の切断を除けば
   $(a,d)$ でガウスで、その選択は段階 2 のもの。
10. **論文が決めていない選択（決定）。**
    - *$\mathbf B$、$\boldsymbol\Sigma$ のリンク:* 項目 7。$(\log a,b)$ で厳密。
    - *$\tau$:* 時期の推定そのものの超事前分布を各リンクで変換したもの（項目 8）。調整しない。
    - *ドローからのモーメント:* リンクしたドローの標本平均と標本共分散（`ddof=1`）、精度は共分散の逆行列。$k$ 次元の
      ベクトルには最低 $10k$ 個のドロー（足りなければ `SpecificationError`）。少数のドローからの標本共分散の逆行列は
      $(n-1)/(n-k-2)$ 倍だけ上に偏る（Wishart）ため。縮小推定はしない。
    - *時期ごとの母集団のプラグイン:* $\mathbf m_{mj}$ はリンクした $\mathbf B$ の事後平均から、$\boldsymbol\Omega_m$ は
      リンクした $\boldsymbol\Sigma$ の対数 Cholesky 平均から。その不確かさは論文と同じく無視する。
    - *Fréchet 平均の重み:* 論文どおり、各時期が較正した項目数。
    - *座標の順序:* 項目も $\mathbf B$ の列も $(\log a,b)$。$\operatorname{vec}$ は列を積む（$\log a$ の係数が先）。
    - *時期が共有する共通項目:* 母集団では各項目を 1 回（項目 13）。論文の時期ごとの結合ではない。論文のものは
      `population="periods"` で使える。
11. **(b)–(d) の検証（V101 d–g）。**
    - (d) NumPy での代数: `link_population` は、リンクした項目パラメータの回帰に等しい（$\boldsymbol\Xi^*$ を $\mathbf X$ に
      最小二乗で回帰したものが、リンクした最小二乗の $\mathbf B$ に等しく、リンクした標本共分散が $\mathbf D\mathbf S\mathbf D$
      に等しい）ことを $10^{-12}$ で。リンクのあとに逆リンクで入力に戻る。
    - (e) `log_cholesky_mean` を、重みつき対数 Cholesky Fréchet 汎関数の直接の数値最小化と比べる（$10^{-8}$）。不変性
      （同じ行列なら自身、可換な対角行列なら対角の重みつき幾何平均）。
    - (f) `combine_gaussian` を、ガウス密度の積の直接計算と比べる（厳密なガウス: 分散既知の共役正規モデルの厳密な
      事後分布を結合すると、プールした事後分布に $10^{-12}$ で一致する）。固定の事前分布の場合。
    - (g) *シミュレーション:* 1 つのバンク、共通項目を共有する $M=3$ 時期。それぞれ階層サンプラーで別々に推定し、
      `consensus_population` で結合し、全回答をまとめた階層モデル 1 回の推定と比べる（プールした推定が、合意が近似する
      目標）。時期は、受検者の事後平均からプールした尺度にリンクする（項目 13）。$\boldsymbol\beta^*$、
      $\boldsymbol\Sigma^*$、項目の平均の差をプールした事後 SD の単位で、事後 SD の比とともに記録する。
      `population="items"` はプールした推定に一致し、論文の結合は共通項目があると過信を示すこと（項目 13）。
12. **未決。** `item_covariates=` での HMC と拡大の項目ステップ。複数群と複数因子。座標ごとに別のデザイン。項目 4.5 の
    拡張した群移動。合意でのプラグインした母集団の不確かさ。多値と 3PL のモデル。項目 9 の項目のステップはプラグインした時期の母集団を引くので、
    その不確かさと、共有する項目が各時期の母集団へ縮むことは伝わらない（項目 13）。
13. **母集団では各項目を 1 回（項目 11 g のシミュレーションで見つけた）。**
    - *二重計上。* 時期 $m$ の $\mathbf B$ の事後分布は、その時期が較正した項目から情報を得る。$M$ 時期すべてで較正した
      共通項目は $M$ 個の事後分布すべてに情報を与え、項目 8 の結合はそれらを掛けるので、その共通項目の $\mathbf B$ に
      ついての情報が $M$ 回数えられる。積を正しくする「母集団のもとで時期は独立」という仮定は、項目の集合が重ならない
      ときだけ成り立つ。測った値（項目 11 g。40 項目、共通 10 と時期ごとに固有の 10、各 800 人、プロビット）: 係数の
      事後 SD はプールした推定の 0.83–0.95（過信）、平均はプールした SD で最大 0.71 離れた。項目の集合が重ならない
      とき（共通項目なし、ほかは同じ）は結合は正しい: 比 1.02–1.08、平均は 0.30 SD 以内。
    - *方法（`population="items"`、既定）。* 項目ごとに、それを較正した時期について足し合わせた、事前分布を除いた尤度の
      正準形の要約 $\mathbf K_j=\sum_{m\ni j}(\boldsymbol\Lambda_{mj}-\boldsymbol\Omega_m)$、
      $\mathbf h_j=\sum_{m\ni j}(\boldsymbol\Lambda_{mj}\boldsymbol\mu_{mj}-\boldsymbol\Omega_m\mathbf m_{mj})$（プラグインした
      時期の母集団での項目 9 の時期ごとの項）を、正規–正規の階層モデル
      $\exp(\mathbf h_j^\top\boldsymbol\xi_j-\tfrac12\boldsymbol\xi_j^\top\mathbf K_j\boldsymbol\xi_j)$、
      $\boldsymbol\xi_j\sim N(\mathbf B^\top\mathbf x_j,\boldsymbol\Sigma)$ に、項目 2 の超事前分布を 1 回だけつけて入れる。
      `population_from_items` が $(\boldsymbol\xi,\mathbf B,\boldsymbol\Sigma)$ を NumPy のギブスで引く（$\boldsymbol\xi_j$ は
      ガウス、$\mathbf B$ と $\boldsymbol\Sigma$ は項目 4 と同じ。保存 4,000、その 4 分の 1 を捨てる。シード 0）。
      $\boldsymbol\beta^*$ とその精度は $\operatorname{vec}\mathbf B$ のドローの平均と標本共分散の逆、$\boldsymbol\Sigma^*$ は
      $\boldsymbol\Sigma$ のドローの対数 Cholesky 平均。各項目は 1 回しか入らないので重みは要らない。超事前分布は最初の
      時期のもの（`coefficient_sd=` で $\tau^{-1/2}$ を上書き）。項目 9 と同じ近似（項目ごとのガウス尤度）の 2 段目で、
      $\mathbf K_j$ が正定値でなければ `SpecificationError`。
    - *測った値*（同じシミュレーション）: 係数はプールした SD で 0.03 以内、SD の比 0.96–1.01。$\boldsymbol\Sigma^*$ の
      SD はプールしたものの 0.996 と 1.001。項目は 0.19 SD（$\log a$）と 0.10（$b$）以内、SD の比 0.95–1.18。重ならない
      集合: 係数 0.03 以内、SD の比 0.95–1.01、項目 0.13 以内。
    - *プラグインと予測の時期の事前分布。* プラグインのかわりに各時期の予測事前分布（$\mathbf B_m$ の不確かさを加えた
      時期の母集団）を引くことも試したが、両方のデザインでわずかに悪かったので採らない。
    - *比較でのリンク。* 各推定は自分の受検者で尺度を固定する（$\theta\sim N(0,1)$）ので、時期の尺度はプールした尺度と
      標本誤差だけずれる（ここでは $A_m$ 0.98–1.02、$B_m$ 最大 0.045）。恒等リンクはこれを無視し、そのずれは測りたい
      効果より大きかった。10 個の共通項目からの平均–標準偏差リンクはさらにノイズが大きかった。そこでテストは、両方の
      推定での受検者（同じ人）の事後平均から各時期をプールした尺度にリンクし、結合だけを取り出す。実際にはリンクは
      段階 2 から来る（項目 14）。
14. **ドローごとのリンクとその不確かさ（`link_periods`、`consensus_population(..., links=)`）。**
    - *何をリンクするか。* `link_periods(results)` は、段階 2 のスクリーニングとドローごとのリンク（§47.13–§47.15）から
      結合を除いたもので、`item_covariates=` の有無によらず使える。時期 $m$ のドロー $s$ には、*そのドローの*共通項目を
      基準の時期 $r$ の事後平均に合わせるリンク $(A_{ms},B_{ms})$ がつき、`consensus_population` はドロー $s$ の項目、
      $\mathbf B$、$\boldsymbol\Sigma$ をそのリンクで動かす（項目 7）。時期ごとに等間隔の `n_link_draws=1000` 個。段階 2 の
      200 より多いのは、リンクしたドローだけが要約に入るため。
    - *問題。* どの推定も自分の受検者で尺度を固定するので、その項目の誤差はすべて共通の成分（ずれと伸び）を持つ。
      ドローのリンクはこの成分を除く。基準の尺度について何も語らない時期 $m$ にとっては正しい。しかし目標も推定値で、
      その誤差はすべての時期のリンクした項目を*一緒に*動かす。項目ごとの独立な要約にはこれを置く場所がない。無視すれば
      （段階 2 の規則、§47.13）共通項目の SD が小さすぎる。時期ごとの共分散に足すか、$m$ と $r$ のドローを対にすると、
      時期ごとに独立な誤差とみなされ、平均されて消える。
    - *決定: 尺度の誤差を、基準も含めてすべての時期から除き、結合のあとに 1 回だけ足す。* 基準自身のドローを、時期 $m$ の
      共通項目と同じ基準関数で、自分の事後平均にリンクする（$(A^{(m)}_{rs},B^{(m)}_{rs})$）。基準は、この自己リンクの
      あとのドロー $\boldsymbol\xi^{\mathrm L}_{rs}$ で結合に入る（時期によって共通項目が違うときは自己リンクの平均の
      あと）。平均は全ドローの事後平均を使う。結合した項目は時期の要約について線形で、重みは
      $\mathbf W_{mj}=\boldsymbol\Lambda_{c,j}^{-1}\boldsymbol\Lambda_{mj}$。自己リンク $(A^{(m)}_{rs},B^{(m)}_{rs})$ を
      元に戻したときの $\boldsymbol\mu_{c,j}$ の変化を $\boldsymbol\delta_{msj}$ とすると

      $$\mathbf u_{sj}=\sum_{m\ne r}\mathbf W_{mj}\boldsymbol\delta_{msj}+\mathbf W_{rj}
      \boldsymbol\xi_{rsj},\qquad
      \operatorname{Cov}(\boldsymbol\xi_j)=\boldsymbol\Lambda_{c,j}^{-1}+
      \operatorname{Cov}_s(\mathbf u_{sj})-\mathbf W_{rj}\operatorname{Cov}_s
      (\boldsymbol\xi^{\mathrm L}_{rsj})\mathbf W_{rj}^\top .$$

      基準だけにある項目は自分の事後共分散に戻り、ほかの時期の項目には目標の誤差がそのまま入る。
    - *母集団。* `population="items"` では、事前分布を除いた項目の要約の同じ誤差（重み
      $\mathbf K_j^{-1}\boldsymbol\Lambda_{mj}$）を、共分散 $\boldsymbol\Sigma^*+\mathbf K_j^{-1}$ と係数の事前分布による
      一般化最小二乗で $\operatorname{vec}\mathbf B$ に伝える。`"periods"` では上の式を $\operatorname{vec}\mathbf B$ に
      直接使う。
    - *事後分布が分かる場合には厳密。* ずれだけのリンク、交換可能な $n$ 個の共通項目、項目ごとに独立な誤差と時期ごとに
      1 つの共通の誤差のもとで、この式は、時期ごとに自由なリンクを持つ同時事後分布の分散に、共通項目でも固有の項目でも
      一致する。共通項目 12、3 時期、共通の分散が項目の分散の 5 分の 1 のとき、厳密な SD に対する比（共通項目 /
      リンクした時期の固有の項目）は、目標の誤差を無視 0.75 / 0.89、時期ごとに足すか対にしたドロー 0.82 / 1.00、
      結合のあとに共通項目だけに足す 1.02 / 0.89、この項目の方法 1.00 / 1.00。
    - *プラグインのまま残るもの。* `"periods"` の事前分布の変換での平均のリンク。引き算する時期の母集団（項目 13）。
      項目のステップの $\boldsymbol\Sigma^*$ と $\boldsymbol\beta^*$。時期自身のリンクの誤差（固有の項目それぞれの SD には
      入るが、それらが共有する誤差としては係数に入らない）。スクリーニングによる共通項目の選択。
    - *不確かさがないとき。* `scales=` / `shifts=` は変わらず、何も足さない。全ドローで一定で自己リンクが恒等のリンクは、
      その定数を渡した結果と一致する（テスト済み）。
    - *検証（V101 h）。* 自由なリンクを持つ同時事後分布を直接計算できるガウスの人工例（3 時期、28 項目）: 項目の SD の比は
      0.93–1.10、平均は 0.8 SD 以内。目標の誤差を除くと共通項目の $b$ の比は 0.8 を下回る。*シミュレーション:*
      $N(0,1)$、$N(0.4,1.2^2)$、$N(-0.3,0.8^2)$ からの各 800 人の 3 時期、共通項目 10 と時期ごとに固有の 10、
      ロジスティック。目標は、時期の平均と SD を自由にした全回答の 1 つの事後分布で、受検者を積分消去した NUTS で求める
      （`validation/numpyro/v101_linked_periods_reference.py`。ギブスサンプラーは `group=` と `item_covariates=` を
      組み合わせられない）。SD の比の中央値（$\log a$ / $b$）:

      | | 共通項目 | 固有、基準 | 固有、リンクした時期 | 平均の差の最大（SD） |
      |---|---|---|---|---|
      | `links=` | 1.08 / 1.01 | 1.02 / 0.99 | 1.04 / 1.06 | 0.54 |
      | 目標の誤差を無視 | 0.86 / 0.70 | 1.02 / 0.99 | 0.96 / 0.90 | 0.52 |
      | 平均のリンクを固定の定数とする | 0.91 / 0.82 | 1.02 / 0.99 | 0.95 / 0.98 | 0.49 |

      係数: 平均は 0.16 SD 以内、SD の比は 1.00–1.19。最大は $\log a$ の切片（目標の誤差を除くと 0.76）。ドローごとの
      ロバストな曲線のリンクは $A$ を同時事後分布ほど精密に推定せず、SD がそれを示している。

      *項目 11 (g) のまとめた推定との比較*（3 時期が 1 つの母集団）: SD の比の中央値は 1.15 / 1.38（共通項目）、
      1.03 / 1.07（固有、基準）、1.09 / 1.25（固有、リンクした時期）、平均は 0.57 SD 以内。これは欠陥ではない。その推定は
      時期の尺度が同じだと知らされているが、推定したリンクはそれを知らない。受検者から求めた尺度を固定の定数として渡すと
      1.00 / 1.00、1.04 / 1.08、1.03 / 1.10 になる。したがって (g) は結合を、母集団を自由にした事後分布はリンクを確かめる。

## 50. 内部状態の詳細な報告（`verbose=`）

1. **問題。** `progress=True`（§33）は長い処理が進んでいることを、上書きする 1 行で示すだけで、記録は残らず、推定が遅い・
   収束しない*理由*はほとんど分からない（反復ごとの対数尤度の増え方、SQUAREM の安全策が働く頻度、MH-RM のゲインと採択率や
   SOMALA のステップ幅の推移、回転でどの初期値が勝ったか）。利用者は事後に `FitResult.history` を読むしかなく、回転と
   ブートストラップには何もなかった。
2. **決定: キーワード引数 `verbose: bool | int = False`** を `fit()`（BA-EM、MH-RM、SOMALA）、`bootstrap()`（と
   `FitResult.bootstrap()`）、`rotate()`（と、それに渡す `FitResult.rotate(**options)`）に足す。水準は 3 つで、どこでも同じ。
   `0`/`False` は何も出さない。`1`/`True` は段階ごとに 1 行（データとモデルの大きさ、各 EM 実行の収束・反復数・対数尤度・
   最後の変化量・安全策・時間、ウォームアップ、初期値、QMC の第 2 段階、標準誤差、MH-RM と SOMALA の設定・段階の切り替え・
   終了、ブートストラップのまとめ方と収束数、回転の基準値と局所解の数）。`2` はさらに反復ごとに 1 行（EM の反復、MH-RM の
   サイクル、SOMALA のエポックと窓の判定、回転の初期値、ブートストラップの複製）。他の値は `SpecificationError`。
   `progress` と同じく関数の引数で、`BAEM` のフィールドにはしない（推定値を変えず、`BAEM` は結果と JSON に保存される）。
   `progress` と `verbose` は独立（片方、両方、どちらもなし）。
3. **`print` ではなく `logging`。** 記録は標準の `logging` のロガー `"flexpyirt"` に、`INFO`（水準 1）と `DEBUG`（水準 2）で
   渡す。理由: 診断の出し先をライブラリが決めるべきではない。`logging` なら利用者がファイル、ノートブックのハンドラ、ジョブの
   ログに振り分け、絞り込み、書式を決められ、時刻も付けられる。pytest の `caplog` で検査できる。`logging` の欠点は、ハンドラを
   設定しないと何も出ないことで、ノートブックで `verbose=True` が効かなくなる。そこで:
   - `verbose` は記録を*作るか*を決め、ハンドラは*どこへ出すか*を決める。記録は `Logger.handle()` に渡す。これはロガー自身の
     レベルを見ない（呼び出し側が明示的に求めたため）が、ハンドラのレベルとフィルタは効く。
   - `verbose > 0` の呼び出しの間、`"flexpyirt"` ロガーにもその祖先にもハンドラがなければ、その時点の `sys.stderr` に
     `flexpyirt: <メッセージ>` を書くハンドラを呼び出しの間だけ付け、終わったら外す（入れ子や並行の呼び出しのために参照を数える。
     `capsys` や Jupyter でも捕捉される）。ログを設定した利用者には 2 重に出ない。
   - 警告は警告のまま（`warnings.warn`）。結果についての情報で、`verbose` によらず出し、既存のフィルタもそのまま効く。
4. **無効なら負担なし。** `_verbose.py` はホスト側の Python で、何もトレースしない。水準は各公開関数の `@_verbose.reports`
   デコレータが設定する `ContextVar` に置く（`verbose` はキーワード専用なので `kwargs` から取れる。渡されなければ 0 で走り、
   外側の呼び出しの報告も止める。`bootstrap()` や `dif()` などの内側の推定は何も報告しない）。内側のコードは報告のために
   デバイス配列を変換する前に `_verbose.enabled(level)` を確かめるので、`verbose=0` で増えるのは段階ごと（または Python の
   ループの反復ごと）の ContextVar の参照 1 回だけで、デバイスとの同期は起きない。EM は `lax.while_loop` の中で走り、反復ごとの
   報告は §33 の静的な `on_iteration` コールバックを使う。これは live な進捗の行（§33.8: 端末か Jupyter）があるときか
   `verbose=2` のときだけコンパイルされる。したがって水準 0 と 1 はコンパイルされるプログラムを変えない（水準 1 は各 EM 実行を、
   戻った後に `EMResult` と履歴から報告する）。`verbose=2` と live な進捗の行は同じプログラムになる（コールバックは同じ
   モジュール直下の関数）ので、両方あってもコンパイルは 1 回。端末でなければ、`verbose=2` だけがコールバックを足す。MH-RM、SOMALA、ブートストラップ、回転はもともと Python でループし、報告する値を
   （`FitResult.history` のために）ホストの float として持っている。回転の初期値ごとの反復数とブートストラップの複製ごとの値は
   水準 2 のときだけ読む。
5. **EM コールバックのスレッド。** XLA はホストコールバックを別のスレッドで実行し、そこからは `ContextVar` が見えない。そこで
   `_run_reported` は EM の表示器を登録するときに水準を束縛する。`_verbose.emitter(DEBUG, prefix)` はどのスレッドからでも
   水準 2 で出す関数を返し、水準 2 が無効なら `None`（コールバックはコンパイルされない）。表示器は前の反復の対数尤度を持ち、
   増分を表示する。
6. **進捗の行との調整。** 状態行は改行せず `\r` で終わるので、同じ端末に書いたログの行はその後ろに続いてしまう。すべての記録は
   `_progress.suspended()` の中でハンドラに渡す。状態行の書き込みと共有するモジュール直下の再入可能ロックの下で、画面上の行
   （`_progress` が追跡する）を `\r<空白>\r` で消し、記録を書き、行を描き直す（間引きで保留された状態があればそれを描く）。
   画面に状態行がなければロックを取るだけ。どのハンドラ・どのストリームでも効く。ファイルに書くハンドラには不要だが害もない。
7. **書式。** 1 記録 1 行で、手法か処理の名前で始める（`EM iter 12: ...`、`MH-RM cycle 40 (stage 3): ...`、
   `SOMALA epoch 7 (stage 2): ...`、`rotation start 2/5: ...`、`replicate 3/200: ...`）。対数尤度は小数 6 桁（`progress` の
   要約行は 4 桁のまま）、変化量は `%.3e`。EM の反復 `t` の対数尤度は、`FitResult.history` と同じくその反復に入るときの
   パラメータでの値（§4.6）。文面は安定したインターフェースではない。安定しているのは `FitResult.history`。
8. **まだ対象外。** 項目デザイン（§39）つきの `fit()` は最初の行だけ、`Quadrature.adaptive_qmc()`（§41）では何も報告しない。
   バッチ推定（§30）と、推定値・DIF・適合度の関数は `verbose` を取らない。新しい設計なしにデコレータと `_verbose.info` を
   使える。
9. **テスト。** `tests/test_verbose.py`: 水準の検査。水準 0 は記録なし、水準 1 は `INFO` だけ、水準 2 は EM の反復ごとに
   `DEBUG` が 1 つで、推定値は同じ。水準 1 は EM のコールバックを呼ばない。内側の呼び出しは報告しない。既定のハンドラは
   他に何も設定がないときだけ `stderr` に書き、終わると外れる。ログの行は状態行を消して描き直す。MH-RM、SOMALA、回転、
   ブートストラップが段階と反復を報告する。

## 51. MH-RM・SOMALA・BA-EM のパラメタの追跡（`fit(..., track="params")`）

1. **問題。** `FitResult.history` は各反復のスカラー量を持つ（§4.6、§42、§46）が、それを生んだ
   パラメタのベクトルは持たない。MH-RM や SOMALA が収束しないとき、どのパラメタがまだ動いて
   いるのか、負荷量がドリフトしているのか振動しているのか、Robbins–Monro 段階で反復値が
   どう落ち着くのかを、利用者が見られない。
2. **決定: `fit()` にキーワード `track: Literal["params"] | None = None` を足す。** 既定は
   オフ。`"params"` は、MH-RM の全サイクルと SOMALA の全エポック（バーンインを含む）の
   あとの自由パラメタのベクトル $\eta$ を、`history` の 1 行につき 1 行、同じ `iter` で
   残す。`progress` や `verbose`（§50）と同じく関数の引数であって、`MHRM`/`SOMALA` の
   フィールドではない。推定値を変えないうえ、手法は結果とその JSON に保存されるため。bool
   でなく文字列にしたのは、あとの段階（`"all"`、個人の $\theta$ を含む）を第 2 のキー
   ワードなしで足せるようにするため。
3. **最初は MH-RM と SOMALA だけにする理由。** どちらも Python のループで、サイクルまたは
   エポックごとにコンパイル済みのカーネルを 1 回呼び、そのつどスカラーをホストに移している
   （収束判定が `max_change` を要する）。$\eta$ のコピーを足しても、同期は増えず、静的な
   バッファも要らない。コストはホスト側の `n_cycles × n_free` 個の浮動小数点数（自由パラメタ
   1 500 個、5 000 サイクルで `float64` 60 MB）。BA-EM は `lax.while_loop` の中で動くので、
   トレースにはデバイス上に静的な大きさ `max_iter × n_free` のバッファが要る。それと間引き
   の方法は別の設計とする（項目 7）。それまでは `BAEM` に `track="params"` を渡すと
   `SpecificationError` を出していた。
4. **1 行の意味。** MH-RM: そのサイクルの更新後の $\eta$（同じ行の `max_change` は前の行との
   距離。最初の行は開始値からの距離で、開始値はトレースに入らない。第 3 段階の最初の行は第 2 段階の
   平均からの距離で、これも入らない）。SOMALA: そのエポックの
   最後の反復値。バッチ更新の平均でも、結果が報告する最後の数エポックの Polyak–Ruppert 平均
   （§46）でもない。平均はトレースから作れる。
5. **置き場所。** `FitResult.trace`: 列 `iter` と、自由パラメタごとに 1 列（`free_id` の順）を
   持つ `DataFrame`。`track` が `None` なら `None`。列名は、その `free_id` を持つパラメタ表の
   最初の行の `"item:param"`。ラベルが重なる（複数群）ときは `"group:item:param"`、それでも
   重なるときは末尾に `"#free_id"` を付ける。値は `parameters["estimate"]` と同じ自然尺度。
   ただし探索的な当てはめ（§41）は、`finish` が推定値に施す反転と回転の前の、サンプリング
   されたままの連鎖をトレースする。`trace` は `to_json()` で保存せず、`from_json()` のあとは
   `None`（`starts` と同じ）なので、`schema_version` は変えない。`bootstrap()` の再推定は
   トレースしない。
6. **テスト。** `tests/test_mhrm.py` と `tests/test_somala.py`: 既定ではオフ（`trace is None`）。
   `track="params"` では `history` と同じ行数、自由パラメタの列、MH-RM の最後の行が（確認的
   で反転なしの）推定値に等しいこと、同じ key で追跡の有無によらず推定値が同一であること。
   BA-EM は項目 7。
7. **BA-EM（plain EM・SQUAREM・Anderson）。**
   a. **バッファ。** `_core.em`・`squarem`・`anderson` に static な `track: bool = False` を足す。
      `track=True` のとき、`while_loop` の状態に形 `(max_iter, n_free)` の配列 `eta_hist` を
      もう 1 つ持たせ、`ll_hist` と同じ添字に書く（反復ごとに 1 行なので、`eta_hist[:n_iter]` が
      `history` と揃う）。`EMResult.eta_history` がそれを運び、オフなら `None`。`track=False`
      では状態も、したがってコンパイルされるプログラムも従来と同じ（static 引数はプログラム内の
      分岐でなく別のキャッシュキーになる）。
   b. **1 行の意味。** plain EM と SQUAREM: その反復が作った反復値（新しい $\eta$。SQUAREM は
      採択された候補で、安定化ステップのあと）。最後の行が推定値になる。Anderson: その反復で採択
      された反復値の EM 像 $F(\eta_k)$。結果が報告するのもこれ（§15.50）なので、やはり最後の行が
      推定値になる。次の E ステップが評価する加速後の反復値そのものは行にならない。棄却された
      候補は行にならない（`iter` が進まない）。`history` と同じく、行の `loglik` と `log_posterior` は
      反復に*入る*ときのパラメタでの値なので、$\eta$ の行は横の `loglik` より 1 歩先にある。
   c. **メモリの安全装置。** バッファはデバイス上の `max_iter × n_free` 個の浮動小数点数で、
      実際の反復数によらず全部を確保する。`fit` は 256 MiB を超えると `SpecificationError` を出す
      （`float64` で自由パラメタ 1 500 個なら `max_iter` が約 22 000 まで）。メッセージは調節する
      ものとして `max_iter` を挙げる。警告にすると、あとでメモリ不足で落ちるだけになる。
   d. **間引きはしない。** `track_every` は置かない。間引くと `history` と 1 行ずつ対応しなく
      なり、上の安全装置が大きさをすでに抑える。要るなら、このキーワードを変えずに別のキー
      ワードとして足せる。
   e. **対象外（拒否する）。** 経験的ヒストグラムの潜在分布（重みが $\eta$ に入らない）、
      `n_starts > 1`（開始値は `vmap` で動き、どれをトレースするかは別の問題）、適応型 QMC 求積、
      項目デザインのあるモデル（別のループ）は、`track="params"` で `SpecificationError`。
   f. **ウォームアップと低精度。** `warmup_dtype` では `float64` の走行だけをトレースする（報告
      される `history` がそれなので、ウォームアップの反復はどちらにも入らない）。`e_step_dtype` では
      低精度の走行をトレースする（`history` と同じ）。QMC の第 2 段階は第 2 段階をトレースする
      （`history` と同じ）。探索的な当てはめは、`finish` の反転の前の $\eta$ をトレースする（MH-RM
      と同じ、項目 5）。ラベルは `_trace_frame` と同じ。
   g. **テスト。** `tests/test_trace_em.py`: 既定ではオフ。オンで、plain EM・SQUAREM・Anderson の
      それぞれが `history` と同じ行数、自由パラメタの列、最後の行が推定値に等しいこと、追跡の有無で
      推定値が同一であること。拒否する組み合わせとメモリの安全装置が例外になること。

## 52. 固定項目があるのに潜在分布の積率が固定のままのときの警告（`FixedLatentWarning`）

項目パラメタを固定すると（FIPC、§14.6）、尺度は項目が決める。このとき `Normal`・`DavidianCurve`・`NormalMixture`
の参照群の平均と分散が固定のまま（既定は $N(0,1)$）だと、母集団への制約になる。`Normal.free()` を忘れると、
何の表示もなく自由な項目の推定が偏る。既定値は変えない（母集団が既知という仮定は正当であり、変えると結果が黙って
変わる）。代わりに `fit()` が警告する。

- `Model.fix()`（または `fix_from()`）で切片の 1 つが固定され、コンパイル後の表で傾きに自由なものがない項目を、
  固定項目とみなす（Rasch と PCM の傾きはモデルが固定する）。
- 固定項目が負荷する因子について、参照群の `mean` か `var`（`mean_m`、`var_m`）が自由でなければ警告する。
  最終的な表を見るので、`table=` で自由にすれば出ない。
- 調べないもの: `fix()` で何も固定していない場合（`table=` だけで固定した値を含む）、制約が自動で外れる
  `EmpiricalHistogram`（§15.34）、積率を自由にできないバイファクターと two-tier、探索的モデル、位置の
  パラメタ化が異なる潜在回帰と項目デザイン。焦点群も調べない。
- 専用のクラスにして、制約を意図している利用者が抑止できるようにする。

## 53. 群の潜在分布への事前分布: 平均と共分散に独立（MAP。段階 1 は実装済み）

小さい群や共通項目の少ない群では、$(\boldsymbol\mu_g,\boldsymbol\Sigma_g)$ の最尤推定が不安定になる。§4.7 は潜在分布
パラメタへの事前分布を対象外としていた。ここでは BA-EM の MAP に、群ごとの平均の正規事前分布と、共分散の逆ウィシャート
（IW）事前分布を、互いに**独立**なものとして加える。対象は推定値（事後モード）で、事後平均は今の Gibbs サンプラー
（§43.13）が与える。

1. **先行研究。** 多群の BA-EM で $(\boldsymbol\mu_g,\boldsymbol\Sigma_g)$ に事前分布を置く MAP をそのまま扱った論文は、
   調べた範囲では見つかっていない。根拠は次を合わせたものである。
   - *EM での事後モード:* Mislevy (1986) は、項目と受検者の両方の母集団に 2 段階の事前分布を置いて EM で事後モードを
     求める（受検者側はディリクレ–正規–逆ガンマ）。所属が既知の複数の群は扱わない。
   - *独立な正規 × IW:* Huo et al. (2015) は、多群の多次元 IRT で $\boldsymbol\mu_g$ に多変量正規、
     $\boldsymbol\Sigma_g$ に IW を別々に置き、アンカー群の平均を 0、分散を 1 に固定する。推定は MCMC。
   - *共役な NIW:* Béguin & Glas (1998, 2001)、1 次元では Azevedo, Andrade & Fox (2012)。推定は Gibbs / MCMC。
   - **決定（2026-12-23、オーナー）: NIW ではなく独立な形にする。** NIW は $\boldsymbol\mu$ の事前分散が
     $\boldsymbol\Sigma_g/\kappa_0$ に比例し、平均と共分散の強さを別々に決められない。独立なら、平均には置かずに分散
     だけを安定させることもできる。共役性を失う代償は、M-step が Newton なので（項目 5）ない。
2. **事前分布。** 次元 $p$ の群 $g$ について
   $$\mu_{gm}\sim N(m_m,s_m^2)\ (m=1,\dots,p),\qquad \boldsymbol\Sigma_g\sim\mathcal{IW}(\nu_0,\boldsymbol\Lambda_0),
   \qquad \pi(\boldsymbol\mu_g,\boldsymbol\Sigma_g)=\pi(\boldsymbol\mu_g)\,\pi(\boldsymbol\Sigma_g),$$
   $$\log\pi(\boldsymbol\Sigma)=-\tfrac{\nu_0+p+1}{2}\log|\boldsymbol\Sigma|
   -\tfrac12\operatorname{tr}(\boldsymbol\Lambda_0\boldsymbol\Sigma^{-1})+c.$$
   $\nu_0>p-1$ と $\boldsymbol\Lambda_0$ 正定値を要求する（正則な事前分布だけを受け付ける）。正規化定数も含めて評価し、
   `log_posterior` を既存の事前分布と同じ意味にする。どちらか一方だけを置いてもよく、置かない側は最尤と同じ扱いになる。
   $p=1$ では $\sigma^2\sim\mathcal{IG}(\nu_0/2,\Lambda_0/2)$。平均の事前分布は因子間でも独立とする。
3. **モードの尺度。** 密度は $(\boldsymbol\mu,\boldsymbol\Sigma)$ に関するもので、その**同時**モードを取る。表の座標は
   分散と相関（§15.30）だが、同じ密度を $\boldsymbol\Sigma(\mathbf v,\boldsymbol\rho)$ で評価し、Jacobian は入れない
   （§4.7 と同じ規則）。$\sigma$ や $\log\sigma^2$ の密度のモードとは値が違う。
4. **完全データのモード（検算用）。** E-step の期待度数から、群の重みの和 $N_g$、平均 $\bar{\boldsymbol\theta}_g$、
   $\bar{\boldsymbol\theta}_g$ まわりの期待平方和積和 $\mathbf S_g$（個人の事後分散を含む）を取る。連続な正規分布では、
   $\mathbf V_0=\operatorname{diag}(s_m^2)$ として、同時モードは次の 2 式を同時に満たす。
   $$\boldsymbol\mu_g=(\mathbf V_0^{-1}+N_g\boldsymbol\Sigma_g^{-1})^{-1}
   (\mathbf V_0^{-1}\mathbf m+N_g\boldsymbol\Sigma_g^{-1}\bar{\boldsymbol\theta}_g),$$
   $$\boldsymbol\Sigma_g=\frac{\boldsymbol\Lambda_0+\mathbf S_g
   +N_g(\bar{\boldsymbol\theta}_g-\boldsymbol\mu_g)(\bar{\boldsymbol\theta}_g-\boldsymbol\mu_g)^\top}{N_g+\nu_0+p+1}.$$
   - それぞれは条件つきで閉じているが、互いに依存するので 1 回では解けない（交互に反復する）。
   - 分母は $N_g+\nu_0+p+1$。NIW の $N_g+\nu_0+p+2$（Mislevy, 1986, 式 26）と違うのは、$\boldsymbol\mu$ の事前分布が
     $|\boldsymbol\Sigma|^{-1/2}$ を持たないため。式を取り違えないこと。
   - Mislevy (1986) の受検者側の分散の更新の分母 $N+(v/2+1)$ も使わない。印刷された $-(v/2+1)\log\sigma$ からは
     導けるが、$\sigma^2$ の逆ガンマの密度と整合しない（誤植か意図的かは不明）。
   - 最尤に戻るのは $s_m\to\infty$、$\boldsymbol\Lambda_0=\mathbf 0$、$\nu_0=-(p+1)$ のときで、$\nu_0=0$ ではない。
     非正則なので受け付けない。
   - 目的関数は凹とは限らない。$p=1$ で $\sigma^2$ を消去すると停留点は $\mu$ の 3 次方程式の根で、事前平均とデータが
     極端に食い違うと局所モードが 2 つできる（例: $N=30$、群内分散 0.5、$s=0.5$、$w=5$ で標本平均が 6）。通常の設定では
     1 つ。§4.6 の収束判定は局所解を見分けないので、文書に書く。
5. **M-step。決定: 既存の Newton に対数事前分布を足す。** `solve_group` の目的関数を
   $Q_g^{\mathrm{lat}}+\log\pi(\boldsymbol\mu_g)+\log\pi(\boldsymbol\Sigma_g)$ にする。項目 4 の交互更新は使わない。
   1 回の閉形式ではないうえ、`fit()` の潜在分布は格子上で正規化されているので（§4.4）、厳密な最大値でもない。Newton なら
   直線探索が対数事後の単調性を保ち、平均か分散だけが自由な群・片方だけの事前分布・$p\ge2$ が同じコードで動く。試算
   （項目既知の 2PL 10 項目、$p=1$、$\mu\sim N(0,1)$、`from_mode(1.0, weight=5)`）:

   | 条件 | 格子の対数事後の直接最大化 $(\mu,\sigma^2)$ | 項目 4 の交互更新による EM |
   |---|---|---|
   | $\pm6$・61 点、$N=30$ | (0.67047, 1.46330) | (0.67044, 1.46309) |
   | $\pm6$・61 点、$N=500$ | (0.56928, 1.38543) | (0.56927, 1.38532) |
   | $\pm4$・31 点、$N=500$、真値 $(1.5,1.5^2)$ | (1.825, 2.683) | (1.480, 1.682) |
6. **Core。**
   - **平均（$p$ によらない）と、$p=1$ の分散は、既存の `PriorBlock` で表せる**（自由パラメタごとに独立。§15.16）。
     平均は既存の `NormalPrior`、分散は `eval_log_prior` に種類を 1 つ足す（パラメタ $\nu_0,\Lambda_0$ の逆ガンマ）。
     `log_prior`・SQUAREM・観測情報行列・Oakes の対角の 2 階微分・プロファイル尤度の `own_log_prior`・`_batch.py` は
     そのまま使える。変えるのは、表の検査で拒否している箇所と、潜在分布の M-step に事前分布を渡す箇所である。
   - **$p\ge2$ の共分散**は分散と相関の同時分布なので、`CompiledProblem` に `CovariancePriorBlock`（群ごとの有効
     フラグ、$\nu_0$、$\boldsymbol\Lambda_0$）を加え、固定値を含む展開後の $\boldsymbol\Sigma_g$ で評価する。
     - Oakes の情報行列と `se="sandwich"` を同時に求める経路は、事前分布の 2 階微分を**対角**と仮定している
       （`jnp.diag(d2_prior)` の 2 か所）。分散と相関の交差微分を群のブロックとして足す。忘れると SE だけが黙って誤る。
     - 一部だけが自由な $\boldsymbol\Sigma_g$（`correlated=False` など）では、固定した値を与えた条件つきの事前分布に
       なる。すべて固定なら無効。
     - プロファイル尤度では、このブロックは固定値でも評価されるので `own_log_prior` の補正を足さない（二重に数える）。
   - 固定パラメタは今までどおり事前分布を無視する。基準群を $N(\mathbf 0,\mathbf I)$ に固定すれば、事前分布は掛からない。
7. **API。** メソッド名 `latent_prior` は決定（2026-12-23、オーナー）。
   ```python
   model = (
       Model.uniform(TwoPL(), items=items)
       .with_groups(ref=Normal.standard(), focal=Normal.free())
       .equal_across_groups(...)
       .latent_prior(
           mean=NormalPrior(0.0, 1.0),
           covariance=InverseWishartPrior.from_mode(1.0, weight=5.0),
       )  # groups=("focal",) で群を選べる
   )
   ```
   - `latent_prior(*, mean=None, covariance=None, groups=None)`。`mean` と `covariance` の少なくとも一方が必要。
     `mean` は `NormalPrior`（全因子に共通）か、因子名から `NormalPrior` への写像。`groups` の既定は全群。群ごとに違う
     事前分布は、呼び出しを重ねて指定する（後の指定が、指定した側だけを上書きする）。単一群のモデルでも使える。
   - `InverseWishartPrior(df, scale)`（$\nu_0,\boldsymbol\Lambda_0$）。$p=1$ はスカラー、$p\ge2$ は $p\times p$（段階 1 は
     スカラーだけ）。**既定の強さは置かない**（結果を左右する選択なので、利用者が決める）。
   - `InverseWishartPrior.from_mode(covariance, *, weight)` は $\nu_0=w-p-1$、$\boldsymbol\Lambda_0=w\mathbf V$ とし、
     モードを $\mathbf V$ にする。$w$ 人分の情報として効く。正則であるには $w>2p$ が要る。$\boldsymbol\Lambda_0$ を直接
     指定すると、$\boldsymbol\Lambda_0=\mathbf I$ のモードが $\mathbf I/(\nu_0+p+1)$ になる（$p=1$、$\nu_0=4$ なら分散
     1/6）という間違いが起きやすい。
   - `Model.prior(param=...)` は今までどおり項目だけで、潜在分布の名前にはこのメソッドを案内する。
   - パラメタの表では、`mean` の行に `NormalPrior`、`var` の行に `InverseWishartPrior` を入れる。$p\ge2$ では群の
     `var_*` と `cor_*` の全行に同じオブジェクトを入れ、食い違えば `SpecificationError`。`_has_priors`・AIC / BIC の
     警告・`summary()` の「MAP」表示・DIF と尤度比検定の扱いは、この列を見ているので追従する。
   - 潜在分布の行を共有する群（同じ `free_id`）は値が 1 つなので、事前分布も 1 つ。§4.4 のまとめて解く Newton が、異なる
     自由パラメタごとに対数事前密度を 1 回だけ足すので、重み $w$ は共有する群の全体で $w$ 人分になる。共有する行の事前分布は
     同じでなければならず、一部の行だけに付けると項目パラメタと同じく `SpecificationError`（§16.1）。（最初の版は群ごとに
     解いていたため拒否していた。#378 の修正後に外した。）
   - JSON に `InverseWishartPrior` を加え、`schema_version` を 22 に上げる（旧版も読める）。
8. **範囲。** 格子を使う BA-EM（EM、SQUAREM、Anderson 加速）の `Normal`。$p=1$ と、`with_factors`（$p\ge2$）。次は
   `SpecificationError`: `EmpiricalHistogram`・`DavidianCurve`・`NormalMixture`、バイファクターと two-tier、探索的モデル、
   潜在回帰（事前分布が条件つきの母集団に掛かり、M-step も別）、コピュラ、項目デザイン、適応型 QMC、MH-RM と SOMALA
   （事前分布が未対応）。
9. **統計的な性質。** 平均の事前分布は、群の差を $\mathbf m$ の方へ縮める。試算（2PL 10 項目、項目既知、真値
   $N(0.5,1.2^2)$、$\mu\sim N(0,s^2)$、`from_mode(1.0, weight=w)`、200 反復）の RMSE:

   | $N_g$ | 最尤 $\mu$ / $\sigma^2$ | $s=1,\ w=5$ | $s=0.5,\ w=8$ |
   |---|---|---|---|
   | 10 | 0.484 / 1.269 | 0.390 / 0.524 | 0.328 / 0.446 |
   | 30 | 0.259 / 0.572 | 0.235 / 0.423 | 0.212 / 0.389 |
   | 100 | 0.137 / 0.290 | 0.134 / 0.272 | 0.131 / 0.267 |

   $N_g=10$ の $\mu$ の偏りは $+0.040$ から $-0.053$、$-0.182$ に、$\sigma^2$ の偏りは $+0.139$ から $-0.233$、$-0.286$ に
   動く。得をするのは小さい群で、主に分散である。真値が事前分布の中心から遠ければ損をする。群の差そのものが関心の
   ときは、`mean` を置かないか、強さを変えた感度分析を勧める（利用者向けの文書に書く）。
10. **検証（V106）。** この MAP を与える外部の実装は確認できていない。参照は独立した NumPy / SciPy の
    実装とする。
    - (a) IW の密度を `scipy.stats.invwishart` と比べる（$p=1,2,3$）。
    - (b) 完全データの同時モードが項目 4 の 2 式を満たし、事前分布だけのモードが `from_mode` の $\mathbf V$ になる
      （分散・相関の座標で数値最大化。設計時の試算では、$p=1,2,3$ で差が $10^{-7}$ と $3\times10^{-7}$ 以下）。
    - (c) `fit()` の推定値が、NumPy で書いた格子の対数事後の直接最大化に一致する（$p=1$ と 2、項目も自由、平均だけ・
      共分散だけ・両方）。
    - (d) Oakes の SE が観測情報行列の SE と一致する。$p\ge2$ で交差微分を落とすと失敗することも確かめる。
    - (e) 最尤推定値を中心（平均は正規の平均、分散は `from_mode` のモード）にした強い事前分布が、推定値を変えない。
      事前分布の勾配がそこで 0 になるため。項目 4 の非正則な極限は、正規化定数が発散するのでテストに使わない。
    - (f) 対数事後が単調で、EM・SQUAREM・Anderson 加速が同じ値に収束する。
    - (g) プロファイル尤度の区間、JSON の往復、表の検査、範囲外のモデルのエラー。
11. **段階。** (1) $p=1$ と、$p\ge2$ の平均: 既存の `PriorBlock` の範囲（**実装済み**）。(2) $p\ge2$: `CovariancePriorBlock`。API は最初から両方の形で
    決めておき、段階 1 では $p\ge2$ の `covariance` を `SpecificationError` にする。(3) 要望があれば適応型 QMC と潜在回帰。
12. **未決事項。**
    - (a) `from_mode` と `weight` の名前。
    - (b) $p=1$ の分散に、Gibbs サンプラーと同じ $\sigma_g$ の切断正規の事前分布も選べるようにするか。平均の事前分布は
      すでに同じ形なので、これがあれば両者の事前分布がそろい、大標本の一致（§43.20）を小さい群の近くまで調べられる。
      第 1 段階には入れない。
    - (c) Bock & Zimowski (1997) は本文を未確認。多群 EM の更新式の出典として引くなら、先に確認する。

## 54. 周辺尤度によるモデル評価指標（#400。段階 1・2・3a は実装済み）

2 段階に分ける。**段階 1**（実装済み）は周辺最尤推定で、人ごとの対数周辺尤度と、その和から計算する情報量規準を
扱う。**段階 2**（実装済み。§54.5、§54.7）は、同じ人ごとの量を事後ドローで評価して、`flexpyirt.experimental` の
Gibbs サンプラーの WAIC と PSIS-LOO を計算する。§54.9 は、さらに加える規準（DIC、WBIC、ブリッジサンプリングによる
周辺尤度、モデルの重み）を調べたものである。そのうち**段階 3a**（周辺 DIC、elpd の差、モデルの重み、パレート
$\hat k$ の閾値）は実装済み（§54.9.10）。残りは提案で、実装していない。

### 54.1 周辺尤度を使う理由

潜在変数モデルでは、受検者 $i$ の尤度が 2 つある。条件付き尤度 $p(\mathbf y_i\mid\theta_i,\boldsymbol\eta)$ と、
周辺尤度

$$
p(\mathbf y_i\mid\boldsymbol\eta)=\int p(\mathbf y_i\mid\theta,\boldsymbol\eta)\,g(\theta\mid\boldsymbol\eta)\,d\theta
$$

である。条件付き尤度から作った指標は、**同じ受検者**の新しい回答への予測を測る。実効パラメタ数は $N$ とともに
増え、PSIS-LOO の Pareto $\hat k$ も悪くなる。**新しい受検者**への予測を評価するには周辺尤度が要る
（Merkle, Furr & Rabe-Hesketh, 2019。Luo et al., 2026 は #400 の要約による）。そこで flexpyirt の指標はすべて
周辺尤度を使い、保存した $\theta_i$ から指標を計算する関数は作らない。

### 54.2 カーネル: `_core.pattern_loglik`

```python
def pattern_loglik(prob, eta, *, nodes=None, node_log_base=None) -> Array  # (P,)
```

$$
\ell_p(\boldsymbol\eta)=\log\sum_q w_{g(p)q}(\boldsymbol\eta)\prod_jP_j(y_{pj}\mid\boldsymbol\theta_q,\boldsymbol\eta)
$$

`_log_joint`（§4.2）の行ごとの `logsumexp` で、コンパイル後のパターンごとに 1 つの値を返す。
`marginal_loglik` はこの関数の $\sum_pc_p\ell_p$ になった（演算は以前と同じなので、数値は変わらない）。

- 純粋関数で jit できる。`eta` に依存する Python の分岐がないので、パラメタベクトルを積んで `jax.vmap` すれば、
  段階 2 で使う $S\times P$ 行列になる。
- `nodes`（`prob.nodes` と同じ `(Q, D)`。1 因子なら `(Q,)` でもよい）と
  `node_log_base`（`(Q,)`、§15.44。等間隔格子では 0）で、コンパイル済みの問題の格子を置き換える。2 つは同時に渡す。
  潜在分布の重みは、推定のときと同じく、渡された格子の上で評価して正規化する（§4.9）。
- 経験ヒストグラム（重みが推定時の格子にしかない）と、バイファクター・two-tier（格子が次元縮約の中にある。§17.1）
  では、別の格子を受け付けない（`ValueError`。コアでのプログラムの誤り）。
- パディング行（度数 0）の値は、有限だが意味を持たない。呼び出し側は実在するパターンだけを参照する。

### 54.3 結果層: `FitResult.person_loglik`

```python
FitResult.person_loglik(data, *, group=None, covariates=None, item_names=None) -> np.ndarray  # (N,)
```

要素 $i$ は、`data` の行 $i$ の $\log p(\mathbf y_i\mid\hat{\boldsymbol\eta})$。コンパイル後のパターンでカーネルを
計算し、コンパイラの `inverse` で行に戻す。

決めたこと:

1. **名前。** `person_loglik`。`person_fit` と並ぶ。`loglik` は API がすでに使っている名前（`FitResult.loglik`）。
   mirt には同種の関数がないので、対応させる mirt の名前はない。
2. **`data` は引数。** `FitResult` は回答データを持たない（`score`・`item_fit`・`m2` と同じ）。推定に使ったデータを
   渡せば和が `loglik` に一致し、別の受検者を渡せば、推定済みモデルの下での対数予測密度になる。
3. **多母集団。** 各受検者を自分の群の潜在分布で積分する。`score` と同じく `group=` が必須。
4. **経験ヒストグラム。** 推定時の格子上の推定重みを $w_{gq}$ に使う。
5. **潜在回帰。** `covariates=` が必須。受検者 $i$ の事前分布は、推定のときと同じく、格子上で正規化した
   $N(\mu_g+\mathbf x_i^\top\boldsymbol\beta,\sigma_g^2)$（§34）。値は
   $\log p(\mathbf y_i\mid\mathbf x_i,\hat{\boldsymbol\eta})$ で、共変量が分かっている新しい受検者への予測にあたる。
6. **標本ウェイト。** ベクトルには重みを掛けない。要素 $i$ は、重みによらず受検者 $i$ の対数周辺尤度で、
   $\ell=\sum_iw_i\ell_i$ が成り立つ（§17.4）。メソッドは `weights=` を取らない。重み 0 の行も、推定には
   使われていないが値を持つ。
7. **すべて欠測の行。** 値は $\log\sum_qw_{gq}=0$。この行は情報を持たず、`loglik` にも寄与しない。NaN には
   しないので、和をとるときに特別な扱いは要らない。
8. **固定の準モンテカルロ格子（`Quadrature.qmc`）。** 結果が最後の段階の点と提案分布を持っているので、格子を
   再現でき、和は `loglik` に一致する。
9. **適応型 QMC（`Quadrature.adaptive_qmc`）。** まだ対応しない（`SpecificationError`）。パターンごとに節点が
   異なり（§42.5）、`_adaptive` のブロックは行へ戻す添字を持っていない。
10. **MH-RM と SOMALA。** 結果が持つ求積で評価する。これは `loglik="quadrature"` が使った求積で、このとき和は
    `loglik` に一致する。`loglik="importance"` では報告される `loglik` がモンテカルロ推定値、`loglik=None` では
    NaN なので、ベクトル（求積による値）の和は報告値と一致するとは限らない。因子数に対して格子が大きすぎる
    ときは、`score` と同じくコンパイラが例外を出す。
11. **MAP 推定。** ベクトルは MAP 推定値での尤度で、事前分布を含まない（`loglik` と同じ）。警告は出さない。
    警告は、尤度の最大点を前提とする情報量規準の側のもの。
12. **回転後の結果**（§41.7）は尤度が同じ。`score` と同じように使える。
13. **精度。** ほかの推定後メソッドと同じく `@full_precision`（§44）。
14. **保存しない。** ベクトルは呼ばれたときに計算する。JSON のスキーマは変えない。

### 54.4 情報量規準

`_criteria.information_criteria(loglik, k, n)` を唯一の定義にする（`_dif` から移した。`compare_fits`・
`FitResult.dif()`・`FitResult` のプロパティが使う）。

$$
\mathrm{AIC}=-2\ell+2k,\quad \mathrm{SABIC}=-2\ell+k\log\frac{N+2}{24},\quad
\mathrm{HQ}=-2\ell+2k\log\log N,\quad \mathrm{BIC}=-2\ell+k\log N
$$

（Akaike, 1974; Sclove, 1987; Hannan & Quinn, 1979; Schwarz, 1978。mirt の定義、§16.2）

- `aic`・`bic` に加えて `FitResult.sabic` と `FitResult.hq` を追加する。1 つの推定結果から、`compare_fits` の
  1 行と同じ 4 つの値が得られる。
- $k$ は `n_params`。等値制約をまとめたあとの自由パラメタ数で、経験ヒストグラムの重みは §4.8・§15.35 のとおりに
  数え、項目デザインでは、それが決める項目パラメタの代わりに係数を数える（§39）。
- $N$ は `n_obs`。標本ウェイトつきの推定では、BIC と同じく SABIC と HQ にもウェイトの和を使う（§17.4）。
- 4 つとも、MAP 推定では `FlexpyirtWarning` を出す。尤度を最大点ではなく事後モードで評価しているため。

### 54.5 段階 2: Gibbs サンプラーのドロー × 人の行列

```python
GibbsResult.person_loglik(data, *, group=None, quadrature=None, batch_size=None) -> np.ndarray
# (n_chains, n_draws, n_persons)
```

$$
\ell_{si}=\log\sum_qw_{g(i)q}(\boldsymbol\eta^{(s)})\prod_jP_j(y_{ij}\mid\boldsymbol\theta_q,\boldsymbol\eta^{(s)})
$$

$\boldsymbol\eta^{(s)}$ は構造パラメタの $s$ 番目のドロー。項目パラメタと、サンプラーが引く場合は Rasch モデルの潜在 SD、
群の平均と SD、因子間相関を含む。個人パラメタは積分消去するので、保存した $\theta_i$ のドロー（`store_theta=True`）は
使わない（§54.1）。条件付き尤度を返す関数は用意しない。

**ドローをカーネルに渡す方法。** `experimental/_loglik.py` が結果から Spec 層の `Model` を作り、
`FitResult.person_loglik` と同じようにデータとコンパイルし、各ドローをその問題の `eta` として書き、
`_core.pattern_loglik` をドロー方向に写す。求積、欠測の扱い、パターン圧縮、群ブロックは BA-EM のものをそのまま使い、
段階 1 のコードは変えない。

1. **結果が返すパラメタは、コンパイル済み問題ですべて自由にする。** 項目パラメタはすべて自由にし（確認的パターンが 0 に
   固定する傾きと、1 に固定する Rasch の傾きも含む。結果はこれらを定数のドローとして持つ）、`free_id` は
   （項目, パラメタ）ごとに 1 つで群の間で共有する。潜在分布のパラメタも全群で自由にする（参照群の 0 と 1 も含む）。
   固定のままにするのは 3PL の上側漸近線 `u`（1）だけ。こうすると `free_index` から `eta` を埋める規則が 1 つで済み、
   サンプラーごとに何が固定かを場合分けしなくてよい。表は `build_table` で作り、検証しない。何も推定しないので、
   識別性は関係しない（因子のあるモデルのパターンは全項目が全因子に負荷する形にする）。
2. **モデル。**

   | サンプラー | コンパイル済み問題の項目モデル | 潜在分布 |
   |---|---|---|
   | `gibbs_logistic_2pl` | `TwoPL` | $N(0,1)$ |
   | `gibbs_logistic_rasch` | `TwoPL`（傾きは `result.a` の 1） | $N(0,\tau^2)$、`latent_sd` |
   | `gibbs_logistic_3pl` | `ThreePL` | $N(0,1)$ |
   | `gibbs_probit_2pl` | プロビット 2PL（下記） | $N(0,1)$ |
   | `gibbs_probit_3pl` | プロビット 3PL | $N(0,1)$ |
   | `gibbs_probit_graded` | プロビット段階反応。カテゴリ数ごとに 1 ファミリー | $N(0,1)$ |

   `group=` があるときは、各群が `group_mean` と `group_sd` の $N(\mu_g,\sigma_g^2)$ を持つ（`factors=` があれば因子ごと）。
   `factors=` があるときは潜在分布が多変量正規で、相関は `factor_correlation`（`None` なら 0。群があれば群ごとに 1 つの行列）。
   Core に渡す分散は SD の 2 乗。
3. **正規累積の項目カーネル。** Core のカーネルはロジスティックである。`_loglik.py` に、§20 の契約に従う非公開の項目モデルを
   3 つ定義する。`TwoPL`・`ThreePL`・`GRM` のサブクラスで、カーネルの `log_sigmoid` を `log_ndtr` に置き換える:
   $\Phi(\mathbf a^\top\boldsymbol\theta+d)$、$g+(1-g)\Phi(\cdot)$、$P(y\ge k)=\Phi(\mathbf a^\top\boldsymbol\theta+d_k)$。
   公開せず、JSON にも登録しない（これらを BA-EM で推定することは照合していない）。組み込みの型そのものではなく
   サブクラスなので、§4.2 のランク $D$ 分解（ロジットを仮定する）は適用されない。
4. **階層的な項目事前分布**（`item_covariates=`、§49）は項目の事前分布だけを変え、尤度は同じなので、その結果も対象にする。
   `ConsensusResult` と `population` の結果は `GibbsResult` ではないので対象外。
5. **探索的モデル**（`factors=K`）。結果は各ドローの回転後の傾きと、斜交回転なら因子間相関を持つ。周辺尤度は回転で
   変わらないので、回転後の組がそのドローの尤度を与える。対象にする。`rotation="none"` では因子は直交。
6. **`data` は引数にする。** `FitResult.person_loglik` と同じ（§54.3 の決定 2）。`GibbsResult` は反応データを持たない。
   別の受検者を渡すと、各ドローでの対数予測密度になる。DataFrame は項目名で、配列は位置で対応させる。`group=` は結果に
   群があるときだけ必須で、ラベルは実行時のもの（ラベルは `str(label)` という名前の群に属する。§15.57）。
7. **格子。** `quadrature=` は `Quadrature.equispaced()` か `Quadrature.gauss_hermite()`。既定は
   `Quadrature.default(n_factors)`（61 点、31² 点、15³ 点）。格子は固定で、各ドローの潜在分布の重みを格子上で正規化する
   （§4.9。推定のときと同じ）。要素ごとの誤差の実測値（V110）: 潜在 SD が 1 なら、1 次元の既定の格子はずっと細かい格子から
   $10^{-7}$ 以内（$[-6,6]$ の外の確率）。潜在 SD が 1.4（Rasch）だと約 $10^{-5}$ なので、潜在 SD や群の平均が基準の尺度から
   大きく離れる場合は `bounds` を広げる（`fit()` と同じく利用者が選ぶ）。2 因子の既定の格子（1 次元あたり 31 点）は約
   $10^{-4}$。Gauss–Hermite はここでは固定で、人ごとに適応させないので、傾きの大きい項目には多くの点が要る（21 点で
   $10^{-3}$ 超、61 点で $10^{-5}$ 未満）。等間隔の既定のほうがよい。準モンテカルロの格子は `SpecificationError` で断る。
8. **因子数。** 直積格子は 3 因子まで（`MAX_FACTORS`）。それより多い結果は `SpecificationError`。1 ドローあたりの
   計算量は $P\cdot Q^D$ で、3 因子の既定（3,375 点）は 1 因子の約 55 倍。
9. **メモリ。** $S\times P\times Q$ の配列は作らない。`jax.lax.map(..., batch_size=B)` で $B$ ドローずつ評価する
   （バッチの中は `vmap`）。ピークは約 $4\cdot B\cdot P\cdot Q$ 個の浮動小数点数（項目の部分、重みを足したもの、
   `logsumexp` の一時配列）。$P\le N$ は相異なる反応パターンの数（パディング後。§5）。既定の $B$ はこれを 256 MiB
   （`_loglik.BATCH_BYTES`）に収める。$N=P=2000$、$Q=61$、float64 なら $B=68$ で、4 チェーン × 1000 ドローは 59 バッチ。
   `batch_size=` で変えられる。結果は丸め誤差を除いてバッチの大きさによらない。返す行列は $S\cdot N$ 個の
   浮動小数点数（この例で 64 MB）で、この大きさの配列はこれだけである。
10. **精度**は JAX のフラグに従う（§44）。他の公開関数と同じく `@full_precision` と `check_precision()` を使う。
11. **試験的機能の警告は出さない。** このメソッドは尤度を評価するだけで、警告はサンプラーが出している。

**適応型の格子（未決）。** issue にある「$\theta_i$ のドローで格子を人ごとに中心化・スケーリングする」方式は実装していない。
人ごとの節点が要るが、`pattern_loglik` がそれを扱えるのは `_adaptive` のブロック経由だけで（§42.5、§54.3 の決定 9）、
行列が `store_theta` に依存することにもなる。固定の既定格子では 1 次元の積分の誤差は 1 人あたり約 $10^{-7}$ で（決定 7）、
どの規準のモンテカルロ誤差よりずっと小さい。適応型の格子が効くのは 2〜3 因子（既定の格子で 1 人あたり約 $10^{-4}$）で、
issue の「後回し」の項目と一緒に扱う。

### 54.6 検証（V109）

- ベクトルを、独立に書いた NumPy の求積と照合する（欠測のある 2PL、2 群の 2PL、経験ヒストグラム、潜在回帰、
  標本ウェイトつきの推定）。和（ウェイトがあれば重みつき）を `FitResult.loglik` と照合する。GRM、2 因子、
  MAP 推定でも確かめる。
- パラメタを固定した 1 次元 2PL で、求積点数を増やすと周辺対数尤度が収束する（厳密な積分
  `scipy.integrate.quad` との誤差が、点を増やすたびに小さくなる）。
- 1 つの推定結果の `loglik`・`aic`・`sabic`・`hq`・`bic` を、mirt の `anova()` と照合する（V54 の参照値。
  2 値、多値、2 群）。

### 54.7 段階 2: WAIC と PSIS-LOO

```python
flexpyirt.experimental.waic(log_likelihood) -> WaicResult
flexpyirt.experimental.psis_loo(log_likelihood, *, relative_efficiency=None) -> PsisLooResult
GibbsResult.to_inference_data(data=None, *, group=None, quadrature=None, batch_size=None)
```

`log_likelihood` は `person_loglik` の `(n_chains, n_draws, n_persons)` の配列（この形の配列なら何でも受け付ける。
関数は IRT について何も知らない）。どちらも NumPy だけで計算し、ArviZ は任意依存のままにする。

- **WAIC**（Watanabe, 2010; Gelman, Hwang & Vehtari, 2014）:
  $\mathrm{lppd}_i=\log\frac1S\sum_se^{\ell_{si}}$、$p_{\mathrm{WAIC},i}=\operatorname{Var}_s(\ell_{si})$（不偏分散、$S-1$）、
  $\widehat{\mathrm{elpd}}_i=\mathrm{lppd}_i-p_{\mathrm{WAIC},i}$、$\mathrm{WAIC}=-2\sum_i\widehat{\mathrm{elpd}}_i$。
- **PSIS-LOO**（Vehtari, Gelman & Gabry, 2017; Vehtari, Simpson, Gelman, Yao & Gabry, 2024）。人ごとに重要度比
  $r_s=e^{-\ell_{si}}$ を取り、大きいほうから $M=\min(\lceil0.2S\rceil,\lceil3\sqrt{S/r_\text{eff}}\rceil)$ 個を、それらに
  当てはめた一般化パレート分布（Zhang & Stephens, 2009。$\hat k$ には Vehtari らの弱情報事前分布）の順序統計量の期待値で
  置き換え、生の比の最大値で打ち切る（裾の長さは R の `loo` と同じく切り上げる。ArviZ 1.x は切り捨てる）。正規化した平滑化後の重みで
  $\widehat{\mathrm{elpd}}_i=\log\sum_s\tilde w_se^{\ell_{si}}$、$p_\text{LOO}=\mathrm{lppd}-\widehat{\mathrm{elpd}}$。
  $\hat k_i$ は人ごとに返す。裾のドローが 4 個以下なら平滑化せず、$\hat k_i=\infty$ とする。対数尤度がどのドローでも同じ人
  （反応がない人）は重みが等しく、$\hat k_i=0$ とする。
- **相対効率。** 人ごとに $r_{\text{eff},i}=\mathrm{ESS}(e^{\ell_{si}})/S$。ESS は `diagnostics` の、順位正規化をしない
  分割チェーンのもの（§43.8）で、1 を上限にする。チェーンが 1 本なら 1。`relative_efficiency=` に数を渡すと、全員に
  その値を使う（ArviZ は全観測に 1 つの値を使うので、これで両者を比べられる）。
- **標準誤差**は $\sqrt{N\operatorname{Var}_i(\widehat{\mathrm{elpd}}_i)}$（Vehtari et al., 2017）。逸脱度の尺度ではその 2 倍。
- **結果。** 凍結したデータクラス。`WaicResult`: `elpd`、`elpd_se`、`p_waic`、`lppd`、`waic`（$-2\,$`elpd`）、`waic_se`、
  `elpd_pointwise`、`p_waic_pointwise`。`PsisLooResult`: `elpd`、`elpd_se`、`p_loo`、`lppd`、`looic`、`looic_se`、
  `elpd_pointwise`、`pareto_k`、`pareto_k_threshold`（§54.9.10 の 13）。$\hat k$ が大きくても警告は出さない。値と、
  その実行の閾値（0.7 以下）を返す。
- **単位は人。** 1 つの「観測」は 1 人の反応ベクトルなので、規準は同じ母集団の新しい受検者の反応の予測を測る（§54.1）。
  逸脱度の尺度の値は、同じモデルの MML 推定の $-2\ell(\hat{\boldsymbol\eta})$ と同程度の大きさになる。lppd は
  $\ell(\hat{\boldsymbol\eta})$ に近く、$p_\text{WAIC}$ と $p_\text{LOO}$ は構造パラメタ数の程度で、$N$ の程度にはならない。
- **ArviZ。** `to_inference_data(data, ...)` は `log_likelihood` グループを加える。変数は `responses`（次元は `chain`、
  `draw`、`person`）で、同じ引数の `person_loglik` で計算する。`data` がなければ変換は従来どおり（§43.7）で、既存の
  呼び出しは変わらない。これで `az.loo` が使え、人ごとの Pareto $\hat k$ が得られる（`az.waic` があるのは ArviZ 0.x だけで、
  ArviZ 1.x にはない）。posterior グループの `theta`（保存した場合）はこれらに使われない。`observed_data` グループは
  書かない。ArviZ があるかどうかは、行列を計算する前に確かめる。
- **後回し**（issue の一覧）: 潜在変数を先に積分消去し、構造パラメタだけをブリッジサンプリングするベイズファクター、
  因子が多いときの格子（適応型・疎格子）、混合 IRT。

### 54.8 段階 2 の検証（V110）

`tests/test_experimental_gibbs_loglik.py`、`tests/test_experimental_criteria.py`。許容誤差は VALIDATION の V110 に書く。

- 行列を、結果の配列から NumPy で書いた求積（SciPy の `norm.cdf` / `expit`、格子上で正規化した正規密度）と照合する
  （要素ごとに絶対誤差 $10^{-10}$）。手で作った結果で、すべてのモデル・リンク・オプションを push ごとに確かめる
  （サンプラーは実行しない）。6 つのサンプラーそれぞれとそのオプションの実行結果（slow ティア）で、サンプラーが返す
  配列をサンプラーの定義どおりに読んでいることを確かめる。
- MML の推定値に等しいドローを 1 つ与えると、`FitResult.person_loglik` に一致する（2 群でも）。
- 探索的モデル: 同じキーで `rotation="none"`・`"oblimin"`・`"varimax"` を実行するとチェーンは同じになり、細かい格子では
  3 つの行列が回転の精度で一致する。
- 結果は `batch_size` によらない。文書の例の既定のバッチは 68 ドロー。エラー（`group=` の不足・余分、未知のラベル、QMC の
  格子、4 因子以上、未知のモデル）は `SpecificationError`。
- `waic` を、式を直接書いた計算と照合する。`psis_loo` を、同じ相対効率での ArviZ の `loo` と照合する（裾の長さが一致する
  ときは機械精度。裾の重い場合も）。一般化パレート分布の当てはめは、シミュレーションした超過量の形状を復元する。
- issue の目安チェック。正しく指定したシミュレーションの 2PL で、事後平均での人についての和は MML の `loglik` から
  1 以内。2 つの elpd は 1 以内で一致し、$-\mathrm{AIC}/2$ に近い。$p$ は項目パラメタ数の程度。95% 以上の受検者で
  $\hat k<0.7$。InferenceData に対する `az.loo` が動き、一致する。
- R の参照値は作らない。ArviZ は同じ推定量の独立な実装で、すでに開発用の依存に入っている。R の `loo` を加えても
  R への依存が増えるだけで、照合の範囲は広がらない。

### 54.9 追加する規準の候補（段階 3a は実装済み。残りは提案）

**位置づけ: 段階 3a は承認され、§54.9.10 のとおり実装した。§54.9.10 が下の提案と違うところは、§54.9.10 が正しい。
この小節のそれ以外（段階 3b と 3c）はオーナーへの提案で、実装しておらず、決まってもいない。ただし、bleval を検証の
参照にしてよいことは決まった（2026-12-30。§54.9.8 の 6）。** §54.9.1〜§54.9.9 の
文章は、段階 3a を実装する前に書いた提案のままである。MCMC の出力から計算する規準（DIC、WBIC、周辺尤度とベイズファクター、モデルの重み、PSIS-LOO のその後の改良）を
調べ、`flexpyirt.experimental` の Gibbs サンプラーでどれを扱えるかを述べ、段階 3a〜3c を提案する。出典と、そのうち
どれを読んだかは末尾にまとめる。要旨だけ、または二次資料から取った記述は、そこに明記する。

#### 54.9.1 規則: どの規準も、受検者について周辺化する

記法は §54.5 と同じ。$\ell_{si}=\log p(\mathbf y_i\mid\boldsymbol\eta^{(s)})$ は構造パラメタのドロー $s$ での受検者
$i$ の対数周辺尤度、$\ell_s=\sum_i\ell_{si}$、$N$ は受検者数。

1. **どの規準も周辺尤度を使い、単位は受検者とする。** §54.1 を新しい候補に広げる。理由は、Merkle, Furr &
   Rabe-Hesketh (2019) が DIC・WAIC・PSIS-LOO にまとめて挙げているものである。条件付き版が答えるのは「同じ受検者の
   新しい回答」であり、罰則が $N$ とともに増え（条件付きの $p_D$ は周辺版よりずっと大きい）、パラメタ数が標本と
   ともに増えるので正則条件が成り立たず、モンテカルロ誤差も大きい。彼らは周辺版を既定として勧めている。
   Merkle (2026) も同じ結論で、bleval（Luo et al., 2026）は周辺版しか提供しない。
2. **どの規準でも、実質的な標本サイズは回答数ではなく $N$。** WBIC の $\beta=1/\log N$、elpd の標準誤差、小標本の
   注意のいずれでもそうである（Sivula et al., 2025: 群ごとの同時対数スコアでは、群の数が決め手になる）。標本ウェイトが
   あるときの扱いは未決（いまの Gibbs サンプラーはウェイトを受け取らない）。
3. **完全な周辺尤度** $p(\mathbf y)=\int\prod_ip(\mathbf y_i\mid\boldsymbol\eta)\,\pi(\boldsymbol\eta)\,d\boldsymbol\eta$
   は、$\theta$ をパラメタと呼んでも呼ばなくても同じ数である。しかし、ここで扱う*推定量*はすべて、$\theta$ を先に
   求積で積分消去し、$\boldsymbol\eta$ だけを対象にする（issue #400 の提案、bleval の `log_fmarglik` と同じ）。
   次元は「構造パラメタ数 $+N$」ではなく構造パラメタ数になる。
4. **条件付き版は提供しない。** いまと同じ（§54.5）。blavaan は求められれば条件付きの規準を出す（`save.lvs`）が、
   この提案では出さない。

#### 54.9.2 候補

「行列」は §54.5 のドロー × 人の行列。「事前分布」は、ドローに対して正規化した対数事前密度を返す関数で、まだ
存在しない（§54.9.5）。

| 規準 | 推定する量 | サンプラーに必要なもの | 追加のコスト | 照合の相手 | 推奨 |
|---|---|---|---|---|---|
| 周辺 DIC（$p_D$ と $p_V$） | 代入推定値での、複製データの期待デビアンス | 行列。$p_D$ には $\bar{\boldsymbol\eta}$ での評価を 1 回 | なし／尤度の評価 1 回 | bleval `calc_IC`、式 | **段階 3a**（安い。blavaan・Mplus・JAGS の利用者が見ている数） |
| elpd の差とその標準誤差 | 新しい受検者についての $\mathrm{elpd}^A-\mathrm{elpd}^B$ | 2 つの結果の人ごとの elpd（既存） | なし | ArviZ `compare`、R `loo_compare` | **段階 3a** |
| スタッキング、pseudo-BMA+ の重み | モデルの予測分布の混合の重み | 人ごとの elpd（既存） | 小さな最適化 | ArviZ `compare` | **段階 3a** |
| ドロー数に応じた $\hat k$ の閾値 | PSIS-LOO の信頼性 | ドロー数 | なし | ArviZ、R `loo` | **段階 3a** |
| ブリッジサンプリングによる対数周辺尤度、ベイズファクター | $\log p(\mathbf y)$ | $\boldsymbol\eta$ のドロー（既存）、事前分布 | 行列をもう 1 つ作る程度 | R `bridgesampling`、bleval `log_fmarglik`、共役モデル | **段階 3b** |
| WBIC | $-\log p(\mathbf y)$（誤差 $O_p(\sqrt{\log N})$） | *周辺*事後分布のサンプラーを $\beta=1/\log N$ で実行したもの（このサンプラーは存在しない）、事前分布 | 新しいサンプラーと追加の実行 1 回 | 周辺尤度に対する NUTS（numpyro、`validation` グループ）、正則なモデルでは BIC/2 | **段階 3c** |
| 熱力学的積分／ステッピングストーン | $\log p(\mathbf y)$ | 同じサンプラーを複数の $\beta$ で実行 | 複数回の実行 | ブリッジサンプリング | 3c と一緒に、検算として。最初は公開しない |
| モーメントマッチングつき PSIS-LOO | $\hat k$ が大きい人がいるときの elpd | 制約のない座標での $\boldsymbol\eta$ の対数事後密度 | 問題のある人ごと | R `loo`、ArviZ 1.x | 後で（3b のあと） |
| 受検者についての厳密な $K$ 分割交差検証 | 新しい受検者についての elpd | 再推定。取り置いた受検者への `person_loglik`（既存） | $K$ 回の実行 | — | 文書に書くだけ |
| 特異 BIC（sBIC） | 特異モデルでの $\log p(\mathbf y)$ | MML 推定。モデル族の学習係数 | — | — | 実装しない（研究段階。下記） |
| 混合重点サンプリング LOO | elpd | 別の目標分布からの実行 | 実行 1 回 | — | 実装しない |
| サブサンプリング LOO | $N$ が大きいときの elpd | 一部の人についての行列 | — | — | 実装しない |
| LPML／CPO | elpd（平滑化なしの LOO） | 行列 | — | — | 実装しない（PSIS-LOO で足りる） |
| LOO-PIT、LOO 期待値 | 予測の較正 | 単位ごとのスカラーの予測、事後予測ドロー | — | ArviZ | この節の規準ではない。必要なら ArviZ 経由 |
| BPIC、$p_\text{opt}$、DIC$_L$、DIC3〜DIC8、ベイズ SEM の適合度指標 | — | — | — | — | 実装しない |
| 条件付きの規準すべて | 同じ受検者についての予測 | $\theta$ のドロー | — | — | 実装しない（規則 4） |

#### 54.9.3 候補ごとの注記

**DIC**（Spiegelhalter et al., 2002）。$D(\boldsymbol\eta)=-2\sum_i\log p(\mathbf y_i\mid\boldsymbol\eta)$、
$\bar D=\frac1S\sum_sD(\boldsymbol\eta^{(s)})=-\frac2S\sum_s\ell_s$ として、

$$
\mathrm{DIC}=\bar D+p_D,\qquad p_D=\bar D-D(\bar{\boldsymbol\eta}),\qquad p_V=\tfrac12\operatorname{Var}_s\!\big(D(\boldsymbol\eta^{(s)})\big)=2\operatorname{Var}_s(\ell_s).
$$

- これは周辺 DIC である（Merkle et al., 2019 の DIC$_m$、Celeux et al., 2006 の DIC1）。条件付き版（DIC7）は
  $\theta$ を焦点（focus）に入れる。Li, Yu & Zeng (2020) は、それでは DIC の根拠が失われること（付随パラメタ問題）を
  示している。条件付きの指標を使った Fujimoto & Falk (2024) では、DIC が双因子モデルに強く偏り、PSIS-LOO の偏りが
  最も小さかった。
- $p_V$（Gelman, Hwang & Vehtari, 2014 の代替の $p_\text{DIC}$。R2jags の規則）は行列の行和だけで計算でき、負に
  ならず、パラメタ化によらない。$p_D$ には $D(\bar{\boldsymbol\eta})$ が要る。報告している配列の事後平均で、カーネルを
  もう 1 回評価する。$p_D$ は負になることがあり（尤度が対数凹でない、代入する点が悪い）、平均をとる尺度（SD か分散か、
  相関かその変換か）に依存する。探索的モデルでは、回転後の傾きの平均は、回転で揃えただけのドローの平均である。
  bleval は両方を出す（`p_dic_version` の 1 と 2。既定は $p_D$）。
- 文書に書くべき既知の限界。DIC は不変でない。有効パラメタ数が観測数に比べて小さくないと罰則が足りない
  （Plummer, 2008。$N$ 人と項目あたり数個のパラメタの周辺版では問題にならない）。完全にベイズ的な予測の規準でも
  ない（代入した点での予測を評価する。WAIC と LOO は事後予測分布を評価する）。提案する理由は、blavaan・Mplus・JAGS
  から来た利用者が求める数であり、コストがかからないことで、WAIC と PSIS-LOO に情報を加えるからではない。
- 形の案: `dic(log_likelihood, *, log_likelihood_at_mean=None)`。$\bar D$ と $p_V$ を返し、代入点でのベクトルが
  与えられたときは $p_D$ と $p_D$ による DIC も返す。平均に意味があるモデルについては、`GibbsResult` のメソッドが
  代入点での値を用意する。

**elpd の差、スタッキング、pseudo-BMA+。** 同じ受検者についての 2 つの結果の人ごとの $\widehat{\mathrm{elpd}}_i$
から、$\widehat{\mathrm{elpd}}^A-\widehat{\mathrm{elpd}}^B=\sum_id_i$、標準誤差は $\sqrt{N\operatorname{Var}_i(d_i)}$
（Vehtari et al., 2017）。モデル比較に必要なのはこの量だが、パッケージにはまだない。`waic()` と `psis_loo()` が返す
標準誤差は 1 つのモデルのもので、2 つのモデルの差の標準誤差はそれよりずっと小さい。スタッキング（Yao et al., 2018）は
$\sum_i\log\sum_kw_k\,p(\mathbf y_i\mid\mathbf y_{-i},M_k)$ を単体上で最大にする。pseudo-BMA+ は
$w_k\propto\exp(\widehat{\mathrm{elpd}}^k)$ をベイズ的ブートストラップで安定させる。どちらも人ごとの値だけで計算
できる。文書には Sivula et al. (2025) の注意を書く。差の正規近似は、$|\Delta\mathrm{elpd}|<4$ のとき、$N<100$ のとき、
外れ値のある誤特定のときには信頼できない。

**$\hat k$ の閾値。** Vehtari et al. (2024) は固定の 0.7 を $\min(1-1/\log_{10}S,\,0.7)$ に置き換えた。ドローが
約 2,000 より少ないと 0.7 を下回る。`PsisLooResult` にこの値を持たせることができる。警告は出さないまま（§54.7）。

**ブリッジサンプリング**（Meng & Wong, 1996。Gronau et al., 2017 の説明による）。
$q(\boldsymbol\eta)=\exp\{\sum_i\ell_i(\boldsymbol\eta)\}\,\pi(\boldsymbol\eta)$、事後ドローの半分に当てはめた提案分布
$g$（制約のない座標での正規分布、またはその warp-3 版）、残りの半分 $\boldsymbol\eta_s$ を使い、次の式を反復で解いて
$\hat p(\mathbf y)$ を求める。

$$
\hat p(\mathbf y)=\frac{\frac1{S_2}\sum_{r}\dfrac{q(\tilde{\boldsymbol\eta}_r)}{s_1q(\tilde{\boldsymbol\eta}_r)+s_2\hat p(\mathbf y)g(\tilde{\boldsymbol\eta}_r)}}
{\frac1{S_1}\sum_{s}\dfrac{g(\boldsymbol\eta_s)}{s_1q(\boldsymbol\eta_s)+s_2\hat p(\mathbf y)g(\boldsymbol\eta_s)}},
\qquad\tilde{\boldsymbol\eta}_r\sim g,\quad s_j=\frac{S_j}{S_1+S_2}.
$$

WBIC が近似する量そのものを、漸近論に頼らず、いまあるドローから推定する。ドローのほかに必要なのは、提案分布の
ドローでの $\sum_i\ell_i$（§54.5 のカーネルを、さらに $S_2$ 個のパラメタベクトルで評価する）と事前分布（§54.9.5）で
ある。限界: ベイズファクターは、モデルが共有しないパラメタの事前分布に依存する。`GibbsPriors` の既定値が答えの
一部になり、非正則な事前分布や非常に広い事前分布では意味を失う。blavaan の文書は、この理由とモンテカルロ誤差を
挙げて、日常的な利用にはベイズファクターを勧めていない。§54.5 の求積誤差は「人ごとの誤差 × $N$」として入る。
1 因子では無視できる（$10^{-7}N$）が、2・3 因子の既定の格子では $N=2000$ で約 0.2 になり、対数ベイズファクターに
対して無視できない。

**WBIC**（Watanabe, 2013）。

$$
\mathrm{WBIC}=\mathrm E_{\beta}\Big[-\sum_i\log p(\mathbf y_i\mid\boldsymbol\eta)\Big],\qquad
p_\beta(\boldsymbol\eta\mid\mathbf y)\propto\Big\{\prod_ip(\mathbf y_i\mid\boldsymbol\eta)\Big\}^{\beta}\pi(\boldsymbol\eta),\qquad\beta=\frac1{\log N}.
$$

- 自由エネルギー $F=-\log p(\mathbf y)$ を推定する。$F=\mathrm{WBIC}+O_p(\sqrt{\log N})$ で、特異モデルでも成り立つ。
  特異モデルでは BIC の罰則 $\frac d2\log N$ は正しくなく、正しい罰則は実対数閾値 $\lambda$ による $\lambda\log N$ である。
  正則なモデルでは WBIC は $-\ell(\hat{\boldsymbol\eta})+\frac d2\log N+o_p(1)$ で、MML 推定がすでに報告している BIC の
  半分に等しい。したがって、WBIC が何かを加えるのは、モデルが特異なとき（因子数が多すぎる、混合モデル、当て推量
  パラメタが識別されない 3PL）か、事前分布が効くときだけである。
- **周辺尤度を使う。** Watanabe の定理は、$n$ 個の独立な観測と、次元が固定のパラメタについてのものである。これに
  当たるのは $\theta$ を積分消去した受検者で、$n=N$ である。条件付き尤度を焼きなます（$\theta$ をパラメタとし、$n$ を
  回答数とする）のは理論の範囲外で、その $\boldsymbol\eta$ についての周辺分布は
  $\prod_i\int p(\mathbf y_i\mid\theta,\boldsymbol\eta)^\beta g(\theta)\,d\theta$ という別の分布になる。この結論は定理の
  仮定からの推論であり、2 つを比べた論文は見つからなかった。見つかった唯一の IRT への適用（Suzuki, 2026）は、周辺
  尤度を焼きなまし、$n$ を受検者数としている。R パッケージ tulpa は条件付き尤度を焼きなます。
- **専用の実行が要る。** 事後分布（$\beta=1$）のドローを $\exp\{(\beta-1)\ell_s\}$ で重みづけ直す方法は使えない。
  目標分布のほうが提案分布より広く、事後分布が正規分布なら、$\beta<\tfrac12$、つまり $N>e^2$ で重みの分散が無限大に
  なる（これは計算による結論で、実験はしていない）。近い 2 つの温度の間の重みづけは問題なく、それを使えば焼きなました
  実行 1 回から $\lambda$ を推定できる（Watanabe の系 3）。
- **精度。** Friel et al. (2017): 情報のある事前分布では十分だが、小標本ではエビデンスを系統的に過大評価し、弱情報
  事前分布では悪い。Imai (2019) も同じ向きの偏りを報告している。Suzuki (2026) のシミュレーション（6 項目、500 人、
  次元数の選択）では、真の次元を選んだのは 30 回中、WBIC が 9 回、BIC が 12 回、sBIC が 25 回だった。したがって、
  $\log p(\mathbf y)$ の推定としてブリッジサンプリングより良いことも、正則なモデルで BIC より良いことも期待しない。

**熱力学的積分**は、同じ焼きなましサンプラーを複数の $\beta$ で使う:
$\log p(\mathbf y)=\int_0^1\mathrm E_\beta[\sum_i\ell_i]\,d\beta$。焼きなましサンプラーができれば、ブリッジ
サンプリングと WBIC を互いに検算するのに自然に使える。最初から公開関数にはしない。

**提案しないもの。**
- *sBIC*（Drton & Plummer, 2017）は、モデル族の学習係数が要り、MCMC は要らない。Suzuki (2026) は IRT モデルの
  次元数についてそれを導いている。置くとすれば `compare_fits` の側で、根拠は最近のプレプリント 1 本である。動向を
  見るだけにして、実装しない。
- *混合重点サンプリング LOO*（Silva & Zanella, 2024）は、leave-one-out 事後分布の混合からの実行が要るが、Gibbs
  サンプラーの条件付き分布からはそれを作れない。$\hat k$ が大きい観測が多いモデルのための方法で、受検者単位の
  周辺の比ではそうならない（V110: 95% 以上が 0.7 未満）。
- *サブサンプリング LOO*（Magnusson et al., 2019）は、$N$ が非常に大きいときに尤度の評価を減らす。パターンの圧縮と
  バッチ処理（§54.5）でコストはすでに抑えてある。
- *LPML／CPO* は、生の比を使った重点サンプリング LOO（調和平均）である。PSIS-LOO は同じ推定量の裾を安定させた
  ものである。
- *LOO-PIT* には単位ごとのスカラーが要る。受検者の回答ベクトルにはそれがないので、要約（合計点。ランダム化 PIT）の
  点検になり、事後予測ドローが要るが、`GibbsResult` はそれを作らない。予測的な点検は別の話題で、規準ではない。
- *BPIC、$p_\text{opt}$、DIC$_L$ と Celeux et al. のほかの DIC、ベイズ SEM の適合度指標（BRMSEA など）*。BPIC は、
  IRT のソフトウェアでの利用が見つからなかった。$p_\text{opt}$ は、JAGS のマニュアル自身が変量効果モデルで不安定と
  している。DIC$_L$ の式は確認できておらず（要旨のみ）、周辺 DIC はすでに、その論文が主張する観測データ版である。
  SEM の指標は飽和した積率モデルと比べるもので、カテゴリカルな IRT にはそれがない。

#### 54.9.4 既存のサンプラーで足りるもの、WBIC で変わるもの

§43 のどのサンプラーでも、$\boldsymbol\eta$ のドローは周辺事後分布 $p(\boldsymbol\eta\mid\mathbf y)$ からのドローである
（データ拡大はこの周辺分布を変えない）。したがって、段階 3a には §54.5 の行列で足り、段階 3b には事前分布を加えれば
足りる。

WBIC には足りず、サンプラーを焼きなましても WBIC の目標分布にはならない。

1. **WBIC の目標分布は、データ拡大では作れない。**
   $\{\int p(\mathbf y_i\mid\theta,\boldsymbol\eta)g(\theta)\,d\theta\}^\beta$ は、焼きなました完全データの密度の積分では
   ない。$\theta$・$Z$・$\omega$ の条件付き分布をどう変えても、Gibbs の 1 掃引の $\boldsymbol\eta$ についての周辺分布は
   $p_\beta$ にならない。$\boldsymbol\eta$ だけのサンプラーが要り、その尤度は `_core.pattern_loglik` の求積による尤度で
   ある。$\beta\sum_pc_p\ell_p(\boldsymbol\eta)+\log\pi(\boldsymbol\eta)$ に対する HMC で、勾配は `jax.grad` でとる
   （Suzuki, 2026 の方法）。`_gibbs_joint_hmc` のウォームアップ（双対平均化、ドローからの計量）を再利用でき、MML の
   推定値と、その共分散の $\log N$ 倍が、初期値と計量になる。勾配 1 回のコストは E ステップ数回分
   （$P\cdot Q^D\cdot J$）なので、全体は BA-EM のコストにリープフロッグの回数を掛けた程度で、1〜3 因子なら実行できる。
   $\beta=1$ では同じカーネルが周辺事後分布のサンプラー（「ベイズ的 MML」）になる。これは新しい試験的な推定法で、
   それ自体の検証が要る。WBIC の実際のコストはここにある。
2. **条件付き尤度を焼きなます場合**（提案しない。質問への答えとして記録する）。次の変更が要り、それでも WBIC の
   目標分布にはならない（§54.9.3）。
   - Pólya–Gamma のドローは $\beta<1$ の $\mathrm{PG}(\beta,\eta_{ij})$ になる。`_polya_gamma.polya_gamma` が引けるのは
     $\mathrm{PG}(1,c)$ だけである。
   - プロビットのデータ拡大は使えなくなる（$\Phi^\beta$ には切断正規による表現がない）。3PL の当て推量の指示変数も
     同じである。`_draw_z`・`_draw_theta`・`_draw_indicators` を、`_marginal_theta_step` のような $\theta$ の
     メトロポリスステップに置き換えることになる。
   - 項目の collapsed ステップ（`_collapsed_items` と、その段階反応・複数因子・共通の傾きの版、
     `_joint_guessing_items`）と項目の HMC ステップは、そのまま使える。目標分布は拡大変数を積分消去した
     $p(\mathbf y\mid\theta,\cdot)\,\pi(\cdot)$ で、対数尤度の項に $\beta$ を掛けるだけである。
   - 母集団のステップと、位置・尺度の移動は変わらない（$\theta$ の密度は焼きなまさず、移動は尤度を変えない）。

#### 54.9.5 関数としての事前分布

段階 3b と 3c には、ドローに対する正規化した $\log\pi(\boldsymbol\eta)$ と、制約のない座標への写像とそのヤコビアンが
要る。いまは、事前分布は掃引の条件付き分布の中にしかない。この関数は、各サンプラーが引くものをすべて扱う必要が
ある。切断正規の傾き、切片または順序のある閾値、当て推量パラメタのベータ事前分布、Rasch モデルの潜在 SD、群の
平均と SD、因子間相関、階層的な項目事前分布（§49）では係数と項目共分散（このとき、これらも $\boldsymbol\eta$ に
入る）。事前分布ごとに 1 度だけ書き、掃引の条件付き分布と照合する（データなしでサンプラーを走らせた結果が、この
関数の分布を再現すること）。段階 3b の作業の大半はここである。最初の版の範囲の案: 1 群の 2PL のサンプラー
（ロジスティックとプロビット）、次に段階反応と 3PL、その次に群と因子。

#### 54.9.6 ArviZ

ArviZ が計算するもの（0.22.0 と 1.4.0 を実行して確認した。このリポジトリのロックは 1.3.0）:

| | ArviZ 0.x（0.20〜0.23） | ArviZ 1.x（2026 年 3 月〜） |
|---|---|---|
| 入れ物 | `InferenceData` | `xarray.DataTree`。arviz-base・arviz-stats・arviz-plots に分割 |
| Python | 3.10 以上 | 3.12 以上（NumPy 2 以上、SciPy 1.16 以上） |
| WAIC | `az.waic` | 削除 |
| PSIS-LOO | `az.loo`（`scale=` あり） | `loo`（`scale=` なし）、`loo_i`。xarray を使わない配列レベルの API（`arviz_stats.base.array_stats`） |
| モデル比較 | `az.compare`（`ic=`、スタッキング、BB-pseudo-BMA、pseudo-BMA） | `compare`（同じ 3 つの方法。LOO のみ） |
| LOO の変種 | `reloo` | `loo_moment_match`、`loo(mixture=True)`、`loo_subsample`、`loo_kfold`、`reloo`、`loo_approximate_posterior` |
| 予測的な点検 | `loo_pit`、`plot_bpv` | `loo_pit`、`loo_expectations`、`loo_metrics`、`loo_score`、`loo_r2` |
| DIC、WBIC | なし | なし |
| 周辺尤度 | なし（`bayes_factor` は Savage–Dickey） | 1.4.0 にはない。`bridge_sampler` は開発版の文書にだけある |

`flexpyirt.experimental` は、WAIC と PSIS-LOO を NumPy で自前で計算し（`criteria.py`。V110 で ArviZ と照合済み）、
ArviZ は変換にだけ使っている（`_arviz.py`）。

**提案: ArviZ は任意の extra のままにし、数値を返すものは ArviZ に任せない。**

- オーナーが求めている 3 つ（DIC、WBIC、周辺尤度）は、リリース済みの ArviZ のどれにもない。依存に入れても、書く
  必要のあるコードは減らない。
- 段階 3a の候補のうち ArviZ が計算するもの（差、スタッキング、pseudo-BMA+）は、NumPy と SciPy で数十行である。
  自前の PSIS の重みはすでに検証してあり、ArviZ はテストの中で独立な参照として残る。呼び出して使うより、そのほうが
  価値がある。
- 依存にすると、2 つの API を両方支えるか、下限を 1.x に上げることになる。1.x は WAIC と `scale=` を削り、結果の
  フィールド名を変え、裾の長さの丸め方も違う（§54.7）。自前の結果は、ArviZ が変わっても動かない。
- 自前の関数は、xarray にも ArviZ の import 時間にも依存しない（負荷の高いマシンでの初回の 1 回の計測で約 14 秒。
  きちんとは測っていない）。`experimental` の依存は、パッケージの依存のままになる。
- ArviZ の役割は、図（`plot_khat`、`plot_compare`）、LOO-PIT、ここで提案しない LOO の変種である。これらには、すでに
  ある `to_inference_data(data=)` から届く。
- もう一つの案（ArviZ を experimental モジュールの依存にする）が正当化されるのは、スタッキング・LOO-PIT・モーメント
  マッチングを任せる場合だけである。その場合の下限は `arviz>=1.0` にすべきである（0.x は保守のみで、モーメント
  マッチングがない）。`experimental` は別の配布物ではないので、xarray と ArviZ の 3 パッケージが、すべての
  インストールに入ることになる。

#### 54.9.7 段階の案

- **段階 3a（行列から計算。小さい）。** `dic()`。2 つ以上の `WaicResult`／`PsisLooResult` を比べる関数（差と標準誤差、
  スタッキングと pseudo-BMA+ の重み）。`PsisLooResult` に、ドロー数に応じた $\hat k$ の閾値。検証: 式、ArviZ の
  `compare`、そして（GitHub にしかないパッケージを参照にしてよければ）bleval の `calc_IC` を、その IRT の例の 1 つで。
- **段階 3b（事前分布とブリッジサンプリング）。** §54.9.5 の事前分布の関数。任意の関数の組とドローに対する
  `bridge_sampling()`（`waic` と同じく、IRT のことは何も知らない）。対数周辺尤度とそのモンテカルロ誤差を返す
  `GibbsResult` のメソッド。ベイズファクターはその差。検証: $\log p(\mathbf y)$ が既知の共役正規モデル、同じドローと
  対数密度に対する R の `bridgesampling`、IRT の例での bleval の `log_fmarglik`。
- **段階 3c（WBIC）。** §54.9.4 の周辺 HMC カーネル（$\beta$ つき）。その実行からの `wbic` と $\lambda$ の推定。
  テストとしての熱力学的積分。検証: 同じ焼きなました周辺事後分布に対する NUTS（numpyro）、正則なモデルでは MML
  推定の $\mathrm{BIC}/2$（定理の $O_p(1)$ の範囲で）、段階 3b のブリッジサンプリング。

段階 3a はほかの段階に依存しない。段階 3c は 3b の事前分布の関数に依存する。

段階 3a は実装済み（§54.9.10）。最初は bleval を使わずに検証した。2026-12-30 の決定（§54.9.8 の 6）のあと、周辺 DIC を
同じドローで bleval の `calc_IC` と照合している（§54.9.10 の 16）。

#### 54.9.8 オーナーが決めること

1. **DIC**: そもそも加えるか（WAIC／PSIS-LOO に情報は加わらない）。加えるなら、表に立てる罰則は $p_D$（BUGS、
   bleval の既定。代入点が要り、不変でない）か、$p_V$（行列だけで計算できる）か。
   *段階 3a: 加えた。両方を返し、どちらも表に立てない（§54.9.10 の 1）。表に立てる罰則は未決のまま。`dic_v` の
   定義は 2026-12-31 に決まった（同じ箇所）。*
2. **WBIC**: 周辺事後分布の新しいサンプラーが要ること（段階 3c）と、正則なモデルでは $\mathrm{BIC}/2$ を再現する
   だけであることを受け入れるか。それとも、周辺尤度の推定はブリッジサンプリング（3b）とし、WBIC は、焼きなまし
   サンプラーがそれ自体として必要になるまで置いておくか。
3. **ベイズファクター**: `GibbsPriors` の既定値に依存することを踏まえて提供するか。どのサンプラーから始めるか。
4. **比較の関数**: 名前と置き場所（`experimental.compare_criteria` か、メソッドか）。最初の版にスタッキングを
   入れるか。*段階 3a: 関数 `experimental.compare_elpd`。スタッキングを含む（§54.9.10 の 6 と 10）。*
5. **ArviZ**: 提案どおり任意の extra か、依存にするか。下限を `arviz>=1.0` に上げるか。
6. **検証の参照**: bleval（GitHub のみ、バージョン 0.0.0.9000）を参照にしてよいか。それとも R の
   `bridgesampling`／`loo` と numpyro だけにするか。***決定（2026-12-30）: bleval を参照として認める。**
   リリースがないので、コミットで固定し、そのコミットを参照ファイルの `meta` に記録する。段階 3a の周辺 DIC に
   使っている（§54.9.10 の 16）。*
7. **標本ウェイトと $N$**: Gibbs サンプラーがウェイトを受け取るようになった場合の、$\beta=1/\log N$ と標準誤差での
   扱い。

#### 54.9.9 出典と、確認していないこと

本文の該当箇所を読んだもの: Spiegelhalter et al. (2002)、Merkle et al. (2019)、Merkle (2026)、Gelman et al.
(2014)、Watanabe (2013)、Friel et al. (2017)、Drton & Plummer (2017)、Vehtari et al. (2024)、Sivula et al.（2025。arXiv 版の
序論と結論）、Fujimoto & Falk (2024)、Suzuki (2026)、Gronau et al. (2017。一部)、Xiao & Rabe-Hesketh (2026。Celeux
の DIC の一覧のため)、bleval・loo・blavaan・rjags／R2jags・tulpa・ArviZ の文書とソース（ArviZ は 0.22.0 と 1.4.0 を
インストールして調べた）。

要旨のみ: Luo et al. (2026)（上の bleval の説明は、そのリポジトリによる）、Li, Yu & Zeng (2020)、Plummer (2008)、
Vehtari et al. (2017)、Paananen et al. (2021)、Silva & Zanella (2024)、Magnusson et al. (2019)、Yao et al.
(2018。要旨と一部)、Imai (2019。要旨と序論)。

入手できなかったもの（ほかの文献を通じて引用）: Celeux et al. (2006)（Merkle et al., 2019 と Xiao & Rabe-Hesketh,
2026 による。著者らが 8 つの DIC のどれを勧めているかは確認していない）、Meng & Wong (1996)、Luo & Al-Harbi (2017)。

確認していないこと: Mplus がカテゴリカルな結果変数について何を報告するか（Merkle, 2026 は、Mplus は多くの場合に
周辺尤度を使い、一部のモデルでは条件付き尤度に切り替えると述べている）。brms と edstan に周辺版のオプションが
あるか（Merkle, 2026 は、brms は条件付きとしている）。DIC$_L$ の式。条件付きと周辺の WAIC／LOO をシミュレーションで
比べた IRT の研究がないこと（見つからなかった、というだけである）。サンプラーに必要な変更についての §54.9.4 の記述
すべて（コードを読んだ結果で、実験によるものではない）。この小節のための数値実験は行っていない（§54.9.1〜§54.9.9
について。§54.9.10 の数は実測値である）。

#### 54.9.10 段階 3a の実装（V111）

**位置づけ: 実装済み。ROADMAP のチェックは、テストが夜間 CI で通ってから付ける。** オーナーが承認したのは段階 3a
だけで、段階 3b と 3c は提案のままであり、何も着手していない。実装はすべて `experimental/criteria.py`（NumPy と
SciPy。ArviZ は使わない）と、`GibbsResult` のメソッド 1 つにある。サンプラーは変えておらず、事前分布も評価しない。

```python
flexpyirt.experimental.dic(log_likelihood, *, log_likelihood_at_mean=None) -> DicResult
GibbsResult.person_loglik_at_mean(data, *, group=None, quadrature=None) -> np.ndarray  # (n_persons,)
flexpyirt.experimental.compare_elpd(results, *, reference=None, n_bootstrap=1000, seed=0) -> pd.DataFrame
flexpyirt.experimental.stacking_weights(elpd_pointwise) -> np.ndarray  # (n_models,)
flexpyirt.experimental.pseudo_bma_plus_weights(elpd_pointwise, *, n_bootstrap=1000, seed=0) -> np.ndarray
flexpyirt.experimental.pareto_k_threshold(n_draws) -> float
PsisLooResult.pareto_k_threshold  # field
PsisLooResult.n_high_pareto_k     # property
```

式は §54.9.3 のとおり。以下は実装のときに決めたことで、どれも変更できる。

1. **DIC は両方の罰則を返し、表に立てる数を決めない。** `DicResult`: `mean_deviance`（$\bar D$）、`p_v`、
   `deviance_at_mean`（$D(\bar{\boldsymbol\eta})$）、`p_d`、`dic_d`（$D(\bar{\boldsymbol\eta})+2p_D=\bar D+p_D$）、
   `dic_v`（$D(\bar{\boldsymbol\eta})+2p_V$）。`log_likelihood_at_mean` を渡さないとき、後ろの 4 つは `None`（NaN
   ではない）。代入点がないことを数と取り違えないためである。§54.9.8 の 1 には、選ばないという形で答えている。

   **`dic_v` は Gelman et al. (2014) と bleval の定義に従う（2026-12-31 にオーナーが決定）。** $p_V$ による DIC には
   2 つの形がある。$D(\bar{\boldsymbol\eta})+2p_V$（Gelman, Hwang & Vehtari, 2014。bleval の `calc_IC` の
   `p_dic_version = 2`）と、$\bar D+p_V$（R2jags。代入点が要らない）である。前者のほうが $p_V-p_D$ だけ大きい。
   段階 3a は後者で実装した。bleval との照合（下記）でこの違いがわかり、`dic_v` を前者に変えた。これで、2 つの DIC は
   どちらも $D(\bar{\boldsymbol\eta})+2p$ で、どちらも bleval の値と一致する。その結果、`dic_v` には代入点が要り、
   型は `float | None` になる。`log_likelihood_at_mean` を渡さない `dic()` は、平均デビアンスと $p_V$ を返し、DIC を
   返さない。R2jags の形はフィールドにせず、`mean_deviance + p_v` で計算できる。この関数はまだリリースに入って
   いないので、非推奨の期間は設けない。
2. **分散。** $p_V=2\operatorname{Var}_s(\ell_s)$ は、全チェーンの全ドローについての標本分散（$S-1$）。
   $p_\text{WAIC}$ と同じ（§54.7）。
3. **代入点**は、尤度に入る結果の配列を、報告している尺度のまま、全チェーン・全ドローで平均したもの。`a`、`d`
   （段階反応モデルでは閾値。順序のある閾値は平均しても順序を保つ）、`g`、`latent_sd`、`group_mean`、`group_sd`
   （分散ではなく SD）、`factor_correlation`（相関。相関行列の平均は相関行列）。$p_D$ はこの選び方に依存する
   （分散で平均すると別の値になることをテストで示している）。`GibbsResult.dic()` を作らず、メソッドがベクトルを
   返して `dic()` が受け取る形にした。行列の計算が `waic`・`psis_loo`・`dic` で 1 回で済み、`dic()` が `waic` と同じく
   IRT のことを知らずに済む。
4. **探索的モデルは `person_loglik_at_mean` が拒否する**（`SpecificationError`。`rotation` が何でも、`"none"` でも）。
   各ドローの傾きはドローごとに回転して揃えたもので（§43.17）、回転しなければ識別されないので、その平均は事後分布の
   点ではない。`dic(log_likelihood)` は代入点を使わないので、平均デビアンスと $p_V$ は使える。ただし、**探索的
   モデルでは DIC が得られない**。2026-12-31 から `dic_v` にも代入点が要るためである（1）。これらのモデルでは WAIC と
   PSIS-LOO を使う。これで、パッケージの結果から誤った $p_D$ や DIC が黙って返ることはない。利用者が自分で計算して
   渡したベクトルは、利用者の責任になる。
5. **負の $p_D$** はそのまま返し、`warn_user` を通して `FlexpyirtWarning` を出す。警告文で代わりの手段
   （WAIC、PSIS-LOO）を示す。`dic_v` は同じ代入点を使うので、代わりにならない。
6. **比較は、表を返す 1 つの関数**: `compare_elpd(results)`。`results` はモデル名から `WaicResult` または
   `PsisLooResult` への対応。名前は比べるものを表す。`compare_fits` は MML の推定結果のための関数で、引数が違う。
   1 モデル 1 行で、`elpd` の大きい順に並べ、インデックスの名前は `model`。列は `elpd`、`elpd_se`、`p`（`p_waic` か
   `p_loo`）、`elpd_difference`、`elpd_difference_se`、`stacking_weight`、`pseudo_bma_plus_weight`、PSIS-LOO では
   さらに `n_high_pareto_k`。
7. **符号と基準。** `elpd_difference` はそのモデルから基準のモデルを引いた値。基準は、`reference=` で指定しなければ
   elpd が最大のモデル。既定ではどの差も 0 以下になる。R の `loo_compare` と ArviZ 1.x と同じ。
8. **差の標準誤差**は $\sqrt{N\operatorname{Var}_i(d_i)}$ で、標本分散（$N-1$）を使う。`elpd_se`（§54.7）と R の
   `loo` と同じ。ArviZ 1.x は、差については $N$ で割る（1 つのモデルの elpd については $N-1$）ので、`dse` は
   $\sqrt{(N-1)/N}$ 倍だけ小さい。V111 はこの係数を掛けてから比べる。
9. **拒否するもの**（`SpecificationError`）: モデルが 2 つ未満。2 種類の結果の混在（2 つの規準は別の推定量なので、
   その差はモデルの差ではない）や、ほかの型。受検者数の違い。未知の `reference`。**受検者の順序は確認できない。**
   結果は受検者のラベルを持っておらず、持たせると、配列だけを受け取る `waic()` と `psis_loo()` を変えることになる。
   docstring に、同じ受検者が同じ順序で並んでいる必要があると書いている。
10. **2 種類の重みは、どちらも常に表に入れる**（`method=` 引数はない）。どちらも、人ごとの elpd の
    `(n_models, n_persons)` の配列を受け取る関数としても使える。
11. **スタッキング**は、$p_{ik}=\exp(\widehat{\mathrm{elpd}}_{ik}-\max_l\widehat{\mathrm{elpd}}_{il})$ として
    $\frac1N\sum_i\log\sum_kw_kp_{ik}$ を最大にする（このスケーリングは目的関数を定数だけ変え、アンダーフローを
    避ける）。等しい重みから始め、解析的な勾配、範囲 $[0,1]$、制約 $\sum_kw_k=1$、`ftol` $10^{-12}/N$ の SLSQP を
    使う。丸めで 0 を下回った重みは 0 にし、正規化する。最適化が失敗したら `ConvergenceWarning` を出す。モデルが
    1 つなら重みは 1。
12. **pseudo-BMA+** は $B=$ `n_bootstrap` $=1000$ 回（ArviZ と同じ回数）、`seed: int = 0` を
    `numpy.random.default_rng` に渡す（`experimental.population` の流儀。規準は NumPy だけなので、JAX のキーでは
    ない）。同じ seed なら同じ重みになる。ブートストラップをしない pseudo-BMA は提供しない（Yao et al., 2018 が
    勧めていない）。ArviZ がこの方法のときに `se` の代わりに返す、elpd のブートストラップ標準誤差は返さない。
13. **$\hat k$ の閾値。** `pareto_k_threshold(n_draws)` $=\min(1-1/\log_{10}S,\,0.7)$。$S$ は全チェーンの
    全ドロー。`PsisLooResult.pareto_k_threshold` がこの値を持ち、`PsisLooResult.n_high_pareto_k` がそれを超える
    受検者を数える（$\hat k=\infty$ も数える）。表の数はこれである。`psis_loo()` は、これまでどおり警告を出さない
    （§54.7）。**既存のクラスの変更:** `PsisLooResult` に必須のフィールドが 1 つ、末尾に増えた。このクラスを作るのは
    `psis_loo()` だけである。docstring は、固定の 0.7 ではなく、結果の閾値を指すようにした。
14. **Sivula et al. (2025) の注意**（$|\Delta\mathrm{elpd}|<4$、$N<100$、外れ値のある誤特定）は `compare_elpd` の
    docstring に書いた。表にそのための列（ArviZ の `diag_diff`）はない。
15. **`ExperimentalWarning` は出さない。** `waic`・`psis_loo` と同じ（§54.5 の 11）。
16. **検証の参照。** 差、重み、閾値は ArviZ（ロックファイルでは `arviz-stats` 1.x）。**周辺 DIC は bleval**
    （2026-12-30 に参照として認められた。§54.9.8 の 6。段階 3a は当初、DIC をほかのソフトウェアと照合して
    いなかった）。bleval が計算するものは次のとおり（コミット `665df8d`、バージョン 0.0.0.9000 のソースを読んだ）。
    - `log_marglik(samples, data, Ngrid, lv_mu, lv_cov, log_joint_i)` は、ドロー × 受検者の行列 $\ell_{si}$ と、
      代入点でのベクトルを返す。モデルは、利用者が書く関数（与えられたノードでの
      $\log p(\mathbf y_i\mid\theta,\boldsymbol\eta)+\log p(\theta\mid\boldsymbol\eta)$）として渡す。bleval が
      受け持つのは積分である。特定のサンプラーには結びついていない（IRT のビネットは JAGS を使う）。
    - 積分は、次元ごとに `Ngrid` 個のノード（2PL のビネットでは 9）の**適応型ガウス・エルミート求積**。受検者 $i$
      ごとに、ドローにわたる $\theta_i$ の事後平均へ移し、事後 SD で伸縮する。この適応は、どのドローでも同じ。
      flexpyirt は、全受検者に共通の固定グリッドを使う。
    - **代入点**は、`samples` の各列の平均で、呼び出し側が渡した尺度のままとる。そのため、参照値は flexpyirt の
      尺度（傾きと切片、潜在 SD）で書いた。
    - `calc_IC(result, p_dic_version)`: バージョン 1 は $p_D=2(\hat\ell-\bar\ell)$、バージョン 2 は
      $p_V=2\operatorname{Var}_s(\ell_s)$（$S-1$ で割る）。どちらでも
      $\mathrm{DIC}=-2(\hat\ell-p)=D(\bar{\boldsymbol\eta})+2p$。$\bar D$ と $D(\bar{\boldsymbol\eta})$ そのものは
      返さない。WAIC と LOO は R の `loo` による。
    - **定義の違いが見つかり、なくした。** $p_D$ のとき、bleval の DIC は $\bar D+p_D$ で、このパッケージの `dic_d` と
      同じ。$p_V$ のとき、bleval の DIC は $D(\bar{\boldsymbol\eta})+2p_V$（Gelman et al., 2014 の形）で、照合した
      時点のこのパッケージの `dic_v` は $\bar D+p_V$（R2jags の形。代入点が要らない）だった。bleval のほうが
      $p_V-p_D$ だけ大きい。2026-12-31 に、オーナーが `dic_v` を bleval に合わせると決めた（1）。テストは、`dic_v` を
      bleval の DIC と直接照合している。

**検証（V111）**、`tests/test_experimental_criteria.py`:

- `pareto_k_threshold` を、式および ArviZ の `loo` の `good_k` と照合する（$10^{-12}$。1,200 ドローと 120 ドロー）。
  `n_high_pareto_k` を、直接数えた値と照合する。
- `dic()` を、テストの中でドローごとに計算した $\bar D$、$p_V$、$p_D$、2 つの DIC と照合する（$10^{-9}$）。代入点の
  ベクトルがなければ、2 つの DIC はどちらも `None`。`dic_v` は $\bar D+p_V$ と $p_V-p_D$ だけ違う。負の
  $p_D$ は警告とともにそのまま返り、警告は呼び出し元の行を指す。
- `person_loglik_at_mean` を、ドローの平均での、NumPy で書いた求積と照合する（$10^{-10}$。ロジスティック 2PL と
  Rasch の結果）。探索的な結果は拒否する。
- **周辺 DIC を、同じドローで bleval と照合する**（`validation/r/v111_bleval_dic_reference.R`、
  `tests/reference/bleval/v111_dic.json`。R 4.6.2、bleval 0.0.0.9000 の `665df8d`、rstan 2.39.1 と Stan 2.39.0）。
  ロジスティック 2PL と、潜在 SD を推定する Rasch モデル（どちらも 200 人、10 項目）を Stan で推定し、構造
  パラメタのドローを 4 × 25 に間引いて保存し、両方のパッケージに渡す（Python では、手で組み立てた `GibbsResult`
  として）。したがって、照合はサンプラーに依存しない。bleval は 9、41、81 ノードで実行する。照合は 3 つの段階で、
  すべて行った。
  1. *式。* bleval の行列と代入点のベクトルに対する `dic()` を `calc_IC` と照合する。$p_D$、`dic_d`、
     $D(\bar{\boldsymbol\eta})$、$p_V$、`dic_v`（$p_V$ のときの bleval の DIC）が $10^{-9}$。$\bar D+p_V$ は
     $p_V-p_D$ だけずれるので、2 つの形は区別できている。
  2. *周辺尤度。* `person_loglik` と `person_loglik_at_mean` を、bleval の 81 ノードと受検者・ドローごとに照合する。
     $[-10,10]$ の等間隔 401 点で $10^{-10}$（実測 $8\times10^{-12}$。どちらの求積も収束している。$[-8,8]$ の
     201 点でも同じ値になり、bleval の 41 ノードは 81 ノードと 2PL で $2.6\times10^{-8}$、9 ノードは
     $1.1\times10^{-3}$ ずれる）。既定のグリッド（$[-6,6]$ の 61 点）では、2PL で $10^{-7}$（実測
     $5.5\times10^{-8}$。V110 (d) の誤差）、Rasch モデルで $5\times10^{-4}$（実測 $1.6\times10^{-4}$）。
  3. *全体。* このパッケージの行列に対する `dic()` を `calc_IC` と照合する。許容値は、選んだ値ではなく、実測した
     $\ell_s$ の差 $e_s$ と $\hat\ell$ の差 $\hat e$ から導いた上界である（$|\Delta p_D|\le2(e_s+\hat e)$、
     `dic_d` は $|\Delta\mathrm{DIC}|\le4e_s+2\hat e$、$|\Delta p_V|\le2(2\,\mathrm{sd}(\ell_s)e+e^2)$、`dic_v` は
     $2\hat e$ に $p_V$ の上界の 2 倍を足した値）。$e_s$ と $\hat e$ は、受検者数に段階 2 の許容値を掛けた値より
     小さいことを要求する。$p_D$、`dic_d`、$p_V$、`dic_v` の差の実測値は、収束したグリッドで $7\times10^{-12}$
     以下。既定のグリッドでは、2PL で $5\times10^{-8}$、$2\times10^{-7}$、$2\times10^{-7}$、$4\times10^{-7}$、
     Rasch で $2\times10^{-5}$、$3\times10^{-5}$、$2\times10^{-5}$、$4\times10^{-5}$。ビネットの 9 ノードでの bleval の $p_D$ は 0.0002 と 0.0003 ずれ、これは bleval 自身の
     81 ノードとの距離から決まる上界（0.03）の範囲内である。

  値: 20 パラメタの 2PL で $p_D=17.64$、$p_V=23.83$、`dic_d` $=2428.56$、`dic_v` $=2440.96$（$\bar D+p_V$ は
  2434.76）。11 パラメタの Rasch モデルで $p_D=10.68$、$p_V=11.43$、`dic_d` $=2470.94$、`dic_v` $=2472.43$
  （$\bar D+p_V$ は 2471.69）。$p_V$ は、間引いた 100 ドローの分散である。

  **照合でわかったこと: 既定のグリッドは潜在 SD に合わせて伸縮しない。** Rasch モデルでは潜在 SD のドローが 1.39 に
  達するので、$[-6,6]$ は 4.3 SD までしか届かず、既定のグリッドでの `person_loglik` は、受検者 1 人で最大
  $1.6\times10^{-4}$、1 ドローの和で $5.5\times10^{-4}$ ずれる。これは打ち切りの誤差である。$[-6,6]$ の 121 点でも
  誤差は同じで、$[-8,8]$ にすると消える。ここでの DIC への影響は $3\times10^{-5}$。何も変えていない。広いグリッドは
  `quadrature=` で渡せる。SD の大きい群でも同じことが起こる。

  **bleval との照合が扱っていないもの:** プロビットリンク、3PL、段階反応モデル、複数の群、複数の因子、欠測の
  ある反応（これらの尤度は V110 (a) が NumPy と照合している）。WAIC と PSIS-LOO の、R の `loo` との照合（bleval の
  値は参照ファイルに保存してあるが、テストしていない。V110 (e) は ArviZ を使う）。
- `compare_elpd` を、150 人・3 モデルで ArviZ の `compare` と照合する。`elpd`、`elpd_se`、`p`、差とその標準誤差
  （8 の係数を掛けたあと）は $10^{-8}$。スタッキングの重みは $10^{-4}$（実測 $3\times10^{-6}$。どちらも数値的な
  最大化）で、対数スコアは ArviZ の重みのもの以上。4 モデル（うち 1 つは重み 0）で、スタッキングの最適性条件を
  確かめる。
- pseudo-BMA+: ArviZ が引く 1,000 個のディリクレベクトル（SciPy、シード 124）を使うと、重みは ArviZ と
  $10^{-10}$ で一致する。パッケージ自身の乱数では、1,000 回の平均どうしの差のモンテカルロ標準誤差の 4 倍以内
  （実測の差 0.011、標準誤差は 0.03 未満）。
- V110 のシミュレーションのロジスティック 2PL（$N=500$、10 項目、$k=20$。slow ティア）: $p_D=19.37$、$p_V=18.88$
  （$k$ の 20% 以内を要求）。`dic_d` $=6057.45$、`dic_v` $=6056.47$ に対して $\mathrm{AIC}=6058.57$（$0.25k=5$ 以内を
  要求。以前の `dic_v` である $\bar D+p_V$ は 6056.96）。すべての傾きをドローごとに 1 に制約すると、どちらの DIC も
  10 より大きく増える（実測 40.3 と 52.7）。
  `compare_elpd` は 2PL を 1 位にし、差は $-19.8$（標準誤差 7.9）、2 種類の重みはどちらも半分を超える。

## 参考文献
- Ackerman, T. A. (1994). Using multidimensional item response theory to understand what items and tests are measuring. *Applied Measurement in Education*, 7(4), 255–278.
- Aitchison, J., & Shen, S. M. (1980). Logistic-normal distributions: Some properties and uses. *Biometrika*, 67(2), 261–272.
- Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on Automatic Control*, 19(6), 716–723.
- Albert, J. H. (1992). Bayesian estimation of normal ogive item response curves using Gibbs sampling. *Journal of Educational Statistics*, 17(3), 251–269.
- Albert, J. H., & Chib, S. (1993). Bayesian analysis of binary and polychotomous response data. *Journal of the American Statistical Association*, 88(422), 669–679.
- Asparouhov, T. (2005). Sampling weights in latent variable modeling. *Structural Equation Modeling*, 12(3), 411–434.
- Azevedo, C. L. N., Andrade, D. F., & Fox, J.-P. (2012). A Bayesian generalized multiple group IRT model with model-fit assessment tools. *Computational Statistics & Data Analysis*, 56(12), 4399–4412.
- Aßmann, C., Boysen-Hogrefe, J., & Pape, M. (2016). Bayesian analysis of static and dynamic factor models: An ex-post approach towards the rotation problem. *Journal of Econometrics*, 192(1), 190–206.
- Auerswald, M., & Moshagen, M. (2019). How to determine the number of factors to retain in exploratory factor analysis: A comparison of extraction methods under realistic conditions. *Psychological Methods*, 24(4), 468–491.
- Barnard, J., & Rubin, D. B. (1999). Small-sample degrees of freedom with multiple imputation. *Biometrika*, 86(4), 948–955.
- Barton, M. A., & Lord, F. M. (1981). An upper asymptote for the three-parameter logistic item-response model. *ETS Research Report Series*, RR-81-20.
- Barrett, M. D., & van der Linden, W. J. (2019). Estimating linking functions for response model parameters. *Journal of Educational and Behavioral Statistics*, 44(2), 180–209.
- Battauz, M. (2013). IRT test equating in complex linkage plans. *Psychometrika*, 78(3), 464–480.
- Battauz, M. (2017). Multiple equating of separate IRT calibrations. *Psychometrika*, 82(3), 610–636.
- Béguin, A. A., & Glas, C. A. W. (1998). *MCMC estimation of multidimensional IRT models* (Research Report 98-14). University of Twente.
- Béguin, A. A., & Glas, C. A. W. (2001). MCMC estimation and some model-fit analysis of multidimensional IRT models. *Psychometrika*, 66(4), 541–561.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *JRSS B*, 57(1), 289–300.
- Bernaards, C. A., & Jennrich, R. I. (2005). Gradient projection algorithms and software for arbitrary rotation criteria in factor analysis. *Educational and Psychological Measurement*, 65(5), 676–696.
- Berndt, E. R., Hall, B. H., Hall, R. E., & Hausman, J. A. (1974). Estimation and inference in nonlinear structural models. *Annals of Economic and Social Measurement*, 3(4), 653–665.
- Bertsekas, D. P. (1982). Projected Newton methods for optimization problems with simple constraints. *SIAM Journal on Control and Optimization*, 20(2), 221–246.
- Betancourt, M. (2017). A conceptual introduction to Hamiltonian Monte Carlo. *arXiv:1701.02434*.
- Binder, D. A. (1983). On the variances of asymptotically normal estimators from complex surveys. *International Statistical Review*, 51(3), 279–292.
- Birnbaum, A. (1968). Some latent trait models and their use in inferring an examinee's ability. In F. M. Lord & M. R. Novick, *Statistical Theories of Mental Test Scores* (pp. 397–479). Addison-Wesley.
- Bock, R. D. (1972). Estimating item parameters and latent ability when responses are scored in two or more nominal categories. *Psychometrika*, 37(1), 29–51.
- Bock, R. D., & Aitkin, M. (1981). Marginal maximum likelihood estimation of item parameters: Application of an EM algorithm. *Psychometrika*, 46, 443–459.
- Bock, R. D., & Lieberman, M. (1970). Fitting a response model for n dichotomously scored items. *Psychometrika*, 35, 179–197.
- Bock, R. D., & Mislevy, R. J. (1982). Adaptive EAP estimation of ability in a microcomputer environment. *Applied Psychological Measurement*, 6(4), 431–444.
- Bock, R. D., Gibbons, R., & Muraki, E. (1988). Full-information item factor analysis. *Applied Psychological Measurement*, 12(3), 261–280.
- Bollen, K. A. (1989). *Structural Equations with Latent Variables*. Wiley.
- Bolt, D. M., Cohen, A. S., & Wollack, J. A. (2001). A mixture item response model for multiple-choice data. *Journal of Educational and Behavioral Statistics*, 26(4), 381–409.
- Bou-Rabee, N., & Sanz-Serna, J. M. (2017). Randomized Hamiltonian Monte Carlo. *Annals of Applied Probability*, 27(4), 2159–2194.
- Braeken, J. (2011). A boundary mixture approach to violations of conditional independence. *Psychometrika*, 76(1), 57–76.
- Braeken, J., Tuerlinckx, F., & De Boeck, P. (2007). Copula functions for residual dependency. *Psychometrika*, 72(3), 393–411.
- Braeken, J., & van Assen, M. A. L. M. (2017). An empirical Kaiser criterion. *Psychological Methods*, 22(3), 450–466.
- Braun, H. I., & Holland, P. W. (1982). Observed-score test equating: A mathematical analysis of some ETS equating procedures. In P. W. Holland & D. B. Rubin (Eds.), *Test Equating* (pp. 9–49). Academic Press.
- Browne, M. W. (1972). Oblique rotation to a partially specified target. *British Journal of Mathematical and Statistical Psychology*, 25(2), 207–212.
- Cai, L. (2010). A two-tier full-information item factor analysis model with applications. *Psychometrika*, 75(4), 581–612.
- Cai, L. (2010). High-dimensional exploratory item factor analysis by a Metropolis–Hastings Robbins–Monro algorithm. *Psychometrika*, 75(1), 33–57.
- Cai, L. (2010). Metropolis–Hastings Robbins–Monro algorithm for confirmatory item factor analysis. *Journal of Educational and Behavioral Statistics*, 35(3), 307–335.
- Candell, G. L., & Drasgow, F. (1988). An iterative procedure for linking metrics and assessing item bias in item response theory. *Applied Psychological Measurement*, 12(3), 253–260.
- Carvalho, C. M., Chang, J., Lucas, J. E., Nevins, J. R., Wang, Q., & West, M. (2008). High-dimensional sparse factor modeling: Applications in gene expression genomics. *Journal of the American Statistical Association*, 103(484), 1438–1456.
- Casella, G., & Berger, R. L. (2002). *Statistical Inference* (2nd ed.). Duxbury.
- Chalmers, R. P. (2012). mirt: A multidimensional item response theory package for the R environment. *Journal of Statistical Software*, 48(6).
- Chalmers, R. P. (2018). Model-based measures for detecting and quantifying response bias. *Psychometrika*, 83(3), 696–732.
- Chalmers, R. P., Falk, C. F., & Reise, S. P. (2026). A general approach for estimating projective IRT models. *Applied Psychological Measurement*. https://doi.org/10.1177/01466216261474955
- Chalmers, R. P., Pek, J., & Liu, Y. (2017). Profile-likelihood confidence intervals in item response theory models. *Multivariate Behavioral Research*, 52(5), 533–550.
- Charbonnier, P., Blanc-Féraud, L., Aubert, G., & Barlaud, M. (1997). Deterministic edge-preserving regularization in computed imaging. *IEEE Transactions on Image Processing*, 6(2), 298–311.
- Chen, W.-H., & Thissen, D. (1997). Local dependence indexes for item pairs using item response theory. *Journal of Educational and Behavioral Statistics*, 22(3), 265–289.
- Christensen, K. B., Makransky, G., & Horton, M. (2017). Critical values for Yen's Q3: Identification of local dependence in the Rasch model using residual correlations. *Applied Psychological Measurement*, 41(3), 178–194.
- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1), 37–46.
- Cook, R. D., & Johnson, M. E. (1981). A family of distributions for modelling non-elliptically symmetric multivariate data. *JRSS B*, 43(2), 210–218.
- Cowles, M. K. (1996). Accelerating Monte Carlo Markov chain convergence for cumulative-link generalized linear models. *Statistics and Computing*, 6(2), 101–111.
- Edwards, M. C. (2010). A Markov chain Monte Carlo approach to confirmatory item factor analysis. *Psychometrika*, 75(3), 474–497.
- Erosheva, E. A., & Curtis, S. M. (2017). Dealing with reflection invariance in Bayesian factor analysis. *Psychometrika*, 82(2), 295–307.
- Fox, J.-P., & Glas, C. A. W. (2001). Bayesian estimation of a multilevel IRT model using Gibbs sampling. *Psychometrika*, 66(2), 271–288.
- Barnard, J., McCulloch, R., & Meng, X.-L. (2000). Modeling covariance matrices in terms of standard deviations and correlations, with application to shrinkage. *Statistica Sinica*, 10(4), 1281–1311.
- Geweke, J. (1989). Bayesian inference in econometric models using Monte Carlo integration. *Econometrica*, 57(6), 1317–1339.
- Geweke, J., & Zhou, G. (1996). Measuring the pricing error of the arbitrage pricing theory. *Review of Financial Studies*, 9(2), 557–587.
- He, Y., Cui, Z., & Osterlind, S. J. (2015). New robust scale transformation methods in the presence of outlying common items. *Applied Psychological Measurement*, 39(8), 613–626.
- Huber, P. J. (1964). Robust estimation of a location parameter. *The Annals of Mathematical Statistics*, 35(1), 73–101.
- Huo, Y., de la Torre, J., Mun, E.-Y., Kim, S.-Y., Ray, A. E., Jiao, Y., & White, H. R. (2015). A hierarchical multi-unidimensional IRT approach for analyzing sparse, multi-group data for integrative data analysis. *Psychometrika*, 80(3), 834–855.
- Imai, K., & van Dyk, D. A. (2005). A Bayesian analysis of the multinomial probit model using marginal data augmentation. *Journal of Econometrics*, 124(2), 311–334.
- Jewsbury, P. A., Nydick, S. W., Liao, M., & Chen, S. (2026). Bayesian consensus calibration of continuously evolving IRT item banks. arXiv:2609.13590.
- Joe, H. (2006). Generating random correlation matrices based on partial correlations. *Journal of Multivariate Analysis*, 97(10), 2177–2189.
- Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly*, 2(1–2), 83–97.
- Lin, Z. (2019). Riemannian geometry of symmetric positive definite matrices via Cholesky decomposition. *SIAM Journal on Matrix Analysis and Applications*, 40(4), 1353–1370.
- Liu, X., & Daniels, M. J. (2006). A new algorithm for simulating a correlation matrix based on parameter expansion and reparameterization. *Journal of Computational and Graphical Statistics*, 15(4), 897–914.
- Lewandowski, D., Kurowicka, D., & Joe, H. (2009). Generating random correlation matrices based on vines and extended onion method. *Journal of Multivariate Analysis*, 100(9), 1989–2001.
- Lopes, H. F., & West, M. (2004). Bayesian model assessment in factor analysis. *Statistica Sinica*, 14(1), 41–67.
- Marco, G. L. (1977). Item characteristic curve solutions to three intractable testing problems. *Journal of Educational Measurement*, 14(2), 139–160.
- Papastamoulis, P., & Ntzoufras, I. (2022). On the identifiability of Bayesian factor analytic models. *Statistics and Computing*, 32, 23.
- Robitzsch, A. (2020). Robust Haebara linking for many groups: Performance in the case of uniform DIF. *Psych*, 2(3), 155–173.
- Sahu, S. K. (2002). Bayesian estimation and model choice in item response models. *Journal of Statistical Computation and Simulation*, 72(3), 217–232.
- Gelman, A. (2006). Prior distributions for variance parameters in hierarchical models. *Bayesian Analysis*, 1(3), 515–534.
- Geweke, J. (2004). Getting it right: Joint distribution tests of posterior simulators. *Journal of the American Statistical Association*, 99(467), 799–804.
- Geyer, C. J. (1992). Practical Markov chain Monte Carlo. *Statistical Science*, 7(4), 473–483.
- Gu, M. G., & Kong, F. H. (1998). A stochastic approximation algorithm with Markov chain Monte-Carlo method for incomplete data estimation problems. *Proceedings of the National Academy of Sciences*, 95(13), 7270–7274.
- Hastings, W. K. (1970). Monte Carlo sampling methods using Markov chains and their applications. *Biometrika*, 57(1), 97–109.
- Hayashi, K., Bentler, P. M., & Yuan, K.-H. (2007). On the likelihood ratio test for the number of factors in exploratory factor analysis. *Structural Equation Modeling*, 14(3), 505–526.
- Hendrickson, A. E., & White, P. O. (1964). Promax: A quick method for rotation to oblique simple structure. *British Journal of Statistical Psychology*, 17(1), 65–70.
- Jennrich, R. I. (1973). Standard errors for obliquely rotated factor loadings. *Psychometrika*, 38(4), 593–604.
- Jennrich, R. I. (2001). A simple general procedure for orthogonal rotation. *Psychometrika*, 66(2), 289–306.
- Jennrich, R. I. (2002). A simple general method for oblique rotation. *Psychometrika*, 67(1), 7–19.
- Jennrich, R. I., & Bentler, P. M. (2011). Exploratory bi-factor analysis. *Psychometrika*, 76(4), 537–549.
- Jennrich, R. I., & Sampson, P. F. (1966). Rotation for simple loadings. *Psychometrika*, 31(3), 313–323.
- Kaiser, H. F. (1958). The varimax criterion for analytic rotation in factor analysis. *Psychometrika*, 23(3), 187–200.
- Liu, J. S., & Sabatti, C. (2000). Generalised Gibbs sampler and multigrid Monte Carlo for Bayesian computation. *Biometrika*, 87(2), 353–369.
- Liu, J. S., & Wu, Y. N. (1999). Parameter expansion for data augmentation. *Journal of the American Statistical Association*, 94(448), 1264–1274.
- Liu, J. S., Wong, W. H., & Kong, A. (1994). Covariance structure of the Gibbs sampler with applications to the comparisons of estimators and augmentation schemes. *Biometrika*, 81(1), 27–40.
- Phan, D., Pradhan, N., & Jankowiak, M. (2019). Composable effects for flexible and accelerated probabilistic programming in NumPyro. *arXiv:1912.11554*.
- Papaspiliopoulos, O., Roberts, G. O., & Sköld, M. (2007). A general framework for the parametrization of hierarchical models. *Statistical Science*, 22(1), 59–73.
- Polson, N. G., Scott, J. G., & Windle, J. (2013). Bayesian inference for logistic models using Pólya–Gamma latent variables. *Journal of the American Statistical Association*, 108(504), 1339–1349.
- Pratt, J. W. (1981). Concavity of the log likelihood. *Journal of the American Statistical Association*, 76(373), 103–106.
- Rubin, D. B. (1981). The Bayesian bootstrap. *The Annals of Statistics*, 9(1), 130–134.
- Rubin, D. B. (1987). *Multiple imputation for nonresponse in surveys*. Wiley.
- Schönemann, P. H. (1966). A generalized solution of the orthogonal Procrustes problem. *Psychometrika*, 31(1), 1–10.
- Tresp, V. (2000). A Bayesian committee machine. *Neural Computation*, 12(11), 2719–2741.
- van Dyk, D. A., & Meng, X.-L. (2001). The art of data augmentation. *Journal of Computational and Graphical Statistics*, 10(1), 1–50.
- van Dyk, D. A., & Park, T. (2008). Partially collapsed Gibbs samplers: Theory and methods. *Journal of the American Statistical Association*, 103(482), 790–796.
- van der Linden, W. J., & Barrett, M. D. (2016). Linking item response model parameters. *Psychometrika*, 81(3), 650–673. Erratum: *Psychometrika*, 82(1), 273 (2017).
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C. (2021). Rank-normalization, folding, and localization: An improved $\widehat{R}$ for assessing convergence of MCMC. *Bayesian Analysis*, 16(2), 667–718.
- von Davier, M. (2005). *A general diagnostic model applied to language testing data* (ETS Research Report RR-05-16). Educational Testing Service.
- von Davier, M., Gonzalez, E., & Mislevy, R. J. (2009). What are plausible values and why are they useful? *IERI Monograph Series*, 2, 9–36.
- Davison, A. C., & Hinkley, D. V. (1997). *Bootstrap Methods and Their Application*. Cambridge University Press.
- De Boeck, P., & Wilson, M. (Eds.). (2004). *Explanatory Item Response Models: A Generalized Linear and Nonlinear Approach*. Springer.
- De Bortoli, V., Durmus, A., Pereyra, M., & Vidal, A. F. (2021). Efficient stochastic optimisation by unadjusted Langevin Monte Carlo: Application to maximum marginal likelihood and empirical Bayesian estimation. *Statistics and Computing*, 31(3).
- Devroye, L. (1986). *Non-Uniform Random Variate Generation*. Springer.
- Drasgow, F., & Lissak, R. I. (1983). Modified parallel analysis: A procedure for examining the latent dimensionality of dichotomously scored item responses. *Journal of Applied Psychology*, 68(3), 363–373.
- Drasgow, F., Levine, M. V., & Williams, E. A. (1985). Appropriateness measurement with polychotomous item response models and standardized indices. *British Journal of Mathematical and Statistical Psychology*, 38(1), 67–86.
- Drezner, Z., & Wesolowsky, G. O. (1990). On the computation of the bivariate normal integral. *Journal of Statistical Computation and Simulation*, 35(1–2), 101–107.
- Edwards, M. C., Houts, C. R., & Cai, L. (2018). A diagnostic procedure to detect departures from local independence in item response theory models. *Psychological Methods*, 23(1), 138–149.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Embretson, S. E. (1999). Generating items during testing: Psychometric issues and models. *Psychometrika*, 64(4), 407–433.
- Firth, D. (1993). Bias reduction of maximum likelihood estimates. *Biometrika*, 80(1), 27–38.
- Fischer, G. H. (1973). The linear logistic test model as an instrument in educational research. *Acta Psychologica*, 37(6), 359–374.
- Frank, M. J. (1979). On the simultaneous associativity of $F(x, y)$ and $x + y - F(x, y)$. *Aequationes Mathematicae*, 19, 194–226.
- Fischer, G. H., & Ponocny, I. (1994). An extension of the partial credit model with an application to the measurement of change. *Psychometrika*, 59(2), 177–192.
- Froelich, A. G., & Habing, B. (2008). Conditional covariance-based subtest selection for DIMTEST. *Applied Psychological Measurement*, 32(2), 138–155.
- Garrido, L. E., Abad, F. J., & Ponsoda, V. (2013). A new look at Horn's parallel analysis with ordinal variables. *Psychological Methods*, 18(4), 454–474.
- Genz, A. (2004). Numerical computation of rectangular bivariate and trivariate normal and t probabilities. *Statistics and Computing*, 14(3), 251–260.
- Genz, A., & Keister, B. D. (1996). Fully symmetric interpolatory rules for multiple integrals over infinite regions with Gaussian weight. *Journal of Computational and Applied Mathematics*, 71(2), 299–309.
- Gerstner, T., & Griebel, M. (1998). Numerical integration using sparse grids. *Numerical Algorithms*, 18(3–4), 209–232.
- Gibbons, R. D., & Hedeker, D. R. (1992). Full-information item bi-factor analysis. *Psychometrika*, 57(3), 423–436.
- Glas, C. A. W. (1998). Detection of differential item functioning using Lagrange multiplier tests. *Statistica Sinica*, 8(3), 647–667.
- Glas, C. A. W. (1999). Modification indices for the 2-PL and the nominal response model. *Psychometrika*, 64(3), 273–294.
- Glorfeld, L. W. (1995). An improvement on Horn's parallel analysis methodology for selecting the correct number of factors to retain. *Educational and Psychological Measurement*, 55(3), 377–393.
- Golino, H. F., & Epskamp, S. (2017). Exploratory graph analysis: A new approach for estimating the number of dimensions in psychological research. *PLoS ONE*, 12(6), e0174035.
- Golub, G. H., & Welsch, J. H. (1969). Calculation of Gauss quadrature rules. *Mathematics of Computation*, 23(106), 221–230.
- González, J., Wiberg, M., & von Davier, A. A. (2016). A note on the Poisson's binomial distribution in item response theory. *Applied Psychological Measurement*, 40(4), 302–310.
- Goretzko, D., & Bühner, M. (2020). One model to rule them all? Using machine learning algorithms to determine the number of factors in exploratory factor analysis. *Psychological Methods*, 25(6), 776–786.
- Green, B. F., Bock, R. D., Humphreys, L. G., Linn, R. L., & Reckase, M. D. (1984). Technical guidelines for assessing computerized adaptive tests. *Journal of Educational Measurement*, 21(4), 347–360.
- Haebara, T. (1980). Equating logistic ability scales by a weighted least squares method. *Japanese Psychological Research*, 22(3), 144–149.
- Halton, J. H. (1960). On the efficiency of certain quasi-random sequences of points in evaluating multi-dimensional integrals. *Numerische Mathematik*, 2, 84–90.
- Hannan, E. J., & Quinn, B. G. (1979). The determination of the order of an autoregression. *JRSS B*, 41(2), 190–195.
- Hanson, B. A., & Brennan, R. L. (1990). An investigation of classification consistency indexes estimated under alternative strong true score models. *Journal of Educational Measurement*, 27(4), 345–359.
- Harman, H. H., & Jones, W. H. (1966). Factor analysis by minimizing residuals (minres). *Psychometrika*, 31(3), 351–368.
- Heiss, F., & Winschel, V. (2008). Likelihood approximation by numerical integration on sparse grids. *Journal of Econometrics*, 144(1), 62–80.
- Hesterberg, T. (1995). Weighted average importance sampling and defensive mixture distributions. *Technometrics*, 37(2), 185–194.
- Hoffman, M. D., & Gelman, A. (2014). The No-U-Turn sampler: Adaptively setting path lengths in Hamiltonian Monte Carlo. *Journal of Machine Learning Research*, 15, 1593–1623.
- Holland, P. W., & Thayer, D. T. (1988). Differential item performance and the Mantel–Haenszel procedure. In H. Wainer & H. I. Braun (Eds.), *Test Validity* (pp. 129–145). Erlbaum.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- Hong, Y. (2013). On computing the distribution function for the Poisson binomial distribution. *Computational Statistics & Data Analysis*, 59, 41–51.
- Horn, J. L. (1965). A rationale and test for the number of factors in factor analysis. *Psychometrika*, 30(2), 179–185.
- Houts, C. R., & Cai, L. (n.d.). *flexMIRT user's manual: Flexible multilevel multidimensional item analysis and test scoring* (versions 3.5–3.7). Vector Psychometric Group.
- Huber, P. J. (1967). The behavior of maximum likelihood estimates under nonstandard conditions. In *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability* (Vol. 1, pp. 221–233). University of California Press.
- Humphreys, L. G., & Ilgen, D. R. (1969). Note on a criterion for the number of common factors. *Educational and Psychological Measurement*, 29(3), 571–578.
- Huynh, H., & Meyer, P. (2010). Use of robust z in detecting unstable items in item response theory models. *Practical Assessment, Research & Evaluation*, 15(2).
- Ip, E. H. (2010). Empirically indistinguishable multidimensional IRT and locally dependent unidimensional item response models. *British Journal of Mathematical and Statistical Psychology*, 63(2), 395–416.
- Jang, E. E., & Roussos, L. (2007). An investigation into the dimensionality of TOEFL using conditional covariance-based nonparametric approach. *Journal of Educational Measurement*, 44(1), 1–21.
- Joe, H. (2014). *Dependence Modeling with Copulas*. Chapman & Hall/CRC.
- Jodoin, M. G., & Gierl, M. J. (2001). Evaluating type I error and power rates using an effect size measure with the logistic regression procedure for DIF detection. *Applied Measurement in Education*, 14(4), 329–349.
- Jöreskog, K. G. (1967). Some contributions to maximum likelihood factor analysis. *Psychometrika*, 32(4), 443–482.
- Kim, S. (2006). A comparative study of IRT fixed parameter calibration methods. *Journal of Educational Measurement*, 43, 355–381.
- Kim, S., & Lee, W.-C. (2006). An extension of four IRT linking methods for mixed-format tests. *Journal of Educational Measurement*, 43(3), 193–213.
- Köhler, C., Robitzsch, A., & Hartig, J. (2020). A bias-corrected RMSD item fit statistic: An evaluation and comparison to alternatives. *Journal of Educational and Behavioral Statistics*, 45(3), 251–273.
- Kong, A. (1992). *A note on importance sampling using standardized weights* (Technical Report 348). Department of Statistics, University of Chicago.
- Kolen, M. J., & Brennan, R. L. (2014). *Test Equating, Scaling, and Linking: Methods and Practices* (3rd ed.). Springer.
- Kopf, J., Zeileis, A., & Strobl, C. (2015). Anchor selection strategies for DIF analysis: Review, assessment, and new approaches. *Educational and Psychological Measurement*, 75(1), 22–56.
- Landis, J. R., Heyman, E. R., & Koch, G. G. (1978). Average partial association in three-way contingency tables: A review and discussion of alternative tests. *International Statistical Review*, 46(3), 237–254.
- Lathrop, Q. N., & Cheng, Y. (2013). Two approaches to estimation of classification accuracy rate under item response theory. *Applied Psychological Measurement*, 37(3), 226–241.
- Le Cam, L. (1960). An approximation theorem for the Poisson binomial distribution. *Pacific Journal of Mathematics*, 10(4), 1181–1197.
- Lee, W.-C. (2010). Classification consistency and accuracy for complex assessments using item response theory. *Journal of Educational Measurement*, 47(1), 1–17.
- Li, Y. H., & Lissitz, R. W. (2000). An evaluation of the accuracy of multidimensional IRT linking. *Applied Psychological Measurement*, 24(2), 115–138.
- Liu, I.-M., & Agresti, A. (1996). Mantel–Haenszel-type inference for cumulative odds ratios with a stratified ordinal response. *Biometrics*, 52(4), 1223–1234.
- Livingston, S. A., & Lewis, C. (1995). Estimating the consistency and accuracy of classifications based on test scores. *Journal of Educational Measurement*, 32(2), 179–197.
- Lord, F. M. (1980). *Applications of Item Response Theory to Practical Testing Problems*. Erlbaum.
- Lord, F. M. (1980). *Applications of Item Response Theory to Practical Testing Problems*. Lawrence Erlbaum.
- Lord, F. M. (1982). Standard error of an equating by item response theory. *Applied Psychological Measurement*, 6(4), 463–472.
- Lord, F. M., & Wingersky, M. S. (1984). Comparison of IRT true-score and equipercentile observed-score "equatings." *Applied Psychological Measurement*, 8(4), 453–461.
- Lorenzo-Seva, U., Timmerman, M. E., & Kiers, H. A. L. (2011). The Hull method for selecting the number of common factors. *Multivariate Behavioral Research*, 46(2), 340–364.
- Louis, T. A. (1982). Finding the observed information matrix when using the EM algorithm. *JRSS B*, 44, 226–233.
- MacCallum, R. C., Browne, M. W., & Sugawara, H. M. (1996). Power analysis and determination of sample size for covariance structure modeling. *Psychological Methods*, 1(2), 130–149.
- Mantel, N. (1963). Chi-square tests with one degree of freedom: Extensions of the Mantel–Haenszel procedure. *Journal of the American Statistical Association*, 58(303), 690–700.
- Mantel, N., & Haenszel, W. (1959). Statistical aspects of the analysis of data from retrospective studies of disease. *Journal of the National Cancer Institute*, 22(4), 719–748.
- Masters, G. N. (1982). A Rasch model for partial credit scoring. *Psychometrika*, 47, 149–174.
- Maydeu-Olivares, A., & Joe, H. (2005). Limited- and full-information estimation and goodness-of-fit testing in $2^n$ contingency tables: A unified framework. *Journal of the American Statistical Association*, 100(471), 1009–1020.
- Maydeu-Olivares, A., & Joe, H. (2006). Limited information goodness-of-fit testing in multidimensional contingency tables. *Psychometrika*, 71(4), 713–732.
- Maydeu-Olivares, A., & Joe, H. (2014). Assessing approximate fit in categorical data analysis. *Multivariate Behavioral Research*, 49(4), 305–328.
- McLachlan, G. J., & Peel, D. (2000). *Finite Mixture Models*. Wiley.
- Metropolis, N., Rosenbluth, A. W., Rosenbluth, M. N., Teller, A. H., & Teller, E. (1953). Equation of state calculations by fast computing machines. *Journal of Chemical Physics*, 21(6), 1087–1092.
- Meade, A. W. (2010). A taxonomy of effect size measures for the differential functioning of items and scales. *Journal of Applied Psychology*, 95(4), 728–743.
- Luo, Dong, Liu, Liu, & Merkle (2026). Bayesian evaluation for latent variable models: A tutorial on computing information criteria and Bayes factors with the R package bleval. *Psychological Methods*. https://doi.org/10.1037/met0000852
- Merkle, E. C., Furr, D., & Rabe-Hesketh, S. (2019). Bayesian comparison of latent variable models: Conditional versus marginal likelihoods. *Psychometrika*, 84(3), 802–829.
- Gelman, A., Hwang, J., & Vehtari, A. (2014). Understanding predictive information criteria for Bayesian models. *Statistics and Computing*, 24(6), 997–1016.
- Vehtari, A., Gelman, A., & Gabry, J. (2017). Practical Bayesian model evaluation using leave-one-out cross-validation and WAIC. *Statistics and Computing*, 27(5), 1413–1432.
- Vehtari, A., Simpson, D., Gelman, A., Yao, Y., & Gabry, J. (2024). Pareto smoothed importance sampling. *Journal of Machine Learning Research*, 25(72), 1–58.
- Watanabe, S. (2010). Asymptotic equivalence of Bayes cross validation and widely applicable information criterion in singular learning theory. *Journal of Machine Learning Research*, 11, 3571–3594.
- Celeux, G., Forbes, F., Robert, C. P., & Titterington, D. M. (2006). Deviance information criteria for missing data models. *Bayesian Analysis*, 1(4), 651–673.
- Drton, M., & Plummer, M. (2017). A Bayesian information criterion for singular models. *Journal of the Royal Statistical Society: Series B*, 79(2), 323–380. https://doi.org/10.1111/rssb.12187
- Friel, N., McKeone, J. P., Oates, C. J., & Pettitt, A. N. (2017). Investigation of the widely applicable Bayesian information criterion. *Statistics and Computing*, 27, 833–844. https://doi.org/10.1007/s11222-016-9657-y
- Fujimoto, K. A., & Falk, C. F. (2024). The accuracy of Bayesian model fit indices in selecting among multidimensional item response theory models. *Educational and Psychological Measurement*, 84(2), 217–244. https://doi.org/10.1177/00131644231165520
- Gronau, Q. F., Sarafoglou, A., Matzke, D., Ly, A., Boehm, U., Marsman, M., Leslie, D. S., Forster, J. J., Wagenmakers, E.-J., & Steingroever, H. (2017). A tutorial on bridge sampling. *Journal of Mathematical Psychology*, 81, 80–97. arXiv:1703.05984.
- Imai, T. (2019). On the overestimation of widely applicable Bayesian information criterion. *arXiv:1908.10572*.
- Li, Y., Yu, J., & Zeng, T. (2020). Deviance information criterion for latent variable models and misspecified models. *Journal of Econometrics*, 216(2), 450–493.
- Luo, Y., & Al-Harbi, K. (2017). Performances of LOO and WAIC as IRT model selection methods. *Psychological Test and Assessment Modeling*, 59(2), 183–205.
- Magnusson, M., Andersen, M. R., Jonasson, J., & Vehtari, A. (2019). Bayesian leave-one-out cross-validation for large data. *Proceedings of the 36th International Conference on Machine Learning*, PMLR 97, 4244–4253.
- Meng, X.-L., & Wong, W. H. (1996). Simulating ratios of normalizing constants via a simple identity: A theoretical exploration. *Statistica Sinica*, 6(4), 831–860.
- Merkle, E. C. (2026). Nuances of information criteria for Bayesian psychometric models. *Methodology*, 22(3), 195–224. https://doi.org/10.5964/meth.20361
- Paananen, T., Piironen, J., Bürkner, P.-C., & Vehtari, A. (2021). Implicitly adaptive importance sampling. *Statistics and Computing*, 31, 16.
- Plummer, M. (2008). Penalized loss functions for Bayesian model comparison. *Biostatistics*, 9(3), 523–539. https://doi.org/10.1093/biostatistics/kxm049
- Silva, L. A., & Zanella, G. (2024). Robust leave-one-out cross-validation for high-dimensional Bayesian models. *Journal of the American Statistical Association*, 119(547), 2369–2381.
- Sivula, T., Magnusson, M., Matamoros, A. A., & Vehtari, A. (2025). Uncertainty in Bayesian leave-one-out cross-validation based model comparison. *Bayesian Analysis*. https://doi.org/10.1214/25-BA1569 (arXiv:2008.10296).
- Spiegelhalter, D. J., Best, N. G., Carlin, B. P., & van der Linde, A. (2002). Bayesian measures of model complexity and fit. *Journal of the Royal Statistical Society: Series B*, 64(4), 583–639.
- Suzuki, J. (2026). Selecting the number of ability dimensions in item response theory using singular BIC. *arXiv:2610.26144*.
- Watanabe, S. (2013). A widely applicable Bayesian information criterion. *Journal of Machine Learning Research*, 14, 867–897.
- Xiao, X., & Rabe-Hesketh, S. (2026). A parameterization-invariant DIC. *arXiv:2605.27844*.
- Yao, Y., Vehtari, A., Simpson, D., & Gelman, A. (2018). Using stacking to average Bayesian predictive distributions. *Bayesian Analysis*, 13(3), 917–1007.
- Zhang, J., & Stephens, M. A. (2009). A new and efficient estimation method for the generalized Pareto distribution. *Technometrics*, 51(3), 316–325.
- Mislevy, R. J. (1984). Estimating latent distributions. *Psychometrika*, 49(3), 359–381.
- Mislevy, R. J. (1985). Estimation of latent group effects. *Journal of the American Statistical Association*, 80(392), 993–997.
- Mislevy, R. J. (1986). Bayes modal estimation in item response models. *Psychometrika*, 51, 177–195.
- Mislevy, R. J. (1991). Randomization-based inference about latent variables from complex samples. *Psychometrika*, 56(2), 177–196.
- Muraki, E. (1992). A generalized partial credit model: Application of an EM algorithm. *Applied Psychological Measurement*, 16, 159–176.
- Nandakumar, R., & Stout, W. (1993). Refinements of Stout's procedure for assessing latent trait unidimensionality. *Journal of Educational Statistics*, 18(1), 41–68.
- Neal, R. M. (1998). Suppressing random walks in Markov chain Monte Carlo using ordered overrelaxation. In M. I. Jordan (Ed.), *Learning in Graphical Models* (pp. 205–228). Kluwer.
- Neal, R. M. (2011). MCMC using Hamiltonian dynamics. In S. Brooks, A. Gelman, G. L. Jones, & X.-L. Meng (Eds.), *Handbook of Markov Chain Monte Carlo* (pp. 113–162). Chapman & Hall/CRC.
- Nelsen, R. B. (2006). *An Introduction to Copulas* (2nd ed.). Springer.
- Nikoloulopoulos, A. K., & Joe, H. (2015). Factor copula models for item response data. *Psychometrika*, 80(1), 126–150.
- O'Connor, B. P. (2000). SPSS and SAS programs for determining the number of components using parallel analysis and Velicer's MAP test. *Behavior Research Methods, Instruments, & Computers*, 32(3), 396–402.
- Oakes, D. (1999). Direct calculation of the information matrix via the EM algorithm. *JRSS B*, 61, 479–482.
- Oehlert, G. W. (1992). A note on the delta method. *The American Statistician*, 46(1), 27–29.
- Ogasawara, H. (2001). Standard errors of item response theory equating/linking by response function methods. *Applied Psychological Measurement*, 25(1), 53–67.
- Ogasawara, H. (2003). Asymptotic standard errors of IRT observed-score equating methods. *Psychometrika*, 68(2), 193–211.
- Oka, M., Chen, Y., & Moustaki, I. (2025). Boosting stochastic optimisation for high-dimensional latent variable models. arXiv:2406.09311v3.
- Olsson, U. (1979). Maximum likelihood estimation of the polychoric correlation coefficient. *Psychometrika*, 44(4), 443–460.
- Orlando, M., & Thissen, D. (2000). Likelihood-based item-fit indices for dichotomous item response theory models. *Applied Psychological Measurement*, 24(1), 50–64.
- Orlando, M., & Thissen, D. (2003). Further investigation of the performance of S-X2: An item fit index for use with dichotomous item response theory models. *Applied Psychological Measurement*, 27(4), 289–298.
- Oshima, T. C., Davey, T. C., & Lee, K. (2000). Multidimensional linking: Four practical approaches. *Journal of Educational Measurement*, 37(4), 357–373.
- Owen, D. B. (1956). Tables for computing bivariate normal probabilities. *The Annals of Mathematical Statistics*, 27(4), 1075–1090.
- Penfield, R. D. (2001). Assessing differential item functioning among multiple groups: A comparison of three Mantel–Haenszel procedures. *Applied Measurement in Education*, 14(3), 235–259.
- Penfield, R. D., & Algina, J. (2003). Applying the Liu–Agresti estimator of the cumulative common odds ratio to DIF detection in polytomous items. *Journal of Educational Measurement*, 40(4), 353–370.
- Phillips, A., & Holland, P. W. (1987). Estimators of the variance of the Mantel–Haenszel log-odds-ratio estimate. *Biometrics*, 43(2), 425–431.
- Plackett, R. L. (1954). A reduction formula for normal multivariate integrals. *Biometrika*, 41(3–4), 351–360.
- Polyak, B. T., & Juditsky, A. B. (1992). Acceleration of stochastic approximation by averaging. *SIAM Journal on Control and Optimization*, 30(4), 838–855.
- Press, W. H., Teukolsky, S. A., Vetterling, W. T., & Flannery, B. P. (2007). *Numerical Recipes: The Art of Scientific Computing* (3rd ed.). Cambridge University Press.
- Ramsay, J. O. (1991). Kernel smoothing approaches to nonparametric item characteristic curve estimation. *Psychometrika*, 56(4), 611–630.
- Rao, C. R. (1948). Large sample tests of statistical hypotheses concerning several parameters with applications to problems of estimation. *Mathematical Proceedings of the Cambridge Philosophical Society*, 44(1), 50–57.
- Reckase, M. D. (2009). *Multidimensional Item Response Theory*. Springer.
- Reckase, M. D., & McKinley, R. L. (1991). The discriminating power of items that measure more than one dimension. *Applied Psychological Measurement*, 15(4), 361–373.
- Revelle, W. (2024). *psych: Procedures for psychological, psychometric, and personality research* (R package). Northwestern University.
- Roberts, J. S., Donoghue, J. R., & Laughlin, J. E. (2000). A general item response theory model for unfolding unidimensional polytomous responses. *Applied Psychological Measurement*, 24(1), 3–32.
- Robbins, H., & Monro, S. (1951). A stochastic approximation method. *Annals of Mathematical Statistics*, 22(3), 400–407.
- Roberts, G. O., & Rosenthal, J. S. (1998). Optimal scaling of discrete approximations to Langevin diffusions. *JRSS B*, 60(1), 255–268.
- Roberts, G. O., & Tweedie, R. L. (1996). Exponential convergence of Langevin distributions and their discrete approximations. *Bernoulli*, 2(4), 341–363.
- Robins, J., Breslow, N., & Greenland, S. (1986). Estimators of the Mantel–Haenszel variance consistent in both sparse data and large-strata limiting models. *Biometrics*, 42(2), 311–323.
- Rodriguez, A., Reise, S. P., & Haviland, M. G. (2016). Evaluating bifactor models: Calculating and interpreting statistical indices. *Psychological Methods*, 21(2), 137–150.
- Rost, J. (1990). Rasch models in latent classes: An integration of two approaches to item analysis. *Applied Psychological Measurement*, 14(3), 271–282.
- Rudner, L. M. (2001). Computing the expected proportions of misclassified examinees. *Practical Assessment, Research, and Evaluation*, 7, Article 14.
- Rudner, L. M. (2005). Expected classification accuracy. *Practical Assessment, Research, and Evaluation*, 10, Article 13.
- Ruppert, D. (1988). Efficient estimations from a slowly convergent Robbins–Monro process (Technical Report No. 781). School of Operations Research and Industrial Engineering, Cornell University.
- Ruscio, J., & Kaczetow, W. (2008). Simulating multivariate nonnormal data using an iterative algorithm. *Multivariate Behavioral Research*, 43(3), 355–381.
- Ruscio, J., & Roche, B. (2012). Determining the number of factors to retain in an exploratory factor analysis using comparison data of known factorial structure. *Psychological Assessment*, 24(2), 282–292.
- Samejima, F. (1969). Estimation of latent ability using a response pattern of graded scores. *Psychometrika Monograph*, 17.
- Schilling, S., & Bock, R. D. (2005). High-dimensional maximum marginal likelihood item factor analysis by adaptive quadrature. *Psychometrika*, 70(3), 533–555.
- Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics*, 6(2), 461–464.
- Sclove, S. L. (1987). Application of model-selection criteria to some problems in multivariate analysis. *Psychometrika*, 52(3), 333–343.
- Self, S. G., & Liang, K.-Y. (1987). Asymptotic properties of maximum likelihood estimators and likelihood ratio tests under nonstandard conditions. *Journal of the American Statistical Association*, 82(398), 605–610.
- Sinharay, S. (2016). Asymptotically correct standardization of person-fit statistics beyond dichotomous items. *Psychometrika*, 81(4), 992–1013.
- Skinner, C. J. (1989). Domain means, regression and multivariate analysis. In C. J. Skinner, D. Holt & T. M. F. Smith (Eds.), *Analysis of Complex Surveys* (pp. 59–87). Wiley.
- Smolyak, S. A. (1963). Quadrature and interpolation formulas for tensor products of certain classes of functions. *Soviet Mathematics Doklady*, 4, 240–243.
- Snijders, T. A. B. (2001). Asymptotic null distribution of person fit statistics with estimated person parameter. *Psychometrika*, 66(3), 331–342.
- Somes, G. W. (1986). The generalized Mantel–Haenszel statistic. *The American Statistician*, 40(2), 106–108.
- Stocking, M. L., & Lord, F. M. (1983). Developing a common metric in item response theory. *Applied Psychological Measurement*, 7(2), 201–210.
- Stout, W. (1987). A nonparametric approach for assessing latent trait unidimensionality. *Psychometrika*, 52(4), 589–617.
- Stout, W. (1990). A new item response theory modeling approach with applications to unidimensionality assessment and ability estimation. *Psychometrika*, 55(2), 293–325.
- Stout, W., Froelich, A. G., & Gao, F. (2001). Using resampling methods to produce an improved DIMTEST procedure. In A. Boomsma, M. A. J. van Duijn, & T. A. B. Snijders (Eds.), *Essays on Item Response Theory* (pp. 357–375). Springer.
- Stucky, B. D., Thissen, D., & Edelen, M. O. (2013). Using logistic approximations of marginal trace lines to develop short assessments. *Applied Psychological Measurement*, 37(1), 41–57.
- Swaminathan, H., & Gifford, J. A. (1986). Bayesian estimation in the three-parameter logistic model. *Psychometrika*, 51, 589–601.
- Swaminathan, H., & Rogers, H. J. (1990). Detecting differential item functioning using logistic regression procedures. *Journal of Educational Measurement*, 27(4), 361–370.
- Tchakaloff, V. (1957). Formules de cubatures mécaniques à coefficients non négatifs. *Bulletin des Sciences Mathématiques*, 81, 123–134.
- Thissen, D., & Wainer, H. (Eds.). (2001). *Test Scoring*. Lawrence Erlbaum Associates.
- Thissen, D., Cai, L., & Bock, R. D. (2010). The nominal categories item response model. In M. L. Nering & R. Ostini (Eds.), *Handbook of Polytomous Item Response Theory Models* (pp. 43–75). Routledge.
- Thissen, D., Pommerich, M., Billeaud, K., & Williams, V. S. L. (1995). Item response theory for scores on tests including polytomous items with ordered responses. *Applied Psychological Measurement*, 19(1), 39–49.
- Thissen, D., Steinberg, L., & Wainer, H. (1993). Detection of differential item functioning using the parameters of item response models. In P. W. Holland & H. Wainer (Eds.), *Differential Item Functioning* (pp. 67–113). Erlbaum.
- Tollenaar, N., & Mooijaart, A. (2003). Type I errors and power of the parametric bootstrap goodness-of-fit test: Full and limited information. *British Journal of Mathematical and Statistical Psychology*, 56(2), 271–288.
- Varadhan, R., & Roland, C. (2008). Simple and globally convergent methods for accelerating the convergence of any EM algorithm. *Scand. J. Statist.*, 35, 335–353.
- Velicer, W. F. (1976). Determining the number of components from the matrix of partial correlations. *Psychometrika*, 41(3), 321–327.
- Velicer, W. F., Eaton, C. A., & Fava, J. L. (2000). Construct explication through factor or component analysis: A review and evaluation of alternative procedures for determining the number of factors or components. In R. D. Goffin & E. Helmes (Eds.), *Problems and Solutions in Human Assessment* (pp. 41–71). Kluwer.
- Venzon, D. J., & Moolgavkar, S. H. (1988). A method for computing profile-likelihood-based confidence intervals. *Applied Statistics*, 37(1), 87–94.
- Volkova, A. Y. (1996). A refinement of the central limit theorem for sums of independent random indicators. *Theory of Probability and Its Applications*, 40(4), 791–794.
- Wald, A. (1943). Tests of statistical hypotheses concerning several parameters when the number of observations is large. *Transactions of the American Mathematical Society*, 54(3), 426–482.
- Wang, C. (2015). On latent trait estimation in multidimensional compensatory item response models. *Psychometrika*, 80(2), 428–449.
- Warm, T. A. (1989). Weighted likelihood estimation of ability in item response theory. *Psychometrika*, 54(3), 427–450.
- White, H. (1982). Maximum likelihood estimation of misspecified models. *Econometrica*, 50(1), 1–25.
- Williams, R. L. (2000). A note on robust variance estimation for cluster-correlated data. *Biometrics*, 56(2), 645–646.
- Wilks, S. S. (1938). The large-sample distribution of the likelihood ratio for testing composite hypotheses. *The Annals of Mathematical Statistics*, 9(1), 60–62.
- Woods, C. M. (2007). Empirical histograms in item response theory with ordinal data. *Educational and Psychological Measurement*, 67, 73–87.
- Woods, C. M., & Lin, N. (2009). Item response theory with estimation of the latent density using Davidian curves. *Applied Psychological Measurement*, 33, 102–117.
- Wothke, W. (1993). Nonpositive definite matrices in structural modeling. In K. A. Bollen & J. S. Long (Eds.), *Testing Structural Equation Models* (pp. 256–293). Sage.
- Wright, B. D., & Masters, G. N. (1982). *Rating Scale Analysis*. MESA Press.
- Wu, M. L., Adams, R. J., Wilson, M. R., & Haldane, S. A. (2007). *ACER ConQuest Version 2: Generalised Item Response Modelling Software*. Australian Council for Educational Research.
- Yates, A. (1987). *Multivariate exploratory data analysis: A perspective on exploratory factor analysis*. State University of New York Press.
- Yen, W. M. (1981). Using simulation results to choose a latent trait model. *Applied Psychological Measurement*, 5(2), 245–262.
- Yen, W. M. (1984). Effects of local item dependence on the fit and equating performance of the three-parameter logistic model. *Applied Psychological Measurement*, 8(2), 125–145.
- Yen, W. M. (1993). Scaling performance assessments: Strategies for managing local item dependence. *Journal of Educational Measurement*, 30(3), 187–213.
- Yu, Y., & Meng, X.-L. (2011). To center or not to center: That is not the question—An ancillarity–sufficiency interweaving strategy (ASIS) for boosting MCMC efficiency. *Journal of Computational and Graphical Statistics*, 20(3), 531–570.
- Zhang, D., & Davidian, M. (2001). Linear mixed models with flexible distributions of random effects for longitudinal data. *Biometrics*, 57, 795–802.
- Zhang, J. (2007). Conditional covariance theory and DETECT for polytomous items. *Psychometrika*, 72(1), 69–91.
- Zhang, J., & Stout, W. (1999). The theoretical DETECT index of dimensionality and its application to approximate simple structure. *Psychometrika*, 64(2), 213–249.
- Zhang, S., & Chen, Y. (2022). Computation for latent variable model estimation: A unified stochastic proximal framework. *Psychometrika*, 87(4), 1473–1502.
- Zheng, C., Meng, X., Guo, S., & Liu, Z. (2018). Expectation-maximization-maximization: A feasible MLE algorithm for the three-parameter logistic model based on a mixture modeling reformulation. *Frontiers in Psychology*, 8, 2302. https://doi.org/10.3389/fpsyg.2017.02302
- Zieky, M. (1993). Practical questions in the use of DIF statistics in test development. In P. W. Holland & H. Wainer (Eds.), *Differential Item Functioning* (pp. 337–347). Erlbaum.
- Zumbo, B. D. (1999). *A Handbook on the Theory and Methods of Differential Item Functioning (DIF): Logistic Regression Modeling as a Unitary Framework for Binary and Likert-Type (Ordinal) Item Scores*. Directorate of Human Resources Research and Evaluation, Department of National Defense (Canada).
- Zumbo, B. D., & Thomas, D. R. (1997). *A Measure of Effect Size for a Model-Based Approach for Studying DIF*. Edgeworth Laboratory for Quantitative Behavioral Science, University of Northern British Columbia.
- Zwick, R. (2012). A review of ETS differential item functioning assessment procedures: Flagging rules, minimum sample size requirements, and criterion refinement. *ETS Research Report Series*, 2012(1), i–30.
