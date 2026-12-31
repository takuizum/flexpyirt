# 検証計画（R mirt との数値照合）

[English](VALIDATION.md) | 日本語

## 方針
- 照合の参照値は R `mirt` で生成し、JSON で `tests/reference/` にコミットする。CI では R を実行しない。
- `flexpyctt/` から始まるパスは、flexpyctt のリポジトリ（[takuizum/flexpyctt](https://github.com/takuizum/flexpyctt)）の中のパスである。推定済みのモデルを使わない道具と、その参照値はそこにある（DESIGN.md §16.24）。
- 生成スクリプトは `validation/r/<case>.R`。各スクリプトは R の版・mirt の版・mirt のコミット SHA を JSON の `meta` に書く（下の「R と mirt の版」）。
- 照合は**同じ条件**で行う: 同じ求積（等間隔 61 点・$[-6,6]$ など）、同じ収束基準（mirt 側は `TOL` を厳しく、例: 1e-8）、加速なし、同じ事前分布。
- データはシミュレーション（固定シード）と公開データ（例: mirt 同梱の `LSAT7`, `Science`, `SAT12`）の両方。

## R と mirt の版
- **方針（#74）**: 参照値は CRAN の固定版ではなく、GitHub 上の最新の R mirt（`philchalmers/mirt` の既定ブランチ）で作る。mirt の修正や退行が CRAN に出る前にここで分かる。参照値の JSON は `meta` に `mirt_version` と `mirt_sha`（コミット、`packageDescription("mirt")$RemoteSha`）を必ず記録する。`tests/test_reference_meta.py` と `tests/test_reference_provenance.py` が、コミット SHA のない参照値、`validation/r/setup.R` を通さずに mirt を読むスクリプト、`validation/r/run_references.sh` に載っていないスクリプトを検出する。
- **作り直し方**: `Rscript validation/r/install_mirt.R [ref]` で GitHub の mirt をユーザーライブラリ（または `FLEXPYIRT_R_LIB`。チェックアウトの中に置くなら `FLEXPYIRT_R_LIB=validation/r/lib`。このフォルダは git に無視されるので、入れたライブラリはコミットされない）に入れ、`validation/r/run_references.sh` で mirt を使う全スクリプトを 2 段に分けて実行する（2 段目は 1 段目が書いた JSON を読む。並列度は `JOBS`）。読み込む mirt に `RemoteSha` がなければ `validation/r/setup.R` が止める。
- **定期チェック**: `.github/workflows/mirt-head.yml`（週 1 回と手動。R を走らせないテスト CI とは別）が R と mirt HEAD を入れてスクリプトを再実行し、別のジョブで、コミット済みの参照値が記録しているコミットでも同じことをする（*ベースライン*。同じ種類の機械）。`scripts/compare_references.py` がコミット済みの JSON と HEAD の JSON を比べ（SE は相対 1e-3、対数尤度と適合度統計量は相対 1e-6、その他は絶対 1e-5 + 相対 1e-6。許容誤差表の種類ごとに最も厳しい値）、ベースラインを使って差の一つ一つを mirt によるものと機械によるものに分け、失敗したスクリプトを R のエラーとともに並べる。テスト全体は HEAD の参照値で走らせる。mirt によるずれ、テストの失敗、スクリプトの失敗があれば issue を立てる（開いているものがあればコメント）。参照値は自動では更新しない。
- **参照値の更新手順**（チェックの issue を受けたとき、または mirt の変更を取り込むとき）:
  1. `validation/r/compare_versions.sh <mirt のコミット>` が、そのコミットとコミット済みのコミットを別々のライブラリ（`$HOME/R/mirt-gh-<sha7>`）に入れ、リポジトリのファイルのコピー上で両方を使ってすべてを作り直し、`validation/r/work/drift.md` を書く。使用中のライブラリも `tests/reference/` のファイルも変えない。数時間かかる（`m4_mirt_multigroup` だけで数時間）。スクリプト名を渡せば一部だけ走らせる。
  2. 最初に失敗したスクリプトを読む。失敗したスクリプトはコミット済みのファイルを残すので、そのファイルは比較されない。スクリプト自身の検査で止まった場合は、たいてい、スクリプトが前提にしていた mirt の挙動が変わっている（既知の mirt の不具合の修正が多い。#357〜#362、#367〜#370、それ以前は #20）。
  3. mirt による差があるファイルをすべて分類する。mirt の退行、既知の mirt の不具合（#357〜#362、#367〜#370）の修正、意図された挙動の変更、こちらのスクリプトの弱さ（ランダム初期値、mirt の収束判定の範囲の値）のどれか。*machine* と記された差は、mirt の側に理由を探さなくてよい。
  4. スクリプトを直して走らせ直す（その出力を読む 2 段目のスクリプトも）。すべて分類できたら、作り直した参照値をまとめて取り込む（`validation/r/work/new/tests/reference/` からコピーする）。全ファイルが同じコミットのものになり、次のチェックのベースラインが 1 つで済む。新しい一致を確かめるようにテストを直し、下にずれを記録する。テストの許容誤差は理由を書いたときだけ変える。
  5. テストを走らせて PR を作る。
  スクリプトが 1 本失敗してもほかは止まらない（`run_references.sh` は両方の段を走らせて、最後に非ゼロで終わる）。
- **現在の参照値**: R 4.6.2、mirt 1.49.4（`f953e29`、philchalmers/mirt。NEWS では 1.50 と呼ばれている版。#307）。mirt を使う参照値はすべてこのコミットで作ったので、次のチェックのベースラインは 1 つで済む。例外は V78（1.48.7、`c917f79`。理由は下の表）。mirt の関数を呼ばないスクリプト（V63・V67・V68・V69a・V70–V72・V79・V80・V86・V100）は、最後に走らせたときに入っていた mirt を記録している。#74 から #307 までは 1.48.5（`2b342bb`）、4 ファイルだけ 1.48.7（`c917f79`）だった。#74 以前は CRAN の mirt 1.46.1（V1–V13、`v14_mirt2d`、V16–V20、V22、V23、`v26_local_dependence`、V31、V32、V43）と 1.48（それ以外）で作っていた。flexpyctt の参照値 V24（`v24_polychoric`）と V27（`v27_detect`）は mirt を同梱データ（LSAT7・Science）のためだけに読み込み、値は lavaan・psych・sirt から作るので、mirt HEAD では作り直さず `mirt_sha` も記録しない。
- **mirt 1.48.5（`2b342bb`）で作り直したときのずれ（#74）**: 全参照値を作り直し、コミット済みのものと比べた（`scripts/compare_references.py`）。全ケースの項目パラメタ・潜在分布パラメタ・SE・対数尤度・EAP・適合度統計量のずれは上の閾値未満。例外は次のとおり。
  - **V18（`v18_m2`）**: mirt の `M2()` の生の値が `threepl`（64.82 → 68.106）と `gpcm_sim`（5.266 → 5.901）で R の厳密な再計算と一致するようになった（相対差 1e-9 未満）。`dP()` の微分の不具合（#20 の 14・15）が本家で直った（philchalmers/mirt `337ada6`）。テストは以前の「4% 超・10% 超ずれる」の代わりに一致を確かめる。`rasch_free_var` は変わらない（16）。
  - **V7c（`v7_3pl_map`）**: 診断として記録している `expbeta` 事前分布の下での mirt 自身の BFGS が、厳密な MAP に届くようになった（対数事後の不足 40.9 → 4.7e-8）。`eedbd05` で事前分布の微分がロジット尺度になった（#20 の 1）。テストは flexpyirt と mirt の BFGS が一致することを確かめる。V7 が照合する厳密な MAP と SE は変わらない。
  - **V13（`v13_fscores` の 3PL）**: 生成スクリプトは mirt の ML が有限で SE が `NA` になるパターン（#20 の 5）を除く。1.48.5 では該当が 2 つ減り、採点パターンが 112 から 114 になった。他の得点は変わらない。
  - **V14 ML/WLE（`v14_mirt_mlwle`）と V53（`v53_person_fit`）**: ML が発散するパターンの ML 得点が絶対値で最大 6e-4 動いた（θ は −14 から ±20、mirt の最適化が止まる境界付近）。V14 の多次元 ML では 14 パターンで 1 つの座標が大きな有限値（θ ≈ −14〜−20、SE が 0 か `NA`）と −∞ の間で入れ替わった（10 個が −∞ に、4 個が有限値に）。テストはこれらを値ではなく非有限・境界という状態で比べるので、許容誤差は変えていない。
  - **V15 の多群 S-X2（`v15_sx2_multigroup`）と V42（`v42_m2_groups_missing_map`）**: 多群の推定値が最大 1.1e-5（`science_grm_2g` の焦点群平均）と 2e-5 動いた。パラメタの許容誤差 1e-4 未満。S-X2 は相対で最大 1.3e-5。許容誤差を 1 つ変えた（#143）: `science_grm_2g` では mirt が平らな尾根の上で最尤推定値の手前で止まり、1.48.5 では焦点群平均が flexpyirt と 1.9e-5 離れる（1.48 では 8.2e-6）。そのため、この再推定での焦点群の平均・分散の照合を 1e-5 から 5e-5 にした。対数尤度の照合（相対 1e-9、flexpyirt の方が高い）は変えていない。
  - **実行の診断値**: V22 の混合分布の EM 反復回数と所要時間、V20 の `nlm` の収束コード、V19 の R 側最適化の反復回数、V23 のランダム初期値の 1 行（`alt_starts`。mirt HEAD はランダム初期値が変わった。既定初期値からの NR は依然として鞍点で止まる。#20 の 21a）。#74 以降は比較しない。
  - JSON の書式だけ: `v6_twogroup_fipc_eh` の行列が 1 行ずつ書かれるようになった（内容は同じ）。

  これ以外のテストの許容誤差は変えていない。#20 の問題を 1.48.5 で確かめ直した: 1・14・15 は本家で直っており、それ以外は 1.48 と同じ（#20 にコメント）。
- **mirt 1.48.7（`c917f79`）でのずれ（#264）**: 定期チェック（run 48093359034、R 4.6.2）で 119 ファイルのうち 17 が変わった。3 つは mirt の修正を含むので、参照値をその run が書いたファイルに置き換え、テストは一致を確かめるようにした。残りの 14 は mirt が原因ではなく、1.48.5 のままにする。ファイルごとの分類は #264 にある。
  - **V75（`v75_exploratory` の `gpcm_2d`）**: 探索的な GPCM モデルの `coef(rotate = )` と `fscores()` が、推定したモデルを使うようになった（philchalmers/mirt `ced91ea`）。回転後の傾きに係数 $\sqrt{(K-1)\,1.702}$（$K=3$ で 1.845）と標準化負荷量の行の符号がかからなくなった。テストは回転後の傾きをそのまま比べ（実測 $9\times10^{-7}$ 以下。promax は $5\times10^{-4}$）、GPCM の EAP も回転前（$2\times10^{-7}$）・回転後（$10^{-6}$ 以下。promax は $6\times10^{-4}$）とも 2PL・GRM と同じ許容誤差で比べる。新しいファイルでは回転前の第 1 因子の傾きの符号が逆（第 1 因子の鏡映。対数尤度は 13 桁一致）だが、これは mirt ではなく実行した機械による（同じ機械では `2b342bb` と `c917f79` で符号が同じ）。テストは符号を合わせて比べる。
  - **V60（`v60_qmc` の `mirt_qmcem`）**: mirt の `QMCEM` が潜在分布の密度を二重にかけなくなった（philchalmers/mirt `5e02e1d`）。相関は 0.91〜0.97 から 0.29〜0.58 に、対数尤度は −24571.62 から −24319.71 になった（$13^4$ 格子の EM は −24319.78）。失敗の記録だったテストを、V60 の許容誤差での flexpyirt との照合に変えた（実測: 推定値 $4.1\times10^{-3}$、相関 $1.6\times10^{-3}$、対数尤度 0.41）。
  - **V62（`v62_latent_regression`）**: mirt の `SE.type = "Richardson"` による回帰係数の SE が、mirt 自身の対数尤度の Hessian の逆行列と一致するようになった（philchalmers/mirt `6aa02d9`。`2b342bb`・`5e02e1d`・`6aa02d9` を同じ機械に入れて特定）。2PL 0.0357 / 0.0677 → 0.0371 / 0.0681、GRM 0.0334 / 0.0606 → 0.0349 / 0.0620、Rasch 0.0547 → 0.0454。flexpyirt の係数の Oakes SE をこれと比べるテストを加えた（相対 1e-6。実測 $3.4\times10^{-8}$）。Rasch の残差分散の Oakes SE も動いた（0.0948 → 0.1081。flexpyirt は 0.1077）が、係数の Oakes SE は変わらず小さいままなので、ほかの SE は引き続き対数尤度を通じて確かめる。
  - **mirt が原因ではないもの（`v78_mhrm` 以外は採用しない）**: `v13_fscores`、`v14_mirt_mlwle`、`v19_davidian_*` の 3 つ、`v23_nominal_science`、`v26_local_dependence_extensions`、`v40_linking_multidim`、`v42_m2_groups_missing_map`、`v53_person_fit` は、コミット済みと同じ `2b342bb` での run（46327804862。ファイルは今回の run と一致）でも同じだけずれるので、mirt ではなく実行した機械による。内容は、最適化の境界にある ML 得点、SE が `NA` になるパターンの 1 つの増減、実行の診断値、ランダム初期値、mirt の収束判定の範囲の値。`v65_wald_plci`（3PL のプロファイル尤度の限界。最大 $5\times10^{-4}$。テストの許容誤差は $10^{-2}$）、`v87_latent_regression_downstream`（数値ヤコビアンによる $M_2$。相対 $3\times10^{-5}$。テストの許容誤差は $10^{-4}$）、`v88_exploratory_items`（mirt が収束しない 4PL。因子が鏡映）、`v78_mhrm` は、同じ機械では `2b342bb` と `c917f79` で一致する。`v78_mhrm` はその機械の値が CI の値と一致し、コミット済みのファイルだけが違う（同じシードで別のモンテカルロの経路。対数尤度は −29148.1 / −29154.6 / −29143.2 に対して −29154.2 / −29150.5 / −29152.4）。このファイルを再現できるもの（`2b342bb`・`e49ff53`・`c917f79` のどれでも、CI のランナーでも Mac でも同じ値）に置き換え、V74c・V78c を測り直した（2026-12-09）。シード間の差は小さくなった（項目ごとの SD の最大: 切片 0.021 → 0.019、共通性 0.020 → 0.011、列をそろえた oblimin 負荷量 0.013 → 0.010）。V78c: 切片 0.037 → 0.049、共通性 0.032 → 0.035、負荷量 0.053 → 0.056（許容誤差 0.06）。V74c: 切片 0.035 → 0.031、共通性 0.027 → 0.029、最も離れたシードの負荷量 0.056 → 0.054（許容誤差 0.08）。どちらのテストもそのまま通る。

  テストの許容誤差は変えていない。

- **mirt 1.49.4（`f953e29`、#307）でのずれ**: 1.49.3 での定期チェック（run 50683201507）では 7 本のスクリプトが失敗した。1 段目の失敗で 2 段目が走らなかったため、33 ファイルは作り直されないまま「ずれなし」に見えていた。見出しには最初のファイルの版だけを出していて、それも作り直されていないファイルだった。いまのチェックは両方の段を走らせ、版を全ファイルで数え、失敗したスクリプトを並べる。分類:

  | ファイル | 変わったこと | 分類 |
  |---|---|---|
  | V12（`m4_irtpars`、失敗） | GPCM の $b_1$ の SE がデルタ法の値になった（`6682add`、#20 の 4） | 既知の不具合の修正 |
  | V18・V39・V42（`m6_m2_groups_missing_map`、失敗） | `M2()` が自由な潜在パラメタを $\Delta_2$ に入れ、群を重み付けし、欠測のもとで周辺モーメントの共分散を使い、多値の帰無モデルのランクを扱う（#20 の 16・17） | 既知の不具合の修正 |
  | V7a・V7b | Richardson の SE が事前分布を含む。`lnorm` の Hessian の符号（#20 の 3・2） | 既知の不具合の修正 |
  | V89（事前分布のケース） | `lnorm` 事前分布つきの Oakes SE（V7b と同じ） | 既知の不具合の修正 |
  | V19a・V19b | `dentype = "Davidian-k"` が曲線自体を標準化し、厳密な MMLE に達する（以前は対数尤度で 21 と 139 低かった。#20 の 18） | 既知の不具合の修正 |
  | V22 | 混合モデルの Oakes SE が観測情報の SE になった（`3e5a9e5`、#20 の 23） | 既知の不具合の修正 |
  | V23 | NR が鞍点を離れるので、どの初期値からも最大点に達する（`3e9624b`）。全項目最低 / 最高カテゴリのパターンでも、内点に最大があれば ML 得点は有限になる（#20 の 21） | 既知の不具合の修正 |
  | V62 | 残差分散を固定したときの回帰係数の Oakes SE（自由な Rasch では 0.0454 に対し 0.0480 のまま） | 既知の不具合の修正 |
  | V66（`lagrange()` の記録） | 情報量が正しいモデルのものになった（`242212f`、`a8c7dd5`）。群間の等値を分けるときに解放分のスコアしか使わない点は残る | 既知の不具合の一部修正 |
  | V20・V69・V87（失敗）、V21・V54・V57・V62・V85・V91 | 潜在分布の密度の正規化（下） | 意図された変更 |
  | V6（`m3_eh`、失敗）、V35（EH のケース） | EM がヒストグラムも `TOL` まで落ち着くのを待つ | 意図された変更 |
  | V60（`mirt_qmcem`） | QMC の点数の既定値が 5,000 に戻った（`f134f60`）。スクリプトで 10,000 を指定した | 意図された変更 |
  | V85（失敗） | 相関が自由な 2 因子の潜在回帰で Oakes 情報量の逆行列が求まらない。小さな例（$N=400$）では相関の SE が 0.022 で、$\boldsymbol\theta$ を観測できた場合の 0.042 より小さい。スクリプトはこの SE を記録のためだけに使っていたので、計算をやめた | mirt の退行 |
  | V65（3PL） | `PLCI.mirt()` が t04.d の下端で早く止まる（0.890。1.48.5 では −0.072 で、flexpyirt の端点は推定し直すと切断点になる） | mirt の退行 |
  | V38・V40・V74・V75・V88 | mirt の収束判定の範囲の値、0 に近い $X^2$ と共分散、因子の反転（V88 は mirt が収束しない 4PL） | 実質の変化なし |
  | V26（M7） | 経験ヒストグラムと Davidian 曲線のケースは V6 と V19 に従って動いた。mirt の Davidian の推定値は標準化済み（平均 0、分散 1）になったので、スクリプトもそう記録する。2 群のケースでは、テストが格子の重みの和を対数尤度から除く（GRM で 1.5e-4。厳密に一致）。粗い格子で相関を自由にしたケースも推定値が動く（3 因子で相関が最大 2.3e-3、対数尤度が 5.5e-4）。テストは mirt の推定値を固定して比べる | V6・V19 と同じ。残りは実質の変化なし |
  | V13（3PL）・V14・V53 | ML が発散するパターンの ML 得点が、境界値（$\pm20$）と $\pm\infty$ の間で切り替わった。V13 はパターンが 1 つ減った。同じマシンでも mirt の版で、同じ版でもマシンで切り替わる値（#264） | 実質の変化なし |
  | V19c | 版ではなくマシンによる違い | マシン |
  | V78 | ここで使ったマシンは、1.48.5 でも 1.49.4 でも CI とは別の乱数経路をたどる。CI の値は 1.48.7 と 1.49.3 で同じなので、コミット済みのファイル（#264）を残す | マシン。採用しない |

  - **正規化**: 1.49 から mirt は、格子上の正規分布の密度を、それ自身の和ではなく格子上の $N(0,\mathbf I)$ の密度の和で割る。そのため重みの和は、格子の外にある確率の分だけ 1 からずれる。推定値は変わらない（定数は M-step で消える）が、平均や分散が自由な密度の裾が切れると、対数尤度と SE は変わる。$[-6,6]$ の V87 で対数尤度が 6.8e-4（mirt が保存した事前分布から正確に再現できる）、V21 で 1.6 の焦点群分散の SE が相対 5e-3。flexpyirt は正規化した重みのままとする（DESIGN §4）。スクリプトは裾が切れない格子を使う: V21 は $[-9,9]$（次元ごとに 81 点）、V54（単一群）・V57・V62・V69・V87・V91 は $[-10,10]$（101 点）、V42 は $[-8,8]$（81 点、2 因子は次元ごとに 41 点）、V85 は $[-8,8]$（因子ごとに 41 点）。V87 の infit・outfit・個人適合度は、推定と同じ格子の EAP で計算する（mirt の既定は $[-6,6]$）。V20 のスクリプトは、正規化した事前分布と重みを比べる。
  - **V6**: `TOL` は 5e-7（以前は 1e-9。V35 の EH のケースも 1e-7 から同じ値にした）。重みは平らな尾根をゆっくり動き、mirt がそれを待つようになったため。
  - mirt の不具合を確かめていたテストは、一致を確かめるようにした（V7・V12・V18・V19・V22・V23・V39・V42・V62）。V21 は広い格子で全パラメータを比べる（以前外していた部分は、古い格子の影響だった）。V66 は、固定したパラメタを解放する場合に mirt 自身の `lagrange()` とも比べる（相対 2e-5。新しい検査で、実測は 9.4e-6）。V65 は t04.d の下端を比較から外し、代わりに推定し直して確かめる。V75 の GPCM は鏡像の解（対数尤度は同じで両因子が反転）に収束することがある（1.48.7 のときと同じく、版ではなくマシンで決まる）ので、回転後の傾きと EAP に、因子ごとに共通の符号を合わせてから比べる。

  既存のテストの許容誤差は変えていない。

## 許容誤差（初期値、必要に応じて見直す）
| 量 | 許容（最大絶対差） |
|---|---|
| 対数尤度 | 1e-6（相対） |
| 項目パラメタ（内部尺度 $a, d$） | 1e-4 |
| 潜在分布パラメタ（平均・SD） | 1e-4 |
| 標準誤差 | 1e-3（相対） |
| EAP | 1e-5 |
| MAP / ML / WLE（$\theta$） | 1e-4 |
| MAP / ML / WLE（SE） | 1e-3（相対） |
| 尺度リンキング $(A, B)$ / 目的関数（同一の項目推定値） | 1e-9 / 1e-9（相対） |
| 尺度リンキングのデルタ法 SE / `vcov`（同一の推定値・共分散） | 1e-5（相対） |
| 尺度リンキング $(A, B)$ / 目的関数 / SE（推定 + リンキングの一連） | 1e-6 / 1e-5（相対） / 1e-3（相対） |
| ポリコリック相関（lavaan / psych と）、閾値、平滑化（`cor.smooth` と）。2 つの実装とも | 1e-6 / 1e-3、1e-12、1e-12 |
| V24 のケースでの flexpyctt（NumPy）と flexpyirt（JAX）のポリコリック相関、Owen の $T$ による $\Phi_2$ と Plackett の積分 | 1e-9（フラグは一致）、1e-14 |
| 同じ行列での EKC・MAP・観測固有値、正規の参照の平均 / 95 パーセンタイル | 1e-11、$\lvert z\rvert\le4.5$ / 6e-3 |
| LD $X^2$ / $G^2$、符号付き $V$・Q3（推定し直したモデル）、モデルに基づく平行分析の観測値 / シミュレーションの平均 / 95 パーセンタイル | 1e-5（相対）と絶対 1e-8（#152: LSAT7 の $X^2\approx10^{-5}$ のペアが EM の停止点で 2e-10 動く）、1e-6、2e-4 / $\lvert z\rvert\le4.5$ / 0.02 |
| DETECT の条件付き共分散、指標（両方の半分）、Ward の併合の高さ | 1e-12 |
| EFA の含意する $\Lambda\Lambda^\top$ / 共通性、CAF・CFI・RMSEA、$\chi^2$、Hull の適合度 / $st$ | 1e-4、2e-4、1e-4（相対）、1e-5 / 1e-2（相対） |
| CD: 主因子法の $\Lambda\Lambda^\top$、同じ乱数による 1 因子の母集団、順位和の $p$、平均 RMSE（採用された $k$ / 棄却された追加の $k$） | 1e-12、厳密、1e-10（相対）、15% / 60%（相対） |
| DIMTEST（シミュレーション研究。テストではその小さい版）: .05 での第 1 種の誤り / 検出力 | 20 回中 $\le 0.15$ / 10 回中 $\ge 8$ |
| 観測得点による DIF: MH・一般化 MH の統計量、$\hat\alpha_{MH}$ とその対数の分散、Mantel の統計量、累積オッズ比とその標準誤差。ロジスティック回帰の尤度比統計量、$\Delta R^2$、係数／標準誤差と Wald。検出結果と純化の経過 | 1e-10（相対）。1e-8 / 1e-6（相対）。一致 |
| mirt の推定値でのクロス積／サンドイッチの共分散（各要素を $\sqrt{v_{ii}v_{jj}}$ で割った差）。通しで当てはめたときのパラメタ／SE | 1e-9 / 1e-6、1e-6 / 1e-5（相対） |
| 古典的項目分析（α、標準化 α、項目を除いたときの値、Feldt の区間、項目–合計・項目–残りの相関、点双列相関、2 段階の多分系列・双列相関、キーによる得点、選択肢の統計量）と psych / ltm / polycor / 素の R。ω total とその負荷量と psych | 1e-12（得点は完全一致）。1e-6 / 1e-5 |
| mirt の $\theta$ での受験者・項目適合度（$l_z$、infit、outfit、$z$）、R で再計算した $l_z^*$、flexpyirt 自身の推定値での端から端まで | 1e-9（相対）、1e-7、1e-4 |
| 同じ負荷量での回転（V76a）: 回転後の負荷量、$\boldsymbol\Phi$、基準値 | 1e-6、1e-6、1e-8（相対） |
| mirt と通しでの回転結果（V76b）: 負荷量 / $\boldsymbol\Phi$、回転後の EAP | 1e-4（promax は 1e-3）、1e-4 |
| R の数値的デルタ法に対する回転後の SE（V77） | 5e-3（相対） |
| MH-RM（V74。モンテカルロ。許容誤差はシード間のばらつきから）: BA-EM / mirt EM との推定値、Oakes との Louis の SE、同じ求積上での MH-RM の推定値における対数尤度 | $D\le3$ で 0.06（絶対）、$D=6$ の決まりにくいパラメタで 1 SE。6%（相対。探索的 GPCM は 10%）。最大値より 0.5 以内の低さ（適応型 QMC では 3.0） |

## ケース一覧（マイルストーンと対応）
| ID | 内容 | mirt 側の呼び出し | MS |
|---|---|---|---|
| V1 | 2PL 単一群（LSAT7） | `mirt(LSAT7, 1, "2PL", SE=TRUE, SE.type="Oakes")` | M1 |
| V2 | Rasch 単一群 | `mirt(..., "Rasch")` | M1 |
| V3 | GRM 単一群（Science） | `mirt(Science, 1, "graded")` | M2 |
| V4 | 2PL 2 群・部分アンカー・焦点群自由 | `multipleGroup(..., invariance=c(anchors, "free_means","free_var"))` | M2 |
| V5 | FIPC（固定項目 + 潜在分布推定） | `pars='values'` で `est=FALSE` | M2 |
| V6 | FIPC での EH（単一群・2 群） | `mirt(..., dentype = "EH", pars = <バンク固定>)` / `multipleGroup(...)` | M3 |
| V7 | 3PL + 事前分布（MAP） | `mirt.model` の `PRIOR = (1-30, g, expbeta, ...)` 相当 | M3 |
| V8 | GPCM・PCM（Science + シミュレーション） | `mirt(..., "gpcm")` / `mirt(..., "Rasch")`（多値） | M3 |
| V9 | 欠測あり（MAR） | NA を含むデータ | M2 |
| V10 | SE（Oakes。crossprod / sandwich は V35） | `SE.type=` | M1–M3 |
| V11 | 3PL・4PL 単一群（シミュレーション） | `mirt(..., "3PL")` / `mirt(..., "4PL")` | M3 |
| V12 | 表示用 IRT 閾値とデルタ法 SE（2PL・Rasch・GRM・GPCM・PCM・2 群 2PL） | `coef(m, IRTpars = TRUE, printSE = TRUE)` | M4 |
| V13 | 能力値スコアリング: MAP・ML・WLE（2PL・GRM・GPCM・3PL・2 群・欠測） | `fscores(m, method = "MAP"/"ML"/"WLE", response.pattern = ..., full.scores.SE = TRUE)` | M4 |
| V15 | S-X2 項目適合度（GRM・GPCM・分散自由の PCM・3PL・FIPC の 2PL、`mincell` 1 と 3、2 群の 2PL と GRM を群ごと） | `itemfit(m, fit_stats = "S_X2")` | M5 |
| V16 | 項目をまたぐ等値制約（LSAT7 の共通傾き、2PL + graded のモデル間制約、アンカーつき 2 群 + 共通傾き） | `mirt(..., mirt.model("... CONSTRAIN = (1-5, a1)"))` / `multipleGroup(...)` | M5 |
| V17 | V4 のデータでの尤度比検定による DIF（`a`+`d` と `d` の `add`、完全不変モデルからの `a`+`d` の `drop`） | `DIF(mg, which.par = ..., scheme = ...)` | M5 |
| V18 | M2 / M2* 限定情報の適合度（LSAT7 2PL、シミュレーション 2PL、3PL、分散自由の Rasch、GRM $K=3$、GPCM $K=4$） | `M2(m, quadpts = 61, theta_lim = c(-6, 6))` | M5 |
| V14 | 確認的 2–3 次元 MIRT（2PL 単純構造・交差負荷・GRM・3 次元 2PL） | `mirt(..., mirt.model("F1 = ...\nF2 = ...\nCOV = F1*F2"), SE = TRUE, SE.type = "Oakes")` | M4 |
| V19 | Davidian 曲線潜在分布（2PL $k=3$・GRM $k=2$・平均分散自由の FIPC 2PL $k=3$） | `mirt(..., dentype = "Davidian-k")` および `mirt(..., customGroup = ..., SE.type = "Oakes")` | M5 |
| V20 | 尺度リンキング: Haebara・Stocking–Lord（非対称・対称）と Ogasawara SE（2PL・GRM・GPCM・3PL・非標準の新フォーム格子・2PL + GPCM 混在） | 個別 `mirt()` 推定 + `probtrace()` / `expected.item()` による素の R 実装 | M5 |
| V21 | 多母集団の確認的 2 次元 MIRT（単純構造・交差負荷。両因子にアンカー、焦点群の平均・分散を自由） | `COV = F1*F2` での `multipleGroup(..., invariance = c(anchors, "free_means", "free_var"))` | M4 |
| V22 | 混合正規潜在分布（2PL $k=2$ の二峰、小さい成分を持つ GRM $k=2$、GPCM $k=3$） | 像の格子での `multipleGroup(..., dentype = "mixture-k", invariance = c(<全項目>, "free_means", "free_var"))` と、標準化した尤度の R による独立な実装（Newton による仕上げ、Richardson ヘッセ行列 SE、EAP） | M5 |
| V23 | 名義反応モデル（Science、順序のない・負の採点係数を含むシミュレーション、名義 + 2PL の混在、大半が非単調な項目、2 因子の確認的モデル） | GPCM の点（またはより良い別の初期値）から開始する `pars` を与えた `mirt(..., "nominal")`、`itemfit(fit_stats = "S_X2")` | M5 |
| V24 | ポリコリック・テトラコリック相関（シミュレーションのテトラコリック、2〜5 カテゴリの混在、10% MCAR、空のセルが 1 つの 2 x 2 表、LSAT7、Science）と平滑化 | lavaan の `lavCor(..., ordered = , missing = )`、psych の `polychoric(..., smooth = FALSE, correct = 0)`、`cor.smooth()` | M5 |
| V25 | 次元数: V24 の行列での EKC、MAP（2 乗と 4 乗）、PCA・SMC の固有値。正規データの平行分析の参照（3 つの大きさ） | EFAtools の `EKC()`、`PARALLEL()`、psych の `vss()$map`、EFA.dimensions の `MAP()`、4 乗版 MAP の R による独立な実装 | M5 |
| V26 | 局所依存（LSAT7 の 2PL、Science の GRM、依存するペアと 5% MCAR を含むシミュレーションの 2PL）とモデルに基づく平行分析（LSAT7） | `residuals(m, type = "LD" / "LDG2" / "Q3")`、ltm の `unidimTest(data = , thetas = cbind(d, a1), IRT = FALSE)` | M5 |
| V26（M7） | 2 群（4% MCAR を含む 2PL、GRM、2 因子の 2PL）、`EmpiricalHistogram`、`DavidianCurve(2)`、`NormalMixture(2)`（V22a の推定値）、2 因子（交差負荷と 3% MCAR を含む 2PL、GRM）、3 因子（2PL）の局所依存 | `multipleGroup()`、`dentype = "EH"` / `"Davidian-2"`（`use_dentype_estimate = TRUE`。Q3 は `Theta = fscores(m, use_dentype_estimate = TRUE)`）、`mirt.model()` の推定への `residuals()`。混合分布は、混合分布の重みを事前分布に入れた単一群の mirt オブジェクト | M7 |
| V27 | DETECT: 確認的（シミュレーションの 2 次元で正しい・誤った分割、1 次元、Science）と探索的（3 クラスタのシミュレーション、分割を指定） | sirt の `conf.detect(use_sum_score = TRUE, smooth = FALSE)`、`expl.detect(use_sum_score = TRUE, estsample = )` | M5 |
| V28 | EFA（ULS、ML。Hull の上限までのすべての $k$）と Hull 法（CAF、CFI、RMSEA）。V24 の行列のうち変数が 6 つ以上のものとシミュレーションの行列 2 つ | EFAtools の `EFA(method = , rotation = "none")`、`HULL(method = , gof = )`、psych の `fa(fm = "minres" / "ml", rotate = "none")` | M5 |
| V29 | 比較データ法: 主因子法、書き出した乱数による 1 因子の母集団の生成、順位和検定、3 因子の連続・2 因子の順序・1 因子の 2 値のデータでの `CD()` | EFAtools の `.paf_iter`、`.simulate_cfm_empirical`、`CD()`、`wilcox.test(x, y, "less")` | M5 |
| V30 | DIMTEST: 第 1 種の誤りと検出力（2PL。$N$ 1000〜2000、$J$ 20〜30。1 次元と相関 0.7〜0.8 の 2 次元。各 200 反復） | なし（DIMPACK 以外に実装がない）。`flexpyctt/validation/simulation/dimtest_study.py` | M5 |
| V31 | ジャックナイフ傾き指標（LSAT7 の 2PL、Science の GRM、依存するペア 2 組と 5% の MCAR を含むシミュレーションの 2PL、依存するペア 1 組を含むシミュレーションの GPCM）。Newton 法と 1 ステップの近似は推定し直した値と比べる | `residuals(m, type = "JSI", fold = FALSE, TOL = 1e-10)` | M5 |
| V32 | 次元縮約による双因子モデル（特殊因子 3 つと一般因子のみの項目 3 つを含む 2PL、テストレット 3 つの GRM $K=4$） | `bfactor(data, model, itemtype = , SE = TRUE, SE.type = "Oakes", quadpts = 31)`; `fscores(method = "EAP", quadpts = 15)` | M7 |
| V33 | 次元縮約による two-tier モデル（相関する主因子 2 つと特殊因子 3 つ（1 つは両方の主因子にまたがる）の 2PL、交差負荷項目 1 つとテストレット 2 つの GRM $K=4$） | `bfactor(data, model, model2 = mirt.model("F1 = ...\nF2 = ...\nCOV = F1*F2"), SE = TRUE, SE.type = "Oakes", quadpts = 15)`; `fscores(method = "EAP")` | M7 |
| V34 | 標本ウェイト: 非整数ウェイト（合計 $\ne N$、ウェイト 0 が 5 行）の 2PL、合計を $N$ に正規化したウェイトの Science GRM、アンカー・focal 群の潜在分布の推定・5% の欠測を持つ 2 群、潜在分布を推定する FIPC、次元縮約による双因子 2PL。推定値、対数尤度、AIC、BIC、Oakes の SE | `mirt(..., survey.weights = w)`、`multipleGroup(..., survey.weights = w)`、`bfactor(..., survey.weights = w)`、`SE.type = "Oakes"` | M7 |
| V35 | ロバスト標準誤差: クロス積・サンドイッチの共分散行列（誤特定のもとでの 2PL と 5% の MCAR、3PL + GRM + GPCM + 名義、正規事前分布の MAP、focal の平均・分散が自由な 2 群、項目間の等値制約付き FIPC、相関のある 2 因子・3 因子、FIPC の EH） | `mirt(..., SE.type = "crossprod")` / `SE.type = "sandwich"`（EH のパンには `"Richardson"`） | M7 |
| V36 | 合計得点分布のカーネル（Poisson 二項分布: 確率ベクトル 5 例、$J$ 10〜300。多値: GRM $K=4$ と 2PL + GRM の混合） | `poibin::ppoibin(method = "RF" / "DFT-CF" / "RNA" / "NA")`、`poibin::dpoibin()`、`stats::dpois()`。mirt の `fscores(method = "EAPsum", full.scores = FALSE)` | M7 |
| V37 | mirt の推定値での情報関数・期待得点・信頼性・合計得点 EAP（2PL $J=12$。同じモデルで欠測 8%。3PL $J=12$。GRM と GPCM $K=4$、$J=8$。名義 $K=4$、$J=6$。2PL + 3PL + GRM + GPCM + 名義の混合 $J=14$。2 群の 2PL + GRM で焦点群の平均・分散を推定） | `iteminfo()`、`testinfo()`、`expected.item()`、`expected.test()`、`marginal_rxx()`、`empirical_rxx()`、`fscores(method = "EAPsum", full.scores = FALSE / TRUE)` | M7 |
| V38 | mirt の推定値での双因子・two-tier モデルの局所依存（双因子 2PL、$J=11$、特殊因子 3、一般因子のみの項目 2、欠測 3%。双因子 GRM $K=3$、$J=8$。two-tier 2PL、$J=10$、相関する主因子 2（交差負荷 1 項目）と特殊因子 2） | `residuals(bfactor(...), type = "LD" / "LDG2" / "Q3")`、two-tier は `bfactor(model2 = )`。Q3 は `Theta = fscores(m, quadpts = <適合時の値>)` | M7 |
| V39 | 確認的多次元モデルの $M_2$ / $M_2^*$ と S-X2（V14 の 4 モデル: 2D 2PL 単純構造、交差負荷のある 2D 2PL、2D GRM $K=4$、3D 2PL。因子間相関あり。GRM は `mincell` 1 と 3） | mirt の V14 の推定値での `M2(m, quadpts =, theta_lim =)`、`itemfit(m, fit_stats = "S_X2", quadpts =, theta_lim =)`。加えて、相関の列を $\Delta_2$ に入れた $M_2^*$ を R で厳密に計算した値 | M6 |
| V40 | 4PL・名義反応モデル・2PL + 名義混在の共通項目の尺度リンキング。多次元リンキング $\boldsymbol\theta^*=\mathbf A\boldsymbol\theta+\boldsymbol\beta$（対角・直交・斜交の $\mathbf A$。2 因子の 2PL と GRM、3 因子の 2PL）。Haebara・Stocking–Lord（非対称・対称）と Ogasawara の共分散 | 個別の `mirt()` 推定 + `probtrace()` / `expected.item()` による素の R の規準を `optim()` で最小化 | M6 |
| V42 | 多母集団・欠測データ・MAP 推定の $M_2^*$（大きさの異なる 2 群とアンカー項目の 2PL、欠測なしと 15% MCAR。2 群の GRM $K=3$。2 群の 2 因子 2PL。20% MCAR の単一群 2PL。2PL の MAP 推定） | mirt の推定値での `multipleGroup()` / `mirt()` の `M2(m, quadpts =, theta_lim =)`。加えて DESIGN §16.20 を R で独立に計算した値と、mirt の流儀で書いた R コード | M6 |
| V43 | 指定したパラメタでの多次元モデルの情報行列・方向別の情報量・期待得点（相関する 2 因子で 2PL・3PL・4PL・GRM・GPCM・名義の項目と交差負荷 4 項目。3 因子で 2PL・3PL・GRM・GPCM と交差負荷 2 項目。特殊因子 3 の双因子 2PL + GRM。相関する主因子 2 と特殊因子 2 の two-tier 2PL + GRM） | `pars =` と `TOL = NaN` で作った `mirt()` / `bfactor()` のオブジェクトでの `iteminfo(item, Theta, multidim_matrix = TRUE)`、`iteminfo(item, Theta, degrees = )`、`testinfo(m, Theta, degrees = )`、`expected.item()`、`expected.test()` | M7 |
| V45 | M-step の非拘束尺度（任意、`BAEM(m_step_scale="unconstrained")`）を V3・V4・V5・V7・V9・V11・V14 のケースで照合。`LogitNormalPrior`（`"natural"` は mirt に同等なものがないため独立な数値検証。`mode_scale="logit"` は mirt の `g` への `norm`） | 各ケースの既存の参照値。SciPy（`stats.norm`、`integrate.quad`）と式から書いた停留条件。`v45_3pl_logit_norm_map.json`（mirt）とテスト内で計算した flexMIRT の logit 尺度のモード | #15 |
| V46 | 古典的項目分析（flexpyctt）: キーによる採点、α（ペアワイズとリストワイズ）、項目統計量、点双列・双列・多分系列相関、ω total（Pearson とポリコリック）、選択肢分析。シミュレーションによる 10 項目の多肢選択データ（欠測なし、5% MCAR）と 6 項目の 0〜4 のデータ（欠測なし、6% MCAR） | なし（mirt ではない）: psych `alpha()`、`score.multiple.choice()`、`responseFrequency()`、`polyserial()`、`biserial()`、`fa()`、`omega(nfactors = 1)`。ltm `cronbach.alpha()`、`biserial.cor()`。polycor `polyserial(ML = FALSE)`。lavaan `lavCor()`。選択肢の統計量は素の R | flexpyctt |
| V47 | 観測得点による DIF（flexpyctt、#102）: 連続修正の有無、Holm / BH、純化、利用者のアンカー、外部のマッチング変数を含む Mantel–Haenszel（`difR::verbal`、均一・不均一 DIF を入れたシミュレーションの 2PL）。3 群と名義カテゴリの一般化 MH（シミュレーションの段階反応）。Mantel 検定と Liu–Agresti のオッズ比。ロジスティック回帰（both / uniform / non-uniform、尤度比 / Wald、純化、アンカー、マッチング） | difR 6.1.0 の `difMH()`、`difGMH()`、`difLogistic()`、`difMantel.poly()`、`liu_agresti_ccor()`。`stats::mantelhaen.test()`。R での直接の実装: `flexpyctt/validation/r/ctt_dif_reference.R`。Liu & Agresti（1996、表 1）の計算例 | — |
| V48 | mirt の推定値での図の数値（経験的項目曲線は `leave_item_out=False`、つまり mirt と同じ全項目の EAP による区間分け。2PL $J=10$、$N=1003$。欠測 10% の 2PL。GRM $K=4$、$J=6$。2PL + 3PL + GPCM + 名義の混合 $J=10$。2 群の 2PL + GRM で焦点群の平均・分散を推定。TAM の GPCM $K=4$、$J=6$）: 経験的項目曲線、トレースライン、サーストン閾値 | `itemfit(fit_stats = "X2", return.tables = TRUE, group.bins = 10, mincell.X2 = 0, Theta = fscores(method = "EAP"))`（群ごとは `extract.group()`）、`probtrace()`、`probtrace()` に対する `uniroot()`、`coef(IRTpars = TRUE)`。TAM `tam.threshold()` | #103 |
| V49 | アンカーを純化する DIF のスクリーニング（他の全項目をアンカー、逐次的に自由化、逐次的に制約。2 群・2PL 8 項目 + GRM $K=3$ 4 項目、3 群 2PL）、Wald 検定による DIF、mirt の推定値での期待得点の符号つき・符号なしの差、DTF、ESSD / ETSSD、RMSD | `DIF(scheme = "drop" / "drop_sequential" / "add_sequential", seq_stat = 0.05, p.adjust = "BH", max_run = )`、`DIF(Wald = TRUE)`、`mirt:::calc_DRFs(best_fitting = TRUE)`（`DRF()` の内部）、`empirical_ES()`、`RMSD_DIF(probfun = FALSE)` | M5 |
| V50 | リンキングの共通項目の点検（#105）: 頑健 z（Huynh & Meyer, 2010）・変位・期待項目得点曲線の RMSD。除外の順序、純化の各段階のリンキング係数、最終の項目表（2PL、2PL + GRM + GPCM 混在） | 個別の `mirt()` 推定 + 素の R による再計算（`median()`、`quantile(type = 7)`、`expected.item()`、V20 のリンキング）。ドリフト項目の照合に `equateIRT::dif.test` | 現場向け |
| V51 | IRT 真値等化・観測得点等化と素点-尺度得点変換表（2 値: 20 + 20 項目、3PL + 2PL、リンクあり。多値: 4 GRM $K=4$ + 6 2PL と 3 GPCM $K=3$ + 2 GRM $K=4$ + 5 3PL + 3 2PL、リンクあり。母集団は新・旧・合成 $w_1=0.5$。変換表は真値と EAPsum） | `equateIRT:::score_compute(method = "TSE" / "OSE")`、`SNSequate::irt.eq(method = "TS")`。mirt の `expected.test()`・`probtrace()`・`testinfo()`・`fscores(method = "EAPsum", full.scores = FALSE)` と `uniroot()`、`equate::equate(type = "equipercentile")` | #106 |
| V52 | カット得点による分類の正確さと一貫性（#107）: Lee（合計得点のカット）と Rudner（$\theta$ のカット）、D 法と P 法、カット 1〜3 個、整数でないカット、両方向のカット尺度の変換（3PL $J=20$、GRM $K=4$・$J=10$、2 群の 2PL $J=15$・焦点群の平均と分散は自由） | cacIRT 1.4 `class.Lee()`、`Lee.poly.D()` / `Lee.poly.P()`、mirt の `testinfo()` の SE を与えた `Rud.D()` / `Rud.P()`。mirt の `probtrace()` / `expected.test()` / `testinfo()` からの独立な再計算（κ、偽陽性・偽陰性率、カテゴリごとの指標、表） | field |
| V53 | EAP・MAP・ML・WLE の推定値での受験者適合度（$l_z$、$l_z^*$、受験者の infit / outfit と $z$）と項目の infit / outfit。V37 のデータと推定値（2PL、8% 欠測の 2PL、3PL、GRM と GPCM $K=4$、名義 $K=4$、2PL + 3PL + GRM + GPCM + 名義の混在、2PL + GRM の 2 群）と Rasch での再推定 | `personfit(m, Theta = )`、`itemfit(m, fit_stats = "infit", Theta = )`、`sirt::personfit.stat()`、式から R で再計算した $l_z^*$ | — |
| V54 | モデル比較表（V11a のデータで Rasch・2PL・3PL、V8b のデータで PCM・GPCM、V4 のデータで全項目不変の 2 群 2PL とアンカーのみのモデル・最後の項目だけ自由なモデル）と回答データのシミュレーション（2PL・Rasch・3PL・4PL・GRM・GPCM・名義反応の 1 次元と 2 因子での決定的な逆変換、潜在分布ごとの分布と復元の確認） | `anova(mod1, mod2, ...)`。同じ $\theta$ と一様乱数での `probtrace()`（乱数列は `simdata()` と一致させられない） | #109 |
| V55 | 群ブロック化した E-step での多数の群: 2PL、大きさの異なる 10 群（200–470）、15 項目、q01–q06 を不変なアンカー、q07–q15 は群ごとに自由、焦点群の平均・分散は自由、5% MCAR 欠測。ブロック化した E-step と平坦な E-step の回帰 | `multipleGroup(invariance = c(<anchors>, "free_means", "free_var"), SE.type = "Oakes")`、`fscores(extract.group(m, g), method = "EAP")`。回帰は平坦な経路 | #79 |
| V56 | 群ごとの `DavidianCurve` と `NormalMixture`: (a) 2PL、3 群（二峰・右に歪む・左に歪む）、`DavidianCurve(2)`、q01–q06 がアンカー、3% 欠測。(b) 2PL $J=15$、2 群、`NormalMixture(2)`、全項目不変。(c) FIPC、2 群、`DavidianCurve(2)`、全潜在パラメタ自由。推定値、R の Hessian による SE、EAP、群ごとの S-X2 | 格子上で正規化した標準化密度（`dcurver::ddc`）による `multipleGroup(customGroup = createGroup(...))` を独立な R の周辺対数尤度上の Newton で磨く。R の Richardson Hessian による SE、R で計算した EAP、各群の推定値で固定した 1 群オブジェクトでの `itemfit(use_dentype_estimate = TRUE)` | #75 |
| V57 | 重み付き・クラスタロバストなサンドイッチ SE: (a) 2PL $J=10$、25 人 × 40 校で $\theta$ に学校効果、不均等なウェイト、3% 欠測、(b) 2PL $J=8$、アンカー q01–q05 の参照群 / 焦点群で焦点群の平均・分散は自由、群をまたぐ 30 校。mirt の推定値での中央の行列（重み付き、クラスタ、ウェイトなしのクラスタ、1 人 1 クラスタ）、ウェイトつきの `se="crossprod"`、mirt の重み付きサンドイッチの再現、通しの SE | `survey.weights` つきの `mirt()` / `multipleGroup()`、`SE.type = "Oakes"`（ブレッド）・`"crossprod"`・`"sandwich"`。mirt のグリッド上で `numDeriv::jacobian` による個人ごとのスコア（`estfun.AllModelClass` と照合）。$H^{-1}BH^{-1}$ は R で計算 | #84, #85 |
| V58 | 3PL / 4PL 項目の混合（EMM）M-step（任意、`BAEM(asymptote_m_step="mixture")`）を V11 の 3PL・4PL で SQUAREM ありで照合 | V11 の既存の参照値（`v11_3pl.json`、`v11_4pl.json`） | #165 |
| V59 | 任意の `float32` ウォームアップ（`BAEM(warmup_dtype="float32")`）。V11（3PL/4PL）と V14（2–3 因子）のケース。2PL、GRM $K=4$、アンカーつき 2 母集団、経験ヒストグラム、MAP（シミュレーション）はウォームアップなしの推定と比べる | それらのケースの既存の参照値。flexpyirt 自身の純粋な `float64` の推定 | #156 |
| V60 | 固定節点の QMC 求積（DESIGN §31）: 4 因子の確認的 2PL（因子あたり 5 項目、$N=2{,}000$、相関 0.3〜0.5）。flexpyirt の `Quadrature.qmc(10_000)`（2 段階）を細かい直積格子と比べる。推定値 1.5e-2（実測 5.3e-3）、相関 5e-3（2.0e-3）、対数尤度 1.0（0.48）、Oakes の SE 相対 2%（0.55%） | `mirt()` の EM、`quadpts = 13`、`theta_lim = c(-4.8, 4.8)`（13^4 = 28,561 節点、`MAXQUAD` を上げる）、`TOL = 1e-6`、`SE.type = "Oakes"`。既定設定の `method = "QMCEM"` も同じ許容誤差で比べる（mirt 1.48.5 まではこのケースで失敗していた。下記） | #164 |
| V61 | 射影 IRT: (a) Ip (2010, 表 3) の双因子 2PL（5 項目の特殊因子 3 つ、$N=2000$、3% MCAR）、(b) 双因子 GRM $K=4$、$J=10$、テストレット 2 つと一般因子だけの項目 2 つ。MML-PIRT の推定値と SE（`"oakes"`、`"complete"`、`"hessian"`）、ロジスティック核と正規オージャイブの閉じた式とデルタ法の SE。mirt の親モデル推定値での比較と、推定から通しの比較。推定値は親モデル推定値で 2e-5（閉じた式は約 1e-8 で一致。MML は mirt が収束の 1 反復前の E-step の E 表を使うため最大約 5e-6 ずれる。DESIGN §32.3）、通しで 1e-4。SE は相対 2e-3 | `bfactor(..., SE = TRUE, SE.type = "Oakes", TOL = 1e-10)`; `pirt(m, TOL = 1e-10, SE.type = "Oakes" / "complete" / "Richardson")`、`pirt(m, estimator = "LKA")`、`pirt(m, estimator = "FA")` | field |
| V61c-e | 他の項目モデルの射影 IRT（DESIGN §32.1）: (c) 双因子 3PL、$J=15$（テストレット 3 つ）、$N=4000$。親モデルの $g$ がどれも 0 から離れるよう項目を難しめにする（参照スクリプトが $g>0.02$ を確認。$g=0$ では mirt のロジット $g$ の情報が特異になり、親モデルのデルタ法の SE が比べられない）。$g$・$u$ を親モデルの推定値に固定した MML、`"logistic_kernel"`、`"normal_ogive"`。(d) 双因子 GPCM $K=4$、$J=10$。(e) 双因子名義モデル $K=3$、$J=8$（MML のみ）。mirt の親モデル推定値での比較と通しの比較で、許容誤差は V61 と同じ（2e-5、1e-4、SE は相対 2e-3）。実測: 閉じた式は mirt の推定値で 1e-14、通しで 5e-8（正規オージャイブの SE は相対 4e-8）。MML の推定値の差は最大 1.7e-6（3PL）、1.5e-5（GPCM）、3.6e-6（名義）で、V61 と同じく mirt が最後の E-step の E 表を使うため。MML の SE は相対 6e-6 以内。参照値には `pirt()` の既定（$g$ を自由に推定）の結果も記録し、$g$ は親モデルの値から最大 0.012 動く | `bfactor(..., itemtype = "3PL" / "gpcm" / "nominal", SE = TRUE, SE.type = "Oakes", TOL = 1e-10)`; `pirt(m, pars = sv, TOL = 1e-10, SE.type = ...)`（`g`・`u` は `sv$est = FALSE`）、`pirt(m, estimator = "LKA" / "FA")` | field |
| V61f | 重み付き推定の射影 IRT（DESIGN §32.2）: 双因子 2PL、$J=12$（テストレット 3 つ）、$N=1500$ を、和が $N$ でない対数正規の標本ウェイトで推定。`project(..., weights=)` の MML（SE は `"oakes"`、`"complete"`、`"hessian"`）と 2 つの閉じた式を、mirt の親モデル推定値での比較と通しの比較で、V61 と同じ許容誤差で照合。実測: 閉じた式は mirt の推定値で 1e-14、通しで 2e-9（正規オージャイブの SE は相対 3e-9）。MML の推定値は 2.6e-6 以内（V61 と同じく mirt の最後の E 表のため）、SE は相対 2e-6 以内。重み付きの親モデルにはウェイトが必須、重みなしの親モデルには不可、和が親モデルと一致することも確認 | `bfactor(..., survey.weights = w, SE = TRUE, SE.type = "Oakes", TOL = 1e-10)`; `pirt(m, survey.weights = w, TOL = 1e-10, SE.type = "Oakes" / "complete" / "Richardson")`、`pirt(m, estimator = "LKA" / "FA")` | field |
| V62 | 潜在回帰（DESIGN §34、#179）: (a) 2PL、12 項目、$N=1500$、$x_1\sim N(0,1)$、$x_2\sim$ Bernoulli(0.5)、5% MCAR。(b) GRM $K=4$、8 項目、$N=1000$、$x_1$ は正規、$x_2\sim U(-1,1)$。(c) Rasch、10 項目、$N=1000$、共変量 1 つ、残差分散は自由。101 点・$[-10,10]$。対数尤度は相対 1e-8（実測は絶対値で $2\times10^{-12}$ 以下）、推定値すべて 1e-4（実測 $7\times10^{-8}$ 以下）、EAP 1e-5（実測 $3\times10^{-7}$ 以下）、MAP 1e-4（実測は SE で $3\times10^{-5}$ 以下）。SE は対数尤度を通じて確かめる: 推定値のまわりの 6 点で flexpyirt の対数尤度が mirt と一致すること（1e-6。実測 $4\times10^{-12}$ 以下）、Oakes SE がその関数の中心差分 Hessian による SE と一致すること（相対 1e-4）を確かめる。係数の SE は mirt の Richardson SE とも比べる（相対 1e-6。実測 $3.4\times10^{-8}$）。Richardson SE は mirt 1.48.6 から Hessian によるものと一致する（2PL の $\beta$ は 0.0371 / 0.0681。それまでは 0.0357 / 0.0677）。(a) と (b) では、1.49 から一致するようになった Oakes SE（それまでは 0.0262 / 0.0378）とも比べる | `mirt(dat, 1, itemtype, covdata = cov, formula = ~ x1 + x2, SE = TRUE, SE.type = "Oakes" / "Richardson", TOL = 1e-10)`。与えたパラメタでの対数尤度は `mirt(..., pars = <est = FALSE にした値>)`。`fscores(method = "EAP" / "MAP")` | field |
| V63 | 等化得点の標準誤差とリンクの連鎖（DESIGN §35、#180）: equateIRT の `est2pl` のフォーム test1〜test3（2PL、各 20 項目、推定値と共分散行列）。`gauss.quad.prob(30, "normal")` 上の Haebara と Stocking–Lord のリンク test1 → test2、test2 → test3。連鎖 test1 → test3。test2 → test1（直接リンクの逆）と test3 → test1（連鎖の逆）の TSE と OSE（合成の重み 0.5、$[-6,6]$ の等間隔 61 点）。係数 $10^{-7}$（実測 $1.1\times10^{-9}$ 以下）、その共分散は相対 $10^{-6}$（実測 $2\times10^{-9}$ 以下）、等化得点 $10^{-6}$（実測 $6\times10^{-9}$ 以下）、SE は相対 $10^{-6}$ または絶対 $10^{-12}$（実測 $4\times10^{-9}$ 以下。TSE の最高点は 0 に対し $4\times10^{-15}$）、新フォームの尺度の $\theta$ は $10^{-6}$ | `modIRT()`、`alldirec(method = "Haebara" / "Stocking-Lord")`、`chainec()`、`score(method = "TSE" / "OSE", se = TRUE, w = 0.5, theta =, weights =)`（equateIRT 2.5.2。mirt は使わない） | #180 |
| V64 | ブートストラップ（DESIGN §36、#181）: (a) ノンパラメトリック・ブートストラップの SE を `boot.mirt()` と比べる（両側とも 2000 反復、乱数は別）: 2PL、10 項目、$N=1500$、5% MCAR と、GRM $K=4$、6 項目、$N=1000$。81 点・$[-8,8]$。許容誤差はモンテカルロ誤差（片側約 1.6%）から: 各 SE が 12% 以内、比の平均が 4% 以内。実測の最大差は 6.3%（2PL）と 4.7%（GRM）、比の平均は 1.005 と 0.991（2000 反復の時間は CPU で flexpyirt 102 秒と 203 秒、mirt 833 秒と 544 秒）。(b) パラメトリック・ブートストラップによる M2 検定の第 1 種の誤り（`validation/simulation/bootstrap_type1.py`: 2PL、8 項目、$N=500$ から 200 データ、$B=99$）: 棄却率は 0.05 で 0.050、0.10 で 0.065（二項 SE は 0.015 と 0.021。テストは 3 SE まで許す）。p 値は格子 $k/100$ 上にあり、上側の裾がやや薄い（Kolmogorov–Smirnov 距離 0.11、$p=0.015$）ので、0.05 より上ではやや保守的。小さな再実行（10 データ）をテストで流す | `mirt(..., SE.type = "Oakes", TOL = 1e-6)` に対する `boot.mirt(m, R = 2000)`。シミュレーション研究（ブートストラップ M2 検定の参照実装はない） | #181 |
| V65 | 一般の Wald 検定とプロファイル尤度区間（DESIGN §37、#182）: LSAT7 の 2PL（Wald: $a_1=a_3$、2 行の $a_1=a_2=a_3$、$d_1+d_2=0.5$）、潜在分布の分散を自由にした LSAT7 の Rasch、3PL（8 項目、$N=2000$）。81 点・$[-8,8]$。Wald の $W$ は相対 $10^{-6}$ 以内（実測 $3\times10^{-8}$ 以下）。PLCI の端点は 2PL と Rasch で $10^{-4}$ 以内（実測 $2.2\times10^{-5}$ 以下）、3PL は mirt が収束したところで $10^{-2}$ 以内（t04.a と、t04.d の下端を除く。実測: t07.d の上端 5.6e-3）。mirt の `PLCI.mirt()` は 3PL の当て推量パラメタをプロファイルできず、t07.a（上端。30 を返す）は収束せず、t04.a（当て推量が境界）では早く止まる（mirt の端点での逸脱度 0.59）。1.49 からは t04.d の下端でも早く止まる。そこで flexpyirt の 3PL の各端点は、パラメタをそこに固定して推定し直すと切断点になることも確かめる（$2\times10^{-3}$） | `wald(m, L, C)`。`mirt(..., optimizer = "NR", TOL = 1e-10)` に対する `PLCI.mirt(m, parnum = <推定した g 以外>)` | #182 |
| V66 | Lagrange 乗数（スコア）検定（DESIGN §38、#183）: 分散自由の LSAT7 Rasch（固定の傾きを 1 つずつ解放。傾き 2 と 3 をまとめて）と、2 群の 2PL（8 項目、$N=2\times1000$、項目 3 に切片の DIF。全項目について群 B の $d$、$a$、両方を解放）。81 点・$[-8,8]$。mirt の `lagrange()` は解放したパラメタのスコアしか使わず、等値を分ける場合に誤るので、参照値は mirt の部品から組み立てたスコア統計量: 解放したモデルのすべての自由パラメタについての mirt の対数尤度の Richardson 勾配と、そのモデルの mirt の Oakes 情報量。$X^2$ は相対 $10^{-5}$ 以内（実測 $9.2\times10^{-8}$ 以下）、対数尤度は $10^{-6}$（実測 $2\times10^{-12}$）。mirt 自身の値は、Rasch のケースでは一致し（相対 $2\times10^{-5}$。実測 $9.4\times10^{-6}$）、DIF のケースでは一致しない（たとえば 2.203 に対し 1.532） | `mirt(..., "Rasch")`、`multipleGroup(..., invariance = c(<項目>, "free_means", "free_var"))`。`lagrange(m, parnum)`。`mirt(..., pars = <解放>, TOL = NaN)` に対する `mirt:::numerical_deriv(type = "Richardson")` と `infoAsVcov = TRUE` での `vcov()` | #183 |
| V67 | 項目デザイン（DESIGN §39、#184）: Rasch の LLTM（12 項目、$N=1500$、$\mathbf Q=(1,f_1,f_2)$、潜在分散は自由）と、切片をデザインで与えた 2PL（10 項目、$N=2000$、$\mathbf Q=(1,f_1)$、傾きは自由、$N(0,1)$）。$[-8,8]$ の 81 節点。係数・傾き・分散は $10^{-6}$ 以内（実測 $4\times10^{-8}$ 以下）、対数尤度は $10^{-6}$（実測 $10^{-9}$）。TAM の `se.xsi` は観測情報量の逆行列ではない（0.040 に対し 0.017。$1/\sqrt{I_{kk}}$ より小さい）ので、SE はデザインのパラメタ表示での周辺対数尤度の中心差分 Hessian と比べる（相対 $10^{-4}$）。単位デザインは構造化しない Rasch の推定を再現する（単体テスト） | TAM 4.3.25 の `tam.mml(A = )`、`tam.mml.2pl(A = , irtmodel = "2PL")`（`control = list(nodes = <[-8, 8] の 81 点>, conv = 1e-10, convD = 1e-10)`） | #184 |
| V68 | LPCM と 2 つのパラメタへのデザイン（DESIGN §39、#184）: PCM の LPCM（10 項目、4 カテゴリ、$N=2000$、$d_{jk}=k\,(\beta_0+\beta_1f_1+\beta_2f_2)+\sum_{h=2}^k\tau_h$、潜在分散は自由）、傾きが自由で切片をデザインで与えた GPCM（8 項目、3 カテゴリ、$N=2000$、$N(0,1)$）、切片をデザインで与え傾きを 2 群で共有する 2PL を `a` と `d` への 1 つのデザインとして書いたもの（10 項目、$N=2000$）。$[-8,8]$ の 81 節点。係数・傾き・分散は $10^{-6}$ 以内（実測は LPCM で $6\times10^{-7}$、ほかは $4\times10^{-8}$ 以下）、対数尤度は $10^{-6}$（実測 $3\times10^{-8}$ 以下。LPCM では flexpyirt のほうが $3\times10^{-8}$ 高いので、$6\times10^{-7}$ は TAM が少し早く止まったため）。SE は V67 と同じく中心差分 Hessian と比べる（相対 $10^{-4}$）。TAM の `se.xsi` はやはり小さい（LPCM の位置で 0.038 に対し 0.009）。GRM の閾値（TAM に対応するものがない）: `d1`、または `a` と `d1` への指示変数の列のデザインは `equal_across_items()` を再現し、PCM の全閾値への $\mathbf Q=\mathbf I$ は構造化しない推定を再現する（単体テスト） | TAM 4.3.25 の `tam.mml(A = )`、`tam.mml.2pl(A = , irtmodel = "GPCM")`、`tam.mml.2pl(A = , irtmodel = "2PL.groups", est.slopegroups = )`（`control = list(nodes = <[-8, 8] の 81 点>, conv = 1e-10, convD = 1e-10)`） | #184 |
| V69 | 潜在回帰の第 2 段階（DESIGN §34.10–11、#179）。(a) Rubin の規則: $M=5$ と $M=10$ 組の代入した結果変数への `lm()`（$n=60$、係数 3 つ）の係数と共分散行列、および $B=0$ の場合に `pool_plausible_values()` を適用。統合した推定値・全共分散・Rubin の自由度・欠測情報の割合を mitools と、係数ごとの $\bar Q,\bar U,B,T,r,\gamma,\nu$ を `dfcom = Inf` と `dfcom = n - 3`（Barnard–Rubin）の mice と比べる。相対 $10^{-10}$（実測 $3\times10^{-14}$）。mitools 自身の小標本の自由度は Barnard と Rubin の $1-\lambda$ の代わりに $\bar U/(\bar U+B)$ を使うので、その参照にはしない。(b) 2 群（$N=2\times1000$、2PL、群間で等しい 10 項目、$x_1$ は正規、$x_2$ は 2 値、5% MCAR、101 点・$[-10,10]$）。mirt の `multipleGroup()` は `formula =` で止まるので: `shared`（焦点群の切片は自由、分散は 1、$\boldsymbol\beta$ は共有）は群のダミーを使った単一群の `mirt(covdata =, formula = ~ gB + x1 + x2)` と、`by_group`（パラメタ表で群ごとの $\boldsymbol\beta$）は `formula = ~ gB * (x1 + x2)` と、`free_var`（`by_group` で焦点群の分散も自由。単一群では表せない）は R で書いた周辺対数尤度の最大点（解析的な勾配、nlminb と Newton 法 2 回、勾配の最大 $6\times10^{-14}$）と比べる。この R の関数は mirt の推定値とずらした 6 点で `shared` の mirt の対数尤度と $2\times10^{-12}$ 以内で一致する。対数尤度は相対 1e-8（実測は絶対値で $4\times10^{-11}$ 以下）、推定値 1e-4（実測 $8\times10^{-8}$ 以下）、ずらした 6 点の対数尤度 1e-6（実測 $5\times10^{-11}$ 以下）、Oakes の SE と中心差分 Hessian による SE は相対 1e-4（実測 $2\times10^{-10}$）、EAP 1e-5（実測 $3\times10^{-7}$ 以下）、MAP 1e-4（実測 $4\times10^{-5}$ 以下）。mirt の SE は使わない（V62） | (a) mitools 2.7 の `MIcombine(results, variances)`、mice 3.20.0 の `pool.scalar(Q, U, dfcom =)`（mirt なし）。(b) `mirt(dat, 1, "2PL", covdata =, formula =, TOL = 1e-10)`、`mirt(..., pars = <est = FALSE>)`、`fscores(method = "EAP" / "MAP")`。R の周辺尤度と `nlminb()` | #179 |
| V70 | 複数フォームの同時リンキング（DESIGN §35、#180）: equateIRT の `est2pl` と `est3pl`（各 20 項目のフォームが 5 つ。フォーム 1–2、2–3、3–4、4–5、5–1 が 10 項目を共有）。推定値と共分散行列は `modIRT()` のものを flexpyirt の $(a,d,g)$ にデルタ法で変換。`link_multiple()` の `"mean_mean"`、`"mean_geometric_mean"`、`"haebara"`、`"stocking_lord"` を基準フォーム 1 で、`"haebara"` を基準フォーム 3 でも、`gauss.quad.prob(30, "normal")` 上で求める。基準フォームからほかの各フォームへの TSE と OSE（合成の重み 0.5、$[-6,6]$ の等間隔 61 点）を逆リンクで求める。係数 $10^{-8}$（実測 $\le1.9\times10^{-10}$）、共分散は最大成分の $10^{-8}$（実測 $\le3\times10^{-10}$）、等化得点と SE は $10^{-6}$。平均-平均は係数 $5\times10^{-7}$（実測 $2.3\times10^{-7}$）、共分散は最大成分の $10^{-3}$（実測 $3.4\times10^{-4}$）。equateMultiple が比例当てはめを $10^{-7}$ で止め、止める規則 $10^{-5}$ で数値微分するため。flexpyirt の SE はどの方法でも全体の中心差分と $10^{-4}$ で一致する（`tests/test_link_multiple.py`） | `modIRT()`、`multiec(method = "mean-mean" / "mean-gmean" / "irf" / "trf", base = 1 / 3, se = TRUE, nq = 30)`、`score(method = "TSE" / "OSE", se = TRUE, w = 0.5, theta =, weights =)`（equateMultiple 1.2.0、equateIRT 2.5.2。mirt は使わない） | #180 |
| V71 | 残差依存コピュラ（DESIGN §40.1〜40.7、§40.9 に結果）: 固定パラメタでの全 $2^9$ パターンの尤度（3 族、絶対差 $5\times10^{-15}$ 以下、`tests/test_copulas.py`）と、推定から通しの 6 ケース（対数尤度 $8\times10^{-12}$、推定値 $6\times10^{-9}$ 以下、`tests/test_copula_fit.py`）。`copula::pCopula` との比較は未実施（開発機に GSL がない）。当初の計画: コピュラの値（Frank、Cook–Johnson、2〜4 次元）、sirt の推定値と格子での受験者ごとの尤度（境界混合・Cook–Johnson・Frank、Rasch と傾きを推定した場合）、推定から通しの対数尤度と推定値。許容誤差は測ってから決める | R の `copula::pCopula()`、sirt 4.2.133 の `rasch.copula2(dat, itemcluster, copula.type = "bound.mixt" / "cook.johnson" / "frank", est.a = )`、`IRT.likelihood()` | field |
| V72 | 因子コピュラの項目モデル（DESIGN §40.8、§40.9 に結果）: 2 変量正規・Frank・Gumbel・生存 Gumbel とその混在、$K=2$ と $K=4$（9 ケース）、閾値を標本比率に固定した $\delta_j$（$6\times10^{-5}$ 以下）と対数尤度（$10^{-7}$ 以下）。2 変量正規は正規オージャイブの閉じた式と一致する（単体テスト）。`tests/test_factor_copula.py` | FactorCopula 0.9.3 の `mle1factor(ordinal = , copF1 = , gl = list(nodes = pnorm(theta), weights = <正規化した dnorm(theta)>), hessian = TRUE)`、61 点 $[-6, 6]$ | field |
| V74 | MH-RM 推定（DESIGN §42）: (a) 直積格子上の BA-EM と比べる（$N=2000$）。相関のある 2 因子の確認的 2PL（10 項目。5 シードで最大差 0.059、RMS 0.014。`tol=2e-4` では 0.042 と 0.009。シード 0 と 1 で Louis の SE は Oakes と 2.2% 以内）、$D=2$ の探索的 GRM（$K=4$）と GPCM（$K=3$）（切片 0.06 以内、oblimin 負荷量 0.05 以内、共通性 0.03 以内。GPCM の SE は、傾きの 1 つが MLE から 0.55 SE 離れたシード 1 で 9.3% 以内、シード 2 で 3.5% 以内。SE は MH-RM の推定値で評価するので、その誤差を受け継ぐ）。同じ格子上の対数尤度は最大値より高々 0.5 低い。(b) V78a の 6 因子の独立クラスター 2PL を 1 次元の個別の推定と比べる: RMS 誤差 0.15 SE、決まりにくい傾き q22.a6（2.36、SE 0.40）はシード 2 で最大 0.87 SE（0.35）ずれる。SE の比の中央値は 1% 以内、その傾きの SE はその推定値で 34% 小さい。(c) mirt: V78c の 6 因子の探索的 2PL（切片、共通性、各シードの列をそろえた oblimin 負荷量が mirt のばらつきの範囲内。最低でも 0.04 / 0.04 / 0.08）。確認的 GRM（$K=4$、12 項目、相関のある 3 因子、交差負荷 2 つ、$N=2000$）: mirt EM との推定値の差は最大 0.045（RMS 0.013。mirt の MH-RM の 3 シードは 0.054、RMS 0.015）、Louis の SE は mirt の Oakes の SE と 4% 以内（mirt の MH-RM の SE は Oakes の 0.85〜1.69 倍）。(d) 単体テスト: 共有パラメタと潜在パラメタに足し込んだ項目ごとの微分を完全データ尤度全体の `jax.hessian` と比べる（$10^{-9}$）、同じキーなら同じ推定、設定の誤り、JSON の往復 | `validation/r/v74_mhrm_reference.R`: 3 シードの `mirt(..., method = "MHRM", SE.type = "MHRM", technical = list(set.seed = s))` と `mirt(..., method = "EM", quadpts = 21, SE.type = "Oakes", TOL = 1e-6)`。V78c の `v78_mhrm.json` | §42 |
| V75 | 回転前の探索的 MIRT（DESIGN §41）: 交差負荷を持つシミュレーションデータで、2PL の $D=2$（$J=10$、$N=2000$）と $D=3$（$J=12$、$N=2500$）、GRM（$K=4$）と GPCM（$K=3$）の $D=2$（$J=8$、$N=1500$）。両側とも最後の項目をアンカーにする mirt の階段形の識別。回転前の傾きと切片 1e-4 以内、対数尤度 1e-6（相対）、Oakes の SE 1e-3（相対）、回転前の EAP 1e-4（mirt の `fscores()` と同じ格子で採点。3 因子でも次元あたり 31 点。GPCM の EAP は mirt 1.48.7 から比べる。下記）。4 因子（$J=16$、$N=2000$）は 1 段の `Quadrature.qmc(10_000)` を $11^4$ 格子での mirt の EM（`TOL = 1e-6`）と比べ、対数尤度 1.5 以内（flexpyirt が 1.4 高い）、切片 0.05 以内（0.038）。傾きと SE は比べない: mirt の既定のアンカー i14 は自分の傾きがほぼ 0 で、そこでは尤度が平ら（同じ QMC 節点で mirt の推定値は flexpyirt の最大値より 0.97 低いだけで、$\mathbf A\mathbf A^\top$ は最大 0.63 違う） | `mirt(data, D, itemtype = , quadpts = , TOL = 1e-8, accelerate = "squarem", SE = TRUE, SE.type = "Oakes")`。$D=4$ は `quadpts = 11`、`theta_lim = c(-5, 5)`、`TOL = 1e-6` | §41 |
| V76 | 解析的回転（DESIGN §41）: (a) Harman の 24 検査（4 因子の ML 負荷量）と任意の向きの 3 因子の行列で、それぞれ 11 の回転（quartimin、$\gamma=0.5$ の oblimin、Kaiser 正規化した oblimin、斜交と直交の geomin、正規化あり・なしの varimax、quartimax、斜交と直交の部分指定 target、promax）での `rotate()`。負荷量と $\boldsymbol\Phi$ は 1e-6 以内、基準値 1e-8（相対）。実際の差はおよそ 1e-12。(b) V75 の推定で、oblimin、quartimin、geominQ / geominT、varimax、quartimax、promax の `loadings()` を mirt の `summary(rotate = )` と比べる（負荷量、$\boldsymbol\Phi$、$h^2$ は 1e-4 以内。promax は mirt 自身の varimax が `eps = 1e-5` で止まるので 1e-3）。`rotate()` の傾きを `coef(rotate = )` と、回転後の EAP を `fscores(rotate = )` と 1e-4 以内（2PL、GRM） | GPArotation 2026.8.2 `GPForth()` / `GPFoblq()`（`eps = 1e-10`）、`varimax(eps = 1e-14)` を使う mirt の promax。mirt `summary()`、`coef()`、`fscores()` | §41 |
| V77 | 回転後の負荷量・因子間相関・傾きの標準誤差（DESIGN §41.7）: flexpyirt の陰関数微分を、R のデルタ法（推定値での回転から GPArotation をやり直す numDeriv の Richardson ヤコビアンに、mirt の傾きの Oakes 共分散をかけたもの）と比べる。2PL の $D=2,3$、oblimin、geominQ、varimax: 5e-3 以内（相対）。flexpyirt 自身の推定と共分散を使うので、許容誤差は V75 の差を含む。回転全体の中心差分と 1e-4（相対）以内で一致することも単体テストで確かめる | numDeriv `jacobian()`、GPArotation、mirt `vcov()` | §41 |
| V78 | $D\ge6$ の適応型 QMC（DESIGN §41.11）: (a) 4 項目ずつの無相関な 6 因子（$N=1500$）を 1 次元の Gauss–Hermite の推定 6 つと比べる: 推定値 2e-2 以内（実測 8.9e-3）、SE 2e-2（相対。1.1%）、対数尤度 2.0（$-1.09$）。(b) 2 因子の探索的モデルを Gauss–Hermite 41 点の格子と比べる（対数尤度 0.3、切片と oblimin 負荷量 2e-2、EAP 5e-2）。(c) 6 因子の探索的 2PL（$J=24$、$N=2000$）を 3 つのシードの mirt MH-RM と比べる: 切片と共通性はシード平均からモンテカルロ SD の 4 倍か 0.03 以内（実測 0.049 と 0.035、SD は 0.019 と 0.011）、列をそろえた oblimin 負荷量 0.06 以内（0.056） | `mirt(data, 6, method = "MHRM", technical = list(NCYCLES = 4000, set.seed = s))`、$s=1,2,3$ | §41 |
| V79 | 多母集団・多因子の項目デザイン（DESIGN §39.9、#184）: 2 群の Rasch LLTM（各群 $N=1000$、10 項目、$\mathbf Q=(f_1,f_2)$、各群 $N(\mu_g,\sigma_g^2)$）、傾きが自由で切片をデザインで与え、どちらも 2 群に共通な 2PL（10 項目、第 1 群は $N(\mu_1,1)$）、項目間 2 次元の Rasch LLTM（12 項目、$N=1500$、平均と共分散行列は自由）。$[-8,8]$ の 81 節点、2 次元では 41 節点の直積。係数は $10^{-6}$ 以内（実測 $2\times10^{-8}$ 以下）、傾きと潜在分布のモーメントは $10^{-6}$（実測 $2\times10^{-8}$ 以下。2PL は $10^{-5}$、実測 $1.2\times10^{-6}$。TAM は分散の収束フラグを一度立てると戻さないので、潜在分布のモーメントが動いている途中で止まる）、対数尤度は $10^{-6}$（実測 $3\times10^{-9}$ 以下。2PL は $10^{-5}$。TAM が報告する逸脱度が TAM 自身の推定値での尤度より $1.5\times10^{-6}$ 低いため）。TAM の推定値での flexpyirt の対数尤度は、その最大値と $10^{-7}$ 以内で一致する（実測 $3\times10^{-9}$ 以下）。SE は V67 と同じく中心差分 Hessian と比べる（相対 $10^{-4}$）。TAM の `se.xsi` はその 0.57〜0.78 倍。ケースの作り方は TAM の 2 つの性質による。(1) TAM の共分散の更新は、事後の 2 次モーメントを推定した平均の周りで中心化し、そのあとで固定した平均を戻す（`tam_mml_mstep_regression`）。そのため平均を 0 に固定すると分散は最尤推定にならない。平均を固定し切片の列を入れた最初の版では、TAM の共分散は $1.5\times10^{-3}$ ずれ、flexpyirt の対数尤度が $9\times10^{-4}$ 高く、flexpyirt の共分散での TAM 自身の逸脱度は TAM の推定値でのものより良く、TAM を推定値から再開すると尤度の低いほうへ動いた。そこで平均はすべて自由にし、デザインに切片の列を入れない（行がすべて 0 の項目が位置を固定する）。(2) TAM の対数尤度は格子上の事前分布を正規化し直さないので、格子の外の裾の確率だけずれる（$[-6,6]$ で $6$〜$8\times10^{-5}$）。そのため格子は $\pm8$ まで取る。単体テスト: 指示変数の列のデザインは、2 群・相関のある 2 因子・bifactor で `equal_across_items()` を機械精度で再現する | TAM 4.3.25 の `tam.mml(A = , group = , beta.fixed = FALSE)`、`tam.mml.2pl(A = , group = , irtmodel = "2PL", beta.fixed = FALSE)`、`tam.mml(A = , Q = , beta.fixed = FALSE)`（`control = list(nodes = <[-8, 8] の 81 点>（2 次元は 41 点）, conv = 1e-10, convD = 1e-10)`） | #184 |
| V80 | 標本ウェイトつきの項目デザイン（DESIGN §39.10、#184）: 重み付きの Rasch LLTM（12 項目、$N=1500$、ウェイト $U(0.5,2)$、$N(\mu,\sigma^2)$）と、傾きが自由で切片をデザインで与えた重み付きの 2PL（10 項目、$N=1500$、$N(\mu,1)$）。$[-8,8]$ の 81 節点、平均はすべて自由で切片の列はない（V79 と同じ）。係数・傾き・潜在分布のモーメントは $10^{-6}$ 以内。TAM は `pweights` の和を $N$ にそろえるので、TAM の対数尤度は flexpyirt のものの $N/\sum w$ 倍（$10^{-6}$ で確認）。TAM にはデザインに基づくサンドイッチがない。`se="sandwich"` は推定値を変えず、指示変数のデザインの重み付きサンドイッチ・外積・クラスタ頑健な SE は `equal_across_items()` のものと機械精度で一致する（単体テスト。その経路は重み付きサンドイッチのケースで照合済み） | TAM 4.3.25 の `tam.mml(A = , pweights = , beta.fixed = FALSE)`、`tam.mml.2pl(A = , pweights = , irtmodel = "2PL", beta.fixed = FALSE)`（`control = list(nodes = <[-8, 8] の 81 点>, conv = 1e-10, convD = 1e-10)`） | #184 |
| V82 | テストレット・コピュラの DESIGN §40.6 のメソッド（結果は §40.9）: 固定したパラメタでの項目情報量（$4\times10^{-15}$）とテスト情報量（$5\times10^{-10}$。許容 $10^{-8}$）、4 つの族、2 値と段階反応、`tests/test_copula_methods.py`。JSI は縮めたモデルの再推定、等化得点の SE は数値微分、`Model` からのシミュレーション（自前の計算との比較） | `validation/r/v82_copula_information_reference.R`: mirt の `iteminfo()` / `probtrace()`、コピュラの定義式から R で計算したテストレットの情報量 | §40 |
| V83 | `with_copula()` と他のモデル構造の組み合わせ（DESIGN §40.3〜40.6、§40.9 に結果、#216）。(a) R: Frank のテストレットを持つモデルで、固定パラメタでの全反応パターンと欠測のある 40 パターンの対数尤度。相関のある 2 因子（424 パターン、$15^2$ 節点。因子の中のテストレットと 2 因子にまたがるテストレット）、双因子（808 パターン、$11^3$ 節点。特殊因子の中、特殊因子の項目と特殊因子を持たない項目、特殊因子を持たない項目どうしのテストレット）、2 層（424 パターン、$7^4$ 節点）。どのケースも 3 カテゴリの段階反応項目がテストレットに入る。R は直積格子全体で和をとり、flexpyirt は双因子と 2 層で次元縮約を使う。許容誤差は相対 $10^{-10}$、実測は最大 $5\times10^{-15}$。(b) 自前の計算との比較（`tests/test_copula_combinations.py`・`tests/test_copula_combinations_factors.py`・`tests/test_copula_combinations_bifactor.py`、`tests/_copula_direct.py`: Frank の式と包除和を 1 行ずつ、格子全体で計算）: 潜在分布 `EmpiricalHistogram`・`DavidianCurve`・`NormalMixture`、項目やテストレットをまたぐパラメタの共有（全項目に共通の識別力と両テストレットに共通の $\delta$、テストレットの項目と外の項目、2 群）、相関のある 2 因子、双因子について、対数尤度（相対 $10^{-11}$）、Fisher の恒等式（$10^{-8}$）、勾配の中心差分による SE、$\delta$ と共有パラメタの復元。2 因子モデルの EAP / MAP / ML と方向つきのテスト情報量は定義どおりの計算と比べる | `validation/r/v83_copula_combinations_reference.R`: カテゴリ確率は、全パラメタを固定したオブジェクト（`TOL = NaN`）の `mirt::probtrace()`。Frank コピュラ、頂点についての包除和、直積格子上の和（重みは正規化した多変量正規密度）はスクリプトに書いた。これらのモデルを推定できる R パッケージはない | #216 |
| V85 | 相関のある 2 因子の潜在回帰（DESIGN §34.12、#179）: 確認的な 2PL、10 項目（因子ごとに 5）、$N=1000$、両因子に $x_1\sim N(0,1)$ と $x_2\sim$ Bernoulli(0.5)、5% MCAR、残差分散 1、残差相関は自由、因子ごとに $[-8,8]$ の 41 点。対数尤度は相対 1e-8（実測は絶対 $3\times10^{-9}$）、全推定値 1e-4（実測 $3\times10^{-6}$）、EAP 1e-5（実測 $7\times10^{-6}$）、MAP 1e-4（SE で実測 $3\times10^{-5}$）。SE は V62 と同じく、ずらした 4 点での対数尤度 1e-6（実測 $2\times10^{-12}$）と、Oakes の SE を中心差分 Hessian と相対 1e-4 で照合。mirt の $B$ の Oakes SE は小さすぎ（0.029 / 0.042 に対し 0.047 / 0.087）、mirt 1.49 ではこのモデルの情報量の逆行列が求まらない | `mirt(dat, mirt.model("F1 = 1-5\nF2 = 6-10\nCOV = F1*F2"), "2PL", covdata =, formula = list(F1 = ~ x1 + x2, F2 = ~ x1 + x2), TOL = 1e-10)`、`mirt(..., pars = <est = FALSE>)`、`fscores(method = "EAP" / "MAP")` | #179 |
| V86 | Latent regression, cross-product and sandwich SEs (DESIGN §34.13, #179): (a) two groups, 2PL 8 items equal across groups, shared coefficients, $N=600$, 41 points on $[-6,6]$, unweighted and with sampling weights U(0.5, 2) and 40 clusters; (b) two correlated factors, $N=500$, 21 points per factor. Estimates 1e-5, `crossprod` / `sandwich` / cluster-sandwich SEs 1e-5 relative (all pass) | R marginal likelihood (nlminb + Newton, max gradient $\le10^{-6}$), `numDeriv::jacobian` person scores and `numDeriv::hessian`; no mirt (its latent-regression SEs are unreliable and it has no weights / clusters with `covdata`) | #179 |
| V87 | 潜在回帰の推定後の統計量（DESIGN §34.14、#179）: 2PL、10 項目、$N=1000$、$x_1$ は正規、$x_2$ は 2 値、欠測なし、$[-10,10]$ の 101 点。mirt と比べるもの: infit / outfit（`itemfit(fit_stats = "infit")`、相対 1e-4）、`personfit()`（$Z_h$・infit・outfit、1e-4）、`testinfo()`（相対 1e-4）。mirt の推定値から各受験者の事前分布で R で計算し直すもの（mirt の S-X2 と EAPsum は共変量を無視し、`M2()` と LD は止まる）: 受験者の事前分布の混合による S-X2（R の Lord–Wingersky と mirt の `collapseCells()`。相対 1e-4、自由度は一致）、受験者ごとの EAPsum（1e-4）、LD の $X^2$ / $G^2$（相対 1e-4）、$\Gamma=N^{-1}\sum_i(E_i[\mathbf m\mathbf m^\top]-\pi_i\pi_i^\top)$ と numDeriv の $\Delta$ による M2（相対 1e-4、実測 $2.4\times10^{-5}$。自由度は一致。$p$ は相対 1e-3）、項目 1〜4 を除いた JSI（mirt の再推定と、mirt の対数尤度に一致する R の尤度の numDeriv Hessian による SE。1e-3） | `mirt(dat, 1, "2PL", covdata =, formula = ~ x1 + x2, TOL = 1e-10)`、`itemfit()`、`personfit()`、`testinfo()`、`numDeriv` による R の再計算 | #179 |
| V88 | 3PL・4PL・名義反応の項目による探索的 MIRT（DESIGN §41.3、§41.6）。mirt の階段形の識別で 2 因子: (a) 3PL（$J=12$、$N=5000$）と (c) 名義反応（$K=4$、$J=8$、$N=2500$、順序の入れ替わった得点関数）: 回転前の推定値 1e-4 以内（実測 約 2e-6）、対数尤度 1e-6（相対）、Oakes の SE 1e-3（相対）。回転前と回転後（oblimin、geominQ、varimax、promax）の負荷量を名義反応の再尺度化 $\max_k\mathrm{ak}_k/(K-1)$ をつけて `summary(rotate = )` と比べ、3PL では `coef(rotate = )` の傾きと `fscores(rotate = )` の EAP も比べる。(b) 4PL（$J=12$、$N=10000$、$g\sim\mathrm{Beta}(3,17)$、$u\sim\mathrm{Beta}(17,3)$）: mirt が最大値に達しない（下）ので、flexpyirt の対数事後が mirt の推定値でのそれ以上で 0.1 以内（実測 +0.018）、漸近線と切片 0.05 以内（傾きは比べない。事後分布がその方向に平らで、$\mathbf A\mathbf A^\top$ は mirt と最大 25% 違う）。名義反応の回転後の SE（尺度を $\mathrm{ak}$ を通して微分）は単体テストで有限差分と比べる | `mirt(data, 2, itemtype = , quadpts = 31, TOL = 1e-8, accelerate = "squarem", SE.type = "Oakes")`、4PL は `pars` で `expbeta` の事前分布 | §41 |
| V89 | 適応型 QMC の第 2 段階（DESIGN §41.11）: `Quadrature.adaptive_qmc()`（2048 点）の 2 因子モデルを R mirt の $41^2$ 格子の EM と比べる: (a) 2 群（2PL、$N=1200+1000$、全項目を群間で等値、焦点群の平均・分散・共分散を自由）、(b) 相関が自由で対数正規 / 正規の事前分布をおいた GRM（$K=3$、MAP）。推定値 1e-2 以内、SE 3e-2（相対。事前分布のある傾き 1 つで実測 2.4%）、対数尤度 0.3。Gauss–Hermite 41 点の格子での flexpyirt の BA-EM とも比べる: 2 群、項目間で共有する傾き、クラスターつきのウェイト（サンドイッチ SE）、$g$ に Beta 事前分布をおいた 3PL（推定値 0.1 SE か 1e-2 以内、SE 3e-2、3PL は 4e-2: 傾き 1 つで 3.5%）。EAP は格子の推定の 2e-2 以内、MAP / ML / WLE は 5e-2 以内、同じパラメタでは 1e-5 以内（求積が要らない）。PV は適応 EAP と SD を再現（5%）。3 つの初期値が同じ最大値に達する。提案分布の幅の既定（潜在分散が自由なら 1.5）の根拠は DESIGN §41.11 | `multipleGroup(data, model, group = factor(, levels = c("ref", "foc")), invariance = c(items, "free_means", "free_var"), quadpts = 41, SE.type = "Oakes", TOL = 1e-8)`、`mirt(..., PRIOR = (..., a1, lnorm, 0.2, 0.5), (..., d1, norm, 1, 2), (..., d2, norm, -1, 2))` | §41 |
| V90 | 多母集団の MH-RM（DESIGN §42.1、第 2 段階）: 2 群の確認的 2PL（$D=2$、$N=1500+1500$、全項目を群間で等値、焦点群の平均・分散・共分散を自由）を mirt の $41^2$ 格子の EM と比べる: 推定値は 0.06 か EM の SE 1 つ分以内（V74 と同じく、止めた Robbins–Monro の反復のモンテカルロ誤差。焦点群の `COV_11`（SE 0.133）は 3 つのシードで 0.035–0.086 低く、mirt 自身の MH-RM のシードは 0.02–0.12 ずれた）、EM の最大値からのずれは mirt の MH-RM のシードの 1.5 倍以内。MH-RM の推定値での Louis の SE は Oakes の 20% 以内（推定値の誤差を受け継ぐ）。MH-RM の推定値での格子の対数尤度は最大値から $0.05\,p$ 以内の低さ。EM の最大値では、サンプラーで平均した完全データのスコアが動かすのはどのパラメタも 0.007 以下（固定点に偏りはない）で、そこでの Louis の SE は Oakes と 0.4% 以内（4000 サイクル。別データの単体テストは 8000 サイクルで 5%）。単体テスト: 群ごとの微分を `jax.hessian` と、群ごとに書き下した完全データ尤度と比べる。BA-EM との一致 | `multipleGroup(data, model, group = factor(, levels = c("ref", "foc")), invariance = c(items, "free_means", "free_var"), method = "MHRM", SE.type = "MHRM", technical = list(set.seed = s))`、$s=1,2,3$。同じものを `method = "EM"`、`quadpts = 41`、`SE.type = "Oakes"`、`TOL = 1e-8` で | §42 |
| V91 | 標本ウェイトとクラスタのもとでのデザインベースのブートストラップ（DESIGN §36.8、#217）: (a) リスケーリング・ブートストラップの各反復を、`survey.weights` = ウェイト × survey の `subbootweights()` の乗数による mirt の再推定と照合（30 反復。flexpyirt にも同じ乗数を与える）。20 人 × 40 校の 2PL（1 層、PSU は学校、3% MCAR）と、700 人の 2 群の 2PL（層は群、PSU は回答者、焦点群の平均は自由で分散は 1 に固定。分散を自由にすると mirt の EM がウェイト付きの最大値の手前で止まるため）。推定と反復は $10^{-6}$ 以内（実測 $1.0\times10^{-9}$、$5.1\times10^{-7}$）、対数尤度 $10^{-6}$（$2\times10^{-12}$）、ブートストラップ SE（survey の `scale = 1/(B-1)`）は相対 $10^{-5}$（$1.0\times10^{-6}$）。(b) 繰り返し標本（`validation/simulation/weighted_bootstrap.py`）: 情報のある 2 段抽出（1000 校から 40 校、生徒は $e^{0.5\theta}$ に比例する確率）を 200 回、$B=200$。ブートストラップ SE の平均と経験的 SD の比は 16 パラメタ中 14 個で 0.97〜1.10、$d=2.7$ の項目で 1.78 と 1.93（少数の極端な反復。サンドイッチは 0.92〜0.94）。パーセンタイル区間の被覆率 0.932（0.905〜0.960）、サンドイッチの Wald 区間 0.950 | survey 4.5 の `subbootweights()`、`mirt(..., survey.weights = w * m_b)` と `multipleGroup(..., invariance = c(<items>, "free_means"), survey.weights = )`、`TOL = 1e-10`、$[-10,10]$ の 101 点。シミュレーション | #217 |
| V92 | 標本ウェイトとクラスタのもとでのプロファイル区間とスコア検定（DESIGN §37.8、§38.8、#217）: (a) ウェイト付きの 2PL（25 人 × 40 校、3% MCAR）の 4 パラメタの `profile_ci()`、ウェイトのみとクラスタ付き。デザイン効果 $\delta_k$（1.54〜6.40）は R で書いたウェイト付き対数尤度の numDeriv による個人スコアとヘッセ行列から（ヘッセ行列の逆は mirt の Oakes 共分散と $8.5\times10^{-8}$ 以内）、端点はパラメタを固定し `survey.weights` で推定し直した mirt の `uniroot`。$\delta_k$ は相対 $10^{-5}$ 以内（実測 $1.6\times10^{-7}$）、端点は $10^{-6}$（$4.3\times10^{-8}$）。(b) ウェイト付きの 2 群の 2PL（群をまたぐ 30 校、q05 の切片に DIF）の `lagrange()`：焦点群の q05.d、q05.a と q05.d の同時、q02.a を、ウェイトのみとクラスタ付きで、mirt のウェイト付き制約付き推定値での numDeriv のスコアとヘッセ行列による $\mathbf s^\top\mathbf H^{-1}\mathbf C^\top(\mathbf C\mathbf V\mathbf C^\top)^{-1}\mathbf C\mathbf H^{-1}\mathbf s$ と照合：相対 $10^{-5}$ 以内（$1.1\times10^{-7}$）。DIF 項目では 8.17（ウェイト）と 4.46（クラスタ）、モデルに基づく値は 15.66 | `mirt(..., survey.weights = )` と `multipleGroup(..., invariance = c(<items>, "free_means", "free_var"), survey.weights = )`、`TOL = 1e-10`、$[-6,6]$ の 61 点。numDeriv の `jacobian()` / `hessian()`、`uniroot()` | #217 |
| V93 | MH-RM の推定結果での `bootstrap()` と `profile_ci()`（DESIGN §42.9、#217）: (a) MH-RM の推定結果（2 因子に相関のある確認的 2PL、10 項目、$N=1000$。i0.a1、i7.d、相関）の `profile_ci()` は、同じ求積上の BA-EM の推定結果の `profile_ci()` と $10^{-6}$ 以内で一致。(b) `validation/simulation/mhrm_bootstrap.py`: 同じモデルを MH-RM（既定の設定）で推定し、200 個の MH-RM の反復でノンパラメトリックにブートストラップ（すべて収束）。各反復の行を BA-EM でも推定すると、MH-RM の反復の推定値と BA-EM のものの差は最大でブートストラップ SE の 0.21 倍（RMS。MH-RM のモンテカルロ誤差）、MH-RM のブートストラップ SE は同じ反復の BA-EM のブートストラップ SE の 0.992〜1.042 倍、BA-EM の Oakes SE の 0.94〜1.15 倍（CPU で 14 分）。(c) 単体テスト：反復がその行とキーでの `fit_mhrm` に等しく、キーで再現する | 同じ求積上の flexpyirt の BA-EM の推定（V65、V74 で照合済み）、シミュレーション | #217 |
| V94 | 多次元のフォームの同時リンキング（DESIGN §35.16、#206。参照実装はない: equateMultiple と sirt は 1 次元、plink は 2 つずつのリンクを連鎖する）。(a) 1 因子: V70 の `est2pl` / `est3pl` のフォーム（共通項目のパラメタはすべて自由）で、多次元の目的関数とその勾配が 1 次元のものと相対 $10^{-13}$ / $10^{-11}$ 以内で一致し、その解が equateMultiple の係数と $10^{-8}$ 以内（基準 1 の Haebara と Stocking–Lord、基準 3 の Haebara）、項目パラメタについての $\kappa$ のヤコビアンが 1 次元のものと $10^{-9}$ 以内で一致する（したがって共分散は V70 のもの）。(b) 既知の対角・直交・斜交変換で作った、循環する誤差のない 2 因子 2PL の 4 フォーム: 係数 $10^{-8}$ 以内、目的関数 $\le10^{-18}$。(c) 同じフォームに誤差を加えたもの: 目的関数と `between(s, t)` が基準 1 と基準 3 で $10^{-8}$ 以内で一致。(d) 2 因子 2PL の 3 フォーム: `vcov` が全体の中心差分による共分散と相対 $10^{-4}$ 以内で一致（対角、斜交） | V70 の参照値を通じた `equateMultiple::multiec()`。復元、不変性、数値微分（`tests/test_link_multiple_multidim.py`） | #206 |
| V95 | ギブスサンプラー、試験的（DESIGN §43）。(a) プロビット 2PL の $a_j$、$d_j$、$\theta_i$ の事後平均と事後 SD を `MCMCpack::MCMCirt1d`（4 チェーン × 200,000 反復、間引き 40。500 人、6 項目、欠測 5%。事前分布は同じで、MCMCirt1d の傾きの事前分布は切断しないが傾きの抽出の最小は 0.27）と比べ、項目の平均と SD はすべて差の MCSE の 4 倍以内（最大 2.0）、受検者はすべて 4.5 倍以内（最大 3.0）、受検者の z 値の二乗平均が (0.75, 1.3)。(b) 分割 $\hat R$、順位正規化 $\hat R$、bulk / tail / basic ESS、平均と SD の MCSE が、固定した配列で R の `posterior` 1.8.1 と相対 $10^{-9}$ 以内で一致（$\hat R$ は $10^{-5}$。折り返しで 1 ulp の差による同順位）。奇数長、同順位、1 チェーンを含む。(c) 素朴な掃引、各移動、ASIS の項目の更新、HMC の項目の更新（ステップ幅と計量を固定。プロビットとロジット、単独と両方の移動つき）の同時分布の検定（Geweke, 2004）: 事前分布の平均と分散が MCSE の 4 倍以内、壊した尺度移動のヤコビアンと、HMC の変換 $u=\log a$ の対数ヤコビアンの欠落を検出（8 倍超）。HMC の事後平均と事後 SD が周辺化した更新と差の MCSE の 4 倍以内で一致。(d) シミュレーションデータでの回収。(e) 遠い裾での切断正規の抽出を厳密なモーメントと比較。(f) ロジスティック 2PL（Pólya–Gamma）: PG(1, c) の抽出を BayesLogit 2.4 の `rpg` と比較（$10^6$ 個の参照の抽出の 11 分位点での経験分布関数、$c$ は 0〜15、$|z|<4$、最大 2.8）、厳密な平均・分散・ラプラス変換と MCSE の 4.5 倍以内。素朴なロジスティックの掃引と、両方の移動を付けた周辺化した更新の同時分布の検定。回収と、2 つの項目の更新の一致。(g) ロジスティック Rasch（非中心化した共通の傾き、DESIGN §43.11）: 素朴な掃引、各群移動、周辺化した更新、すべてを合わせたものの同時分布の検定（Geweke, 2004）で、$a$、$d_1$、$z_1$、$\theta_1=az_1$ が事前分布と MCSE の 4 倍以内、尺度の移動に 2PL のヤコビアン（$N-1$ でなく $N-J$）を使うと検出（MCSE の 8 倍超）。両方の項目の更新で $\tau$ と $\mathbf d$ を回収。生成した傾きが 1 のとき、切片はロジスティック 2PL と事後 SD の 1.5 倍以内（平均 0.6）、$\tau$ は 2PL の傾きの平均と 0.1 以内。同じモデルと事前分布の NumPyro 0.22 の NUTS と事後分布を比較（合う R のパッケージはない: MCMCpack と sirt はプロビットの IRT モデルしか抽出せず、`MCMCpack::MCMChlogit` は分散に逆ウィシャートの事前分布を置く。500 人、8 項目、$\tau=1.3$、欠測 5%。NUTS 4 × 25,000 抽出、発散なし、ギブス 4 × 5,000 抽出）: $\tau$ とすべての $d_j$ の平均と SD が差の MCSE の 4 倍以内（最大 2.0）、すべての受検者が 4.5 倍以内（最大 3.2）、受検者の $z$ の二乗平均が (0.75, 1.3)（1.05）。(h) 多群（DESIGN §43.13。プロビットとロジスティックの 2PL、基準群は $N(0,1)$）: 3 群で、素朴な掃引、各移動、周辺化した更新、ASIS、すべてを合わせたもの（ロジスティックはすべてを合わせたもの）の同時分布の検定（Geweke, 2004）で、$a_1$、$d_1$、基準群と焦点群の $\theta$、$\mu_2$、$\sigma_2$ が事前分布と MCSE の 4 倍以内。焦点群の平均を動かさない位置の移動と、1 群の形（オフセット $-(G-1)$）の尺度の移動をどちらも検出（MCSE の 8 倍超）。1 群の実行は 1 群のカーネルと抽出ごとに一致。両方のリンクで焦点群の平均と SD を回収。同じモデルと事前分布の NumPyro 0.22 の NUTS と事後分布を比較（合う R のパッケージはない: `MCMCirt1d` は $N(0,1)$ の母集団が 1 つ、`MCMCirtHier1d` は共通の分散。300/200/200 人、8 項目、欠測 5%。NUTS 4 × 25,000 抽出、発散なし、ギブス 4 × 5,000 抽出）: すべての $a_j$、$d_j$、$\mu_g$、$\sigma_g$ の平均と SD が差の MCSE の 4 倍以内（最大 1.8）、すべての受検者が 4.5 倍以内（最大 3.9）、受検者の $z$ の二乗平均が (0.75, 1.3)（1.01）。(i) ロジスティック 2PL の事後分布を同じモデルと事前分布の NumPyro 0.22 の NUTS と比較（500 人、8 項目、傾き 0.8〜2.5、欠測 5%。NUTS 4 × 25,000 抽出、発散なし、ギブス 4 × 5,000 抽出）: すべての $a_j$ と $d_j$ の平均と SD が差の MCSE の 4 倍以内（最大 2.4）、すべての受検者が 4.5 倍以内（最大 3.5）、受検者の $z$ の二乗平均が (0.75, 1.3)（1.09）。(j) プロビットの段階反応モデル（DESIGN §43.14。2、3、4 カテゴリの項目で、閾値は順序つきの事前分布から並べ替えで抽出）: 素朴な掃引（Albert & Chib, 1993）、各移動、周辺化した更新、すべてを合わせたもの、3 群の同時分布の検定（Geweke, 2004）で、$a$、2 値の項目の $d$、4 カテゴリの項目の 3 つの閾値（正規の順序統計量の厳密なモーメント）、1 つの $\theta$ が事前分布と MCSE の 4 倍以内。メトロポリスの比から提案密度を落とした周辺化した更新と、最初の閾値だけを動かす位置の移動をどちらも検出（MCSE の 8 倍超）。両方の項目の更新で回収（2〜5 カテゴリの項目、欠測 5%）。2 値の項目では事後平均と事後 SD がプロビット 2PL のサンプラーと差の MCSE の 4 倍以内で一致。空のカテゴリと欠測でも動く。同じモデルと事前分布の NumPyro 0.22 の NUTS と事後分布を比較（合う R のパッケージはない: `MCMCpack::MCMCordfactanal` は切断点が平坦で最初を 0 に固定。500 人、2〜5 カテゴリの 8 項目、欠測 5%。NUTS 4 × 25,000 抽出、発散なし、ギブス 4 × 5,000 抽出）: すべての $a_j$ と閾値の平均と SD が差の MCSE の 4 倍以内（最大 2.2）、5 人ごとの受検者が 4.5 倍以内（最大 3.0）、その受検者の $z$ の二乗平均が (0.6, 1.5)（平均 1.16、SD 0.96）。(k) 3PL、プロビットとロジスティック（DESIGN §43.15。当て推量の潜在指示変数。Béguin & Glas, 2001; Sahu, 2002。$g_j$ は Beta(2, 5) の事前分布から抽出）: 素朴な掃引、各移動、周辺化した更新、ASIS、$(a_j,d_j,\mathrm{logit}\,g_j)$ の同時の更新、すべてを合わせたもの、ロジスティックの掃引（素朴なものとすべてを合わせたもの）、3 群ですべてを合わせたものの同時分布の検定（Geweke, 2004）で、$a_1$、$d_1$、$g_1$、$g_3$、1 つの $\theta$ が事前分布と MCSE の 4 倍以内。分母から $1-g_j$ を落とした指示変数の抽出と、ロジットのヤコビアンを落とした同時の更新をどちらも検出（MCSE の 8 倍超。52 と 45）。両方のリンクで $a_j$、$d_j$、$g_j$ を回収（1,500 人、10 項目、$g_j$ は 0.1〜0.3、欠測 5%）。$g_j$ に Beta(1, $10^6$) の事前分布を置くと、$a_j$ と $d_j$ の事後平均と事後 SD がプロビット 2PL のサンプラーと差の MCSE の 4 倍以内で一致。2 値、段階反応、Rasch、多群の実行は 3PL の前のカーネルとビット単位で一致。1 因子の 3PL の周辺化した受験者の更新（DESIGN §43.22、#263。$\theta_i$ を引き直すときに当て推量の指示変数を積分消去）: この更新だけ、すべての移動と合わせて、ロジスティック、3 群のそれぞれで同時分布の検定が事前分布と MCSE の 4 倍以内で一致。提案密度を落とした更新は検出（> 8 MCSE）。#263 の設計（3,000 人、12 項目、$g_j=0.2$）で、最小の bulk ESS がこの更新なしの 3 倍以上（slow テスト）、$a$ と $d$ の事後平均がこの更新なしのサンプラーと合成 MCSE の 4 倍以内で一致し、真値が 99% 区間に入る。ロジスティックの 3PL の事後分布を同じモデルと事前分布の NumPyro 0.22 の NUTS と比較（合う R のパッケージはない: MCMCpack に 3PL はなく、sirt の `mcmc.3pno.testlet` は独自の事前分布でプロビットの 3PL を抽出する。600 人、10 項目、$g_j$ は 0.1〜0.3、欠測 5%、Beta(5, 17) の事前分布。NUTS 4 × 25,000 抽出、発散なし、同時の更新つきのギブス 4 × 5,000 抽出）: すべての $a_j$、$d_j$、$g_j$ の平均と SD が差の MCSE の 4 倍以内（最大 2.4）、5 人ごとの受検者が 4.5 倍以内（最大 3.1）、その受検者の $z$ の二乗平均が (0.6, 1.5)（平均 1.08、SD 1.05）。(l) 多因子（DESIGN §43.16）: 1 因子では掃引が 1 因子の掃引と抽出ごとに一致し（相対 $10^{-9}$。すべての移動の組、両方のリンク、多群と段階反応の項目）、`factors={"F": すべての項目}` の公開関数がそれなしと一致する。偏相関の変換の閉じた形のヤコビアンが自動微分と一致する（$K=2,3,4$）。2 因子（各 2 項目と交差負荷の項目 1 つ）で $\boldsymbol\Phi$ を C-vine 法で LKJ 事前分布から抽出した同時分布の検定（Geweke, 2004）: 素朴な掃引、各移動、周辺化した更新、すべてを合わせたもの、ロジスティックのリンク（素朴とすべて）、段階反応の項目（素朴とすべて）、3 群の直交因子（周辺化と拡大データ）、LKJ(0.5) での尺度の移動。相関の更新だけを $K=3$（LKJ(1)）と $K=4$（LKJ(2)）で。傾き、切片または閾値、$\theta$ の両座標、相関、焦点群のパラメータが MCSE の 4 倍以内。ヤコビアンを落とした相関の更新（MCSE の 33.8 倍）と相関を無視した尺度の移動（1 因子の移動。$\theta_{i1}^2$ の平均で MCSE の 11.2 倍、LKJ(0.5)、160,000 掃引）を検出する。両方の項目の更新、ロジスティックのリンク、段階反応の項目で負荷、切片、相関を回収する。同じモデルと事前分布の NumPyro 0.22 の NUTS との事後分布（この事前分布に合う R のパッケージはない: `MCMCpack::MCMCirtKd` は独立な因子。500 人、10 項目（因子ごとに 4 つと交差負荷 2 つ）、$\rho=0.5$、欠測 5%。NUTS 4 × 25,000 抽出、発散なし、最大の $\hat R$ 1.0002、ギブス 4 × 5,000 抽出と比べる）: すべての自由な傾き、切片、相関の平均と SD が差の MCSE の 4 倍以内（最大 2.2）、5 人おきの受検者の両座標が 4.5 倍以内（最大 3.5）、その受検者の $z$ の 2 乗平均が (0.6, 1.5) に入る（平均 0.88、SD 1.13）。(m) 探索的モデル（DESIGN §43.17）: 確認的なパターン、1 因子、段階反応、多群、3PL、Rasch の抽出が develop とビット単位で変わらない（公開関数の 35 の構成）。$K=2$、5 項目、$\mathbf a_j\sim N(\mathbf 0,\mathbf I)$ で回転不変な統計量（$\lVert\mathbf a_1\rVert^2$、$\mathbf a_1^\top\mathbf a_2$、$\mathbf a_1^\top\boldsymbol\theta_1$、$\lVert\boldsymbol\theta_1\rVert^2$、切片または閾値、$\lVert\boldsymbol\theta_i\rVert^2$ の平均）による同時分布の検定（Geweke, 2004）: 素朴な掃引、各移動、周辺化した更新、すべてを合わせたもの、ロジスティックのリンク（素朴とすべて）、段階反応の項目（素朴とすべて）が MCSE の 4 倍以内（最大 2.1）。探索的な事前分布の下での確認的な切断した傾きの更新を検出する（$\mathbf a_1^\top\mathbf a_2$ で MCSE の 63.9 倍）。回転と揃えが既知の回転、符号の反転、置換を元に戻す（oblimin、varimax、geomin、none。どの抽出も $10^{-6}$ で同じ行列、符号つき置換 1 つを除いて `rotate()` と一致、$\eta_{ij}$ は $10^{-10}$ で不変）。回転を除いた回収: 両方の項目の更新、ロジスティックのリンク（geomin）、段階反応の項目（varimax）でプロクラステスの後のタッカーの一致係数が 0.95 を超える（プロビット、周辺化で 0.996 と 0.997）。oblimin の負荷の事後平均が BA-EM の `loadings(rotation="oblimin")` から 0.06 以内（最大 0.027。$\phi$ は 0.328 と 0.335。ロジスティック 2PL、1,000 人）。同じモデルと事前分布の NumPyro 0.22 の NUTS との事後分布（500 人、8 項目（交差負荷 2 つ）、相関のある因子で生成、欠測 5%。NUTS 4 × 25,000 抽出を 5 おきに間引き、発散なし、最大の $\hat R$ 1.0006、ギブス 4 × 5,000 抽出、oblimin と比べる）: 共通性、切片、$\boldsymbol\Lambda\boldsymbol\Lambda^\top$ の非対角要素の平均と SD が差の MCSE の 4 倍以内（最大 3.7）、5 人おきの受検者の $\lVert\boldsymbol\theta_i\rVert^2$ が 4.5 倍以内（最大 3.1）、その受検者の $z$ の 2 乗平均が (0.6, 1.5) に入る（平均 1.07、SD 0.96）。8 つの共通性の $z$ の 2 乗平均はコミットしたギブスの鍵で 2.5、別の 2 つの鍵で 0.20 と 1.34 で、符号も変わるので、相関した少数の $z$ のばらつきであり偏りではない。(n) 多因子と 3PL の当て推量（DESIGN §43.18。(l) の 2 因子のパターン、$g_j$ は Beta(2, 5) 事前分布から）: 当て推量の指示変数を与えた掃引、各移動、周辺化した更新、傾きをマスクした $(\mathbf a_j,d_j,\mathrm{logit}\,g_j)$ の同時の更新、すべてを合わせたものの同時分布の検定（Geweke, 2004）。プロビットとロジット、相関のある因子（LKJ(1)）と直交因子、3 群の直交因子（14 通り）: 交差負荷を含む傾き、切片、2 つの当て推量、$\theta$ の両座標、相関、焦点群のパラメータが MCSE の 4 倍以内（最大 3.1）。1 つ目の因子の線形予測子だけで抽出した指示変数（MCSE の 38.5 倍）と、1 つ目の傾きの符号だけを検査する同時の更新（MCSE の 23.9 倍）を検出する。1 因子では掃引が 1 因子の 3PL の掃引と抽出ごとに一致し（60 掃引で相対差の最大 $1.3\times10^{-11}$。両方のリンク、`guessing_step` の両方の値、両方の項目の更新、多群）、`factors={"F": すべての項目}` の公開関数がそれなしと一致する。既存のすべての設定（2 値、段階反応、Rasch、多群、HMC、1 因子の 3PL、当て推量なしの多因子。76 通り）は、この変更の前のカーネルとビット単位で一致する。両方のリンクで負荷、切片、$g_j$、相関を回収する（2,000 人、10 項目、$g_j$ は 0.1 から 0.3、欠測 5%）。同じモデルと事前分布の NumPyro 0.22 の NUTS とのロジスティックの 2 因子 3PL の事後分布（この事前分布に合う R のパッケージはない。600 人、10 項目（因子ごとに 4 つと交差負荷 2 つ）、$\rho=0.5$、$g_j$ は 0.1 から 0.3、欠測 5%、Beta(5, 17) 事前分布。NUTS 4 × 25,000 抽出、発散なし、最大の $\hat R$ 1.0003、同時の更新を使うギブス 4 × 5,000 抽出と比べる）: すべての自由な傾き、切片、$g_j$、相関の平均と SD が差の MCSE の 4 倍以内（最大 2.4）、5 人おきの受検者の両座標が 4.5 倍以内（最大 2.9）、その受検者の $z$ の 2 乗平均が (0.6, 1.5) に入る（平均 0.92、SD 1.02）。混合（ギブス 20,000 抽出のバルク ESS の最小から最大と、最大の $\hat R$）: $g_j$ は 2,393 から 4,322、$\hat R$ 1.0020。相関は 1,057、$\hat R$ 1.0025（NUTS は 100,000 抽出で $g_j$ 31,611 から 48,670、相関 17,428）。(o) 相関のある因子の多群（DESIGN §43.19。焦点群ごとに平均、SD、LKJ の相関行列を持ち、基準群も自分の相関行列を持つ）: 1 群では新しいカーネルの経路が (l) の相関のあるサンプラーと抽出ごとに一致し（相対 $10^{-9}$。素朴、すべての移動、ロジスティック、段階反応）、既存の設定は変更前のコードとビット単位で一致する。2 因子と 3 群（8/4/4 人）で、すべての $\boldsymbol\Phi_g$ を LKJ 事前分布から抽出した同時分布の検定（Geweke, 2004）: 素朴な掃引、各移動、周辺化した更新、すべてを合わせたもの、ロジスティックのリンク（素朴とすべて）、段階反応の項目、LKJ(0.5) での尺度の移動。2 つの傾き、基準群と焦点群の $\theta$、焦点群の平均と SD、基準群と焦点群の相関、切片、基準群の受検者の $\theta_{i1}^2$ の平均が MCSE の 4 倍以内（素朴な掃引で最大 1.5）。相関を無視した SD の更新（焦点群の SD で MCSE の 17.2 倍、LKJ(0.5)、80,000 掃引）と 1 群の形の尺度の移動（焦点群の平均の分散で 26.0 倍）を検出する。焦点群の平均、SD、各群の相関を回収する（1,700 人）。同じモデルと事前分布の NumPyro 0.22 の NUTS との事後分布（300/150/150 人、10 項目、相関 0.4/0.7/0.0、欠測 5%。NUTS 4 × 25,000 抽出、発散なし、最大の $\hat R$ 1.0003、ギブス 4 × 5,000 抽出と比べる）: すべての自由な傾き、切片、焦点群の平均と SD、各群の相関の平均と SD が差の MCSE の 4 倍以内（最大 2.8）、5 人おきの受検者の両座標が 4.5 倍以内（最大 2.9）、その受検者の $z$ の 2 乗平均が (0.6, 1.5) に入る（平均 1.09、SD 1.02）。(p) Rasch の多群（DESIGN §43.21。ロジスティック、共通の傾き、群の平均と SD は $z$ の尺度に置いてそこに事前分布を置き、$\theta$ の尺度で返す）: 3 群で、素朴な掃引、各移動、周辺化した更新、すべてを合わせたものの同時分布の検定（Geweke, 2004）で、$\tau$、$d_1$、基準群と焦点群の $z$、$m_2$、$s_2$ が事前分布と MCSE の 4 倍以内（最大 1.9）。$m_g$ を動かさない位置の移動と、1 群の形（オフセット $-(G-1)$）の尺度の移動をどちらも検出（MCSE の 26 倍と 69 倍）。1 群の実行は 1 群の Rasch のカーネルと抽出ごとに一致し、既存の設定はすべて変更前のカーネルとビット単位で一致。両方の項目の更新で $\tau$、$\mu_g$、$\sigma_g$ を回収。同じモデルと事前分布の NumPyro 0.22 の NUTS と事後分布を比較（250/150/100 人、8 項目、$\tau=1.3$、欠測 5%。NUTS 4 × 20,000 抽出を 2 で間引き、発散なし、最大の $\hat R$ 1.0004、ギブス 4 × 5,000 抽出）: $\tau$、すべての $d_j$、$\mu_g$、$\sigma_g$ の平均と SD が差の MCSE の 4 倍以内（最大 2.5）、すべての受検者が 4.5 倍以内（最大 3.6）、受検者の $z$ の二乗平均が (0.75, 1.3)（平均 1.12、SD 1.06） (q) 3PL の受検者・項目の同時 HMC（`guessing_step="hmc"`、DESIGN §43.23。当て推量の指示変数を積分で消した $(\boldsymbol\theta,\log\mathbf a,\mathbf d,\mathrm{logit}\,\mathbf g)$ の静的な HMC の遷移 1 回、そのあと位置と尺度の移動）: ステップ幅とブロック対角の計量を固定した掃引の同時分布の検定（Geweke, 2004。10 人、3 項目、$g_j$ は Beta(2, 5) の事前分布から、40,000 反復）を両方のリンクで移動ありとなしで行い、最大の $|z|$ は 1.9。$u_j=\log a_j$ の対数ヤコビアンを落とすと失敗し（$z=-425$、$a_1$ の平均）、$\lambda_j=\mathrm{logit}\,g_j$ のものを落としても失敗する（$z=-75$、$g_3$ の平均）。目標は項目 15 の同時の更新の目標に受検者の $N(0,1)$ 事前分布と $\log a_j$ のヤコビアンを加えたものに $10^{-12}$ で一致し、小さなステップでエネルギーが保存され、棄却した遷移は状態をビット単位で保つ。両方のリンクでの回収（1,500 人、10 項目、欠測 5%）。V95k の NUTS の参照値と比べる（1,000 回の準備のあと 4 × 2,500 抽出）: すべての $a_j$、$d_j$、$g_j$ の平均と SD が差の MCSE の 4 倍以内（平均で最大 2.1、SD で最大 3.1）、5 人おきの受検者が 4.5 倍以内（最大 3.4）、その受検者の $z$ の 2 乗平均は平均 1.19、SD 0.61。項目パラメータのバルク ESS は 10,000 抽出で 3,569 から 7,459（NUTS は 100,000 抽出で 28,211 から 62,163）、最大の $\hat R$ 1.0012。 | `MCMCpack::MCMCirt1d`（`validation/r/v95a_mcmcirt1d_reference.R`）、R の `posterior`（`v95b_posterior_diagnostics_reference.R`）、BayesLogit（`v95d_polya_gamma_reference.R`）、NumPyro の NUTS（`validation/numpyro/v95_nuts_references.py`、`v95h_groups_reference.py`、`v95j_graded_reference.py`、`v95k_3pl_reference.py`、`v95l_factors_reference.py`、`v95m_exploratory_reference.py`、`v95n_factors_3pl_reference.py`、`v95o_factors_groups_reference.py`、`v95p_rasch_groups_reference.py`）。`tests/test_experimental_gibbs.py`、`tests/test_experimental_gibbs_hmc.py`、`tests/test_experimental_gibbs_rasch.py`、`tests/test_experimental_gibbs_groups.py`、`tests/test_experimental_gibbs_graded.py`、`tests/test_experimental_gibbs_3pl.py`、`tests/test_experimental_gibbs_factors.py`、`tests/test_experimental_gibbs_exploratory.py`、`tests/test_experimental_gibbs_factors_3pl.py`、`tests/test_experimental_gibbs_factors_groups.py`、`tests/test_experimental_gibbs_rasch_groups.py`、`tests/test_experimental_gibbs_joint_hmc.py`、`tests/test_experimental_gibbs_reference.py` | §43 |
| V96 | 因子コピュラ、段階 3（DESIGN §40.8、結果は §40.9、#216）: $t_\nu$ リンク（$\nu=1,3,5,9$、1 因子、$K=4$ と $K=2$）と 2 因子（2 変量正規・$t_3$・Frank・Gumbel・生存 Gumbel。$K=4$、正規と Gumbel は $K=2$ も）の 13 ケース、$N=800$、6 項目。閾値を標本比率に固定し、FactorCopula の推定値から始めて、対数尤度は下に $10^{-6}$・上に $10^{-5}$ 以内（生存 Gumbel は $2\times10^{-3}$）、$\delta$ は $10^{-3}$ 以内（生存 Gumbel は $2\times10^{-2}$）。単体テスト: $t$ の条件付き分布を SciPy の式とコピュラ密度に、$z=0$ での導関数が有限、2 因子の正規リンクを順序プロビットに、周辺。`tests/test_factor_copula.py`、`tests/reference/factorcopula/v96_factor_copula_two_factors.json` | FactorCopula 0.9.3 の `mle1factor(copF1 = "bvt<nu>")` と `mle2factor(copF1 =, copF2 =)`、`gl` は flexpyirt の既定の格子（1 因子 61 点、2 因子 31 点）。R 4.5.2 | 実測 |
| V97 | MALA とミニバッチによる確率的最適化（DESIGN §46）。mirt に MALA もミニバッチもないので、アルゴリズムではなく推定値を照合する。(a) MALA のカーネル: 1 歩が、提案と、scipy の正規密度で書いた受理比に一致する（GRM、欠測あり）。ステップ幅が 0 に近ければ必ず受理する。パラメタを BA-EM の推定値に固定すると、受検者ごとの 20,000 歩の平均と SD が直積格子上の EAP とその SE に一致する（300 人。2 因子 2PL: 平均の差は最大 0.021、SD は 3.1% 以内、調整後の $h=0.36$ で受理率 0.57。同じ抽出数の §42 のランダムウォークは 0.043 と 5.6%。許容誤差 0.05 と 7%。GRM でも）。(b) V74a の 2 因子の確認的 2PL（$N=2000$）で `MHRM(sampler="mala")` を BA-EM と比べる: シード 0〜2 で差は最大 0.022、0.036、0.033（RMS 0.009〜0.015）、Louis の SE は Oakes の 1.4〜3.0% 以内（V74a の許容誤差 0.06 と 4%）。(c) `SOMALA()` と `SOMALA(batch_size=500)` を BA-EM と比べる。V74a の 2PL、シード 0〜2: 全受検者で 0.024、0.056、0.046（RMS で SE の 0.09〜0.17 倍）、SE は 1.8〜4.8% 以内、250〜300 エポック。バッチ 500 で 0.018、0.032、0.054（SE の 0.07〜0.14 倍）、SE は 1.8〜4.8% 以内、250〜700 エポック。バッチ 250 で 0.017、0.019、0.039。2 因子の確認的 GRM（$K=4$、交差負荷あり、$N=2000$）、シード 0〜1: 0.025（RMS で SE の 0.12 倍）、SE は 2.2% 以内。バッチ 500 で 0.044、0.034、SE は 4.4% 以内。許容誤差: 0.06（GRM は 0.07）、RMS で SE の 0.3 倍、SE 7%、対数尤度 0.5。すべて収束し、ステップの半減は起きない。(d) V78a の 6 因子の独立クラスター 2PL を 1 次元の個別の推定と比べる。バッチ 500、シード 2〜3: 最大で SE の 0.25 倍と 0.53 倍（RMS 0.10、0.15）、SE の比 0.89〜1.09（中央値は 0.3% 以内）。全受検者では SE の 0.36 倍と 0.61 倍（V74b の上限: SE の 1 倍、RMS 0.3 倍、SE の比の中央値 3%）。(e) mirt: V74c の確認的 GRM を mirt EM と比べる。バッチ 500、シード 4〜5: 差は最大 0.035、Louis の SE は mirt の Oakes の SE の 2.7% 以内（全受検者: 0.030、0.021。V74c の許容誤差 0.06 と 6%）。V78c の 6 因子の探索的 2PL を mirt の MH-RM と比べる。シード 3: 切片 0.041、共通性 0.039、oblimin 負荷量 0.049 以内（V78c の許容誤差）。同じケースでの `MHRM(sampler="mala")`（テストには入れていない）: V78a は SE の 0.59 倍と 0.24 倍、V74c は 0.030 と 0.028、V78c は 0.039、0.037、0.053。(f) 単体テスト: バッチの勾配が受検者ごとのスコアの平均に、曲率が完全データ情報量の対角に一致する。1 エポックが手で組んだ更新の列に一致する。実行可能でないステップを半分にする。同じキーなら同じ推定。JSON の往復（スキーマ 19）とスキーマ 18 の `MHRM` のファイル。設定の誤りの検出。(h) 対数尤度の設定（DESIGN §46.13）: `loglik=None` では結果は NaN で、推定値は同じ、求積は使え、JSON を往復でき、`compare_fits()` は拒否する。重点サンプリングの推定量を、BA-EM の推定値で直積格子上の対数尤度と比べる（2 因子の 2PL と GRM、$N=2000$、1000 点、8 シード）: 差は $-0.55$〜$+0.07$ と $-0.55$〜$-0.01$、報告される標準誤差は 0.37 と 0.32、有効標本サイズの最小値 545〜801（許容誤差: どの差も標準誤差の 4 倍以内、平均は平均の標準誤差の 3 倍以内、標準誤差は 0.5 未満）。`SOMALA(loglik="importance")` と `MHRM(loglik="importance")` は同じ推定値での求積の値から 1.5 以内。(i) 自由な相関行列をコレスキー因子の行に沿って更新する処理（DESIGN §46.6）: ステップの大きさによらず相関行列になる（3 因子、ステップは 3 まで）。1 次では単純なステップに一致する（誤差はステップの 2 乗）。書き下した式に一致する。固定された相関のある群では単純なステップのまま。(c)〜(e) の数値は、2026-12-14 に既定を変える前（判定 3 回連続、平均 100 エポック、バーンイン後はステップ幅を固定、相関は半減のみ）に測ったもの。新しい既定（判定 10 回連続、平均 500 エポック、バーンイン後もステップ幅を調整、コレスキー行の更新。2026-12-22 からは (n) の相対的な停止規則）でもテストは同じ許容誤差で通るが、数値は測り直していない。(j) `batch_sampling`（DESIGN §46.5）: `"permutation"` のバッチは置換の分割、`"independent"` のバッチは $N$ 人から $n$ 人の非復元抽出で、どの受検者も頻度 $n/N$（2000 バッチで 0.03 以内）。2 因子 2PL の推定（$N=2000$、$n=250$、同じ鍵）で 2 つの差は、推定値で最大 0.015、対数尤度で 0.04（許容誤差 0.1 と 1.0）。速さはまだ測っていない（DESIGN §46.9 (g)）。(k) 受検者をかたまりに分けた完全データの微分が、1 回の計算と一致する（DESIGN §46.5。203 人を 41 人ずつ、2 群、欠測あり。相対 $10^{-12}$。`tests/test_mhrm.py`）。数値はすべて 2026-12-14 (l) 前処理が潜在分布のブロック全体を持つ（DESIGN §46.4、#313）: `curvature` はマスクした `complete_derivatives` に一致し、ステップはそれで解き、正定値でないブロックでは対角に戻る。相関がすべて 0.6 の 8 因子（各 6 項目の 2PL、$N=2000$、300 エポック）で、相関の平均が 0.6 から 0.04 以内、すべて 0.48 より大きい（実測 0.581、0.520〜0.659。対角だけでは 0.489、0.426〜0.570）。 (m) 線形因子モデルからの初期値（DESIGN §46.7、#323）: 厳密な相関行列から、EM が負荷量と因子間相関を 0.02 以内で復元する（複数の因子に載る項目、一般因子、0.4 に固定した相関）。抽出値は標準化され、逆転項目と複数の因子に載る項目があっても特性に従い（相関 0.6 超）、特性間の相関との差は 0.08 以内。1 人に欠測があっても、ほかの受検者の値の変化は 0.02 未満。確認的モデルで表が渡されていないときに使う。8 因子（$N=500$）で、初期値は抽出値を所与とした完全データ対数尤度の停留点に近く（次のスケールしたステップが $10^{-2}$ 未満）、相関は抽出値の相関に $10^{-8}$ で一致する。抽出値のモーメントから置いた潜在分布のパラメータは抽出値の相関に $10^{-12}$ で一致し、その勾配は $10^{-10}$ 未満。30 因子（相関 435 個、$N=400$、因子は 1 つの共通因子を通して相関する）でも、初期値の相関は抽出値の相関に $10^{-8}$ で一致する（和得点では、ニュートンの歩みだけだと、このデータで 0.55、著者のデータで最大 0.33 ずれていた。共通因子が 4 つのデータや 20 因子では歩みだけでも届いたので、それらのデータでは不具合を検出できない）。 (n) 停止規則（DESIGN §46.7、#322）: 完全データの標準誤差が $\sqrt{[\mathbf C^{-1}]_{kk}/N}$ と一致し（相対 $10^{-10}$）、潜在分布のブロックが正定値でなければ下限つきの対角に切り替わる。動きは前半と後半の平均を比べる。推定は最初に満たした判定で止まり、平均するエポックだけを見て、`n_average` エポックより前には止まらない。2 因子、$N=200$ で、相対的な規則は最初の判定（バーンインを含めて 550 エポック）で止まり、絶対値の規則は 650 エポックまでに止まらない。スキーマ 19 のファイルは `stopping="absolute"` と読む。測定のみでテストにはないもの（2026-12-22、`validation/simulation/somala_stopping/`）: 相対的な規則が止めたときの誤差は、2 因子と 8 因子（$N$ = 200〜10,000）で完全データの SE の 0.05〜0.25（RMS）、著者の IPIP-NEO-300 のデータ（30 因子、30,000 人。SOMALA を使わずに求めた周辺尤度の最大点に対して）で、ライブラリの初期値から 1.7、線形モデルの初期値から 1.1（DESIGN §46.7 の表）。(g) SOMALA の推定結果の `bootstrap()` と `profile_ci()`（DESIGN §46.15）: 反復は、その行とキーで推定値から始めた `fit_somala` に等しく、キーで再現する。2 群の推定結果（SOMALA と MH-RM）で、群の大きさ・受検者・欠測が保たれる。`profile_ci()` は同じ求積上の BA-EM の推定結果のものと $10^{-6}$ 以内で一致（相関を含む 3 パラメタ）。`validation/simulation/somala_bootstrap.py`（2 因子、$N=1000$、200 反復ですべて収束。各反復を BA-EM でも推定。全受検者 / `batch_size=200`）: 反復の差は最大でブートストラップ SE の 0.12 / 0.13 倍（RMS）、ブートストラップ SE は BA-EM の 0.984〜1.008 / 0.974〜1.004 倍、BA-EM の推定値に対する傾きは 0.980〜1.006 / 0.967〜1.002。8 因子（16 反復。同じ行をデータから始めた長い SOMALA の推定と比較）: パラメタの種類ごとに、ブートストラップ SE は長い推定の 0.97〜0.99 倍、傾きは 0.95〜0.98。 | 直積格子上の flexpyirt の BA-EM（V65、V74 で照合済み）、V78a の厳密な分解、V74c と V78c の mirt の参照値（`tests/reference/v74_mhrm.json`、`v78_mhrm.json`）。`tests/test_somala.py` | §46 |
| V98 | ロバストな Haebara リンキング、`link(..., loss=)`（DESIGN §47）。`tests/test_robust_linking.py`（照合は slow の印つきで、夜間に走る）。(a) `loss="power", power=2` と、`huber_scale` を大きくした `loss="pseudo_huber"` は、二乗損失の定数を返す（$10^{-8}$ まで）。固定した定数での基準の値は R の参照値に相対 $10^{-12}$ まで等しい。(b) R で作る参照値: 基準を式から書き、`optim` と `nlminb` で最小化する（2PL 20 個中 3 個・3PL 15 個中 2 個・段階反応 12 個中 2 個がドリフトした共通項目。$p\in\{1,0.5\}$、$\varepsilon\in\{10^{-3},10^{-4}\}$、$\delta\in\{0.05,0.1\}$。`symmetric` あり・なし）。定数が $10^{-8}$、最小化した基準の値が相対 $10^{-10}$ まで。結果: 42 個のリンクで $4\times10^{-11}$ と $6\times10^{-15}$。(c) ソース側のフォームに重み $10^4$ を掛けた `sirt::linking.haebara`（`dist="Lp"`）。同時推定が対のリンクに近づく（$A=1/\sigma$、$B=-\mu/\sigma$）。定数が $10^{-4}$ まで（sirt 4.2.133 で $6\times10^{-6}$〜$3\times10^{-5}$）。(d) ヤコビアンを中心差分と（相対 $10^{-6}$）、`vcov` を項目パラメータのドローで計算し直したリンクと比べる（$\varepsilon\ge10^{-3}$、$\delta\ge0.03$ で相対 6%。格子は DESIGN §47.6）。(e) 共通項目の 20% がドリフトするときの回復: $p=1$、$\varepsilon=10^{-3}$ の RMSE が二乗の 0.6 倍未満。`screen_common_items()` のあとの二乗のリンクとの比較: `validation/simulation/robust_linking/drift.py`（共通項目の 0〜40% が両方向または一方向にドリフト。パラメータに雑音を入れたものと、推定したフォーム）。テストは公開関数を一方向 30% の条件で 5 反復走らせ、displacement のスクリーニングがロバストな損失より、ロバストな損失が二乗よりよく、robust z のスクリーニングが $\delta=0.03$ より悪いことを求める（表は DESIGN §47.8）。(f) 複数因子（`tests/test_robust_linking_multidim.py`）。参照実装はない: 基準を NumPy で計算し直した値と（相対 $10^{-12}$。$D=2,3$、すべての変換）、最小を SciPy の Nelder–Mead と（$10^{-5}$）、$D=1$ を (b) のリンクと、単純構造を因子ごとのリンクと、ヤコビアンを中心差分と比べる。(g) `screen_common_items(loss=)`: 各段階が同じ損失の `link()` に等しく、ずれを計算し直した値と一致する（`tests/test_screening.py`）。シミュレーションは DESIGN §47.8。(h) `item_weights=`（`tests/test_item_weights.py`）: (b) のフォームの全共通項目に重みを付け、二乗・べき乗・pseudo-Huber の損失、両方向で、定数が $10^{-8}$、基準の値が相対 $10^{-10}$ まで。ソース側の重みを $10^4/\omega_j$ とした sirt と $10^{-4}$ まで。`vcov` と、NumPy で書いた基準の中心差分（相対 $10^{-5}$）。重み 0 は項目を除くことと同じ（2 因子でも）。(f) の検査（基準、最小点、ヤコビアン。$D=2$、基準は $D=3$ も）を、全項目に重みを付けて繰り返す。 | R で書いた基準の `optim` + `nlminb`（`validation/r/v98_robust_haebara_reference.R`）。重みの列をつけた `sirt::linking.haebara(dist="Lp", pow=, eps=)`。(h) は `validation/r/v98h_item_weights_reference.R` | §47 |
| V99 | 精度加重リンキング（DESIGN §48、#315）。(a) van der Linden & Barrett (2016) の数値例。表 1 から表 3 の $\hat u_j$・$\hat v_j$ を 4.9e-4 以内で再現する（許容 6e-4、表 1 の丸め）。表 2 からデルタ法で求めた $\hat\sigma_{u_j}$ は 3.0% 以内、$\hat\sigma_{v_j}$ は 10.6% 以内（許容 3.5% と 12%。表 2 は小数 3 桁なので、0.001 と印刷された分散は [0.0005, 0.0015) のどこにでもありうる）。表 3 から表 4 の精度加重の行（1.226、0.026、−0.684、0.023）を 1e-3 以内で再現する。ブロック対角の共分散ではデルタ法が式 62 と 1e-12 で一致する。(b) `validation/r/v99_pw_linking_reference.R` が、V20a（2PL）・V20d（3PL）・V20b（GRM、$K=4$）・V20c（GPCM、$K=4$）・V20f（2PL 5 項目 + GPCM 3 項目のアンカー）の mirt の推定値と Oakes の共分散ブロックを使い、勾配を手で導いて base R で同じ計算をする。多値のケースでは、GRM の境界・GPCM のステップごとに $\hat v_{jk}$ を作り、項目内の重み $\hat\Sigma_j^{-1}\mathbf 1$ を `solve()` で求める（§48 の 8）。同じ入力では、項目の定数、項目の SE、重み、$(A,B)$ の共分散が 7e-15 以内で一致する（許容 1e-10、相対）。両フォームを flexpyirt で推定して通すと、5 ケースすべてで $(A,B)$ は 6.9e-10、項目の定数は 7.6e-10、SE は相対 7.4e-10 以内（許容 1e-7、1e-7、1e-6）。$A$ の SE は、共分散をすべて使うと V20a で 0.0432（式 62 では 0.0343）、V20d で 0.0663（0.0660）、V20b で 0.0393（0.0309）、V20c で 0.0401（0.0308）、V20f で 0.0422（0.0341）。$B$ は 0.5129（V20b）、0.4806（V20c）、0.5376（V20f）で、項目内の重みに負のものはない。(c) 単体テスト: 固定した項目での厳密な復元（2PL、および 2PL + GRM + GPCM のアンカー）、2PL + GRM + GPCM の模擬フォームと、項目ごとの GLS の重みを使う NumPy のデルタ法との一致、2 値の部分集合での論文の推定量、項目内の負の重みと特異なブロック、分散 0 の規則、1 つの多母集団推定を両側に渡す場合（共有アンカーで $(1,0)$、共分散 0）、NumPy で書いたデルタ法との一致、`inverse()`・`link_chain()`・`irt_equate(se=True)` への感度の受け渡し、例外。数値はすべて 2026-12-15。 | 論文の表。V20 の mirt 1.48.5（`2b342bb`）の推定に対する base R。`tests/test_pw_linking.py`、`tests/reference/v99_pw_linking.json` | §48 |
| V98i | `huber_scale` の既定値（DESIGN §47。研究で、CI では走らせない）: $\delta\in\{0.01,0.015,0.02,0.03,0.05\}$ と二乗損失を、パラメータに雑音を入れたもの（57 条件、各 4,000 ドロー）と、較正したフォーム（33 条件、各 2,000 反復、新しい乱数）で比べる。較正した条件ごとに 1 反復が `link()` に等しい（$10^{-6}$。最大の差は $3\times10^{-10}$）。事前に決めた 3 つの基準をすべて満たす値はなく、既定値は 0.03 のまま。 | 真の定数、反復間のばらつき（`validation/simulation/robust_linking/huber_scale.py`） | §47 |
| V100 | 尤度に基づく同時リンキング（DESIGN §35.18）: V70 のフォーム（`tests/reference/v70_link_multiple.json` の推定値と共分散行列）で、`link_multiple(method="likelihood")` を基準フォーム 1 と 3、`"independent_likelihood"` を基準フォーム 1。`multiec()` の BFGS は `optim()` の既定の相対許容値 $10^{-8}$ で止まるので、参照値には、equateMultiple 自身の目的関数（`profLikRcpp`、`ProfLik_unc_Rcpp`。引数は `multiec()` が作るもの）をその解から `nlminb()` で最小化した解も保存した（勾配の最大 $1.8\times10^{-5}$）。定数: その最小解に対して $2\times10^{-7}$（実測 $\le3.2\times10^{-8}$）、`multiec()` そのものに対して $2\times10^{-4}$（実測 $\le5.9\times10^{-5}$）。共分散（デルタ法、`obsinf = FALSE`。equateMultiple は自分の解で前進差分により求める）: 最大要素の $2\times10^{-3}$（実測 $\le3.6\times10^{-4}$）、SE は相対 $2\times10^{-3}$。`criterion` は `indlik` の目的関数と相対 $10^{-9}$ で一致し、2 つの基準フォームで同じ値になる（`lik` の目的関数は `criterion`/2 と $\log\det\mathbf V$ を含む定数だけ違うので比べない）。equateMultiple の既定の SE（`obsinf = TRUE`）は参考として保存: デルタ法の 0.89〜1.00 倍で、基準フォーム 1 について $[0.9,1.05]$ に入ることを確かめる。内部の検査（`tests/test_link_multiple.py`）: 厳密な復元、どの基準でも同じ目的関数値と `between()`、重み行列を固定した全体の中心差分と SE が $10^{-4}$ で一致 | `modIRT()`。`multiec(method = "lik", obsinf = FALSE / TRUE, base = 1 / 3)`、`multiec(method = "indlik")`（equateMultiple 1.2.0、equateIRT 2.5.2、mirt は使わない）。`validation/r/v100_link_multiple_likelihood_reference.R` | §35.18 |
| V101 | 項目共変量つきの階層的な項目事前分布と、時期をまたぐその合意、試験的（DESIGN §49）。`tests/test_experimental_gibbs_hierarchical.py`、`tests/test_experimental_population.py`、`tests/test_experimental_consensus_population.py`（同時分布の検定、回復、NUTS との比較、シミュレーションは slow で、夜間に走る）。(a) $\xi_j=(\log a_j,b_j)\sim N(\mathbf B^\top\mathbf x_j,\boldsymbol\Sigma)$ のスイープの同時分布の検定（Geweke, 2004）。プロビットとロジット、群移動あり・なし、位置の移動だけ: $\log a_1$、$b_1$、$\theta_1$、$B_{11}$、$B_{12}$ と $\boldsymbol\Sigma$ の 3 要素の 1 次と 2 次のモーメントが、$2\times10^6$ 個の順方向のドローと 4 MCSE 以内。壊した尺度の移動のヤコビアンを検出（5 MCSE 超）。(b) NumPyro 0.x の NUTS（`validation/numpyro/v101_hierarchical_reference.py`。4 × 25,000 ドロー、発散 3、最大 $\hat R$ 1.0003、最小 bulk ESS 36,426）。同じモデルと事前分布、400 人、12 項目、2 共変量と切片、欠測 5%、ロジスティック: すべての $a_j$、$d_j$、係数、$\boldsymbol\Sigma$ の要素の平均と SD が差の MCSE の 4 倍以内（最大: $a$ 1.06 / 1.68、$d$ 1.46 / 1.72、係数 0.99 / 1.13、$\boldsymbol\Sigma$ 1.44 / 1.43）、受検者は 4.5 以内（最大 2.85 / 2.89、$z$ の二乗平均 1.05 / 0.97）。DESIGN §49.4 の防御的な混合提案の前は、1 本の連鎖で項目が約 10 SD 離れたまま（$\hat R$ 1.55、ESS 7）。後は $\hat R\le1.02$、ESS は 1,600 中 306 以上。(c) 回復、ロジットとプロビット（2,000 人、40 項目）: すべての係数が真値から事後 SD の 3 倍以内、$\boldsymbol\Sigma$ の各 SD が 30% 以内（ロジット: 真値 0.3 / 0.6 に 0.30 / 0.55）。(d) `link_population` が、リンクした項目パラメータの回帰とリンクした標本共分散に $10^{-12}$ で一致。リンクとその逆で入力に戻る。ドローごとのリンク。(e) `log_cholesky_mean` を、重みつき対数 Cholesky Fréchet 汎関数の BFGS による最小化と比べる（$k$ = 2, 3、$10^{-8}$）、特別な場合。(f) `combine_gaussian` を共役正規モデルのプールした事後分布と比べる（$10^{-12}$）、項目が欠けた固定の事前分布、不定な結果の拒否。項目が厳密に分かっているときの `population_from_items` を $(\mathbf B,\boldsymbol\Sigma)$ の共役な事後分布と比べる。(g) 800 人の 3 時期（40 項目、時期ごとに共通 10 と固有 10、プロビット）を `consensus_population` で結合し、プールした階層モデル 1 回の推定と比べる（受検者の事後平均からリンク）: `population="items"` で係数がプールした SD の 0.25 以内（測定 0.03）、SD の比が (0.85, 1.15)（0.96–1.01）、$\boldsymbol\Sigma^*$ の SD が 10% 以内（0.996、1.001）、項目が 0.4 以内（0.19）、項目の SD の比が (0.85, 1.3)（0.95–1.18）。論文の結合（`population="periods"`）は共通項目があると過信（係数の SD の比 0.83–0.95、1 未満を要求）。 (h) 不確かさを持つドローごとのリンク（`link_periods`、`consensus_population(..., links=)`。DESIGN §49.14）: ずれだけのリンクで、式が同時事後分布の分散に一致（$10^{-10}$）。自由なリンクを持つガウスの同時事後分布を直接計算したものと、項目の SD の比が 0.93–1.10。一定のリンクは固定の `scales=` / `shifts=` と一致（$10^{-8}$）。母集団の異なるロジスティックの 3 時期を、時期の平均と SD を自由にした全回答の NUTS の事後分布 1 つと比べる（`validation/numpyro/v101_linked_periods_reference.py`。slow）: 項目の SD の比の中央値が 1 から 15%（共通項目）と 10%（固有）以内（測定 1.08 / 1.01 と 0.99–1.06）、平均が 0.8 SD 以内（0.54）、係数が 0.5 SD 以内（0.16）で SD の比が (0.85, 1.3)（1.00–1.19）。基準の平均の不確かさを除くと共通項目の $b$ の比が 0.85 未満（0.70）。 | 2026-12 |
| V102 | 合意較正の第 2 段階、実験的（`flexpyirt.experimental.consensus_calibration`。DESIGN §47.11〜§47.20）。参照実装はない。`tests/test_consensus.py`（シミュレーションは slow）。(a) `combine_gaussian` を NumPy のループ（ない時期、項目ごとの事前分布、$P=1,2,3$。$10^{-10}$）と照合し、$\sum\Lambda_m-(M-1)\Omega$ への簡約、事前分布への退避、共役な線形ガウスモデルでの一致を確かめる。(b) ドローごとのリンクを、1 ドローに固定した推定での `link(..., method="haebara")` と、二乗・擬似 Huber・べき乗の損失で照合（$10^{-8}$）。ロジスティックとプロビットの 2PL で既知の定数を正確に回復。プロビットの基準を NumPy と照合（$10^{-12}$）。R-hat のスクリーニングと平均–シグマ法の純化を作ったドローで確かめる。(c) シミュレートした 3 時期を、まとめた多群の Gibbs 推定 1 回と比べる（`studies/consensus_calibration.py`。CI では走らせない）: 事後平均はまとめた SD の 0.34 倍以内（中央値 0.04〜0.17）、生成値に対する RMSE はまとめた推定と同じ。固有の項目の SD はまとめた推定の 0.78〜1.15 倍、アンカーの SD は 15〜25% 小さすぎる（DESIGN §47.20）。(d) 12 個中 3 個のアンカーがドリフト: 擬似 Huber のリンクの $A$ の誤差は 0.05、二乗損失は 0.17。固有の項目の傾きの RMSE は 0.145 対 0.264（反復 3 回）。夜間のテストは反復 1。 (e) リンクの目標の誤差（既定の `target_uncertainty=True`。DESIGN §47.21）: 自由なリンクを持つ同時事後分布を $(a,d)$ で直接計算したものと、項目の SD の比が 0.90〜1.12。除くとアンカーの $d$ は 0.8 未満。(c) のまとめた推定（研究）との SD の比の中央値は、アンカー 1.00 / 1.02（$a$ / $d$。除くと 0.85 / 0.74）、固有の項目 1.01 / 1.00。(f) 多群の時期（DESIGN §47.22）: 2 群の時期 2 つの模擬データ（各群 800 人、アンカー 12 個、時期ごとに固有の項目 6 個）を、4 群をまとめた Gibbs 推定と照合: 平均はまとめた SD の 0.34 倍以内。SD の比の中央値（$a$ / $d$）はアンカー 0.99 / 1.00（リンクの目標の誤差を入れないと 0.85 / 0.74）、固有の項目 0.99〜1.02。リンクの平均は (1.19, 0.42)、生成値は (1.2, 0.4)。slow。(g) 段階反応の時期（DESIGN §47.23。`tests/test_consensus_graded.py`）: 正規累積の段階反応カーネルを NumPy と（$10^{-13}$）、2 カテゴリの項目をプロビット 2PL と（$10^{-8}$）照合。2〜4 カテゴリでの正確な回復。自由なリンクを持つ同時事後分布との SD の比は 0.88〜1.14（slow）。まとめた 2 群の推定（時期ごとに 1,000 人、slow）と、平均は 0.24 SD 以内、SD の比の中央値は 0.99〜1.01。(h) ずれだけのリンクによる Rasch の時期（DESIGN §47.24。`tests/test_consensus_rasch.py`）: ずれを SciPy と照合（$10^{-6}$）。ずれを自由にした厳密な同時事後分布との SD の差は 5% 以内。まとめた 3 群の推定（時期ごとに 800 人、slow）と、平均は 0.41 SD 以内、SD の比の中央値はアンカー 1.03、固有の項目 1.00〜1.02。リンクの目標の誤差を入れないとアンカーは 0.70。(i) 途中の時期を経由するリンク（DESIGN §47.25。`tests/test_consensus_chain.py`）: 5 つの時期の木の厳密な同時事後分布との SD の差は 6% 以内。2PL の時期 3 つの鎖を、まとめた推定（時期ごとに 600 人、slow）と照合: 平均は 0.69 SD 以内、SD の比の中央値は 1.00〜1.09（目標の誤差を入れないと 0.73〜0.94）。 | なし（この方法の実装はない）。NumPy、`link()`、まとめた `gibbs_logistic_2pl(..., group=)` | §47 |
| V103 | 多次元のフォームの観測得点等化（DESIGN §35.17、#206。参照実装は見当たらない）。(a) $(Q,D)$ の経路を 1 因子で通す: V51 の等化得点（2 値・多値、新・旧・合成母集団）と V51 の許容誤差（$10^{-11}$、$10^{-8}$）で一致し、V63 の観測得点の等化得点（$10^{-6}$）と SE（相対 $10^{-6}$）に、直接リンクと連鎖リンクで一致。(b) 相関のある 2 因子、交差負荷のある 2PL と GRM の項目、斜交の $\mathbf A$、合成母集団（$w_1=0.3$）: 両方の合計得点の分布が全反応パターンの総当たりと相対 $10^{-12}$ 以内で一致。(c) 独立な 2 因子の一方だけに負荷するフォーム、対角のリンク: 1 因子の推定結果での `irt_equate()` と、分布が相対 $10^{-12}$、等化得点が $10^{-11}$ 以内で一致。(d) 2 因子 2PL の 2 つのフォーム（共分散行列は代わりのもの）: `equated_se` が全体（推定結果 → 斜交のリンクまたはその逆 → 等化）の中心差分と相対 $10^{-4}$ 以内で一致 | V51・V63 の参照値。NumPy の総当たり、1 次元の計算、数値微分（`tests/test_equating_multidim.py`） | #206 |
| V104 | $\boldsymbol\theta$ に線形な項目モデルの、期待度数の代わりにモーメントを使う EM（DESIGN §4.2、#283）。2 つの形は同じ関数なので、参照は期待度数の経路（`tests/test_moment_em.py`）。ずらして固定したパラメタで: モーメントと縮約した表、節点の度数、対数尤度（相対 $10^{-12}$）、M-step 1 回（$10^{-10}$）を、2PL + GPCM、Rasch + PCM、GRM との混在、傾きの事前分布、項目間で等しい傾き、経験ヒストグラム、潜在回帰、相関のある 2 因子（直積格子と QMC の節点）で比べる。収束した推定（`tol=1e-9`。EM は 2 因子、SQUAREM と Anderson は 1 因子。M-step の尺度は自然と無制約）: 対数尤度は相対 $10^{-12}$、推定値 $10^{-7}$、Oakes の SE は相対 $10^{-6}$。パターンを分割した E-step と分割しないもの（$10^{-12}$）。選択の規則と、傾きが急になりすぎた実行を `fit()` が表でやり直すこと（結果は表の推定と同一）。1 群の 2PL / Rasch / GPCM / PCM の既存の mirt 照合は、許容誤差を変えずにモーメントの経路で走る | 期待度数の経路、既存の mirt の参照値 | §4.2 |
| V105 | 全パターン共通の節点での 6 因子、`Quadrature.qmc(16_384)`（DESIGN §31 の 10 項、#283。`tests/test_qmc_six_factors.py`）: V78 の 2 つのケースを同じ許容誤差で照合する。(a) 独立クラスターを 1 次元の推定 6 つと比べる: 推定値 2e-2（実測 1.3e-2）、SE 2%（1.5%）、対数尤度 2.0（$-0.60$）。(b) 探索的 2PL を mirt MH-RM と比べる: 切片 0.050（許容誤差 0.077）、共通性 0.037（0.045）、向きをそろえた oblimin 負荷量 0.049（0.060） | `v78_mhrm`（V78c） | #283 |
| V106 | 群の潜在分布の平均と分散への独立な事前分布（DESIGN §53、`tests/test_latent_prior.py`）。外部の参照実装はない。(a) $p=1$ の IW の密度を `scipy.stats.invwishart` と照合（相対 $10^{-12}$）、`from_mode` のモードと完全データのモード。(b) 2 群の 2PL（$N=300+40$、項目も自由、平均だけ・分散だけ・両方）の MAP を、NumPy で書いた格子の対数事後と照合: 対数事後 $10^{-8}$、別の初期値からの直接最大化と推定値 $2\times10^{-4}$。(c) Oakes の SE が観測情報行列（相対 $10^{-6}$）と、NumPy の対数事後の数値ヘッセ行列（相対 $10^{-3}$）に一致。(d) 最尤推定値を中心にした強い事前分布は推定値を変えない（$10^{-6}$）。(e) SQUAREM・Anderson 加速・非拘束尺度が同じモード（$10^{-6}$）。(f) プロファイル尤度の区間の端、2 因子の平均（slow）。(g) 平均や分散を共有する群（`tests/test_shared_latent.py`）で、共有したパラメタまたはほかのパラメタに事前分布: 対数事後 $10^{-8}$、直接最大化と推定値 $5\times10^{-4}$、SE は相対 $10^{-3}$ | なし（独立な NumPy / SciPy の実装） | §53 |
| V107 | 共通の項目パラメータを自由にした同時 Haebara リンキング、二乗とべき乗の損失（DESIGN §47.10。`link_multiple(method="joint_haebara")`、`tests/test_joint_linking.py`）。2PL の 4 フォーム、2〜4 フォームにある 24 項目、うち 3 個がドリフト。$p\in\{2,1,0.5\}$、$\varepsilon\in\{10^{-3},10^{-4}\}$、重みあり・なし: sirt の解での基準の値が相対 $10^{-12}$、定数が $10^{-8}$、項目パラメータが $10^{-7}$ まで。リンクが基準フォームによらないこと（$10^{-8}$）、ヤコビアンと中心差分（$10^{-6}$）。sirt の直した重みを渡した `link_multiple(item_weights=)` の定数が $10^{-8}$ まで（`tests/test_item_weights.py`）。 | `sirt::linking.haebara(dist=, pow=, eps=)`。解を sirt 自身の勾配のニュートン法で詰めたもの（`validation/r/v107_joint_haebara_reference.R`） | §47 |
| V108 | 診断の図（DESIGN §21 の項目 7〜12）。(a) `latent_density()`（`tests/test_latent_density.py`）: 正規と混合を `scipy.stats.norm` と照合（$10^{-12}$）。正規・Davidian・混合の 2 群で、積分が 1、平均と分散が `FitResult.latent` に一致（$10^{-8}$、`scipy.integrate.quad`）。経験ヒストグラムの $h f(\theta_q)$ が `latent_weights` に一致（$10^{-12}$）。V19 の格子での Davidian 密度を和で割ったものを、mirt の推定値での mirt の事前分布の重みと照合（$10^{-12}$、`tests/test_mirt_m5_davidian.py`）。(b) `expected_score_difference()`: 閉じた式（`tests/test_dif_effects.py`）、V48 の 2 群のケースの mirt の `probtrace()` から求めた $\sum_kk(P_{fjk}-P_{rjk})$（$10^{-10}$、`tests/test_mirt_v48_plots.py`）、V49 の格子で `latent_density()` を重みにした符号つきの平均と絶対値の平均を、項目とテストについて mirt の `DRF()` と照合（$10^{-12}$、`tests/test_mirt_m5_dif_screen.py`）。(c) 図: 描いたデータが表と一致すること、既定の項目とパネル、エラー（`tests/test_plotting.py`、`tests/test_plot_local_dependence.py` と上のファイル）。画像の比較はしない。 | V19 の mirt の `Prior`（`dentype = "Davidian-k"`）、V48 の `probtrace()`、V49 の `DRF()`、SciPy | §21 |
| V109 | 回答者ごとの対数周辺尤度と、1 つの推定結果の情報量規準（DESIGN §54、`tests/test_person_loglik.py`、`tests/test_mirt_v54_compare_fits.py`）。(a) `FitResult.person_loglik()` を、結果の表から NumPy で書いた求積と照合する（回答者ごとに絶対 $10^{-10}$）: 欠測のある 2PL、2 群、経験ヒストグラム、潜在回帰、標本ウェイトつきの推定。和（ウェイトがあれば重みつき）を `loglik` と照合する（$10^{-9}$）。GRM、2 因子、MAP 推定でも確かめる。すべて欠測の行は 0。(b) パラメタを固定した 1 次元 2PL で、等間隔 5〜129 点でのカーネルを $[-6,6]$ 上の厳密な積分（`scipy.integrate.quad`）と比べる。誤差は点を増やすたびに小さくなり、65 点以上で $10^{-8}$ 未満。(c) 引数で渡した格子でのカーネルは、その格子でコンパイルした問題と一致し（$10^{-13}$）、`jax.vmap` でパラメタベクトル方向に写せる。(d) V54 の各推定結果の `loglik`・`aic`・`sabic`・`hq`・`bic`・`n_params` と、`person_loglik()` の和を mirt と照合する（絶対 $10^{-7}$） | (a)〜(c) は NumPy / SciPy、(d) は `anova(mod1, mod2, ...)`（V54 の参照値） | #400 |
| V110 | 試験的な Gibbs サンプラーの、周辺尤度による WAIC と PSIS-LOO（DESIGN §54.5、§54.7、`tests/test_experimental_gibbs_loglik.py`、`tests/test_experimental_criteria.py`）。(a) `GibbsResult.person_loglik()` を、結果の配列から NumPy で書いた求積と照合する（要素ごとに絶対誤差 $10^{-10}$）: 手で作った結果（ロジスティックとプロビットの 2PL・3PL、Rasch、2〜4 カテゴリの項目が混ざったプロビット段階反応モデル。欠測、2 群・3 群、相関のある／直交の 2 因子、因子と群。既定の格子、Gauss–Hermite、別の等間隔格子）と、6 つのサンプラーそれぞれとそのオプション（群、確認的因子、因子と群、階層的な項目事前分布、探索的モデル）の実行結果。(b) MML の推定値に等しいドローを 1 つ与えると `FitResult.person_loglik()` に一致する（$10^{-9}$。2 群でも）。(c) 探索的モデルを同じキーで `rotation="none"`・`"oblimin"`・`"varimax"` で実行すると、1 次元あたり 61 点で行列が $10^{-6}$ で一致する（既定の 31 点では約 $10^{-4}$。回転に対して不変でない直積格子の誤差）。(d) 1 次元の既定の格子を $[-9,9]$ の 401 点と比べる: $10^{-7}$。21 点の Gauss–Hermite は傾きの大きい項目で $10^{-3}$ より大きくずれ、61 点では $10^{-5}$ 未満。(e) `waic()` を、式を直接書いた計算と照合する。`psis_loo()` を、同じ配列・同じ相対効率での ArviZ の `loo` と照合する（elpd・$p$・SE は $10^{-8}$、すべての $\hat k$ は $10^{-6}$。裾の重い場合も。相対効率は裾の長さ $3\sqrt{S/r_\text{eff}}$ が整数になるように選ぶ。ArviZ 1.x は切り捨て、この実装は R の `loo` と同じく切り上げるため）。(f) #400 の目安チェック。シミュレーションしたロジスティック 2PL（$N=500$、10 項目、4 チェーン × 300 ドロー）で、事後平均での人についての和は MML の `loglik` から 1 以内でそれを超えず、ドローでは平均して $k/2$ だけ低い（±3）。lppd は `loglik` から 3 以内。WAIC と PSIS-LOO の elpd は 1 以内で一致し、$-\mathrm{AIC}/2$ から $0.4k$ 以内。$p_\text{WAIC}$ と $p_\text{LOO}$ は $k=20$ から 40% 以内。95% 以上の受検者で $\hat k<0.7$。`to_inference_data(data)` に対する `az.loo` も一致する。ドローごとにすべての傾きを 1 に制限すると、どちらの elpd も 5 より大きく下がる | (a)・(c)・(d) は NumPy / SciPy、(b)・(f) は BA-EM、(e)・(f) は ArviZ（`arviz-stats`）。R の参照値は作らない（ArviZ は同じ推定量の独立な実装で、すでに開発用の依存に入っている） | #400 |
| V111 | 試験的な Gibbs サンプラーの、周辺 DIC、elpd の差、モデルの重み、パレート $\hat k$ の閾値（DESIGN §54.9.10、`tests/test_experimental_criteria.py`）。(a) `pareto_k_threshold()` と `PsisLooResult.pareto_k_threshold` を、$\min(1-1/\log_{10}S,0.7)$ および ArviZ の `loo` の `good_k` と照合する（$10^{-12}$。1,200 ドローと 120 ドロー）。`n_high_pareto_k` を、直接数えた値と照合する。(b) `dic()` を、テストの中でドローごとに計算した $\bar D$、$p_V=2\operatorname{Var}_s(\ell_s)$、$p_D=\bar D-D(\bar{\boldsymbol\eta})$、2 つの DIC（$D(\bar{\boldsymbol\eta})+2p$）と照合する（$10^{-9}$）。代入点のベクトルがなければ 2 つの DIC はどちらも `None` で、`dic_v` は $\bar D+p_V$（R2jags の形）と $p_V-p_D$ だけ違う。負の $p_D$ はそのまま返り、呼び出し元の行を指す `FlexpyirtWarning` が出る。(c) `GibbsResult.person_loglik_at_mean()` を、ドローの平均での、NumPy で書いた求積と照合する（$10^{-10}$。ロジスティック 2PL と、潜在 SD を SD の尺度で平均した Rasch）。探索的な結果は拒否する。(d) `compare_elpd()` を、150 人・4 × 300 ドローの 3 モデルで ArviZ の `compare` と照合する。`elpd`、`elpd_se`、`p`、elpd の差とその標準誤差は $10^{-8}$（標準誤差は係数 $\sqrt{N/(N-1)}$ を掛けたあと。ArviZ 1.x は差の分散を $N$ で割り、このパッケージは R の `loo` と同じく $N-1$ で割る）。スタッキングの重みは $10^{-4}$（実測 $3\times10^{-6}$。どちらも数値的な最大化）で、対数スコアは ArviZ のもの以上。4 モデル（うち 1 つは重み 0）で、スタッキングの Karush–Kuhn–Tucker 条件（$10^{-5}$）。`WaicResult` の差は式と照合する（$10^{-10}$。ArviZ 1.x に WAIC はない）。(e) pseudo-BMA+: ArviZ が引く 1,000 個のディリクレベクトル（`scipy.stats.dirichlet`、シード 124）を使うと、重みは ArviZ と $10^{-10}$ で一致する。パッケージ自身の乱数（`seed=3`）では、1,000 回の平均どうしの差のモンテカルロ標準誤差の 4 倍以内（実測の差 0.011、標準誤差は 0.03 未満）。同じ seed は同じ重みを返す。(f) V110 (f) のシミュレーションのロジスティック 2PL（$k=20$。slow ティア）: $p_D$ と $p_V$ は $k$ の 20% 以内（実測 19.37 と 18.88）。`dic_d` と `dic_v` は MML 推定の AIC から $0.25k$ 以内（6057.45 と 6056.47 に対して 6058.57）。すべての傾きをドローごとに 1 に制約すると、どちらの DIC も 10 より大きく増え、`compare_elpd` は 2 位にする（差は $-5$ 未満で標準誤差の 2 倍を超え、2 種類の重みはどちらも半分未満）。 (g) 周辺 DIC を、同じドローで R パッケージ bleval と照合する（2026-12-30 に参照として認められた。`validation/r/v111_bleval_dic_reference.R`、`tests/reference/bleval/v111_dic.json`）。ロジスティック 2PL（傾きと切片）と、潜在 SD を推定する Rasch モデル（どちらも 200 人、10 項目）を Stan で推定し、構造パラメタのドローを 4 × 25 に間引いて、両方のパッケージに渡す（Python では手で組み立てた `GibbsResult` として）。このパッケージのサンプラーは関与しない。bleval の `log_marglik()` は適応型ガウス・エルミート求積で積分し（9、41、81 ノードで実行）、代入点は列の平均である。`calc_IC()` は $p_D$（`p_dic_version = 1`）または $p_V$（2）と、$\mathrm{DIC}=D(\bar{\boldsymbol\eta})+2p$ を返す。(i) bleval の行列と代入点のベクトルに対する `dic()`: $p_D$、`dic_d`、$D(\bar{\boldsymbol\eta})$、$p_V$、`dic_v` が $10^{-9}$。$p_V$ のときの bleval の DIC は $D(\bar{\boldsymbol\eta})+2p_V$ で、2026-12-31 からはこれが `dic_v` である（それまでの `dic_v` は $\bar D+p_V$ で、$p_V-p_D$（6.20 と 0.75）だけ小さかった。テストは、この形がその分だけずれることも確かめる）。(ii) Stan のドローに対する `person_loglik()` と `person_loglik_at_mean()` を、bleval の 81 ノードと受検者・ドローごとに照合する。$[-10,10]$ の等間隔 401 点で $10^{-10}$（実測 $8\times10^{-12}$。bleval の 41 ノードは 81 ノードと $2.6\times10^{-8}$、9 ノードは $1.1\times10^{-3}$ ずれる）。既定のグリッドでは、2PL で $10^{-7}$（実測 $5.5\times10^{-8}$）、Rasch モデルで $5\times10^{-4}$（実測 $1.6\times10^{-4}$。グリッドが潜在 SD に合わせて伸縮せず、SD のドローが 1.39 に達するため。$[-6,6]$ の 121 点でも誤差は減らない）。(iii) 全体として、このパッケージの行列に対する `dic()` を `calc_IC` と照合する。許容値は、実測した、ドローごとの和の差 $e_s$ と代入点での和の差 $\hat e$ から導いた上界（$p_D$ は $2(e_s+\hat e)$、`dic_d` は $4e_s+2\hat e$、$p_V$ は $2(2\,\mathrm{sd}(\ell_s)e+e^2)$、`dic_v` は $2\hat e$ に $p_V$ の上界の 2 倍を足した値）。$p_D$、`dic_d`、$p_V$、`dic_v` の差の実測値は、401 点で $7\times10^{-12}$ 以下、既定のグリッドでは 2PL で $5\times10^{-8}$、$2\times10^{-7}$、$2\times10^{-7}$、$4\times10^{-7}$、Rasch で $2\times10^{-5}$、$3\times10^{-5}$、$2\times10^{-5}$、$4\times10^{-5}$。9 ノードでの bleval の $p_D$ は、bleval 自身の 81 ノードとの距離の範囲内。(g) が扱っていないもの: プロビットリンク、3PL、段階反応モデル、群、複数の因子、欠測のある反応 | (b)、(c) は直接計算した式と NumPy／SciPy。(a)、(d)、(e) は ArviZ（`arviz-stats` 1.x。ArviZ 0.x では `compare` との照合をスキップする）。(f) は BA-EM。(g) は R の bleval 0.0.0.9000（GitHub のみ。コミット `665df8d`）の `log_marglik()` と `calc_IC()` を、rstan 2.39.1（Stan 2.39.0）のドローに適用したもの（R 4.6.2） | #400 |

## mirt 側の設定と既知の差（M1 で判明）
- **MH-RM の標準誤差（V74、2026-12-02 判明）**: V74c の確認的 GRM で、mirt の `method = "MHRM", SE.type = "MHRM"` の SE は、
  3 シードで mirt 自身の EM の Oakes の SE の 0.85〜1.69 倍（中央値 1.03）。flexpyirt の MH-RM の推定値での Louis の SE は 4% 以内。
  mirt は推定値に固定して情報量の Robbins–Monro 漸化式をゲイン $(0.1/t)^{0.75}$ で回すので、最初の数百の代入値の重みが大きく、
  少なくとも 400 サイクルで止まる。flexpyirt は 1000 サイクルを一様に平均し、受検者ごとの共分散を足す（DESIGN §42.4）。そのため
  V74 は flexpyirt の SE を mirt の MH-RM の SE ではなく Oakes の SE と比べる。#368 で追跡する。
- **探索的モデル（V75、2026-12-01 に判明）**: (1) `mirt(data, D)` の階段形の識別は *最後の* 項目をアンカーにする（項目 $J$ は $m\ge2$ で $a_{Jm}=0$、項目 $J-1$ は $m\ge3$ で $a_{J-1,m}=0$、…。`mod2values()` で確認）。そこで flexpyirt の `with_exploratory_factors()` も同じ既定にした。(2) mirt 1.48.5（`2b342bb`）の `fscores(fit, rotate = "none", response.pattern = )` は "attempt to select less than one element in get1index" で止まる（`ced91ea` で修正）。`fscores(fit, rotate = "none", full.scores = FALSE)` は動き、回転前の EAP を返す。(3) `summary(rotate = )` は GPArotation を既定のまま呼ぶ（`normalize = FALSE`、`eps = 1e-5`。varimax も `GPArotation::Varimax`）。mirt の `promax` は先に `stats::varimax`（Kaiser 正規化あり）を行う。回転後の各列は絶対値最大の負荷量が正になるよう鏡映される。(4) 探索的モデルの EM は、ほぼ平らな回転の方向に沿って遅い。V75 の 3 因子のケースは `TOL = 1e-8` に達するまで SQUAREM（`accelerate = "squarem"`）で 2,345 サイクル、GRM のケースは 8,209 サイクルかかる（flexpyirt のテストは `BAEM(squarem=True, max_iter=50_000)`）。(5) $K>2$ カテゴリの GPCM 項目では、`summary()` は標準化の前に傾きに $\sqrt{(K-1)\,1.702}$ をかけ（`Lambdas()`。flexpyirt も同じ）、その行を最初の傾きの符号で鏡映する（flexpyirt はしない。表示だけの違い）。mirt 1.48.6 までは、`coef(fit, rotate = )` が返す回転後の GPCM の傾きにこの係数と符号がかかったままで、モデルの傾きではなかった（flexpyirt の `rotate()` は尤度を保つ）。探索的な GPCM モデルの `fscores()` も、`rotate = "none"` でも、推定したモデルではなくその負荷量から作り直したモデルで採点していた。flexpyirt の EAP は、作り直したモデルでは mirt と $8\times10^{-4}$ 以内で一致し、推定したモデルでは最大 1.7 違った（2026-12-02）。上流に報告し、philchalmers/mirt `ced91ea`（mirt 1.48.7）で直った。`rotateLambdas()` が係数と符号を割り戻すので、V75 は回転後の傾きと GPCM の EAP をそのまま比べる。(6) `fscores()` は 3 因子のモデルを、推定の 15 点ではなく既定で次元あたり 31 点で採点する。V75 は flexpyirt も同じ 31 点で採点する。(7) mirt の promax は `eps = 1e-5` の `stats::varimax` を使うため、負荷量の精度はおよそ $10^{-3}$ にとどまる（厳しい varimax を使う V76a は $10^{-6}$ 以内で一致）。
- **探索的 3PL / 4PL / 名義反応（V88、2026-12-02 に判明）**: (1) 事前分布なしでは、mirt の探索的 4PL（$J=12$、$N=20000$、`accelerate = "squarem"`、`TOL = 1e-8`）は CPU で 2 時間以上回って収束しなかった。$g$ と $u$ に Beta 事前分布（`pars` で `expbeta`）をおくと 55 サイクルで止まるが、その対数事後は flexpyirt の最大値より 0.018 低く（mirt の推定値で評価。mirt の推定値は mirt の対数尤度を再現する）、情報行列を逆にできず（SE なし）、`optimizer = "NR"`、`accelerate = "none"` では対数尤度がまだ増えているかもしれないと警告する。そこで V88 は 4PL を対数事後と回転に依存しない量で比べる。(2) mirt に SE がないとき、`coef(printSE = TRUE)` は `logit(g)` / `logit(u)` ではなく自然な尺度の `g` と `u` を返す。(3) `Lambdas()` は名義反応の項目を $\sqrt{(K-1)\,1.702}$ と $a_1$ の符号に加えて `nominal_rescale_d` = $\max_k\mathrm{ak}_k/(K-1)$ で再尺度化する。mirt 1.48.6 までは `coef(rotate = )` と `fscores()` がそこから作り直した傾きを使っていたので（上の (5) の GPCM と同じ。同じ `ced91ea` で修正）、V88 は名義反応では `summary()` の負荷量だけを比べる（参照値は 1.48.5 のまま）。
- **`lagrange()`（V66、2026-11-30 に判明）**: (1) 情報量行列を項目の型も制約も渡さない `mirt(dat, model, sv = sv2, ...)` で求めるので、Rasch の推定結果では潜在分散を固定した 2PL の情報量になる（LSAT7 で $[\mathbf I^{-1}]_{11}$ が 0.0366 でなく 0.0289）。(2) 解放したパラメタの勾配だけを使う（$g_r^\top[\mathbf I^{-1}]_{rr}g_r$）ので、群間の等値を分けたときに共有したままのパラメタの 0 でないスコアが抜ける。(3) `const` を使わない写し `sv` に `"none"` と設定する。V66 は mirt の部品から組み立て直した統計量と比べる（DESIGN §38.7）。(1) は 1.49 で直った。(2) は残り、#367 で追跡する。
- **潜在回帰の標準誤差（V62、2026-11-30 に判明。2 因子の V85 でも同じ）**: `mirt(..., covdata =, formula =)` で、mirt の `SE.type = "Oakes"` と `"complete"` は係数と項目の SE を過小に出す（2PL の例: $\beta$ の SE が 0.0262 / 0.0378。mirt 自身の対数尤度の Hessian の逆行列では 0.0371 / 0.0681）。mirt 1.48.5 までは `"Richardson"` / `"forward"` も最大 4% ずれていた（0.0357 / 0.0677。Rasch のケースは 17%）。ずらしたパラメタでの対数尤度そのものは flexpyirt と $4\times10^{-12}$ で一致するので、差は mirt の SE の計算にある。V62 は SE を対数尤度を通じて確かめる（DESIGN §34.9）。philchalmers/mirt `6aa02d9`（1.48.6）から、係数の Richardson SE は flexpyirt と一致し（相対 $3.4\times10^{-8}$）、V62 はこれも比べる。1.49 からは、残差分散が固定なら Oakes SE も一致する。
- **潜在回帰の S-X2 と EAPsum（V87、2026-12-02 に判明）**: `mirt(..., covdata =, formula =)` に対して、`itemfit()` の S_X2 と `fscores(method = "EAPsum")` は群パラメタ（残差の $N(0,1)$）だけを `mirt:::EAPsum()` に渡すので、共変量を無視する。合計得点が同じ受験者は同じ EAPsum になり、S-X2 の期待値も推定した母集団ではなく $N(0,1)$ のもの。flexpyirt は各受験者の事前分布を使い（DESIGN §34.14）、V87 では R の再計算と比べる。`marginal_rxx()` も同じく $N(0,1)$ を使う。flexpyirt の `reliability()` は潜在回帰の推定を拒否する。#369 で追跡する。
- **3PL での `PLCI.mirt()`（V65、2026-11-30 に判明）**: 当て推量パラメタでは `search_bound = TRUE` で「got.LL$vals: $ operator is invalid for atomic vectors」で止まり、`FALSE` では [0, 1] を未収束で返す。当て推量パラメタが境界にある項目の傾きでは早く止まり（端点での逸脱度が 3.84 でなく 0.59。1.49 からはその項目の切片の下端でも）、平らなプロファイルでは収束しないことがある（`inf2val = 30` を返す）。flexpyirt の 3PL の端点は代わりに尤度を通じて確かめる（DESIGN §37.7）。#360 で追跡する。
- **M-step 最適化**: 参照値は `optimizer = "NR"` で生成する。mirt 既定の M-step 最適化（Rasch は `nlminb`、
  2PL は BFGS）は対数尤度の変化が小さくなると反復上限が縮み、M-step がほぼ動かなくなって `TOL` 判定が
  EM の収束前に通る（LSAT7 の Rasch で分散が約 2e-5 ずれ、`TOL` を変えても結果が変わらない）。
- **潜在分布の M-step**: mirt は分散（・平均）を閉形式のモーメントで更新する。これは離散化した周辺尤度
  （mirt 自身が報告する対数尤度）の最大化ではないため、Rasch の分散が flexpyirt（厳密な M-step, DESIGN §4.4）
  とわずかに異なる（シミュレーション N=2000 で分散差 7.9e-5、対数尤度は flexpyirt が 5.6e-7 高い）。
  閉形式更新で mirt の値が 1e-10 で再現できることを確認済み。許容誤差（1e-4）内なので照合は通常どおり行い、
  加えて「flexpyirt の対数尤度が mirt 以上」を検査する。
- **潜在分布パラメタの照合方針（決定）**: flexpyirt は厳密な M-step のみを持つ（DESIGN §4.4）。mirt との差は
  格子の打ち切りから生じるので、打ち切りが無視できない条件（V4 の焦点群など、平均が 0 から離れる・分散が
  2 を超える）では、**mirt・flexpyirt ともに格子を広げて（例: `theta_lim = c(-8, 8)`、点数も比例して増やす）**
  打ち切り差を許容誤差より十分小さくしてから照合する。既定格子（61 点・$[-6,6]$）での照合は、打ち切り差が
  1e-5 未満の条件に限る。いずれの場合も「flexpyirt の対数尤度が mirt 以上」を検査する。
- **`theta_lim` の渡し方（M2 で判明）**: `mirt()` / `multipleGroup()` では `technical = list(theta_lim = ...)` の中に
  入れる。トップレベル引数にすると黙って無視され、既定の $[-6,6]$ になる（`fscores()` はトップレベルで受け付ける）。
  参照値 JSON の `meta.grid_check` に実際に使われた格子の範囲を記録している。
- **対数尤度の比較**: mirt が報告する対数尤度は最終反復の E-step のもので、必ずしも最終推定値での値と一致しない。
  「flexpyirt ≥ mirt」の検査は、全パラメタを mirt の推定値に固定して flexpyirt で評価した対数尤度と比べる（M2 以降）。
- **M2 の照合結果**: V3（GRM）、V4（2 群・アンカー 5 項目・焦点群自由、81 点 $[-8,8]$）、V5（FIPC、同格子）、
  V9（15% MCAR）のいずれも、パラメタ・対数尤度・SE が mirt と ~1e-8 で一致。格子を両側で揃えれば、
  厳密な M-step と mirt の閉形式更新の差（打ち切り由来）は無視できることも確認された。
  照合テスト: `tests/test_mirt_m2.py`。参照値の生成: `validation/r/m2_reference.R`。
- **3PL / 4PL の漸近線の尺度と SE の変換（V11、M3 で判明）**: mirt は $g, u$ を logit 尺度で最適化し、
  `coef(m, printSE = TRUE)` も `logit(g)` / `logit(u)` と logit 尺度の SE を返す（`rawug` を変えても同じ）。
  flexpyirt は自然尺度で推定するため（DESIGN §15.2）、`validation/r/m3_reference.R` では推定値を `plogis()`、
  SE をデルタ法 $SE_g = g(1-g)\,SE_{\mathrm{logit}(g)}$（$u$ も同様）で自然尺度に変換して照合し、変換前の
  logit 尺度の値も `raw_logit` に残している。内点の最尤解では観測情報行列がヤコビアンで厳密に変換される。
- **経験ヒストグラム（V6、M3）**: mirt の `dentype = "EH"` は毎サイクルでヒストグラムを標準化せずに推定し直すので、
  全項目が自由だと尺度が識別されず EM が漂流する（自由推定の 2PL は 50,000 サイクルで収束せず、ヒストグラムの分散は 1.5 まで
  ずれた）。flexpyirt は代わりに参照群を標準化する（DESIGN §15.34）が mirt にはこの方式がないため、V6 は固定項目が尺度を
  決めてどちらも標準化しない FIPC を使う: V6a（$J=20$、項目 1–10 を固定、$N=3000$、標準化した $\chi^2_4$ の特性）と
  V6b（3000 人 × 2 群、両群で同じバンクを固定、項目 11–20 を群間等値、焦点群の特性は $0.5-1.2\,\chi^2_4$）、
  $[-6,6]$ 上の 61 点。細かい格子では EH の尤度は多くのヒストグラム方向でほぼ平坦で最大点は尖っているため EM は這うように
  進み（mirt は `TOL = 1e-9` で 69,683 / 62,632 サイクル）、mirt の停止規則は 1.48.5 まではヒストグラムを見なかった（1.49 からは見るので、V6 は `TOL = 5e-7` とする）。そのため最終的な重みを
  節点ごとには比較しない。mirt の解において: 対数尤度は mirt と 1.5e-15 で一致、flexpyirt の EM を 1 ステップ進めると
  項目は 1e-9（mirt の `TOL`）、ヒストグラムは 4e-7 動く（mirt は E-step 1 回分遅れたヒストグラムを報告する）、
  Hessian と Oakes の SE（ヒストグラム固定）は mirt の Richardson SE と 1.1e-7 で一致。flexpyirt の通常の推定（SQUAREM、
  `tol = 1e-6`）は 7,162 / 2,837 反復で収束し、mirt より高い対数尤度（1.6e-3 / 7.3e-4 上）で終わり、項目は mirt と 5e-5
  以内。mirt 1.46.1 の EH の Oakes SE は自身の Richardson SE より 0.1–1.3% 小さく（原因は未確認）、2 群 EH モデルでは
  Richardson SE の計算が失敗するので、V6b は Oakes == Hessian（4e-16）を確認する。テスト: `tests/test_mirt_v6_eh.py`。
  参照値の生成: `validation/r/m3_eh_reference.R`。
- **V11 のシミュレーション設計と mirt `NR` の初期値問題（M3）**: 事前分布なしの 3PL / 4PL 最尤推定では、
  項目が易しすぎ／難しすぎたり傾きが小さかったりして $N(0,1)$ の裾で漸近線が観測できないと、有限標本でも
  境界解（$g\to 0$ や $u\to 1$、情報行列が特異）が生じやすい。さらに 4PL では、mirt 既定の傾き初期値
  （`a = 0.851`）から logit 尺度で `optimizer = "NR"` を回すと初期反復で `logit(g) ≈ -15` に飛び、
  logit 尺度の勾配 $g(1-g)\,\partial Q/\partial g$ が 0 付近で消えるため対数尤度が真に低い境界点に捕捉される。
  許容誤差を緩めずに内点の収束した大域最尤解を照合するため、V11a は $J=15, N=5000$、
  $a\sim\mathrm{lognormal}(0.4,0.2)$、$d\sim U(-1.5,0.5)$、$g\sim U(0.12,0.25)$ とし、V11b は
  $J=12, N=20000$（パターン数は最大 $2^{12}=4096$）、$a\sim\mathrm{lognormal}(0.6,0.15)$、
  $d\sim U(-0.5,0.5)$、$g\sim U(0.10,0.22)$、$u\sim U(0.78,0.90)$ として mirt 側の初期値のみ $a=2.0$ とした
  （flexpyirt は既定の初期値のまま大域解に収束）。両ケースとも `HeywoodWarning` なしで収束し、パラメタは
  ~1e-8（3PL: 5.4e-9、4PL: 7.2e-8）、対数尤度は ~1e-15、Oakes SE は ~1e-7（3PL: 1.1e-8、4PL: 1.9e-7）、
  Hessian 対 mirt Richardson SE は ~6e-4（3PL: 6.8e-5、4PL: 5.6e-4。Richardson の数値微分誤差によるもので、
  flexpyirt 内の Oakes と Hessian は ~1e-11 で一致）、EAP は ~1e-15 で一致した。
  照合テスト: `tests/test_mirt_m3.py`。参照値の生成: `validation/r/m3_reference.R`。
- **GPCM・PCM のパラメタ対応と照合結果（V8、M3）**: mirt の `itemtype = "gpcm"`（および多値データに対する
  `itemtype = "Rasch"`。これは `a1 = 1` 固定・`COV_11` 自由推定の PCM に相当）は、`a1`、`ak0..ak{K-1}`
  （`0..K-1` 固定）、`d0`（`0` 固定）、`d1..d{K-1}`（自由）の列を返す。`validation/r/m3_gpcm_reference.R` は
  これらの固定値を確認したうえで、`a1` → `a`、`d1..d{K-1}` → `d1..d{K-1}` と対応付け、`ak*` と `d0` を除いて
  保存する。照合ケースは 3 件: V8a（`Science` を `0..3` に変換、GPCM、61 点 $[-6,6]$）、V8b（シミュレーション
  GPCM、$J=10, K=4, N=3000$、ステップ順が逆転した項目を含む、61 点 $[-6,6]$）、V8c（生成時の潜在分散 $1.5$ の
  シミュレーション PCM、mirt `itemtype = "Rasch"`、V4/V5 と同じく格子の打ち切りを無視できる 81 点 $[-8,8]$）。
  3 件とも許容誤差より十分に小さく一致した: 項目パラメタは ~1.4e-8（V8c の潜在分散は 6.1e-10）、対数尤度は
  ~3.7e-15、Oakes SE は ~1.3e-8、Hessian 対 mirt Richardson SE は ~1.1e-6（flexpyirt 内の Oakes と
  Hessian は ~1.1e-11）、EAP は ~8.0e-15。
  照合テスト: `tests/test_mirt_m3_gpcm.py`。参照値の生成: `validation/r/m3_gpcm_reference.R`。
- **SQUAREM の照合結果（M3）**: すべての mirt 照合テスト（`tests/test_mirt_m1.py`, `tests/test_mirt_m2.py`,
  `tests/test_mirt_m3.py`, `tests/test_mirt_m3_gpcm.py`, `tests/test_mirt_m3_priors.py`）を
  `BAEM(squarem=False)` と `BAEM(squarem=True)` の両方で実行し、同じ加速なし参照値と照合している。
  全 16 ケースが同一の不動点に許容誤差内で収束し（2PL/GRM/GPCM/PCM/3PL/4PL/FIPC/2 群/欠測/MAP の項目パラメタ最大差
  $\le 2.8\times 10^{-8}$、V2 シミュレーション Rasch の潜在分散差は通常 EM と同じ打ち切り由来の $7.9\times 10^{-5}$）、
  対数尤度（MAP 時は対数事後）は単調非減少で、EM 写像の評価回数を 1.3〜5.0 倍削減した（例:
  `v2_lsat7_rasch` 121 → 24、`v4_twogroup_2pl` 302 → 113、`v8_science_gpcm` 251 → 96、
  `v11_4pl` 531 → 272、`v7_2pl_map` 80 → 35、`v7_3pl_map` 64 → 37）。単体・Hypothesis 単調性・安全装置・評価回数削減テスト:
  `tests/test_m3_squarem.py`。
- **事前分布・MAP と R mirt 1.46 の検証（V7、M3）**: `mirt:::LL.Priors`、`mirt:::DerivativePriors`、
  `mirt:::BL.LL` の調査および R での数値停留・Hessian 検証により、目的関数の一致と mirt 1.46 側の 3 つの実装上の不具合を
  特定した:
  1. **目的関数（`mirt:::LL.Priors`）— DESIGN §4.7 と完全一致**: `norm(mu, sd)` は `dnorm(x, mu, sd, log = TRUE)`、
     `lnorm(mu, sd)` は `dlnorm(x, mu, sd, log = TRUE)`、`expbeta(a, b)` は
     `dbeta(plogis(logit_g), a, b, log = TRUE)` を**自然尺度・logit ヤコビアンなし**で評価する。厳密 MAP 推定値に
     全パラメタを固定して mirt で評価すると、`mirt@Fit$logLik` と `mirt@Fit$logPrior` は flexpyirt と $\le 10^{-14}$
     で一致する。
  2. **mirt 1.46 の `expbeta` 微分バグ**: `mirt:::DerivativePriors`（および C++ `computeDPars`）は、自然尺度の Beta
     微分 $(a-1)/g - (b-1)/(1-g)$ と $-(a-1)/g^2 - (b-1)/(1-g)^2$ に連鎖律係数 $g(1-g)$ を掛けずにそのまま
     **logit 尺度**の勾配・Hessian に加算している。このため `expbeta` では `optimizer = "NR"` が収束せず、勾配ベースの最適化
     （`BFGS`, `L-BFGS-B`, `nlminb`）は `logLik + logPrior` が真に低い非停留点（V7c では差 `4.89`、`max |Δg| = 0.095`）
     で停止し、mirt の `SE.type = "Oakes"` も `g_se` を約 10 分の 1 に過小評価する。
  3. **mirt 1.46 の `lnorm` Hessian 符号バグ**: `lnorm` の勾配は正確（そのため `NR` は ~1e-8 で厳密な MAP 推定値に収束する）
     だが、`DerivativePriors` / `computeDPars` の 2 階微分第 3 項の符号が逆（`+(log(a)-mu)/(a^2*s^2)` のところが
     `-(log(a)-mu)/(a^2*s^2)`）になっており、mirt の `Oakes` SE は真の事後 Hessian SE から約 5% ずれる（符号反転式とは
     `8.3e-10` で一致することを確認）。一方 `norm` 事前分布は勾配・Hessian とも正確で、`Oakes` SE は真の事後 Hessian SE と
     `9.6e-10` で一致する。
  4. **`SE.type = "Richardson"` は事前分布を含めない**: `mirt:::BL.LL` は `LL.Priors` を呼ばず周辺対数尤度のみを計算する
     ため、mirt の Richardson SE は**尤度のみ**の情報行列 $-\nabla^2\ell(\hat\eta_{\text{MAP}})$ に一致する（~1e-8 で確認）。

  2〜4 は mirt 1.49 で直っており、V7a と V7b は flexpyirt の SE を mirt の Oakes・Richardson の SE と比べる。

  以上を踏まえ、3 件の V7 ケース（$J=15, N=1000$、61 点 $[-6,6]$）を `tests/test_mirt_m3_priors.py` で照合する
  （参照値生成: `validation/r/m3_priors_reference.R`）:
  - **V7a（`v7_2pl_map`）**: 2PL、$a\sim\mathrm{NormalPrior}(1.2, 0.5)$、$d\sim\mathrm{NormalPrior}(0, 2)$。mirt
    （`NR`, `SE.type = "Oakes"`）と直接照合し、`loglik` 相対差 `3.0e-13`、`log_posterior` 相対差 `5.1e-15`、
    パラメタ `8.0e-9`、Oakes SE 対 mirt Oakes `3.4e-9`、Oakes 対 Hessian `1.2e-12`、EAP `6.4e-15`
    （mirt Richardson は $\hat\eta_{\text{MAP}}$ での flexpyirt 尤度のみ Hessian と一致することを確認）。
  - **V7b（`v7_2pl_lnorm_map`）**: 2PL、$a\sim\mathrm{LogNormalPrior}(0.2, 0.3)$、$d\sim\mathrm{NormalPrior}(0, 2)$。
    `loglik`（`4.0e-13`）、`log_posterior`（`1.4e-14`）、パラメタ（`2.6e-9`）、EAP（`7.1e-15`）は mirt（`NR`）と直接照合し、
    Oakes / Hessian SE は R で求めた厳密な事後 Hessian と照合（`1.8e-9`、Oakes 対 Hessian `2.3e-12`）。
  - **V7c（`v7_3pl_map`）**: 3PL、$a\sim\mathrm{LogNormalPrior}(0.2, 0.3)$、$d\sim\mathrm{NormalPrior}(0, 2)$、
    $g\sim\mathrm{Beta}(5, 17)$（mirt の `expbeta`）。R 上で mirt の厳密な目的関数 `logLik + logPrior` を最大化し
    （`max |grad| = 5.1e-13`、`mirt(..., pars = sv_fixed)` で `8.9e-15` まで相互検証、EAP は mirt の `fscores`）、
    `loglik` 相対差 `2.5e-13`、`log_posterior` 相対差 `8.1e-16`、パラメタ `2.9e-9`、Oakes / Hessian SE `5.7e-9`
    （Oakes 対 Hessian `5.7e-12`）、EAP `6.0e-15` で一致した。
  単体テスト（scipy `log_pdf` 照合、自動微分ガード、固定パラメタの事前分布無視、共有 `free_id` の重複なし、表編集、AIC/BIC 警告）:
  `tests/test_m3_priors.py`。
- **表示用 IRT パラメタ化とデルタ法 SE（V12、M4）**: mirt 1.46.1 の
  `coef(m, IRTpars = TRUE, printSE = TRUE)` は傾き・切片パラメタを $b = -d/a$（2PL / Rasch）、
  $b_k = -d_k/a$（GRM / `graded`）、ステップ困難度 $b_k = -(d_k - d_{k-1})/a$（$d_0 = 0$、GPCM / PCM）
  へ変換しており、flexpyirt の `FitResult.items` の定義と完全に一致する。一方で
  `mirt:::mirt2traditional` の `cls == "gpcm"` 分岐を調べたところ、mirt 1.46.1 には **GPCM の `b1_se` のみ**
  に影響する 1 つずれ（off-by-one）添字バグがあることが判明した:
  - `delta_index[[nfact + 1L]]` が `c(which.a, ncat + nfact + 2L)`（`d0` を含む `opar` 中の `a1` と `d1` の位置）で
    上書きされるのに対し、`fns` 内で返す `ret` は `d0` を除いているため `b1` は `ncat + nfact + 1L`、`b2` は
    `ncat + nfact + 2L` に置かれる。
  - その結果 `ret[index[2]]` は `b1 = -d1/a` ではなく `b2 = -(d2 - d1)/a` を取り出して `(a, d1)` のみで微分
    （`d2` 固定）するため、真の勾配 $(d_1/a^2,\, -1/a)$ ではなく $((d_2 - d_1)/a^2,\, 1/a)$ を使ってしまう
    （R 上で mirt の生 `b1_se` がこのバグ式と `< 1e-9` で一致し、`Science` では最大 268% ずれることを確認）。
  - mirt の `gpcm` 出力における点推定値 `b1..b{K-1}` と `b2_se..b{K-1}_se` は正確である（`vcov(m)` からの厳密計算と
    `< 1e-9` で一致）。PCM（`a = 1` 固定）では `a` の項が 0 で $|\partial b_2/\partial d_1| = 1 = |\partial b_1/\partial d_1|$
    となるためバグが相殺し、`b1_se..b3_se` すべて正確になる。

  以上を踏まえ、6 件のケースを `tests/test_mirt_m4_irtpars.py` で通常 EM と SQUAREM の両方で照合する
  （参照値生成: `validation/r/m4_irtpars_reference.R` → `tests/reference/v12_irtpars.json`、
  `optimizer = "NR"`, `accelerate = "none"`, `TOL = 1e-10`, `SE.type = "Oakes"`）:
  - **V12a（`lsat7_2pl`、2PL、61 点 $[-6,6]$）**: `loglik` 相対差 `3.4e-16`、`max |Δb| = 1.4e-8`、
    `b_se` 相対差 `1.5e-8`。
  - **V12b（`lsat7_rasch`、Rasch、61 点 $[-6,6]$）**: `loglik` 相対差 `3.1e-15`、`max |Δb| = 1.1e-7`、
    `b_se`（`= d_se`）相対差 `6.9e-8`。
  - **V12c（`science_grm`、GRM 0..3、61 点 $[-6,6]$）**: `loglik` 相対差 `3.7e-15`、
    `max |Δbk| = 2.7e-8`、`bk_se` 相対差 `1.1e-8`。
  - **V12d（`science_gpcm`、GPCM 0..3、61 点 $[-6,6]$）**: `loglik` 相対差 `3.1e-15`、
    `max |Δbk| = 1.5e-9`、`b2_se` / `b3_se` は mirt `IRTpars` と直接照合で相対差 `9.7e-10`、`b1_se` は
    R の `vcov(m)` による厳密デルタ法 SE と照合で相対差 `9.3e-10`。
  - **V12e（`science_pcm`、PCM 0..3、81 点 $[-8,8]$）**: `loglik` 相対差 `8.4e-16`、
    `max |Δbk| = 2.3e-9`、`bk_se`（3 列とも mirt `IRTpars` と直接照合）相対差 `3.4e-10`。
  - **V12f（`mg_2pl`、2 群 2PL、アンカー 4 項目、焦点群自由、81 点 $[-8,8]$）**: `loglik` 相対差 `1.1e-15`、
    `max |Δb| = 7.3e-9`、`b_se` 相対差 `1.5e-8`。
  単体テスト（解析式照合、固定パラメタ、`se=None`、非正定値 `vcov`、部分等値、混在モデル、`summary()`、`_repr_html_()`）:
  `tests/test_m4_result.py`。
- **EAP の照合**: 推定値の差が EAP に伝播しないよう、全パラメタを mirt の推定値に固定して
  （ParameterTable の `free=False`）スコアリングだけを照合する。許容誤差 1e-5。
- **能力値スコアリング: MAP・ML・WLE（V13、M4）**: mirt 1.46.1 の `mirt:::fscores.internal`、`mirt:::MAP`、
  `mirt:::ML`、`mirt:::WLE`、`mirt:::MAP.mirt`、`mirt:::WLE.mirt` を調査し、以下を確認した:
  - **範囲（境界）**: `theta_lim` は EAP の求積格子（および MAP / ML / WLE の EAP 初期値）に使われ、
    MAP・ML・WLE 本体は `[-max_theta, max_theta]`（既定 `max_theta = 20`）上で最適化する。
  - **目的関数と SE（既定 `expected.info = FALSE`）**: MAP は連続な正規潜在分布を事前分布とする
    $\log L(\theta\mid y) + \log\phi(\theta;\mu_g,\sigma_g^2)$、ML は $\log L(\theta\mid y)$、WLE は
    $\log L(\theta\mid y) + \tfrac{1}{2}\log I(\theta)$（$I(\theta)$ は観測項目の Fisher テスト情報量。
    Warm の方程式 $\partial\log L/\partial\theta + I'(\theta)/(2I(\theta)) = 0$ および Firth の Jeffreys
    事前分布と一致）を最大化する。3 手法とも mirt 既定の SE は最適点における負の目的関数の `nlm()` Hessian
    の逆平方根（観測曲率。`response.pattern` なしで `expected.info = TRUE` にすると $I(\hat\theta)^{-1/2}$
    へ切り替わり、短いテストや極端パターンで差が出る。mirt 1.46.1 では `response.pattern` 経由で
    `expected.info` が引き継がれない）。
  - **極端パターンと mirt 1.46.1 の不具合**: ML では全観測項目が最低／最高カテゴリなら `-Inf` / `+Inf`
    （SE は `NA`）、全欠測は `NA` / `NA`。mirt 1.46.1 で 2 つの境界での挙動を確認した: (a) 3PL の低得点パターンで
    $\log L(\theta)$ の上限が $-\infty$ にある場合、`nlm` の有限差分 Hessian が $\le 0$（`SE = NA`）に
    なると `mirt:::ML` が `SEest > 30` 判定をすり抜けて `-Inf` ではなく有限値 `F1 ≈ -17`（`SE = NA`）を
    返す（`v11_3pl` の 3,790 パターン中 31 件。`mirt:::ML` で SE が NaN になる分岐が `SEest > 30` →
    `±Inf` の変換を飛ばすことをソースで確認）。(b) 欠測データでは、最終項目が欠測の極端パターンの一部が
    `±Inf` ではなく `max_theta = 20`（`F1 ≈ 20`, `SE = NA`）に張り付く（挙動は観測したが、原因とした
    `fscores.internal` の欠測数の数え方は mirt の R ソースで該当箇所を確認できなかったため、説明は未確認と
    する）。どちらも V13 の照合には使っていない。flexpyirt はこれらを正しく検出し
    `±inf` と SE `NaN` を返す。これとは別に、3PL の二峰性パターンで厳密に凹な内部の局所最頻値 $\hat\theta$
    （$\mathrm{SE} \le 30$）の対数尤度より下側漸近線 $\lim_{\theta\to-\infty}\log L(\theta)$ が厳密に大きい場合、
    `mirt:::ML` の EAP 出発の局所 `nlm()` 探索は内部の局所最頻値で停止して有限値 `(F1, SE_F1)` を返すのに対し、
    flexpyirt は $f(\hat\theta)$ を $f(\pm 20)$ と比較して真の大域上限である `(-inf, NaN)`（本来の最尤推定）を
    意図的に返す。`v11_3pl` の全 3,790 ユニークパターン中 **25 パターン** でこの差異が生じる（V13d のシード付き
    抽出には含まれておらず、`tests/test_mirt_m4_scoring.py` でパターン index 1285 を直接検証している）。全欠測行については、mirt が全手法で `NA` に落とすのに対し、flexpyirt では
    ベイズ手法（EAP・MAP・PV）は事前分布、尤度のみの手法（ML・WLE）は `(NaN, NaN)` を返す。

  全パラメタを mirt の推定値に固定して 6 ケースを `tests/test_mirt_m4_scoring.py` で照合した
  （参照値生成: `validation/r/m4_scoring_reference.R` → `tests/reference/v13_fscores.json`、
  `optimizer = "NR"`, `accelerate = "none"`, `TOL = 1e-10`。許容誤差は $\theta$ 絶対 `1e-4`・SE 相対 `1e-3`、
  `-inf`/`+inf`/`NaN` は厳密一致。残る ~`1e-6`–`2e-4` の差は `nlm` の有限差分勾配・Hessian 由来）:
  - **V13a（`lsat7_2pl`、2PL、32 パターン、61 点 $[-6,6]$）**: `loglik` 相対差 `5.1e-16`、
    MAP $\theta$ `2.2e-6` / SE 相対 `1.8e-5`、ML $\theta$ `1.5e-6` / SE 相対 `4.1e-5`（`±inf` 2 件）、
    WLE $\theta$ `2.1e-6` / SE 相対 `5.1e-5`。
  - **V13b（`science_grm`、GRM 0..3、90 パターン、61 点 $[-6,6]$）**: `loglik` 相対差 `3.7e-15`、
    MAP $\theta$ `3.0e-6` / SE 相対 `3.6e-5`、ML $\theta$ `2.5e-6` / SE 相対 `8.7e-5`（`±inf` 2 件）、
    WLE $\theta$ `2.8e-6` / SE 相対 `1.5e-4`。
  - **V13c（`science_gpcm`、GPCM 0..3、90 パターン、61 点 $[-6,6]$）**: `loglik` 相対差 `2.8e-15`、
    MAP $\theta$ `2.2e-6` / SE 相対 `4.1e-5`、ML $\theta$ `2.0e-6` / SE 相対 `8.8e-5`（`±inf` 2 件）、
    WLE $\theta$ `2.5e-6` / SE 相対 `1.2e-4`。
  - **V13d（`v11_3pl`、3PL、112 パターン、61 点 $[-6,6]$）**: `loglik` 相対差 `1.5e-15`、
    MAP $\theta$ `3.8e-6` / SE 相対 `7.4e-5`、ML $\theta$ `5.8e-6` / SE 相対 `2.1e-4`（低得点発散を含む `±inf` 20 件）、
    WLE $\theta$ `3.2e-6` / SE 相対 `1.9e-4`。
  - **V13e（`twogroup_2pl`、2 群 2PL、ref/focal 計 104 パターン、81 点 $[-8,8]$）**:
    `loglik` 相対差 `1.9e-15`、MAP $\theta$ `2.9e-6` / SE 相対 `5.1e-5`、ML $\theta$ `2.6e-6` / SE 相対 `8.7e-5`
    （`±inf` 4 件）、WLE $\theta$ `3.3e-6` / SE 相対 `1.6e-4`。
  - **V13f（`missing_2pl`、15% MCAR 欠測 2PL、88 パターン、61 点 $[-6,6]$）**:
    `loglik` 相対差 `7.4e-16`、MAP $\theta$ `2.0e-6` / SE 相対 `4.6e-5`、ML $\theta$ `1.4e-6` / SE 相対 `1.1e-4`
    （`±inf` 8 件）、WLE $\theta$ `2.0e-6` / SE 相対 `1.5e-4`。
  Plausible values（`method="PV"`。$D > 1$ は `tests/test_mirt_m4_mirt.py`、DESIGN §15.42）は `tests/test_m4_scoring.py` で統計的に検証する（同一 `key` の再現性、
  同一パターンの回答者間での独立性、標本平均・標準偏差がモンテカルロ誤差内で EAP と事後 SD に一致すること）。
  あわせて平坦事前分布 MAP $\approx$ ML、全 7 項目モデルでの WLE 停留条件、極端パターン、多母集団、欠測、入力検証を
  単体テストで確認している。
- **多母集団の 2 次元 MIRT（V21、M4）**: シミュレーション 2 ケース（1,500 人 × 2 群。アンカー q01–q03 / q07–q09 の単純構造と、
  q07 が交差負荷しアンカーが q01–q03 / q08–q10 のもの）。焦点群の平均・分散は自由、相関は両群で自由、$[-9, 9]$ 上の次元あたり
  81 点（`validation/r/m4_mirt_multigroup_reference.R` → `tests/reference/v21_mirt_multigroup.json`、`NR`、
  `TOL = 1e-10`）。推定値と SE はすべて 2e-8 以内、対数尤度は 4e-9 以内で一致し
  （実測。許容誤差は `1e-4`、SE は相対 `1e-3`）、mirt の推定値でのスコアは 1e-7 未満。#307 までは格子が $[-6, 6]$ で、1 つの因子の
  焦点群の平均・分散とその傾きを比較から外していた: flexpyirt の解の方が 3.2e-5 高く、mirt の推定値でのスコアが 0.035 / 0.018 で、
  mirt が尾根の手前で止まると解釈していた（issue #20 の 13）。原因は、分散 1.6 の密度を $\pm6$ で切っていたことだった。mirt は潜在分布の
  モーメントを閉じた式で更新し、これは切った密度の尤度を最大にしない。同じ範囲で点を増やしても差は縮まらない。
  Oakes と直接 Hessian の一致、EM と SQUAREM の単調性、スコアリングと JSON の往復保存も確認する。テスト:
  `tests/test_mirt_m4_multigroup.py`。
- **S-X2 項目適合度（V15、M5）**: 既存の参照値を再利用した 6 ケース（Science の V3 GRM と V8 GPCM、潜在分散が自由な
  V8 PCM、V11 3PL、8 項目を固定した V5 FIPC 2PL、および `mincell = 3` の V3）。mirt は参照値の推定値で、各パラメタの
  `est` フラグを保ったまま（自由パラメタを自由度から引くため）`TOL = NaN` とし、推定と同じ格子で
  `itemfit(m, fit_stats = "S_X2")` を計算する（mirt 1.48、`validation/r/m5_itemfit_reference.R` →
  `tests/reference/v15_sx2.json`）。flexpyirt はデータを推定し直す: 自由度はすべてのケースで一致し、S-X2 は相対 `2.2e-8`、
  p 値は `1.3e-8` で一致（推定値自体の一致の水準）。単体テストで Lord–Wingersky 漸化式を全パターン列挙と比べ、期待度数の行が
  条件付き確率であることを確認する。テスト: `tests/test_mirt_m5_itemfit.py`。多母集団（DESIGN §15.45）: mirt の群ごとの
  `itemfit()` を、V4 の 2 群 2PL では mirt の推定値で（`multipleGroup(TOL = NaN)` でも EM が 1 ステップ進むので、すべての
  パラメタを固定して推定してから各 `est` フラグを戻す）、Science（GRM）を行の偶奇で 2 群に分けすべての項目を等値・焦点群の
  平均と分散を自由にしたものでも計算する（`validation/r/m5_itemfit_multigroup_reference.R` →
  `tests/reference/v15_sx2_multigroup.json`）。Science では mirt の項目パラメタが約 2e-4 収束しきらない（flexpyirt の
  対数尤度のほうが高い）ので、flexpyirt を mirt の推定値で評価する。両ケースの両群で自由度は一致し、S-X2 は相対 `1e-6`
  以内。テスト: `tests/test_mirt_m5_itemfit_multigroup.py`。
- **確認的多次元モデルの $M_2$ / $M_2^*$ と S-X2（V39、M6。DESIGN §16.19）**: V14 の 4 モデル（2D 2PL 単純構造、
  `q07` が交差負荷する 2D 2PL、2D GRM $K=4$、3D 2PL。自由な相関は 2D で 1 つ、3D で 3 つ）を、mirt 1.48 で V14 の
  推定値に置き、すべての `est` フラグを保ったまま `TOL = NaN` で作り直し、`M2()` と `itemfit(fit_stats = "S_X2")` を
  推定時の直積格子（$[-6,6]$ 上の $31^2$ と $15^3$ ノード。どちらの関数も推定時の格子を読まないので明示的に渡す）で
  評価した（`validation/r/m6_fit_multidim_reference.R` → `tests/reference/v39_fit_multidim.json`）。ケース、R スクリプト、
  参照ファイルが別なので、V15 / V18 の拡張ではなく新しい ID とした。テスト: `tests/test_mirt_m6_fit_multidim.py`
  （slow tier。2D 単純構造の S-X2 の比較と、拒否するモデル構造のテストだけ fast tier）と、単体テスト `tests/test_m6_fit_multidim.py`（直積格子上の
  S-X2 の期待表・$\pi_2$・$\Xi_2$ を全反応パターンの列挙と比較、$\Delta_2$ の相関の列を中心差分と比較）。
  - **S-X2**: 4 モデルのすべての項目（および `mincell = 3` の GRM）で自由度が一致。mirt の推定値では S-X2 が相対
    `2.7e-14`、p 値が `1.2e-14` で一致。既定の初期値から再推定すると S-X2 が `1.2e-7`、p 値が `5.0e-8`（推定値どうしが
    一致する水準で、3D のケースが最大）。`collapseCells` の移植はそのまま使っており、セルの併合と求積に違いは
    見つからなかった。
  - **$M_2$（1.48.5 までの mirt の流儀）**（1.49 からは `M2()` もこの列を含み、V39 は既定の値を直接比べる）: mirt の `M2()` は $\Delta_2$ を作るときに `GroupPars` の `est` フラグを `FALSE` にする
    ので、自由な相関は $df$ では引かれるのに $\Delta_2$ に列を持たない（V18 の `rasch_free_var` と同じ）。
    `_latent_in_delta=False` にすると、flexpyirt は mirt の生の $M_2$ を、mirt の推定値で相対 `7.4e-13`、再推定で
    `1.9e-8` で再現する。$df$ は一致し、SRMSR は `1.5e-14` / `3.4e-8`、TLI / CFI（2 値の 3 ケース）は `4.5e-9` で
    一致する。R スクリプトでも mirt の部品（`dP`、`buildXi2els`）から mirt の値を計算し直し、`1e-10` で一致することを
    確認している。
  - **$M_2$（flexpyirt の既定）**（すべての自由パラメタを $\Delta_2$ に入れる）: 自由な相関ごとに解析的な列を 1 つ
    加えた R の厳密な計算（R の中で、正規化した事前分布の中心差分と照合）と比較し、mirt の推定値で `2.5e-13`、再推定で
    `5.3e-9`。既定の値は mirt の生の値より、相対で `4.7e-5`（2D 単純構造）、`2.8e-7`（2D 交差負荷）、`2.5e-4`
    （2D GRM）、`6.9e-4`（3D）だけ小さい。
  - **数値計算上の注意**: GRM では、項目得点の周辺モーメントのもとでの $\Delta_2$ は条件が悪い。項目の微分を中心差分
    （刻み $10^{-6}$、誤差 $\sim10^{-10}$）で求めると $M_2$ が相対 `4e-6` ずれるので、R の参照値では項目の列に mirt の
    解析的な `dP`（2PL と graded では正しい）を使い、flexpyirt は自動微分を使う。
  - **照合していない範囲**: 多母集団の多次元モデルの S-X2（V21 の構成。`SpecificationError` のまま。双因子・two-tier
    では両方の統計量が同じ。多母集団の $M_2$ は V42）、多次元モデルでの 3PL / GPCM / 名義項目（項目カーネルは V18 / V15 で照合済みで、単体テストは 2PL + GRM の
    混合モデルを扱うが、mirt との比較はない）、mirt の既定以外の格子。
- **多母集団・欠測データ・MAP 推定の $M_2^*$（V42、M6、#76。DESIGN §16.23）**: mirt で推定した 6 つの
  シミュレーションケース（`multipleGroup()` / `mirt()`、`TOL = 1e-10`、$[-8,8]$ の 81 点、2 因子は次元ごとに 41 点。
  `validation/r/m6_m2_groups_missing_map_reference.R` → `tests/reference/v42_m2_groups_missing_map.json`）:
  `twogroup_2pl`（2PL、$J=6$、700 / 300、項目 1–3 を群間で等値、焦点群の平均と分散は自由）、`twogroup_2pl_missing`
  （同じ設計で 15% MCAR）、`twogroup_grm`（GRM $K=3$、$J=5$、500 / 500、全項目等値）、`twogroup_2d`（2 因子 2PL、
  $J=8$、600 / 400、全項目等値、焦点群の平均・分散・相関は自由）、`missing_2pl`（2PL、$J=7$、$N=800$、20% MCAR）、
  `map_2pl`（2PL、$J=6$、$N=250$、$a$ に `lnorm(0, 0.5)`、$d$ に `norm(0, 2)`）。mirt の `M2()` を生の参照値とする。
  R スクリプトは DESIGN §16.23 の式を R で独立に書いた `exact`（すべての自由パラメタについての中心差分の $\Delta$ で、
  群の行を $\sqrt{N_g/N}$ 倍、群ごとの mirt の `buildXi2els` を $N_gN_{ab}/(N_aN_b)$ で再尺度化、多母集団の独立モデル）も
  計算し、同じコードを mirt の流儀にしたものが mirt の生の $M_2$ を再現することを R の中で確かめる。テスト:
  `tests/test_mirt_m6_m2_groups.py`（slow 層）と `tests/test_m5_m2.py` の単体テスト。
  - **mirt の推定値で**、flexpyirt の既定の値は `exact` と、2 値のケースすべてで相対 `5.5e-10`、GRM で `3.8e-7`
    （V39 と同じく R の参照値の中心差分の誤差）以内で一致し、$df$ は同一、TLI / CFI は `1.1e-10`、群ごとの SRMSR は mirt の値と
    `7.8e-15` 以内。`_mirt_convention=True` と `_latent_in_delta=False` では mirt の生の $M_2$ を `1.8e-14`、TLI / CFI を
    `9.4e-8`（mirt は帰無モデルを EM で推定する）以内で再現する。
  - **flexpyirt で推定し直すと**、対数尤度（MAP では対数事後）は mirt と `6.1e-10`、$M_2$ は `exact` と `3.0e-5`
    以内（推定値の一致は約 `1e-5`）。
  - **mirt と厳密な統計量の差**（1.48.5 まで。1.49 からは全ケースで `exact` と 4e-8 以内で一致し、R スクリプトが
    それを確かめ、テストは既定の値を mirt と直接比べる）: mirt の値は `twogroup_2pl` と `twogroup_2d` で `0.45%`・`0.37%`（群の行の重みなし、
    潜在分布の列なし）、`twogroup_grm` で `2.6%`（潜在分布の列）、`missing_2pl` と `twogroup_2pl_missing` で `5.8%`・
    `18.3%`（`N.ratio` の重み付け）大きく、`map_2pl` では同一（mirt も flexpyirt も事前分布を使わない）。
  - **シミュレーションによる較正**（mirt との比較ではない。作業用スクリプトで実行し、ここと slow 層の単体テスト
    `test_m2_with_mcar_missing_follows_chi2_at_true_parameters` に要約）: 2PL、$J=6$、$N=600$、真値で 1000 反復
    （$df=21$）。全項目 30% の MCAR では厳密な統計量の平均 `20.86 ± 0.21`、分散 `42.9`（42）、.05 での棄却率 5.3%
    （KS $p=0.84$）、mirt の重み付けでは平均 `19.12`（KS $p=10^{-12}$）。項目ごとに異なる MCAR 率（0, 0, 10, 40, 60, 70%）
    では `20.86 ± 0.21`、5.6%（KS $p=0.12$）に対し、mirt は `19.90`、分散 `59.6`（KS $p=10^{-14}$）。推定したパラメタでは
    （$df=9$、とくに断らなければ 400 反復）: 欠測なし `9.22 ± 0.22`
    （棄却率 6.0%、KS $p=0.63$）、30% MCAR `9.04 ± 0.20`、4.8%（KS $p=0.61$）で mirt の重み付けは `8.94`、異なる率では
    `9.19 ± 0.22`、6.0%（KS $p=0.64$）に対し mirt は `7.17`、1.5%（KS $p=5\times10^{-17}$）、異なる率で $N=2000$（300 反復）
    では `8.92 ± 0.24`、4.7%（KS $p=0.82$）に対し mirt は `6.81` で棄却なし（KS $p=4\times10^{-14}$）。全項目等値で焦点群の平均・分散が自由な 900 / 150 の 2 群（400 反復、$df=28$）: 平均
    `28.17`、棄却率 5.5%（KS $p=0.29$）。mirt の流儀では `26.72`（KS $p=0.004$）。
  - **照合していない範囲**: 多母集団の `DavidianCurve`（エラー）、多値の帰無モデル（TLI / CFI は `NaN` のまま。§16.3）、
    MCAR でない MAR（統計量に参照分布がない。文書に記載）。
- **確認的 2–3 次元 MIRT（V14, M4）**: 4 つのシミュレーションケースを `tests/test_mirt_m4_mirt.py` で照合した
  （通常 EM・SQUAREM の双方で通過。参照値生成: `validation/r/m4_mirt_reference.R` →
  `tests/reference/v14_mirt2d.json`、`accelerate = "none"`, `TOL = 1e-10`, `SE.type = "Oakes"`、
  求積格子は mirt の既定直積格子 $[-6, 6]$ 上で 2 次元 $31^2 = 961$ 点・3 次元 $15^3 = 3{,}375$ 点）。
  2 次元の 3 ケースは `optimizer = "NR"`、3 次元ケースは mirt の `NR` が 3,375 点上の 3 次元 `GroupPars` で
  数値 Hessian により極端に遅くなるため `optimizer = "BFGS"`（`control = list(reltol = 1e-13, maxit = 500L)`）を
  用いた。全 4 ケースで `flexpyirt.loglik >= fixed_at_mirt.loglik`、EM / SQUAREM の厳密な単調性
  （SQUAREM により EM 写像評価回数は 2.2–2.8 倍削減）、および Oakes と直接 Hessian の一致
  （相対 $\le 1.2\times 10^{-14}$）を確認した:
  - **V14a（`mirt2d_2pl_simple`、2 次元 2PL、$J=12, N=2000$、`F1=1-6`, `F2=7-12`, $\rho=0.5$、$31^2$ 点）**:
    `loglik` 相対 `2.1e-15`、項目パラメタ `3.3e-9`、`cor_12` `1.0e-8`、項目 Oakes SE 相対 `3.7e-9`、
    `cor_12_se` 相対 `1.1e-8`、Oakes 対 Hessian `7.5e-15`、EAP $\theta$ `7.3e-15` / SD `8.0e-15`。
  - **V14b（`mirt2d_2pl_cross`、交差負荷 `q07` つき 2 次元 2PL、$J=12, N=2500$, $\rho=0.45$、$31^2$ 点）**:
    `loglik` 相対 `1.8e-15`、項目パラメタ `4.0e-9`、`cor_12` `7.3e-9`、項目 Oakes SE 相対 `4.9e-9`、
    `cor_12_se` 相対 `2.9e-9`、Oakes 対 Hessian `5.6e-15`、EAP $\theta$ `6.9e-15` / SD `7.0e-15`。
  - **V14c（`mirt2d_grm`、2 次元 GRM $K=4$、$J=10, N=2000$、`F1=1-5`, `F2=6-10`, $\rho=0.55$、$31^2$ 点）**:
    `loglik` 相対 `1.7e-15`、項目パラメタ `2.0e-9`、`cor_12` `4.6e-9`、項目 Oakes SE 相対 `2.2e-9`、
    `cor_12_se` 相対 `3.0e-9`、Oakes 対 Hessian `4.4e-15`、EAP $\theta$ `8.0e-15` / SD `1.2e-14`。
  - **V14d（`mirt3d_2pl`、3 次元 2PL、$J=9, N=2000$、`F1=1-3`, `F2=4-6`, `F3=7-9`, $\rho=(0.45, 0.25, 0.50)$、$15^3$ 点）**:
    `loglik` 相対 `4.7e-15`、項目パラメタ `1.9e-8`、相関 `4.9e-8`、項目 Oakes SE 相対 `9.0e-7`、
    相関 Oakes SE 相対 `7.3e-5`（mirt の 3 次元有限差分 Oakes ステップ由来。flexpyirt の Oakes 対 Hessian は
    `1.2e-14`）、EAP $\theta$ `1.1e-14` / SD `1.1e-14`。
  - **MAP（4 ケースすべて）**: 全パラメタを mirt の V14 推定値に固定し、EAP のパターンと、それを 3 項目欠測にした
    20 パターン（ケースあたり 220 パターン。mirt 1.48、`validation/r/m4_mirt_map_reference.R` →
    `tests/reference/v14_mirt_map.json`）で `fscores(method = "MAP")` と比較: $\theta$ は `4.3e-6`、SE は相対 `3.8e-5`
    以内で一致（mirt の `nlm` の許容誤差の水準。許容誤差は `1e-4` / `1e-3`）。
  - **ML と WLE（4 ケースすべて）**: MAP と同じ設定に、全最低・全最高と 1 因子だけ極端なパターンを加えた（ケースあたり 223
    パターン。`validation/r/m4_mirt_mlwle_reference.R` → `tests/reference/v14_mirt_mlwle.json`）。WLE は 892 行すべてで一致
    （$\theta$ `5.0e-6`、SE 相対 `1.7e-4`）。ML は両者とも内点の 644 行で一致（$\theta$ `6.5e-6`、SE `1.2e-4`）。mirt が
    ある次元で `±Inf` を返す 242 行では flexpyirt も同じ符号の無限大を返し、mirt が発散する次元を ±20 近くで SE 0 として
    止める 22 行では flexpyirt は符号付きの無限大を返す（DESIGN §15.41）。
  単体テスト（カーネル・多変量正規重みと正定値性ガード・直積格子形状・2 次元 Rasch / 混在 / 事前分布 / 固定・
  Oakes == Hessian == 参照 Oakes・識別性と仕様エラー）: `tests/test_m4_mirt.py`。
- 照合テスト: `tests/test_mirt_m1.py`（V1, V2, V10）。参照値の生成: `validation/r/m1_reference.R`。
- **項目をまたぐ等値制約（V16、M5）**: mirt の `CONSTRAIN`（`optimizer = "NR"`、`TOL = 1e-10`）。V16a: LSAT7 の
  2PL で全項目共通の傾き（$N(0,1)$、$[-6,6]$ の 61 点）。V16b: シミュレーション $N=2500$、項目 1–6 が 2PL・7–10 が
  3 カテゴリの graded で、2PL と graded にまたがる共通傾き（1, 2, 7）、項目 3・4 の共通切片、8–10 の共通傾き、9・10 の
  共通 `d1`。V16c: 各 1500 人の 2 群、アンカー q01–q05 は群間等値、q06–q10 の傾きは各群の中で共通、焦点群の平均と分散を
  自由推定（$[-8,8]$ の 81 点）。いずれも mirt と一致（通常の EM・SQUAREM とも）: パラメタ $2.1\times10^{-8}$、
  対数尤度 $4\times10^{-11}$、Oakes SE（相対）$1.3\times10^{-8}$、Hessian と mirt Richardson SE $2.9\times10^{-8}$、
  flexpyirt の Oakes と Hessian $5\times10^{-15}$。自由パラメタ数は mirt の `nest` と一致。テスト:
  `tests/test_mirt_m5_equal_items.py`。参照値生成: `validation/r/m5_equal_items_reference.R`。
- **尤度比検定による DIF（V17、M5）**: V4 のデータで mirt の `DIF()`（`optimizer = "NR"`、`TOL = 1e-10`、基準モデルと
  すべての再推定で $[-8,8]$ の 81 点）。アンカーつきモデル（q01–q05 を等値、焦点群の平均と分散を自由）からの
  `scheme = "add"`（q06–q15 の `a1`+`d` と `d`）と、完全不変モデルからの `scheme = "drop"`（全項目の `a1`+`d`）。mirt は
  情報量規準を（どちらの方式でも）項目を自由にしたモデル − 制約したモデルで報告し、p 値は既定で Holm 補正
  （`p.adjust = "holm"`）。mirt の `p` は `1 - pchisq(...)` なので非常に大きな $X^2$ では厳密に 0（flexpyirt は生存関数）。
  一致（通常の EM・SQUAREM とも）: $X^2$ と AIC/SABIC/HQ/BIC の差 $2.2\times10^{-11}$、`p`・`adj_p` $3\times10^{-11}$。
  テスト: `tests/test_mirt_m5_dif.py`。参照値生成: `validation/r/m5_dif_reference.R`。
- **M2 / M2* 限定情報の適合度（V18、M5）**: $[-6,6]$ の 61 点上の 6 ケース（`validation/r/m5_m2_reference.R` →
  `tests/reference/v18_m2.json`、mirt 1.46.1）: `lsat7_2pl`（V1）、`sim_2pl`（V1）、`threepl`（V11 3PL）、
  `rasch_free_var`（V2 潜在分散自由の Rasch）、`grm_sim`（GRM $K=3, J=10, N=2000$）、`gpcm_sim`
  （GPCM $K=4, J=8, N=2000$）。mirt 1.46.1 の `M2()` との照合で、mirt 側の 4 つの相違・不具合を確認した（すべて R で検証済み）:
  1. **$\Delta_2$ から自由な潜在分布パラメタを除外**: mirt は `M2()` 内で `GroupPars` の `est` を `FALSE` に強制する一方、
     `df` からは引いている。flexpyirt は Maydeu-Olivares & Joe (2005, 2006) に従い既定ですべての自由パラメタを
     $\Delta_2$ に含める。内部の `_m2.m2_statistic(..., _latent_in_delta=False)` は mirt の `rasch_free_var` の値を再現する
     （mirt の推定値で `M2` 相対 `9.7e-16`、`SRMSR` `4.9e-17`、`TLI` `1.6e-9`）。既定（`True`）は潜在分布を含めた厳密な R 参照値と
     一致し（mirt の推定値で `M2` 相対 `1.0e-12`、再推定では $[-6,6]$ での $7.9\times10^{-5}$ の分散差により `9.5e-6`）、
     mirt の `M2` とは `0.035` 異なる。
  2. **3PL/4PL での `dP("dich")` の不具合**: `dich` の `mirt:::dP` は `(a1, d)` に $(u-g)\sigma(1-\sigma)$
     ではなく 2PL の微分 $P_0 P_1$ を使い、第 3・4 列にも $((1-\sigma)g(1-g),\, \sigma u(1-u))$ ではなく
     カテゴリ確率 $(P_0, P_1)$ をそのまま入れている（`cbind(Theta * PQ, PQ, P)`）。このため `threepl` の `M2` が
     4.8% ずれる（`64.82` 対 厳密値 `68.11`）。
  3. **GPCM の `dP("gpcm")` 傾き微分の不具合**: `gpcm` の `mirt:::dP` は `a1` の微分で `den = rowSums(num)` で割るのを
     忘れており（`rowSums(Theta[, i] * aknum[[i]])`）、`gpcm_sim` の `M2` が 10.8% ずれる（`5.27` 対 厳密値 `5.90`）。
  4. **多値帰無モデルのランク落ち**: $K_j > 2$ では帰無 $\Delta_2$ の項目 $j$ の $K_j - 1$ 本の切片列が厳密に線形従属
     （$\operatorname{rank}=J < \sum(K_j-1)$）になるが、mirt はランクを確認せず `qr.Q(qr(delta), complete = TRUE)` の
     `ncol(delta)` 列目以降を取り出すため、多値帰無 $M_2^*$ が項目順に依存する。flexpyirt は多値項目を含むとき `tli` と
     `cfi` を `NaN` とする（DESIGN §16.3）。

  いずれも mirt 1.48.5 までのもので、V18 はいまは既定の値を mirt の生の `M2()` と直接比べる。

  一致（通常の EM・SQUAREM とも、全ケースで `df` は完全一致）:
  - **mirt と直接比較（`lsat7_2pl`, `sim_2pl`, `grm_sim`）**: `M2` 相対 $\le 3.8\times10^{-11}$、
    `p` $\le 7.8\times10^{-11}$、`RMSEA` $\le 4.4\times10^{-13}$、信頼区間端点 $\le 1.4\times10^{-8}$、
    `SRMSR` $\le 1.4\times10^{-12}$、2 値の `TLI` $\le 4.8\times10^{-10}$、`CFI` $\le 2.4\times10^{-10}$。
  - **厳密な R の $M_2^*$（`threepl`, `gpcm_sim`、`expected.item()` の中心差分微分 + mirt の `buildXi2els`）**:
    `M2` 相対 $\le 1.6\times10^{-9}$、`p` $\le 7.1\times10^{-10}$、`RMSEA` $\le 3.7\times10^{-11}$、
    信頼区間端点 $\le 6.0\times10^{-9}$、`threepl` の `TLI` `1.8e-10` / `CFI` `0`、`SRMSR` は mirt と直接比較で
    $\le 8.5\times10^{-13}$。
  テスト: `tests/test_mirt_m5_m2.py`（mirt 照合）、`tests/test_m5_m2.py`（単体テスト）。
- **Davidian 曲線潜在分布（V19、M5）**: `mirt` 1.46.1（`Theta_DC_den`, `Mstep.DC.optim`, `EM.group`,
  `LoadGroupPars`, `updatePrior`）および `dcurver` 0.9.3 の調査から、厳密な離散化 MMLE との 4 つの相違を確認した
  （DESIGN §16.4。1 つ目は mirt 1.49 で直り、組み込みの推定も厳密な MMLE に達する）:
  1. 組み込みの `mirt(..., dentype = "Davidian-k")` は毎 EM 反復で期待度数に Woods の線形補間
     `standardizeQuadrature` を適用してから未正規化の `dcurver::ddc` を `nlminb` で最適化するため、EM の単調性が
     崩れ（mirt は `"Davidian"` で単調性検査を無効化）、周辺対数尤度が真に低い点で終わる（V19a の 2PL $k=3$ で
     `21.47` 点、V19b の GRM $k=2$ で `139.32` 点低い）。V19a の終了点は mirt 自身の離散化尤度
     （$\sum\log\sum_q L_q\,\mathrm{ddc}(\theta_q)/\sum_q\mathrm{ddc}(\theta_q)$）に対しても停留点ではない: `PHI_1..3` の
     スコアは $(-0.54, -3.40, 56.7)$ で、mirt の項目パラメタのまま `PHI` だけを最大化すると `4.67` 改善する。V19b では
     mirt は停留点 $N(0,1)$（`PHI_1 = 1.5707963`、スコア $(3.6\times10^{-4}, 0)$、`PHI` の再最適化で改善なし）に
     停滞する: `PHI_2` のスコアは正弦優先座標の $\phi_1=\pi/2$ の極特異点のために 0 になり、`PHI_1` のスコアはその 1 次の
     方向が純粋な位置・尺度の変化で自由な項目パラメタに吸収されるために 0 になる（後者はどの座標系でも生じる。
     flexpyirt は摂動つき既定初期値で $\boldsymbol\phi=\mathbf 0$ を離れる。DESIGN §16.4）。
  2. 組み込みの `dentype = "Davidian-k"` は `SE = TRUE`（`"No standard error method currently supported
     for Davidian curves"`）と `MEAN_1` / `COV_11` の自由推定（`"Estimating Davidian mean-variance
     hyper-parameters is not currently supported"`）を禁止している（いずれも `mirt:::EM.group`）。
  3. `fscores()` は `use_dentype_estimate = TRUE` を明示しない限り $N(0,1)$ 事前分布を使う（`EAP` と plausible
     values のみ対応し `MAP` は拒否）。
  4. `createGroup()`（格子上で正規化した `dcurver::ddc` を呼び、`TOL = 1e-10`, `accelerate = "none"`,
     `SE.type = "Oakes"`）経由で厳密な標準化 Davidian MMLE を mirt 内で検証する際、`createGroup` 既定の
     `derivType = "Richardson"` は粗い 2 階差分幅（`mirt:::numerical_deriv` が `delta * 1000 = 0.01`、対角で
     `2*delta = 0.02` を用いる）により $k=3$ の Oakes SE を最大 25.6% 歪めるため `derivType = "central"`
     （`delta = 1e-5`）を用いた。また `mirt:::BL.LL` は `dentype == "custom"` で `pars2` ではなく `pars` を参照する
     （潜在密度が摂動されない）不具合があるため、Richardson Hessian SE は R の厳密な周辺対数尤度から直接算出した
     （`h = 1e-4`）。

  **V19 参照値が検証するもの。** `exact` ブロックは DESIGN §16.4 の標準化 Davidian MMLE を R で書き直したもので、
  座標系・閉形式モーメント $(\mu_Z,\sigma_Z^2)$・標準化 $z_q=\mu_Z+\sigma_Z(\theta_q-\mu)/\sigma$ は flexpyirt と同じ定義
  （R で別途記述）であり、密度値は `dcurver::ddc`、E-step・EM・Oakes SE・EAP は `mirt`（`createGroup()`）、Hessian SE は
  別途記述した R の周辺対数尤度による。したがってこのモデルに対する flexpyirt の推定機構（E-step・潜在 M-step・収束・
  Oakes/Hessian SE・スコアリング）と、`dcurver` に対する密度を検証する。閉形式モーメントは独立に検査する: R スクリプトは
  各推定解と組み込み解で $z\,\mathrm{ddc}(z)$ と $z^2\,\mathrm{ddc}(z)$ を `stats::integrate` で積分し（最大絶対誤差
  `1.2e-9`、`moments_check` に保存。誤差が `1e-8` を超えれば停止）、`tests/test_m5_davidian.py` は台形則で検査する。
  `mirt_builtin` ブロックは mirt のパラメタにおける密度・`Prior`・`logLik`・EAP を mirt 自身の Davidian 実装と照合する。
  **参照値の収束。** mirt の EM（BFGS M-step、`TOL = 1e-10`）は厳密な周辺対数尤度の勾配が最大 `1.7e-3`（V19c。V19a/b
  は `3.8e-5`・`5.8e-5`、`max_grad_r_mirt_em` に保存）の点で停止する。そこで R スクリプトは mirt の解を R の厳密な
  周辺対数尤度上の Newton 法（中心差分の勾配と Hessian）で max|grad| < `2e-5` まで磨き（各ケース 1 ステップ、最終
  `1.8e-6`〜`3.6e-6`、`max_grad_r`）、磨いた値で `TOL = NaN`（EM 反復なし）として `mirt` を再実行し、その点での
  Oakes SE・`logLik`・EAP を得る。この仕上げの前は V19c の項目・潜在パラメタの差は `8.5e-6`・`7.3e-6` で、flexpyirt の
  対数尤度が参照値より `1.8e-8` 高かった。すなわち残差は参照値側にあり、flexpyirt 側ではなかった。

  歪んだ標準化 $\chi^2_4$ 特性の 3 シミュレーションケース（$N = 3000$）を `tests/test_mirt_m5_davidian.py` で照合する
  （通常 EM・SQUAREM とも。参照値生成: `validation/r/m5_davidian_reference.R` → `tests/reference/v19_davidian_*.json`。
  値は通常 EM と SQUAREM の最大）:
  - **V19a（`v19_davidian_2pl_k3`、2PL、$J=20, k=3$、61 点 $[-6,6]$）**: 厳密 MMLE 対 R `mirt(customGroup)` / R
    Hessian: `loglik` 相対 `2.3e-16`、項目パラメタ `5.7e-8`、`phi_1..3` `1.3e-8`、Oakes SE 対 mirt Oakes `4.6e-6`
    （項目 `6.3e-7`）、Hessian SE 対 R Richardson `2.8e-6`（潜在 `3.8e-7`）、flexpyirt Oakes 対 Hessian `9.7e-16`、
    EAP `6.2e-15`（SQUAREM で EM 評価回数 `113 → 39`）。組み込み `mirt(..., dentype="Davidian-3")` のパラメタ
    （`mean = mu_z`, `var = var_z`）では `Prior`・`logLik`（相対 `1.4e-15`）・`fscores(..., use_dentype_estimate=TRUE)`
    （`8.2e-15`）が完全一致し、厳密 MMLE は対数尤度を `+21.47` 改善する。
  - **V19b（`v19_davidian_grm_k2`、GRM $K=4$、$J=10, k=2$、61 点 $[-6,6]$）**: 厳密 MMLE: `loglik` 相対 `1.9e-16`、
    項目パラメタ `4.9e-8`、`phi_1..2` `9.1e-9`、Oakes SE 対 mirt Oakes `3.6e-7`、Hessian SE 対 R Richardson `1.9e-6`、
    flexpyirt Oakes 対 Hessian `1.1e-15`、EAP `6.0e-15`（SQUAREM `111 → 33`）。組み込み `Davidian-2` のパラメタでは
    `logLik`（相対 `1.9e-16`）・EAP（`6.7e-15`）が完全一致し、厳密 MMLE は対数尤度を `+139.32` 改善する。
  - **V19c（`v19_davidian_fipc_k3`、FIPC 2PL、`q01–q10` 固定、$J=20, k=3$、`mean`/`var` 自由、移動・拡大した歪み特性
    $0.4 + 1.2\cdot\text{skewed}$、81 点 $[-8,8]$）**: 厳密 MMLE: `loglik` 相対 `1.6e-15`、項目パラメタ `7.5e-8`、
    潜在パラメタ（`mean, var, phi_1..3`）`1.4e-7`、Oakes SE 対 mirt Oakes `6.0e-6`、Hessian SE 対 R Richardson
    `1.8e-6`、flexpyirt Oakes 対 Hessian `2.9e-15`、EAP `5.3e-15`（SQUAREM `107 → 33`）。
  残る `~1e-6` の SE の差は mirt と R の有限差分微分（`delta = 1e-5`、`h = 1e-4`）によるもので、flexpyirt の SE は
  厳密な自動微分による。許容誤差は上の表のとおり（パラメタ `1e-4`、SE 相対 `1e-3`）。
  単体テスト（単位球面・モーメント・ゼロ角での $N(0,1)$ 一致・多項式零点の自動微分ガードと求積点上に零点を持つ推定・
  初期角の符号・`degree` 1 と 10 の推定・Rasch/FIPC・識別性と仕様エラー・スコアリング・JSON 往復と不正な
  `DavidianCurve` JSON）: `tests/test_m5_davidian.py`。
- **微分可能な IRT 尺度リンキング（V20、M5）**: `mirt` は特性曲線法リンキングを持たないため、
  `validation/r/m5_linking_reference.R`（→ `tests/reference/v20_linking.json`）では共通項目を含む 2 つの
  フォームをそれぞれ `mirt` で推定し（`optimizer = "NR"`、`accelerate = "none"`、`TOL = 1e-10`、$N(0, 1)$、
  $[-6, 6]$ の等間隔 61 点、`SE.type = "Oakes"`。基準群 $\theta\sim N(0, 1)$、新群 $\theta\sim N(0.5, 1.2^2)$、
  真値 $A = 1.2, B = 0.5$。V20e の新フォームは固定した $N(0.3, 1.5)$ の下で推定し、対称版の逆方向の項が非標準の
  新フォーム格子を使う）、`mirt::probtrace()` / `mirt::expected.item()` と論文の定義式
  （Haebara, 1980; Stocking & Lord, 1983; Kim & Lee, 2006）に基づく独立した素の R 実装（`optim(BFGS)` + `nlm`
  と中心有限差分 Newton 仕上げ、`max |grad| <= 1.9e-11`）で参照値 $(A, B)$、目的関数値、および Ogasawara (2001) の
  デルタ法 SE を算出した。Haebara 法は 2 値項目の両カテゴリを含む全カテゴリで和をとる（Kim & Lee, 2006）。
  6 ケース × 4 方式（Stocking–Lord・Haebara の非対称・対称）について次の 3 通りで検証した:
  (i) mirt の項目推定値をそのまま入力した直接比較（推定誤差とリンキング誤差を分離）、(ii) mirt 自身の共通項目推定値と
  Oakes 共分散ブロックからのデルタ法 SE（SE の式を推定・共分散の差から分離）、(iii) flexpyirt で両フォームを推定して
  リンキングする一連の比較。さらに全ケース・全方式で Newton 法を 4 つの遠い初期値
  （$(A, B) = (0.25, -3), (4, 3), (0.5, 2.5), (3, -2)$）から走らせ、1e-9 以内で参照解に達することを確かめる。
  外部の R リンキングパッケージ（`plink`、`equateIRT` など）は使っていない。目的関数と SE は同じ公刊式の独立実装と
  照合しており、第三者ソフトウェアとは照合していない:
  - **V20a（`v20a_2pl`、2PL、各フォーム $J=20$、共通 10 項目、各群 $N=2000$）**: 直接比較 `max |Δ(A, B)| = 9.6e-13`、
    目的関数相対 `1.6e-13`、mirt の共分散での SE 相対 `2.2e-8`。一連の比較 `max |Δ(A, B)| = 1.9e-10`、目的関数相対
    `2.6e-9`、Ogasawara SE 相対 `2.2e-8`。
  - **V20b（`v20b_grm`、GRM $K=4$、各フォーム $J=16$、共通 8 項目、各群 $N=2000$）**: 直接比較 `max |Δ(A, B)| = 9.1e-13`、
    目的関数相対 `1.0e-13`、mirt の共分散での SE 相対 `8.3e-9`。一連の比較 `max |Δ(A, B)| = 9.5e-10`、目的関数相対
    `2.2e-9`、Ogasawara SE 相対 `8.1e-9`。
  - **V20c（`v20c_gpcm`、GPCM $K=4$、各フォーム $J=16$、共通 8 項目、各群 $N=2000$）**: 直接比較 `max |Δ(A, B)| = 2.5e-12`、
    目的関数相対 `9.5e-14`、mirt の共分散での SE 相対 `1.6e-8`。一連の比較 `max |Δ(A, B)| = 1.4e-9`、目的関数相対
    `7.1e-10`、Ogasawara SE 相対 `1.6e-8`。
  - **V20d（`v20d_3pl`、3PL、各フォーム $J=16$、共通 8 項目、各群 $N=4000$、内点 $g$）**: 直接比較
    `max |Δ(A, B)| = 3.6e-12`、目的関数相対 `1.2e-13`、mirt の共分散での SE 相対 `9.4e-8`。一連の比較
    `max |Δ(A, B)| = 3.0e-10`、目的関数相対 `5.2e-9`、Ogasawara SE 相対 `9.4e-8`。
  - **V20e（`v20e_2pl_srcgrid`、V20a のデータ、新フォームは固定 $N(0.3, 1.5)$ の下で推定）**: 直接比較
    `max |Δ(A, B)| = 9.1e-13`、目的関数相対 `1.4e-13`、mirt の共分散での SE 相対 `3.4e-9`。一連の比較
    `max |Δ(A, B)| = 4.2e-10`、目的関数相対 `7.0e-10`、Ogasawara SE 相対 `3.4e-9`。
  - **V20f（`v20f_mixed`、2PL + GPCM $K=4$ 混在、各フォーム $J=16$、共通 5 + 3 項目、各群 $N=2000$）**: 直接比較
    `max |Δ(A, B)| = 2.0e-11`、目的関数相対 `6.2e-14`、mirt の共分散での SE 相対 `2.1e-8`。一連の比較
    `max |Δ(A, B)| = 1.3e-10`、目的関数相対 `3.6e-10`、Ogasawara SE 相対 `2.1e-8`。
  したがって V20 でリンキングを照合済みの項目モデルは 2PL・3PL・GRM・GPCM と 2PL + GPCM 混在である（4PL と名義は下の
  V40）。Rasch・PCM は同じカーネルを共有し、厳密回復の単体テストでのみ確認している。
  照合テスト: `tests/test_mirt_m5_linking.py`。単体テスト（全 7 種の 1 次元モデル、ICC・閾値の不変性、恒等変換と厳密回復、
  対称版の可逆性、独自格子、EH・多母集団、1 つの多母集団推定を `source` と `target` の両方に使うときの同時共分散、
  非収束時に SE を出さないこと、Rasch・PCM の傾き $1/A$、`transform_theta`、勾配の有限差分検証、Ogasawara SE の
  中心有限差分検証、および $N(\hat\eta, \Sigma)$ からのパラメタ抽出ごとに重み固定でリンキングを解き直すモンテカルロ
  線形化検証（推定のブートストラップではない））: `tests/test_m5_linking.py`。
- **4PL・名義反応モデル・多次元モデルのリンキング（V40、M6、#78）**: V20 と同じ方法による拡張。
  `validation/r/m5_linking_extensions_reference.R` は共通項目を持つ 2 つのフォームを `mirt` で推定し
  （`accelerate = "none"`、`TOL = 1e-10`、`SE.type = "Oakes"`、どちらの推定も潜在平均 0・分散 1）、リンキングを flexpyirt と
  独立に素の R で計算する。規準は推定に使った格子の上で `mirt::probtrace()` / `mirt::expected.item()` から計算し、
  `optim(BFGS)` + `nlm` と中心差分の Newton 仕上げで最小化する（`max |grad| <= 4.2e-11`、Hessian の正定値性を確認）。
  Ogasawara (2001) の共分散は、R で書き下したカテゴリ確率と入れ子の中心差分（刻み 1e-5）から求める。各ケースを
  Stocking–Lord・Haebara の非対称・対称の 4 通りで計算し、(i) mirt の項目推定値と mirt の Oakes 共分散ブロックをそのまま
  使った比較（コアの関数で直接、および mirt の推定値に固定した `FitResult` に `link()` をライブラリ自身の初期値で適用）、
  (ii) end-to-end（両フォームを flexpyirt で推定）で照合する。参照解はシミュレーションの真の変換とも比べ、デルタ法の
  標準誤差の 4 倍以内で再現することを確認する。
  **1 次元**（`tests/reference/v40_linking_unidim.json`、`tests/test_mirt_v40_linking.py`。$[-6, 6]$ の 61 節点、
  `optimizer = "NR"`。基準 $\theta\sim N(0,1)$、新フォーム $\theta\sim N(0.5, 1.2^2)$、真値 $A = 1.2$、$B = 0.5$）。
  ソルバーは $(1, 0)$、$(0.4, -2)$、$(3, 2.5)$ からも出発させる。
  - **V40a（`v40a_4pl`、4PL、各フォーム $J=12$、共通 8 項目、各群 $N=20000$、$g$ と $u$ は内点。mirt は V11b と同じく
    $a = 2$ から出発）**: 直接比較 `max |Δ(A, B)| = 5.5e-12`、規準の相対差 `2.1e-14`、共分散の相対差 `4.1e-7`。
    end-to-end `max |Δ(A, B)| = 1.2e-9`、規準の相対差 `6.8e-8`、共分散の相対差 `4.2e-7`（項目パラメタは mirt と `2.5e-8` で一致）。
    共分散ブロックは $g$ と $u$（自然尺度）を含む。
  - **V40b（`v40b_nominal`、名義 $K=4$、各フォーム $J=12$、共通 6 項目、各群 $N=3000$。推定されたスコアリング係数には
    負の値がある）**: 直接比較 `max |Δ(A, B)| = 1.2e-12`、規準の相対差 `5.5e-14`、共分散の相対差 `4.2e-7`。
    end-to-end `max |Δ(A, B)| = 3.3e-9`、規準の相対差 `1.3e-8`、共分散の相対差 `4.4e-7`。Stocking–Lord 法は
    `expected.item()` と同じくカテゴリを $0..K-1$ で採点する。
  - **V40c（`v40c_mixed`、2PL + 名義 $K=3$、各フォーム $J=15$、共通 6 + 3 項目、各群 $N=3000$）**: 直接比較
    `max |Δ(A, B)| = 1.9e-12`、規準の相対差 `2.6e-14`、共分散の相対差 `1.6e-7`。end-to-end `max |Δ(A, B)| = 2.2e-10`、
    規準の相対差 `5.7e-10`、共分散の相対差 `1.6e-7`。
  **多次元**（`tests/reference/v40_linking_multidim.json`、`tests/test_mirt_v40_linking_multidim.py`。DESIGN §19）。
  因子間相関が自由な確認的モデル。基準の母集団は標準、新フォームの母集団は因子の平均 $\boldsymbol\mu$・標準偏差
  $\boldsymbol\sigma$ なので、真の変換は $\mathbf A = \operatorname{diag}(\boldsymbol\sigma)$、
  $\boldsymbol\beta = \boldsymbol\mu$ である。各ケースを $\mathbf A$ の 3 つの族で解く（1 ケース 12 通り）。R の参照実装は
  回転を閉じた式（2 因子は余弦・正弦、3 因子は Rodrigues の公式）で書いており、flexpyirt の行列指数関数とは独立である。
  コアの比較は恒等変換から出発する。差は 4 つの規準のうち最大のもので、共分散の差は $(D^2+D)$ 次の参照行列の最大要素に
  対する相対値である。対角と斜交の族はシミュレーションの変換を標準誤差の 4 倍以内で再現する（拡大率が 1 つしかない
  直交の族はこの変換を含まない）。

  | ケース | 族 | 直接比較 `max \|Δ(A, β)\|` | 直接比較の共分散 | end-to-end `max \|Δ(A, β)\|` | end-to-end の共分散 |
  |---|---|---|---|---|---|
  | V40d（`v40d_2pl_2d`）: 2PL、2 因子、各フォーム $J=16$、共通 10 項目（2 項目は両因子に負荷）、各群 $N=3000$、各次元 31 節点、$\boldsymbol\mu=(0.4,-0.3)$、$\boldsymbol\sigma=(1.2,0.8)$ | 対角 | `1.4e-11` | `2.9e-7` | `4.0e-10` | `2.9e-7` |
  | | 直交 | `3.2e-11` | `8.2e-7` | `4.1e-10` | `8.2e-7` |
  | | 斜交 | `3.2e-11` | `4.8e-7` | `3.6e-10` | `4.8e-7` |
  | V40e（`v40e_grm_2d`）: GRM $K=3$、2 因子、各フォーム $J=12$、共通 8 項目（2 項目は両因子に負荷）、各群 $N=3000$、各次元 31 節点、$\boldsymbol\mu=(-0.3,0.5)$、$\boldsymbol\sigma=(0.85,1.25)$ | 対角 | `4.3e-12` | `1.7e-7` | `3.8e-10` | `1.7e-7` |
  | | 直交 | `1.5e-11` | `8.6e-7` | `4.1e-10` | `8.6e-7` |
  | | 斜交 | `2.9e-11` | `1.2e-7` | `4.1e-10` | `1.2e-7` |
  | V40f（`v40f_2pl_3d`）: 2PL、3 因子、各フォーム $J=15$、共通 12 項目（3 項目は 2 因子に負荷）、各群 $N=3000$、各次元 15 節点、mirt は `optimizer = "BFGS"`（`reltol = 1e-13`）、$\boldsymbol\mu=(0.3,-0.2,0.4)$、$\boldsymbol\sigma=(1.2,0.9,1.1)$ | 対角 | `2.8e-11` | `6.1e-7` | `1.5e-8` | `6.2e-7` |
  | | 直交 | `2.2e-10` | `1.6e-6` | `7.0e-9` | `1.5e-6` |
  | | 斜交 | `1.5e-10` | `1.4e-6` | `2.3e-8` | `1.3e-6` |

  規準の値は相対差で `7.9e-14`（直接比較）、`1.3e-7`（end-to-end）まで一致する。mirt の推定値に固定した `FitResult` への
  `link()` は、最小二乗の初期値から Newton 反復 3–6 回でコアの比較と同じ定数（R との差は最大 `2.2e-10`）を返す。flexpyirt で
  推定した項目パラメタは mirt と `5.1e-10`（2 因子）、`1.3e-7`（3 因子。mirt は BFGS）で一致する。
  **照合していない範囲**: 多次元の 3PL/4PL・GPCM・名義の共通項目（変換とソルバーは厳密な再現の単体テストだけで確認）。
  多母集団の多次元推定を `source` / `target` にする場合。鏡映（$\det\mathbf A < 0$。探索しない）。双因子・two-tier モデル
  （拒否する）。外部の R リンキングパッケージは使っていない。単体テスト（全カーネル・全族での曲線の不変性、3 つの族の
  閉じた式、1 因子の規準が §16.5 に一致、有限差分の勾配、2・3 因子での既知の変換の厳密な再現、リンキングを解き直して確かめる
  デルタ法のヤコビアン、`transform_theta`、エラー）: `tests/test_m6_linking_multidim.py`。
- **分類の正確さと一貫性（V52、#107）**: DESIGN §18.4 を `tests/test_r_classification.py`
  （低速層。生成スクリプト `validation/r/classification_reference.R` →
  `tests/reference/v52_classification.json`、mirt 1.48、cacIRT 1.4、$[-6, 6]$ 上 61 点）で照合する。
  各ケースのパラメタを全パラメタ固定の flexpyirt `FitResult` に入れ、P 法のために mirt の EAP を
  保存する。ケース: `threepl`（3PL、$J=20$、$N=3000$。この規模の 3PL の推定が収束しなかったので、
  mirt でも生成値に固定）、`grm`（GRM $K=4$、$J=10$、$N=2000$、mirt の推定値）、`twogroup`
  （2PL $J=15$、群ごとに $N=1500$、全項目不変、焦点群の平均と分散は自由）。実行: Lee は合計得点の
  カット 12、(8, 14)、(7.5, 13.2) と、$\tau$ で変換する $\theta$ のカット (−0.5, 0.8)。Rudner は
  $\theta$ のカット 0.3、(−0.5, 0.8) と、$\tau^{-1}$（R では `uniroot`）で変換する合計得点のカット
  (8, 14)。それぞれ D 法（推定時の求積点と重み）と P 法（mirt の EAP）。参照は 1 回の実行に 2 つ:
  - **cacIRT**（Lathrop, 2015）: 3PL は `class.Lee()`、GRM は `Lee.poly.D()` / `Lee.poly.P()`、
    `Rud.D()` / `Rud.P()` には mirt の `testinfo()` からの SE $1/\sqrt{I(\theta)}$ を与える。
    "Simultaneous"（全体）と "Marginal"（カットごと）の正確さ・一貫性、条件つきの値。`class.Rud()`
    は使わない: cacIRT の `iif()` は 3PL の情報量で Birnbaum の式の $(1-c)^2$ を $(1-c^2)$ と書いて
    おり、$c>0$ だと SE が誤る（2PL では正しい）。最大差: 厳密な関数とは `1.2e-15`（D）・`2.4e-15`
    （P）。`Lee.poly.D()` とは `3.9e-12`（cacIRT が漸化式の前にカテゴリ確率を
    $[10^{-4}, 1-10^{-4}]$ に切り詰めるため）。cacIRT の `class.Lee()` はカットに等しい真の得点を
    D 法では下（`cut(right = TRUE)`）、P 法では上に入れる。flexpyirt はどちらも上（同点になる
    ケースはない）。
  - **R での再計算**: mirt の `probtrace()`・`expected.test()`・`testinfo()` とスクリプト内で書いた
    Lord–Wingersky の漸化式から、表 $A$ と $B$、κ、カットごとの偽陽性・偽陰性率、カテゴリごとの
    指標（いずれも cacIRT にない）と条件つきの値。スクリプトは cacIRT の厳密な関数を $10^{-12}$ で
    再現することを確かめる。最大差: D `2.0e-14`、P `4.4e-15`。flexpyirt の EAP と mirt の EAP の差
    `7.8e-15`。許容誤差は $10^{-12}$（D、P、EAP）、`Lee.poly.D()` とは $10^{-10}$。
  - **R を使わない検査**（`tests/test_classification.py`）: 2PL + 3PL + GRM $K=3$ + GPCM $K=3$ の
    混在テストの全 72 反応パターンの総当たり（項目の確率は NumPy で書き下す。表、条件つきの値、κ。
    `1e-14`）、`test_information()` を使った `scipy.stats.norm` との Rudner の照合、指標間の恒等式
    （表の和が 1、観測側の周辺が等しい、カットごとに正確さ + 偽陽性 + 偽陰性 = 1）、
    `expected_score()` との尺度変換の照合、多母集団、エラー（高速層）。低速層: 平行測定 2 回の
    モンテカルロ（$N=200\,000$、$\theta\sim N(0,1)$）が、2401 点の格子での D 法と正確さ・一貫性・
    正確さの表について Lee と Rudner ともモンテカルロ SE の 4.5 倍以内で一致する。
  - **離散化**: 既定の 61 点の格子では、D 法の正確さは連続な潜在分布での値（2401 点）と最大
    `7.6e-3`（Lee、5 項目の混在テスト）・`2.5e-3`（Rudner）違う。一貫性と κ は `1e-9`。真の
    カテゴリが変わるところで条件つきの正確さが跳ぶためで（DESIGN §18.4）、実装の誤差ではない。
    同じ格子なら cacIRT も同じ値になる。
  - **照合していないもの**: `sirt::class.accuracy.rasch`（Rasch、$\theta$ 上のカット）は cacIRT が
    同じ指標を扱うので使っていない。`Normal` 以外の潜在分布（同じ重みのコード経路だが R とは
    比べていない）。

- **共通項目の点検（V50、#105）**: 頑健 z・変位・期待得点の RMSD を特性曲線リンキングと純化と組み合わせて実装した R パッケージは
  ないので、`validation/r/v50_screening_reference.R`（→ `tests/reference/v50_screening.json`、mirt 1.48、equateIRT 2.5.2）が
  DESIGN §22 の規則を素の R で計算し直す。各フォームを `mirt`（`optimizer = "NR"`、`accelerate = "none"`、`TOL = 1e-10`、
  $[-6, 6]$ 上 61 節点、潜在分布 $N(0, 1)$）で推定し、各アンカー集合のリンキングは V20 の素の R の Stocking–Lord / Haebara
  （`max |grad| < 1e-9` を確認）。位置、`log_ratio_a`、頑健 z（`median()`、`quantile(type = 7)`、`IQR()`）、変位、
  `target` の格子上の `expected.item()` 曲線の RMSD は式どおりに計算し、純化のループも同じ除外規則で書き下す。
  `tests/test_r_v50_screening.py` は mirt の推定値に固定した `FitResult` で `screen_common_items()` を実行し、除外の順序、
  各段階の $(A, B)$ と規準値、最終の項目表、フラグ、`ScreeningWarning` を比較する。`source` の母集団は `target` の尺度で
  $N(0.4, 1.2^2)$。ドリフトは `source` のフォームに仕込む。
  - **V50a（`v50a_2pl`、2PL、各フォーム共通 12 + 固有 8 項目、各フォーム $N=2000$。ドリフト: `c01` $b + 0.8$、
    `c02` $a \times 1.8$、`c03` $b - 0.6$）**: 7 通り（頑健 z の `removal="largest"` と `"all"`、変位、RMSD、対称 Haebara での
    変位、`max_iter=1` の頑健 z、`min_items=11` の RMSD 0.02）。除外の順序は完全に一致（頑健 z は `c02, c01, c03, c10`、変位と
    RMSD は `c01, c03`）。全段階で `max |Δ(A, B)| = 2.3e-11`、項目ごとの量 `5.0e-12`、頑健 z `2.7e-10`。
    `equateIRT::dif.test`（Stocking–Lord リンキング後の Lord の Wald 検定、純化あり、$\alpha = 0.05$）は `c01, c02, c03, c12`
    にフラグを立てる。仕込んだ 3 項目であり、頑健 z も最初にこの 3 項目を外す。
  - **V50b（`v50b_mixed`、2PL + GRM $K=4$ + GPCM $K=4$、共通 6 + 3 + 3 項目、各フォーム $N=2500$。ドリフト: `d01`
    $b + 0.7$、`g01` 閾値 $+0.6$、`p02` $a \times 0.5$）**: 4 通り（頑健 z、変位、RMSD、Haebara と `removal="all"` の RMSD）。
    除外の順序は完全に一致（頑健 z は `p02, d01, g01`、RMSD は `g01, p02, d01`、変位は `d01, g01`）。
    `max |Δ(A, B)| = 1.0e-11`、項目ごとの量 `4.8e-12`、頑健 z `3.4e-10`。
  許容誤差: $(A, B)$ `1e-9`、規準値は相対 `1e-7`、項目ごとの量 `1e-9`、頑健 z `1e-8`。**独立にのみ確認したもの**
  （`tests/test_screening.py` の単体テスト）: 4PL と名義項目の位置（すべてのカーネルで $b^* = A\,b + B$）、移した `source`
  曲線の直接評価との RMSD の一致、ドリフトのない項目での $(A, B)$ の厳密な回復、わずかに揺らした項目に仕込んだドリフトの除外、Rasch の傾きの比の頑健 z が
  NaN になること、`items=` による部分集合、`stack_screening_tables()`。閾値は慣行であり（DESIGN §22）、V50 が確かめるのは
  規則が仕様どおりに計算されることで、閾値のよさではない。

- **混合正規潜在分布（V22、M5）**: flexpyirt の `NormalMixture`（DESIGN §16.7）は形状に mirt のクラスのパラメタ化を
  使い、混合を解析的に標準化する。したがって格子 $\theta_q$ 上では、像の格子 $z_q=M+\sqrt V\theta_q$ 上の mirt の
  `multipleGroup(dat, 1, itemtype = ..., dentype = "mixture-k", invariance = c(<全項目>, "free_means", "free_var"))`
  （項目は 1 組、クラス 1 は $N(0,1)$ に固定、クラス $2..k$ の `MEAN_1`・`COV_11`・`PI` が自由）に厳密に一致し、
  $a=a^{\text{mirt}}\sqrt V$、$d_k=d_k^{\text{mirt}}+s_k a^{\text{mirt}}M$（2PL/GRM では $s_k=1$、GPCM では $k$）である。
  そこで `validation/r/m5_mixture_reference.R`（→ `tests/reference/v22_mixture_*.json`）はケースごとに次を記録する:
  1. `exact`: flexpyirt の離散化尤度を R で独立に書き直したもの（2PL・GRM・GPCM のカテゴリ確率、成分ごとに正規化した
     重み、標準化）を、$[-6,6]$ 上の mirt の解から Newton 法（中心差分の勾配、Richardson ヘッセ行列）で
     max|grad| < 2e-5（最終 1.8e-6–3.6e-6）まで最大化した点と、Richardson ヘッセ行列 SE、EAP。
  2. `mirt`: 厳密な最大点の像の格子（非対称な `theta_lim`。V22a では `c(-7.76, 9.50)`、`optimizer = "NR"`、
     `TOL = 1e-10`）で組み込みの mirt を推定し直し、推定値と `fscores()` の EAP を flexpyirt の尺度へ写したもの。R での
     mirt 尺度の尤度は mirt の `logLik` を 1e-12 で（mirt の推定値はその停留点で max|grad| <= 3.6e-6）、
     `fscores()` の EAP を 1e-8 で再現する。
  mirt 1.46.1 について分かったこと（Oakes SE は 1.49 で直り、V22 はこれも比べる）:
  - `dentype = "mixture-k"` は既定でクラスごとの項目パラメタを推定する（混合 IRT モデル）。項目共通のモデルには
    `invariance = <全項目>` が要る（`ESTIMATION` から無害な再利用の警告が出る）。`multipleGroup` の第 3 位置引数は
    `group` なので `itemtype` は名前付きで渡す必要がある。
  - **mirt の混合モデルの Oakes SE は観測情報の SE ではない。** mirt 自身の尺度と格子で、mirt の離散化尤度の R
    Richardson ヘッセ行列による潜在分布パラメタ（`MEAN_1`・`COV_11`・`PI`）の SE は V22a で (0.159, 0.139, 0.135) だが、
    `SE.type = "Oakes"` は (0.0315, 0.0048, 0.0401) で、3 ケースを通じた比は 0.014–0.34。`SE.type = "complete"` は
    (0.0262, 0.0042, 0.0380) で、1/sqrt(N pi_1 pi_2) = 0.0380 はクラス既知のときの `PI` の完全データ SE である。項目の SE
    も小さすぎる（V22a の q01 `a1`: 0.0539 対 0.0898）。混合モデルでは他の観測情報 SE の種類は拒否される。そこで SE の
    基準は R の Richardson ヘッセ行列とし、mirt の尺度での Oakes・complete・R ヘッセ行列の SE を証拠として保存
    （`mirt.se_*_mirt_scale`）、flexpyirt の潜在分布パラメタの SE が mirt の尺度での R ヘッセ行列の SE と一致し
    （素の形状の座標は共通）、mirt の Oakes SE も 1.49 からは一致する（1.48.5 まではその 0.6 倍未満だった）ことをテストで確認する。
  - 混合モデルでは `fscores(method = "MAP")` は拒否される（flexpyirt も MAP を拒否する）。EAP の列名は
    `Class_1`, `SE_F1`。
  - クラスで拡大した mirt の EM は遅い（生成値から `TOL = 1e-10` で 3,092–4,555 (61 points, V22a/b) and 24,961 (121 points, V22c) 回の EM サイクル）。mirt のパラメタ化では
    flexpyirt の（節点レベルの）EM も、V22a で 4 通り中 2 通り、V22b で 4 通り中 3 通りの初期形状から劣った点
    （対数尤度で 0.73–53.2 低い）に止まった。標準化すると、すべての初期値から通常の EM で 168–661 反復（SQUAREM で
    27–93 反復）で最大値に達した（DESIGN §16.7）。
  - **格子の解像度（V22c）**: 成分が細く（標準化後 $\sigma_c\approx0.26$）3 カテゴリの項目が 20 あると、事後分布の幅が
    $[-6,6]$ 上 61 点の間隔 0.2 と同程度になる。61 点での最大値は 121 点・241 点（互いに 1e-9 で一致）と対数尤度で
    5.7e-3 異なり、mirt の固定格子と flexpyirt の動く標準化格子の最大値は対数尤度で 2.6e-4、パラメタで最大 6e-3 離れた。
    そこで V22c は $[-6,6]$ 上 121 点を使う（mirt は不動点が同じ `accelerate = "squarem"` を使ったが、それでも 24,961 回の EM
    サイクルを要した）。
  結果（通常の EM と SQUAREM の最大値。flexpyirt は既定の初期形状から `BAEM(tol=1e-9)` で推定。成分のラベルに
  意味はないため標準化した成分は平均で並べて比較。SE の検査は mirt のラベル付けの初期値から推定（尤度が同じゲージの
  選択））:
  - **V22a（`v22_mixture_2pl_k2`、2PL、$J=20$、$N=3000$、$0.65N(0,1)+0.35N(2.5,0.5^2)$、61 点）**: `loglik` 相対
    `4.5e-16`（exact・mirt とも）、項目パラメタ `3.5e-8` / `4.3e-8`、標準化した成分 `5.4e-8` / `5.5e-8`、mirt の
    `MEAN_1, COV_11, PI` に対する素の形状 `1.2e-8`。R ヘッセ行列に対する項目 SE 相対 `1.0e-5`（潜在分布 `3.9e-6`）、
    Oakes 対 Hessian `3.6e-14`。exact のパラメタでの EAP `4.7e-15`、mirt に対し `4.5e-9`（SE `3.1e-9`）。通常の EM 734 反復、
    SQUAREM 54 反復。
  - **V22b（`v22_mixture_grm_k2`、GRM $K=4$、$J=12$、$N=2500$、$0.8N(0,1)+0.2N(-2.2,0.4^2)$、61 点）**: `loglik` 相対
    `8.8e-16`、項目パラメタ `3.3e-8` / `1.7e-9`、成分 `9.7e-9` / `7.8e-9`、mirt に対する素の形状 `9.3e-9`。R ヘッセ行列に
    対する項目 SE 相対 `1.1e-5`（潜在分布 `3.2e-5`）、Oakes 対 Hessian `5.0e-15`。EAP `4.9e-15`、mirt に対し `2.6e-9`。
    通常の EM 227 反復、SQUAREM 34 反復（flexpyirt の既定の初期値は、素の成分 1 が小さい成分になるラベルの付け替えた解に
    収束する。尤度と標準化した成分は同じ）。
  - **V22c（`v22_mixture_gpcm_k3`、GPCM $K=3$、$J=20$、$N=4000$、$0.5N(0,1)+0.3N(2.3,0.45^2)+0.2N(-2.3,0.5^2)$、
    121 点）**: `loglik` 相対 `2.7e-16`、項目パラメタ `2.6e-8 / 2.6e-8`、成分 `9.6e-8 / 9.4e-8`、mirt に対する素の形状 `2.9e-7`。
    R ヘッセ行列に対する項目 SE 相対 `3.2e-5`（潜在分布 `1.9e-4`）、Oakes 対 Hessian `1.8e-13`。EAP `4.9e-15`、
    mirt に対し `1.9e-8 (SE 1.4e-8)`。通常の EM 416 反復、SQUAREM 55 反復。
  許容誤差は上の表のとおり。単体テスト（仕様の検証、素の初期形状、厳密な標準化、等間隔・Gauss–Hermite 格子での重み、
  NaN の防御、EM と SQUAREM の単調性、Oakes == Hessian、ラベルを付け替えた初期値、デルタ法の成分、Rasch/FIPC の
  識別性、入れ子の Normal、退化解の警告、3 成分、採点、拒否するメソッド、リンキングの重み、JSON）:
  `tests/test_m5_mixture.py`。mirt との照合: `tests/test_mirt_m5_mixture.py`。
- **名義反応モデル（V23、M5）**: mirt の `itemtype = "nominal"`（`optimizer = "NR"`、`TOL = 1e-10`、$[-6,6]$ の
  61 点。V23f は次元あたり 31 点）。V23a: `0..3` に符号化し直した `Science`。V23b: シミュレーション
  $J=10, K=4, N=3000$ で、内部の採点係数が入れ替わった項目（`q09`: $\mathrm{ak}_1=2.2 > \mathrm{ak}_2=0.7$）と
  負の採点係数をもつ項目（`q10`: $\mathrm{ak}_1=-0.4$）を含む。V23c: 名義 5 項目（$K=4$）と 2PL 5 項目、$N=2500$。
  V23e: シミュレーション $J=8, K=4, N=3000$ で、$\mathrm{ak}_k<0$ や $\mathrm{ak}_k>K-1$ を含む非単調な項目が 6 つ。
  V23f: 2 因子の確認的名義モデル（$J=8$、因子あたり 4 項目、$K=4$、$N=3000$、相関は自由推定）。
  **初期値**: mirt の名義モデルの既定初期値（`ak1 = ... = 0.5`、`d = 0`）では減衰なしの NR が `Science` で鞍点に止まる
  （対数尤度 $-1631.79$、Comfort の `a1` $\approx 0$。最尤解は $-1608.452$）ため、スクリプトは mirt の NR を GPCM の点
  （$\mathrm{ak}_k=k$、$d_k=\log(p_k/p_0)$）から開始する。さらに 1 次元の各ケースで mirt の別の初期値 5 通り（既定初期値の
  NR と BFGS、`GenRandomPars` による NR 3 通り）で推定して `alt_starts` に保存し、いずれかの方が高ければそこから NR を
  やり直す（`meta.reference_start`）。これは V23e で起こり、GPCM の点からの NR は局所最大（$-29561.14$）に止まり、
  既定初期値の BFGS は $-26107.48$ に達する。保存したどの初期値も参照値を上回らず、flexpyirt は常に自身の既定初期値から
  推定してすべての参照値（V23e を含む）に到達する。**一致**（通常の EM・SQUAREM とも。V23a–c, e の最大）: 対数尤度
  $3.6\times10^{-11}$（絶対。相対 $1.6\times10^{-15}$）、パラメタ $7.1\times10^{-8}$、Oakes SE（相対）$3.8\times10^{-8}$、
  Hessian と mirt Richardson SE $5.6\times10^{-7}$、flexpyirt の Oakes と Hessian $1.7\times10^{-13}$、EAP
  $8\times10^{-15}$、各ケース 40–44 パタンの MAP / ML / WLE で $\theta$ $3.7\times10^{-6}$・SE（相対）$1.9\times10^{-4}$、
  S-X2（`itemfit(fit_stats = "S_X2")`）は相対 $5.8\times10^{-9}$ で自由度も一致（Science: $8.235, 10.223, 6.246,
  12.483$、自由度 6, 9, 6, 9）。V23f: 対数尤度 $4.0\times10^{-11}$、パラメタ $7.0\times10^{-9}$、Oakes SE
  $2.5\times10^{-9}$、相関 $5.4\times10^{-12}$（SE は相対 $9.3\times10^{-11}$）、EAP は $10^{-5}$ 以内。**ML の既知の差**:
  mirt の `fscores(method = "ML")` は採点係数にかかわらず全項目カテゴリ 0 / 全項目最上位カテゴリのパタンに
  $-\infty$ / $+\infty$ を返し、V23e の真に $+\infty$ のパタン 1 つ（全項目最上位カテゴリではない）を `max_theta = 20` の
  境界に残す（$19.99989$、SE は NA）。flexpyirt は極端パタンをカテゴリ傾き $a\,\mathrm{ak}_c$ で判定し、テストではその
  判定を R でのパタン対数尤度の独立な走査（`fscores.ml_scan`: $[-20,20]$ 上 0.01 刻みの格子を `optimize()` で精密化）と
  照合し、内点の ML 推定値（V23b・V23c で 1 つ、V23e で 2 つ）をそれと比較する。多次元の名義モデルは 2 因子（V23f）で
  照合済み、3 因子は単体テストのみ。単体テスト（確率・勾配・GPCM / 2PL への帰着・初期値・識別性・`fix_from`・JSON・
  S-X2・スコアリング・事前分布・等値制約・多群と DIF・EH・2 次元・退化項目の `HeywoodWarning`）:
  `tests/test_m5_nominal.py`。テスト: `tests/test_mirt_m5_nominal.py`。参照値生成:
  `validation/r/m5_nominal_reference.R`。
- **ポリコリック相関（V24、M5）**: mirt との照合ではない。順序変数に対する lavaan の `lavCor`（`nlminb` に解析的な
  勾配とヘッセ行列を与えた two-step 最尤法、$|\rho|\le0.999$、既定の `zero.add = c(0.5, 0)`）を厳密な参照値とする。
  lavaan が非収束の警告を出したらスクリプトを止める。psych の `polychoric` は既定の許容誤差の `optimize()` と
  `mnormt::sadmvn` を使うので、1e-3 までの照合とし、欠測のないデータで、空のセルを補正したペアを除いて比べる
  （`global = TRUE` の psych は補正しない）。カテゴリ数が異なると psych はペアごとの閾値を使い、欠測があると結果が
  ずれる（MCAR のケースで 6e-3）ため、そのケースは lavaan とだけ比べる。さらに各ペアの two-step の勾配が推定値で
  0 になることも確かめる。2 変量正規分布の分布関数は Plackett の積分と単体テストで比べる。
- **flexpyctt のケース（V25、V27〜V30、V46、V47）**: これらのケースについての記述は、2026-11-27 に flexpyctt の
  設計文書（[DESIGN.ja.md §10](https://github.com/takuizum/flexpyctt/blob/develop/docs/DESIGN.ja.md)）に移した。V24 は両方に書いてある。flexpyirt の JAX 版
  `polychoric()` を、その参照値のコピーで照合しているためである。
- **局所依存とモデルに基づく平行分析（V26、M5）**: mirt の推定は `quadpts = 61`、`TOL = 1e-10`、
  `optimizer = "NR"`。flexpyirt は `BAEM(tol=1e-9)` で推定し直すので、比較には推定の一致（対数尤度は相対 $10^{-9}$）
  も含まれる。ltm は独自の `Science` と `LSAT` のデータ（因子型）を持つので、スクリプトでは mirt のデータを
  `mirt::` で指定する。ltm の `unidimTest` は推定済みの ltm オブジェクトではなくデータとパラメタで呼ぶので、
  標準正規の推定での flexpyirt と同じく $\theta\sim N(0,1)$ からシミュレーションする。テトラコリック相関は polycor
  （`optimise()` の許容誤差）によるので、観測された統計量の一致はそれで決まる。
- **単一群・1 次元・正規分布以外の局所依存（V26、M7、issue #81）**:
  `validation/r/m7_local_dependence_reference.R`（mirt 1.48）が
  `tests/reference/v26_local_dependence_extensions.json` を書く。`tests/test_mirt_m7_local_dependence.py` は
  mirt の推定値を、すべてのパラメタを固定した flexpyirt の `FitResult` に入れる（`fit(..., table=)`。EH の重みは
  mirt の `Internals$Prior`）。比較するのは統計量だけになる（mirt の推定値での対数尤度は相対 $10^{-9}$ で一致、
  実測 $4\times10^{-15}$ 以下）。9 ケース、群とペアの組は 641。実測の最大差: $X^2$ $3\times10^{-12}$、$G^2$
  $8\times10^{-9}$（相対。許容誤差 $10^{-7}$）、$V$ $3\times10^{-15}$、Q3 $2\times10^{-15}$（絶対。許容誤差
  $10^{-8}$）。

  | ケース | mirt の呼び出し | 格子 | ペア |
  |---|---|---|---|
  | 2 群、2PL、4% MCAR | `multipleGroup(invariance = c(anchors, "free_means", "free_var"))` | 121 | 2 x 45 |
  | 2 群、GRM（4 カテゴリ） | 同じ | 121 | 2 x 15 |
  | 2 群、2 因子、2PL | 同じ（`mirt.model`） | $61^2$ | 2 x 45 |
  | EH、2PL、歪んだ特性値、3% MCAR | `mirt(dentype = "EH")`、`use_dentype_estimate = TRUE` | 61 | 66 |
  | 2 次の Davidian 曲線、同じデータ | `mirt(dentype = "Davidian-2")`、同じ | 61 | 66 |
  | 正規混合分布、V22a の推定値 | 混合分布の重みを `Internals$Prior` に入れる | 61 | 190 |
  | 2 因子、2PL、交差負荷、3% MCAR | `mirt(mirt.model(...))` | $31^2$ | 45 |
  | 2 因子、GRM（3 カテゴリ） | 同じ | $31^2$ | 28 |
  | 3 因子、2PL | 同じ | $15^3$ | 36 |

  mirt の既定との違い（すべてスクリプトで対処している）: (1) EH と Davidian の推定に対して、`residuals()` は
  `use_dentype_estimate = TRUE` を付けないと $N(0,1)$ の事前分布を使う。付けた場合、`type = "Q3"` は残差を
  格子点で評価してしまう（mirt 1.48）ので、Q3 は `Theta = fscores(m, use_dentype_estimate = TRUE)` で求める。
  (2) Q3 のスコアは `fscores()` から来る。その格子は推定の格子によらず 1 / 2 / 3 因子で各次元 121 / 61 / 31 点。
  単一群のケースは `Theta = fscores(m, quadpts = <推定の格子>)` を渡す。`Theta` を群ごとに渡せない
  `multipleGroup` のケースは `fscores()` の格子で推定する。mirt の既定の呼び出しは `q3_default` として保存した。
  推定した格子での flexpyirt との差は、$31^2$ 対 $61^2$ で $2\times10^{-9}$、$15^3$ 対 $31^3$ で
  $1.3\times10^{-4}$（M5 のケースの $4\times10^{-8}$ とも整合する。61 点対 121 点）。
  (3) mirt の混合分布のクラスには `residuals()` がない。混合分布のケースは密度を与えたときの統計量を確かめる
  もので、mirt の混合分布の推定との比較ではない（推定は V22）。(4) ある群で観測されないカテゴリがあると、mirt の
  `table()` は $K_i\times K_j$ より小さくなる。flexpyirt は表の大きさを保つ。これは単体テストだけで確かめている。
  エンドツーエンドの確認として、2 群の 2PL を flexpyirt で推定し直し、mirt（`TOL = 1e-6` で推定）と
  $4\times10^{-4}$（$X^2$、$G^2$）、$5\times10^{-6}$（$V$、Q3）で一致する。mirt は群をアルファベット順に
  並べるので、$N(0,1)$ の参照群は `focal` になる。テストも同じ群を標準化する。もう一方の群を標準化しても
  モデルは同じだが、離散化は同じにならない（格子は $\pm6$ で切れ、自由な群の SD は 1.34）。対数尤度は
  $1.9\times10^{-3}$、$X^2$ は $3\times10^{-3}$ ずれる。**照合しておらず、実装していないもの**: 単一群・
  1 次元・正規分布以外の `jsi()`（mirt は 1 因子のみ、Davidian 曲線の SE なし、混合分布は非対応、`multipleGroup`
  では群ごとに単一群の $N(0,1)$ で推定し直す別の統計量）。双因子・two-tier モデルは V38。
- **双因子・two-tier モデルの局所依存（V38、M7、issue #81）**:
  `validation/r/m7_local_dependence_bifactor_reference.R`（mirt 1.48）が
  `tests/reference/v38_local_dependence_bifactor.json` を書く。
  `tests/test_mirt_m7_local_dependence_bifactor.py`（fast tier）は、V26（M7）と同じく mirt の推定値を
  すべてのパラメタを固定した flexpyirt の `FitResult` に入れるので、比較するのは統計量だけになる（mirt の推定値での
  対数尤度は相対 $10^{-9}$ で一致、実測 $\le8\times10^{-16}$）。mirt の `residuals(type = "LD")` は適合時の
  `quadpts` による完全な直積格子 `thetaComb(theta, nfact)` の上で和をとり、flexpyirt は縮約した格子の上で和をとる
  （DESIGN.md §17.3）。両者は同じ和の並べ替えである。

  | ケース | mirt の呼び出し | 次元あたりの点数（mirt の格子） | ペア数 | $X^2$ 相対 | $G^2$ 相対 | $V$ 絶対 | Q3 絶対 |
  |---|---|---|---|---|---|---|---|
  | 双因子 2PL、特殊因子 3、一般因子のみの項目 2、欠測 3% | `bfactor(data, c(1,1,1,2,2,2,3,3,3,NA,NA))` | 21（$21^4$） | 55 | $5\times10^{-13}$ | $2\times10^{-11}$ | $2\times10^{-15}$ | $9\times10^{-16}$ |
  | 双因子 GRM（3 カテゴリ）、特殊因子 2 | `bfactor(..., itemtype = "graded")` | 21（$21^3$） | 28 | $2\times10^{-14}$ | $7\times10^{-13}$ | $3\times10^{-16}$ | $1\times10^{-15}$ |
  | two-tier 2PL、相関する主因子 2（交差負荷 1 項目）、特殊因子 2 | `bfactor(..., model2 = mirt.model("F1 = 1-5\nF2 = 5-10\nCOV = F1*F2"))` | 15（$15^4$） | 45 | $1\times10^{-11}$ | $2\times10^{-8}$ | $8\times10^{-15}$ | $3\times10^{-15}$ |

  許容誤差は相対 $10^{-7}$（$X^2$、$G^2$）、絶対 $10^{-8}$（$V$、Q3）。Q3 は
  `Theta = fscores(m, quadpts = <適合時の値>)` で求める。mirt の既定の呼び出しは `fscores()` 独自の格子で
  スコアを出し、`q3_default` として保存している（適合時の格子を使う flexpyirt との差は 3 ケースで
  $2\times10^{-6}$、$1\times10^{-8}$、$2\times10^{-4}$）。1 つめのケースでは、3 項目の特殊因子のうち 2 項目に
  余分な共有分散を入れてシミュレーションしたが、特殊因子がそれを吸収し、mirt でも flexpyirt でもどのペアも
  検出されない。単体テスト（`tests/test_m7_local_dependence_reduced.py`）は、因子分解した表を直積格子の総当たりの和と
  比較し（$7^4$ ノード。GRM 項目と欠測を含む双因子と two-tier。$X^2$ は相対 $10^{-10}$）、Q3 を `score()` の EAP での
  定義と比較し、`specific` に入れなかったテストレットが検出されることを確認する。**照合していないもの**: flexpyirt が
  推定した値はここでは比較しない（適合は V32 と V33）。2PL と GRM 以外の項目モデル。特殊因子が 4 つ以上の場合。
  Gauss–Hermite 格子（mirt の `residuals()` は等間隔）。**実装していないもの**: これらのモデルの `jsi()`
  （1 項目が主因子と特殊因子の傾きを持ち、mirt の `type = "JSI"` は 1 因子を要求する）。多母集団（双因子・two-tier
  モデルは単一群のみ）。
- **双因子モデル（V32、M7）**: シミュレーション 2 例を `tests/test_mirt_m7_bifactor.py` で照合する（通常の EM と
  SQUAREM。生成スクリプト `validation/r/m7_bifactor_reference.R` → `tests/reference/v32_bifactor.json`、mirt 1.46.1 の
  `bfactor()`、`optimizer = "NR"`、`accelerate = "none"`、`TOL = 1e-10`、`SE.type = "Oakes"`、$[-6, 6]$ 上で次元あたり
  31 点、すなわち特殊因子ごとに $31^2$ 格子 1 つ）。mirt の `fscores()` には双因子用の処理がなく 4 次元の直積格子全体で
  積分するが、これは同じ 1 次元格子上の分解した事後分布と一致する。そこで EAP は全パラメタを mirt の推定値に固定し、
  次元あたり 15 点（mirt では $15^4$ 節点）で比べる。どちらの例でも mirt の推定値での縮約対数尤度は mirt の値と相対
  $10^{-15}$ で一致し、EM と SQUAREM は単調で、Oakes は Hessian と $3\times10^{-16}$（共分散の要素）で一致する:
  - **V32a（`bifactor_2pl`、2PL、$J=15, N=2000$、`s1 = q01-q04`、`s2 = q05-q08`、`s3 = q09-q12`、`q13-q15` は
    一般因子のみ）**: `loglik` 相対 `2.2e-16`、項目パラメタ `1.9e-7`（EM、498 反復。SQUAREM は `5.3e-9`、80 反復）、
    Oakes SE 相対 `3.5e-7`（SQUAREM `8.9e-9`）、EAP $\theta$ `4.9e-14` / SD `8.7e-15`。
  - **V32b（`bifactor_grm`、GRM $K=4$、$J=12, N=2000$、4 項目のテストレット 3 つ）**: `loglik` 相対 `8.9e-16`、項目
    パラメタ `1.9e-8`（EM、188 反復。SQUAREM は `2.5e-9`、29 反復）、Oakes SE 相対 `2.5e-8`（SQUAREM `3.7e-9`）、
    EAP $\theta$ `4.9e-14` / SD `7.9e-15`。
  - 単体テスト（`tests/test_m7_bifactor.py`）は、縮約した尤度・期待度数・EAP を $(1+S)$ 次元の直積格子全体での
    総当たり積分と比べ（欠測、GRM 項目、3PL 項目、一般因子のみの項目を含めて $10^{-12}$ 以内）、特殊因子 1 つの
    双因子モデルを検証済みの 2 次元の経路（`with_factors(..., correlated=False)`、対数尤度 $10^{-12}$）と比べる。
- **two-tier モデル（V33、M7）**: シミュレーション 2 例を `tests/test_mirt_m7_two_tier.py` で照合する（通常の EM と
  SQUAREM。生成スクリプト `validation/r/m7_two_tier_reference.R` → `tests/reference/v33_two_tier.json`、
  mirt 1.48 の `bfactor(data, model, model2 = )`、`accelerate = "none"`、`TOL = 1e-10`、`SE.type = "Oakes"`、
  $[-6, 6]$ 上の次元あたり 15 点、つまり特殊因子ごとに $15^3$ 格子 1 つ）。V14 の 3 次元の例と同じく、M ステップの
  最適化は `BFGS`（`control = list(reltol = 1e-13, maxit = 500L)`）を使う。mirt の `NR` は `GroupPars` に数値
  ヘッセ行列を使うので、3,375 節点では非常に遅い。主因子間の相関は mirt の `COV_21`（分散はどちらも 1 固定）。
  mirt の `fscores()` は全次元の直積格子で積分するが、これは同じ 1 次元格子での分解した事後分布と等しい。EAP は
  全パラメタを mirt の推定値に固定して比較する。どちらの例でも、mirt の推定値での縮約対数尤度は mirt の値と
  $2.1\times10^{-15}$（相対）で一致し、`flexpyirt.loglik >= fixed_at_mirt.loglik` が成り立ち、EM と SQUAREM は
  単調で、Oakes はヘッセ行列と $6.2\times10^{-17}$（共分散の要素）で一致する:
  - **V33a（`two_tier_2pl`、2PL、$J=16, N=2000$、`F1 = q01-q08`、`F2 = q09-q16`、$\rho=0.5$、`s1 = q01-q04`、
    `s2 = q09-q12`、`s3 = q05, q06, q13, q14`。4 項目は主因子のみ）**: `loglik` 相対 `2.1e-15`、項目パラメタ
    `3.0e-7`（EM、192 反復。SQUAREM は `3.1e-7`、33 反復）、`cor_12` `2.2e-8`（SQUAREM `1.3e-8`）、項目の Oakes SE
    相対 `4.4e-7`（SQUAREM `4.6e-7`）、`cor_12_se` 相対 `7.3e-6`、EAP $\theta$ `6.9e-15` / SD `4.0e-15`（mirt 側は
    $9^5$ 節点）。
  - **V33b（`two_tier_grm`、GRM $K=4$、$J=12, N=2000$、`F1 = g01-g06`、`F2 = g06-g12`（`g06` が交差負荷）、
    $\rho=0.4$、`s1 = g01-g04`、`s2 = g07-g10`）**: `loglik` 相対 `1.1e-15`、項目パラメタ `7.8e-9`（EM、192 反復。
    SQUAREM は `1.6e-8`、30 反復）、`cor_12` `6.3e-9`（SQUAREM `3.9e-9`）、項目の Oakes SE 相対 `1.0e-7`（SQUAREM
    `1.1e-7`）、`cor_12_se` 相対 `1.6e-6`、EAP $\theta$ `7.1e-15` / SD `3.4e-15`（mirt 側は $15^4$ 節点）。
  - 単体テスト（`tests/test_m7_two_tier.py`）では、縮約した尤度・期待度数・EAP を、全 $(P+S)$ 次元の直積格子での
    総当たり積分と比べる（$10^{-12}$ 以内。欠測、GRM 項目、交差負荷項目、特殊因子のない項目を含む）。主因子 1 つの
    two-tier モデルは双因子の経路と、特殊因子 1 つのモデルは照合済みの 3 次元の経路（`with_factors()` で特殊因子の
    相関を 0 に固定。対数尤度が $10^{-12}$ で一致）と比べる。
- **合計得点分布のカーネル（V36、M7）**: `summed_score_distribution()`（DESIGN §18.1）を
  `tests/test_r_m7_sumscore.py` で照合する（fast tier。生成スクリプト `validation/r/m7_sumscore_reference.R` →
  `tests/reference/v36_sumscore.json`、poibin 1.6、mirt 1.48）。
  - **2 値項目（Poisson 二項分布）**: 確率ベクトル 5 例（`uniform_10`: $J=10$、$p\sim U(0.05, 0.95)$。
    `twopl_50`: $\theta=0.4$ での 2PL。`extreme_200`: $\theta=-3$ での 2PL。`rare_300`: $p\sim U(0.001, 0.02)$。
    `equal_40`: $p=0.3$）。絶対差の最大値: `"recursion"` と poibin の再帰式（累積分布）で `2.9e-15`、DFT-CF の
    確率関数で `5.8e-16`。`"fft"` と DFT-CF の確率関数で `6.1e-16`。`"normal"` と `method = "NA"` で `1.2e-15`。
    `"refined_normal"` と `"RNA"` で `1.3e-15`。`"poisson"` と `dpois` で `8.5e-16`（許容誤差は絶対 $10^{-13}$、
    `"poisson"` は相対 $10^{-11}$）。poibin の厳密値は累積分布か DFT-CF から来るので、確かめられるのは絶対精度だけ。
    裾の相対精度は、単体テストの総当たり列挙と二項分布の特別な場合で確かめる。
  - **多値項目**: GRM（$K=4$、$J=10$、$N=1500$）と、2PL 5 項目 + GRM 5 項目についての mirt の合計得点の表。
    参照値には mirt の 61 節点上のカテゴリ確率（`probtrace`）と重みを保存してあるので、試されるのはカーネルだけ。
    $N\sum_qw_qL(s\mid\theta_q)$ は mirt の `expected` 列と `3.1e-15`（相対）で一致し、カーネルから作った合計得点
    ごとの $\theta$ の EAP と事後 SD は mirt の値と `5.3e-15` / `3.1e-15` で一致する。
  - **S-$X^2$（V15）**: `_itemfit.lord_wingersky` はこのカーネルを呼ぶようになった。V15 の照合テストは、参照値と
    許容誤差を変えずに通る。
  - **単体テスト**（`tests/test_m7_sumscore.py`）: $K\in\{2,3,4\}$ が混在する場合の全反応パターンの列挙（相対
    $10^{-13}$、厳密な 2 方法とも絶対 $5\times10^{-16}$）、二項分布の特別な場合、$P=10^{-4000}$（2000 項目）での
    対数空間の再帰、全方法の `jit` / `vmap` / `grad`、勾配の恒等式
    $\partial P(S=s)/\partial p_j=P_{-j}(s-1)-P_{-j}(s)$。
  - **厳密な 2 方法の精度と速度**（61 節点、jit 済み、この検証用マシンの CPU、1 回あたりミリ秒）: $J=50, K=2$ で
    再帰 0.10、対数空間の再帰 2.7、FFT 0.51。$J=200, K=2$ で 1.0 / 49 / 6.8。$J=1000, K=2$ で 57 / 1200 / 174。
    $J=100, K=5$ で 2.9 / 178 / 9.7。FFT と再帰の絶対差の最大値はどの場合も $3\times10^{-16}$〜$1.1\times10^{-15}$
    だが、最小の確率は $10^{-31}$〜$10^{-308}$ なので、FFT はそこでは 1 桁も合わない。この実装では、厳密な方法の
    うち再帰のほうが精度も速度も上なので（特性関数の計算自体に $O(JS_{\max})$ かかる）、既定は再帰のままとし、
    FFT は比較用に提供する。
- **情報関数・期待得点・信頼性・合計得点 EAP（V37、M7）**: DESIGN §18.2 を `tests/test_mirt_m7_information.py` で
  照合する（slow tier、約 30 秒。生成スクリプト `validation/r/m7_information_reference.R` →
  `tests/reference/v37_information.json`、mirt 1.48、$[-6, 6]$ 上の 61 点）。どのモデルも mirt で推定し
  （`TOL = 1e-8`、収束）、その推定値を全パラメタ固定（`table=`、`free = False`）の flexpyirt の `FitResult` に
  入れるので、比べるのは統計量だけ。ケース: `twopl`（$J=12$、$N=2000$）、`twopl_missing`（$N=800$、8% MCAR）、
  `threepl`（$J=12$、$N=5000$）、`grm` と `gpcm`（$K=4$、$J=8$、$N=2000$）、`nominal`（$K=4$、$J=6$、$N=3000$）、
  `mixed`（2PL 4、3PL 3、GRM $K=4$ 3、GPCM $K=3$ 2、名義 $K=3$ 2。$N=5000$）、`twogroup`（2PL 6 + GRM $K=4$ 4、
  全項目不変、各群 $N=1500$。焦点群は $\hat\mu=0.480$、$\hat\sigma^2=1.590$）。全ケースでの差の最大値:
  - **`iteminfo()` / `testinfo()`**（$\theta\in\{-6,-4,-3.5,\dots,4,6\}$）: 項目情報量は絶対 `1.4e-14`
    （相対では `4.5e-9`。情報量が $10^{-6}$ 程度になる名義項目で生じる。mirt は
    $\sum_k[(P'_k)^2/P_k-P''_k]$ を計算しており、そこで桁落ちする）。テスト情報量は相対 `8.3e-13`。許容誤差は
    相対 $10^{-9}$ + 絶対 $10^{-12}$。
  - **`expected.item()` / `expected.test()`**: 絶対 `7.5e-15` / 相対 `2.1e-14`（許容誤差は同じ）。
  - **周辺信頼性**: `integrate(rel.tol = 1e-12)` で再計算した `marginal_rxx()` に対して `1.4e-15`、
    `marginal_rxx()` そのもの（R の既定の許容誤差、相対で約 $1.2\times10^{-4}$）に対して `4.5e-11`
    （許容誤差は絶対 $10^{-10}$ と $10^{-8}$）。2 群モデルの参照値は、標準化した等価な単一群モデル
    （$a^*=a\sigma$、$d^*=d+a\mu$、$N(0,1)$）の `marginal_rxx()` で、両群を通じて `1.0e-15`（厳しい許容誤差）と
    `1.4e-11`（既定）。mirt の `testinfo()` を使って
    $\sigma^2I/(\sigma^2I+1)\,\phi(\theta;\mu,\sigma^2)$ を直接 `integrate()` した値とも `1.0e-15` で一致する。
    mirt 自身の式を焦点群に当てはめた値（`marginal_rxx(extract.group(mg, "focal"))`）は 0.7288 で、不変な定義の
    値は 0.8337。これは定義の違い（DESIGN §18.2）であって精度の違いではない。テストでは両者が異なることを
    確かめている。
  - **`empirical_rxx()`**（`fscores(method = "EAP", full.scores.SE = TRUE)` に対して。欠測のあるケースと、
    2 群モデルの各群を含む）: `4.4e-16`（許容誤差 $10^{-9}$）。
  - **`fscores(method = "EAPsum", full.scores = FALSE)`**: EAP は `6.2e-15`、事後 SD は `9.4e-16`
    （許容誤差は絶対 $10^{-9}$）。`probability` $\times N$ と `expected` は相対 `7.8e-15`（許容誤差 $10^{-9}$）。
  - **`fscores(method = "EAPsum", full.scores = TRUE)`**（一意な反応パターンごと）: EAP は `6.2e-15`、SD は
    `9.4e-16`。`twopl_missing` では一意なパターン 660 個のうち 453 個に欠測があり、mirt はちょうどそれらに `NA` を
    返し、flexpyirt は NaN を返す（mirt は欠測のあるデータに対して `full.scores = FALSE` の表を作らないので、
    このケースに表の参照値はない）。
  - **照合しておらず `SpecificationError` になるもの**: 多次元モデルの信頼性・合計得点の表・EAPsum（情報量と
    期待得点は V43）。`EmpiricalHistogram`・
    `DavidianCurve`・`NormalMixture` での信頼性・合計得点の表・EAPsum。`multipleGroup` の全受検者をまとめた
    `empirical_rxx()`（`empirical_rxx_pooled` として保存）に対応するものは flexpyirt にない。flexpyirt は群ごとに
    報告する。
  - **単体テスト**（`tests/test_m7_information.py`、fast tier）: 2PL（$a^2PQ$）と 3PL（Birnbaum）の閉形式
    （$10^{-12}$）、2PL / 3PL / 4PL / GRM / GPCM / 名義のカテゴリ確率の中心差分（$10^{-8}$）、カテゴリ確率から
    求めた期待得点、6 項目の混合テストの全 288 反応パターンの総当たりによる合計得点の表（$10^{-12}$）、
    全期待値の法則、潜在尺度の線形変換に対する周辺信頼性の不変性（$10^{-13}$）、信頼性の範囲と、
    シミュレーションデータでの周辺・経験的信頼性の近さ、エラーの経路。
- **多次元の情報行列・方向別の情報量・期待得点（V43、M7）**: DESIGN §18.3 を
  `tests/test_mirt_m7_information_multidim.py` で照合する（低速層、約 40 秒。参照値生成
  `validation/r/m7_information_multidim_reference.R` → `tests/reference/v43_information_multidim.json`、
  mirt 1.46.1）。推定はしない: 各ケースで項目パラメタを `pars = "values"` で指定し、`TOL = NaN` で mirt の
  オブジェクトを作る（確認的モデルは `mirt()`、双因子と two-tier は `bfactor()` / `bfactor(model2 = )`）。
  flexpyirt には同じ値をすべて固定して与える。ケース: `cfa2_mixed`（10 項目: 2PL、3PL、$u<1$ の 4PL、
  GRM $K=3,4$、GPCM $K=3,4$、名義 $K=3$。4 項目が両方の因子に負荷）、`cfa3`（9 項目、2PL・3PL・GRM・GPCM、
  交差負荷 2 項目）、`bifactor`（12 項目、2PL + GRM $K=3$、一般因子と特殊因子 3）、`two_tier`（8 項目、
  2PL + GRM $K=3$、交差負荷 1 項目のある相関する主因子 2 と特殊因子 2）。点は各 15 個: $[-3,3]^D$ の一様
  乱数 12 点、全座標 $-5$、$\pm5$ の交互、原点。方向は $\sum_m\cos^2\alpha_m=1$ を満たす角度で 4–5 個
  （軸、対角線、余弦が負の方向を含む）。参照値生成スクリプトは、mirt の `testinfo(degrees = )` が mirt 自身の
  `multidim_matrix = TRUE` の行列から求めた $\mathbf u^\top(\sum_j\mathbf I_j)\mathbf u$ に一致すること
  （$10^{-10}$）も確かめる。全ケースでの最大の差:
  - **項目情報行列**（`iteminfo(multidim_matrix = TRUE)`）: 絶対 `1.1e-15`、相対 `1.0e-12`（極端な点で
    大きさ $10^{-4}$ 程度の要素）。テスト情報行列（その和）は絶対 `1.8e-15`。
  - **方向別の項目・テスト情報量**（`iteminfo` / `testinfo(degrees = )`、`direction = cos(degrees)`）:
    項目は相対 `1.0e-12`、テストは相対 `5.8e-14`。
  - **合成値の SE** $\sqrt{\mathbf u^\top\mathbf I^{-1}\mathbf u}$（mirt の行列の和を R の `solve()` で
    逆行列にしたもの。mirt の `plot(type = "SE")` は代わりに $1/\sqrt{I_{\mathbf u}}$ を描く。DESIGN §18.3）: 相対 `2.8e-14`。
  - **`expected.item()` / `expected.test()`**: 絶対 `4.8e-14` / 相対 `4.7e-15`。
  許容誤差はすべて相対 $10^{-10}$ と絶対 $10^{-13}$（傾きを 0 に固定したため 0 になる要素のため）。
  - **単体テスト**（`tests/test_m7_information_multidim.py`。単純構造と多母集団のテストは低速層）: 2 因子の
    単純構造モデルが、軸の方向で 2 つの 1 次元の部分テストに一致する（項目・テスト情報量、合成値の SE、期待得点。
    $10^{-12}$）、その行列がブロック対角。行列が厳密に対称・半正定値で、組み込みの項目族では階数 1。2PL の閉じた式
    $P(1-P)\mathbf a\mathbf a^\top$（$10^{-12}$）。方向別の情報量 $=\mathbf u^\top\mathbf I\mathbf u$、方向の
    スケールと符号に対する不変性、合成値の SE と直接の逆行列の一致、$\mathrm{SE}_{\mathbf u}\ge I_{\mathbf u}^{-1/2}$。
    数値的に特異な行列で SE が無限大。双因子モデルで各項目の行列が一般因子と自分の特殊因子の外で 0。多母集団モデルで
    群ごとのパラメタを使う。1 次元の `information_matrix` がスカラーの情報量。`theta` の形（配列、因子名で引く
    DataFrame、1 点）とエラーの経路。
- **図の数値（V48、#103）**: DESIGN §21 を `tests/test_mirt_v48_plots.py` で照合する（slow tier、約 20 秒。
  生成スクリプト `validation/r/v48_plots_reference.R` → `tests/reference/v48_plots.json`、mirt 1.48、TAM 4.3-25、
  $[-6, 6]$ の 61 点）。V37 と同じく mirt がすべてのモデルを推定し（`TOL = 1e-8`、収束）、その推定値をすべて固定した
  `FitResult` に入れる。区間は回答者の順序に依存するので、データは行ごとに保存する（ユニークなパターンと各行の
  パターン番号）。ケース: `twopl`（$J=10$、$N=1003$。余り 3 のため最初の区間に 1 人、最後の区間に 2 人多い）、
  `twopl_missing`（$N=1200$、10% MCAR。区間は項目ごとにその項目に回答した回答者で作る）、`grm`（$K=4$、
  $J=6$、$N=1500$）、`mixed`（2PL 3、3PL 3、GPCM $K=4$ 2、名義 $K=3$ 2。$N=3000$）、`twogroup`（2PL 5 + GRM
  $K=4$ 3、全項目を等値、群あたり $N=805$、焦点群の平均・分散を推定）、`gpcm_tam`（TAM 自身の GPCM 推定）。
  全ケースでの最大差:
  - **EAP 推定値**（区間の入力）と `fscores(method = "EAP")`: `7.1e-15`（許容 $10^{-9}$）。
  - **`empirical_item_curve()`** と `itemfit(fit_stats = "X2", return.tables = TRUE, group.bins = 10,
    mincell.X2 = 0, Theta = eap)`（項目ごと。mirt は 1 回の呼び出しで 1 項目の表を返す。`mincell.X2 = 0` で
    セル併合を止める。`multipleGroup` の推定結果は拒否されるので、群ごとに `extract.group()` とその群の
    `Theta` の行で呼ぶ。mirt 自身の群ごとの `itemfit()` も同じことをしている）: 区間の人数は mirt の行和と
    完全に一致、観測比率も一致（`0`）、期待確率 `4.6e-15`（許容 $10^{-9}$）、区間平均と mirt のラベル
    （小数 4 桁に丸めてある）`5.0e-5`（丸めの分。許容 $5\times10^{-5}$）。期待表は
    $N\,P(\bar\theta_b)$ なので、区間平均も全精度で確かめている。
  - **`item_probabilities()`** と $\theta\in\{-6,-4,-3.5,\dots,4,6\}$ での `probtrace()`: `2.9e-15`
    （許容 $10^{-12}$）。
  - **`wright_map_table()` の項目位置** と、$[-20, 20]$ での $\sum_{c\ge k}$`probtrace()`$-1/2$ の
    `uniroot(tol = 1e-13)`: `2.1e-14`。`coef(IRTpars = TRUE)` の $b$（2PL）・$b_k$（GRM）と: `1.1e-14`
    （許容 $10^{-9}$）。3PL 項目の閾値は当然 $b$ より小さい。TAM 自身の GPCM 推定値（傾きと切片は `B` と
    `AXsi` から読む）での `tam.threshold()` と: `8.4e-5`。TAM の二分法は区間が $10^{-4}$ を下回ると止まる
    （許容 $10^{-4}$）。
  - **照合していないもの**: mirt の $X^2$ / $G^2$ とセル併合、`empirical.plot` の Clopper–Pearson 区間
    （計算しない）、図そのもの。
  - **単体テスト・スモークテスト**（`tests/test_plotting.py`、fast tier）: mirt の区間の人数の規則、欠測の
    ある区間の総当たりでの再計算、閾値の閉形式（2PL の $-d/a$、GRM の $-d_k/a$、交点のある・ない 3PL 項目）、
    DIF のある 2 群、エラーの経路。すべての描画関数を Agg バックエンドで描き、描いたデータが DataFrame と
    等しいこと。matplotlib を import できないときの `MissingDependencyError`。CI では matplotlib のない環境で
    `scripts/check_plotting_without_matplotlib.py` も実行する。
- **DIF のスクリーニング、Wald 検定、効果量（V49、#104）**: DESIGN §16.22 を
  `tests/test_mirt_m5_dif_screen.py` で照合する（slow tier、約 7 分。生成スクリプト
  `validation/r/m5_dif_screen_reference.R` → `tests/reference/v49_dif_screen.json`、mirt 1.48。すべての推定と
  推定し直しで `optimizer = "NR"`、`accelerate = "none"`、`TOL = 1e-10`、$[-8,8]$ の 81 点。時間のかかる
  `DIF()` の結果は `V49_CACHE=<file.rds>` で生成スクリプトの実行間に保存できる）。データ: 1200 人の 2 群（2PL 8
  項目と段階反応 4 項目 $K=3$。q02 の識別力、q04・q07 の切片、q09 の切片に DIF。焦点群 $N(0.4, 1.3)$）と 800 人の
  3 群（2PL 8 項目、g3 で q03 の切片に DIF）。
  - **`"all_others"`** を `DIF(<完全不変>, scheme = "drop", p.adjust = "BH")` と全パラメタおよび切片だけで照合
    （2 群と 3 群）: $X^2$ は $1.5\times10^{-11}$、`df` は完全一致、検出された項目は同じ。
  - **逐次戦略** を `DIF(scheme = "drop_sequential" / "add_sequential", seq_stat = 0.05, p.adjust = "BH")` と
    `max_run` 2・3・`Inf` で照合（flexpyirt の `max_iter` = `max_run` − 1）: 各ラウンド数で検出された項目が同じ、
    検出された項目の最終検定（mirt の出力）の $X^2$ は $1.5\times10^{-11}$、最終モデルの対数尤度
    （`return_seq_model = TRUE`）は相対 $1.5\times10^{-15}$。このデータでは 1 ラウンド目から検出結果が変わらない
    （どちらの戦略も 2 ラウンドで収束）。反復そのものは単体テスト（`tests/test_m5_dif_screen.py`）で確かめる。
    mirt の逐次ループは `items2test` 内の位置で項目名を引くので、生成スクリプトは先頭からの `1:k` を検定する
    （アンカーは最後の項目）。
  - **Wald** を Oakes の SE（`SE.type = "Oakes"`）つきのアンカーモデルでの `DIF(Wald = TRUE)` と照合（両方を
    独立に推定）: $W$ は相対 $2.7\times10^{-7}$、`p` / `adj_p`（Holm）は相対 $1.2\times10^{-7}$。
  - **効果量** は部分不変モデル（q02、q04、q07、q09 が自由）と不変モデルの mirt の推定値を、$[-6,6]$ の 201 点
    （DRF の `quadpts`・`theta_lim` と `RMSD_DIF()` の格子）の固定 `FitResult` に入れて照合: 符号つき・符号なしの差
    （焦点群と参照群の密度）と DTF を `mirt:::calc_DRFs(best_fitting = TRUE)` と $1.1\times10^{-15}$、EAP は
    $6.7\times10^{-15}$、ESSD と ETSSD を `empirical_ES()`（`Theta.focal` は同じ格子の EAP）と
    $2.2\times10^{-15}$、両群・両モデルの RMSD を `RMSD_DIF(probfun = FALSE)` と $9.7\times10^{-16}$。許容誤差:
    $X^2$ $10^{-8}$、$p$ 相対 $10^{-3}$（mirt の `p` は `1 - pchisq()` で小さな $p$ では不正確）、対数尤度 相対
    $10^{-8}$、$W$ 相対 $10^{-5}$、効果量 $10^{-12}$。
  - **mirt との違い**: mirt 1.48 の `DRF(den.type = "focal" / "reference")` は止まる（`add_std.DRF()` が未定義の
    `VAR` を参照する）ので、生成スクリプトは `DRF()` の点推定を計算する `calc_DRFs()` を呼ぶ。mirt の `DRF()` の
    既定の密度（`best_fitting = FALSE`、データの事後期待度数）は再現しない（DESIGN §16.22）。逐次方式で mirt は
    検出された項目だけを返すが、`DIFScreenResult.table` は検定した全項目を持つ。
- **標本ウェイト（V34、M7）**: mirt の `survey.weights`（mirt 1.48、`optimizer = "NR"`、`TOL = 1e-10`、
  `SE.type = "Oakes"`）。参照ファイルは行ごとのウェイトとともに元の行を保存するので、ウェイトを足し合わせる
  パターン圧縮も比較の対象になる。V34a: シミュレーションの 2PL（$J=10$、$N=1000$）、合計点と関係する対数正規
  ウェイト、正規化なし（$\sum w=1541.7$）、ウェイト 0 が 5 行。V34b: Science の GRM（$N=392$）、合計を $N$ に
  正規化した一様ウェイト。V34c: 各 800 人の 2 群、アンカー q01–q05、focal 群の平均と分散を推定、5% の MCAR 欠測、
  2 群で合計の異なるガンマウェイト（$[-8,8]$ の 81 点）。V34d: FIPC（q01–q05 を固定、潜在分布の平均と分散を推定、
  81 点）、合計を $N$ に正規化した対数正規ウェイト。V34e: 双因子 2PL（`bfactor()`、$J=9$、3 項目ずつの特殊因子 3 つ、
  $N=1000$、$[-6,6]$ の各軸 21 点）、正規化しない対数正規ウェイト（$\sum w=1467.6$）: 対数尤度
  $4.7\times10^{-16}$（相対）、パラメタ $9.5\times10^{-7}$、Oakes・Hessian の SE $2.2\times10^{-6}$（相対）、
  AIC・BIC $3.8\times10^{-11}$。V34a–d の差の実測値（通常の EM・SQUAREM の最大）: 対数尤度
  $1.8\times10^{-15}$（相対）、パラメタ $7.6\times10^{-8}$、Oakes SE $1.1\times10^{-7}$（相対）、flexpyirt の
  Hessian SE と mirt の Oakes $1.1\times10^{-7}$（相対）、AIC・BIC $5.1\times10^{-11}$。いずれも共通の許容誤差内。
  mirt の BIC はウェイトの和を $N$ として使う（flexpyirt も同じ。DESIGN §17.4）。ウェイトの合計が行数と異なる
  V34a がこれを確かめる。どの参照値も同じデータのウェイトなしの推定とは異なる（対数尤度が $10^{-3}$ 超、
  パラメタが $10^{-3}$ 超の差）ので、ウェイトを無視すればテストは落ちる。**R と照合していないもの**: 整数ウェイトと
  行の複製の一致（欠測のある 2PL、通常の EM と SQUAREM での 2 群 GRM、経験ヒストグラムの FIPC、MAP、双因子モデルと two-tier モデル）、
  ウェイト 0 の行と行の削除の一致、ウェイトの定数倍は、恒等式として `tests/test_m7_weights.py` で確かめる。
  Oakes・Hessian の SE は mirt と一致するが、標本ウェイトのもとでは正しい分散推定量ではない（DESIGN §17.4）。
  項目適合度、M2、局所依存、JSI、DIF、モデルに基づく平行分析は、ウェイト付きの推定結果に対してエラーを出す。
  テスト: `tests/test_mirt_m7_weights.py`。参照値生成: `validation/r/m7_weights_reference.R`。
- **ロバスト標準誤差（V35、M7）**: `fit(se="crossprod" | "sandwich")`（DESIGN §17.5）を mirt 1.48 の
  `SE.type = "crossprod"` / `"sandwich"` と照合する。生成スクリプトは mirt のパラメタ表（`mod2values`）と
  `vcov` の行列全体を書き出し、各行にそのパラメタの最初の `parnum` を付けるので、テストは mirt の解を再現して
  行列全体を比べる。
  **ケース**（`validation/r/m7_robust_se_reference.R`、`tests/reference/v35_*.json`）: 歪んだ特性と 5% の
  MCAR を持つ 3PL のデータに当てはめた 2PL（$J=12$、$N=2000$。わざと誤ったモデルで、サンドイッチは下の
  尺度で Oakes の共分散と最大 0.49 違う）、3PL 4 項目 + GRM(4) 3 項目 + GPCM(3) 3 項目 + 名義(3) 2 項目
  （$N=5000$）、$a\sim N(1.2, 0.5)$・$d\sim N(0, 2)$ の事前分布を付けた 2PL の MAP（$N=300$）、アンカー
  6 項目で focal の平均・分散が自由な 2 群（$[-8,8]$ に 81 点）、5 項目を固定し潜在分布の平均・分散を
  自由にして 4 項目の傾きを等値にした FIPC、交差負荷のある相関 2 因子（$31^2$ 点）、相関 3 因子（$15^3$ 点）、
  FIPC の EH。
  **mirt の解での比較**（flexpyirt の問題を mirt の推定値で組み立てる。尺度は行列全体の
  $\max_{ij}\lvert v_{ij}-v^{\text{mirt}}_{ij}\rvert/\sqrt{v^{\text{mirt}}_{ii}v^{\text{mirt}}_{jj}}$）:
  対数尤度は相対 $\le3.6\times10^{-15}$ で一致し、パラメタの対応が正しいことが確かめられる。クロス積の
  共分散は $\le1.3\times10^{-11}$（2PL $8.9\times10^{-15}$、混合 $4.9\times10^{-13}$、MAP
  $2.6\times10^{-15}$、2 群 $1.3\times10^{-11}$、FIPC $9.9\times10^{-15}$、2 因子 $6.2\times10^{-15}$、
  3 因子 $2.0\times10^{-14}$）、サンドイッチは mirt が NR の M-step を使う 6 ケースで $\le2.7\times10^{-8}$
  （$2.3\times10^{-10}$、$1.4\times10^{-9}$、$1.1\times10^{-10}$、$2.7\times10^{-8}$、
  $1.1\times10^{-8}$、$1.6\times10^{-9}$）、3 因子で $1.4\times10^{-5}$。サンドイッチの差は mirt の
  Oakes の Hessian（差分近似）による。許容誤差は $10^{-9}$ と $10^{-6}$（3 因子のサンドイッチは $10^{-4}$。後述）。
  **通しの比較**（flexpyirt 自身の初期値からの `fit()`、`BAEM(tol=1e-9)`）: mirt が NR の M-step を使う
  6 ケースで、どちらの種類でも自由パラメタは mirt と $4.1\times10^{-8}$ 以内、標準誤差は相対
  $4.6\times10^{-8}$ 以内。3 因子では $5.0\times10^{-7}$ と $6.6\times10^{-6}$。許容誤差は $10^{-6}$ と $10^{-5}$。
  3 因子のケースでは mirt は BFGS を使い（V14 と同じ。$15^3$ の格子では NR が非常に遅い）、推定値でのスコアが
  $5.6\times10^{-6}$ のところで止まる（NR では $\le2.9\times10^{-7}$）。そのためこのケースだけ許容誤差を
  100 倍に広げる（mirt の解でのサンドイッチとパラメタは $10^{-4}$、標準誤差は $10^{-3}$）。
  **下方漸近線。** mirt の `vcov` は $\operatorname{logit}g$ についてのものなので、テストは mirt の行列を
  ヤコビアン $g(1-g)$ で変換する。
  **事前分布。** mirt は flexpyirt と同じく $-\nabla^2\log\pi$ をクロス積に加える（`SE.simple` の
  `Igrad + Iprior`）。照合するのは正規事前分布だけである。mirt の `lnorm`・`expbeta` の事前分布の Hessian は
  誤っている（V7）ので、これらは単体テストで確かめる（事前分布の有無による行列の差が、対数事前分布の
  自動微分の Hessian に一致する）。
  **経験ヒストグラム。** mirt のクロス積は flexpyirt と同じくヒストグラムを固定するので、mirt の項目推定値と
  ヒストグラムで直接比べる: $6.2\times10^{-15}$。mirt の `"sandwich"` は Oakes の Hessian を使うが、EH ではこれは
  ヒストグラムを固定した Hessian ではない（V6）。その行列は flexpyirt と 0.049（標準誤差で最大 2.4%） 違う。そこでサンドイッチは、
  mirt の Richardson の共分散 $V_R$（ヒストグラムを固定した Hessian。DESIGN §15.35 の定義）と mirt の
  クロス積の共分散 $V_C$ から組み立てた $V_R V_C^{-1} V_R$ と比べる: $1.4\times10^{-8}$（Richardson は差分近似の
  Hessian。flexpyirt の Oakes の共分散と $V_R$ の差は $7.1\times10^{-9}$）。許容誤差は $10^{-6}$。EH の参照値は mirt で `TOL = 5e-7` を使う
  （V6 と同じ値。1.49 からはヒストグラムも落ち着く必要がある）。mirt 自身の推定値とヒストグラムでの
  比較なので影響はない。EH の通しの比較は、V6 に書いた理由で行わない。
  **`"sandwich.Louis"`。** パンを Louis の式で計算した同じ推定量である。潜在分布のパラメタが自由でない
  ケース（2PL、混合、MAP）では mirt の行列は `"sandwich"` と一致する（flexpyirt はどちらとも
  $\le8.8\times10^{-10}$ で一致）。潜在分布の平均・分散・相関が自由なケース（2 群、FIPC、2 因子）では mirt の
  Louis のパンが誤っており（`SE.type = "Louis"` 自体が行列を返さない）、`"sandwich.Louis"` は上の尺度で
  1.0〜7.0 ずれる。別の推定量ではないので提供しない。#370 で追跡する。
  **対象外。** `DavidianCurve`・`NormalMixture`: mirt はどちらの種類も計算しないので、flexpyirt は
  `SpecificationError` を出す。双因子・two-tier モデルも `SpecificationError`（mirt は対応している。スコアのカーネルが
  次元縮約にまだ対応していない）。多母集団の多次元モデルと 4PL・PCM・Rasch の項目は同じコードを通るが、V35 に
  専用のケースはない。標本ウェイトつきの版とクラスタロバスト版は V57。
  テスト: `tests/test_mirt_m7_robust_se.py`。単体テスト（`tests/test_m7_robust_se.py`）: チャンク分割した
  スコアと密な前向き自動微分のヤコビアンの一致（任意のチャンクサイズ。欠測、事前分布付きの混合形式、
  共有パラメタのある 2 群、2 因子、EH）、$\sum_p c_ps_p$ と勾配の一致、正しいモデルで $N=20{,}000$ のとき
  標本誤差の範囲で $B=H$（標準誤差は 3% 以内）、$B=H$ を強制するとサンドイッチが Oakes の共分散に
  一致すること、行を 2 倍にすると共分散が半分になること、`b_se` と `link()` が選んだ共分散を読むこと、
  JSON の往復、拒否するケース。
- **モデル比較と回答データのシミュレーション（V54、#109、DESIGN §24）**:
  - **`compare_fits()` と `anova()`**: 各モデルを mirt（`optimizer = "NR"`、`accelerate = "none"`、
    `TOL = 1e-10`）と flexpyirt（`BAEM(tol=1e-9)`）で同じグリッドを使って推定し、表全体を比べる: V11a の
    データ（$[-6, 6]$ の 61 点）で Rasch / 2PL / 3PL、V8b のデータで PCM / GPCM、V4 のデータ（$[-8, 8]$ の
    81 点）で全項目不変の 2 群 2PL（焦点群の平均と分散は自由）とアンカー q01–q05 のみのモデル、最後の項目だけ
    群間で自由なモデル（$p=0.188$ なので、0 から離れた $p$ 値も確かめる）。`n_params` は mirt の `nest` と
    厳密に一致し、対数尤度と 4 つの情報量規準は $5\times10^{-11}$、$X^2$ は $1.4\times10^{-11}$、$p$ は
    $7\times10^{-13}$ で一致する（許容誤差は絶対値で $10^{-7}$、$10^{-7}$、$10^{-9}$）。mirt は
    $p<10^{-16}$ で $p=0$ を表示する（`1 - pchisq()`）。flexpyirt は上側確率を返す。
  - **`simulate_responses()` の決定的な部分**: 乱数列は R と一致させられない（`simdata()` は R の乱数生成器を
    使う）ので、参照値は項目パラメタ・$\theta$・一様乱数を固定して作る。9 項目（Rasch、2PL ×2、3PL、4PL、
    graded $K=3,4$、GPCM $K=4$、採点係数が自由な名義反応 $K=4$）を 400 個の $\theta$（$\pm6$、$\pm3$、0 を含む）
    で、2 因子モデル（2PL、graded $K=3$、3PL。交差負荷の項目 1 つ）を 300 点で評価し、flexpyirt の
    カテゴリ確率は `probtrace()` と $10^{-12}$ で一致し、R で $x=\#\{k<K-1: u>F_k\}$ により得た回答を
    厳密に再現する。
  - **`simulate_responses()` の分布の確認**（モンテカルロ、$|z|<4.5$）: 6 万人分の生成データ（Rasch・2PL・
    3PL・4PL・GRM・GPCM・名義反応の混在、$N(0.3, 1.4)$）と 2 群（3 万人と 4 万人）のカテゴリ比率と合計得点の
    分布が、モデルが導く周辺分布（同じカーネルと Lord–Wingersky 再帰（V36）の 81 点 Gauss–Hermite 求積）と
    一致する。潜在特性は指定した共分散を持つ（2 因子、特殊因子 2 つの双因子。同じ特殊因子の項目どうしは相関が
    高い）。`NormalMixture` と推定した `DavidianCurve` からの値は厳密な累積分布関数に対する
    Kolmogorov–Smirnov 検定（0.1% 水準）を通り、推定した `EmpiricalHistogram` からの値はグリッドの点で、
    頻度が推定された重みと一致する。
  - **復元**: 混在形式のテストで 2 万人分の生成データに `fit()` を当てはめると、すべての項目パラメタが生成値から
    4.5 SE 以内、各群 8000 人の 2 群の当てはめで焦点群の平均と分散（0.5、1.3）が 4.5 SE 以内に戻る。`FitResult`
    と、その推定値を与えた `Model` は同じキーから同一のデータを作り、データは `key` から再現できる。
  テスト: `tests/test_mirt_v54_compare_fits.py`、`tests/test_v54_simulate.py`。参照値の生成:
  `validation/r/v54_compare_simulate_reference.R`。

- **IRT 等化と素点-尺度得点変換表（V51、#106）**: DESIGN §23 を `tests/test_r_equating.py` で照合
  （生成スクリプト `validation/r/v51_irt_equating_reference.R` → `tests/reference/v51_irt_equating.json`。
  mirt 1.48、equateIRT 2.5.2、SNSequate 1.3.5、equate 2.0.9）。パラメタは推定しない: 項目パラメタは R で決めて保存し、
  潜在分布は $[-6,6]$ の等間隔 61 点上の $N(0,1)$、リンクは $\theta_Y=A\theta_X+B$（2 値 $A=1.15$, $B=-0.25$、
  多値 $A=0.9$, $B=0.3$）。速いテスト層は保存したパラメタから直接フォームを作り、カーネルと変換の規則を確かめる。
  遅い層は同じ値に固定した推定結果で `irt_equate()`・`score_distribution()`・`scale_table()` を通して全比較を繰り返す。
  最大差:
  - **2 値の真値等化**（20 + 20 項目、3PL はそれぞれ 12・9 項目、$\sum c=2.317$・$1.477$）: 曲線の値域内の得点は
    equateIRT 自身の Newton 解（`score_compute`。$|\Delta\theta|<10^{-6}$ で止まり誤差は約 $10^{-12}$）と比べて、
    等化得点 `2.4e-12`、$\theta$ `1.2e-12`（許容 $10^{-9}$）。全得点で SNSequate と比べて、$\sum c$ 以下の
    Kolen & Brennan の補間と最高点は `2.4e-15`（許容 $10^{-11}$）。値域内は SNSequate が使う `uniroot()` の既定許容値
    による `1.2e-4`（許容 $10^{-3}$。補助的な確認）。
  - **2 値の観測得点等化**: 両母集団に同じ節点と重みを与えた equateIRT の OSE、$w_1=1$, $0$, $0.5$: `5.7e-14`
    （許容 $10^{-11}$）。
  - **多値・混合形式の真値等化**（新: 4 GRM $K=4$ + 6 2PL、最高点 18。旧: 3 GPCM $K=3$ + 2 GRM $K=4$ + 5 3PL + 3 2PL、
    最高点 20、$\sum c=0.795$）: 多値フォームの IRT 等化を行う R パッケージはないので、新フォームの `expected.test()` を
    `uniroot(tol = 1e-13)` で解き、旧フォームの `expected.test()` を $A\theta+B$ で評価した参照を作った:
    $\theta$ `5.5e-13`、等化得点 `9.3e-13`（許容 $10^{-9}$）。
  - **モデル上の分布**: `probtrace()` 上の R の Lord–Wingersky 再帰は、R 内で mirt の
    `fscores(method = "EAPsum", full.scores = FALSE)` の `expected` / $N$ と $10^{-12}$ で一致。flexpyirt の分布は
    どの母集団でも両者と相対 `5.6e-15`（許容は相対 $10^{-11}$）。
  - **多値の観測得点等化**: 2 つの合成分布に対する `equate::equate(type = "equipercentile")`: `4.5e-9`。equate は
    パーセンタイル順位と累積分布を小数 10 桁に丸める（`equate:::equip`）ので、得点では約 $10^{-10}/g(y)$
    （許容 $10^{-8}$）。同じ分布で flexpyequate の等パーセンタイル等化とは `2.5e-14` で一致し、単体テストでは
    確率 0 を含む乱数の分布で両者を $10^{-12}$ で比べる。
  - **旧多値フォームの素点-尺度得点変換表**（slope 10、intercept 50、境界 25 と 75、整数に丸め）: 真値
    （`expected.test()` の `uniroot()` による $\theta$、SE は $1/\sqrt{\texttt{testinfo}}$）: $\theta$ `2.3e-12`、SE 相対
    `1.2e-12`。EAPsum（mirt `fscores`）: $\theta$ `5.6e-15`、SE 相対 `1.6e-15`。丸めた尺度得点は一致。
  - **R で照合していないもの**: 4PL の上側漸近線の補間、多母集団のフォームと母集団、リンクは
    `tests/test_equating.py` で `expected_score()`・`item_information()`・`summed_score_table()` と DESIGN §23 の式に
    対して単体テストする。EH・Davidian・混合の母集団は `link()` と同じ推定格子（`_fitted_grid`）から作り、等化としての
    テストは別にない。
- **受験者適合度と残差にもとづく項目適合度（V53、#108）**: DESIGN §25。V37 のデータと mirt の推定値を再利用する
  （全パラメタ固定、$[-6, 6]$ の 61 点）。ケースと推定法（EAP・MAP・ML・WLE）ごとに、R スクリプトは mirt の
  `fscores()`、全データでの `personfit(m, Theta = )`（最初の 300 個の一意なパターンを保存）と
  `itemfit(m, fit_stats = "infit", Theta = )`（EAP・MAP・WLE。ML の無限大の推定値は mirt が置き換えるため除く）を計算する。
  **mirt の $\theta$ で**（保存した推定値でカーネルを評価）: $l_z$・infit・outfit とその $z$ 値は 8 ケース・4 推定法の
  すべてで $8.3\times10^{-9}$（相対）以内、$l_z^*$ は DESIGN §25 の 3 項を R で再計算した値（`probtrace()` と中心差分、
  `iteminfo()`）と $|\hat\theta|\le10$ で $2.8\times10^{-8}$ 以内。それより外（3PL の平坦な裾での mirt の ML、V13 の欠測時の
  極値）では中心差分の精度が落ち、flexpyirt は NumPy での解析的な計算と一致する。**端から端まで**（flexpyirt 自身の推定値。
  mirt との差は EAP $5.6\times10^{-15}$、MAP $2.9\times10^{-6}$、ML $1.2\times10^{-5}$、WLE $2.6\times10^{-6}$ まで）:
  受験者の統計量は $2.0\times10^{-5}$ 以内、項目の統計量は $3.1\times10^{-5}$ 以内。**Rasch**: mirt の WLE 推定値で
  $l_z$・infit・outfit が `sirt::personfit.stat()` と $3.7\times10^{-13}$（相対）以内で一致（mirt と sirt の差は
  $1.8\times10^{-15}$）。**mirt との既知の差**（DESIGN §25 の 5 項）: 受験者の `z_outfit` は $n^2$（回答項目数）を使うが
  mirt の `personfit()` は $J^2$ を使い、mirt の `itemfit()` は項目の `z.outfit` で項目ごとの回答者数を行方向に再利用する。
  どちらも欠測があるときだけ効くので、参照値ではこれらの $z$ 値を mirt 自身の残差モーメント（`attr(m, "inoutfitreturn")`）
  から計算し直し、欠測のないデータでは mirt の値とも直接比べる。**$l_z^*$ には R パッケージの参照値がない**（`PerFit` は
  ここではインストールできず、その `lzstar()` は 2 値項目のみ）。R での再計算に加え、`tests/test_person_fit.py` で
  2PL での Snijders (2001) の閉じた式（ML・MAP・WLE、$10^{-10}$）と比べ、帰無分布をシミュレーションする（2PL、$J=20$、
  $N=3000$、真のパラメタ）: ML と WLE で $l_z^*$ の平均は標本誤差の範囲で 0、SD は $[0.93, 1.07]$ に入り、$l_z$ の SD は
  0.93 未満。これで $l_z^*$ を照合済みとしてよいかはオーナーが判断する（#108）。テスト:
  `tests/test_mirt_v53_person_fit.py`、`tests/test_person_fit.py`。参照値の生成: `validation/r/person_fit_reference.R`。

- **多数の群（V55、#79、DESIGN §26）**: `tests/test_mirt_v55_many_groups.py`（参照値は
  `validation/r/v55_many_groups_reference.R`。mirt は `optimizer = "NR"`、`accelerate = "none"`、`TOL = 1e-10`、
  $[-8, 8]$ の 81 点。mirt は 2596 回の EM サイクルと 20 分を要した）。10 群なので flexpyirt は群ブロック化した
  E-step を通る（テストで確認）。`BAEM(tol=1e-9, squarem=True)`（329 反復）で、対数尤度の差 $1.5\times10^{-11}$、
  項目と潜在分布の推定値 318 個すべてが $5.6\times10^{-8}$ 以内、Oakes の SE が相対 $5.7\times10^{-8}$ 以内、
  EAP とその SD が $4.5\times10^{-8}$ 以内（許容誤差は相対 $10^{-6}$、$10^{-4}$、相対 $10^{-3}$、$10^{-5}$）。
  ブロック化した経路と平坦な経路（すべてのパターンをすべての群で評価する。`tests/test_many_groups.py`、2 群と 3 群、
  GRM 項目と 5% 欠測を含む）: 固定したパラメタでの期待度数・対数尤度・EAP が $10^{-10}$ 以内、Oakes と Hessian の
  情報行列が（最大要素に対して）$10^{-9}$ 以内、ブロックを Oakes のサブチャンクに分けても同じ。推定結果は推定値
  $10^{-6}$・SE 相対 $10^{-5}$ 以内（和の順序が違うので EM の反復は丸め誤差の水準で異なる）。

- **群ごとの Davidian 曲線と正規混合（V56、#75、DESIGN §27）**: `tests/test_mirt_v56_multigroup_shapes.py`（参照値は
  `validation/r/v56_multigroup_shapes_reference.R`。$[-6, 6]$ の 61 点）。mirt の `multipleGroup()` は平均・分散が自由な
  Davidian の群を受け付けず、`dentype = "mixture-k"` は潜在クラスモデルなので、V19・V22 と同じく mirt に `customGroup` で
  flexpyirt の厳密な離散化モデルを推定させ（BFGS、`TOL = 1e-10`）、その解を独立な R の周辺対数尤度上の Newton ステップで
  磨く（中心差分、Richardson Hessian。最終の max |grad| $\le 3\times10^{-6}$）。参照 SE は R の Hessian の逆行列。磨いた点での
  mirt の Oakes SE は証拠として保存する（R の Hessian と相対 $5\times10^{-4}$ で一致）。EAP は磨いたパラメタから R で計算する。
  S-X2 は、各群の推定値で項目と密度を固定した 1 群の mirt オブジェクトでの `itemfit()` から得る。`use_dentype_estimate = TRUE`
  が必要で、これがないと mirt の S-X2 は群の平均・分散の正規事前分布で積分する（V56 の作成中に判明。そのときは値が 3 程度
  ずれる）。Davidian と混合の尤度は形について多峰なので（3 群目が正規だったケースは極大が複数あり角度の SE が 16–19 だったので、
  歪んだ群に置き換えた）、テストは各群の潜在パラメタを参照値を有効数字 2 桁に丸めた値から始める。`BAEM(tol=1e-10, squarem=True)`
  での結果: 対数尤度が $2\times10^{-11}$ 以内（相対 $2\times10^{-15}$）、項目と潜在分布の推定値がすべて $1.1\times10^{-7}$ 以内、
  SE が R の Hessian と相対 $1.3\times10^{-4}$ 以内（最大は数値 Hessian の精度が最も低い焦点群の混合の `rmean_2`）、EAP と
  その SD が $4.4\times10^{-8}$ 以内、S-X2 が $4\times10^{-8}$ 以内で、$df$ は mirt の $df$ から項目と群の自由な潜在分布
  パラメタの数を引いたものに等しい（mirt の固定したオブジェクトには自由パラメタがない）。許容誤差は相対 $10^{-8}$、$10^{-4}$、
  相対 $10^{-3}$、$10^{-5}$、$10^{-4}$。内部の検査（`tests/test_multigroup_latent_shapes.py`）: Oakes = Hessian の SE、
  `phi_*` をすべて 0 に固定した Davidian モデルが 2 群の `Normal` モデルを対数尤度 $10^{-8}$ で再現、`link()` の既定の重みと
  空パターンの EAP が各群の密度を使う、群ごとの混合の警告、JSON の往復（スキーマ 8）、アンカーつきの点から始めた FIPC。

- **重み付き・クラスタロバストなサンドイッチ（V57、#84、#85。DESIGN §17.6）**:
  `tests/test_mirt_v57_weighted_cluster_se.py`（参照値 `validation/r/v57_weighted_cluster_se_reference.R`。
  `optimizer = "NR"`、`TOL = 1e-10`、$[-10, 10]$ 上の 101 点）。mirt には標本設計に基づく重み付き
  サンドイッチがなく（`survey.weights` つきの `SE.type = "sandwich"` は中央の行列が $\sum_iw_is_is_i^\top$。
  R スクリプトはこの読みを $1.3\times10^{-10}$ で確認する）、クラスタロバスト版もないので、参照値は R で計算する。
  ブレッドは mirt の重み付き Oakes 共分散、個人ごとのスコアは mirt のグリッドと正規化した正規事前分布の上での
  各人の周辺対数尤度の `numDeriv::jacobian`（Richardson）で、mirt の微分のコードとは独立に書いた
  （`estfun.AllModelClass` と $4.8\times10^{-9}$ 以内で一致し、重み付きスコアの和は $\le10^{-4}$）。群間で
  等値制約したパラメタのスコアは合計する。保存するもの: `weighted` $H^{-1}(\sum_iw_i^2s_is_i^\top)H^{-1}$、
  $\frac{G}{G-1}\sum_cu_cu_c^\top$ を使う `cluster`、ウェイトなしのクラスタの中央の行列、`singleton`（1 人
  1 クラスタ、$\frac{N}{N-1}\sum_iw_i^2s_is_i^\top$）、mirt の Oakes・crossprod・sandwich。ケース:
  (a) `school_2pl`、2PL $J=10$、25 人 × 40 校で $\theta$ に学校効果（SD 0.6）、ウェイト = 学校の係数 × 個人の
  係数、3% MCAR、(b) `twogroup`、2PL $J=8$、40 人 × 30 校の中で参照群 / 焦点群を無作為に割り当て、アンカー
  q01–q05、焦点群の平均・分散は自由、焦点群のウェイトは 1.5 倍。mirt の推定値での検査（mirt の値で
  flexpyirt の問題をコンパイルし、`fit()` 自身の `_sandwich_meat` を使う）: 参照値から戻した中央の行列
  （$M=V_{\mathrm{oakes}}^{-1}VV_{\mathrm{oakes}}^{-1}$。mirt の差分によるブレッドからスコアを切り離す）は
  $\sqrt{m_{ii}m_{jj}}$ に対して $10^{-7}$ 以内（実測 $\le1.2\times10^{-9}$）、ウェイトつきの `se="crossprod"` は
  mirt と $10^{-9}$ 以内（実測 $4.4\times10^{-10}$）、flexpyirt の Oakes ブレッド × 重み付きクロス積 × ブレッドは
  mirt の重み付きサンドイッチと $10^{-6}$ 以内（実測 $1.4\times10^{-9}$）。通し
  （`fit(..., weights=, cluster=, se="sandwich")`、`BAEM(tol=1e-10)`）: 対数尤度は相対 $10^{-9}$、推定値は
  $10^{-6}$ 以内（実測 $7\times10^{-8}$）、SE は相対 $10^{-5}$ 以内（実測 $1.7\times10^{-7}$）。クラスタ / 重み付きの
  SE の比は 0.74〜2.13。単体テスト（`tests/test_weighted_cluster_se.py`）: 二乗ウェイトとクラスタのカーネルを
  密な前進モードの個人スコアと照合（2 群、群をまたぐクラスタ、複数チャンク）、1 人 1 クラスタ
  $=\frac{N}{N-1}\times$ 重み付きサンドイッチ（$10^{-10}$）、単位ウェイトはウェイトなしのサンドイッチ（クラスタ
  ありも）、ウェイトの定数倍への不変性、ウェイト 0 の行はクラスタごと除く、クラスタのラベルの付け替え、
  クラスタの中央の行列への事前分布の曲率の加算、ウェイトつき `crossprod` $=(\sum_iw_is_is_i^\top)^{-1}$、警告、
  エラー、summary、JSON（スキーマ 9、`n_clusters`）。

- **`float32` ウォームアップ（V59、#156。DESIGN §29）**: ウォームアップが変えるのは `float64` の EM の初期値だけで、
  その EM は同じ `tol` で止まる。そこで (1) mirt との照合がそのまま通ること、(2) 純粋な `float64` の推定と `tol` 程度で
  一致することを確かめる。
  1. *mirt。* `tests/test_mirt_m3.py`（V11: 3PL/4PL の対数尤度、$a,d,g,u$、Oakes と Hessian の SE）と
     `tests/test_mirt_m4_mirt.py`（V14: 2–3 因子の対数尤度、項目パラメタ、潜在相関）の照合を、ウォームアップありで
     `tol=1e-9`、ウォームアップなしと同じ許容誤差で繰り返す。20 件すべて通る。
  2. *純粋な `float64` との比較*（`tests/test_mixed_precision.py`。通常の EM と SQUAREM、Oakes SE）: 2PL $J=12$、
     GRM $K=4$ $J=8$、アンカー 6 項目で焦点群の平均・分散が自由な 2 母集団（群ブロックの E-step）、傾きに
     `LogNormalPrior` をつけた 2PL（MAP）を `tol=1e-7` で: 推定値 $10^{-5}$ 以内、対数尤度と対数事後密度 相対
     $10^{-8}$ 以内、Oakes SE 相対 $10^{-4}$ 以内。`EmpiricalHistogram` は `tol=1e-4`（通常の EM はウォームアップの
     有無によらず 2000 回で $10^{-5}$ に届かない）で、通常の EM では推定値 $10^{-3}$ 以内。SQUAREM では EH の最適点の
     まわりが非常に平らで、純粋な EM と純粋な SQUAREM が同じ `tol` で 0.19 離れて止まる。ウォームアップで SQUAREM の
     停止点は 0.018 動き、テストはそれが EM と SQUAREM の差以下であることを求める。そのほかの単体テスト:
     `float64` の段階は `tol` 未満で止まり、対数事後密度は単調で、`float64` の反復はウォームアップなしより少ない。
     対数尤度が有限でないウォームアップは警告つきで捨てられ、その推定は純粋な `float64` の推定とビット単位で一致する。
     `cast_floats` は整数の葉と pytree の構造を変えない。JSON（スキーマ 10、`warmup_dtype`、`n_warmup_iter`）。
     既定（`warmup_dtype=None`）は `float32` のコードを通らないので、ほかのすべてのテストが既定の不変を確かめる。

## 照合以外の検証
- **多次元のリンクの連鎖と逆リンク（#206、DESIGN §35.15）**: 多次元のリンク $\boldsymbol\theta^*=\mathbf A\boldsymbol\theta+
  \boldsymbol\beta$ の連鎖や逆リンクをデルタ法の標準誤差つきで求める R の実装は見当たらない（equateIRT の `chainec()` は
  1 次元）ので、参照値のケースはない。`link_chain()` と `inverse()` は $\kappa=(\operatorname{vec}\mathbf A,\boldsymbol\beta)$
  についてどの $D$ にも同じ式を使う。$D=1$ ではそれが 1 次元の式とその微分に相対 $4\times10^{-16}$ で一致し、V63 と V70 は
  これを通る。$D=2,3$ では `jax.jacobian` の微分が中心差分と一致する。2 因子 2PL の 3 つのフォーム
  （`tests/test_link_multidim_chain.py`、共分散行列は代わりのもの）で、`link()` の共分散（対角・直交・斜交）、連鎖（斜交の
  あと対角）と逆リンク（直交）の共分散が、全体（推定結果 → リンク → 連鎖・逆リンク）の中心差分による共分散と相対
  $10^{-4}$ 以内で一致する。リンクとその逆の連鎖は共分散 0 の恒等変換になる。
- **準モンテカルロ求積（V60、#164、DESIGN §31）**: 参照値は mirt の `QMCEM` ではなく、13^4 の直積格子での mirt の通常の
  EM。V60 のデータでは、mirt 1.48.5（`2b342bb`）の `QMCEM` は（既定の 10,000 点でも 20,000 点でも）傾きが約 1.6 倍、
  因子間相関が 0.91〜0.97（シミュレーションは 0.3〜0.5）の解へずれていき、最後の数サイクルで自身の対数尤度が下がった
  （mirt は「Log-likelihood was decreasing near the ML solution」と警告した）。最終値は −24571.6 で、EM の −24319.8 より
  低かった。`SE = TRUE` では Oakes の情報行列が逆行列にならなかった。原因は QMC の節点で潜在分布の密度を二重に
  かけていたことで、philchalmers/mirt `5e02e1d` で直った（#169）。mirt 1.48.7 の `QMCEM` は −24319.71 で終わり、相関は
  EM と $1.9\times10^{-3}$ 以内で一致するので、V60 は flexpyirt をこれとも比べる（同じ許容誤差）。9^4 と 13^4 の格子での
  mirt の EM と flexpyirt は互いに、また真値と一致する。
  許容誤差は両方の当てはめ（flexpyirt の QMC と mirt の格子）の求積誤差を見込んだもので、直積格子の
  ケースの 1e-4 ではない。`tests/test_quadrature_qmc.py` は、厳密な恒等式（Halton の基数逆数、提案分布が潜在正規分布に等しい
  ときの等しい重み、一般の $D$ の MVN 対数重みと `scipy.stats.multivariate_normal` の一致）、3 因子 2PL と Gauss–Hermite
  $21^3$ の一致、独立な因子の 4 因子 2PL と 1 次元の個別の当てはめとの一致も検査する。
- **パラメタ回復シミュレーション**: 条件（N, J, 群数, アンカー数）× 反復 100 で bias / RMSE を出し、**未実施**: `validation/recovery/` はまだない。現在あるシミュレーション研究は `validation/simulation/`（ブートストラップの第 1 種の誤り、MH-RM のブートストラップ、重み付きブートストラップ）。
- **M-step の非拘束尺度と `LogitNormalPrior`（V45、#15）**: DESIGN §15.47–§15.48。
  1. *両方の M-step 尺度での内点解*: V3・V4・V5・V9（`tests/test_mirt_m2.py`: 対数尤度、項目と潜在分布のパラメタ。
     V4 の焦点群の分散は $\log\sigma^2$ で動く）、V11（`tests/test_mirt_m3.py`: 3PL/4PL、$\operatorname{logit}g$・
     $\operatorname{logit}u$、Oakes と Hessian の SE も）、V7（`tests/test_mirt_m3_priors.py`: MAP。`LogNormalPrior`
     のついた傾きは $\log a$ で動く）、V14（`tests/test_mirt_m4_mirt.py`: 2–3 因子、相関は
     $2\operatorname{atanh}\rho$ で動く）の mirt 照合を `BAEM(m_step_scale="unconstrained")` でも自然尺度と同じ
     許容誤差で行い、すべて通る。`tests/test_m_step_scale.py` は、変換と Newton ステップの単体テスト（同じ内点の
     最大点、境界へは内側から近づく、固定スロットは動かない、棄却されたステップは厳密に元の値）、シミュレーション
     した 3PL の MAP（`tol=1e-8` で推定値は自然尺度と 1e-5 以内、対数事後は 1e-12、Oakes の共分散は相対 1e-4。
     SQUAREM あり・なし）、焦点群の分散が自由な 2 群モデル、境界のケース（$g=0$ で生成した項目: 両尺度ともその項目で
     $g<10^{-4}$ に終わって `HeywoodWarning` を出し、対数尤度は 1e-5 で一致）を加える。
  2. *`LogitNormalPrior`*: mirt には自然尺度でこの密度を持つ事前分布がない（`g` への `norm` は mirt 内部の
     $\operatorname{logit}g$ に Jacobian なしで作用し、flexMIRT の `Guessing : Normal` と同じ）ので、既定の
     `mode_scale="natural"` には mirt の参照値はない。代わりに `tests/test_logitnormal_prior.py` で次を確かめる: `log_pdf` が `scipy.stats.norm` による
     $\log\phi(\operatorname{logit}x;\mu,s)-\log x-\log(1-x)$ と 4 組の $(\mu,s)$ で一致（相対 1e-13）。
     `scipy.integrate.quad` で密度の積分が 1（1e-10）、$\operatorname{logit}X$ の平均が $\mu$（1e-9）、分散が $s^2$
     （相対 1e-9）。Core の `eval_log_prior` が `log_pdf` と一致し、使わないスロットの勾配は 0 で有限。シミュレーション
     した 3PL（$J=8$、$N=1200$、$g$ に `LogitNormalPrior(-1.3863, 0.6)`、$d$ に `NormalPrior(0, 3)`、`tol=1e-10`）の
     MAP が両方の M-step 尺度で、テスト内に式から書いた事前分布の勾配
     $-1/g+1/(1-g)-(\operatorname{logit}g-\mu)/(s^2g(1-g))$ を使った $\ell(\eta)+\sum\log\pi$ の停留点であり
     （勾配の最大絶対値は自然尺度 3e-8、非拘束尺度 3e-9。テストは 1e-6）、厳密な局所最大（Hessian が負定値）。
     尤度の勾配は mirt で照合済みの周辺対数尤度のもの。同じテストで flexMIRT の logit 尺度の目的関数（Jacobian を
     除いた核）を Newton 法で最大化すると、どの $g$ も `LogitNormalPrior` のときより $1/2$ に近く、差は最大 0.037
     で、2 つの推定値が違うことを確かめる（DESIGN §15.48）。
  3. *`LogitNormalPrior(..., mode_scale="logit")`（logit 尺度のモード、DESIGN §15.48）*: ここでは mirt が参照値。
     mirt の `PRIOR = (..., g, norm, μ, s)` は内部の $\operatorname{logit}g$ に Jacobian なしでかかる正規事前分布。
     `validation/r/m7_logit_norm_prior_reference.R` はシミュレーションした 3PL（$J=8$、$N=1200$、$g$ に
     `norm(-1.3863, 0.6)`、$d$ に `norm(0, 3)`。NR、`TOL = 1e-10`、Oakes の SE）を推定し、R の中で mirt の
     `logPrior` が $\sum\log\phi(\operatorname{logit}g)+\sum\log\phi(d)$ に一致すること（1e-9）と、mirt の推定値が
     スクリプト内に書いた勾配で logit 尺度の目的関数の停留点であること（勾配の最大絶対値 2e-9）を確かめる。mirt は
     $\operatorname{logit}g$ とその SE を出力するので、参照値には $g$ とデルタ法の
     $\mathrm{SE}(g)=g(1-g)\,\mathrm{SE}(\operatorname{logit}g)$ を保存する。flexpyirt は両方の M-step 尺度で、mirt の
     対数尤度と対数事後（テストは相対 1e-9。実測は絶対 4e-10 と 5e-12）、$a,d,g$（テストは 1e-6。実測 2e-8）、
     $a,d,g$ の Oakes の SE（テストは相対 1e-5。実測 3e-8）に一致する。mirt とは独立に、2 の V45 のデータで、両方の
     M-step 尺度の MAP が、テスト内に書いた勾配で $\ell+\sum\log\phi(\operatorname{logit}g;\mu,s)+\sum\log\pi(d)$ の
     停留点であり（最大で自然尺度 2e-8、非拘束尺度 2e-9。テストは 1e-6）、厳密な局所最大であること、そこで
     $\lambda=\operatorname{logit}g$ についての Newton 法で求めた flexMIRT のモードに一致し（5e-9。テストは 1e-7）、
     対数事後も一致すること（1e-12。テストは 1e-8）、Hessian による SE がその独立な目的関数の logit 尺度の Hessian の
     逆行列からのデルタ法の SE に一致すること（相対 7e-9。テストは 1e-6）、`"natural"` のモードとは $g$ で最大 0.037
     違うことを確かめる。単体テストでは、`log_pdf` を $\operatorname{logit}x$ の `scipy.stats.norm.logpdf` と照合し
     （1e-13）、Core のコード `PRIOR_LOGITNORMAL_LOGIT = 5` とその勾配、`mode_scale` の検証、JSON のキー（往復と、
     ないときは `"natural"`）を確かめる。
- **3PL / 4PL の混合（EMM）M-step（V58、#165）**: DESIGN §15.49。`tests/test_mirt_m3.py` で V11 の 3PL・4PL を
  `BAEM(asymptote_m_step="mixture", squarem=True, tol=1e-9)` で推定し、mirt と比べる。比べるのは対数尤度
  （相対 1e-6）、$a$・$d$・$g$・$u$（1e-4）、Oakes SE（相対 1e-3）と、対数尤度の履歴が単調であること。どちらのケースも
  通る。`tests/test_asymptote_mixture.py` では次を確かめる。
  - 前の反復の点で、混合の目的関数の勾配が通常の $Q$ と一致する（3PL、4PL、$g=0$、$u=1$。1e-10）。
  - $Q^{\mathrm{mix}}-Q$ がその点で最大になる。
  - 閉形式の漸近線で、漸近線の勾配が 0 になる。
  - シミュレーションの 3PL、混在モデル（2PL/3PL/4PL、$g$ を 1 つ固定）、$g$ に `BetaPrior` を置いた 2 群の 3PL が、
    `"joint"` と同じ最大値に着く。許容誤差は対数事後確率 5e-5、パラメタ 2e-3。混合 M-step は収束が遅く、
    `tol=1e-8` では最大値から遠い点で止まるため。
  - JSON の読み書き。

  速さと小標本での比較は `studies/results/2026-11-28-emm-3pl.md` にある。
- **EM の単調性**: すべての照合ケースで、反復ごとの（MAP 時は事後）対数尤度が非減少であることをテストで確認。
- **SE の内部整合**: Oakes の SE と、収束点での周辺対数尤度の直接 `jax.hessian` による SE が一致すること（小規模ケース）。
- **不変性**: 項目の並べ替え、群ラベルの付け替え、パターン圧縮の有無で結果が変わらないこと。
- **ユーザー定義の項目モデル（#86、DESIGN §20）**: `tests/test_custom_items.py` は公開の `ItemModel` / `ItemKernel`
  プロトコルだけを使って 2PL と GRM を実装し直す。1 つの混合モデルで、組み込みの推定と $10^{-12}$ まで一致する
  （対数尤度、反復回数、推定値、Oakes SE、表示用閾値とその SE、EAP/MAP/ML/WLE の得点、S-X2、M2、項目情報量）。
  2 因子モデルは $10^{-5}$ まで一致する（初期値が違う）。これは拡張の仕組みの検証であり、新しいモデルの検証ではない。
  組み込みでない例のモデル（GGUM など）は、検証済みとして示す前にそれ自身の mirt との照合が要る（GGUM には V44 を予約）。
