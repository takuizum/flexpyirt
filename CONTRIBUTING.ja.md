# 開発フロー

[English](CONTRIBUTING.md) | 日本語

## 関連パッケージ

関連する 3 つのパッケージは、それぞれ自分のリポジトリとバージョンを持つ（DESIGN.md §16.18、§16.24）。このリポジトリに
あるのは flexpyirt だけである。

| パッケージ | リポジトリ | 内容 |
|---|---|---|
| `flexpyirt` | [takuizum/flexpyirt](https://github.com/takuizum/flexpyirt)（ここ） | 推定と、推定済みのモデルを使うものすべて。JAX と flexpyctt に依存する |
| `flexpyctt` | [takuizum/flexpyctt](https://github.com/takuizum/flexpyctt) | 推定済みのモデルを使わない項目・テスト分析。依存は NumPy、SciPy、pandas だけ |
| `flexpyequate` | [takuizum/flexpyequate](https://github.com/takuizum/flexpyequate) | 得点分布の等化。依存は NumPy、SciPy、pandas だけ。他の 2 つとは独立 |

- **flexpyirt は `flexpyctt>=0.X,<0.(X+1)` に依存する**（`pyproject.toml`）。1.0 より前は flexpyctt のマイナー
  バージョンを互換性の単位とし、flexpyctt のパッチリリースは公開 API を変えない。flexpyctt のマイナーバージョンが
  上がったら、ここで範囲を上げる PR を作り、CI が通ることを確かめる（`tests/test_packaging.py` が範囲の形を確認する）。
- `FitResult` が要る道具は flexpyirt に、データだけで済む道具は flexpyctt に置く。flexpyirt は flexpyctt の公開名を
  再公開する（再公開する名前は `src/flexpyirt/__init__.py` に明示してある）。
- flexpyirt は flexpyctt の非公開ヘルパーを 4 つ import している（`_coerce_ordinal`、`_observed_correlation`、
  `_eigenvalues`、`_descending_eigenvalues`）。flexpyctt のテストがそのシグネチャを守っている。
- **両方にまたがる変更**は、先に flexpyctt のリポジトリで変更してリリースし、そのあとここで依存の範囲を上げる。
- `tests/reference/flexpyctt/v24_polychoric.json` と `v27_detect.json` は flexpyctt の参照値のコピーである。flexpyctt で
  再生成したら、ここにもコピーする。
- 項目パラメータを使う等化は flexpyirt に置く。flexpyirt は flexpyequate に依存しない（開発用の依存にだけ
  入れている。`tests/test_equating.py` が独立した実装として照合に使う）。

## ブランチ

| ブランチ | 役割 | 作り方 / マージ先 |
|---|---|---|
| `main` | リリース済みの状態だけを置く。直接 push しない | `develop` からのリリース PR だけを受け付ける |
| `develop` | 統合ブランチ。次のリリースに入る変更が集まる | `feature/*` と `fix/*` の PR を受け付ける |
| `feature/<slug>` | 機能追加・ドキュメント・リファクタリングなど | `develop` から切り、`develop` へ PR |
| `fix/<issue番号>-<slug>` | バグ修正。**必ず issue に対応させる** | `develop` から切り、`develop` へ PR |

- `<slug>` は小文字・数字・`.`・`_`・`-` だけ（例: `feature/grm-docs`, `fix/12-oakes-se`）。
- fix ブランチの PR 説明には `Closes #<issue番号>` を書く。issue は open でなければならない。
  （`develop` は既定ブランチではないので、issue はマージ時ではなく**リリース時**にワークフローが閉じる。）
- これらは PR ごとに `PR rules` チェック（`scripts/check_pr.py`）が検査する。

## PR とレビュー

- すべての変更は PR で入れる。`main` と `develop` はルールセットで保護され、CI（`test (3.12/3.13)`）と
  `pr-rules` が通らないとマージできない。
- PR はリポジトリのオーナーがレビューしてからマージする（自動マージしない）。
- 数値計算に関わる変更は、R mirt との照合テスト（[docs/dev/VALIDATION.ja.md](docs/dev/VALIDATION.ja.md)）が通ることが前提。

## リリース

バージョンは **git タグ**（`vX.Y.Z`）から決まる（hatch-vcs）。`pyproject.toml` にはバージョンを書かず、
リリースはタグを打つことで行う。タグのない開発中のコミットは `0.0.2.dev3+g1a2b3c4` のような開発版になる。

1. `develop` → `main` の PR を作る。**タイトルでバージョンの上げ方を決める**:
   - `release(major): ...` / `release(minor): ...` / `release(patch): ...`
   - PR は**マージコミット**でマージする（`main` のルールセットはマージコミットだけを許可）。
2. マージされると `.github/workflows/release.yml` が動く:
   1. `plan` ジョブ: PR タイトルと最新の `vX.Y.Z` タグから次のバージョンを決める。
   2. `publish` ジョブ: **承認を待たずに動く**（`release` 環境。`main` からしかデプロイしない）。`main` に
      タグ `vX.Y.Z` を打ってビルドし（`uv build`）、GitHub Release を作成する（wheel / sdist 添付、
      リリースノート自動生成）。このリリースに含まれる fix PR が `Closes` していた issue を閉じる。
   3. `pypi` ジョブ: **`pypi` 環境の承認待ちになる**。オーナーが Actions 画面で承認すると、同じ wheel / sdist を
      PyPI に公開する（Trusted Publishing。API トークンは使わない）。
   4. 同じ `main` への push で `.github/workflows/docs.yml` がドキュメントサイトを GitHub Pages に公開する。
3. **最初のリリース**（`v*` タグがまだない）は、タイトルの上げ方に関係なく **v0.0.1**。
4. 手動実行（`workflow_dispatch`）は dry run 専用で、次のバージョンの計算とビルドだけを行う。
5. **リリースの前に、依存の範囲に入る flexpyctt が PyPI にあること**（`publish` ジョブは、ビルドした wheel を
   PyPI の flexpyctt と一緒にインストールして確かめる）。

`main` へのマージコミットは `develop` に戻さない（`develop` は保護されていて、ボットは push できない）。
このため `develop` 上の開発版の番号は直前のリリースタグを参照しないことがあるが、リリースには影響しない。

バージョンは [Semantic Versioning](https://semver.org/lang/ja/) に従う。1.0.0 までは公開 API が変わりうる。

## セキュリティ（誰がリリースできるか）

- **`main` を更新できるのはリポジトリ管理者だけ**（ルールセット `main-release-gate`）。PR と CI の要件
  （ルールセット `main`）は管理者にも適用される。リリースを起こせるのは develop → main を
  マージできる管理者だけ。
- **`publish` ジョブは `release` 環境で動く**。環境は `main` からしかデプロイできないので、他のブランチや
  フォークからはタグも Release も作れない。必須レビュアーは付けていない。リリース PR のマージが、タグを打つ
  判断である。
- **`pypi` ジョブは `pypi` 環境で動き、指定レビュアー（オーナー）の承認が必要**。承認なしに PyPI に出る
  ことはない。
- **PyPI への公開は Trusted Publishing**（OIDC）。PyPI のプロジェクト `flexpyirt` は
  「リポジトリ `takuizum/flexpyirt`、ワークフロー `release.yml`、環境 `pypi`」という publisher だけを信頼するので、
  API トークンはリポジトリに置かない。`pypi` 環境もデプロイ元を `main` に限定しておく。PyPI に一度上げた番号は
  削除しても再利用できない。
- ワークフローの `GITHUB_TOKEN` は既定で読み取り専用（`permissions: contents: read`）。書き込みは
  `publish` ジョブだけ。フォークからの PR は読み取り専用トークンで CI と PR rules だけが走る。
- 協力者を追加するときは write 権限にとどめる。管理者を増やすとリリースできる人が増える。

## ローカル開発

Python 環境は `uv` だけで管理する（pip は使わない）。

```bash
uv sync --all-extras --dev
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

### テスト

テストは pytest-xdist で並列に走る（`-n auto`、1 モジュールを 1 ワーカーで実行）。直列にしたいときは `-n 0` を付ける。
テストは 2 層に分かれる。

| 層 | 内容 | 実行するタイミング |
|---|---|---|
| fast | `-m "not slow"`：単体テスト、ドキュメント、M1 の mirt スモークテスト。Python ごとに 3 シャードに分割（CI で数分） | すべての PR、`develop`/`main` へのすべての push |
| full | mirt 参照値との照合をすべて含む全テスト。Python ごとに 6 シャードに分割 | `develop` の夜間実行、リリース PR（`develop` → `main`）、手動実行（*Run workflow*） |

mirt 参照値との照合は、full 層（夜間実行またはリリース PR）が通って初めて完了とする。ROADMAP の項目にチェックを付ける前に夜間実行の結果を確認する。

- 約 5 秒を超えるテストには `@pytest.mark.slow` を付ける。`functools.cache` で共有するフィッティングの時間も含める（そのフィッティングを最初に使うテストが時間を払う）。
  fast 層の結果の最後に、`slow` なしで 5 秒を超えたテストが一覧される（"tests over 5 s not marked slow"）。
- `tests/test_mirt_*.py` の多くはモジュールごと slow にする（`pytestmark = pytest.mark.slow`）。`test_mirt_m1.py` などいくつかは、速いテストを PR の CI に残すためにテストごとに印を付ける。
- 1 モジュールは 1 ワーカーで走るので、数分かかるフィッティングは専用のモジュールに分ける（`tests/_mirt_multigroup.py` と `tests/test_mirt_m4_multigroup_*.py` を参照）。
- CI は JAX の永続コンパイルキャッシュ（`JAX_COMPILATION_CACHE_DIR`）を実行間で引き継ぐ。
  大きさはテストの後に `scripts/prune_jax_cache.py` で抑える。`JAX_COMPILATION_CACHE_MAX_SIZE` は
  並列のワーカーがファイルロックを待ち合うので設定しない（#344）。
- full 層のシャードは `tests/durations.json`、fast 層のシャードは `tests/durations-fast.json`（`--durations-file`）に記録したモジュールごとの秒数で均等に分ける。重いモジュールを足したり分けたりしたら更新する：
  `uv run pytest --write-durations tests/durations.json` と `uv run pytest -m "not slow" -n 4 --write-durations tests/durations-fast.json`（または CI 実行が残す `durations-*` アーティファクトをまとめる）。すべてのテストモジュールが `tests/durations.json` に載っている必要がある（`tests/test_shards.py` が検査）。新しいモジュールには、CI が測るまで見積もりを書いておく。ファイルにないモジュールは、テストの数 × 1 テストあたりの平均秒数として扱う。
- CI は 1 つのテストを 1 時間で（pytest-timeout、`.github/workflows/ci.yml` の `TEST_TIMEOUT`）、ジョブを 2 時間（fast）または 4 時間（full）で止める。GitHub の 6 時間の上限よりずっと前に失敗させるため。full 層は `-v` で走るので、ログにテスト名が出る。
- CI の required check `test (3.12)` と `test (3.13)` は、`checks` ジョブ（ruff・mypy）と `fast` の全シャードが通ったときに通る。

手元で素早く確かめるなら `uv run pytest -m "not slow"`。CI と同じ full 層の 1 シャードだけ走らせるなら `uv run pytest --shard 2/6`（fast 層なら `uv run pytest -m "not slow" --shard 2/3 --durations-file tests/durations-fast.json`）。

mirt の参照値を作り直すとき（R 4.4+ が必要。mirt は GitHub の `philchalmers/mirt` からユーザーライブラリか
`FLEXPYIRT_R_LIB` に入れる。[VALIDATION.ja.md](docs/dev/VALIDATION.ja.md)「R と mirt の版」）:

```bash
Rscript validation/r/install_mirt.R
validation/r/run_references.sh
```

1 本だけ作り直すなら `validation/r/run_references.sh m1 m2`。mirt を使うスクリプトを新しく足すときは
`validation/r/setup.R` を `source` し、`run_references.sh` の段のリストに加える。mirt の版を上げるときは
VALIDATION.ja.md の「参照値の更新手順」に従う（`validation/r/compare_versions.sh <コミット>`）。

flexpyctt と flexpyequate の参照値のスクリプトは、それぞれのリポジトリの `validation/r/` にある。

ベンチマーク（R `mirt` やほかのライブラリとの wall time の比較、CPU と GPU）は
[flexpyirt-tutorials](https://github.com/takuizum/flexpyirt-tutorials) のノートブックにあり、これまでに記録した結果もそこにある（DESIGN.md §16.25）。
未リリースの変更を測るときは、そちらでノートブックを自分のブランチに対して走らせる:

```bash
uv run --with "flexpyirt[plot] @ git+https://github.com/takuizum/flexpyirt@<branch>" pytest -m slow -k perf_cpu
```

`studies/` には DESIGN.md の決定の根拠になったスクリプト（疎格子、混合 M ステップ、適応 QMC、Gibbs
サンプラーの混合）を置く。非公開モジュールを使い、パッケージには含めない。実行方法は各スクリプトの
docstring にある。

## 命名

名前は PEP 8 に従い、R ではなく Python として読めるものにする（DESIGN.md §15.46）。`ruff` が `N` 規則を検査する。

- 関数・メソッド・引数・変数は `snake_case`、クラスは `CapWords`、モジュール定数は `UPPER_SNAKE_CASE`。
- R/mirt の引数名をそのまま使わない。Python の綴りにし、対応する mirt の名前は docstring に書く:
  `n_categories`（`n_cat` ではない）、`min_cell`（mirt の `mincell`）、`mean_log`/`sd_log`（R の `meanlog`/`sdlog`）、
  `bounds=(lower, upper)`（mirt の `theta_lim`）。
- 公開名は略さない（`is_eh` ではなく `is_empirical_histogram`）。定着した略語は使ってよい: モデル名（`TwoPL`, `GRM`,
  `GPCM`）、個数を表す接頭辞 `n_`、`se`, `vcov`, `loglik`, `theta`, `eta`。よく使う別名とぶつかる略語は避ける
  （`pd` は pandas、`df` は自由度と DataFrame で紛らわしい）。
- 同じ概念には API 全体で同じ名前を使う（`n_points`, `n_factors`, `n_categories`）。同じ系統のクラスは接尾辞を揃える
  （`NormalPrior`, `LogNormalPrior`, `BetaPrior`）。
- `Literal` の文字列の選択肢は小文字の `snake_case`（`"slope_intercept"`, `"stocking_lord"`）。定着した頭字語は大文字のまま
  （`"EAP"`, `"MAP"`, `"BH"`）。
- DESIGN.md の数式に対応する場所では数式記号を使ってよい: jit されるカーネル内の大文字の記号（`G`, `Q`, `D`, `K_f`。
  このため ruff の `N803`/`N806` は無視している）や、`LinkResult.A`/`B` のような標準的な定数。
- ローカルのクロージャは役割で名付ける（`objective`, `backtrack_body`, `interp_weights`。`obj` や `tmp` は使わない）。
  mirt のコードを行ごとに移植した箇所（例: `_itemfit.collapse_cells`）は照合のため mirt の局所変数名を残してよく、
  その旨をコメントに書く。
- `FitResult` の JSON に保存される名前を変えるときは `schema_version` を上げ、古いファイルも読めるようにする
  （読み込み時に旧キーを置き換える）。

## ドキュメント

すべての文書は英語版（`*.md`）と日本語版（`*.ja.md`）があり、内容は同じ。片方を変えたら両方を直す
（PO ファイルがある `docs/` のページは、下の「PO ファイルから翻訳するページ」）。
`.github/` の PR・issue テンプレートは、GitHub が既定のテンプレートを 1 つしか使わないため、英日を併記した
1 つのファイルにしている。

`docs/` の文書はそのまま英日 2 言語のサイト（<https://takuizum.github.io/flexpyirt/>、日本語は `/ja/`）
にもなる（MkDocs、`mkdocs.yml`）。サイトは `main` から公開されるので、リリース済みの状態を表す。
ローカルでの確認:

```bash
uv run --group docs mkdocs serve           # プレビュー
uv run --group docs mkdocs build --strict  # CI と同じ検査（リンク切れ・アンカー切れで失敗）
```

- 文書内のリンクは相対リンクで書く（GitHub でもサイトでも動く）。`docs/` の外を指すリンクは、サイトでは
  GitHub 上のファイルに書き換わる（`scripts/mkdocs_hooks.py`）。
- `README.md` / `README.ja.md` は PyPI のプロジェクトページにも表示されるので、リンクは絶対 URL で書く
  （文書はサイトの URL、それ以外は GitHub の URL）。README はパッケージ利用者だけに向けたもので、開発環境の
  準備、テストや CI の詳細、ブランチ運用、マイルストーン、CONTRIBUTING や `docs/dev/` へのリンクは書かない。
- `docs/` に文書を足したら `mkdocs.yml` の `nav`（と日本語の `nav_translations`）にも足す。
- サイトはパッケージ利用者向け: 使い方（`guide`, `reference`）、理論（`theory`）、結果の検証方法
  （`accuracy`）。開発者向けの文書は `docs/dev/` に置く（[設計](docs/dev/DESIGN.ja.md)、
  [API スケッチ](docs/dev/API.ja.md)、[検証計画](docs/dev/VALIDATION.ja.md)、
  [ロードマップ](docs/dev/ROADMAP.ja.md)）。これらはサイトから除外されるので、サイトのページから相対リンクで
  指さない（必要なら GitHub の URL）。マイルストーン、設計書の節番号、照合ケース ID は利用者向けページに書かない。例外は `docs/accuracy.md` の照合ケースの表だけで、ここはケースごとの名前を挙げ、GitHub 上の検証計画にリンクする。
- チュートリアルとケーススタディのノートブックと、その説明は、別のリポジトリ
  [flexpyirt-tutorials](https://github.com/takuizum/flexpyirt-tutorials) に置き、検査もそちらで行う。ここからは README と
  サイトのナビゲーションがリンクするだけにする。ノートブックは
  PyPI から flexpyirt を入れるので、リリース済みの機能だけを使う。新しい機能のノートブックは、その機能が入ったリリースの
  あとにそちらへマージする。ここでの変更がノートブックの表示を変えるとき（引数、既定値、列名）は、そのリリースに合わせて
  ノートブックを直す。そちらのリポジトリの週次の実行が、`develop` に対してノートブックを確かめる。

### PO ファイルから翻訳するページ

`docs/` のページのうち `locale/ja/X.po` があるものには `X.ja.md` がない。日本語ページは、英語ページと PO ファイルから
作る（[DESIGN.ja.md](docs/dev/DESIGN.ja.md) §45）。英語ページだけを直し、そのあと PO ファイルを更新する。

```bash
uv run --group docs python scripts/docs_i18n.py translate citation  # 足りない訳の下訳を作る（GEMINI_API_KEY が要る）
uv run --group docs python scripts/docs_i18n.py check               # 未訳・fuzzy・不要なエントリの数
uv run --group docs python scripts/docs_i18n.py build citation      # 日本語ページを表示
```

`translate` は訳のない段落だけを送り、下訳に `#, fuzzy` を付ける。下訳を読んで直し、`#, fuzzy` の行を消す。
`mkdocs serve` で結果を見られる（PO ファイルを保存すると作り直す）。

訳し方を変えるには:

- **1 つの段落・見出し・表のセル。** `locale/ja/X.po` の `msgstr` を直す（手でも PO エディタでもよい）。上に
  `#, fuzzy` の行があれば消す。`msgstr` は改行も含めてそのままページに出る。`msgid` にあるインラインコード、
  数式、リンク先は残す（テストが比べる）。サイト内の別ページへのリンクは `.md` で書く（`theory.md`）。ビルドが
  `theory.ja.md` に書き換える。訳のあるエントリを `translate` が上書きすることはない。
- **訳語を全体で。** `locale/glossary.ja.toml` の `[terms]` に足す（英語のまま残す語は `[keep]`）。訳語集が
  効くのはこれから作る下訳だけなので、PO ファイルにある訳も直す。
- **下訳全体の文体**（常体で書く、訳さないもの）。`scripts/docs_i18n.py` の `system_prompt()` を直す。これも
  これから作る下訳にだけ効く。

知っておくこと:

- 訳は、英語の文面そのものに付いている。英語の段落を少しでも変えると（誤字の修正でも）新しいエントリになり、
  下訳を作り直すことになる。行の折り返しを変えるだけなら変わらない。前の訳は翻訳器に渡すので、新しい下訳は
  それに近くなるが、もう一度読む。
- 前の訳は、ページの全エントリに訳が付くまで PO ファイルに obsolete エントリ（`#~`）として残り、そのあと
  `translate` が消す。下訳を作り直さずに手で直すなら、`#~` のエントリの訳を新しい `msgstr` に写す。
- 同じ英語の文面には、ページ内で訳が 1 つだけ。訳し分けるには、英語の書き方を変える。
