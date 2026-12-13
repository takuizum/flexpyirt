# GPU / TPU のベンチマーク（Google Colab CLI）

[English](GPU.md) | 日本語

flexpyirt はコードを変えずに CUDA 版・TPU 版の JAX で動く。ただし、速くなるかどうかはまだ測っていない。
この文書は、[Google Colab CLI](https://github.com/googlecolab/google-colab-cli) で GPU / TPU のランタイムを借り、
既存のベンチマークを同じ VM の CPU と比べて測る手順をまとめたもの。

## 何を測るか

`benchmarks/colab/run_remote.sh PLATFORM [quick|full]` が、指定したバックエンドと、同じ VM の CPU（`JAX_PLATFORMS=cpu`）の両方で
次を流す。CPU の基準を同じ VM で取るのは、Colab の VM と手元の Mac とで CPU が違うから。

| # | スイート | スクリプト | 知りたいこと |
|---|---|---|---|
| 1 | 単発の fit（2PL・GRM・3PL・2 群。plain EM と SQUAREM、SE なしと Oakes） | `run_flexpyirt.py --platform` | 小〜中規模の 1 回の推定で速くなるか |
| 2 | float32 ウォームアップ（`BAEM(warmup_dtype="float32")`） | `run_flexpyirt.py --warmup-dtype float32` | float64 が遅い GPU で効くか（DESIGN §29、GPU では未計測） |
| 3 | 一括推定（DIF の 30 回の再推定、多重スタート 16 本） | `run_batched.py --platform` | `vmap`（GPU / TPU の既定）と `lax.map`、1 本ずつの比較（§30） |
| 4 | 多群（G = 10, 50, 200。`full` のときだけ） | `run_flexpyirt.py --many-groups` | 群ブロック化 E-step（§26）が速くなるか |

`--platform` は `cpu`（既定）、`cuda`、`tpu` を取り、各 worker の `JAX_PLATFORMS` になる。生の JSON には次も記録される。

- `jax_devices` と `device_kind`
- GPU / TPU のピークメモリ `device_peak_mb`（`Device.memory_stats()` の `peak_bytes_in_use`）

`run_batched.py` には `lax.map` を強制する `batched_map` を足したので、アクセラレータ上でも `vmap` と比べられる。

最後に `benchmarks/colab/compare.py` が、CPU とアクセラレータの結果をケースごとに並べる。

- warm 時間の比（CPU / アクセラレータ。1 より大きければアクセラレータが速い）
- cold 時間
- 反復回数
- $|\Delta\log L|$

どのバックエンドでも float64 で計算するので、$\log L$ は収束許容誤差の程度で一致するはずである。差が大きいときや反復回数が違うときは、速さの前にそのバックエンドの数値を疑う。

## 準備

1. **Colab のプラン。** T4 以外のアクセラレータ（L4・A100・H100・TPU）と `--high-mem` には Colab Pro / Pro+ が要る見込み
   （CLI の文書には T4 が無料枠の GPU とだけ書いてある）。残りのコンピューティング ユニットは `colab usage` で確認する。
2. **Colab CLI を入れる**（macOS / Linux）。
   ```bash
   uv tool install google-colab-cli
   ```
   最初のコマンドで OAuth のコピー＆ペーストの認証が始まる。トークンは OS のキーチェーンに保存される。
3. **測るコミットを決める。** `bundle.sh` は `git archive HEAD` を固めるので、測りたい変更はコミットしておく
   （未コミットの変更があると警告が出る）。tarball には `REVISION`（コミット SHA）が入り、`environment.txt` に記録される。

## 手順（1 つのアクセラレータ）

L4 の例。`-s` のセッション名は任意。

```bash
bash benchmarks/colab/bundle.sh
```

```bash
colab new -s fpb-l4 --gpu L4
```

```bash
colab upload -s fpb-l4 benchmarks/data/flexpyirt-src.tgz /content/flexpyirt-src.tgz
```

```bash
colab exec -s fpb-l4 --timeout 0 <<'EOF'
%%bash
set -e
mkdir -p /content/flexpyirt
tar -xzf /content/flexpyirt-src.tgz -C /content/flexpyirt
bash /content/flexpyirt/benchmarks/colab/run_remote.sh cuda full
EOF
```

```bash
mkdir -p benchmarks/data/colab && colab download -s fpb-l4 /content/flexpyirt-bench-cuda.tgz benchmarks/data/colab/l4.tgz
```

```bash
colab stop -s fpb-l4
```

- TPU のときは `colab new -s fpb-v6e --tpu v6e1` とし、`run_remote.sh tpu full` を流して `flexpyirt-bench-tpu.tgz` を取る。
- 最初は `quick`（2 ケース、warm 1 回）で通るかを確かめるとよい。L4 で数分。`full` はケースと SE の組み合わせが多く、多群も入るので
  数十分かかる見込み。
- `run_remote.sh` は VM 上で次のことをする。
  1. uv を入れる（無ければ）。
  2. `uv sync --frozen --no-dev` でロックどおりの環境を作る（開発用の依存は入れない）。
  3. ロックされた JAX と同じ版の `jax[cuda12]`（`JAX_CUDA_EXTRA=cuda13` で変えられる）か `jax[tpu]` を足す。
  4. `jax.devices()` でアクセラレータが見えることを確かめてから測る。見えなければその場で止まる。
- **使い終わったら必ず `colab stop`。** 止めないとユニットを消費し続ける。

### 複数のアクセラレータをまとめて

```bash
bash benchmarks/colab/bundle.sh
for spec in "t4 --gpu T4 cuda" "l4 --gpu L4 cuda" "a100 --gpu A100 cuda" "v6e --tpu v6e1 tpu"; do
  set -- $spec; name="fpb-$1"; platform="$4"
  colab new -s "$name" "$2" "$3"
  colab upload -s "$name" benchmarks/data/flexpyirt-src.tgz /content/flexpyirt-src.tgz
  printf '%%%%bash\nset -e\nmkdir -p /content/flexpyirt\ntar -xzf /content/flexpyirt-src.tgz -C /content/flexpyirt\nbash /content/flexpyirt/benchmarks/colab/run_remote.sh %s full\n' "$platform" \
    | colab exec -s "$name" --timeout 0
  mkdir -p benchmarks/data/colab
  colab download -s "$name" "/content/flexpyirt-bench-$platform.tgz" "benchmarks/data/colab/$1.tgz"
  colab stop -s "$name"
done
```

## 結果の見方

`tar -xzf benchmarks/data/colab/l4.tgz -C benchmarks/data/colab` で展開すると、`<device_kind>/`（例 `nvidia-l4/`）に次ができる。

| ファイル | 内容 |
|---|---|
| `compare.md` | 単発 fit の CPU 対アクセラレータ（速さの比、cold、反復、$\lvert\Delta\log L\rvert$、デバイスのピークメモリ） |
| `compare-warmup.md` | CPU（float64 のみ）対アクセラレータ + float32 ウォームアップ |
| `compare-manygroups.md` | 多群の CPU 対アクセラレータ（`full` のみ） |
| `raw-batched-cuda.json` / `raw-batched-cpu.json` | 一括推定。`loop`（1 本ずつ）、`batched`（既定）、`batched_vmap`、`batched_map` の cold / warm |
| `flex-*.{md,json}` / `manygroups-*.{md,json}` | `report.py` の既存の表とその JSON（mirt なし） |
| `raw-*.json` | `run_flexpyirt.py`・`run_batched.py` の生データ。`report.py` や `compare.py` に渡し直せる |
| `environment.txt`・`nvidia-smi.txt`・`lscpu.txt`・`free.txt`・`*.log` | 版、ハードウェア、実行ログ |

読むときの観点:

- **warm の比が主な指標。** cold はコンパイルを含み、アクセラレータでは長くなりやすい。対話的な 1 回きりの推定では cold が効く。
- **問題の大きさによる違い。** 既存のケースは最大で 20000×40 と小さいので、小さいケースで遅く、大きいケースや多群で速くなる、という形が予想される。
  見込みどおりかを、ケースの大きさに沿って確かめる。
- **一括推定。** 1 本ずつに対する `batched` の比が、GPU では CPU よりどれだけ大きいか。`batched_vmap` と `batched_map` の差は、
  GPU で `vmap` を既定にした判断（§30.4）の検証になる。
- **float64 の性能の違い。** 公表値で、T4 は float32 の約 1/32、L4 は約 1/64、A100・H100 は約 1/2。T4・L4 ではウォームアップの効果が大きく、
  A100 では小さいはず。
- **TPU。** TPU は float64 の演算器を持たない。極端に遅い、あるいはエラーで止まる可能性がある。その場合も結果として記録する。

## 注意

- **測定のばらつき。** Colab の VM は共有なので、ばらつきは手元より大きい。結論にする差は、同じセッションで 2 回流して確かめる。
- **CPU の基準は VM の CPU。** たとえば T4 の VM は vCPU が少ない。「GPU は手元の Mac より速いか」は、
  `benchmarks/results/` にある手元の結果と別に比べる。
- **GPU のメモリ確保。** JAX は既定で GPU メモリの 75% を最初に確保するので、`nvidia-smi` の使用量は実際の使用量ではない。
  `device_peak_mb` のほうを見る。
- **Colab CLI の挙動（0.8.1 で確認）。**
  - `colab exec --timeout` は出力のない時間の上限で、既定は 30 秒。`0` で無制限になる。計測中は長く出力が止まるので `0` にする。
  - `colab upload` は 1 ファイルずつしか送れない。そのためソースは tarball にしている。
  - カーネルの作業ディレクトリは文書に書かれていないので、`/content` を絶対パスで書いている。
- **Colab の Python 環境。** Colab はシステム Python（`/usr`、3.13）を使うように uv を設定している。そのため `uv pip install` は、
  何も指定しないと `.venv` ではなくシステム Python に入る。`run_remote.sh` は `--python .venv/bin/python` でインストール先を明示している。
  プロジェクトの環境は `.python-version` に従い、VM の Python 3.12 で作られる。
- **最初の実行（2026-12-11、T4、quick）。** VM は vCPU 2 個（Xeon 2.0 GHz）、ドライバは CUDA 13.0 対応で、`jax[cuda12]` で動いた。
  CUDA 関連のライブラリ（`nvidia-nvshmem-cu12` だけで 650 MB）を毎回ダウンロードするので、計測の前に数分かかる。
- **結果をコミットするとき。** 展開した `compare*.md` と `raw-*.json` を `benchmarks/results/<日付>-colab-<device>/` に置き、
  `README.ja.md` / `README.md` に 1 行の要約とリンクを足す。tarball とソースの tarball（`benchmarks/data/`）はコミットしない。
