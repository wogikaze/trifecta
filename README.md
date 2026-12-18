# trifecta

JRA の単勝馬券を予測し、自動投票まで行う競馬 AI の共同開発リポジトリです。

現在収録しているモデルは **単勝基本モデル**（`configs/tansho_kihon.yaml`）と **単勝本命モデル**（`configs/honmei.yaml`）の 2 種類です。単勝基本モデルは実運用中の投票パイプラインをそのまま再現でき、単勝本命モデルは別の環境で実投票に使っている構成をこのリポジトリの生データで動くように移植したものです。
データ取得、学習、バックテスト、当日の買い目判定、即PAT による自動投票まで、このリポジトリのコードのみで完結します。

単勝本命モデルは、確定単勝オッズの市場確率を土台に市場とのずれを学び、発走 6 分前の単勝オッズで 3〜10 倍の馬を期待値で選ぶ別の戦略です。
台帳・投票台帳は単勝基本モデルと分けています。詳細は [docs/honmei.md](docs/honmei.md) を参照してください。


[honkeiv1](docs/honkeiv1.md) は、単勝本命と単勝基本を共有資金で併用するポートフォリオの検証結果です。
## 単勝基本モデルの概要

単勝オッズに対する残差補正、オッズ未使用モデルによるフィルタ、運用資金とオッズ下落見込みを考慮した変動ベットを組み合わせた戦略です。

| ステージ | 概要 |
| --- | --- |
| 残差モデル（`residual`） | 確定単勝オッズから算出した市場確率をオフセットにしたレース内ソフトマックス LightGBM。発走 10 分前までに取得可能な 225 特徴量から市場との差分 `f` を学習します（学習期間 2004〜2018 年、5 seed アンサンブル）。 |
| オッズ未使用モデル（`nomkt`、`naive`） | オッズを使わずに勝率を予測する 2 種類のモデル（`nomkt`: 132 特徴量の LightGBM、`naive`: 8 特徴量の 2 値分類）。市場で過剰評価されている馬を除外するフィルタとして使用します。 |
| 買い目選定（WFN） | 発走 10 分前の単勝オッズ `O` を用いて、期待値 `EV = exp(f) / (S * Z) > 1.05`、かつ `log p_nomkt - log p_O > -0.3`、かつ `log p_naive - log p_O <= 0` を満たす馬を選定します。 |
| 賭け金計算（WFK） | 資金余力（開始資金 3 万円 + 精算済み損益 - 未確定の投票額）に、発走までのオッズ下落を見込んだケリー比率と残レース数に応じたペーシング係数を掛けて 100 円単位で算出します。 |
| 投票上限（`limits`） | 1 レース上限 1 万円、1 日上限 2 万円、開始時点からの累計赤字上限 3 万円。 |

数式や検証結果の詳細は [docs/tansho-kihon.md](docs/tansho-kihon.md) を参照してください。

## セットアップと実行手順

Python 3.12 以上と `uv` を使用します。

```sh
uv sync
```

1. **データ取得と前処理**（詳細は [docs/data-acquisition.md](docs/data-acquisition.md)）
   JRA-VAN Data Lab. の契約と Windows 環境が必要です。
   Windows 上で JV-Link から生データを取得し（`windows/jravan/`）、WSL または Linux 側で Parquet 形式に変換します。
   ```sh
   uv run --extra spec python scripts/jv_spec.py <SDK の JV-Data4901.xlsx>   # 仕様書 CSV を生成（各自の SDK から）
   uv run python scripts/build_dataset.py                                    # 生データを data/processed/jra-van/ に変換
   ```
2. **モデル学習**（CPU 8 スレッドで 1〜2 時間程度）
   ```sh
   uv run python scripts/train.py                                            # models/tansho_kihon/ に出力
   ```
3. **バックテストと整合性検証**
   ```sh
   uv run python scripts/verify.py backtest 2026-01-01 2026-11-08            # WFN/WFK の回収率を算出（控除率と自己投票インパクト込み）
   uv run python scripts/verify.py live 20261129 --retro                     # 当日推論と事後再計算の予測差分を確認
   ```
4. **開催日の運用**（詳細は [docs/operations.md](docs/operations.md)）
   ```sh
   uv run python scripts/live.py decide 20261206                             # 発走 10 分前に買い目を判定して台帳に記録（投票はしない）
   uv run python scripts/vote.py preview 20261206                            # 現在の資金余力に基づく賭け金を確認（投票はしない）
   uv run python scripts/vote.py run --exe <ipatgo.exe> --env-file <認証>     # 即PAT で自動投票を実行（本人の端末から起動）
   ```

単勝本命モデルの手順（同じ生データを使います。詳細は [docs/honmei.md](docs/honmei.md)）:

```sh
uv run python scripts/honmei.py build                                       # 学習用の表（<PROCESSED>/derived/honmei/）
uv run python scripts/honmei.py train                                       # models/honmei/ に出力
uv run python scripts/honmei.py backtest                                    # ウォークフォワードの過去の検証
uv run python scripts/honmei.py evaluate                                    # 既存の preds.parquet から統計評価を算出
uv run python scripts/honmei.py compare --from 2026-01-01 --to 2026-11-30   # 単勝基本モデルと同条件比較
uv run python scripts/honmei.py decide 20261206                             # 発走 5 分 45 秒前に判定して台帳に記録（投票はしない）
uv run python scripts/vote.py --config configs/honmei.yaml preview 20261206
```

各データの保存先は環境変数で変更できます（定義は `trifecta/paths.py`）。
利用可能な環境変数は `TRIFECTA_PROCESSED`、`TRIFECTA_RAW`、`TRIFECTA_MODELS`、`TRIFECTA_STATE`、`TRIFECTA_JV_SPEC` です。

## ディレクトリ構成

| パス | 役割 |
| --- | --- |
| `trifecta/` | コアパッケージ。`jvdata/`（JV-Data のパースと Parquet 化）、`features/`（特徴量生成）、`frame.py`・`population.py`・`train.py`（学習）、`live/`（当日推論）、`policy/`（買い目選定と賭け金計算）、`vote/`（即PAT 連携）、`backtest.py`（バックテスト）、`honmei/`（単勝本命モデル一式）を収録。 |
| `scripts/` | 薄い CLI エントリポイント。処理本体は `trifecta/` に配置。 |
| `configs/` | モデルおよび戦略の全パラメータ定義。コード内へのハードコードを避ける。 |
| `windows/jravan/` | Windows 側の JV-Link データ取得スクリプトおよびタスクスケジューラ登録スクリプト。 |
| `windows/target/` | TARGET frontier JV が保存した JV-Data を、生データの置き方に並べ直すスクリプト（JV-Link で一から取り直す代わり）。 |
| `deploy/` | 開催日の自動実行用設定例（systemd ユーザーユニット）。 |
| `experiments/` | 実験記録。1 実験につき 1 ディレクトリ `YYYY-MM-DD_<ハンドル>_<実験名>/` を作成（[CONTRIBUTING.md](CONTRIBUTING.md)）。 |
| `docs/` | ドキュメント類。設計上の意思決定は git には置かず、GitHub Issues の `decision` ラベルで管理。 |
| `tests/` | テストスイート。 |
| `data/`、`models/` | git 管理外（`.gitignore` 対象）。 |

## 共同開発ルール

開発手順の詳細は [CONTRIBUTING.md](CONTRIBUTING.md)、AI エージェント向けの注意事項は [AGENTS.md](AGENTS.md) を確認してください。

- `main` ブランチへの変更は必ず Pull Request を経由します。
- 設計上の意思決定（データ分割期間、評価指標、投票ルール、資金上限など）は GitHub Issues の **decision** ラベルで合意・記録します。
- JRA-VAN のデータ、仕様書、学習済みモデル、各種認証情報はコミットしません（JRA-VAN のデータは利用規約上、第三者へ再配布できません）。

## 注意事項

馬券には控除率（単勝 20%）が存在し、長期的には大半の参加者がマイナス収支になります。
本リポジトリに記載された回収率は過去データに基づくバックテスト結果であり、将来の利益を保証するものではありません。
実投票を行う場合は自己責任のもと、必ず資金上限を設定してください。
なお、20 歳未満の方は馬券を購入できません。
