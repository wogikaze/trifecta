# trifecta

JRA の単勝を予測して買う AI の共同開発リポジトリ。

今あるモデルは **単勝基本モデル**（`configs/tansho_kihon.yaml`）の 1 つで、実際の投票に使っている作りをそのまま再現できる。
データの取得から学習・検証・当日の判断・即PAT での自動投票まで、このリポジトリのコードだけで回る。

## 単勝基本モデル

単勝・確定オッズ補正とオッズなし予想・資金連動・オッズ下落を見込む変動額。

| 段 | 中身 |
| --- | --- |
| 残差モデル | 確定の単勝オッズの市場をオフセットにした、レース内ソフトマックスの LightGBM。発走 10 分前までに分かる特徴量 225 列で、市場からの補正 f を学ぶ（2004〜2018 年で学習、5 seed） |
| オッズなし予想 | オッズを使わない 2 つのモデル（nomkt: 132 列の LightGBM、naive: 8 列の 2 値分類）。市場より人気しすぎの馬を外すのに使う |
| 選ぶ（WFN） | 10 分前のオッズ O で EV = exp(f)/(S·Z) > 1.05、かつ log p_nomkt − log p_O > −0.3、かつ log p_naive − log p_O ≤ 0 |
| 賭け金（WFK） | 余裕（3 万円 + 精算済みの損益 − 結果待ち）× オッズの目減りを見込んだケリーの比 × 時間帯の配分（100 円単位） |
| 上限 | 1 レース 1 万円・1 日 2 万円・開始時からの累計赤字 3 万円 |

詳しくは [docs/tansho-kihon.md](docs/tansho-kihon.md)。

## 始め方

```sh
uv sync                                                    # Python 環境（Python 3.12 以上）
```

1. **データ**（[docs/data-acquisition.md](docs/data-acquisition.md)）: JRA-VAN Data Lab. の契約が要る。
   Windows で JV-Link から生データを取り（`windows/jravan/`）、WSL / Linux で parquet にする。
   ```sh
   uv run --extra spec python scripts/jv_spec.py <SDK の JV-Data4901.xlsx>   # 仕様書の CSV（各自の SDK から）
   uv run python scripts/build_dataset.py                                    # 生データ → data/processed/jra-van/
   ```
2. **学習**（CPU 8 スレッドで 1〜2 時間）
   ```sh
   uv run python scripts/train.py                                            # → models/tansho_kihon/
   ```
3. **検証**
   ```sh
   uv run python scripts/verify.py backtest 2026-01-01 2026-11-08            # WFN・WFK の回収率（控除率・自分の票の影響込み）
   uv run python scripts/verify.py live 20261129 --retro                     # 当日の道筋と後からの道筋の予測の差
   ```
4. **当日**（[docs/operations.md](docs/operations.md)）
   ```sh
   uv run python scripts/live.py decide 20261206                             # 発走 10 分前に馬を選び、台帳に書く（賭けない）
   uv run python scripts/vote.py preview 20261206                            # 今の余裕での賭け金（買わない）
   uv run python scripts/vote.py run --exe <ipatgo.exe> --env-file <認証>      # 即PAT で自動投票（本人の端末から）
   ```

置き場所は環境変数で変える（`trifecta/paths.py`）: `TRIFECTA_PROCESSED`・`TRIFECTA_RAW`・`TRIFECTA_MODELS`・`TRIFECTA_STATE`・`TRIFECTA_JV_SPEC`。

## ディレクトリ

| パス | 役割 |
| --- | --- |
| `trifecta/` | パッケージ。`jvdata/`（JV-Data の読み取り）、`features/`（特徴量）、`frame.py`・`population.py`・`train.py`（学習）、`live/`（当日の判断）、`policy/`（選び方・賭け金）、`vote/`（即PAT）、`backtest.py`（検証） |
| `scripts/` | 薄い CLI。処理の本体は `trifecta/` |
| `configs/` | モデルごとの全パラメータ。コードに数値を書かない |
| `windows/jravan/` | Windows 側の JV-Link の取得スクリプトとタスクの登録 |
| `deploy/` | 当日の自動実行の例（systemd のユーザーユニット） |
| `experiments/` | 実験。1 実験 1 ディレクトリ `YYYY-MM-DD_<ハンドル>_<名前>/`（[CONTRIBUTING.md](CONTRIBUTING.md)） |
| `docs/` | 説明。設計の判断は git に置かず GitHub Issues の `decision` ラベルに置く |
| `tests/` | テスト |
| `data/`・`models/` | git 管理しない |

## 共同開発

[CONTRIBUTING.md](CONTRIBUTING.md) を読む。AI エージェントは [AGENTS.md](AGENTS.md)。

- main へは PR で入れる。
- 設計の判断（分割の期間・評価の指標・賭けの規則・上限）は GitHub Issues の **decision** ラベルで決める。リポジトリには置かない。
- データ（JRA-VAN）・仕様書・モデル・認証情報はコミットしない。JRA-VAN のデータは規約上、第三者に配れない。

## 注意

馬券は控除率（単勝 20%）があり、長期では多くの人が負ける。ここの回収率は過去の再生で、未来の利益を約束しない。
実際の投票は自己責任で、上限を必ず設定すること。20 歳未満は馬券を買えない。
