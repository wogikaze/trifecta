---
title: データ取得手順（JRA-VAN Data Lab.）
---

# データ取得手順

単勝基本モデルは JRA-VAN Data Lab. のデータのみで動作します。
利用には JRA-VAN Data Lab. の有料契約と Windows 環境が必要です。
JRA-VAN のデータ、SDK、仕様書は利用規約により第三者への再配布が禁止されているため、本リポジトリや共有ドライブには配置せず、各自の環境で取得してください。

## 全体のデータフロー

```
Windows（JV-Link）                         WSL / Linux
windows/jravan/*.py  ──生データ（cp932）──▶  scripts/build_dataset.py ──▶ data/processed/jra-van/*.parquet
  初回一括取得・日次差分・時系列オッズ                                          （学習・バックテスト・当日推論の履歴データ）
  開催日速報（0B15・0B14・0B11・0B30）────────────────────────────────▶ scripts/live.py decide（当日推論）
```

Windows 側の生データ保存先（既定は `C:\trifecta\jra-van`、環境変数 `JV_ROOT` で変更可能）を、WSL 側からは環境変数 `TRIFECTA_RAW` で参照します。
設定例: `export TRIFECTA_RAW=/mnt/c/trifecta/jra-van/raw`

## 1. Windows 環境のセットアップ

1. JRA-VAN Data Lab. を契約し、JV-Link をインストールしてサービスキーを設定します。
2. JRA-VAN の会員ページから SDK をダウンロードし、仕様書ファイル `JV-Data<版>.xlsx` を WSL 側へ配置します。
3. `windows/jravan/` 内のファイルを `C:\trifecta\jra-van\scripts` へコピーし、64bit 版 Python と `pywin32` をインストールします。
   ```powershell
   cd C:\trifecta\jra-van\scripts
   uv venv --python 3.12
   uv pip install --python .venv\Scripts\python.exe pywin32
   ```
4. JV-Link を導入する前にスクリプトの動作を確認したい場合は、`JV_FAKE=1` を指定してダミーの JV-Link で `jv_smoke.py` を実行できます。

## 2. 初回一括取得と定期実行タスクの登録

初回は `run_setup_all.ps1`（`RACE` 1986 年〜、`DIFN`、`BLDN`、`SLOP`、`WOOD`、`YSCH` など）を実行し、続いて `run_timeseries.ps1`（時系列オッズ `0B41`、`0B42`、2003 年〜）を実行します。
全期間の取得には数日かかりますが、取得済みの単位はマニフェストに記録されてスキップされるため、途中で中断しても再実行すれば続きから再開できます。

以下のコマンドを実行すると、Windows タスクスケジューラへ自動取得タスクが一括登録されます（いずれもログオン中のみ実行されます）。

```powershell
powershell -ExecutionPolicy Bypass -File C:\trifecta\jra-van\scripts\register_tasks.ps1
```

| タスク名 | 実行タイミング | 内容 |
| --- | --- | --- |
| `trifecta-jv-day0` | 登録直後に 1 回 | 初回一括取得に続けて時系列オッズを取得 |
| `trifecta-jv-update` | 毎日 18:05 | 日次差分取得（月曜に確定成績、木・金に出馬表と調教データ） |
| `trifecta-jv-ts-night` / `ts-day` | 毎晩・平日昼 | 時系列オッズのバックフィル・差分取得 |
| `trifecta-jv-realtime` | 土日 7:50 | 開催日の速報データ取得（下記セクション 4） |

## 3. Parquet データセットの生成（WSL / Linux）

```sh
uv run --extra spec python scripts/jv_spec.py <SDK の JV-Data4901.xlsx>   # 仕様書 CSV を data/spec/ に生成
uv run python scripts/build_dataset.py                                    # 単勝基本モデルに必要な 9 テーブルを生成
```

生成される 9 テーブルは以下のとおりです。
- `races`（RA）、`entries`（SE）、`payouts`（HR）、`odds_final`（O1）、`horses`（UM）
- `training_slope`（HC）、`training_wood`（WC）
- `odds_ts_win`（0B41 の単勝・複勝時系列オッズ）
- `odds_ts_quinella_snap`（0B42 の馬連オッズにおける発走 1、2、5、10、30、60 分前および最終発表のスナップショット）

ファイルサイズと更新時刻を比較する差分更新に対応しているため、毎日定期実行しても問題ありません（`deploy/systemd/trifecta-update.*`）。

## 4. 開催日の速報データ取得

`run_realtime.ps1`（内部で `jv_realtime.py <日付> --until 1730 --fast` を起動）により、開催日の朝から以下の速報データを `raw\realtime\<dataspec>\<日付>\<key>_<HHMMSS>.txt` に保存します。

| dataspec | 内容 | 取得間隔 |
| --- | --- | --- |
| `0B15` | 出走表（RA、SE）および発走時刻 | 朝に 1 回 |
| `0B14` | 天候・馬場状態（WE）、出走取消（AV）、発走時刻変更（TC） | 数分おき |
| `0B11` | 速報馬体重（WH） | 数分おき |
| `0B30` | 全券種オッズ（O1〜O6） | 発走 60 分前から 5 分おき、15 分前から 1 分おき、6〜1 分前は 15 秒おき |

当日推論では、未来情報のリークを防ぐため、記録時刻（ファイル名の時刻）が「発走 10 分前 - 5 秒」以前のファイルのみを使用します。
取得時刻や遅延状況のログは `logs\realtime_<日付>.jsonl` に出力されます。
