---
title: データの取得（JRA-VAN Data Lab.）
---

# データの取得

単勝基本モデルは JRA-VAN Data Lab. のデータだけで動く。契約（月額）と Windows の PC が要る。
JRA-VAN のデータ・SDK・仕様書は規約上、第三者に配れないので、リポジトリにも共有ドライブにも置かない。各自で取る。

## 全体の流れ

```
Windows（JV-Link）                         WSL / Linux
windows/jravan/*.py  ──生データ（cp932）──▶  scripts/build_dataset.py ──▶ data/processed/jra-van/*.parquet
  初回の一括取得・毎日の差分・時系列オッズ                                    （学習・検証・当日の判断の履歴）
  開催日の速報（0B15・0B14・0B11・0B30）──────────────────────────────▶ scripts/live.py decide（当日の判断）
```

生データの置き場所（Windows 側、既定 `C:\trifecta\jra-van`、環境変数 `JV_ROOT` で変える）を、WSL から `TRIFECTA_RAW` で指す
（例: `export TRIFECTA_RAW=/mnt/c/trifecta/jra-van/raw`）。

## 1. Windows の準備

1. JRA-VAN Data Lab. を契約し、JV-Link をインストールして利用キーを設定する。
2. SDK（JRA-VAN の会員ページ）を取り、仕様書 `JV-Data<版>.xlsx` を WSL 側に置く。
3. `C:\trifecta\jra-van\scripts` に `windows/jravan/` の中身をコピーし、64bit の Python と pywin32 を入れる:
   ```powershell
   cd C:\trifecta\jra-van\scripts
   uv venv --python 3.12
   uv pip install --python .venv\Scripts\python.exe pywin32
   ```
4. JV-Link を入れる前の動作確認は、偽の JV-Link（`JV_FAKE=1`）で `jv_smoke.py` を走らせる。

## 2. 初回の一括取得

`run_setup_all.ps1`（RACE 1986〜、DIFN・BLDN・SLOP・WOOD・YSCH など）のあとに `run_timeseries.ps1`（時系列オッズ 0B41・0B42、2003〜）。
時間がかかる（数日）。途中で止まっても、済んだ単位はマニフェストで飛ばすので再実行すれば続きから。

```powershell
powershell -ExecutionPolicy Bypass -File C:\trifecta\jra-van\scripts\register_tasks.ps1
```

で、次のタスクを登録する（ログオン中だけ動く）:

| タスク | いつ | 中身 |
| --- | --- | --- |
| trifecta-jv-day0 | 登録の直後に 1 回 | 初回の一括取得 → 時系列オッズ |
| trifecta-jv-update | 毎日 18:05 | 差分（月曜に確定成績、木・金に出馬表と調教） |
| trifecta-jv-ts-night / ts-day | 毎晩・平日の昼 | 時系列オッズの差分 |
| trifecta-jv-realtime | 土日 7:50 | 開催日の速報（下の 4） |

## 3. parquet にする（WSL）

```sh
uv run --extra spec python scripts/jv_spec.py <SDK の JV-Data4901.xlsx>   # 仕様書の CSV（data/spec/）
uv run python scripts/build_dataset.py                                    # 単勝基本モデルに要る 9 テーブル
```

テーブル: races（RA）、entries（SE）、payouts（HR）、odds_final（O1）、horses（UM）、training_slope（HC）、training_wood（WC）、
odds_ts_win（0B41 の単勝・複勝の時系列）、odds_ts_quinella_snap（0B42 の馬連の 1・2・5・10・30・60 分前と最後）。
差分更新なので、毎日回してよい（`deploy/systemd/trifecta-update.*`）。

## 4. 開催日の速報

`run_realtime.ps1`（`jv_realtime.py <日付> --until 1730 --fast`）が、当日の朝から次を `raw\realtime\<dataspec>\<日付>\<key>_<HHMMSS>.txt` に記録する。

| dataspec | 中身 | 間隔 |
| --- | --- | --- |
| 0B15 | 出走表（RA・SE）と発走時刻 | 朝 |
| 0B14 | 天候・馬場（WE）・取消（AV）・発走時刻の変更（TC） | 数分おき |
| 0B11 | 速報馬体重（WH） | 数分おき |
| 0B30 | 全券種のオッズ（O1〜O6） | 発走 60 分前から 5 分おき、15 分前から 1 分おき、6〜1 分前は 15 秒おき |

当日の判断は、ファイル名の時刻（記録した時刻）が「発走 10 分前 − 5 秒」までの記録だけを使う（先読みをしない）。
記録の遅れを見るログは `logs\realtime_<日付>.jsonl`。
