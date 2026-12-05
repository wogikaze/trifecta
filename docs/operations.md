---
title: 開催日の運用手順
---

# 開催日の運用手順

## 週次の運用サイクル

| タイミング | 処理内容 | 実行元 |
| --- | --- | --- |
| 月〜金の夜 | 前処理済みデータ（`processed`）を更新（月曜に前週の確定成績を反映） | `deploy/systemd/trifecta-update.*` |
| 開催日の朝 7:50 | 速報データの記録を開始 | Windows の `trifecta-jv-realtime` |
| 開催日の朝 7:55 | 当日推論プロセスを開始（`scripts/raceday.sh` 経由で `scripts/live.py decide` を起動） | `deploy/systemd/trifecta-decide.*` |
| 開催日（常駐） | 自動投票を実行（`scripts/vote.py run --unattended`） | `deploy/systemd/trifecta-vote.service` |
| 年替わり時 | 翌年用の `mu_adj` とオッズ下落モデル（`drift`）を再推定（下記参照） | 手動実行 |

## 当日推論（買い目判定のみ、投票なし）

```sh
uv run python scripts/live.py check-data 20261206   # モデル、出走表、processed の最終確定成績日を確認
uv run python scripts/live.py decide 20261206
```

- 朝の起動時に 1 回だけ出走表を読み込み、当日の全出走馬について静的な特徴量（過去成績、調教、血統、展開の馬単位項目）を生成します（所要時間は数分）。
- 各レースの発走 10 分前（+8 秒の待機後）に、その時点までに記録された速報データのみから市場特徴量と 3 モデルの予測値を算出し、WFN の基準で買い目を選定します。
- 判定結果は `$TRIFECTA_STATE/ledger/<日付>/{decisions,bets,preds,features}/<race_key>_N10.parquet` に一度だけ書き出します（上書きしません）。
  `decisions` の `status` が `ok` 以外のレースは見送りとなります（`no_odds`、`stale_odds`、`horse_set_mismatch`、`imputed_horse_weight`、`stale_training`、`no_probs` など）。
- 途中で停止しても同じコマンドで再開できます（判定済みのレースはスキップし、判断時刻から 90 秒以上経過したレースも見送ります）。

### 学習データと当日推論における調教テーブル鮮度の差

学習用テーブルの調教関連特徴量（`ts_*`、`tw_*`、`pr_slope_*`、`pr_wood_*`）は「レース日より前の全追い切り」から作成しています。
一方、当日推論ではその日の朝時点で `processed` に反映済みの調教テーブルのみを参照します。
移植元の運用スケジュール（金曜夜に `processed` を更新）では日曜レースに土曜の追い切りが含まれず、たとえば 2026-11-29 では 326 頭中 144 頭で坂路の最終追い切り日やタイムが学習用テーブルと異なりました。
`deploy/systemd/trifecta-update.timer` は移植元に合わせて月〜金実行としてあります。
土曜夜にも更新すれば学習条件に近づきますが実運用の挙動が変わるため、変更する場合は事前に `decision` Issue で合意を取ってください。

### 記録済み開催日のリプレイ検証

```sh
uv run python scripts/live.py decide 20261129 --retro --history-until 2026-11-23 --training-until 2026-11-27
uv run python scripts/verify.py live 20261129 --retro      # オフライン再計算（学習用テーブル）との予測差分を確認
```

`--history-until` と `--training-until` を指定し、当時の朝に手元にあった `processed` と調教テーブルの日付範囲を再現してください。
当時の日付は、判定台帳の `preds` に記録された `training_last_date`、および作業ディレクトリの `static_today.json` に記録された `processed_last_date` から確認できます。
これらを指定しないと、後から取り込まれたレース結果や追い切りデータを使ってしまいます。

## 自動投票（即PAT による実投票）

本人の即PAT 口座を IPATGO（Windows 用実行ファイル）経由で操作します。
**必ず本人の端末から、設定内容を確認したうえで起動してください。**

```sh
uv run python scripts/vote.py check --exe /mnt/c/ipatgo/ipatgo.exe --env-file /mnt/c/ipatgo/.env   # 購入状況と履歴の照会テスト
uv run python scripts/vote.py preview 20261206                                                    # 現在の資金余力に基づく賭け金を確認（投票なし）
uv run python scripts/vote.py run --exe /mnt/c/ipatgo/ipatgo.exe --env-file /mnt/c/ipatgo/.env     # プロンプトで START と入力して開始
```

- 認証情報ファイル（INET-ID、加入者番号、暗証番号、P-ARS番号の 4 項目）はリポジトリ外に保管します。
- 12 秒おきに当日の判定台帳（WFN 選定馬）を監視し、発走 1 分前より前のレースを 1 レースずつ投票します。
- 賭け金は WFK（`trifecta/policy/wfk.py`）で算出します。資金余力は `30,000 円 + 精算済み損益 - 未確定の投票額` とし、結果未確定の投票額は全額損失として保守的に計上します。
- 安全上限（`configs/tansho_kihon.yaml` の `limits`）は 1 レース 1 万円、1 日 2 万円、開始時からの累計赤字 3 万円です。あわせて即PAT 側の購入限度額も事前に確認してください。
- 送信後は即PAT の投票履歴を取得し、新しい受付番号がちょうど 1 件追加され、購入内容が予約と完全一致することを検証します。一致しない場合は再送せず即座に停止します。
  受付未確認の注文が残っている場合は次回起動時にも停止するため、目視で確認したうえで `vote.py reconcile` により手動精算してください。
- レース確定後は投票履歴から払戻を自動照合し、投票台帳（`$TRIFECTA_STATE/vote_book.sqlite3`）へ記録します。
- Discord 通知を有効にする場合は環境変数 `TRIFECTA_DISCORD_WEBHOOK` を設定します（Webhook URL はファイルやログに記載しないでください）。

## 年替わり時のパラメータ更新

WFK の `mu_adj`（1 レースあたりの補正後ケリー比率和の平均）およびオッズ下落予測モデル（`drift`）は前年以前のデータから推定した値です。
年が替わったら以下のコマンドで翌年用の値を算出します。

```sh
uv run python scripts/verify.py calibrate 2027        # 2027 年用の mu_adj（2026 年の候補）と drift（2025・2026 年の勝ち馬）を算出
```

算出結果を `configs/tansho_kihon.yaml` へ反映する前に、`decision` Issue で内容を確認・合意してください。
同時に `naive` モデルの `pred_year` も 1 年進めます（学習対象となる直近 10 年のウィンドウがスライドします）。
一方、残差モデルと `nomkt` は 2004〜2018 年学習のまま固定としています（学習期間を変更する場合は事前に実験で検証してください）。
