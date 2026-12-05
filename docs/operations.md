---
title: 当日の運用
---

# 当日の運用

## 週の流れ

| いつ | 何をする | どこで |
| --- | --- | --- |
| 月〜金の夜 | processed を作り直す（月曜に前週の確定成績が入る） | `deploy/systemd/trifecta-update.*` |
| 開催日の朝 7:50 | 速報の記録を始める | Windows の `trifecta-jv-realtime` |
| 開催日の朝 7:55 | 当日の判断を始める（`scripts/raceday.sh` → `scripts/live.py decide`） | `deploy/systemd/trifecta-decide.*` |
| 開催日（常駐） | 自動投票（`scripts/vote.py run --unattended`） | `deploy/systemd/trifecta-vote.service` |
| 年が替わったら | `mu_adj` と目減りの見込み（drift）を作り直す（下） | 手で |

## 当日の判断（賭けない）

```sh
uv run python scripts/live.py check-data 20261206   # モデルと出走表があるか、processed の最後の確定成績の日
uv run python scripts/live.py decide 20261206
```

- 朝に 1 回、出走表から当日の行の特徴量（履歴・調教・血統・展開の馬ごとの部分）を作る（数分）。
- 各レースの発走 10 分前（+8 秒）に、その時刻までの記録だけで市場の特徴量と 3 つのモデルの予測を作り、WFN の馬を選ぶ。
- 判断の台帳: `$TRIFECTA_STATE/ledger/<日付>/{decisions,bets,preds,features}/<race_key>_N10.parquet`（1 回だけ書く）。
  `decisions` の `status` が `ok` 以外のレースは見送り（`no_odds`・`stale_odds`・`horse_set_mismatch`・`imputed_horse_weight`・
  `stale_training`・`no_probs` など）。
- 止まっても同じコマンドで再開できる（書いた判断は飛ばす。判断の時刻を 90 秒過ぎたレースは飛ばす）。

### 学習と当日のずれ（調教の表の鮮度）

学習の表の調教の列（`ts_*`・`tw_*`・`pr_slope_*`・`pr_wood_*`）は「レースの日より前の全部の追い切り」で作る。
当日の判断は、その朝の processed の調教の表までしか見ない。移植元の運用（金曜の夜に調教の表を作り直す）では、
日曜のレースに土曜の追い切りが入らず、2026-11-29 は 326 頭のうち 144 頭で坂路の最終追い切りの日・タイムが学習の表と違った。
`deploy/systemd/trifecta-update.timer` は移植元と同じ月〜金。土曜の夜にも調教の表を作り直すと当日の判断が学習に近づくが、
実投票の作りが変わるので、変えるなら decision の Issue で決めてから。

### 記録済みの開催日の再生

```sh
uv run python scripts/live.py decide 20261129 --retro --history-until 2026-11-23 --training-until 2026-11-27
uv run python scripts/verify.py live 20261129 --retro      # 後からの道筋（学習の表）との予測の差
```

`--history-until`・`--training-until` で、その日の朝に持っていた processed と調教の表の範囲に合わせる
（台帳の preds の `training_last_date`、作業ディレクトリの `static_today.json` の `processed_last_date` でわかる）。
合わせないと、後から入った結果・追い切りを使ってしまう。

## 自動投票（お金を賭ける）

本人の即PAT を IPATGO（Windows の実行ファイル）で操作する。**本人の端末から、本人が内容を確かめて起動する。**

```sh
uv run python scripts/vote.py check --exe /mnt/c/ipatgo/ipatgo.exe --env-file /mnt/c/ipatgo/.env   # 照会できるか
uv run python scripts/vote.py preview 20261206                                                    # 今の余裕での賭け金（買わない）
uv run python scripts/vote.py run --exe /mnt/c/ipatgo/ipatgo.exe --env-file /mnt/c/ipatgo/.env     # START と入力して開始
```

- 認証情報のファイル（INET-ID・加入者番号・暗証番号・P-ARS番号の 4 行）はリポジトリの外に置く。
- 12 秒おきに、判断の台帳の当日の WFN の馬を読み、発走 1 分前より前のレースを 1 つずつ買う。
- 賭け金は WFK（`trifecta/policy/wfk.py`）: 余裕 = 3 万円 + 精算済みの損益 − 結果待ち。結果待ちは全額の損として数える。
- 上限（`configs/tansho_kihon.yaml` の `limits`）: 1 レース 1 万円・1 日 2 万円・開始時からの累計赤字 3 万円。即PAT の購入限度額も確かめる。
- 送ったあと、投票履歴に新しい受付番号がちょうど 1 つ出て中身が一致することを確かめる。合わなければ止まり、再送しない。
  受付の確認できない注文が残っていると、次の起動でも止まる（手で確かめて `vote.py reconcile` で記録する）。
- 結果は投票履歴から自動で照合して台帳（`$TRIFECTA_STATE/vote_book.sqlite3`）に記録する。
- 通知を使うなら環境変数 `TRIFECTA_DISCORD_WEBHOOK`（URL はファイル・ログに書かない）。

## 年が替わったら

WFK の `mu_adj`（1 レースあたりのケリーの比の和の平均）と、目減りの見込み（`drift` の `trend`）は前の年のデータから作った値。

```sh
uv run python scripts/verify.py calibrate 2027        # 2027 年に使う mu_adj（2026 年の候補から）と drift（2025・2026 年の勝ち馬から）
```

結果を `configs/tansho_kihon.yaml` に入れる前に、decision の Issue で確かめる。
`naive` の `pred_year` も 1 つ進める（学習の 10 年の窓がずれる）。残差モデルと nomkt は 2004〜2018 年の学習のまま（替えるなら実験で確かめてから）。
