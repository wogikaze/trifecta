# 共同開発の決まり

## 流れ

1. やりたいことを Issue に書く（`idea` か `bug`）。設計の判断が要るなら `decision` の Issue を立てる。
2. ブランチを切って作業し、PR を出す。main へ直接 push しない。
3. CI（lint・テスト）が通り、1 人以上が見たらマージする。

## 設計の判断（decision）

分割の期間・評価の指標・特徴量の方針・賭けの規則・上限のような「なぜそうしたか」を残すべき判断は、
**GitHub Issues の `decision` ラベル**に書く。git には置かない。

- テンプレート（`.github/ISSUE_TEMPLATE/decision.yml`）: 背景・選択肢・決定・結果。
- 状態はラベルで表す: `decision:proposed` → `decision:accepted`（または却下で close）。
- **採用した Issue の本文は書き換えない。** 変えるときは新しい Issue を立て、古い方に `decision:superseded` と後継へのリンクを付ける。
- PR・実験の README からは `#番号` で参照する。
- 一覧: `gh issue list --label decision --state all`

## 実験

`experiments/YYYY-MM-DD_<ハンドル>_<短い名前>/` に 1 実験 1 ディレクトリ。ハンドル名を入れるのは、同じ日の同じ名前で衝突しないため。

- `README.md` に **仮説・変更点・結果・結論** を書く。仮説は実行前に書いてコミットする。
- `config.yaml` に再現に要る全パラメータを書く。
- `results.json` に最低限 `metrics`・`git_hash`・`data_version`・`seed` を記録する。実行前にコミットし、クリーンな作業ツリーで走らせる。
- 結果を書いたディレクトリは書き換えない。やり直すときは新しいディレクトリを作る。
- 大きな出力（予測・モデル）はコミットしない。置き場所と作り方を README に書く。

## 評価

- 分割は **時系列だけ**。ランダムに分けない。
- 特徴量にはレースの発走 10 分前（判断の時刻）より後の情報を使わない。確定オッズは学習のオフセットと精算にだけ使う。
- 回収率は控除率込み、自分の賭け金が払戻に与える影響込みで出す（`trifecta/policy/payout.py`）。的中率だけで良し悪しを決めない。
- holdout（`configs/*.yaml` の `holdout_from` 以降）は、何度も見るほど汚れる。見る前に何を比べるかを決め、見た回数を README に書く。
- 「効かない」「市場に勝てない」と書くときは、どのモデル・特徴量・期間での結果かを同じ文に書く。

## コード

- 処理の本体は `trifecta/`、`scripts/` は引数を読んで呼ぶだけにする。
- 数値は `configs/` に書く。コードにマジックナンバーを書かない。
- 当日の判断と後からの再生（`backtest.py`）は同じ関数（`policy/wfn.py`・`policy/wfk.py`）を使う。式を二重に書かない。
- `uv run ruff check .` と `uv run pytest` が通ること。

## データと秘密

- `data/`・`models/`・JRA-VAN の仕様書・SDK はコミットしない（`.gitignore`）。JRA-VAN のデータは規約上、第三者に配れない。
- 即PAT の認証情報・Discord の webhook の URL はファイル・ログ・Issue・PR に書かない。環境変数か、リポジトリの外のファイルに置く。
- 実際の投票の上限（`limits`）を変えるときは、先に `decision` の Issue で合意する。
