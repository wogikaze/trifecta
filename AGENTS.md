# AI エージェントへの指示

このリポジトリで作業する AI エージェント（Claude Code・Codex など）向け。人間向けの決まりは [CONTRIBUTING.md](CONTRIBUTING.md) にあり、ここはその要点と追加。

## 最初に読むもの

- [README.md](README.md)、[docs/tansho-kihon.md](docs/tansho-kihon.md)
- 設計の判断: `gh issue list --label decision --state all`、本文は `gh issue view <番号>`。判断は git に置いていない。

## 守ること

- 返答・ドキュメント・コメントは日本語。
- 分割は時系列だけ。特徴量に判断の時刻（発走 10 分前）より後の情報を入れない。確定オッズを特徴量にしない。
- 回収率は控除率込みで評価する。holdout の結果を見て候補を選び直さない。
- 実験は `experiments/YYYY-MM-DD_<ハンドル>_<名前>/` に新しく作り、結果を書いたあとは書き換えない。
- 数値は `configs/` に書く。当日の判断と検証で同じ関数を使う（`trifecta/policy/`）。
- 「効かない」「届かない」などの結論は、どのモデル・特徴量・期間での結果かを同じ文に書く。
- 人間が渡したアイデアや観察は、要約せず原文のまま Issue（`idea`）に残してから取りかかる。実測する前に「だめだった」と閉じない。

## してはいけないこと

- `data/`・`models/`・JRA-VAN の仕様書・認証情報・webhook の URL をコミットしない。ログや Issue にも書かない。
- `limits`（実際の投票の上限）を `decision` の Issue での合意なしに変えない。
- 人間の確認なしに実際の投票（`scripts/vote.py run`）を起動しない。
- 採用済みの `decision` の Issue の本文を書き換えない（新しい Issue を立てて置き換える）。
- main へ直接 push しない。
