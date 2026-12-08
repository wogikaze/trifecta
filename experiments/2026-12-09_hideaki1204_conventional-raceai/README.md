# 従来型競馬AI（独立研究）

Issue #11。T-6（発走6分前）を固有仕様として維持し、T-10とは区別する。既存の2方式は変更しない。

## 仮説・変更点
過去成績、競走条件、順位学習、集合モデル、市場情報を組み合わせる。既存研究の事後的共有であり、事前登録実験ではない。

## 再現手順
Python 3.12.14の独立環境でrequirements.txtを導入する。各入力契約のパスとSHA256に一致する適法なローカル入力を用意する。信頼できるモデルのみ読み込む。

```sh
python run.py --mode replay --input-root /path/to/snapshot --output /path/to/new-replay.json
python run.py --mode smoke --input-root /path/to/snapshot --output /path/to/new-smoke.json
```

## 結果・結論
32,479レース、9fold（3–11）、Top1 29.9917%、NLL 2.0640992470、Brier 0.8219166375。保存済みOOFの8方式を再現し、34レースの非採点スモークテストに合格。完全な再学習・新規レース予測・独立前向き評価は未検証。旧学習コードを本番で実行しない。

## 制約
41件の個別lint例外を使用。依存環境は本体と分離する。データ・モデル・認証情報は共有しない。元研究コミット未確定のためgit_hashはnull。配布権限は別途確認する。
