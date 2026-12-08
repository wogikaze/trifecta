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

## 独立した予測実行（加工済み入力）

Python 3.12.14 の専用仮想環境に依存関係を導入する（既存環境と混ぜない）。

```sh
python -m venv .venv
# Windows: .venv/Scripts/python -m pip install -r requirements.txt
# Linux: .venv/bin/python -m pip install -r requirements.txt
```

権限を確認した上で、元データ保有者は固定モデル22ファイル（約33.6 MiB）をローカルの別ディレクトリへコピーできる。公開Gitにモデルを追加する手順ではない。

```sh
python export_inputs.py --input-root /path/to/authorized/snapshot --output-dir /path/to/new-model-bundle --scope prediction
python verify_inputs.py --input-root /path/to/model-bundle --contract prediction_input_contract.json
python predict_offline.py --input-root /path/to/model-bundle --features /path/to/prepared.parquet --output /path/to/new-predictions.json
```

加工済みParquetは feature_schema.json の231列・型に一致させ、対象レースの全出走馬について発走前に利用可能な情報だけで作る。元の特徴量加工コードは research/active/conventional_candidate_pool_v1/forward_bundle_v1/ にある。予測スクリプトは欠損列、型違い、馬番重複などを拒否し、確率の総和を検査する。出走馬の完全性と時点の適切性は入力作成者が別途保証する必要がある。

出力は race_id、umaban、horse_id、race_date、win_probability を含むJSON。固定モデル pool_all の確率のみを出力する。市場統合 prior_first の再現ではない。モデルおよび階層状態は2026-08-16時点で固定され、状態の更新、最新出馬表の取得、原始データからの新規レース特徴量生成、T-6時点の受領証明・完全な再学習は未対応。出力は OFFLINE_UNCERTIFIED とし、実運用や馬券購入には使わない。

過去評価・スモークテストの入力も権限確認後にまとめて移す場合は export_inputs.py の --scope all を使用できる。公開Gitには実データ、学習済み重み、出走馬別確率を含めない。
