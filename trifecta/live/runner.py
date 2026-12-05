"""開催日の当日推論ループ（``scripts/live.py decide <日付>``）。買い目判定と台帳出力のみを行い、実投票は vote モジュールが担当する。

各レースについて判断時刻 decision_at = 発走時刻 - 10 分に到達したタイミングで以下を実行する。

- 対象レースの 0B30 記録のうち captured_at <= decision_at - latency（cutoff）を満たすファイルのみを読み込む。
- 特徴量を構築し、3 種類のモデルで f、p_nomkt、p_naive を推論する（preds）。
- WFN で買い目を選定し、判定台帳（<state>/ledger/<日付>/{decisions,bets,preds,features}/<race_key>_N10.parquet）へ一度だけ書き出す。
  書き出し時刻が発走時刻以降になった場合は台帳へ記録しない。

retro=True を指定すると、記録済み開催日の各判断時刻を再現するリプレイ検証モード（mode="retro"、検証用台帳へ出力）で動作する。
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from trifecta.features import pace as FPC
from trifecta.policy import wfn as W

from . import live as LV
from . import parse as P
from .model import TanshoModel

STATIC_VERSION = 1


class Runner:
    def __init__(self, date: str, cfg: dict, real: Path, raw_realtime: Path, layouts: dict, ledger_root: Path,
                 work: Path, model_dir: Path, meta: dict, fetch_log: Path | None = None, retro: bool = False, log=print,
                 history_until=None, training_until=None):
        self.date, self.cfg, self.real, self.layouts = date, cfg, Path(real), layouts
        self.raw = Path(raw_realtime)
        self.log_path = fetch_log
        self.retro = retro
        self.mode = "retro" if retro else "live"
        self.ledger = LV.LiveLedger(ledger_root, date)
        self.work = Path(work)
        self.model_dir = Path(model_dir)
        self.meta = meta
        self.log = log
        self.sp = W.WFNSpec.from_cfg(cfg)
        self.N = self.sp.offset_min
        self.latency = float(cfg["decision"]["latency_sec"])
        self.max_age = float(cfg["decision"]["max_age_sec"])
        self.threads = int(cfg["decision"]["threads"])
        self.pace_cfg = FPC.PaceConfig.from_dict(cfg["pace"])
        self.history_until = history_until
        self.training_until = training_until

    def _fetch_log(self) -> dict:
        return P.load_fetch_log(self.log_path) if self.log_path is not None and self.log_path.exists() else {}

    # --- 開催日朝の初期化 -----------------------------------------------------
    def setup(self, now: datetime | None = None) -> None:
        cards = P._files(self.raw / P.CARD_SPEC / self.date, self._fetch_log())
        if now is not None:
            cards = [c for c in cards if c[1] <= now]
        if not cards:
            raise SystemExit(f"{self.date}: 出走表（0B15）の記録が見つかりません")
        self.card_file, self.card_at = cards[-1]
        rs = pl.read_parquet_schema(self.real / "races.parquet")
        es = pl.read_parquet_schema(self.real / "entries.parquet")
        self.races, ent = LV.card(self.card_file, self.layouts, rs, es)
        eh = pl.read_parquet(self.real / "entries.parquet", columns=["race_key", "horse_id", "sex_code", "horse_weight"])
        rh = pl.read_parquet(self.real / "races.parquet", columns=["race_key", "date"])
        rh = rh.filter(pl.col("date") < self.races["date"].min())       # 当日以降の結果を履歴に含めない（リプレイ検証でも同様）
        if self.history_until is not None:
            rh = rh.filter(pl.col("date") <= self.history_until)
        self.entries = LV.impute_weight(ent, eh, rh)
        self.schedule = (self.races.filter(pl.col("post_at").is_not_null())
                         .select("race_key", "post_at", "n_registered", captured_at=pl.lit(self.card_at, pl.Datetime("us"))))
        st_path, st_meta = self.work / "static_today.parquet", self.work / "static_today.json"
        pt_path, ph_path = self.work / "pace_today.parquet", self.work / "pace_hist.parquet"
        info = {"card_file": self.card_file.name, "processed_last_date": str(self.history_until or rh["date"].max()),
                "static_version": STATIC_VERSION}
        if (st_path.exists() and st_meta.exists() and pt_path.exists() and ph_path.exists()
                and all(json.loads(st_meta.read_text()).get(k) == info[k] for k in ("card_file", "static_version"))):
            self.static = pl.read_parquet(st_path)
            self.pace_today, self.pace_hist = pl.read_parquet(pt_path), pl.read_parquet(ph_path)
        else:
            t = time.time()
            LV.work_dir_with_today(self.real, self.work, self.races, self.entries.drop("_hw_imputed"),
                                   self.history_until, self.training_until)
            keys = self.races["race_key"].to_list()
            self.static = LV.build_static(self.work, keys)
            sg = LV.build_static_g(self.work, keys, self.races["date"].min())
            self.static = self.static.join(sg, on=["race_key", "umaban"], how="left")
            self.pace_today, self.pace_hist = LV.build_static_pace(self.work, keys, self.pace_cfg)
            self.pace_today.write_parquet(pt_path)
            self.pace_hist.write_parquet(ph_path)
            self.static.write_parquet(st_path)
            info.update(build_seconds=round(time.time() - t, 1), n_rows=self.static.height,
                        n_horse_weight_imputed=int(self.entries["_hw_imputed"].sum()))
            st_meta.write_text(json.dumps(info, ensure_ascii=False, indent=1))
        self.model = TanshoModel(self.model_dir, threads=self.threads)
        self.log(f"setup: {self.races.height} レース、{self.static.height} 頭、出走表 {self.card_file.name}、"
                 f"processed 最終開催日 {info['processed_last_date']}、モデル {self.model_dir}")

    # --- 時刻 -----------------------------------------------------------------
    def changes(self, now: datetime) -> dict[str, pl.DataFrame]:
        files = [f for f in P._files(self.raw / P.CHANGE_SPEC / self.date, self._fetch_log()) if f[1] <= now]
        out = P.parse_changes(files, self.layouts) if files else {}
        out["weather"] = LV.parse_weather(files, self.layouts)
        return out

    def weights(self, cutoff: datetime) -> pl.DataFrame:
        """0B11（速報馬体重）のうち cutoff までに記録された最新発表を馬ごとに取得する。"""
        files = [f for f in P._files(self.raw / P.WEIGHT_SPEC / self.date, self._fetch_log()) if f[1] <= cutoff]
        return P.weights_asof(P.parse_weights(files, self.layouts) if files else None, cutoff)

    def times(self, changes: dict) -> pl.DataFrame:
        return W.decision_times(self.schedule, changes.get("post_changes"), self.N, self.latency)

    # --- 勝率推論（cutoff 時点までの情報のみ使用） ---------------------------------
    def preds(self, rk: str, changes: dict) -> pl.DataFrame | None:
        if self.ledger.has("preds", rk, self.N):
            return pl.read_parquet(self.ledger.path("preds", rk, self.N))
        dt = self.times(changes).filter(pl.col("race_key") == rk).row(0, named=True)
        cutoff, post = dt["cutoff"], dt["post_at"]
        files = LV.visible(LV.race_files(self.raw, self.date, rk, self._fetch_log()), cutoff)
        if not files:
            return None
        tables = P.parse_odds_files(files, self.layouts)
        win, q = LV.market_inputs(tables, cutoff)
        if win.height == 0 or q.height == 0:
            return None
        pm = {rk: post}
        mdir = LV.write_market_dir(self.work / "market" / f"{rk}_N{self.N:02d}",
                                   pl.DataFrame({"race_key": [rk], "post_at": [post]},
                                                schema={"race_key": pl.String, "post_at": pl.Datetime("us")}),
                                   win, LV.quinella_snaps(q, pm))
        mk = LV.market_features(mdir)
        odds = LV.decision_odds(win, pm, self.N)
        cut = pl.DataFrame({"race_key": [rk], "cutoff": [cutoff]}, schema={"race_key": pl.String, "cutoff": pl.Datetime("us")})
        scr = W.scratched_asof(changes.get("scratches"), cut).get(rk, set())
        ent = self.entries.filter((pl.col("race_key") == rk) & ~pl.col("abnormal_code").is_in(list(LV.NOT_STARTED)))
        ok = set(odds.filter(pl.col("win_status") == "ok")["umaban"].to_list())
        live = (set(ent["umaban"].to_list()) - scr) & ok
        w = LV.weather_asof(changes["weather"], rk[:10], cutoff)
        # 馬体重: cutoff までに記録された 0B11 発表で差し替える（未発表の馬は朝時点の仮補完値のまま）
        hw_seen = self.weights(cutoff).filter(pl.col("race_key") == rk)
        static, hw = LV.apply_weights(self.static.filter(pl.col("race_key") == rk), self.entries, hw_seen)
        X = LV.assemble(static, mk, odds, {rk: live}, {rk: w}, self.model.k)
        pace = LV.pace_at_decision(self.pace_today, self.pace_hist, rk, live, self.pace_cfg)
        X = X.merge(pace.drop("race_key").to_pandas(), on="umaban", how="left", validate="one_to_one")
        out = self.model.predict(X)
        out = out.merge(hw.select("umaban", "hw_imputed").to_pandas(), on="umaban", how="left")
        out["hw_imputed"] = out["hw_imputed"].fillna(True).astype(bool)
        tl = self.static.filter(pl.col("race_key") == rk)["training_last_date"]
        out["training_last_date"] = tl.max() if tl.len() else None
        pr = pl.from_pandas(out).with_columns(
            model_name=pl.lit(self.model.meta["name"]), model_git_hash=pl.lit(self.model.meta.get("git_hash")),
            cutoff=pl.lit(cutoff), win_announced_at=pl.lit(odds["announced_at"].max()),
            win_captured_at=pl.lit(max(f[1] for f in files)), weather_code=pl.lit(w["weather_code"]),
            turf_going_code=pl.lit(w["turf_going_code"]), dirt_going_code=pl.lit(w["dirt_going_code"]),
            n_scratched_known=pl.lit(len(scr)),
            hw_announced_at=pl.lit(hw_seen["announced_at"].max(), pl.Datetime("us")))
        feats = sorted({c for b in self.model.residual + self.model.nomkt for c in b.feature_name()} | set(self.model.naive_features))
        fx = X.loc[:, ~X.columns.duplicated()]
        fx = fx[list(dict.fromkeys(["race_key", "umaban", *[c for c in feats if c in fx.columns]]))].copy()
        for c in fx.columns:
            if str(fx[c].dtype) == "category":
                fx[c] = fx[c].astype(object)
        self.ledger.write("preds", rk, self.N, pr)
        self.ledger.write("features", rk, self.N, pl.from_pandas(fx))
        return pr

    # --- 1 レースの買い目判定 ---------------------------------------------------
    def decide(self, rk: str, now: datetime) -> dict:
        changes = self.changes(now)
        r = self.times(changes).filter(pl.col("race_key") == rk).row(0, named=True)
        pr = self.preds(rk, changes)
        files = LV.visible(LV.race_files(self.raw, self.date, rk, self._fetch_log()), r["cutoff"])
        tables = P.parse_odds_files(files, self.layouts) if files else {"captures": pl.DataFrame(schema=P.CAPTURE_SCHEMA)}
        tables["schedule"] = self.schedule.filter(pl.col("race_key") == rk)
        for k in ("post_changes", "scratches"):
            if k in changes:
                tables[k] = changes[k]
        fr = W.decide(tables, pr, self.sp, latency_sec=self.latency, max_age_sec=self.max_age, mode=self.mode, meta=self.meta)
        decided_at = datetime.now() if not self.retro else now
        if not self.retro and decided_at >= r["post_at"]:
            self.log(f"{rk}: 出力時刻 {decided_at:%H:%M:%S} が発走時刻 {r['post_at']:%H:%M} を過ぎたため台帳への記録を中止します")
            return {"race_key": rk, "status": "after_post"}
        for kind in ("decisions", "bets"):
            df = fr[kind]
            if df.width:
                df = df.with_columns(decided_at=pl.lit(decided_at, pl.Datetime("us")),
                                     cutoff=pl.lit(r["cutoff"], pl.Datetime("us")))
            self.ledger.write(kind, rk, self.N, df)
        d = fr["decisions"].row(0, named=True)
        self.log(f"{rk} post {r['post_at']:%H:%M} cutoff {r['cutoff']:%H:%M:%S} decided {decided_at:%H:%M:%S} "
                 f"status={d['status']} bets={d['n_bets']} stake_wfn={d['stake']:.0f}")
        return {"race_key": rk, "status": d["status"], "n_bets": d["n_bets"]}

    # --- リアルタイム実行ループ -------------------------------------------------
    def run(self, wait_sec: float = 8.0, late_sec: float = 90.0, poll_sec: float = 2.0, skip_log: Path | None = None) -> None:
        done = {rk for rk in self.schedule["race_key"] if self.ledger.has("decisions", rk, self.N)}
        skipped: set = set()
        while True:
            now = datetime.now()
            todo = 0
            for r in self.times(self.changes(now)).sort("decision_at").iter_rows(named=True):
                rk = r["race_key"]
                if rk in done or rk in skipped:
                    continue
                todo += 1
                if now < r["decision_at"] + timedelta(seconds=wait_sec):
                    continue
                if now > r["decision_at"] + timedelta(seconds=late_sec):
                    skipped.add(rk)
                    self.log(f"skip {rk}: 判断時刻 {r['decision_at']:%H:%M:%S} を過ぎた後に開始されたため見送ります")
                    if skip_log is not None:
                        with open(skip_log, "a", encoding="utf-8") as f:
                            f.write(json.dumps({"race_key": rk, "decision_at": str(r["decision_at"]),
                                                "post_at": str(r["post_at"]), "noticed_at": str(now),
                                                "reason": "decision_time_passed"}, ensure_ascii=False) + "\n")
                    continue
                try:
                    self.decide(rk, now)
                except Exception:
                    self.log(f"error {rk}:\n{traceback.format_exc()}")
                    skipped.add(rk)
                    continue
                done.add(rk)
            if todo == 0:
                self.log("全レースの判断時刻を過ぎたため終了します")
                return
            sys.stdout.flush()
            time.sleep(poll_sec)

    def replay(self, race_keys: list[str] | None = None) -> None:
        """記録済み開催日について、各レースの判断時刻（decision_at + 1 秒）を再現してリプレイ検証を実行する（retro）。"""
        ch_all = self.changes(datetime(2100, 1, 1))
        for r in self.times(ch_all).sort("decision_at").iter_rows(named=True):
            if race_keys and r["race_key"] not in race_keys:
                continue
            if self.ledger.has("decisions", r["race_key"], self.N):
                continue
            try:
                self.decide(r["race_key"], r["decision_at"] + timedelta(seconds=1))
            except Exception:
                self.log(f"error {r['race_key']}:\n{traceback.format_exc()}")
