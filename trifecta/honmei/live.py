"""単勝本命モデルの当日の判定（``scripts/honmei.py decide <日付>``）。判定台帳に書くだけで、投票は vote モジュールが行う。

流れ（移植元の当日の工程と同じ）:
1. 朝: 最新の出走表（0B15）を前日までの生データに足して、当日の馬の特徴量を作る（features.build_base → build_rest）。
   負けて強しは前日までに ``scripts/honmei.py build`` で作った surprise.pkl を使う（当日の行は前走以前の値だけを使う）。
2. feature_refresh_min 分ごと（判定の合間）に、その時点までに記録された速報（0B11 馬体重・0B14 天候と馬場・取消と除外）を
   当てはめて特徴量を作り直す。判定には「判断時刻より前に作り終えた版」を使う。
3. 各レースの発走 5 分 45 秒前（seconds_before、発走時刻の変更 TC も当てはめる）から、記録済みの 0B30 のうち
   captured_at <= 今 − latency のものだけで「6 分前のオッズ」（発走 5 分前以前に発表された最後の中間オッズ）を作る。
   発走 6 分前の発表がまだ記録されていなければ待ち、give_up_seconds_before になったらその時点の値で判定する。
4. f = モデル（種 4 本の平均）、policy.select で買い目を選び、判定台帳
   <STATE>/<state.ledger>/<日付>/{decisions,bets,preds}/<race_key>_N06.parquet へ 1 度だけ書く。発走後になったら書かない。

retro=True は記録済みの開催日のやり直し（mode="retro"、各レースの判断時刻 + 1 秒の時点の記録だけを使う。当日以降の結果は使わない）。
"""
from __future__ import annotations

import json
import time
import traceback
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import polars as pl

from .. import config as C
from .. import paths
from ..jvdata.layout import load_layouts
from ..live import live as LV
from ..live import parse as P
from . import codes, dataset, odds, policy, source
from . import features as F
from .model import Honmei

OFFSET = 6   # 判定台帳のファイル名の N（6 分前の発表で判断する）


def _ts(x) -> datetime:
    return pd.Timestamp(x).to_pydatetime().replace(tzinfo=None)


class HonmeiLive:
    def __init__(self, cfg: dict, date: str, retro: bool = False, log=print):
        self.cfg, self.date, self.retro, self.log = cfg, date, retro, log
        self.day = pd.Timestamp(date)
        self.mode = "retro" if retro else "live"
        self.rt = paths.RAW / "realtime"
        self.layouts = load_layouts(paths.SPEC)
        st = cfg.get("state", {})
        root = paths.STATE / (st.get("ledger_retro", "ledger_honmei_retro") if retro else st.get("ledger", "ledger_honmei"))
        self.ledger = LV.LiveLedger(root, date)
        self.work = paths.STATE / "work" / date / "honmei"
        self.work.mkdir(parents=True, exist_ok=True)
        d = cfg["decision"]
        self.lead = timedelta(seconds=float(d["seconds_before"]))
        self.give_up = timedelta(seconds=float(d["give_up_seconds_before"]))
        self.latency = timedelta(seconds=float(d["latency_sec"]))
        self.refresh_every = timedelta(minutes=float(d["feature_refresh_min"]))
        self.pol = policy.Policy.from_cfg(cfg)
        self.stake = policy.Stake.from_cfg(cfg)
        fl = self.rt.parent.parent / "logs" / f"realtime_{date}.jsonl"
        self.fetch_log = P.load_fetch_log(fl) if fl.exists() else {}
        self.snapshots: list[tuple[datetime, pd.DataFrame]] = []   # (作った時点の情報の締め切り, 当日の特徴量)
        self.build_seconds = 300.0

    # --- 朝 -----------------------------------------------------------------------
    def setup(self, now: datetime | None = None) -> None:
        cards = P._files(self.rt / P.CARD_SPEC / self.date, self.fetch_log)
        if now is not None:
            cards = [c for c in cards if c[1] <= now]
        if not cards:
            raise SystemExit(f"{self.date}: 出走表（0B15）の記録が見つかりません")
        self.card_file, self.card_at = cards[-1]
        self.schedule = {r["race_key"]: r["post_at"] for r in P.parse_schedule(self.card_file, self.card_at, self.layouts).iter_rows(named=True)}
        t0 = time.time()
        races, info, blinker = source.build_races(paths.RAW, self.cfg["history_from"], extra=[self.card_file],
                                                  results_before=self.date if self.retro else None)
        self.races = races[races["date"] <= self.day].copy()
        self.blinker = blinker[blinker["race_id"].isin(set(self.races["race_id"]))].copy()
        self.info = info[info["date"] <= self.day].copy()
        self.races["race_key"] = [source.race_key16(d, r) for d, r in zip(self.races["date"], self.races["race_id"])]
        self.info["race_key"] = [source.race_key16(d, r) for d, r in zip(self.info["date"], self.info["race_id"])]
        until = self.day - pd.Timedelta(days=1)
        tr = source.read_training(paths.RAW, pd.Timestamp(self.cfg["history_from"]).year - 1)
        self.training = tr[tr["date"] <= until]
        d = dataset.out_dir()
        self.fus = pd.read_pickle(d / "surprise.pkl")
        self.fus = self.fus[self.fus["date"] < self.day]
        last = self.fus["date"].max()
        if last < self.day - pd.Timedelta(days=10):
            self.log(f"注意: 負けて強しが {last:%Y-%m-%d} までしかありません（scripts/honmei.py build で作り直してください）")
        self.track = dataset.load_track(self.cfg)
        self.pp_cfg = {**self.cfg["position_pred"], "cache_dir": str(d / "position_models")}
        self.model = Honmei(C.model_dir(self.cfg))
        n_today = int((self.races["date"] == self.day).sum())
        self.log(f"setup: 出走表 {self.card_file.name}（{len(self.schedule)} レース・{n_today} 頭）、"
                 f"生データ {time.time() - t0:.0f} 秒、モデル {self.model.meta['last_date']} まで")

    # --- 速報 ---------------------------------------------------------------------
    def changes(self, cutoff: datetime) -> dict:
        files = [f for f in P._files(self.rt / P.CHANGE_SPEC / self.date, self.fetch_log) if f[1] <= cutoff]
        out = P.parse_changes(files, self.layouts) if files else {}
        out["weather"] = LV.parse_weather(files, self.layouts)
        return out

    def post_at(self, rk: str, ch: dict, cutoff: datetime) -> datetime:
        t = self.schedule[rk]
        pc = ch.get("post_changes")
        if pc is not None and pc.height:
            x = pc.filter((pl.col("race_key") == rk) & (pl.col("captured_at") <= cutoff) & pl.col("post_at_new").is_not_null())
            if x.height:
                t = x["post_at_new"][-1]
        return t

    def scratched(self, ch: dict, cutoff: datetime) -> set[tuple[str, int]]:
        sc = ch.get("scratches")
        if sc is None or sc.height == 0:
            return set()
        x = sc.filter(pl.col("captured_at") <= cutoff)
        return {(k, int(u)) for k, u in zip(x["race_key"], x["umaban"])}

    # --- 特徴量 -------------------------------------------------------------------
    def build(self, as_of: datetime) -> pd.DataFrame:
        """as_of までに記録された速報を当てはめて、当日の馬の特徴量を作る。"""
        t0 = time.time()
        ch = self.changes(as_of)
        r, info = self.races.copy(), self.info.copy()
        today = (r["date"] == self.day).to_numpy()
        scr = self.scratched(ch, as_of)
        hit = np.array([(k, int(u)) in scr for k, u in zip(r["race_key"], r["umaban"])])
        r.loc[today & hit, "abnormal"] = 1
        wfiles = [f for f in P._files(self.rt / P.WEIGHT_SPEC / self.date, self.fetch_log) if f[1] <= as_of]
        w = P.weights_asof(P.parse_weights(wfiles, self.layouts) if wfiles else None, as_of)
        wm = {(k, int(u)): hw for k, u, hw in zip(w["race_key"], w["umaban"], w["horse_weight"])}
        bw = [wm.get((k, int(u))) for k, u in zip(r.loc[today, "race_key"], r.loc[today, "umaban"])]
        r.loc[today, "body_weight"] = [int(x) if x is not None and x == x else 0 for x in bw]
        we = ch["weather"]
        for rk in r.loc[today, "race_key"].unique():
            wa = LV.weather_asof(we, rk[:10], as_of)
            m = (r["race_key"] == rk).to_numpy()
            surf = r.loc[m, "surface"].iloc[0]
            gc = wa["turf_going_code"] if surf == "芝" else wa["dirt_going_code"]
            if gc is not None and gc in codes.GOING:
                r.loc[m, "going"] = codes.GOING[gc]
            if wa["weather_code"] is not None and wa["weather_code"] in codes.WEATHER:
                info.loc[info["race_key"] == rk, "weather"] = codes.WEATHER[wa["weather_code"]]
        base = F.build_base(r.drop(columns="race_key"), info.drop(columns="race_key"), self.training, self.blinker, self.track)
        df = F.build_rest(base, self.fus, self.pp_cfg)
        df = df[df["date"] == self.day].copy()
        df["race_key"] = [source.race_key16(d, x) for d, x in zip(df["date"], df["race_id"])]
        self.build_seconds = time.time() - t0
        self.log(f"特徴量を作り直した（{as_of:%H:%M:%S} までの速報、{len(df)} 頭、{self.build_seconds:.0f} 秒）")
        return df

    def features_at(self, cutoff: datetime) -> pd.DataFrame | None:
        ok = [s for s in self.snapshots if s[0] <= cutoff]
        return ok[-1][1] if ok else None

    def refresh(self, as_of: datetime) -> None:
        self.snapshots.append((as_of, self.build(as_of)))

    # --- 6 分前のオッズ ---------------------------------------------------------------
    def odds_at(self, rk: str, cutoff: datetime, post: datetime) -> tuple[pd.DataFrame, datetime | None, datetime | None]:
        files = LV.visible(LV.race_files(self.rt, self.date, rk, self.fetch_log), cutoff)
        if not files:
            return pd.DataFrame(), None, None
        lines = [ln for f, _ in files for ln in P.read_file(f) if ln[:2] in (b"O1", b"O2")]
        lines = odds._sorted_unique(lines)
        w = pd.DataFrame(odds.win_rows([x for x in lines if x[:2] == b"O1"], post))
        q = pd.DataFrame(odds.quinella_rows([x for x in lines if x[:2] == b"O2"], post))
        if w.empty or "odds_m5" not in w:
            return pd.DataFrame(), None, max(f[1] for f in files)
        cols = [c for c in ["umaban", "odds_m60", "odds_m30", "odds_m10", "odds_m5", "time_m5"] if c in w.columns]
        o = w[cols].copy()
        for c in ["odds_m60", "odds_m30", "odds_m10"]:
            if c not in o:
                o[c] = np.nan
        if not q.empty:
            o = o.merge(q.reindex(columns=["umaban", "qn_top2_m5", "qn_top2_m60"]), on="umaban", how="left")
        else:
            o["qn_top2_m5"], o["qn_top2_m60"] = np.nan, np.nan
        return o, _ts(w["time_m5"].dropna().max()) if w["time_m5"].notna().any() else None, max(f[1] for f in files)

    # --- 1 レースの判定 ---------------------------------------------------------------
    def decide(self, rk: str, now: datetime, final: bool) -> dict | None:
        """final = False のとき、6 分前の発表がまだなら None を返す（後でやり直す）。"""
        cutoff = now - self.latency
        ch = self.changes(cutoff)
        post = self.post_at(rk, ch, cutoff)
        decision_at = post - self.lead
        o, ann, cap = self.odds_at(rk, cutoff, post)
        if not final and (ann is None or ann < post - timedelta(minutes=6)):
            return None
        d = {"race_key": rk, "policy_id": policy.POLICY_ID, "offset_min": OFFSET, "post_at": post, "decision_at": decision_at,
             "cutoff": cutoff, "mode": self.mode, "status": "ok", "n_horses": None, "win_announced_at": ann,
             "win_captured_at": cap, "n_bets": 0, "stake": 0.0, "model_last_date": self.model.meta["last_date"]}
        bets: list[dict] = []
        feat = self.features_at(cutoff)
        scr = {u for k, u in self.scratched(ch, cutoff) if k == rk}
        if o.empty or ann is None:
            d["status"] = "no_odds"
        elif feat is None:
            d["status"] = "no_features"
        else:
            x = feat[(feat["race_key"] == rk) & ~feat["umaban"].isin(scr)].drop(columns=[c for c in o.columns if c != "umaban" and c in feat.columns])
            x = x.merge(o, on="umaban", how="left").sort_values("umaban").reset_index(drop=True)
            d["n_horses"] = len(x)
            if x.empty:
                d["status"] = "no_horses"
            elif x["odds_m5"].isna().any() or not (x["odds_m5"] >= 1).all():
                d["status"] = "horse_set_mismatch"
            else:
                x = odds.add_odds_cols(x)
                f = self.model.predict_f(x)
                s = policy.select(f, x["odds_m5"].to_numpy(), self.pol)
                pr = pd.DataFrame({"race_key": rk, "umaban": x["umaban"].astype(int), "horse_name": x["horse_name"],
                                   "odds_m5": x["odds_m5"], "f": f, "p_m5": s["p_m5"], "p": s["p"], "ev": s["ev"], "sel": s["sel"],
                                   "cutoff": cutoff, "win_announced_at": ann})
                self._write("preds", rk, pl.from_pandas(pr))
                sel = np.flatnonzero(s["sel"])
                yen = self.stake.race_stakes(s["ev"][sel], x["odds_m5"].to_numpy()[sel], room=self.stake.start_loss_limit, spent_today=0.0)
                for j, i in enumerate(sel):
                    c = f"{int(x['umaban'].iloc[i]):02d}"
                    bets.append({"bet_id": f"{rk}-{policy.POLICY_ID}-{c}", "policy_id": policy.POLICY_ID, "race_key": rk,
                                 "offset_min": OFFSET, "post_at": post, "decision_at": decision_at, "mode": self.mode,
                                 "bet_type": "win", "combination": c, "p": float(s["p"][i]), "p_mkt": float(s["p_m5"][i]),
                                 "p_10": float(s["p_m5"][i]), "f": float(f[i]), "odds_decision": float(x["odds_m5"].iloc[i]),
                                 "ev": float(s["ev"][i]), "stake": float(yen[j]), "captured_at": cap, "announced_at": ann})
                d["n_bets"], d["stake"] = len(bets), float(sum(b["stake"] for b in bets))
        decided_at = now if self.retro else datetime.now()
        if not self.retro and decided_at >= post:
            self.log(f"{rk}: 発走を過ぎたので台帳に書きません")
            return {"race_key": rk, "status": "after_post"}
        d["decided_at"] = decided_at
        self._write("bets", rk, pl.DataFrame(bets, infer_schema_length=None))
        self._write("decisions", rk, pl.DataFrame([d], infer_schema_length=None))
        self.log(f"{rk} 発走 {post:%H:%M} 6 分前の発表 {ann:%H:%M} status={d['status']} 買い目 {d['n_bets']}" if ann else
                 f"{rk} 発走 {post:%H:%M} status={d['status']}")
        return d

    def _write(self, kind: str, rk: str, df: pl.DataFrame) -> None:
        if not self.ledger.has(kind, rk, OFFSET):
            self.ledger.write(kind, rk, OFFSET, df)

    # --- ループ -------------------------------------------------------------------
    def run(self, poll_sec: float = 5.0) -> None:
        done = {rk for rk in self.schedule if self.ledger.has("decisions", rk, OFFSET)}
        while True:
            now = datetime.now()
            ch = self.changes(now)
            due = sorted((self.post_at(rk, ch, now) - self.lead, rk) for rk in self.schedule if rk not in done)
            if not due:
                self.log("全レースの判定を終えました")
                return
            for at, rk in due:
                if now < at:
                    break
                post = at + self.lead
                if now >= post - timedelta(seconds=60):
                    done.add(rk)
                    self.log(f"skip {rk}: 判断時刻を過ぎていたので見送ります")
                    continue
                try:
                    r = self.decide(rk, now, final=now >= post - self.give_up)
                except Exception:
                    self.log(f"error {rk}:\n{traceback.format_exc()}")
                    done.add(rk)
                    continue
                if r is not None:
                    done.add(rk)
            nxt = next((at for at, rk in due if rk not in done), None)
            last = self.snapshots[-1][0] if self.snapshots else None
            room = (nxt - now).total_seconds() if nxt else 1e9
            if (last is None or now - last >= self.refresh_every) and room > self.build_seconds + 60:
                self.refresh(now)
                continue
            time.sleep(poll_sec)

    def replay(self, races: list[str] | None = None) -> None:
        """記録済みの開催日: 30 分ごとの作り直しを再現し、各レースの判断時刻 + 1 秒で判定する（6 分前の発表を待つのも同じ）。"""
        ch_all = self.changes(datetime(2100, 1, 1))
        due = sorted((self.post_at(rk, ch_all, datetime(2100, 1, 1)) - self.lead, rk) for rk in self.schedule
                     if (not races or rk in races) and not self.ledger.has("decisions", rk, OFFSET))
        if not due:
            return
        t = due[0][0] - self.refresh_every
        for at, rk in due:
            while t + self.refresh_every <= at:
                t += self.refresh_every
            if not self.snapshots or self.snapshots[-1][0] < t:
                self.refresh(t)
            now = at + timedelta(seconds=1)
            post = at + self.lead
            while True:
                r = self.decide(rk, now, final=now >= post - self.give_up)
                if r is not None:
                    break
                now += timedelta(seconds=20)


def main(cfg: dict, date: str, retro: bool = False, races: list[str] | None = None, log=print) -> None:
    lv = HonmeiLive(cfg, date, retro=retro, log=log)
    if retro:
        lv.setup()
        lv.replay(races)
        return
    lv.setup(datetime.now())
    lv.refresh(datetime.now())
    lv.run()
    (lv.work / "done.json").write_text(json.dumps({"finished_at": datetime.now().isoformat()}, ensure_ascii=False), encoding="utf-8")
