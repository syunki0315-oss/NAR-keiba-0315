import glob
import pickle
import re
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

TRACK_MAP = {"良": 0, "稍": 1, "稍重": 1, "重": 2, "不": 3, "不良": 3}
COURSE_MAP = {"ダ": 0, "芝": 1}
TURN_MAP = {"右": 0, "左": 1, "直": 2}
SEX_MAP = {"牡": 0, "牝": 1, "セ": 2}

FEATURE_COLS = [
    # レース・枠・馬場条件
    "place_code_num", "course_type_num", "distance", "turn_num", "track_cond_num",
    "is_wet", "prev1_track_cond", "track_cond_diff",
    "head_count", "class_level", "waku", "umaban", "umaban_ratio",
    # 馬の基本情報・今回条件変化
    "sex_num", "age", "kinryo", "kinryo_diff", "horse_weight", "weight_diff",
    "prev1_class_diff", "jockey_changed",
    # 過去走（全体・距離・コース・馬場適性）
    "horse_past_runs", "horse_win_rate", "horse_top3_rate",
    "same_dist_runs", "same_dist_top3_rate",
    "same_place_runs", "same_place_top3_rate",
    "same_cond_runs", "same_cond_top3_rate", "same_cond_avg_rank_ratio", "wet_aptitude_diff",
    # 直近走の着順・通過順・スピード
    "prev1_rank", "prev2_rank", "prev3_rank", "prev1_rank_ratio",
    "prev1_c3_ratio", "prev1_c4_ratio", "prev1_makuri",
    "prev1_last_3f", "prev1_time_diff", "prev1_speed",
    "dist_diff", "same_place_as_prev", "days_since_prev",
    "avg3_rank_ratio", "avg3_c3_ratio", "avg3_c4_ratio",
    "avg3_last_3f", "avg3_time_diff", "avg3_speed",
    # 過去走の市場評価（※当日オッズは不使用、前走までの格のみ）
    "prev1_pop", "prev1_pop_ratio", "prev1_log_odds",
    "avg3_pop_ratio", "prev1_pop_rank_diff",
    # 騎手・厩舎・コンビ（エリア内の過去実績）
    "jockey_runs", "jockey_win_rate", "jockey_top3_rate",
    "trainer_runs", "trainer_win_rate", "trainer_top3_rate",
    "jt_runs", "jt_win_rate", "jt_top3_rate",
    # 同レース内での相対比較
    "avg3_c4_ratio_diff_race", "avg3_speed_diff_race", "avg3_time_diff_race",
    "avg3_rank_ratio_diff_race", "avg3_pop_ratio_diff_race", "prev1_log_odds_diff_race",
    "jockey_win_rate_diff_race", "jt_win_rate_diff_race", "horse_top3_rate_diff_race",
    "same_cond_top3_rate_diff_race",
]


def parse_time_sec(val) -> float:
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    m = re.match(r"^(\d+):(\d+(?:\.\d+)?)$", s)
    if m:
        return int(m.group(1)) * 60.0 + float(m.group(2))
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_passing(val) -> tuple[float, float]:
    """通過順文字列（例: '3-3-2-1'）から(3角, 4角)を抽出"""
    if pd.isna(val):
        return np.nan, np.nan
    nums = re.findall(r"\d+", str(val))
    if not nums:
        return np.nan, np.nan
    c4 = float(nums[-1])
    c3 = float(nums[-2]) if len(nums) >= 2 else c4
    return c3, c4


def parse_class_level(text: str) -> float:
    s = str(text)
    if any(k in s for k in ["Jpn", "重賞", "ダービー", "記念", "賞典", "カップ"]):
        return 8.5
    for pat, val in [
        (r"A1", 8.0), (r"A2", 7.0), (r"\bA\b|A級", 7.5),
        (r"B1", 6.0), (r"B2", 5.0), (r"\bB\b|B級", 5.5),
        (r"C1", 4.0), (r"C2", 3.0), (r"C3", 2.0), (r"\bC\b|C級", 2.5),
        (r"新馬", 1.0), (r"2歳", 1.5), (r"3歳", 3.0),
    ]:
        if re.search(pat, s):
            return val
    return 4.0


def add_entity_past_stats(
    df: pd.DataFrame,
    col: str,
    prefix: str,
    prior_win: float = 0.08,
    prior_top3: float = 0.25,
    m: float = 20.0,
) -> pd.DataFrame:
    """開催日単位で過去成績を累積集計（同日リーク完全防止＋ベイズ平滑化）"""
    daily = (
        df.groupby([col, "date"], as_index=False)
        .agg(runs=("is_win", "size"), wins=("is_win", "sum"), top3s=("is_top3", "sum"))
        .sort_values([col, "date"])
    )
    g = daily.groupby(col, sort=False)
    daily[f"{prefix}_runs"] = g["runs"].cumsum() - daily["runs"]
    past_wins = g["wins"].cumsum() - daily["wins"]
    past_top3 = g["top3s"].cumsum() - daily["top3s"]
    daily[f"{prefix}_win_rate"] = (past_wins + prior_win * m) / (daily[f"{prefix}_runs"] + m)
    daily[f"{prefix}_top3_rate"] = (past_top3 + prior_top3 * m) / (daily[f"{prefix}_runs"] + m)

    merge_cols = [col, "date", f"{prefix}_runs", f"{prefix}_win_rate", f"{prefix}_top3_rate"]
    return df.merge(daily[merge_cols], on=[col, "date"], how="left")


def load_and_clean() -> pd.DataFrame:
    files = sorted(glob.glob("nar_data_*.csv"))
    if not files:
        raise FileNotFoundError("nar_data_*.csv が見つからないよ！")

    df = pd.concat(
        [pd.read_csv(f, dtype={"race_id": str, "place_code": str, "horse_id": str, "jockey_id": str, "trainer_id": str}) for f in files],
        ignore_index=True,
    )
    df = df.drop_duplicates(subset=["race_id", "umaban"]).copy()

    for col in ["rank", "waku", "umaban", "kinryo", "popularity", "win_odds", "last_3f", "distance", "head_count", "horse_weight", "weight_diff"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[df["rank"].notna() & (df["rank"] >= 1)].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["is_win"] = (df["rank"] == 1).astype(int)
    df["is_top3"] = (df["rank"] <= 3).astype(int)

    df["horse_key"] = df["horse_id"].fillna("").replace("", np.nan).fillna(df["horse_name"]).fillna("UNK_H")
    df["jockey_key"] = df["jockey_id"].fillna("").replace("", np.nan).fillna(df["jockey_name"]).fillna("UNK_J")
    df["trainer_key"] = df["trainer_id"].fillna("").replace("", np.nan).fillna(df["trainer_name"]).fillna("UNK_T")

    return df


def build_area_features(area_df: pd.DataFrame) -> pd.DataFrame:
    df = area_df.sort_values(["date", "race_id", "umaban"]).reset_index(drop=True).copy()

    if "is_win" not in df.columns:
        df["is_win"] = (pd.to_numeric(df["rank"], errors="coerce") == 1).astype(int)
    if "is_top3" not in df.columns:
        df["is_top3"] = (pd.to_numeric(df["rank"], errors="coerce") <= 3).astype(int)

    df["horse_key"] = df["horse_id"].fillna("").replace("", np.nan).fillna(df["horse_name"]).fillna("UNK_H")
    df["jockey_key"] = df["jockey_id"].fillna("").replace("", np.nan).fillna(df["jockey_name"]).fillna("UNK_J")
    df["trainer_key"] = df["trainer_id"].fillna("").replace("", np.nan).fillna(df["trainer_name"]).fillna("UNK_T")
    df["jt_key"] = df["jockey_key"].astype(str) + "_" + df["trainer_key"].astype(str)

    # 基本カテゴリ変換
    df["place_code_num"] = pd.to_numeric(df["place_code"], errors="coerce")
    df["course_type_num"] = df["course_type"].map(COURSE_MAP).fillna(0)
    df["turn_num"] = df["turn"].map(TURN_MAP).fillna(0)
    df["track_cond_num"] = df["track_cond"].map(TRACK_MAP).fillna(0)
    df["is_wet"] = (df["track_cond_num"] >= 1).astype(int)
    df["umaban_ratio"] = df["umaban"] / df["head_count"].clip(lower=1)
    df["class_level"] = (df["race_name"].fillna("") + " " + df["race_info_raw"].fillna("")).map(parse_class_level)

    sex_age = df["sex_age"].fillna("").astype(str)
    df["sex_num"] = sex_age.str[0].map(SEX_MAP).fillna(-1)
    df["age"] = pd.to_numeric(sex_age.str.extract(r"(\d+)")[0], errors="coerce")

    # 過去走特徴量を作るための元指標（すべてshift(1)経由で過去のみ参照）
    df["rank_ratio"] = df["rank"] / df["head_count"].clip(lower=1)
    df["pop_ratio"] = df["popularity"] / df["head_count"].clip(lower=1)
    df["log_odds"] = np.log1p(df["win_odds"].clip(lower=0))
    df["pop_rank_diff"] = df["popularity"] - df["rank"]

    df["time_sec"] = df["time"].map(parse_time_sec)
    df["speed"] = df["distance"] / df["time_sec"]
    race_best_time = df.groupby("race_id")["time_sec"].transform("min")
    df["time_diff"] = (df["time_sec"] - race_best_time).clip(lower=0, upper=10)

    passing_parsed = df["passing"].map(parse_passing)
    df["c3_pos"] = [p[0] for p in passing_parsed]
    df["c4_pos"] = [p[1] for p in passing_parsed]
    df["c3_ratio"] = df["c3_pos"] / df["head_count"].clip(lower=1)
    df["c4_ratio"] = df["c4_pos"] / df["head_count"].clip(lower=1)
    df["makuri"] = df["c3_pos"] - df["c4_pos"]

    # 馬ごとの良馬場・道悪それぞれの過去実績（完全リーク防止）
    df["_cur_good_run"] = (df["is_wet"] == 0).astype(int)
    df["_cur_good_top3"] = df["_cur_good_run"] * df["is_top3"]
    df["_cur_wet_run"] = df["is_wet"]
    df["_cur_wet_top3"] = df["_cur_wet_run"] * df["is_top3"]

    g = df.groupby("horse_key", sort=False)
    df["horse_past_runs"] = g.cumcount()
    past_wins = g["is_win"].cumsum() - df["is_win"]
    past_top3 = g["is_top3"].cumsum() - df["is_top3"]
    df["horse_win_rate"] = (past_wins + 0.08 * 5.0) / (df["horse_past_runs"] + 5.0)
    df["horse_top3_rate"] = (past_top3 + 0.25 * 5.0) / (df["horse_past_runs"] + 5.0)

    past_good_runs = g["_cur_good_run"].cumsum() - df["_cur_good_run"]
    past_good_top3 = g["_cur_good_top3"].cumsum() - df["_cur_good_top3"]
    past_wet_runs = g["_cur_wet_run"].cumsum() - df["_cur_wet_run"]
    past_wet_top3 = g["_cur_wet_top3"].cumsum() - df["_cur_wet_top3"]

    good_top3_rate = (past_good_top3 + 0.25 * 3.0) / (past_good_runs + 3.0)
    wet_top3_rate = (past_wet_top3 + 0.25 * 3.0) / (past_wet_runs + 3.0)
    df["wet_aptitude_diff"] = wet_top3_rate - good_top3_rate
    df["same_cond_runs"] = np.where(df["is_wet"] == 1, past_wet_runs, past_good_runs)
    df["same_cond_top3_rate"] = np.where(df["is_wet"] == 1, wet_top3_rate, good_top3_rate)

    gc = df.groupby(["horse_key", "is_wet"], sort=False)
    df["same_cond_avg_rank_ratio"] = gc["rank_ratio"].transform(lambda s: s.shift(1).expanding().mean())

    df["prev1_track_cond"] = g["track_cond_num"].shift(1)
    df["track_cond_diff"] = df["track_cond_num"] - df["prev1_track_cond"]

    # 同距離・同場適性
    gd = df.groupby(["horse_key", "distance"], sort=False)
    df["same_dist_runs"] = gd.cumcount()
    past_d_top3 = gd["is_top3"].cumsum() - df["is_top3"]
    df["same_dist_top3_rate"] = (past_d_top3 + 0.25 * 3.0) / (df["same_dist_runs"] + 3.0)

    gp = df.groupby(["horse_key", "place_code"], sort=False)
    df["same_place_runs"] = gp.cumcount()
    past_p_top3 = gp["is_top3"].cumsum() - df["is_top3"]
    df["same_place_top3_rate"] = (past_p_top3 + 0.25 * 3.0) / (df["same_place_runs"] + 3.0)

    df["prev1_rank"] = g["rank"].shift(1)
    df["prev2_rank"] = g["rank"].shift(2)
    df["prev3_rank"] = g["rank"].shift(3)
    df["prev1_rank_ratio"] = g["rank_ratio"].shift(1)
    df["prev1_c3_ratio"] = g["c3_ratio"].shift(1)
    df["prev1_c4_ratio"] = g["c4_ratio"].shift(1)
    df["prev1_makuri"] = g["makuri"].shift(1)
    df["prev1_last_3f"] = g["last_3f"].shift(1)
    df["prev1_time_diff"] = g["time_diff"].shift(1)
    df["prev1_speed"] = g["speed"].shift(1)

    df["prev1_pop"] = g["popularity"].shift(1)
    df["prev1_pop_ratio"] = g["pop_ratio"].shift(1)
    df["prev1_log_odds"] = g["log_odds"].shift(1)
    df["prev1_pop_rank_diff"] = g["pop_rank_diff"].shift(1)

    df["dist_diff"] = df["distance"] - g["distance"].shift(1)
    df["same_place_as_prev"] = (df["place_code"] == g["place_code"].shift(1)).astype(float)
    df["days_since_prev"] = (df["date"] - g["date"].shift(1)).dt.days
    df["prev1_class_diff"] = df["class_level"] - g["class_level"].shift(1)
    df["kinryo_diff"] = df["kinryo"] - g["kinryo"].shift(1)

    prev_j = g["jockey_key"].shift(1)
    df["jockey_changed"] = np.where(prev_j.isna(), np.nan, (df["jockey_key"] != prev_j).astype(float))

    for src, dst in [
        ("rank_ratio", "avg3_rank_ratio"),
        ("c3_ratio", "avg3_c3_ratio"),
        ("c4_ratio", "avg3_c4_ratio"),
        ("last_3f", "avg3_last_3f"),
        ("time_diff", "avg3_time_diff"),
        ("speed", "avg3_speed"),
        ("pop_ratio", "avg3_pop_ratio"),
    ]:
        df[dst] = g[src].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())

    # 騎手・厩舎・コンビの過去実績
    df = add_entity_past_stats(df, "jockey_key", "jockey", prior_win=0.09, prior_top3=0.27, m=25.0)
    df = add_entity_past_stats(df, "trainer_key", "trainer", prior_win=0.09, prior_top3=0.27, m=25.0)
    df = add_entity_past_stats(df, "jt_key", "jt", prior_win=0.09, prior_top3=0.27, m=15.0)

    # レース内の相対比較
    for src, dst in [
        ("avg3_c4_ratio", "avg3_c4_ratio_diff_race"),
        ("avg3_speed", "avg3_speed_diff_race"),
        ("avg3_time_diff", "avg3_time_diff_race"),
        ("avg3_rank_ratio", "avg3_rank_ratio_diff_race"),
        ("avg3_pop_ratio", "avg3_pop_ratio_diff_race"),
        ("prev1_log_odds", "prev1_log_odds_diff_race"),
        ("jockey_win_rate", "jockey_win_rate_diff_race"),
        ("jt_win_rate", "jt_win_rate_diff_race"),
        ("horse_top3_rate", "horse_top3_rate_diff_race"),
        ("same_cond_top3_rate", "same_cond_top3_rate_diff_race"),
    ]:
        race_mean = df.groupby("race_id")[src].transform("mean")
        df[dst] = df[src] - race_mean

    return df


def softmax_race_probs(race_ids: pd.Series, raw_logits: np.ndarray, alpha: float) -> np.ndarray:
    """レースごとにロジット×alphaをsoftmaxして確率合計=1.0にする"""
    s = pd.Series(raw_logits * alpha, index=race_ids.index)
    max_s = s.groupby(race_ids).transform("max")
    exp_s = np.exp(s - max_s)
    return (exp_s / exp_s.groupby(race_ids).transform("sum")).to_numpy()


def fit_temperature_alpha(race_ids: pd.Series, raw_logits: np.ndarray, is_win: np.ndarray) -> float:
    """キャリブレーション用データで勝ち馬の対数損失が最小になるalphaを探索"""
    best_alpha = 1.0
    best_loss = float("inf")
    win_mask = is_win == 1

    for alpha in np.linspace(0.5, 2.5, 101):
        probs = softmax_race_probs(race_ids, raw_logits, float(alpha))
        loss = -np.mean(np.log(np.clip(probs[win_mask], 1e-12, 1.0)))
        if loss < best_loss:
            best_loss = loss
            best_alpha = float(alpha)
    return best_alpha


def train_lgb(X_train, y_train, X_val=None, y_val=None, n_estimators: int = 300):
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_alpha": 1.5,
        "reg_lambda": 3.0,
        "random_state": 42,
        "n_estimators": n_estimators,
        "verbose": -1,
    }
    model = lgb.LGBMClassifier(**params)
    if X_val is not None and y_val is not None:
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
    else:
        model.fit(X_train, y_train)
    return model


def evaluate_area(val_df: pd.DataFrame, area_label: str, alpha: float) -> None:
    df = val_df.copy()
    df["win_prob"] = softmax_race_probs(df["race_id"], df["raw_win_logit"].to_numpy(), alpha)
    df["ev"] = df["win_prob"] * df["win_odds"]
    df["pred_rank"] = df.groupby("race_id")["win_prob"].rank(ascending=False, method="first")

    auc_win = roc_auc_score(df["is_win"], df["win_prob"])
    auc_top3 = roc_auc_score(df["is_top3"], df["raw_top3_prob"])

    top1 = df[df["pred_rank"] == 1]
    top1_win_rate = top1["is_win"].mean() * 100
    top1_top3_rate = top1["is_top3"].mean() * 100
    top1_roi = (top1["is_win"] * top1["win_odds"]).sum() / len(top1) * 100

    print(f"\n================ [{area_label}] 2026年バックテスト結果 ({df['race_id'].nunique()}R / alpha={alpha:.2f}) ================")
    print(f"ROC-AUC : 1着={auc_win:.4f} / 3着内={auc_top3:.4f}")
    print(f"AI本命(1位): 勝率={top1_win_rate:.1f}% / 複勝率={top1_top3_rate:.1f}% / 単勝回収率={top1_roi:.1f}%")

    # 良馬場 vs 道悪の精度比較
    for cond_name, mask in [("良馬場", df["is_wet"] == 0), ("道悪(稍〜不)", df["is_wet"] == 1)]:
        sub = df[mask]
        if len(sub) == 0:
            continue
        sub_t1 = sub[sub["pred_rank"] == 1]
        sub_auc = roc_auc_score(sub["is_win"], sub["win_prob"])
        sub_roi = (sub_t1["is_win"] * sub_t1["win_odds"]).sum() / len(sub_t1) * 100
        print(f"  └ {cond_name:<10s}: {sub['race_id'].nunique():4d}R | AUC={sub_auc:.4f} | 本命勝率={sub_t1['is_win'].mean()*100:4.1f}% | 本命回収={sub_roi:5.1f}%")

    print("\n--- 単勝EV帯別シミュレーション（均等買い） ---")
    for label, cond in [
        ("AI上位4頭 & EV>=1.0", (df["pred_rank"] <= 4) & (df["ev"] >= 1.0)),
        ("AI上位4頭 & EV>=1.2", (df["pred_rank"] <= 4) & (df["ev"] >= 1.2)),
        ("中穴(5〜30倍 & AI上位5 & EV>=1.1)", (df["win_odds"].between(5.0, 30.0)) & (df["pred_rank"] <= 5) & (df["ev"] >= 1.1)),
        ("中穴(5〜30倍 & AI上位5 & EV>=1.2)", (df["win_odds"].between(5.0, 30.0)) & (df["pred_rank"] <= 5) & (df["ev"] >= 1.2)),
    ]:
        sub = df[cond & df["win_odds"].notna()]
        if len(sub) == 0:
            continue
        hit = sub["is_win"].mean() * 100
        roi = (sub["is_win"] * sub["win_odds"]).sum() / len(sub) * 100
        print(f"  {label:<32s}: {len(sub):5d}頭 | 勝率 {hit:5.1f}% | 回収率 {roi:6.1f}%")


def run_area_pipeline(full_df: pd.DataFrame, area_key: str, area_label: str) -> None:
    area_df = full_df[full_df["area"] == area_key].copy()
    if area_df.empty:
        print(f"[{area_label}] データが空だよ！")
        return

    print(f"\n[{area_label}] 特徴量を作成中... ({area_df['race_id'].nunique()}レース / {len(area_df)}頭)")
    feat_df = build_area_features(area_df)

    # 完全ゼロリーク検証
    fit_df = feat_df[feat_df["date"] < "2025-09-01"].copy()
    calib_df = feat_df[(feat_df["date"] >= "2025-09-01") & (feat_df["date"] < "2026-01-01")].copy()
    val_df = feat_df[feat_df["date"] >= "2026-01-01"].copy()

    win_val_model = train_lgb(fit_df[FEATURE_COLS], fit_df["is_win"], calib_df[FEATURE_COLS], calib_df["is_win"], n_estimators=1000)
    top3_val_model = train_lgb(fit_df[FEATURE_COLS], fit_df["is_top3"], calib_df[FEATURE_COLS], calib_df["is_top3"], n_estimators=1000)

    calib_logits = win_val_model.predict(calib_df[FEATURE_COLS], raw_score=True)
    val_alpha = fit_temperature_alpha(calib_df["race_id"], calib_logits, calib_df["is_win"].to_numpy())

    val_df["raw_win_logit"] = win_val_model.predict(val_df[FEATURE_COLS], raw_score=True)
    val_df["raw_top3_prob"] = top3_val_model.predict_proba(val_df[FEATURE_COLS])[:, 1]
    evaluate_area(val_df, area_label, val_alpha)

    # 本番用モデル：全データで最終学習
    p_fit = feat_df[feat_df["date"] < "2026-09-01"]
    p_cal = feat_df[feat_df["date"] >= "2026-09-01"]
    p_win_tmp = train_lgb(p_fit[FEATURE_COLS], p_fit["is_win"], p_cal[FEATURE_COLS], p_cal["is_win"], n_estimators=1000)
    p_top3_tmp = train_lgb(p_fit[FEATURE_COLS], p_fit["is_top3"], p_cal[FEATURE_COLS], p_cal["is_top3"], n_estimators=1000)

    prod_alpha = fit_temperature_alpha(
        p_cal["race_id"],
        p_win_tmp.predict(p_cal[FEATURE_COLS], raw_score=True),
        p_cal["is_win"].to_numpy(),
    )
    best_win_iter = max(120, int(p_win_tmp.best_iteration_ or 250))
    best_top3_iter = max(120, int(p_top3_tmp.best_iteration_ or 250))

    prod_win_model = train_lgb(feat_df[FEATURE_COLS], feat_df["is_win"], n_estimators=best_win_iter)
    prod_top3_model = train_lgb(feat_df[FEATURE_COLS], feat_df["is_top3"], n_estimators=best_top3_iter)

    out_path = f"{area_key}_model.pkl"
    payload = {
        "area": area_key,
        "area_label": area_label,
        "features": FEATURE_COLS,
        "win_model": prod_win_model,
        "top3_model": prod_top3_model,
        "win_alpha": prod_alpha,
        "trained_races": int(feat_df["race_id"].nunique()),
        "last_date": str(feat_df["date"].max().date()),
    }
    with open(out_path, "wb") as f:
        pickle.dump(payload, f)
    print(f"\n✅ 本番モデル更新完了: {out_path}（学習レース数: {payload['trained_races']}R / alpha={prod_alpha:.2f} / 最新日: {payload['last_date']}）")


def main():
    df = load_and_clean()
    run_area_pipeline(df, "hyogo", "兵庫(園田・姫路)")
    run_area_pipeline(df, "iwate", "岩手(水沢・盛岡)")


if __name__ == "__main__":
    main()