import datetime
import glob
import os
import pickle
import re
from itertools import combinations

import numpy as np
import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup

from train_nar import (
    FEATURE_COLS,
    build_area_features,
    softmax_race_probs,
)

st.set_page_config(page_title="地方競馬AI（兵庫・岩手）", page_icon="🐎", layout="wide")

PLACE_MAP = {
    "50": ("園田", "hyogo"),
    "51": ("姫路", "hyogo"),
    "36": ("水沢", "iwate"),
    "35": ("盛岡", "iwate"),
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    )
}


@st.cache_resource
def load_models() -> dict:
    models = {}
    for area in ("hyogo", "iwate"):
        path = f"{area}_model.pkl"
        if os.path.exists(path):
            with open(path, "rb") as f:
                models[area] = pickle.load(f)
    return models


@st.cache_data(show_spinner=False)
def load_history_df() -> pd.DataFrame:
    files = sorted(glob.glob("nar_data_*.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat(
        [
            pd.read_csv(
                f,
                dtype={
                    "race_id": str,
                    "place_code": str,
                    "horse_id": str,
                    "jockey_id": str,
                    "trainer_id": str,
                },
            )
            for f in files
        ],
        ignore_index=True,
    )
    df = df.drop_duplicates(subset=["race_id", "umaban"]).copy()
    for col in [
        "rank", "waku", "umaban", "kinryo", "popularity", "win_odds",
        "last_3f", "distance", "head_count", "horse_weight", "weight_diff",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["rank"].notna() & (df["rank"] >= 1)].copy()
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(ttl=300, show_spinner=False)
def fetch_day_races(yyyymmdd: str) -> list[dict]:
    """指定日の対象4場（園田・姫路・水沢・盛岡）のレース一覧を取得"""
    url = f"https://nar.netkeiba.com/top/race_list_sub.html?kaisai_date={yyyymmdd}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=12)
        if r.status_code != 200:
            return []
        soup = BeautifulSoup(r.content, "lxml")
    except requests.RequestException:
        return []

    races = []
    seen = set()
    for a in soup.select("a[href*='race_id=']"):
        href = a.get("href", "")
        m = re.search(r"race_id=(\d{12})", href)
        if not m:
            continue
        rid = m.group(1)
        pcode = rid[4:6]
        if pcode not in PLACE_MAP or rid in seen:
            continue
        seen.add(rid)
        pname, area = PLACE_MAP[pcode]
        rnum = int(rid[10:12])
        title = re.sub(r"\s+", " ", a.get_text(" ", strip=True))
        # タイトルが長すぎたり空だった場合の整形
        title = re.sub(r"^\d+R\s*", "", title)[:25]
        label = f"{pname} {rnum}R {title} ({rid})"
        races.append({
            "race_id": rid,
            "place_code": pcode,
            "place_name": pname,
            "area": area,
            "race_num": rnum,
            "label": label,
        })
    races.sort(key=lambda x: (x["place_code"], x["race_num"]))
    return races


def fetch_nar_win_odds(race_id: str) -> dict[int, float]:
    """地方競馬の単勝オッズをオッズページ(type=b1)から直接取得（発売前は空を返す）"""
    result: dict[int, float] = {}

    # 1. 地方専用の単勝・複勝オッズページ（HTML直書き）から取得
    url = f"https://nar.netkeiba.com/odds/index.html?type=b1&race_id={race_id}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=12)
        if r.status_code == 200:
            soup = BeautifulSoup(r.content, "lxml")
            block = soup.select_one("#odds_tan_block") or soup

            # パターンA: span[id^="odds-1_"] から取得
            for sp in block.select("span[id^='odds-1_']"):
                m = re.search(r"odds-1_(\d+)", sp.get("id", ""))
                if not m:
                    continue
                umaban = int(m.group(1))
                txt = sp.get_text(strip=True).replace(",", "")
                try:
                    val = float(txt)
                    if val >= 1.0:
                        result[umaban] = val
                except ValueError:
                    pass

            # パターンB: テーブルの各行から馬番と単勝オッズを抽出
            if not result:
                for tr in block.select("tr"):
                    tds = [td.get_text(strip=True) for td in tr.select("td")]
                    if len(tds) < 4:
                        continue
                    uma_candidates = [int(x) for x in tds[:3] if x.isdigit() and 1 <= int(x) <= 18]
                    odds_candidates = [
                        float(x.replace(",", ""))
                        for x in tds[2:]
                        if re.match(r"^\d{1,4}(?:,\d{3})*\.\d$", x)
                    ]
                    if uma_candidates and odds_candidates:
                        umaban = uma_candidates[-1]
                        val = odds_candidates[0]
                        if val >= 1.0:
                            result[umaban] = val
    except Exception:
        pass

    # 2. 確定済みの過去レースでオッズページが空なら結果ページから補完
    if not result:
        res_url = f"https://nar.netkeiba.com/race/result.html?race_id={race_id}"
        try:
            r = requests.get(res_url, headers=HEADERS, timeout=12)
            if r.status_code == 200:
                soup = BeautifulSoup(r.content, "lxml")
                for tr in soup.select("tr.HorseList"):
                    uma_el = tr.select_one("td.Num.Txt_C, td[class*='Umaban']")
                    uma_txt = uma_el.get_text(strip=True) if uma_el else ""
                    if not uma_txt.isdigit():
                        continue

                    # 人気セルの誤取得を防ぐため、Txt_R優先 ＋ 小数点付き(例: 12.3)のみ採用
                    odds_txt = ""
                    el = tr.select_one("td.Odds.Txt_R span") or tr.select_one("td.Odds.Txt_R")
                    if el:
                        cand = el.get_text(strip=True).replace(",", "")
                        if re.match(r"^\d+\.\d+$", cand):
                            odds_txt = cand

                    if not odds_txt:
                        for td in tr.select("td.Odds"):
                            cls = " ".join(td.get("class", []))
                            if "People" in cls or "Popular" in cls:
                                continue
                            cand = td.get_text(strip=True).replace(",", "")
                            if re.match(r"^\d+\.\d+$", cand):
                                odds_txt = cand
                                break

                    if odds_txt:
                        val = float(odds_txt)
                        if val >= 1.0:
                            result[int(uma_txt)] = val
        except Exception:
            pass

    return result


def scrape_shutuba(race_id: str, race_date_str: str) -> tuple[dict, pd.DataFrame]:
    """nar.netkeiba.comの出馬表からレース情報と出走馬DataFrameを取得"""
    url = f"https://nar.netkeiba.com/race/shutuba.html?race_id={race_id}"
    r = requests.get(url, headers=HEADERS, timeout=15)
    r.raise_for_status()
    soup = BeautifulSoup(r.content, "lxml")

    pcode = race_id[4:6]
    if pcode not in PLACE_MAP:
        raise ValueError(f"対象外の競馬場コードだよ（{pcode}）。園田(50)・姫路(51)・水沢(36)・盛岡(35)を選んでね。")
    pname, area = PLACE_MAP[pcode]
    rnum = int(race_id[10:12])

    rname_el = soup.select_one(".RaceName")
    race_name = rname_el.get_text(strip=True) if rname_el else f"{pname}{rnum}R"
    d1_el = soup.select_one(".RaceData01")
    d1 = re.sub(r"\s+", " ", d1_el.get_text(" ", strip=True)) if d1_el else ""
    d2_el = soup.select_one(".RaceData02")
    d2 = re.sub(r"\s+", " ", d2_el.get_text(" ", strip=True)) if d2_el else ""

    m_cd = re.search(r"([ダ芝])(\d+)m", d1)
    course_type = m_cd.group(1) if m_cd else "ダ"
    distance = int(m_cd.group(2)) if m_cd else 1400
    m_turn = re.search(r"\((右|左|直)", d1)
    turn = m_turn.group(1) if m_turn else ("左" if pcode == "35" else "右")
    m_weather = re.search(r"天候:([^\s/]+)", d1)
    weather = m_weather.group(1) if m_weather else ""
    m_cond = re.search(r"馬場:([^\s/]+)", d1)
    track_cond = m_cond.group(1) if m_cond else "良"

    rows_tr = soup.select("tr.HorseList")
    if not rows_tr:
        raise ValueError("出馬表の馬一覧が取得できなかったよ（まだ未確定かURLが違うかも）。")

    api_odds = fetch_nar_win_odds(race_id)

    records = []
    for tr in rows_tr:
        # 取消・除外馬をスキップ
        classes = " ".join(tr.get("class", []))
        if "Cancel" in classes:
            continue

        def txt_by_sel(selectors: list[str]) -> str:
            for sel in selectors:
                el = tr.select_one(sel)
                if el:
                    return el.get_text(strip=True)
            return ""

        def link_id_by_sel(selectors: list[str], pattern: str) -> str:
            for sel in selectors:
                a = tr.select_one(sel)
                if a and a.get("href"):
                    m = re.search(pattern, a["href"])
                    if m:
                        return m.group(1)
            return ""

        umaban_str = txt_by_sel(["td.Umaban", "td[class*='Umaban']"])
        if not umaban_str.isdigit():
            continue
        umaban = int(umaban_str)

        waku_str = txt_by_sel(["td.Waku", "td[class*='Waku']"])
        waku = int(waku_str) if waku_str.isdigit() else np.nan

        horse_name = txt_by_sel(["span.HorseName a", "td.HorseInfo a", "td.HorseInfo"])
        horse_id = link_id_by_sel(["span.HorseName a", "td.HorseInfo a"], r"/horse/(\w+)")
        sex_age = txt_by_sel(["td.Barei"])

        # 斤量
        tds = tr.select("td")
        kinryo = np.nan
        for td in tds:
            t = td.get_text(strip=True)
            if re.match(r"^\d{2}(?:\.\d)?$", t):
                val = float(t)
                if 45.0 <= val <= 65.0:
                    kinryo = val
                    break

        jockey_name = txt_by_sel(["td.Jockey a", "td.Jockey"])
        jockey_id = link_id_by_sel(["td.Jockey a"], r"/jockey/(?:result/recent/)?(\w+)")
        trainer_name = txt_by_sel(["td.Trainer a", "td.Trainer"])
        trainer_id = link_id_by_sel(["td.Trainer a"], r"/trainer/(?:result/recent/)?(\w+)")

        w_raw = txt_by_sel(["td.Weight"])
        m_w = re.match(r"(\d+)\(([+-]?\d+)\)", w_raw)
        horse_weight = float(m_w.group(1)) if m_w else np.nan
        weight_diff = float(m_w.group(2)) if m_w else np.nan

        # オッズ（API優先 -> HTMLのspan）
        win_odds = api_odds.get(umaban, np.nan)
        if np.isnan(win_odds):
            o_txt = txt_by_sel([f"span#odds-1_{umaban:02d}"]).replace(",", "")
            try:
                v = float(o_txt)
                if v >= 1.0:
                    win_odds = v
            except ValueError:
                pass

        records.append({
            "race_id": race_id,
            "date": pd.to_datetime(race_date_str),
            "place_code": pcode,
            "place_name": pname,
            "area": area,
            "race_num": rnum,
            "race_name": race_name,
            "course_type": course_type,
            "distance": distance,
            "turn": turn,
            "weather": weather,
            "track_cond": track_cond,
            "race_info_raw": d2,
            "head_count": 0,
            "rank": np.nan,
            "waku": waku,
            "umaban": umaban,
            "horse_name": horse_name,
            "horse_id": horse_id,
            "sex_age": sex_age,
            "kinryo": kinryo,
            "jockey_name": jockey_name,
            "jockey_id": jockey_id,
            "time": np.nan,
            "margin": np.nan,
            "popularity": np.nan,
            "win_odds": win_odds,
            "last_3f": np.nan,
            "passing": np.nan,
            "trainer_name": trainer_name,
            "trainer_id": trainer_id,
            "horse_weight": horse_weight,
            "weight_diff": weight_diff,
        })

    if not records:
        raise ValueError("出走馬のデータが1頭も取れなかったよ。")

    for rec in records:
        rec["head_count"] = len(records)

    meta = {
        "race_id": race_id,
        "date": race_date_str,
        "place_code": pcode,
        "place_name": pname,
        "area": area,
        "race_num": rnum,
        "race_name": race_name,
        "course_type": course_type,
        "distance": distance,
        "turn": turn,
        "track_cond": track_cond,
        "head_count": len(records),
    }
    return meta, pd.DataFrame(records)


def predict_race(meta: dict, shutuba_df: pd.DataFrame, history_df: pd.DataFrame, model_pkg: dict) -> pd.DataFrame:
    """過去CSVの末尾に今回の出馬表を結合し、学習時と完全同一の特徴量で推論"""
    area = meta["area"]
    race_id = meta["race_id"]
    target_date = pd.to_datetime(meta["date"])

    # 同レースIDおよび当日より未来のデータを除外（過去レースの検証でもリークなし）
    hist = history_df[
        (history_df["area"] == area)
        & (history_df["race_id"] != race_id)
        & (history_df["date"] <= target_date)
    ].copy()

    combined = pd.concat([hist, shutuba_df], ignore_index=True)
    feat_all = build_area_features(combined)
    cur = feat_all[feat_all["race_id"] == race_id].sort_values("umaban").reset_index(drop=True)

    X = cur[model_pkg["features"]]
    raw_logits = model_pkg["win_model"].predict(X, raw_score=True)
    alpha = float(model_pkg.get("win_alpha", 1.0))
    win_prob = softmax_race_probs(cur["race_id"], raw_logits, alpha)
    top3_prob = model_pkg["top3_model"].predict_proba(X)[:, 1]

    out = pd.DataFrame({
        "枠": cur["waku"].astype("Int64"),
        "馬番": cur["umaban"].astype(int),
        "馬名": cur["horse_name"],
        "騎手": cur["jockey_name"],
        "斤量": cur["kinryo"],
        "単勝": cur["win_odds"],
        "AI勝率": win_prob,
        "AI複勝率": top3_prob,
        "過去走数": cur["horse_past_runs"].astype(int),
        "近3走4角": cur["avg3_c4_ratio"],
        "前走着順": cur["prev1_rank"],
    })
    return out


def run_monte_carlo(umaban: np.ndarray, probs: np.ndarray, n_sim: int = 1000, seed: int = 42) -> dict:
    """Plackett-Luceモデルによる1000回レースシミュレーション"""
    rng = np.random.default_rng(seed)
    p = np.clip(probs, 1e-6, None)
    p = p / p.sum()
    n_horses = len(umaban)
    k = min(3, n_horses)

    win_cnt = {int(u): 0 for u in umaban}
    top3_cnt = {int(u): 0 for u in umaban}
    umaren_cnt = {}
    wide_cnt = {}
    sanrenpuku_cnt = {}

    for _ in range(n_sim):
        order = rng.choice(umaban, size=k, replace=False, p=p)
        win_cnt[int(order[0])] += 1
        for u in order:
            top3_cnt[int(u)] += 1
        if k >= 2:
            pair12 = tuple(sorted((int(order[0]), int(order[1]))))
            umaren_cnt[pair12] = umaren_cnt.get(pair12, 0) + 1
            for a, b in combinations(sorted(int(x) for x in order), 2):
                wide_cnt[(a, b)] = wide_cnt.get((a, b), 0) + 1
        if k == 3:
            tri = tuple(sorted(int(x) for x in order))
            sanrenpuku_cnt[tri] = sanrenpuku_cnt.get(tri, 0) + 1

    def top_list(cnt_dict: dict, top_n: int = 5) -> list[tuple]:
        items = sorted(cnt_dict.items(), key=lambda x: x[1], reverse=True)[:top_n]
        return [(k, v / n_sim * 100.0) for k, v in items]

    return {
        "sim_win": {u: c / n_sim * 100.0 for u, c in win_cnt.items()},
        "sim_top3": {u: c / n_sim * 100.0 for u, c in top3_cnt.items()},
        "umaren": top_list(umaren_cnt, 5),
        "wide": top_list(wide_cnt, 5),
        "sanrenpuku": top_list(sanrenpuku_cnt, 5),
    }


def main():
    st.title("🐎 地方競馬AI予想（兵庫・岩手 専用モデル）")

    models = load_models()
    history_df = load_history_df()

    if not models or history_df.empty:
        st.error("モデル（hyogo_model.pkl / iwate_model.pkl）または nar_data_*.csv が見つからないよ！")
        return

    with st.sidebar:
        st.header("📅 レース選択")
        st.caption(
            "モデル最新データ:\n"
            + "\n".join(
                f"- {m['area_label']}: {m['trained_races']}R (~{m['last_date']})"
                for m in models.values()
            )
        )

        sel_date = st.date_input("開催日", value=datetime.date.today())
        ymd = sel_date.strftime("%Y%m%d")
        races = fetch_day_races(ymd)

        chosen_rid = ""
        if races:
            label_to_rid = {r["label"]: r["race_id"] for r in races}
            sel_label = st.selectbox("対象レース（園田・姫路・水沢・盛岡）", list(label_to_rid.keys()))
            chosen_rid = label_to_rid[sel_label]
        else:
            st.info(f"{sel_date} は兵庫・岩手の開催が見つからないよ（別日を選ぶか、下のrace_id直接入力を使ってね）")

        st.divider()
        manual_rid = st.text_input("または race_id を直接入力（12桁）", placeholder="例: 202650123011")
        target_rid = manual_rid.strip() if manual_rid.strip() else chosen_rid

        if st.button("🚀 AI予想を実行する", type="primary", use_container_width=True):
            if not re.match(r"^\d{12}$", target_rid):
                st.warning("12桁の race_id を選んでね！")
            else:
                with st.spinner("出馬表を取得してAI推論中..."):
                    try:
                        meta, shutuba_df = scrape_shutuba(target_rid, sel_date.strftime("%Y-%m-%d"))
                        area = meta["area"]
                        pred_df = predict_race(meta, shutuba_df, history_df, models[area])
                        st.session_state["nar_race_info"] = {"meta": meta, "df": pred_df}
                        st.session_state.pop(f"odds_editor_{target_rid}", None)
                    except Exception as e:
                        st.error(f"取得・推論エラー: {e}")

    race_info = st.session_state.get("nar_race_info")
    if not race_info:
        st.info("左のサイドバーから開催日とレースを選んで「🚀 AI予想を実行する」を押してね！")
        return

    meta = race_info["meta"]
    df = race_info["df"].copy()

    # 順位・EV・アラート計算
    df["AI順位"] = df["AI勝率"].rank(ascending=False, method="first").astype(int)
    df["単勝EV"] = df["AI勝率"] * df["単勝"]

    def make_alert(row) -> str:
        ev = row["単勝EV"]
        odds = row["単勝"]
        rk = row["AI順位"]
        if pd.isna(ev) or pd.isna(odds):
            return ""
        if rk <= 4 and ev >= 1.2:
            return "🔥激アツ(上位4×EV1.2+)"
        if rk <= 4 and ev >= 1.0:
            return "⭐狙い目(上位4×EV1.0+)"
        if 5.0 <= odds <= 30.0 and rk <= 5 and ev >= 1.1:
            return "🎯中穴アラート"
        return ""

    df["アラート"] = df.apply(make_alert, axis=1)

    # 1000回シミュレーション
    sim = run_monte_carlo(df["馬番"].to_numpy(), df["AI勝率"].to_numpy(), n_sim=1000)
    df["シミュ複勝%"] = df["馬番"].map(sim["sim_top3"])

    # ヘッダー表示
    area_badge = "兵庫専用モデル" if meta["area"] == "hyogo" else "岩手専用モデル"
    st.subheader(
        f"{meta['place_name']} {meta['race_num']}R {meta['race_name']} "
        f"（{meta['course_type']}{meta['distance']}m・{meta['turn']} / 馬場:{meta['track_cond']} / {area_badge}）"
    )

    # サマリーカード
    sorted_df = df.sort_values("AI順位").reset_index(drop=True)
    top1 = sorted_df.iloc[0]
    alerts = sorted_df[sorted_df["アラート"] != ""]

    c1, c2, c3 = st.columns(3)
    c1.metric("AI本命（1位）", f"{int(top1['馬番'])}番 {top1['馬名']}", f"勝率 {top1['AI勝率']*100:.1f}% / 複勝 {top1['AI複勝率']*100:.1f}%")
    c2.metric("狙い目アラート該当", f"{len(alerts)}頭", "兵庫は上位4×EV1.0+が回収83%帯" if meta["area"] == "hyogo" else "岩手はワイド・3連複軸向き")
    missing_odds = int(df["単勝"].isna().sum())
    c3.metric("オッズ取得状況", "取得済み" if missing_odds == 0 else f"未入力 {missing_odds}頭", "下の編集欄から一括貼付OK")

    if len(alerts) > 0:
        st.success(
            " / ".join(
                f"{r['アラート']} **{int(r['馬番'])}番 {r['馬名']}** (単勝{r['単勝']:.1f}倍・EV {r['単勝EV']:.2f})"
                for _, r in alerts.iterrows()
            )
        )

    # メイン予測テーブル
    disp = sorted_df.copy()
    disp["AI勝率%"] = (disp["AI勝率"] * 100).round(1)
    disp["AI複勝%"] = (disp["AI複勝率"] * 100).round(1)
    disp["シミュ複勝%"] = disp["シミュ複勝%"].round(1)
    disp["単勝EV"] = disp["単勝EV"].round(2)
    disp["近3走4角"] = (disp["近3走4角"] * 100).round(0)

    show_cols = [
        "AI順位", "アラート", "枠", "馬番", "馬名", "騎手", "単勝",
        "AI勝率%", "単勝EV", "AI複勝%", "シミュ複勝%", "過去走数", "前走着順", "近3走4角",
    ]
    st.dataframe(disp[show_cols], use_container_width=True, hide_index=True)

    # 1000回シミュレーション買い目
    st.markdown("### 🎲 1000回シミュレーション 買い目TOP5")
    col_w, col_u, col_t = st.columns(3)
    with col_w:
        st.markdown("**ワイド TOP5**")
        for (a, b), pct in sim["wide"]:
            st.write(f"- **{a} - {b}** ： {pct:.1f}%")
    with col_u:
        st.markdown("**馬連 TOP5**")
        for (a, b), pct in sim["umaren"]:
            st.write(f"- **{a} - {b}** ： {pct:.1f}%")
    with col_t:
        st.markdown("**3連複 TOP5**")
        for (a, b, c), pct in sim["sanrenpuku"]:
            st.write(f"- **{a} - {b} - {c}** ： {pct:.1f}%")

    # オッズ一括コピペ・手動修正エリア
    with st.expander("✏️ 単勝オッズを手動入力・最新値に修正する（一括コピペ対応）"):
        bulk_text = st.text_area(
            "単勝オッズを馬番順（1番〜）に一括貼り付け（スペース・改行・カンマ区切りOK）",
            placeholder="例: 2.4 5.8 12.3 3.9 ...",
            height=80,
            key=f"bulk_odds_{meta['race_id']}",
        )
        if st.button("一括オッズを反映して再計算する", use_container_width=True):
            vals = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", bulk_text)]
            if len(vals) == len(race_info["df"]):
                umaban_sorted = sorted(race_info["df"]["馬番"].tolist(), key=lambda x: int(x))
                odds_map = dict(zip(umaban_sorted, vals))
                race_info["df"]["単勝"] = race_info["df"]["馬番"].map(odds_map)
                st.session_state["nar_race_info"] = race_info
                st.session_state.pop(f"odds_editor_{meta['race_id']}", None)
                st.rerun()
            else:
                st.warning(f"頭数({len(race_info['df'])}頭)と入力数({len(vals)}個)が一致していないよ！")

        st.divider()
        edit_base = race_info["df"][["馬番", "馬名", "単勝"]].sort_values("馬番").copy()
        edited = st.data_editor(
            edit_base,
            use_container_width=True,
            hide_index=True,
            disabled=["馬番", "馬名"],
            column_config={"単勝": st.column_config.NumberColumn("単勝オッズ", min_value=1.0, step=0.1, format="%.1f")},
            key=f"odds_editor_{meta['race_id']}",
        )
        if st.button("このオッズでEVとアラートを再計算する", use_container_width=True):
            odds_map = dict(zip(edited["馬番"], edited["単勝"]))
            race_info["df"]["単勝"] = race_info["df"]["馬番"].map(odds_map)
            st.session_state["nar_race_info"] = race_info
            st.rerun()


if __name__ == "__main__":
    main()