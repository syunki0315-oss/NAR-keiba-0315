import argparse
import os
import re
import time
from datetime import date, datetime, timedelta

import pandas as pd
import requests
from bs4 import BeautifulSoup

# 対象場コード: 兵庫(園田・姫路) / 岩手(水沢・盛岡)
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

COLUMNS = [
    "race_id", "date", "place_code", "place_name", "area", "race_num",
    "race_name", "course_type", "distance", "turn", "weather", "track_cond",
    "race_info_raw", "head_count",
    "rank", "waku", "umaban", "horse_name", "horse_id", "sex_age", "kinryo",
    "jockey_name", "jockey_id", "time", "margin", "popularity", "win_odds",
    "last_3f", "passing", "trainer_name", "trainer_id", "horse_weight", "weight_diff",
]


def fetch_soup(session: requests.Session, url: str, retries: int = 3) -> BeautifulSoup | None:
    for attempt in range(retries):
        try:
            r = session.get(url, headers=HEADERS, timeout=15)
            if r.status_code == 200:
                return BeautifulSoup(r.content, "lxml")
            if r.status_code in (404, 410):
                return None
        except requests.RequestException:
            pass
        time.sleep(1.5 * (attempt + 1))
    return None


def get_dates_for_year(session: requests.Session, year: int) -> list[str]:
    """カレンダーから開催日を取得（取れなければ全日付にフォールバック）"""
    today_str = datetime.now().strftime("%Y%m%d")
    found_dates = set()

    for month in range(1, 13):
        url = f"https://nar.netkeiba.com/top/calendar.html?year={year}&month={month}"
        soup = fetch_soup(session, url)
        if soup:
            for a in soup.select("a[href*='kaisai_date=']"):
                m = re.search(r"kaisai_date=(\d{8})", a.get("href", ""))
                if m and m.group(1).startswith(str(year)) and m.group(1) <= today_str:
                    found_dates.add(m.group(1))
        time.sleep(0.3)

    if found_dates:
        return sorted(found_dates)

    # フォールバック：対象年の全日付
    d = date(year, 1, 1)
    end_d = min(date(year, 12, 31), date.today())
    dates = []
    while d <= end_d:
        dates.append(d.strftime("%Y%m%d"))
        d += timedelta(days=1)
    return dates


def get_target_race_ids(session: requests.Session, yyyymmdd: str) -> list[str]:
    """指定日の対象4場（園田・姫路・水沢・盛岡）のrace_id一覧を取得"""
    url = f"https://nar.netkeiba.com/top/race_list_sub.html?kaisai_date={yyyymmdd}"
    try:
        r = session.get(url, headers=HEADERS, timeout=15)
        if r.status_code != 200:
            return []
        raw_ids = re.findall(r"race_id=(\d{12})", r.text)
    except requests.RequestException:
        return []

    seen = set()
    target_ids = []
    for rid in raw_ids:
        if rid[4:6] in PLACE_MAP and rid not in seen:
            seen.add(rid)
            target_ids.append(rid)
    return sorted(target_ids)


def parse_race_result(session: requests.Session, race_id: str, yyyymmdd: str) -> list[dict]:
    """1レースの結果HTMLを解析して馬ごとの辞書リストを返す"""
    url = f"https://nar.netkeiba.com/race/result.html?race_id={race_id}"
    soup = fetch_soup(session, url)
    if soup is None:
        return []

    table = soup.select_one("table#All_Result_Table") or soup.select_one("table.RaceTable01")
    if table is None:
        return []

    # ヘッダー名から列インデックスを動的マッピング
    header_map = {}
    header_cells = table.select("thead th") or (table.select("tr")[0].select("th") if table.select("tr") else [])
    for idx, th in enumerate(header_cells):
        label = re.sub(r"\s+", "", th.get_text(strip=True))
        header_map[label] = idx

    def col_idx(candidates: list[str], default: int) -> int:
        for c in candidates:
            for k, v in header_map.items():
                if c in k:
                    return v
        return default

    i_rank = col_idx(["着順"], 0)
    i_waku = col_idx(["枠"], 1)
    i_uma = col_idx(["馬番"], 2)
    i_name = col_idx(["馬名"], 3)
    i_sex = col_idx(["性齢"], 4)
    i_kin = col_idx(["斤量"], 5)
    i_jock = col_idx(["騎手"], 6)
    i_time = col_idx(["タイム"], 7)
    i_marg = col_idx(["着差"], 8)
    i_pop = col_idx(["人気"], 9)
    i_odds = col_idx(["単勝", "オッズ"], 10)
    i_l3f = col_idx(["後3F", "上り"], 11)
    i_pass = col_idx(["通過", "コーナー"], 12)
    i_train = col_idx(["厩舎", "調教師"], 13)
    i_weight = col_idx(["馬体重"], 14)

    # レース基本情報
    place_code = race_id[4:6]
    place_name, area = PLACE_MAP[place_code]
    race_num = int(race_id[10:12])
    race_name_el = soup.select_one(".RaceName")
    race_name = race_name_el.get_text(strip=True) if race_name_el else ""

    d1_el = soup.select_one(".RaceData01")
    d1 = re.sub(r"\s+", " ", d1_el.get_text(" ", strip=True)) if d1_el else ""
    d2_el = soup.select_one(".RaceData02")
    d2 = re.sub(r"\s+", " ", d2_el.get_text(" ", strip=True)) if d2_el else ""

    m_cd = re.search(r"([ダ芝])(\d+)m", d1)
    course_type = m_cd.group(1) if m_cd else ""
    distance = int(m_cd.group(2)) if m_cd else None
    m_turn = re.search(r"\((右|左|直)", d1)
    turn = m_turn.group(1) if m_turn else ""
    m_weather = re.search(r"天候:([^\s/]+)", d1)
    weather = m_weather.group(1) if m_weather else ""
    m_cond = re.search(r"馬場:([^\s/]+)", d1)
    track_cond = m_cond.group(1) if m_cond else ""

    rows_tr = table.select("tr.HorseList")
    if not rows_tr:
        rows_tr = [tr for tr in table.select("tbody tr") if tr.select("td")]

    head_count = len(rows_tr)
    if head_count == 0:
        return []

    records = []
    for tr in rows_tr:
        tds = tr.select("td")
        if len(tds) < 11:
            continue

        def get_txt(idx: int) -> str:
            return tds[idx].get_text(strip=True) if idx < len(tds) else ""

        def get_link_id(idx: int, pattern: str) -> str:
            if idx >= len(tds):
                return ""
            a = tds[idx].select_one("a[href]")
            if not a:
                return ""
            m = re.search(pattern, a.get("href", ""))
            return m.group(1) if m else ""

        w_raw = get_txt(i_weight)
        m_w = re.match(r"(\d+)\(([+-]?\d+)\)", w_raw)
        horse_weight = int(m_w.group(1)) if m_w else None
        weight_diff = int(m_w.group(2)) if m_w else None

        records.append({
            "race_id": race_id,
            "date": f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:8]}",
            "place_code": place_code,
            "place_name": place_name,
            "area": area,
            "race_num": race_num,
            "race_name": race_name,
            "course_type": course_type,
            "distance": distance,
            "turn": turn,
            "weather": weather,
            "track_cond": track_cond,
            "race_info_raw": d2,
            "head_count": head_count,
            "rank": get_txt(i_rank),
            "waku": get_txt(i_waku),
            "umaban": get_txt(i_uma),
            "horse_name": get_txt(i_name),
            "horse_id": get_link_id(i_name, r"/horse/(\w+)"),
            "sex_age": get_txt(i_sex),
            "kinryo": get_txt(i_kin),
            "jockey_name": get_txt(i_jock),
            "jockey_id": get_link_id(i_jock, r"/jockey/(?:result/recent/)?(\w+)"),
            "time": get_txt(i_time),
            "margin": get_txt(i_marg),
            "popularity": get_txt(i_pop),
            "win_odds": get_txt(i_odds),
            "last_3f": get_txt(i_l3f),
            "passing": get_txt(i_pass),
            "trainer_name": get_txt(i_train),
            "trainer_id": get_link_id(i_train, r"/trainer/(?:result/recent/)?(\w+)"),
            "horse_weight": horse_weight,
            "weight_diff": weight_diff,
        })

    return records


def save_buffer(out_path: str, buffer: list[dict]) -> None:
    if not buffer:
        return
    df = pd.DataFrame(buffer, columns=COLUMNS)
    file_exists = os.path.exists(out_path)
    df.to_csv(out_path, mode="a", header=not file_exists, index=False, encoding="utf-8-sig")


def run_test(session: requests.Session) -> None:
    """直近の開催日から兵庫・岩手それぞれ1レースだけ取得して動作確認"""
    print("テスト取得スタート（直近の兵庫・岩手から1レースずつ探すよ）...")
    found_areas = set()
    d = date.today() - timedelta(days=1)

    for _ in range(30):
        ymd = d.strftime("%Y%m%d")
        rids = get_target_race_ids(session, ymd)
        for rid in rids:
            area = PLACE_MAP[rid[4:6]][1]
            if area in found_areas:
                continue
            rows = parse_race_result(session, rid, ymd)
            if rows:
                df = pd.DataFrame(rows, columns=COLUMNS)
                print(f"\n=== 取得成功: {rows[0]['place_name']} {rows[0]['date']} {rows[0]['race_num']}R ({rid}) ===")
                print(f"コース: {rows[0]['course_type']}{rows[0]['distance']}m({rows[0]['turn']}) 馬場:{rows[0]['track_cond']} 頭数:{rows[0]['head_count']}")
                print(df[["rank", "umaban", "horse_name", "jockey_name", "win_odds", "popularity", "last_3f", "passing", "horse_weight"]].head(5).to_string(index=False))
                found_areas.add(area)
                if len(found_areas) == 2:
                    print("\n兵庫・岩手の両方とも完璧に取れたよ！本番取得に進んでOK！")
                    return
            time.sleep(0.5)
        d -= timedelta(days=1)
        time.sleep(0.3)

    if not found_areas:
        print("レースが取得できなかったよ。HTML構造が変わっている可能性があるから出力を教えて！")


def scrape_year(session: requests.Session, year: int) -> None:
    out_path = f"nar_data_{year}.csv"
    done_ids = set()
    if os.path.exists(out_path):
        try:
            existing = pd.read_csv(out_path, usecols=["race_id"], dtype={"race_id": str})
            done_ids = set(existing["race_id"].unique())
            print(f"[{year}] 既存データ検出: {len(done_ids)}レース取得済み（続きから再開するよ）")
        except Exception:
            pass

    dates = get_dates_for_year(session, year)
    print(f"[{year}] チェック対象日数: {len(dates)}日")

    buffer = []
    saved_races = 0

    for idx, ymd in enumerate(dates, 1):
        rids = get_target_race_ids(session, ymd)
        if not rids:
            time.sleep(0.25)
            continue

        new_rids = [r for r in rids if r not in done_ids]
        for rid in new_rids:
            rows = parse_race_result(session, rid, ymd)
            if rows:
                buffer.extend(rows)
                done_ids.add(rid)
                saved_races += 1

                if saved_races % 20 == 0:
                    save_buffer(out_path, buffer)
                    buffer.clear()
                    print(f"[{year}] {ymd} ({idx}/{len(dates)}日) 累計新規保存: {saved_races}R")
            time.sleep(0.6)

        time.sleep(0.2)

    if buffer:
        save_buffer(out_path, buffer)
        buffer.clear()

    print(f"[{year}] 完了！保存先: {out_path}（合計 {len(done_ids)}レース）")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="直近1レースずつテスト取得")
    parser.add_argument("--years", nargs="+", type=int, default=[2026, 2025, 2024], help="取得する年（例: --years 2026 2025 2024）")
    args = parser.parse_args()

    with requests.Session() as session:
        if args.test:
            run_test(session)
        else:
            for y in args.years:
                scrape_year(session, y)


if __name__ == "__main__":
    main()