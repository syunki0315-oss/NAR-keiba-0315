import argparse
import glob
import os
import subprocess
import time
from datetime import date, datetime, timedelta

import pandas as pd
import requests

import scrape_nar
import train_nar


def get_existing_state() -> tuple[date, dict[int, set[str]]]:
    """既存CSVから『最新日付』と『年ごとの取得済みrace_id集合』を読み込む"""
    done_by_year: dict[int, set[str]] = {}
    max_dt: date | None = None

    for path in sorted(glob.glob("nar_data_*.csv")):
        try:
            df = pd.read_csv(path, usecols=["race_id", "date"], dtype={"race_id": str, "date": str})
        except Exception:
            continue
        if df.empty:
            continue

        for rid in df["race_id"].dropna().unique():
            if len(rid) >= 4 and rid[:4].isdigit():
                y = int(rid[:4])
                done_by_year.setdefault(y, set()).add(rid)

        dt_series = pd.to_datetime(df["date"], errors="coerce").dropna()
        if not dt_series.empty:
            cur_max = dt_series.max().date()
            if max_dt is None or cur_max > max_dt:
                max_dt = cur_max

    if max_dt is None:
        max_dt = date.today() - timedelta(days=7)

    return max_dt, done_by_year


def fetch_incremental_updates(days_back: int | None = None) -> int:
    """未取得の最新レースだけを差分取得して年別CSVに追記する"""
    max_dt, done_by_year = get_existing_state()
    today = date.today()

    if days_back is not None:
        start_dt = today - timedelta(days=days_back)
    else:
        # 取りこぼし防止のため最新日の2日前から今日までチェック
        start_dt = min(max_dt - timedelta(days=2), today)

    print(f"=== 地方競馬データ差分更新 ({start_dt} 〜 {today}) ===")
    total_new_races = 0
    buffers_by_year: dict[int, list[dict]] = {}

    with requests.Session() as session:
        cur_dt = start_dt
        while cur_dt <= today:
            ymd = cur_dt.strftime("%Y%m%d")
            year = cur_dt.year
            done_ids = done_by_year.setdefault(year, set())

            rids = scrape_nar.get_target_race_ids(session, ymd)
            new_rids = [r for r in rids if r not in done_ids]

            if new_rids:
                print(f"[{ymd}] 未取得候補: {len(new_rids)}R")
                for rid in new_rids:
                    rows = scrape_nar.parse_race_result(session, rid, ymd)
                    if rows:
                        buffers_by_year.setdefault(year, []).extend(rows)
                        done_ids.add(rid)
                        total_new_races += 1
                    time.sleep(0.6)

                # 日ごとに保存して途中停止にも強くする
                if buffers_by_year.get(year):
                    out_path = f"nar_data_{year}.csv"
                    scrape_nar.save_buffer(out_path, buffers_by_year[year])
                    buffers_by_year[year].clear()
                    print(f"  -> {out_path} に追記保存完了（累計新規: {total_new_races}R）")

            cur_dt += timedelta(days=1)
            time.sleep(0.2)

    print(f"=== 差分取得終了: 新規追加 {total_new_races}レース ===")
    return total_new_races


def git_auto_push() -> None:
    """GitHubリポジトリ連携済みの場合のみCSVとモデルを自動push"""
    if not os.path.isdir(".git"):
        print("ℹ️ Gitリポジトリ未設定のため自動pushはスキップしたよ（スマホ版公開後に自動で動くようになるよ）")
        return

    try:
        rem = subprocess.run(["git", "remote"], capture_output=True, text=True, check=False)
        if not rem.stdout.strip():
            print("ℹ️ Gitのリモート未設定のためpushをスキップしたよ")
            return

        targets = sorted(glob.glob("nar_data_*.csv")) + ["hyogo_model.pkl", "iwate_model.pkl"]
        targets = [t for t in targets if os.path.exists(t)]
        if not targets:
            return

        subprocess.run(["git", "add"] + targets, check=True)
        diff = subprocess.run(["git", "diff", "--cached", "--quiet"], check=False)
        if diff.returncode == 0:
            print("ℹ️ Gitに差分がないためpushをスキップしたよ")
            return

        msg = f"Auto update NAR data & models ({datetime.now().strftime('%Y-%m-%d %H:%M')})"
        subprocess.run(["git", "commit", "-m", msg], check=True)
        subprocess.run(["git", "push"], check=True)
        print("✅ GitHubへの自動push完了！")
    except subprocess.CalledProcessError as e:
        print(f"⚠️ Git自動pushでエラーが発生したよ: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=None, help="直近N日分を強制チェック（例: --days 7）")
    parser.add_argument("--force-train", action="store_true", help="新規レースが0件でも強制再学習する")
    parser.add_argument("--no-push", action="store_true", help="Git自動pushをスキップする")
    args = parser.parse_args()

    new_races = fetch_incremental_updates(days_back=args.days)

    if new_races > 0 or args.force_train:
        print("\n=== 兵庫・岩手モデルの再学習をスタート ===")
        train_nar.main()
        if not args.no_push:
            git_auto_push()
    else:
        print("\n最新データまで揃っているため、モデルの再学習はスキップしたよ！")


if __name__ == "__main__":
    main()