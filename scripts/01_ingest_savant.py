import calendar
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode

import duckdb
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# Paths & database settings
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DB_PATH = PROJECT_ROOT / "data" / "catcher_eval.duckdb"

# Seasons & regular-season months to pull
SEASONS = [2021, 2022, 2023, 2024, 2025, 2026]
REGULAR_SEASON_MONTHS = [3, 4, 5, 6, 7, 8, 9, 10]

# Sequential downloads with polite pacing prevent Baseball Savant rate-limiting
MAX_WORKERS = 1
POLITE_DELAY_SECONDS = 1.5

CHUNK_SIZE = 1024 * 1024       # 1 MiB
REQUEST_TIMEOUT = (10, 180)    # connect timeout, read timeout
MIN_VALID_BYTES = 1_000

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) catcher-valuation/1.0",
    "Accept": "text/csv,text/plain,*/*",
}

LEADERBOARD_ENDPOINTS = {
    "raw_catcher_framing": [
        (
            f"raw_catcher_framing_{year}.csv",
            "https://baseballsavant.mlb.com/leaderboard/catcher-framing"
            f"?type=catcher&seasonStart={year}&seasonEnd={year}&team=&min=1"
            "&sortColumn=rv_tot&sortDirection=desc&csv=true",
        )
        for year in SEASONS
    ],
    "raw_catcher_blocking": [
        (
            "raw_catcher_blocking.csv",
            "https://baseballsavant.mlb.com/leaderboard/catcher-blocking"
            "?game_type=Regular&n=1&season_end=2026&season_start=2021&team=&type=Cat"
            "&with_team_only=1&sortColumn=blocks_above_avg&sortDirection=desc"
            "&csv=true&split=yes",
        )
    ],
    "raw_catcher_stance": [
        (
            "raw_catcher_stance.csv",
            "https://baseballsavant.mlb.com/leaderboard/catcher-stance"
            "?type=catcher&seasonStart=2021&seasonEnd=2026&team=&min=1"
            "&csv=true&split=yes",
        )
    ],
    "raw_catcher_poptime": [
        (
            f"raw_catcher_poptime_{year}.csv",
            "https://baseballsavant.mlb.com/leaderboard/poptime"
            f"?year={year}&team=&min2b=1&min3b=0&sort=pop_2b_sba"
            "&sortDir=asc&csv=true&split=yes",
        )
        for year in SEASONS
    ],
    "raw_abs_challenges": [
        (
            "raw_abs_challenges_2026.csv",
            "https://baseballsavant.mlb.com/leaderboard/abs-challenges"
            "?challengeType=catcher&level=mlb&gameType=regular&year=2026"
            "&minChal=1&csv=true&split=yes",
        )
    ],
}


def make_session() -> requests.Session:
    """Create a session with connection pooling and conservative retries."""
    session = requests.Session()
    session.headers.update(HEADERS)

    retry = Retry(
        total=3,
        connect=3,
        read=3,
        status=3,
        backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )

    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=MAX_WORKERS,
        pool_maxsize=MAX_WORKERS,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def has_valid_statcast_header(path: Path) -> bool:
    """Check that a file has the expected Statcast pitch CSV columns."""
    try:
        with path.open("rb") as file:
            header = file.readline(8192).decode(
                "utf-8-sig", errors="replace"
            ).strip().lower()
    except OSError:
        return False

    columns = {column.strip().strip('"') for column in header.split(",")}
    return "game_date" in columns and "pitch_type" in columns


def has_csv_header(path: Path) -> bool:
    """Check that a file has a nonempty, plausible CSV header."""
    try:
        with path.open("rb") as file:
            header = file.readline(8192).decode(
                "utf-8-sig", errors="replace"
            ).strip()
    except OSError:
        return False

    return bool(header) and "," in header and not header.lstrip().startswith("<")


def build_statcast_window_url(
    year: int, month: int, start_day: int, end_day: int
) -> str:
    """Build a Baseball Savant Statcast CSV URL for a half-month window."""
    params = {
        "all": "true",
        "hfGT": "R|",
        "hfSea": f"{year}|",
        "player_type": "pitcher",
        "game_date_gt": f"{year}-{month:02d}-{start_day:02d}",
        "game_date_lt": f"{year}-{month:02d}-{end_day:02d}",
        "min_pitches": "0",
        "min_results": "0",
        "group_by": "name",
        "sort_col": "pitches",
        "player_event_sort": "api_p_release_speed",
        "sort_order": "desc",
        "type": "details",
    }

    return (
        "https://baseballsavant.mlb.com/statcast_search/csv?"
        + urlencode(params)
    )

def download_one(
    session: requests.Session,
    url: str,
    dest_path: Path,
    retries: int = 3,
    validate_statcast_header: bool = False,
) -> tuple[bool, str]:
    """Stream a response to a temporary file and replace destination on success."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # Validate cached files according to their source type.
    if dest_path.exists() and dest_path.stat().st_size > MIN_VALID_BYTES:
        header_ok = (
            has_valid_statcast_header(dest_path)
            if validate_statcast_header
            else has_csv_header(dest_path)
        )
        if header_ok:
            return True, f"[SKIP] {dest_path.name} ({dest_path.stat().st_size:,} bytes)"

    if dest_path.exists():
        print(f"[REPAIR] Cached file is too small or has an invalid header: {dest_path.name}")

    tmp_path = dest_path.with_name(dest_path.name + ".part")

    for attempt in range(1, retries + 1):
        started = perf_counter()
        bytes_written = 0

        try:
            tmp_path.unlink(missing_ok=True)

            with session.get(
                url,
                stream=True,
                timeout=REQUEST_TIMEOUT,
            ) as response:
                response.raise_for_status()

                content_type = response.headers.get("Content-Type", "").lower()
                if "text/html" in content_type:
                    raise ValueError(
                        f"Server returned HTML, not CSV "
                        f"(Content-Type: {content_type})"
                    )

                expected_size = response.headers.get("Content-Length")

                with tmp_path.open("wb") as file:
                    for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                        if chunk:
                            file.write(chunk)
                            bytes_written += len(chunk)

            if bytes_written <= MIN_VALID_BYTES:
                raise ValueError(
                    f"Response is empty or too small: {bytes_written:,} bytes"
                )

            if expected_size is not None and bytes_written != int(expected_size):
                raise OSError(
                    f"Incomplete response: received {bytes_written:,} bytes; "
                    f"expected {int(expected_size):,}"
                )

            header_ok = (
                has_valid_statcast_header(tmp_path)
                if validate_statcast_header
                else has_csv_header(tmp_path)
            )
            if not header_ok:
                with tmp_path.open("rb") as file:
                    header = file.readline(512).decode(
                        "utf-8-sig", errors="replace"
                    ).strip()
                raise ValueError(f"Unexpected CSV header: {header!r}")

            tmp_path.replace(dest_path)

            elapsed = perf_counter() - started
            mib = bytes_written / (1024 * 1024)
            speed = mib / max(elapsed, 0.001)

            time.sleep(POLITE_DELAY_SECONDS)

            return True, (
                f"[OK] {dest_path.name}: {mib:.2f} MiB "
                f"in {elapsed:.1f}s ({speed:.2f} MiB/s)"
            )

        except (requests.RequestException, OSError, ValueError) as exc:
            tmp_path.unlink(missing_ok=True)

            if attempt == retries:
                elapsed = perf_counter() - started
                return False, (
                    f"[FAIL] {dest_path.name} after {attempt} attempts "
                    f"({elapsed:.1f}s): {type(exc).__name__}: {exc}"
                )

            delay = min(2 ** (attempt - 1), 8)
            print(
                f"[RETRY {attempt}/{retries}] {dest_path.name}: "
                f"{type(exc).__name__}: {exc}; retrying in {delay}s"
            )
            time.sleep(delay)

    return False, f"[FAIL] {dest_path.name}: exhausted retries"


def download_tasks(
    tasks: list[tuple[str, Path]],
    validate_statcast_header: bool = False,
) -> bool:
    """Download a group of files using the configured worker limit."""
    if not tasks:
        return True

    worker_count = min(MAX_WORKERS, len(tasks))
    all_ok = True

    def worker(task: tuple[str, Path]) -> tuple[bool, str]:
        url, dest_path = task
        with make_session() as session:
            return download_one(
                session=session,
                url=url,
                dest_path=dest_path,
                validate_statcast_header=validate_statcast_header,
            )

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [executor.submit(worker, task) for task in tasks]

        for future in as_completed(futures):
            ok, message = future.result()
            print(message)
            all_ok = all_ok and ok

    return all_ok


def make_download_tasks() -> tuple[list[tuple[str, Path]], list[tuple[str, Path]]]:
    """Build leaderboard and half-month Statcast download task lists."""
    pitches_dir = RAW_DIR / "pitches"
    leaderboards_dir = RAW_DIR / "leaderboards"

    leaderboard_tasks = [
        (url, leaderboards_dir / filename)
        for files in LEADERBOARD_ENDPOINTS.values()
        for filename, url in files
    ]

    pitch_tasks = []
    for year in SEASONS:
        for month in REGULAR_SEASON_MONTHS:
            last_day = calendar.monthrange(year, month)[1]
            for part_idx, (d_start, d_end) in enumerate([(1, 15), (16, last_day)], start=1):
                pitch_tasks.append(
                    (
                        build_statcast_window_url(year, month, d_start, d_end),
                        pitches_dir / f"statcast_{year}_{month:02d}_p{part_idx}.csv",
                    )
                )

    return leaderboard_tasks, pitch_tasks


def download_all_sources() -> bool:
    """Download leaderboard and half-month Statcast CSV files."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    leaderboard_tasks, pitch_tasks = make_download_tasks()

    print(
        f"=== Downloading leaderboards "
        f"({len(leaderboard_tasks)} files; up to {MAX_WORKERS} at a time) ==="
    )
    leaderboards_ok = download_tasks(leaderboard_tasks)

    print(
        f"\n=== Downloading Statcast half-month files "
        f"({len(pitch_tasks)} files; up to {MAX_WORKERS} at a time) ==="
    )
    pitches_ok = download_tasks(
        pitch_tasks,
        validate_statcast_header=True,
    )

    return leaderboards_ok and pitches_ok


def load_into_duckdb() -> None:
    """Load downloaded pitch and leaderboard CSVs into DuckDB."""
    print(f"\n=== Loading CSVs into DuckDB ({DB_PATH}) ===")
    started = perf_counter()

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))

    try:
        con.execute("SET memory_limit = '2GB';")
        con.execute("SET threads = 1;")
        con.execute("SET preserve_insertion_order = false;")
        con.execute("CREATE SCHEMA IF NOT EXISTS raw;")

        pitches_dir = RAW_DIR / "pitches"
        pitch_files = sorted(
            path
            for path in pitches_dir.glob("statcast_*_p*.csv")
            if path.stat().st_size > MIN_VALID_BYTES
            and has_valid_statcast_header(path)
        )

        if pitch_files:
            pitch_file_list = ", ".join(
                "'" + str(path).replace("'", "''") + "'"
                for path in pitch_files
            )

            con.execute(
                f"""
                CREATE OR REPLACE TABLE raw.raw_statcast_pitches AS
                SELECT *
                FROM read_csv_auto(
                    [{pitch_file_list}],
                    union_by_name = true,
                    ignore_errors = true,
                    nullstr = ['', 'null', 'NULL', 'NA']
                );
                """
            )

            pitch_count = con.execute(
                "SELECT COUNT(*) FROM raw.raw_statcast_pitches"
            ).fetchone()[0]
            print(f"[DB] raw.raw_statcast_pitches loaded: {pitch_count:,} rows")
        else:
            print("[WARN] No valid half-month pitch CSVs found to load.")

        leaderboards_dir = RAW_DIR / "leaderboards"

        for table_name in LEADERBOARD_ENDPOINTS:
            matched_files = sorted(
                path
                for path in leaderboards_dir.glob(f"{table_name}*.csv")
                if path.stat().st_size > MIN_VALID_BYTES and has_csv_header(path)
            )

            if not matched_files:
                print(f"[WARN] Missing or empty leaderboard files: {table_name}")
                continue

            file_list = ", ".join(
                "'" + str(path).replace("'", "''") + "'"
                for path in matched_files
            )

            con.execute(
                f"""
                CREATE OR REPLACE TABLE raw.{table_name} AS
                SELECT *
                FROM read_csv_auto(
                    [{file_list}],
                    union_by_name = true,
                    ignore_errors = true,
                    filename = true,
                    nullstr = ['', 'null', 'NULL', 'NA']
                );
                """
            )

            row_count = con.execute(
                f"SELECT COUNT(*) FROM raw.{table_name}"
            ).fetchone()[0]
            print(f"[DB] raw.{table_name} loaded: {row_count:,} rows")

    finally:
        con.close()

    elapsed = perf_counter() - started
    print(f"=== Ingestion Complete ({elapsed:.1f}s) ===")


if __name__ == "__main__":
    downloads_ok = download_all_sources()

    if not downloads_ok:
        print(
            "\n[WARN] One or more downloads failed. "
            "DuckDB loading will proceed using valid files already on disk."
        )

    load_into_duckdb()
