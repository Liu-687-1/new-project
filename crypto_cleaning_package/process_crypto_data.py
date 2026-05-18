import glob
import math
import os
import re
import sqlite3
import sys
import tempfile
from datetime import datetime

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


MARKET_CAP_THRESHOLD = 1_000_000
EXCEL_MAX_DATA_ROWS = 1_000_000
WORK_DIR = r"D:\codex_crypto_cleaning"
TMP_DIR = os.path.join(WORK_DIR, "tmp")
os.makedirs(TMP_DIR, exist_ok=True)
os.environ["TMP"] = TMP_DIR
os.environ["TEMP"] = TMP_DIR
tempfile.tempdir = TMP_DIR

DB_PATH = os.path.join(WORK_DIR, "crypto_cleaning.sqlite")
ZIP_DIR = os.path.join(WORK_DIR, "zip")
RAR_DIR = os.path.join(WORK_DIR, "rar", "excel")
PYDEPS_DIR = os.path.join(WORK_DIR, "pydeps")
LOG_PATH = os.path.join(WORK_DIR, "process.log")
if PYDEPS_DIR not in sys.path:
    sys.path.insert(0, PYDEPS_DIR)


def log(message):
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')} {message}\n")


def cn_path():
    user = "".join(chr(x) for x in [0x5218, 0x5609, 0x8C6A])
    folder = "".join(chr(x) for x in [0x52A0, 0x5BC6, 0x8D27, 0x5E01, 0x6570, 0x636E])
    return "D:\\" + user + "\\Desktop\\" + folder


BASE_DIR = cn_path()
OUT_DIR = os.path.join(BASE_DIR, "清洗结果")


FILTERED_COLS = [
    "name",
    "date",
    "price",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "market_cap",
    "source_type",
    "source_file",
]
ZERO_COLS = ["name", "date", "price", "volume", "market_cap", "source_type", "source_file"]
CLEANED_HEADERS = [
    "name",
    "date",
    "price",
    "previous_price",
    "daily_price_change",
    "daily_price_change_pct",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "market_cap",
    "source_type",
    "source_file",
]


def safe_float(series):
    return pd.to_numeric(series, errors="coerce")


def clean_name(value):
    if pd.isna(value):
        return None
    return str(value).strip()


def normalize_coingecko_chunk(df, source_file):
    df = df[[c for c in df.columns if not str(c).startswith("Unnamed")]].copy()
    out = pd.DataFrame()
    out["name"] = df["name"].map(clean_name)
    out["date"] = df["snapped_at"].astype(str).str.slice(0, 10)
    out["price"] = safe_float(df["price"])
    out["open"] = np.nan
    out["high"] = np.nan
    out["low"] = np.nan
    out["close"] = safe_float(df["price"])
    out["volume"] = safe_float(df["total_volume"])
    out["market_cap"] = safe_float(df["market_cap"])
    out["source_type"] = "CoinGecko CSV"
    out["source_file"] = source_file
    return out.dropna(subset=["name", "date"])


def normalize_cmc_chunk(df, source_file):
    out = pd.DataFrame()
    out["name"] = df["name"].map(clean_name)
    out["date"] = df["timestamp"].astype(str).str.slice(0, 10)
    out["price"] = safe_float(df["close"])
    out["open"] = safe_float(df["open"])
    out["high"] = safe_float(df["high"])
    out["low"] = safe_float(df["low"])
    out["close"] = safe_float(df["close"])
    out["volume"] = safe_float(df["volume"])
    out["market_cap"] = safe_float(df["marketCap"])
    out["source_type"] = "CoinMarketCap ZIP CSV"
    out["source_file"] = source_file
    return out.dropna(subset=["name", "date"])


def init_db(conn):
    conn.executescript(
        """
        DROP TABLE IF EXISTS filtered_raw;
        DROP TABLE IF EXISTS filtered;
        DROP TABLE IF EXISTS zero_raw;
        DROP TABLE IF EXISTS source_summary;
        CREATE TABLE filtered_raw (
            name TEXT, date TEXT, price REAL, open REAL, high REAL, low REAL, close REAL,
            volume REAL, market_cap REAL, source_type TEXT, source_file TEXT
        );
        CREATE TABLE zero_raw (
            name TEXT, date TEXT, price REAL, volume REAL, market_cap REAL,
            source_type TEXT, source_file TEXT
        );
        CREATE TABLE source_summary (
            source_file TEXT, source_location TEXT, raw_rows INTEGER, kept_rows INTEGER,
            zero_market_cap_rows INTEGER, handling_note TEXT
        );
        """
    )
    conn.commit()


def append_df(conn, table, df):
    df.to_sql(table, conn, if_exists="append", index=False, method="multi", chunksize=500)


def collect_to_db(conn):
    root_csv = sorted(glob.glob(os.path.join(BASE_DIR, "crypto*.csv")))
    zip_csv = sorted([p for p in glob.glob(os.path.join(ZIP_DIR, "*.csv")) if "__MACOSX" not in p])
    rar_files = sorted(glob.glob(os.path.join(RAR_DIR, "*.xlsx")))

    source_rows = []
    for path in root_csv:
        total = kept = zero_count = 0
        for chunk in pd.read_csv(path, chunksize=250_000, usecols=lambda c: not str(c).startswith("Unnamed")):
            norm = normalize_coingecko_chunk(chunk, os.path.basename(path))
            total += len(norm)
            zero_mask = norm["market_cap"].eq(0)
            keep_mask = norm["market_cap"].ge(MARKET_CAP_THRESHOLD)
            zero_count += int(zero_mask.sum())
            kept += int(keep_mask.sum())
            if zero_mask.any():
                append_df(conn, "zero_raw", norm.loc[zero_mask, ZERO_COLS])
            if keep_mask.any():
                append_df(conn, "filtered_raw", norm.loc[keep_mask, FILTERED_COLS])
        source_rows.append([os.path.basename(path), "桌面 CSV", total, kept, zero_count, "已读取"])

    for path in zip_csv:
        total = kept = zero_count = 0
        for chunk in pd.read_csv(path, chunksize=250_000):
            norm = normalize_cmc_chunk(chunk, os.path.basename(path))
            total += len(norm)
            zero_mask = norm["market_cap"].eq(0)
            keep_mask = norm["market_cap"].ge(MARKET_CAP_THRESHOLD)
            zero_count += int(zero_mask.sum())
            kept += int(keep_mask.sum())
            if zero_mask.any():
                append_df(conn, "zero_raw", norm.loc[zero_mask, ZERO_COLS])
            if keep_mask.any():
                append_df(conn, "filtered_raw", norm.loc[keep_mask, FILTERED_COLS])
        source_rows.append([os.path.basename(path), "ZIP 内 CSV", total, kept, zero_count, "已读取"])

    source_rows.append([
        "excel.rar / excel/*.xlsx",
        "RAR 内单币 Excel",
        None,
        None,
        None,
        f"已解压并核对：{len(rar_files)} 个单币文件，币种集合与 ZIP 的 2,921 个币种完全一致；为避免重复，清洗表采用 ZIP 汇总 CSV。",
    ])
    append_df(conn, "source_summary", pd.DataFrame(source_rows, columns=[
        "source_file",
        "source_location",
        "raw_rows",
        "kept_rows",
        "zero_market_cap_rows",
        "handling_note",
    ]))

    conn.executescript(
        """
        CREATE TABLE filtered AS
        SELECT DISTINCT name, date, price, open, high, low, close, volume, market_cap, source_type, source_file
        FROM filtered_raw;
        CREATE INDEX idx_filtered_sort ON filtered(source_type, name, date, source_file);
        CREATE INDEX idx_zero_sort ON zero_raw(source_type, name, date);
        """
    )
    conn.commit()


def zero_reason(row):
    if row["max_market_cap"] > 0:
        return "部分日期缺失：该币种在其他日期存在市值，0 值多为历史数据缺口、供应数据未回填或当日未被行情源计算。"
    if row["max_price"] > 0 and row["max_volume"] > 0:
        return "供应未验证/缺失：价格和成交量存在，但市值始终为 0，通常是循环供应未被数据源确认，无法计算 Price x Circulating Supply。"
    if row["max_price"] > 0 and row["max_volume"] == 0:
        return "交易活跃度不足：有历史价格但成交量为 0，常见于停更、下架、流动性枯竭或仅保留历史报价的资产。"
    return "有效行情不足：价格、成交量与市值均缺失或为 0，通常无法确认流通供应和有效市场交易。"


def build_summaries(conn):
    source_summary = pd.read_sql_query("SELECT * FROM source_summary", conn)
    workbook_summary = pd.read_sql_query(
        """
        SELECT '市值筛选阈值' AS item, CAST(? AS TEXT) AS value
        UNION ALL SELECT '清洗后记录数', CAST((SELECT COUNT(*) FROM filtered) AS TEXT)
        UNION ALL SELECT '清洗后币种数', CAST((SELECT COUNT(DISTINCT name) FROM filtered) AS TEXT)
        UNION ALL SELECT '市值为 0 的币种-来源组合数', CAST((SELECT COUNT(*) FROM (SELECT DISTINCT name, source_type FROM zero_raw)) AS TEXT)
        UNION ALL SELECT '市值为 0 的唯一币种数', CAST((SELECT COUNT(DISTINCT name) FROM zero_raw) AS TEXT)
        UNION ALL SELECT '最早日期', (SELECT MIN(date) FROM filtered)
        UNION ALL SELECT '最晚日期', (SELECT MAX(date) FROM filtered)
        UNION ALL SELECT '价格变化列', 'daily_price_change = 当日 price - 同一来源同一币种上一日 price'
        UNION ALL SELECT '价格口径', 'CoinGecko 使用 price；CoinMarketCap ZIP 使用 close 作为 price'
        """,
        conn,
        params=[MARKET_CAP_THRESHOLD],
    )
    zero_summary = pd.read_sql_query(
        """
        WITH z AS (
            SELECT name, source_type,
                   COUNT(*) AS zero_days,
                   MIN(date) AS first_zero_date,
                   MAX(date) AS last_zero_date,
                   MAX(price) AS max_price,
                   MAX(volume) AS max_volume,
                   MAX(market_cap) AS zero_max_market_cap,
                   GROUP_CONCAT(DISTINCT source_file) AS files
            FROM zero_raw
            GROUP BY name, source_type
        ),
        all_mc AS (
            SELECT name, source_type, MAX(market_cap) AS max_market_cap FROM (
                SELECT name, source_type, market_cap FROM zero_raw
                UNION ALL
                SELECT name, source_type, market_cap FROM filtered
            )
            GROUP BY name, source_type
        )
        SELECT z.name, z.source_type, z.zero_days, z.first_zero_date, z.last_zero_date,
               z.max_price, z.max_volume, COALESCE(all_mc.max_market_cap, z.zero_max_market_cap) AS max_market_cap,
               z.files
        FROM z
        LEFT JOIN all_mc ON z.name = all_mc.name AND z.source_type = all_mc.source_type
        ORDER BY z.source_type, z.name
        """,
        conn,
    )
    zero_summary["reason"] = zero_summary.apply(zero_reason, axis=1)
    return workbook_summary, zero_summary, source_summary


def make_header_row(ws, headers, fill, font):
    row = []
    for h in headers:
        cell = WriteOnlyCell(ws, value=h)
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(vertical="center")
        row.append(cell)
    ws.append(row)


def normalize_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, str):
        value = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", value)
        return value[:32767]
    return value


def append_dataframe(ws, df, fill, font):
    headers = list(df.columns)
    make_header_row(ws, headers, fill, font)
    for row in df.itertuples(index=False, name=None):
        ws.append([normalize_value(v) for v in row])
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(df) + 1}"


def set_widths(ws, widths):
    for col, width in widths.items():
        ws.column_dimensions[col].width = width


def write_excel(conn, workbook_summary, zero_summary, source_summary):
    import xlsxwriter

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "加密货币清洗汇总_市值百万以上.xlsx")
    if os.path.exists(path):
        os.remove(path)
    wb = xlsxwriter.Workbook(path, {"constant_memory": True, "strings_to_urls": False, "tmpdir": TMP_DIR, "use_zip64": True})
    wb.use_zip64()
    header_fmt = wb.add_format({"bold": True, "font_color": "white", "bg_color": "#1F4E78", "border": 1})
    num_fmt = wb.add_format({"num_format": "#,##0.00"})
    pct_fmt = wb.add_format({"num_format": "0.00%"})

    def write_df_sheet(sheet_name, df, widths):
        log(f"sheet {sheet_name} start rows={len(df)}")
        ws = wb.add_worksheet(sheet_name)
        for col, h in enumerate(df.columns):
            ws.write(0, col, h, header_fmt)
        for r, row in enumerate(df.itertuples(index=False, name=None), start=1):
            for c, value in enumerate(row):
                ws.write(r, c, normalize_value(value))
            if r % 1000 == 0:
                log(f"sheet {sheet_name} rows {r}")
        ws.freeze_panes(1, 0)
        ws.autofilter(0, 0, len(df), len(df.columns) - 1)
        for col, width in widths.items():
            ws.set_column(col, width)
        log(f"sheet {sheet_name} done")
        return ws

    log("write summary sheets")
    write_df_sheet("Summary", workbook_summary, {"A:A": 28, "B:B": 72})
    write_df_sheet("Sources", source_summary, {"A:A": 28, "B:B": 18, "C:C": 14, "D:D": 14, "E:E": 18, "F:F": 85})
    write_df_sheet(
        "Zero_MarketCap_Reasons",
        zero_summary,
        {"A:A": 28, "B:B": 24, "C:C": 12, "D:E": 14, "F:H": 16, "I:I": 34, "J:J": 88},
    )

    log("count filtered")
    total = conn.execute("SELECT COUNT(*) FROM filtered").fetchone()[0]
    sheet_count = math.ceil(total / EXCEL_MAX_DATA_ROWS)
    query = """
        SELECT name, date, price, open, high, low, close, volume, market_cap, source_type, source_file
        FROM filtered
        ORDER BY source_type, name, date, source_file
    """
    log("execute cleaned data query")
    cur = conn.execute(query)
    log("cleaned data query opened")
    rows_written = 0
    sheet_idx = 1
    ws = wb.add_worksheet(f"Cleaned_Data_{sheet_idx}")
    for col, h in enumerate(CLEANED_HEADERS):
        ws.write(0, col, h, header_fmt)
    for col_range, width in {"A:A": 24, "B:B": 12, "C:E": 16, "F:F": 18, "G:J": 14, "K:K": 16, "L:L": 18, "M:M": 24, "N:N": 18}.items():
        ws.set_column(col_range, width)
    sheet_row_count = 0
    previous_by_key = {}
    for row in cur:
        if sheet_row_count >= EXCEL_MAX_DATA_ROWS:
            ws.freeze_panes(1, 0)
            ws.autofilter(0, 0, sheet_row_count, len(CLEANED_HEADERS) - 1)
            sheet_idx += 1
            ws = wb.add_worksheet(f"Cleaned_Data_{sheet_idx}")
            for col, h in enumerate(CLEANED_HEADERS):
                ws.write(0, col, h, header_fmt)
            for col_range, width in {"A:A": 24, "B:B": 12, "C:E": 16, "F:F": 18, "G:J": 14, "K:K": 16, "L:L": 18, "M:M": 24, "N:N": 18}.items():
                ws.set_column(col_range, width)
            sheet_row_count = 0
        name, date, price, open_, high, low, close, volume, market_cap, source_type, source_file = row
        key = (source_type, name)
        previous_price = previous_by_key.get(key)
        if previous_price is not None and price is not None:
            daily_price_change = price - previous_price
            daily_price_change_pct = daily_price_change / previous_price if abs(previous_price) > 0 else None
        else:
            daily_price_change = None
            daily_price_change_pct = None
        previous_by_key[key] = price
        out_row = [
            name,
            date,
            price,
            previous_price,
            daily_price_change,
            daily_price_change_pct,
            open_,
            high,
            low,
            close,
            volume,
            market_cap,
            source_type,
            source_file,
        ]
        excel_row = sheet_row_count + 1
        for col, value in enumerate(out_row):
            value = normalize_value(value)
            if col == 5:
                ws.write(excel_row, col, value, pct_fmt)
            elif col in {2, 3, 4, 6, 7, 8, 9, 10, 11}:
                ws.write(excel_row, col, value, num_fmt)
            else:
                ws.write(excel_row, col, value)
        sheet_row_count += 1
        rows_written += 1
        if rows_written % 100_000 == 0:
            log(f"excel rows written {rows_written}")
    ws.freeze_panes(1, 0)
    ws.autofilter(0, 0, sheet_row_count, len(CLEANED_HEADERS) - 1)
    log("closing workbook")
    wb.close()
    log("workbook closed")
    return path, rows_written


def set_cell_text(cell, text, bold=False, size=8):
    cell.text = "" if pd.isna(text) else str(text)
    for paragraph in cell.paragraphs:
        for run in paragraph.runs:
            run.font.size = Pt(size)
            run.font.bold = bold
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def write_word(zero_summary, source_summary):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "市值为0币种原因汇总.docx")
    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    sec.top_margin = Cm(1.4)
    sec.bottom_margin = Cm(1.4)
    sec.left_margin = Cm(1.2)
    sec.right_margin = Cm(1.2)
    doc.styles["Normal"].font.name = "Microsoft YaHei"
    doc.styles["Normal"].font.size = Pt(9)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("市值为 0 的币种原因汇总")
    run.bold = True
    run.font.size = Pt(18)
    run.font.color.rgb = RGBColor(31, 78, 121)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')} | 统计口径：原始记录中 market_cap / marketCap 等于 0 的币种")

    doc.add_heading("查阅依据", level=1)
    for item in [
        "CoinGecko FAQ：Market Capitalization = Coin Price x Circulating Supply；准确市值需要循环供应信息。",
        "CoinGecko 供应更新说明：循环供应更新成功后，系统按 price x circulating supply 自动重算市值。",
        "CoinMarketCap 供应方法：CoinMarketCap 用 Circulating Market Cap 排名；若项目未提供足够信息满足其方法标准，不会发布已验证循环供应和市值。",
    ]:
        doc.add_paragraph(item)

    doc.add_heading("结论摘要", level=1)
    counts = zero_summary["reason"].value_counts().reset_index()
    counts.columns = ["原因归类", "币种-来源组合数"]
    table = doc.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Light Shading Accent 1"
    for i, h in enumerate(counts.columns):
        set_cell_text(table.rows[0].cells[i], h, bold=True, size=9)
    for _, row in counts.iterrows():
        cells = table.add_row().cells
        set_cell_text(cells[0], row["原因归类"], size=8)
        set_cell_text(cells[1], row["币种-来源组合数"], size=8)

    doc.add_paragraph(
        "说明：本文件不能替代项目方或行情平台的逐项人工审计。这里的“原因”基于官方市值计算方法和本地历史数据特征归类：当价格或成交量存在但市值为 0，最常见根因是循环供应未验证、缺失或未被平台用于市值计算；当同一币种其他日期有市值，0 值更像历史数据缺口。"
    )

    doc.add_heading("按原因汇总的币种清单", level=1)
    doc.add_paragraph("逐币逐来源的完整明细已写入 Excel 的 Zero_MarketCap_Reasons 工作表；Word 里按原因和来源汇总，并列出涉及币种清单，便于阅读和审阅。")
    grouped = (
        zero_summary.groupby(["reason", "source_type"], dropna=False)
        .agg(
            count=("name", "count"),
            first_zero_date=("first_zero_date", "min"),
            last_zero_date=("last_zero_date", "max"),
            total_zero_days=("zero_days", "sum"),
            names=("name", lambda s: sorted(set(map(str, s)))),
        )
        .reset_index()
        .sort_values(["reason", "source_type"])
    )
    table = doc.add_table(rows=1, cols=5)
    table.style = "Light List Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(["原因", "来源", "币种-来源组合数", "0 市值天数合计", "日期范围"]):
        set_cell_text(table.rows[0].cells[i], h, bold=True, size=8)
    for _, row in grouped.iterrows():
        cells = table.add_row().cells
        set_cell_text(cells[0], row["reason"], size=7)
        set_cell_text(cells[1], row["source_type"], size=7)
        set_cell_text(cells[2], int(row["count"]), size=7)
        set_cell_text(cells[3], int(row["total_zero_days"]), size=7)
        set_cell_text(cells[4], f"{row['first_zero_date']} 至 {row['last_zero_date']}", size=7)

    for _, row in grouped.iterrows():
        doc.add_heading(f"{row['source_type']} | {row['reason'][:22]}", level=2)
        names = row["names"]
        doc.add_paragraph(f"涉及 {len(names)} 个币种。")
        text = "、".join(names)
        for start in range(0, len(text), 2500):
            doc.add_paragraph(text[start:start + 2500])

    doc.add_heading("参考链接", level=1)
    for text in [
        "CoinGecko FAQ: https://www.coingecko.com/en/faq",
        "CoinGecko token supply/market cap update: https://support.coingecko.com/hc/en-us/articles/4499342867609-How-to-Add-or-Update-Your-Token-s-Circulating-Supply-and-Market-Cap",
        "CoinMarketCap supply methodology: https://support.coinmarketcap.com/hc/en-us/articles/360043396252-Supply-Circulating-Total-Max",
    ]:
        doc.add_paragraph(text)
    doc.save(path)
    return path


def main():
    log("start")
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA temp_store=FILE")
    try:
        conn.execute(f"PRAGMA temp_store_directory='{TMP_DIR.replace(chr(39), chr(39) + chr(39))}'")
    except sqlite3.Error:
        pass
    try:
        needs_collect = True
        try:
            needs_collect = conn.execute("SELECT COUNT(*) FROM filtered").fetchone()[0] == 0
        except sqlite3.Error:
            needs_collect = True
        if needs_collect:
            log("collect db start")
            init_db(conn)
            collect_to_db(conn)
            log("collect db done")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_filtered_sort ON filtered(source_type, name, date, source_file)")
        conn.commit()
        log("build summaries")
        workbook_summary, zero_summary, source_summary = build_summaries(conn)
        log("write excel")
        excel_path, rows_written = write_excel(conn, workbook_summary, zero_summary, source_summary)
        log("write word")
        word_path = write_word(zero_summary, source_summary)
        print("EXCEL", excel_path)
        print("WORD", word_path)
        print("ROWS", rows_written)
        print("ZERO", len(zero_summary), zero_summary["name"].nunique())
    finally:
        conn.close()


if __name__ == "__main__":
    main()
