from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timedelta
import re
import sqlite3
import sys

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RNS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def locate_xlsx() -> Path:
    root = next(p for p in Path("D:/").iterdir() if p.is_dir() and (p / "Desktop").exists())
    crypto_dir = next(p for p in (root / "Desktop").iterdir() if p.is_dir() and (p / "crypto1.csv").exists())
    clean_dir = next(p for p in crypto_dir.iterdir() if p.is_dir())
    return next(p for p in clean_dir.iterdir() if p.suffix.lower() == ".xlsx")


def col_index(ref: str) -> int:
    letters = re.match(r"([A-Z]+)", ref or "")
    n = 0
    for ch in (letters.group(1) if letters else ""):
        n = n * 26 + ord(ch) - 64
    return n - 1


def cell_value(cell):
    if cell.get("t") == "inlineStr":
        node = cell.find(NS + "is")
        if node is None:
            return None
        return "".join(t.text or "" for t in node.iter(NS + "t"))
    v = cell.find(NS + "v")
    return v.text if v is not None else None


def row_values(row, width):
    vals = [None] * width
    for cell in row.findall(NS + "c"):
        idx = col_index(cell.get("r"))
        if 0 <= idx < width:
            vals[idx] = cell_value(cell)
    return vals


def sheet_targets(z):
    wb = ET.parse(z.open("xl/workbook.xml")).getroot()
    rels = ET.parse(z.open("xl/_rels/workbook.xml.rels")).getroot()
    relmap = {rel.get("Id"): rel.get("Target") for rel in rels}
    for sheet in wb.find(NS + "sheets"):
        name = sheet.get("name")
        target = relmap[sheet.get(RNS + "id")]
        if not target.startswith("xl/"):
            target = "xl/" + target
        yield name, target


def excel_date(value):
    if value is None:
        return ""
    text = str(value)
    if re.match(r"^\d{4}-\d{2}-\d{2}", text):
        return text[:10]
    try:
        return (datetime(1899, 12, 30) + timedelta(days=float(text))).strftime("%Y-%m-%d")
    except Exception:
        return text[:30]


def as_float(value):
    if value in (None, ""):
        return None
    try:
        return float(value)
    except Exception:
        return None


def main():
    xlsx = locate_xlsx()
    db_path = Path.cwd() / "crypto_cleaned_audit.sqlite"
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        "create table rows(coin text, date text, price real, volume real, market_cap real, ret real, "
        "source_type text, source_file text, sheet text, rownum integer)"
    )
    cur.execute("create index idx_key on rows(coin,date)")
    conn.commit()

    invalid_dates = []
    bad_numeric = []
    zero_bad = Counter()
    sheet_counts = Counter()
    missing_ohlc = 0
    min_date = None
    max_date = None
    batch = []

    with ZipFile(xlsx) as z:
        for sheet_name, target in sheet_targets(z):
            if not sheet_name.startswith("Cleaned_Data_"):
                continue
            print("scan", sheet_name, flush=True)
            header = None
            width = 0
            for event, elem in ET.iterparse(z.open(target), events=("end",)):
                if elem.tag != NS + "row":
                    continue
                rownum = int(elem.get("r", "0"))
                if rownum == 1:
                    cells = list(elem.findall(NS + "c"))
                    width = max(col_index(c.get("r")) for c in cells) + 1
                    header = row_values(elem, width)
                    header = [str(x) if x is not None else "" for x in header]
                    idx = {h: i for i, h in enumerate(header)}
                    elem.clear()
                    continue
                if not header:
                    elem.clear()
                    continue
                vals = row_values(elem, width)
                coin = vals[idx["name"]]
                if coin is None:
                    elem.clear()
                    continue
                coin = str(coin).strip()
                date = excel_date(vals[idx["date"]])
                try:
                    datetime.strptime(date, "%Y-%m-%d")
                    min_date = date if min_date is None or date < min_date else min_date
                    max_date = date if max_date is None or date > max_date else max_date
                except Exception:
                    if len(invalid_dates) < 20:
                        invalid_dates.append((sheet_name, rownum, coin, vals[idx["date"]], date))
                price = as_float(vals[idx["price"]])
                volume = as_float(vals[idx["volume"]])
                market_cap = as_float(vals[idx["market_cap"]])
                ret = as_float(vals[idx["daily_price_change_pct"]])
                if price is None or price <= 0:
                    zero_bad["price_missing_or_nonpositive"] += 1
                if volume is None or volume < 0:
                    zero_bad["volume_missing_or_negative"] += 1
                if market_cap is None or market_cap < 1_000_000:
                    zero_bad["market_cap_missing_or_below_1m"] += 1
                for col, num in (("price", price), ("volume", volume), ("market_cap", market_cap)):
                    if num is None and len(bad_numeric) < 20:
                        bad_numeric.append((sheet_name, rownum, coin, date, col, vals[idx[col]]))
                if vals[idx["open"]] is None or vals[idx["high"]] is None or vals[idx["low"]] is None:
                    missing_ohlc += 1
                batch.append(
                    (
                        coin,
                        date,
                        price,
                        volume,
                        market_cap,
                        ret,
                        vals[idx["source_type"]],
                        vals[idx["source_file"]],
                        sheet_name,
                        rownum,
                    )
                )
                sheet_counts[sheet_name] += 1
                if len(batch) >= 50000:
                    cur.executemany("insert into rows values(?,?,?,?,?,?,?,?,?,?)", batch)
                    conn.commit()
                    batch.clear()
                elem.clear()
    if batch:
        cur.executemany("insert into rows values(?,?,?,?,?,?,?,?,?,?)", batch)
        conn.commit()

    total = cur.execute("select count(*) from rows").fetchone()[0]
    coins = cur.execute("select count(distinct coin) from rows").fetchone()[0]
    dup = cur.execute(
        "select count(*), sum(cnt-1) from (select coin,date,count(*) cnt from rows group by coin,date having cnt>1)"
    ).fetchone()
    dup_examples = cur.execute(
        "select coin,date,count(*) cnt, group_concat(distinct source_file) files "
        "from rows group by coin,date having cnt>1 limit 20"
    ).fetchall()
    conflict_examples = cur.execute(
        "select coin,date,count(distinct printf('%.10f|%.6f|%.3f',price,volume,market_cap)) variants, "
        "count(*) cnt, group_concat(distinct source_file) files "
        "from rows group by coin,date having variants>1 limit 20"
    ).fetchall()
    extreme = cur.execute(
        "select coin,date,ret,price,source_file from rows where abs(ret)>5 order by abs(ret) desc limit 20"
    ).fetchall()
    sources = cur.execute(
        "select source_type,source_file,count(*) cnt from rows group by source_type,source_file order by cnt desc limit 20"
    ).fetchall()

    print("SUMMARY")
    print("db", db_path)
    print("rows", total)
    print("coins", coins)
    print("date_range", min_date, max_date)
    print("sheet_counts", dict(sheet_counts))
    print("duplicate_coin_date_keys", dup[0] or 0)
    print("duplicate_extra_rows", dup[1] or 0)
    print("duplicate_examples", dup_examples)
    print("conflict_examples", conflict_examples)
    print("invalid_dates", invalid_dates)
    print("bad_numeric", bad_numeric)
    print("zero_bad", dict(zero_bad))
    print("missing_ohlc_rows", missing_ohlc, "pct", round(missing_ohlc / max(total, 1) * 100, 2))
    print("extreme_return_examples", extreme)
    print("top_sources", sources)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("ERROR", type(exc).__name__, exc, file=sys.stderr)
        raise
