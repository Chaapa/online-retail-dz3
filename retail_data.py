"""Загрузка и отбор продаж по тем же правилам, что в ДЗ 1."""

import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


UCI_ARCHIVE = "https://archive.ics.uci.edu/static/public/352/online%2Bretail.zip"
ARCHIVE_SHA256 = "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b"
SALE_FIELDS = ["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice"]


def load_transactions(archive_path: Path | None = None) -> pd.DataFrame:
    """Прочитать исходный XLSX из архива UCI или из его локальной копии."""
    if archive_path is None:
        with urlopen(UCI_ARCHIVE, timeout=90) as response:
            archive_data = response.read()
    else:
        archive_data = archive_path.read_bytes()

    if hashlib.sha256(archive_data).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Архив не совпадает с версией Online Retail, использованной в работе.")

    with ZipFile(BytesIO(archive_data)) as archive:
        with archive.open("Online Retail.xlsx") as workbook:
            return pd.read_excel(
                workbook, engine="openpyxl", dtype={"InvoiceNo": "string", "StockCode": "string"}
            )


def normalize_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    """Привести коды к строкам, даты к datetime, количество и цену к числам."""
    return raw.assign(
        InvoiceNo=raw["InvoiceNo"].astype("string").str.strip().str.upper().replace("", pd.NA),
        StockCode=raw["StockCode"].astype("string").str.strip().str.upper().replace("", pd.NA),
        InvoiceDate=pd.to_datetime(raw["InvoiceDate"], errors="coerce"),
        Quantity=pd.to_numeric(raw["Quantity"], errors="coerce"),
        UnitPrice=pd.to_numeric(raw["UnitPrice"], errors="coerce"),
    )


def select_paid_sales(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Отобрать оплаченные продажи и посчитать, сколько строк исключено по каждой причине."""
    invalid = rows[SALE_FIELDS].isna().any(axis=1)
    cancelled = rows["InvoiceNo"].str.startswith("C", na=False)
    nonpositive = rows["Quantity"].le(0) | rows["UnitPrice"].le(0)
    # Берём первую подходящую причину, чтобы каждая строка попала в одну категорию.
    reasons = ["Нет обязательного поля", "Отменённый счёт (C)", "Количество или цена ≤ 0", "Продажа"]
    status = np.select(
        [invalid.to_numpy(), cancelled.to_numpy(dtype=bool), nonpositive.to_numpy(dtype=bool)],
        reasons[:-1],
        default=reasons[-1],
    )
    audit = pd.Series(status).value_counts().reindex(reasons, fill_value=0)
    paid = rows.loc[status == reasons[-1]]
    return paid.assign(Date=paid["InvoiceDate"].dt.normalize()), audit
