# Data Schema Contract

**Owner:** Likhith (proposes), all approve

## UCI Online Retail Columns
| Column | Type | Required | Mapped As |
|--------|------|----------|-----------|
| InvoiceNo | string | Yes | invoice |
| StockCode | string | Yes | product |
| Description | string | Yes | product_display |
| Quantity | integer | Yes | quantity |
| InvoiceDate | datetime | Yes | date |
| UnitPrice | float | Yes | price |
| CustomerID | string | No | customer |
| Country | string | No | country |

## Column Mapping Schema
User provides mapping from their file headers to: invoice, product, date, quantity, price.

## Cleaning Output
- `cleaned_df`: DataFrame with valid rows only
- `removed_counts`: dict of removed rows by reason (missing_keys, cancelled, non_positive, duplicates)
- `stockcode_lookup`: DataFrame mapping StockCode → Description (with conflict logging)