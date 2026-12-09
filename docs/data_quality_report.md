# Retail Basket Intelligence — Data Quality Report

## Overview

This document reports the data quality results of cleaning the UCI Online Retail dataset (541,909 records, UK online gift retailer, December 2010 to December 2011).

## Cleaning Pipeline Summary

| Metric | Count | Percentage |
|--------|-------|------------|
| Raw transactions loaded | 541,909 | 100.0% |
| Cleaned transactions | 524,878 | 96.8% |
| **Total rows removed** | **17,031** | **3.2%** |

## Cleaning Breakdown

| Reason | Rows Removed | % of Total |
|--------|--------------|------------|
| Cancelled invoices (InvoiceNo starts with "C") | 9,288 | 1.7% |
| Missing required keys (InvoiceNo, StockCode, InvoiceDate, Quantity, UnitPrice) | 0 | 0.0% |
| Non-positive quantity or unit price | 2,517 | 0.5% |
| Duplicate rows | 5,226 | 1.0% |

## StockCode → Description Lookup

| Metric | Count |
|--------|-------|
| Unique StockCodes in cleaned data | 3,922 |
| Products passing frequency filter (≥5 baskets) | 3,476 |
| Products filtered out (rare, <5 baskets) | 446 |
| StockCodes with conflicting descriptions | 220 |

### StockCode Conflicts

Some StockCodes map to multiple different Descriptions. These are logged in the cleaning report and can be inspected in `src/basket_matrix.py` via `build_stockcode_lookup()`.

- **220** unique StockCodes map to more than one Description (conflicting StockCodes).
- **459** total StockCode→Description entries are involved in those conflicts.

The most common conflicting StockCodes are resolved by selecting the most frequent Description.

## Basket Matrix Summary

| Metric | Value |
|--------|-------|
| Unique invoices (baskets) | 19,944 |
| Unique products in matrix | 3,476 |
| Matrix dimensions | 19,944 × 3,476 |
| Sparsity | ~99.9% |

## Rule Mining Summary

| Metric | Value |
|--------|-------|
| Association rules mined | 62 |
| Minimum support | 0.02 |
| Minimum confidence | 0.50 |
| Minimum lift | 1.0 |
| Maximum itemset length | 3 |

---

*Data source: UCI Online Retail Dataset (Dataset 352, DOI: 10.24432/C5BW33)*
*Generated: 2026-12-09*