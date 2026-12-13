---
tags:
  - SQL
  - Data Engineering
  - Foundational
---

# 02 Data & SQL Engineering

!!! tip "Run SQL in Your Browser"
    Test window functions and Parquet queries directly in [DuckDB Web Shell](https://shell.duckdb.org/).

## Quick-Reference Window Function Pattern
```sql
SELECT
    user_id,
    order_date,
    revenue,
    SUM(revenue) OVER (
        PARTITION BY user_id
        ORDER BY order_date
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS cumulative_spend
FROM orders;
```

## References & Further Reading
* Kleppmann, M. — *Designing Data-Intensive Applications* (O'Reilly).
* [Polars User Guide](https://docs.pola.rs/)
* [DuckDB SQL Documentation](https://duckdb.org/docs/sql/introduction)
