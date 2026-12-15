import pytest
from finsql.sql_safety import SQLValidationError, validate_sql

@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM transactions",
    "SELECT category, SUM(amount) FROM transactions GROUP BY category",
    "WITH recent AS (SELECT * FROM transactions) SELECT COUNT(*) FROM recent",
])
def test_allows_safe_selects(sql):
    assert validate_sql(sql).lower().startswith(("select", "with"))

@pytest.mark.parametrize("sql", [
    "INSERT INTO transactions VALUES (1)",
    "UPDATE transactions SET amount = 0",
    "DELETE FROM transactions",
    "DROP TABLE transactions",
    "ALTER TABLE transactions ADD COLUMN x TEXT",
    "PRAGMA table_info(transactions)",
    "ATTACH DATABASE 'x' AS x",
    "SELECT 1; SELECT 2",
    "SELECT * FROM sqlite_master",
    "SELECT * FROM users",
    "SELECT load_extension('module')",
    "SELECT readfile('/etc/passwd')",
    "SELECT writefile('/tmp/file', 'x')",
])
def test_rejects_unsafe_queries(sql):
    with pytest.raises(SQLValidationError):
        validate_sql(sql)
