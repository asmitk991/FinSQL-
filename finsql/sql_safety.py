"""SQLGlot-based allow-list validation for user generated SQL."""
from __future__ import annotations
import sqlglot
from sqlglot import exp

class SQLValidationError(ValueError):
    pass


def validate_sql(sql: str) -> str:
    """Return normalized SQLite SQL or raise if it is not a safe single-table SELECT."""
    if not sql or not sql.strip():
        raise SQLValidationError("The generated SQL is empty.")
    try:
        statements = sqlglot.parse(sql, read="sqlite")
    except sqlglot.errors.ParseError as exc:
        raise SQLValidationError(f"Could not parse SQL: {exc}") from exc
    if len(statements) != 1 or statements[0] is None:
        raise SQLValidationError("Only one SQL statement is allowed.")
    tree = statements[0]
    if not isinstance(tree, exp.Query) or not isinstance(tree, (exp.Select, exp.Subquery)):
        raise SQLValidationError("Only a SELECT query is allowed.")
    if any(isinstance(node, (exp.Into, exp.Lock, exp.Command)) for node in tree.walk()):
        raise SQLValidationError("The query contains an unsafe operation.")
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        if (table.name.lower() != "transactions" and table.name.lower() not in cte_names) or table.db or table.catalog:
            raise SQLValidationError("Queries may read only from the transactions table.")
    for func in tree.find_all(exp.Func):
        function_name = (getattr(func, "name", "") or func.sql_name()).upper()
        if function_name in {"LOAD_EXTENSION", "READFILE", "WRITEFILE"}:
            raise SQLValidationError("This SQL function is not allowed.")
    return tree.sql(dialect="sqlite")
