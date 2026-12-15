from finsql.database import query_read_only, seed_database

def test_seed_is_reproducible_and_queryable(tmp_path):
    path = seed_database(tmp_path / "demo.db", rows=600, seed=7)
    frame = query_read_only(path, "SELECT * FROM transactions ORDER BY transaction_id")
    assert len(frame) == 600
    second_path = seed_database(tmp_path / "repeat.db", rows=600, seed=7)
    repeated = query_read_only(second_path, "SELECT * FROM transactions ORDER BY transaction_id")
    assert frame.equals(repeated)
    assert set(frame.transaction_type) == {"credit", "debit"}
