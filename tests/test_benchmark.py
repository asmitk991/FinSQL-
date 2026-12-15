from finsql.benchmark import CASES, run_reference_benchmark
from finsql.database import seed_database

def test_reference_benchmark_assertions(tmp_path):
    db = seed_database(tmp_path / "test.db", rows=600, seed=20250308)
    frame, metrics = run_reference_benchmark(str(db))
    assert len(CASES) >= 10
    assert len(frame) == len(CASES)
    assert frame["SQL valid"].all()
    assert frame["Execution success"].all()
    assert frame["Assertion passed"].all()
    assert metrics["execution_accuracy"] == 1.0
    assert metrics["valid_sql_rate"] == 1.0
    assert metrics["query_success_rate"] == 1.0
