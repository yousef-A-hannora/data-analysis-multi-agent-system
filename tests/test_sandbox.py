import pandas as pd
import pytest

from da_agents.data import load_dataset, profile_dataframe
from da_agents.sandbox import run_code


@pytest.fixture
def csv_path(tmp_path):
    p = tmp_path / "d.csv"
    pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", None]}).to_csv(p, index=False)
    return str(p)


def test_load_csv_and_excel(tmp_path, csv_path):
    df = load_dataset(csv_path)
    assert df.shape == (3, 2)
    x = tmp_path / "d.xlsx"
    df.to_excel(x, index=False)
    assert load_dataset(str(x)).shape == (3, 2)


def test_load_latin1_csv(tmp_path):
    p = tmp_path / "l.csv"
    p.write_bytes("name,v\ncaf\xe9,1\n".encode("latin-1"))
    assert load_dataset(str(p)).iloc[0, 0] == "caf\xe9"


def test_profile_mentions_columns_and_missing(csv_path):
    text = profile_dataframe(load_dataset(csv_path))
    assert "a" in text and "b" in text and "3 rows" in text
    assert "missing" in text.lower()


def test_run_code_stdout(tmp_path, csv_path):
    r = run_code("print(df.shape)", csv_path, str(tmp_path), timeout=60)
    assert r.ok and "(3, 2)" in r.stdout


def test_run_code_error(tmp_path, csv_path):
    r = run_code("raise ValueError('boom')", csv_path, str(tmp_path), timeout=60)
    assert not r.ok and "boom" in r.error


def test_run_code_timeout(tmp_path, csv_path):
    r = run_code("while True: pass", csv_path, str(tmp_path), timeout=3)
    assert not r.ok and "timed out" in r.error.lower()


def test_run_code_figure_saved(tmp_path, csv_path):
    r = run_code("plt.plot(df['a'])\nplt.title('t')", csv_path, str(tmp_path), timeout=60)
    assert r.ok and len(r.figures) == 1 and r.figures[0].endswith(".png")
