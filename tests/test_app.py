from streamlit.testing.v1 import AppTest


def test_app_runs_without_exceptions_on_sample_data():
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 6
    assert any("CODClear" in t.value for t in at.title)
