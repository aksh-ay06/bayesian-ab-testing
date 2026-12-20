from streamlit.testing.v1 import AppTest


def test_app_runs_without_errors():
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    assert not at.exception, at.exception


def test_app_runs_on_visit_metric_with_past_prior():
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    at.sidebar.radio[0].set_value("visit")
    at.sidebar.radio[1].set_value("Past campaigns")
    at.run()
    assert not at.exception, at.exception
