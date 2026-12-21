from streamlit.testing.v1 import AppTest

from tests.conftest import ROOT


def test_dashboard_runs_and_the_slider_changes_the_flags():
    app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=60).run()
    assert not app.exception
    assert app.metric[0].value == "712 of 1200"
    app.slider[0].set_value(0.8).run()
    assert not app.exception
    assert app.metric[0].value == "226 of 1200"


def test_empty_filter_shows_a_message():
    app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=60).run()
    app.multiselect[0].set_value([]).run()
    assert not app.exception
    assert "No answers match" in app.info[0].value
