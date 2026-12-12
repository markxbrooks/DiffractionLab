"""DiffractionLab's Jobs tab: the shared SchedArray table over a JobService.

Uses a fresh database per test and never starts workers.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel, QTabWidget  # noqa: E402

from diffraction_lab.jobs import jobs_tab as jobs_tab_module  # noqa: E402
from diffraction_lab.jobs.jobs_tab import (  # noqa: E402
    SCHEDARRAY_INACTIVE_MESSAGE,
    SCHEDARRAY_MISSING_MESSAGE,
    DiffractionLabJobList,
    add_jobs_tab,
)
from diffraction_lab.jobs.service import JobService, schedarray_available  # noqa: E402

needs_schedarray = pytest.mark.skipif(
    not schedarray_available(), reason="schedarray not installed"
)

FILTERS = (("All", None), ("DIALS", "dials"), ("Pointless", "pointless"))


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    return app if isinstance(app, QApplication) else QApplication([])


@pytest.fixture
def service(tmp_path: Path) -> JobService:
    return JobService(db_path=tmp_path / "jobs.db", auto_start_workers=False)


def _add(tabs: QTabWidget, provider, opened: list[Path] | None = None, scope: Path | None = None):
    return add_jobs_tab(
        tabs,
        provider,
        tool_filters=FILTERS,
        scope_provider=lambda: scope,
        scope_label="This session only",
        scope_tooltip="Only this session.",
        on_open_log=(opened.append if opened is not None else lambda path: None),
    )


@needs_schedarray
def test_job_list_shows_only_diffractionlab_jobs_by_tool_and_folder(
    service: JobService, tmp_path: Path
) -> None:
    from schedarray.jobs_view import JobListService, JobQuery

    session = tmp_path / "session_1"
    service.submit("true", working_dir=session, tool="dials", step="index")
    service.submit("true", working_dir=tmp_path / "other", tool="pointless")
    service.scheduler.submit_job("true", job_name="elmo job", metadata={"app": "elmo", "tool": "dials"})
    jobs: JobListService = DiffractionLabJobList(service)

    def names(**query) -> set[str]:
        return {job["job_name"] for job in jobs.list_jobs(JobQuery(**query))}

    assert names() == {"dials.index", "pointless.job"}
    assert names(tool="dials") == {"dials.index"}
    assert names(scope_dir=session) == {"dials.index"}
    assert jobs.location == f"DB: {tmp_path / 'jobs.db'}"


@needs_schedarray
def test_job_list_cancels_through_the_service(service: JobService, tmp_path: Path) -> None:
    from schedarray.jobs_view import JobQuery

    job_id = service.submit("true", working_dir=tmp_path, tool="dials")
    jobs = DiffractionLabJobList(service)
    assert jobs.cancel(job_id)
    (job,) = jobs.list_jobs(JobQuery())
    assert job["state"] == "cancelled"


@needs_schedarray
def test_tab_lists_jobs_scopes_to_the_session_and_opens_logs(
    qapp, service: JobService, tmp_path: Path
) -> None:
    session = tmp_path / "session_1"
    log = session / "index.out"
    service.submit("true", working_dir=session, output_file=log, tool="dials", step="index")
    service.submit("true", working_dir=tmp_path / "other", tool="dials", step="find_spots")
    tabs, opened = QTabWidget(), []

    tab = _add(tabs, lambda: service, opened, scope=session)
    assert tab is not None and tabs.tabText(0) == "Jobs" and tabs.widget(0) is tab
    assert [b.text() for b in tab._filter_buttons.values()] == ["All", "DIALS", "Pointless"]
    assert tab.table.rowCount() == 2

    tab.scope_only.setChecked(True)
    assert tab.scope_only.text() == "This session only"
    assert tab.table.rowCount() == 1
    tab.table.selectRow(0)
    tab.view_log_btn.click()
    assert opened == [log]


@needs_schedarray
def test_tab_explains_when_schedarray_is_switched_off(qapp) -> None:
    tabs = QTabWidget()  # owns the tab: keep it alive
    tab = _add(tabs, lambda: None)
    assert tab is not None
    assert tab.status_label.text() == SCHEDARRAY_INACTIVE_MESSAGE


def test_without_schedarray_the_tab_is_an_install_hint(qapp, monkeypatch) -> None:
    monkeypatch.setattr(jobs_tab_module, "schedarray_available", lambda: False)
    tabs = QTabWidget()
    assert _add(tabs, lambda: None) is None
    hint = tabs.widget(0)
    assert tabs.tabText(0) == "Jobs"
    assert isinstance(hint, QLabel) and hint.text() == SCHEDARRAY_MISSING_MESSAGE
