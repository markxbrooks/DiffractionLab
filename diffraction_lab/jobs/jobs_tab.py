"""DiffractionLab's Jobs tab: the shared :class:`schedarray.ui.JobsTab` over a
:class:`~diffraction_lab.jobs.service.JobService`.

The table is SchedArray's. DiffractionLab supplies what is its own: only its
jobs are listed (``metadata.app``), cancelling stops the running command, and
each window chooses the database through its service provider.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

from PySide6.QtWidgets import QLabel, QTabWidget

from diffraction_lab.jobs.service import JobService, schedarray_available

if TYPE_CHECKING:
    from schedarray.jobs_view import JobQuery
    from schedarray.ui import JobsTab

#: Tool filter buttons, as ``(label, metadata tool)``; ``None`` is "All".
ToolFilters = tuple[tuple[str, Optional[str]], ...]

#: Shown when SchedArray is installed but switched off (``USE_SCHEDARRAY=0``).
SCHEDARRAY_INACTIVE_MESSAGE = (
    "SchedArray not active — steps run locally and are not recorded. "
    "Unset USE_SCHEDARRAY=0 and restart DiffractionLab."
)

#: Shown in place of the table when SchedArray is not installed.
SCHEDARRAY_MISSING_MESSAGE = (
    "SchedArray not installed — steps run locally and are not recorded. "
    "Install it into this Python (pip install -e '../schedarray[qt]') "
    "and restart DiffractionLab."
)


class DiffractionLabJobList:
    """A :class:`schedarray.jobs_view.JobListService` over a :class:`JobService`.

    :param service: The window's job service
    """

    def __init__(self, service: JobService) -> None:
        self.service = service

    @property
    def location(self) -> str:
        """Database shown in the tab's status line.

        :return: ``DB: <path>``
        """
        db = self.service.db_path
        return f"DB: {db}" if db is not None else "DB: SchedArray default"

    def list_jobs(self, query: JobQuery) -> list[dict[str, Any]]:
        """List DiffractionLab's jobs matching *query*.

        :param query: Tool, directory scope and limit
        :return: Job dicts
        """
        return self.service.list_jobs(
            tool=query.tool,
            work_dir=query.scope_dir,
            limit=query.limit,
            app_only=True,
        )

    def cancel(self, job_id: str) -> bool:
        """Cancel a job and stop its command if it is running.

        :param job_id: SchedArray job id
        :return: Whether SchedArray accepted the cancellation
        """
        return self.service.cancel(job_id)


def add_jobs_tab(
    tabs: QTabWidget,
    service_provider: Callable[[], Optional[JobService]],
    *,
    tool_filters: ToolFilters,
    scope_provider: Callable[[], Optional[Path]],
    scope_label: str,
    scope_tooltip: str,
    on_open_log: Callable[[Path], None],
) -> Optional[JobsTab]:
    """Add a "Jobs" tab to *tabs*.

    Without SchedArray the tab holds a message saying how to install it.

    :param tabs: Tab widget to add to
    :param service_provider: Called on every refresh; returns the service to
        list, or ``None`` when SchedArray is switched off
    :param tool_filters: Filter buttons
    :param scope_provider: Directory for the scope checkbox
    :param scope_label: Text of the scope checkbox
    :param scope_tooltip: Tooltip of the scope checkbox
    :param on_open_log: Called with a job's log file to show it
    :return: The jobs table, or ``None`` when SchedArray is not installed
    """
    if not schedarray_available():
        hint = QLabel(SCHEDARRAY_MISSING_MESSAGE)
        hint.setWordWrap(True)
        tabs.addTab(hint, "Jobs")
        return None

    from schedarray.ui import JobsTab, JobsTabConfig

    def job_list() -> Optional[DiffractionLabJobList]:
        service = service_provider()
        return None if service is None else DiffractionLabJobList(service)

    tab = JobsTab(
        job_list,
        config=JobsTabConfig(
            tool_filters=tool_filters,
            unavailable_message=SCHEDARRAY_INACTIVE_MESSAGE,
            scope_label=scope_label,
            scope_tooltip=scope_tooltip,
        ),
        scope_provider=scope_provider,
        parent=tabs,
    )
    tab.open_log_requested.connect(on_open_log)
    tabs.addTab(tab, "Jobs")
    return tab
