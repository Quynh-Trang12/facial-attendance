"""One-button daily check-in and a persistent list of today's arrivals."""

import sqlite3
from datetime import datetime
from time import monotonic
from tkinter import font, ttk

from .attendance_view import MESSAGES
from .dashboard import BORDER, CARD, SURFACE, TEXT


class CheckInView:
    def __init__(self, dashboard, service, *, begin, cancel):
        self.service = service
        self.store = service.check_in_store
        self.begin = begin
        self.cancel = cancel
        self._receipt = None
        self._retry_needed = False
        self._displayed = None
        self._next_reload = 0
        self._rows = None
        section = ttk.Frame(dashboard.results, style="Card.TFrame")
        section.pack(fill="x", pady=(0, 12))
        ttk.Label(
            section,
            text="Attendance",
            style="Card.TLabel",
            font=("TkDefaultFont", 12, "bold"),
        ).pack(anchor="w", pady=(4, 6))
        self.button = ttk.Button(
            section,
            text="Check attendance",
            command=self._check,
            style="Primary.TButton",
        )
        self.button.pack(anchor="w", pady=(4, 6))
        _, self.feedback = dashboard.message_slot(
            section, style="Card.TLabel", font=("TkDefaultFont", 11)
        )
        self.feedback.master.pack(fill="x", pady=(3, 8))
        ttk.Label(
            section,
            text="Today's check-ins",
            style="Card.TLabel",
            font=("TkDefaultFont", 11),
        ).pack(anchor="w")
        table = ttk.Frame(section, style="Card.TFrame")
        table.pack(fill="x", pady=(6, 8))
        # Match the dashboard's explicit font description. The inherited X11
        # named font can select malformed fallback glyphs for Vietnamese names.
        self._table_font = font.Font(root=table, font=("TkDefaultFont", 11))
        self._heading_font = font.Font(root=table, font=("TkDefaultFont", 11, "bold"))
        style = ttk.Style(table)
        style.configure(
            "CheckIn.Treeview",
            font=self._table_font,
            rowheight=self._table_font.metrics("linespace") + 8,
            background=CARD,
            fieldbackground=CARD,
            foreground=TEXT,
            bordercolor=BORDER,
        )
        style.configure(
            "CheckIn.Treeview.Heading",
            font=self._heading_font,
            background=SURFACE,
            foreground=TEXT,
        )
        self.history = ttk.Treeview(
            table,
            columns=("name", "time"),
            show="headings",
            height=6,
            style="CheckIn.Treeview",
        )
        self.history.heading("name", text="Employee")
        self.history.heading("time", text="Check-in time")
        self.history.column("name", width=160, minwidth=80)
        self.history.column(
            "time",
            width=self._heading_font.measure("Check-in time") + 24,
            minwidth=self._table_font.measure("23:59:59") + 20,
            stretch=False,
        )
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.history.yview)
        self.history.configure(yscrollcommand=scroll.set)
        self.history.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.refresh()

    def _running(self):
        return self.service.session_id is not None and self.service.state.code in {
            "verification_pending",
            "ready",
            "no_face",
            "multiple_faces",
            "capture_error",
            "stale",
        }

    def reset(self):
        self._receipt = None
        self._retry_needed = False
        self._next_reload = 0
        self.refresh()

    def _check(self):
        self._receipt = None
        self._retry_needed = False
        if self._running():
            self.cancel()
        else:
            self.begin()
        self.refresh()

    def refresh(self, result=None, *, preview_live=None):
        code = self.service.state.code
        running = self._running()
        message = self._receipt or (
            "Look at the camera. Verifying your identity and liveness."
            if running and code in {"verification_pending", "ready"}
            else "Ready to check in."
            if code == "session_inactive"
            else "Check-in could not be saved. Select Try again."
            if code == "save_failed"
            else "Spoof detected. Select Try again."
            if code == "spoof"
            else MESSAGES.get(code, "Verification failed. Select Try again.")
        )
        label = (
            "Cancel check-in"
            if running
            else "Check attendance"
            if code == "session_inactive" and not self._retry_needed
            else "Try again"
        )
        display = label, message
        if display != self._displayed:
            self._displayed = display
            self.button.configure(text=label)
            self.feedback.configure(text=message)
        if monotonic() >= self._next_reload:
            self._next_reload = monotonic() + 1
            try:
                rows = self.store.today()
            except (OSError, sqlite3.Error):
                self.feedback.configure(
                    text="Cannot read today's check-ins. Check the database path."
                )
                return
            values = tuple(
                (
                    row.attendance_id,
                    row.person_name,
                    datetime.fromisoformat(row.recorded_at)
                    .astimezone()
                    .strftime("%H:%M:%S"),
                )
                for row in rows
            )
            if values != self._rows:
                self._rows = values
                self.history.delete(*self.history.get_children())
                for key, name, at in values:
                    self.history.insert("", "end", iid=key, values=(name, at))

    def show_record_result(self, result):
        self._retry_needed = result.code == "save_failed"
        if result.record is not None:
            at = (
                datetime.fromisoformat(result.record.recorded_at)
                .astimezone()
                .strftime("%H:%M:%S")
            )
            action = (
                "Checked in"
                if result.code == "recorded"
                else "Already checked in today"
            )
            self._receipt = f"{result.record.person_name} — {action} at {at}"
        else:
            self._receipt = "Check-in could not be saved. Select Try again."
        self._next_reload = 0
        self.refresh()
