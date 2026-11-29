"""Compact Tk controls for consented experimental speaker verification."""

from tkinter import messagebox, ttk

from .voice_session import RECORD_SECONDS, THRESHOLD, VoiceSession


class VoiceView:
    def __init__(self, dashboard, attendance, client):
        self.attendance = attendance
        self.model = VoiceSession(client)
        self._display = None
        card = ttk.LabelFrame(
            dashboard.results, text="Experimental Multimodal Verification", padding=8
        )
        card.pack(fill="x", pady=(6, 2))
        section = ttk.Label(
            card, text="Speaker Verification · Simulation only", style="Card.TLabel"
        )
        section.pack(anchor="w")
        self.details = ttk.Label(card, style="CardQuiet.TLabel", justify="left")
        self.details.pack(fill="x", pady=(3, 0))
        dashboard.wrap_label(self.details)
        self.message = ttk.Label(card, style="Card.TLabel", justify="left")
        self.message.pack(fill="x", pady=(3, 0))
        dashboard.wrap_label(self.message)
        self.progress = ttk.Progressbar(card, maximum=RECORD_SECONDS)
        self.progress.pack(fill="x", pady=4)
        top = ttk.Frame(card)
        top.pack(fill="x")
        bottom = ttk.Frame(card)
        bottom.pack(fill="x", pady=(3, 0))
        self.session = ttk.Button(top, command=self._session)
        self.session.pack(side="left")
        self.verify = ttk.Button(
            top, text="Verify voice", command=lambda: self.model.action("verify")
        )
        self.verify.pack(side="left", padx=(4, 0))
        self.cancel = ttk.Button(top, text="Cancel", command=self.model.cancel)
        self.cancel.pack(side="left", padx=(4, 0))
        self.enroll = ttk.Button(bottom, command=self._enroll)
        self.enroll.pack(side="left")
        self.delete = ttk.Button(bottom, text="Delete voice", command=self._delete)
        self.delete.pack(side="left", padx=(4, 0))
        self.health = ttk.Button(
            bottom, text="Check mic", command=lambda: self.model.action("health")
        )
        self.health.pack(side="left", padx=(4, 0))

    def _session(self):
        service = self.attendance.service
        if service.session_id is None:
            service.start_session()
            self.model.message = "Show one registered face and wait for liveness."
        else:
            service.end_session()
            self.model.update(None, None)
        self.attendance.sync_session()

    def _enroll(self):
        model = self.model
        if model.enrollment is not None:
            model.action("enroll_sample")
            return
        claim = model.claim
        if claim is not None and messagebox.askyesno(
            "Consent to voice enrollment",
            f"Enroll voice for {claim.name} ({claim.identity})?\n\n"
            "Three four-second samples will be recorded. Only voice features are saved locally. "
            "You can delete the voice profile here.",
            parent=self.details.winfo_toplevel(),
        ):
            model.begin_enrollment(claim)

    def _delete(self):
        claim = self.model.claim
        if (
            claim is not None
            and messagebox.askyesno(
                "Delete voice profile",
                f"Delete the stored voice features for {claim.name}?",
                parent=self.details.winfo_toplevel(),
            )
            and self.model.claim == claim
        ):
            self.model.action("delete")

    def update(self, continuity, current):
        model = self.model
        model.update(continuity, current)
        active = self.attendance.service.session_id is not None
        mic = model.microphone
        microphone = mic.get("device") or "No input device"
        permission = mic.get("permission", "unknown").replace("_", " ")
        profile = (
            "Available"
            if model.profile is True
            else "Missing"
            if model.profile is False
            else ("Unavailable" if model.profile == "error" else "—")
        )
        identity = (
            f"{model.claim.name} ({model.claim.identity})" if model.claim else "—"
        )
        details = f"Worker: {'Ready' if model.ready else 'Unavailable / starting'} · Voice profile: {profile}\nMic: {microphone} ({permission})\nIdentity: {identity}"
        elapsed = (
            min(RECORD_SECONDS, model.clock() - model.pending.started)
            if model.capturing
            else 0
        )
        if model.capturing and elapsed >= RECORD_SECONDS:
            message = "Processing voice…"
        elif model.score is not None:
            message = f"{model.message}\nSVM score {model.score:.5f} · Threshold {THRESHOLD:.6f}"
        else:
            message = model.message
        ready = model.ready and model.idle and model.claim is not None
        can_record = (
            ready
            and mic.get("device")
            and mic.get("permission") not in {"denied", "restricted"}
        )
        display = (
            active,
            details,
            message,
            bool(can_record),
            model.profile,
            model.enrollment,
            model.samples,
            model.ready,
            model.idle,
            model.intent,
            model.pending,
            model.deferred,
        )
        if display != self._display:
            self._display = display
            self.details.configure(text=details)
            self.message.configure(text=message)
            self.session.configure(text="End session" if active else "Start session")
            self.verify.state(
                ("!disabled",)
                if can_record and model.profile is True
                else ("disabled",)
            )
            self.enroll.configure(
                text=("Retry / next sample" if model.enrollment else "Enroll voice")
            )
            self.enroll.state(
                ("!disabled",)
                if can_record and model.profile is False
                else ("disabled",)
            )
            self.delete.state(
                ("!disabled",) if ready and model.profile is True else ("disabled",)
            )
            saving = (
                model.pending is not None and model.pending.operation == "enroll_commit"
            )
            cancellable = (
                model.enrollment or model.intent or model.pending or model.deferred
            )
            self.cancel.state(
                ("!disabled",) if cancellable and not saving else ("disabled",)
            )
            self.health.state(
                ("!disabled",) if model.ready and model.idle else ("disabled",)
            )
        self.progress.configure(value=elapsed)

    def close(self):
        self.model.close()
