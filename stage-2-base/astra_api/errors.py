"""Stable, credential-free errors at the project/API boundary."""


class APIError(RuntimeError):
    def __init__(self, code, message, *, status=None, retryable=False, assistant_message=None,
                 accounting=None, details=None, delivery=None):
        super().__init__(message)
        self.code = code
        self.status = status
        self.retryable = retryable
        # Only used for a correctable protocol mistake: lets a research loop show
        # the model exactly what it proposed so it can repair the next decision.
        self.assistant_message = assistant_message
        self.accounting = accounting
        self.details = details
        # Local process exit/timeout is NOT proof of upstream completion.
        # Missing metadata (including old ledger records) fails closed.
        if delivery not in {None, "not_sent", "completed", "unknown"}:
            raise ValueError("invalid delivery state")
        self.delivery = delivery

    @classmethod
    def from_record(cls, value):
        """Restore durable failure evidence without making it retryable."""
        return cls(value["code"], value["message"], status=value.get("upstream_status"),
                   details=value.get("details"), delivery=value.get("delivery"),
                   assistant_message=value.get("assistant_message"))

    def public(self):
        result = {"code": self.code, "message": str(self)}
        if self.status is not None:
            result["upstream_status"] = self.status
        if self.details is not None:
            result["details"] = self.details
        if self.delivery is not None:
            result["delivery"] = self.delivery
        return result
