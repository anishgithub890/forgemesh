class InferenceError(RuntimeError):
    """A failure while communicating with or running an inference backend."""


class InferenceConnectionError(InferenceError):
    """The connection to the backend could not be opened or was lost."""


class InferenceTimeoutError(InferenceError):
    """A backend socket operation exceeded its timeout."""


class ModelUnavailableError(InferenceError):
    """The requested model is unavailable to the backend."""


class ModelRevisionError(InferenceError):
    """The installed model does not match the approved artifact."""


class InvalidInferenceResponseError(InferenceError):
    """The backend returned a response that violates its API contract."""


class IncompleteGenerationError(InferenceError):
    """A stream reached a final response without completing the generation."""


class InferenceServerError(InferenceError):
    """The backend reported an HTTP error."""

    def __init__(self, message: str, *, status: int | None = None):
        self.status = status
        super().__init__(message)


class UnsupportedRuntimeCapabilityError(InferenceError):
    """The active runtime cannot satisfy a requested generation capability."""


class NoRouteError(InferenceError):
    """No approved model is ready for the requested task."""


class QueueDeadlineExceeded(InferenceTimeoutError):
    """The request expired before an inference slot became available."""


class RequestDeadlineExceeded(InferenceTimeoutError):
    """The request has no remaining time for inference or recovery."""


class QueueSaturated(InferenceError):
    """The async inference queue has no room for another waiting request."""


class RateLimitExceeded(InferenceError):
    """The token bucket cannot reserve the requested tokens."""

    def __init__(self, requested_tokens: int, available_tokens: float, retry_after_seconds: float | None):
        self.requested_tokens = requested_tokens
        self.available_tokens = available_tokens
        self.retry_after_seconds = retry_after_seconds
        super().__init__(f"Rate limit requires {requested_tokens} tokens with {available_tokens:g} available.")
