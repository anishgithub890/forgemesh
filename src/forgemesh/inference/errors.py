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


class InferenceServerError(InferenceError):
    """The backend reported an HTTP error."""


class UnsupportedRuntimeCapabilityError(InferenceError):
    """The active runtime cannot satisfy a requested generation capability."""


class NoRouteError(InferenceError):
    """No approved model is ready for the requested task."""


class QueueDeadlineExceeded(InferenceTimeoutError):
    """The request expired before an inference slot became available."""
