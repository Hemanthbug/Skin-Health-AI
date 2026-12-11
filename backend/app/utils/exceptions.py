from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse


# ── Custom exception classes ─────────────────────────────────────────────────

class AppException(Exception):
    """Base application exception."""
    def __init__(self, message: str, status_code: int = 400):
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class AuthException(AppException):
    def __init__(self, message: str = "Authentication failed"):
        super().__init__(message, status_code=status.HTTP_401_UNAUTHORIZED)


class NotFoundException(AppException):
    def __init__(self, resource: str = "Resource"):
        super().__init__(f"{resource} not found", status_code=status.HTTP_404_NOT_FOUND)


class FileTooLargeException(AppException):
    def __init__(self, max_mb: int):
        super().__init__(
            f"File exceeds maximum allowed size of {max_mb} MB",
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
        )


class InvalidFileTypeException(AppException):
    def __init__(self, allowed: list[str]):
        super().__init__(
            f"Invalid file type. Allowed types: {', '.join(allowed)}",
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        )


class ModelNotReadyException(AppException):
    def __init__(self):
        super().__init__(
            "ML model is not loaded. Please ensure model files exist in the models/ directory.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )


class ExternalAPIException(AppException):
    def __init__(self, service: str = "External API"):
        super().__init__(
            f"{service} is unavailable. Please try again later.",
            status_code=status.HTTP_502_BAD_GATEWAY,
        )


# ── FastAPI exception handlers ───────────────────────────────────────────────

def _error_response(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "error": message},
    )


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppException)
    async def app_exception_handler(request: Request, exc: AppException):
        return _error_response(exc.status_code, exc.message)

    @app.exception_handler(404)
    async def not_found_handler(request: Request, exc):
        return _error_response(404, "The requested resource was not found.")

    @app.exception_handler(405)
    async def method_not_allowed_handler(request: Request, exc):
        return _error_response(405, "Method not allowed.")

    @app.exception_handler(500)
    async def internal_error_handler(request: Request, exc):
        return _error_response(500, "An internal server error occurred.")
