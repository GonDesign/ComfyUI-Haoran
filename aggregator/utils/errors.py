from typing import Optional


class AggregatorAPIError(Exception):
    def __init__(self, http_status: int, error_code: str, message: str, request_id: Optional[str]) -> None:
        super().__init__(message)
        self.http_status = http_status
        self.error_code = error_code
        self.message = message
        self.request_id = request_id

    def __str__(self) -> str:
        rid = f" (request_id={self.request_id})" if self.request_id else ""
        return f"{self.http_status} {self.error_code}: {self.message}{rid}"


class AggregatorUserError(Exception):
    pass
