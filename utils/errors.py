class AppError(Exception):
    """An error whose message is written for the end user and is safe to show."""


class PDFError(AppError):
    pass


class SessionExpired(AppError):
    pass
