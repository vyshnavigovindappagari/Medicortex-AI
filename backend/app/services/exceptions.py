"""Domain exception hierarchy for service-layer error handling."""


class ServiceError(Exception):
    """Base domain exception raised by backend services."""


class NotFoundError(ServiceError):
    """Raised when a requested entity does not exist."""


class ConflictError(ServiceError):
    """Raised on uniqueness or state conflicts (e.g. duplicate username/email)."""


class DomainValidationError(ServiceError):
    """Raised when business or clinical temporal invariants are violated."""


class AuthenticationError(ServiceError):
    """Raised when user credentials are invalid."""


class InactiveAccountError(ServiceError):
    """Raised when an inactive user attempts to authenticate or access APIs."""
