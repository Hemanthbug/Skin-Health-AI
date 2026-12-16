from fastapi import Depends, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.security import create_access_token, hash_password, verify_password
from app.database import get_db
from app.users.models import User
from app.users.schemas import TokenResponse, UserCreate, UserLogin, UserOut
from app.utils.exceptions import AppException, AuthException
from app.utils.logger import get_logger

logger = get_logger(__name__)

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")


# ── Signup ────────────────────────────────────────────────────────────────────

async def signup(payload: UserCreate, db: AsyncSession) -> TokenResponse:
    # Check email uniqueness
    result = await db.execute(select(User).where(User.email == payload.email.lower()))
    if result.scalar_one_or_none():
        raise AppException(
            "An account with this email already exists.",
            status_code=status.HTTP_409_CONFLICT,
        )

    user = User(
        name=payload.name,
        email=payload.email.lower(),
        hashed_password=hash_password(payload.password),
        role="patient",
        clinician_status="pending" if payload.request_clinician else None,
    )
    db.add(user)
    await db.flush()  # get the generated id before commit
    await db.refresh(user)

    token = create_access_token(user.id)
    logger.info("New user registered: id=%d email=%s", user.id, user.email)
    return TokenResponse(access_token=token, user=UserOut.model_validate(user))


# ── Login ─────────────────────────────────────────────────────────────────────

async def login(payload: UserLogin, db: AsyncSession) -> TokenResponse:
    result = await db.execute(select(User).where(User.email == payload.email.lower()))
    user = result.scalar_one_or_none()

    if not user or not verify_password(payload.password, user.hashed_password):
        raise AuthException("Incorrect email or password.")

    token = create_access_token(user.id)
    logger.info("User logged in: id=%d", user.id)
    return TokenResponse(access_token=token, user=UserOut.model_validate(user))


# ── Current user (JWT dependency) ─────────────────────────────────────────────

async def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    """FastAPI dependency — validates JWT and returns the User ORM object."""
    from app.auth.security import decode_access_token

    try:
        user_id = decode_access_token(token)
    except JWTError:
        raise AuthException("Invalid or expired token.")

    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if not user:
        raise AuthException("User account not found.")
    return user


# ── Role checks ───────────────────────────────────────────────────────────────

def require_roles(*roles: str):
    """Dependency that allows only users whose current database role is in `roles`.

    The role is read from the database on every request, not from the token, so
    a role change by an admin takes effect immediately.
    """
    async def checker(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role not in roles:
            raise AppException(
                "You do not have permission to do this.",
                status_code=status.HTTP_403_FORBIDDEN,
            )
        return current_user

    return checker
