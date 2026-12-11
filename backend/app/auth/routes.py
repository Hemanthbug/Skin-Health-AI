from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import service
from app.database import get_db
from app.users.models import User
from app.users.schemas import TokenResponse, UserCreate, UserLogin, UserOut

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


@router.post(
    "/signup",
    response_model=TokenResponse,
    status_code=201,
    summary="Register a new user account",
)
async def signup(
    payload: UserCreate,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    return await service.signup(payload, db)


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Login and receive a JWT access token",
)
async def login(
    payload: UserLogin,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    return await service.login(payload, db)


@router.get(
    "/me",
    response_model=UserOut,
    summary="Get the currently authenticated user",
)
async def me(
    current_user: User = Depends(service.get_current_user),
) -> UserOut:
    return UserOut.model_validate(current_user)
