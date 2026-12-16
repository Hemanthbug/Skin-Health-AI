"""Set an existing account's role from the command line.

The website never lets anyone make themselves an admin, so the first admin is
created here, on the machine that holds the database:

    venv/bin/python scripts/set_user_role.py you@example.com admin

After that, admins manage roles in the app (Admin page).
"""
import argparse
import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # relative DATABASE_URL paths in .env resolve at the project root
sys.path.insert(0, str(ROOT / "backend"))

from sqlalchemy import select  # noqa: E402

from app.database import AsyncSessionLocal, init_db  # noqa: E402
from app.users.models import User  # noqa: E402
import app.prediction.models  # noqa: E402,F401  (tables referenced by init_db)
import app.environment.models  # noqa: E402,F401
import app.care_team.models  # noqa: E402,F401


async def main(email: str, role: str) -> int:
    await init_db()  # adds the role columns to an older database if needed
    async with AsyncSessionLocal() as db:
        user = (await db.execute(select(User).where(User.email == email.lower()))).scalar_one_or_none()
        if user is None:
            print(f"No account with that email. Sign up in the app first, then run this again.")
            return 1
        user.role = role
        user.clinician_status = "approved" if role == "clinician" else None
        await db.commit()
        print(f"Account {user.id} is now: {role}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("email")
    parser.add_argument("role", choices=["patient", "clinician", "admin"])
    args = parser.parse_args()
    sys.exit(asyncio.run(main(args.email, args.role)))
