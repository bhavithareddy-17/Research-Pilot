"""Admin CLI for minting registration invite codes.

Usage:
    python -m app.auth.cli create-invite --label "beta" --max-uses 5 --days 30
"""

import argparse
import asyncio

from app.auth.service import create_invite_code
from app.db.session import dispose_engine, get_session_factory


async def _create_invite(label: str, max_uses: int, days: int | None) -> None:
    factory = get_session_factory()
    async with factory() as session:
        raw_code, invite = await create_invite_code(
            session,
            label=label,
            max_uses=max_uses,
            expires_in_days=days,
        )
    await dispose_engine()
    print(f"Invite code created (id={invite.id}, max_uses={invite.max_uses}):")
    print(raw_code)
    print("Store this code now; only its SHA-256 hash is saved in the database.")


def main() -> None:
    parser = argparse.ArgumentParser(description="ResearchPilot auth CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    create_cmd = subparsers.add_parser("create-invite", help="Create a registration invite code")
    create_cmd.add_argument("--label", default="", help="Optional label for tracking")
    create_cmd.add_argument("--max-uses", type=int, default=1, help="Maximum registrations allowed")
    create_cmd.add_argument(
        "--days",
        type=int,
        default=30,
        help="Days until expiration (use 0 for no expiration)",
    )

    args = parser.parse_args()
    if args.command == "create-invite":
        days = None if args.days == 0 else args.days
        asyncio.run(_create_invite(args.label, args.max_uses, days))


if __name__ == "__main__":
    main()
