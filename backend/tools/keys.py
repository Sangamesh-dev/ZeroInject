"""
Create the two API keys. Run this yourself; nothing in the API calls it.

    python -m tools.keys

It prints each key ONCE, for you to copy into your client, and the two hash lines for backend/.env.
The keys themselves are never written to a file and never leave your terminal. If you lose one,
run this again: it makes a new pair, and the old keys stop working once you replace the hashes.
"""
import hashlib
import secrets
import sys

BYTES = 32  # 256 bits, printed as 43 URL-safe characters
ROLES = ("CHAT", "ADMIN")


def main() -> int:
    if not sys.stdout.isatty():
        print("Refusing to print keys into a pipe or a file. Run this in a terminal.", file=sys.stderr)
        return 1
    made = {role: secrets.token_urlsafe(BYTES) for role in ROLES}
    print("Copy these keys now. They are not stored anywhere and will not be shown again.\n")
    for role, key in made.items():
        print(f"  {role} key: {key}")
    print("\nPut these lines in backend/.env (the hashes, not the keys):\n")
    for role, key in made.items():
        print(f"API_KEY_{role}_SHA256={hashlib.sha256(key.encode('utf-8')).hexdigest()}")
    print("\nThe chat key opens /api/analyze and /api/secure-chat; the admin key also opens"
          " /api/logs and /api/stats.\nNever commit a key, and never paste one into the frontend"
          " source: NovaCart takes the chat key from the\nVite dev server's environment, and the"
          " dashboard asks you for the admin key when it loads.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
