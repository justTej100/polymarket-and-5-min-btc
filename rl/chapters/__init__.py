"""One module per chapter of Sutton & Barto (2nd ed.).

Every module exposes plain functions that take an env from rl.env and return
what they learned (values, a policy, per-episode returns), plus a main() that
trains on the toy env or on recorded windows:

    uv run python -m rl.chapters.ch06_td --env toy --episodes 5000
    uv run python -m rl.chapters.ch06_td --env market

Nothing here runs on import.
"""
