"""Recorded market data: one file per 5-minute window, shared by the live app
(which records it) and rl/ (which replays it).

    window.py    -- the on-disk window format (gzipped columnar JSON)
    r2_store.py  -- where window files live: Cloudflare R2, or a local folder
    dataset.py   -- load windows and split them chronologically
"""
