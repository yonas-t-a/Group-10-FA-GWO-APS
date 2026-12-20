"""One transactional journal per assignment. Only a parent process writes."""

import gzip
import json
import os
import sqlite3
import tempfile
from pathlib import Path

from experiments.tuning_plan import POLICY, key
from src.utils.records import pack


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data if isinstance(data, bytes) else pack(data).encode())
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def validate(job, row):
    if any(row.get(k) != v for k, v in job.items()):
        raise ValueError("Trial identity, owner or configuration mismatch")
    q = row["queries"]
    if not (
        0 <= q <= job["budget"]
        and row["remaining"] == job["budget"] - q
        and sum(row["query_phases"].values()) == q
        and q + row["cache_hits"] + row["refused_rows"] == row["requested_rows"]
        and row["verification_rows"] >= 1
        and row["status"] != "error"
        and not row["error"]
        and job["structural"] == (row["status"] == "structural_infeasibility")
        and job["cohort"] == "development"
        and row["success_pct"] <= row["validity_pct"]
        and row["returned"] in (0, 1)
    ):
        raise ValueError("Inconsistent trial or execution error")


def verified(path):
    blob = json.loads(gzip.decompress(path.read_bytes()))
    if blob.pop("sha256") != key(blob):
        raise ValueError("Checkpoint checksum mismatch")
    return blob


def merge(jobs, snapshots, *, allow_replay=False):
    by_id = {r["trial_id"]: r for r in jobs}
    if len(by_id) != len(jobs):
        raise ValueError("Duplicate assignment")
    rows = {}
    for snapshot in snapshots:
        for row in snapshot["rows"]:
            uid = row["trial_id"]
            if uid not in by_id:
                raise ValueError("Unknown trial")
            validate(by_id[uid], row)
            if uid in rows:
                if allow_replay and rows[uid] == row:
                    continue
                raise ValueError("Duplicate or conflicting row")
            rows[uid] = row
    return rows, sorted(by_id.keys() - rows.keys())


class Store:
    def __init__(self, folder, jobs):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.plan = key(jobs)
        self.jobs = {r["trial_id"]: r for r in jobs}
        if len(jobs) != len(self.jobs):
            raise ValueError("Duplicate trial")
        self.db = sqlite3.connect(self.folder / "trials.db")
        self.db.executescript(
            """
        PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS assignment (id TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS trials (id TEXT PRIMARY KEY, attempts INTEGER DEFAULT 0,
            state TEXT DEFAULT 'pending', record TEXT, error TEXT);
        CREATE TABLE IF NOT EXISTS events (id TEXT, action TEXT, at TEXT DEFAULT CURRENT_TIMESTAMP);
        """
        )
        with self.db:
            existing = self.db.execute("SELECT id FROM assignment").fetchone()
            if existing and existing[0] != self.plan:
                raise ValueError("Incompatible assignment")
            self.db.execute("INSERT OR IGNORE INTO assignment VALUES (?)", (self.plan,))
            self.db.executemany(
                "INSERT OR IGNORE INTO trials(id) VALUES (?)", [(u,) for u in self.jobs]
            )
            self.db.execute(
                "INSERT INTO events(id,action) SELECT id,'interrupted' FROM trials WHERE state='running'"
            )
            self.db.execute(
                "UPDATE trials SET state='interrupted' WHERE state='running'"
            )
        self.restore()

    def restore(self):
        for file in sorted(self.folder.glob("snapshot-*.gz"), reverse=True):
            try:
                blob = verified(file)
            except (ValueError, EOFError, OSError):
                continue
            if blob["plan"] != self.plan:
                raise ValueError("Incompatible snapshot")
            with self.db:
                for row in blob["rows"]:
                    uid = row["trial_id"]
                    validate(self.jobs[uid], row)
                    prev = self.db.execute(
                        "SELECT record FROM trials WHERE id=?", (uid,)
                    ).fetchone()[0]
                    if prev and json.loads(prev) != row:
                        raise ValueError("Conflicting checkpoint")
                    if not prev:
                        self.db.execute(
                            "UPDATE trials SET state='done',record=? WHERE id=?",
                            (pack(row), uid),
                        )
            break

    def pending(self):
        return [
            self.jobs[u]
            for u, in self.db.execute(
                "SELECT id FROM trials WHERE state IN ('pending','interrupted','error') AND attempts<? ORDER BY rowid",
                (POLICY["max_attempts"],),
            )
        ]

    def begin(self, uid):
        with self.db:
            n = self.db.execute(
                "UPDATE trials SET state='running',attempts=attempts+1 WHERE id=? AND state IN ('pending','interrupted','error') AND attempts<?",
                (uid, POLICY["max_attempts"]),
            ).rowcount
            if n != 1:
                raise ValueError("Unavailable trial")

    def commit(self, uid, row):
        validate(self.jobs[uid], row)
        with self.db:
            if (
                self.db.execute(
                    "UPDATE trials SET state='done',record=? WHERE id=? AND state='running'",
                    (pack(row), uid),
                ).rowcount
                != 1
            ):
                raise ValueError("Duplicate completion")

    def fail(self, uid, error):
        with self.db:
            self.db.execute(
                "UPDATE trials SET state='error',error=? WHERE id=? AND state='running'",
                (str(error)[:1200], uid),
            )
            self.db.execute("INSERT INTO events(id,action) VALUES (?, 'error')", (uid,))

    def snapshot(self):
        records = [
            json.loads(r)
            for r, in self.db.execute(
                "SELECT record FROM trials WHERE state='done' ORDER BY id"
            )
        ]
        states = self.db.execute(
            "SELECT id,state,attempts,error FROM trials ORDER BY id"
        ).fetchall()
        blob = json.loads(pack(dict(plan=self.plan, rows=records, states=states)))
        checksum = key(blob)
        path = self.folder / f"snapshot-{len(records):06d}-{checksum[:12]}.json.gz"
        if not path.exists():
            atomic(
                path,
                gzip.compress(
                    pack(blob | {"sha256": checksum}).encode(), compresslevel=3
                ),
            )
        if verified(path) != blob:
            raise ValueError("Read-back verification failed")
        return path
