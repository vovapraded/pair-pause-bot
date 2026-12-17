"""Local dialogue windows, explicit Telegram replies and pooled BGE-M3 vectors."""

from itertools import groupby

import numpy as np

DIM = 1024
WINDOW = 15 * 60
SELF, PARENT, REPLY, NEAR, SECOND = 10, 9, 7, 4, 2


def initialize(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS history_replies (
            child INTEGER PRIMARY KEY, parent INTEGER NOT NULL CHECK(parent>0 AND parent<child));
        CREATE INDEX IF NOT EXISTS history_parent ON history_replies(parent);
        CREATE TABLE IF NOT EXISTS dialogue_context (
            anchor INTEGER NOT NULL, member INTEGER NOT NULL, weight INTEGER NOT NULL,
            PRIMARY KEY(anchor,member)) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS dialogue_member ON dialogue_context(member);
        CREATE TABLE IF NOT EXISTS dialogue_vectors (
            id INTEGER PRIMARY KEY, first_stamp INTEGER NOT NULL, last_stamp INTEGER NOT NULL,
            vec BLOB NOT NULL);
        CREATE TRIGGER IF NOT EXISTS dialogue_forget_vector AFTER DELETE ON bge_m3 BEGIN
            DELETE FROM dialogue_vectors WHERE id IN (SELECT anchor FROM dialogue_context WHERE member=old.id);
        END;
        CREATE TRIGGER IF NOT EXISTS dialogue_delete AFTER DELETE ON history BEGIN
            DELETE FROM dialogue_vectors WHERE id IN (SELECT anchor FROM dialogue_context WHERE member=old.id);
            DELETE FROM dialogue_context WHERE anchor=old.id OR member=old.id;
            DELETE FROM history_replies WHERE child=old.id OR parent=old.id;
        END;
    """)
    if not db.execute("SELECT 1 FROM state WHERE k='dialogue_v1'").fetchone():
        with db:
            rebuild(db)
            db.execute("INSERT OR IGNORE INTO state VALUES ('dialogue_v1',1)")


def _windows(turns, anchors=None):
    """Two preceding and two following turns, ordered by original time even after focus."""
    for i, (mid, stamp) in enumerate(turns):
        if anchors is not None and mid not in anchors:
            continue
        yield mid, mid, SELF
        for offset in (-2, -1, 1, 2):
            if 0 <= i + offset < len(turns):
                other, when = turns[i + offset]
                if abs(stamp - when) <= WINDOW:
                    yield mid, other, NEAR if abs(offset) == 1 else SECOND


def _replies(db, where="", args=()):
    for child, parent in db.execute(
        """SELECT r.child,r.parent FROM history_replies r
           JOIN history a ON a.id=r.child AND a.text!=''
           JOIN history b ON b.id=r.parent AND b.text!='' """ + where, args
    ):
        yield child, parent, PARENT
        yield parent, child, REPLY


def _insert(db, edges):
    db.executemany(
        """INSERT INTO dialogue_context VALUES(?,?,?) ON CONFLICT(anchor,member)
           DO UPDATE SET weight=MAX(weight,excluded.weight)""", edges,
    )


def _pooled(rows):
    """Weighted mean of unit vectors, correcting for the separate int8 scale of each source."""
    for anchor, group in groupby(rows, key=lambda r: r[0]):
        window = list(group)
        used = [r for r in window if r[3] is not None and len(r[3]) == DIM]
        if not used:
            continue
        stamps = [r[1] for r in window]
        matrix = np.frombuffer(b"".join(r[3] for r in used), dtype=np.int8).reshape(-1, DIM).astype(np.float32)
        weights = np.array([r[2] for r in used], dtype=np.float32)
        weights /= np.maximum(np.linalg.norm(matrix, axis=1), 1)
        result = np.einsum("i,ij->j", weights, matrix)
        scale = np.abs(result).max()
        if scale:
            vec = np.rint(result * (127 / scale)).astype(np.int8)
            yield anchor, min(stamps), max(stamps), vec.tobytes()


def _vectors(db, anchors=None):
    where, params = "", ()
    if anchors is None:
        db.execute("DELETE FROM dialogue_vectors")
    elif not anchors:
        return
    else:
        params = tuple(anchors)
        if len(params) > 500:
            for i in range(0, len(params), 500):
                _vectors(db, params[i:i + 500])
            return
        holes = ",".join("?" for _ in params)
        db.execute(f"DELETE FROM dialogue_vectors WHERE id IN ({holes})", params)
        where = f"WHERE c.anchor IN ({holes})"
    rows = db.execute(
        f"""SELECT c.anchor,h.stamp,c.weight,b.vec FROM dialogue_context c
            JOIN history h ON h.id=c.member LEFT JOIN bge_m3 b ON b.id=c.member
            {where} ORDER BY c.anchor""", params,
    )
    db.executemany("INSERT INTO dialogue_vectors VALUES(?,?,?,?)", _pooled(rows))


def _affected(db, members):
    return {r[0] for mid in members for r in db.execute(
        "SELECT anchor FROM dialogue_context WHERE member=?", (mid,)
    )}


def refresh_embeddings(db, members):
    _vectors(db, _affected(db, members))


def rebuild(db):
    """Build both local indexes in the caller's transaction, without calling a model."""
    db.execute("DELETE FROM dialogue_context")
    turns = db.execute("SELECT id,stamp FROM history WHERE text!='' ORDER BY stamp,id").fetchall()
    _insert(db, _windows(turns))
    _insert(db, _replies(db))
    _vectors(db)


def refresh(db, changed):
    """Repair windows on insertion, exclusion, late transcript or out-of-order import."""
    if len(changed) > 64:
        rebuild(db)
        return
    dirty = _affected(db, changed)
    for mid in changed:
        row = db.execute("SELECT stamp FROM history WHERE id=?", (mid,)).fetchone()
        if not row:
            continue
        stamp = row[0]
        # Two anchors on each side can change; two more turns supply their outer edges.
        before = db.execute(
            """SELECT id,stamp FROM history WHERE text!='' AND (stamp,id)<(?,?)
               ORDER BY stamp DESC,id DESC LIMIT 4""", (stamp, mid)
        ).fetchall()
        after = db.execute(
            """SELECT id,stamp FROM history WHERE text!='' AND (stamp,id)>=(?,?)
               ORDER BY stamp,id LIMIT 5""", (stamp, mid)
        ).fetchall()
        turns = [*reversed(before), *after]
        following = after[1:] if after and after[0][0] == mid else after
        affected = {mid, *(r[0] for r in before[:2]), *(r[0] for r in following[:2])}
        dirty.update(affected)
        db.execute("DELETE FROM dialogue_context WHERE member=?", (mid,))
        db.executemany("DELETE FROM dialogue_context WHERE anchor=?", ((i,) for i in affected))
        _insert(db, _windows(turns, affected))
        for anchor in affected:
            _insert(db, _replies(db, "WHERE r.child=? OR r.parent=?", (anchor, anchor)))
    _vectors(db, dirty | _affected(db, changed))


def record_reply(db, child, parent):
    if type(parent) is int and 0 < parent < child:
        added = db.execute("INSERT OR IGNORE INTO history_replies VALUES(?,?)", (child, parent)).rowcount
        if added:
            edges = list(_replies(db, "WHERE r.child=?", (child,)))
            if edges:
                _insert(db, edges)
                _vectors(db, (child, parent))


def thread(db, mid, start, end):
    """Return real reply targets (up to two levels) and the most recent direct replies."""
    parents = []
    current = mid
    for _ in range(2):
        parent = db.execute(
            """SELECT h.* FROM dialogue_context c JOIN searchable_history h ON h.id=c.member
               WHERE c.anchor=? AND c.weight=? AND h.stamp>=? AND h.stamp<? AND h.text!=''""",
            (current, PARENT, start, end),
        ).fetchone()
        if not parent:
            break
        parents.append(dict(parent))
        current = parent["id"]
    replies = db.execute(
        """SELECT h.* FROM dialogue_context c JOIN searchable_history h ON h.id=c.member
           WHERE c.anchor=? AND c.weight=? AND h.stamp>=? AND h.stamp<? AND h.text!=''
           ORDER BY h.stamp DESC,h.id DESC LIMIT 2""", (mid, REPLY, start, end)
    ).fetchall()
    return parents, [dict(r) for r in reversed(replies)]


def mark_replies(db, messages):
    """Keep provenance without introducing references outside the selected period."""
    by_id = {m["id"]: m for m in messages}
    ids = list(by_id)
    for i in range(0, len(ids), 500):
        batch = ids[i:i + 500]
        places = ",".join("?" for _ in batch)
        for child, parent in db.execute(
            f"SELECT child,parent FROM history_replies WHERE child IN ({places})", batch
        ):
            if parent in by_id:
                by_id[child]["reply_to_id"] = parent


def rank_context(db, hits, start, end, actor=None, limit=48):
    """Pool ranked source matches into their overlapping windows, filtering the centre only."""
    if not hits:
        return []
    # Each source contributes once. Two matches in a dialogue reinforce one another.
    # A reply to a hit outranks mere proximity but never becomes evidence by association.
    values = ",".join("(?,?)" for _ in hits)
    params = [v for i, mid in enumerate(hits) for v in (mid, 1.0 / (12 + i))]
    return [r[0] for r in db.execute(
        f"""WITH hits(id,score) AS (VALUES {values})
            SELECT c.anchor FROM hits
            JOIN dialogue_context c ON c.member=hits.id
            JOIN history h ON h.id=c.anchor
            WHERE h.stamp>=? AND h.stamp<? AND h.text!='' AND (? IS NULL OR h.actor=?)
            GROUP BY c.anchor HAVING MAX(c.anchor!=c.member)
                AND (COUNT(*)>1 OR ? IS NOT NULL OR MAX(c.weight)>=?)
            ORDER BY SUM(c.weight*hits.score) DESC,h.stamp DESC,c.anchor DESC LIMIT ?""",
        (*params, start, end, actor, actor, actor, REPLY, limit)
    )]
