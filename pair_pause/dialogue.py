"""Local dialogue windows, explicit Telegram replies and pooled BGE-M3 vectors."""

from itertools import groupby

import numpy as np

DIM = 1024
SELF, PARENT, REPLY = 20, 18, 14
NEIGHBOR_WEIGHTS = (8, 4, 3, 2, 1)
RADIUS = len(NEIGHBOR_WEIGHTS)
PARENT_DEPTH, REPLY_LIMIT = 3, 5
INDEX_VERSION = "dialogue_v3"


def archive_id(source, message_id):
    """Reserve the high bits for an archive. Live Telegram IDs stay unchanged."""
    if not (0 < source < 2**21 and 0 < message_id < 2**32):
        raise ValueError("Invalid archive or message ID")
    return (source << 32) | message_id


def source_id(mid):
    return mid >> 32


def initialize(db):
    db.executescript("""
        CREATE INDEX IF NOT EXISTS history_source_stamp ON history((id >> 32),stamp);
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
    if not db.execute("SELECT 1 FROM state WHERE k=?", (INDEX_VERSION,)).fetchone():
        with db:
            rebuild(db)
            db.execute("DELETE FROM state WHERE k IN ('dialogue_v1','dialogue_v2')")
            db.execute("INSERT OR IGNORE INTO state VALUES (?,1)", (INDEX_VERSION,))


def _windows(turns, anchors=None):
    """Use distance in nonempty messages, ordered by original time even after focus."""
    for i, (mid, _) in enumerate(turns):
        if anchors is not None and mid not in anchors:
            continue
        yield mid, mid, SELF
        for distance, weight in enumerate(NEIGHBOR_WEIGHTS, 1):
            if i >= distance:
                yield mid, turns[i - distance][0], weight
            if i + distance < len(turns):
                yield mid, turns[i + distance][0], weight


def _replies(db, where="", args=()):
    for child, parent in db.execute(
        """SELECT r.child,r.parent FROM history_replies r
           JOIN history a ON a.id=r.child AND a.text!=''
           JOIN history b ON b.id=r.parent AND b.text!='' AND (r.child >> 32)=(r.parent >> 32) """ + where, args
    ):
        yield child, parent, PARENT
        yield parent, child, REPLY


def _insert(db, edges):
    db.executemany(
        """INSERT INTO dialogue_context VALUES(?,?,?) ON CONFLICT(anchor,member)
           DO UPDATE SET weight=MAX(weight,excluded.weight)""", edges,
    )


def _pooled(rows, *, min_members=1):
    """Weighted mean of unit vectors, correcting for the separate int8 scale of each source."""
    for anchor, group in groupby(rows, key=lambda r: r[0]):
        window = list(group)
        if len(window) < min_members:
            continue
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


def search_vectors(db, start, end, actor):
    """Clip windows that straddle the requested dates without mixing in outside evidence."""
    yield from db.execute(
        """SELECT v.id,v.vec FROM dialogue_vectors v JOIN history h ON h.id=v.id
           WHERE v.first_stamp>=? AND v.last_stamp<? AND length(v.vec)=?
             AND (? IS NULL OR h.actor=?)""", (start, end, DIM, actor, actor)
    )
    rows = db.execute(
        """SELECT c.anchor,m.stamp,c.weight,b.vec FROM history h
           JOIN dialogue_vectors v ON v.id=h.id
           JOIN dialogue_context c ON c.anchor=h.id
           JOIN history m ON m.id=c.member LEFT JOIN bge_m3 b ON b.id=m.id
           WHERE h.stamp>=? AND h.stamp<? AND (? IS NULL OR h.actor=?)
             AND (v.first_stamp<? OR v.last_stamp>=?) AND m.stamp>=? AND m.stamp<?
           ORDER BY c.anchor""", (start, end, actor, actor, start, end, start, end)
    )
    # A lone centre is already covered by the individual-message ranking.
    for mid, _, _, vec in _pooled(rows, min_members=2):
        yield mid, vec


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
    turns = db.execute("SELECT id,stamp FROM history WHERE text!='' ORDER BY (id >> 32),stamp,id")
    for _, group in groupby(turns, key=lambda row: source_id(row[0])):
        _insert(db, _windows(list(group)))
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
        # Affected anchors need another full radius for their outer edges.
        before = db.execute(
            """SELECT id,stamp FROM history WHERE text!='' AND (id >> 32)=? AND (stamp,id)<(?,?)
               ORDER BY stamp DESC,id DESC LIMIT ?""", (source_id(mid), stamp, mid, 2 * RADIUS)
        ).fetchall()
        after = db.execute(
            """SELECT id,stamp FROM history WHERE text!='' AND (id >> 32)=? AND (stamp,id)>=(?,?)
               ORDER BY stamp,id LIMIT ?""", (source_id(mid), stamp, mid, 2 * RADIUS + 1)
        ).fetchall()
        turns = [*reversed(before), *after]
        following = after[1:] if after and after[0][0] == mid else after
        affected = {mid, *(r[0] for r in before[:RADIUS]), *(r[0] for r in following[:RADIUS])}
        dirty.update(affected)
        db.execute("DELETE FROM dialogue_context WHERE member=?", (mid,))
        db.executemany("DELETE FROM dialogue_context WHERE anchor=?", ((i,) for i in affected))
        _insert(db, _windows(turns, affected))
        for anchor in affected:
            _insert(db, _replies(db, "WHERE r.child=? OR r.parent=?", (anchor, anchor)))
    _vectors(db, dirty | _affected(db, changed))


def record_reply(db, child, parent):
    if type(parent) is int and 0 < parent < child and source_id(child) == source_id(parent):
        added = db.execute("INSERT OR IGNORE INTO history_replies VALUES(?,?)", (child, parent)).rowcount
        if added:
            edges = list(_replies(db, "WHERE r.child=?", (child,)))
            if edges:
                _insert(db, edges)
                _vectors(db, (child, parent))


def thread(db, mid, start, end):
    """Return real reply targets and the most recent direct replies within the period."""
    parents = []
    current = mid
    for _ in range(PARENT_DEPTH):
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
           ORDER BY h.stamp DESC,h.id DESC LIMIT ?""", (mid, REPLY, start, end, REPLY_LIMIT)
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
            if parent in by_id and source_id(child) == source_id(parent):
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
