import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import numpy as np

from pair_pause import dialogue
from pair_pause.history import ALL_TIME, History, source_quotes
from pair_pause.import_replies import load, manifest
from pair_pause.memory import Memory
from pair_pause.semantic import DIM, SemanticIndex, nearest


def vector(axis, magnitude=127):
    v = np.zeros(DIM, dtype=np.int8)
    v[axis] = magnitude
    return v


class DialogueTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = SimpleNamespace(chat=-123, zone=ZoneInfo("Europe/Moscow"), names=("Солнышко", "Котик"))
        self.mem = Memory(self.root / "test.sqlite3", self.cfg.chat)
        self.db = self.mem.db
        self.addCleanup(self.db.close)
        self.history = History(self.cfg, self.mem, AsyncMock())

    def add(self, mid, stamp, body, actor="A", parent=None):
        self.mem.add_message(mid, actor, stamp, body, stamp, reply_to=parent)

    def edges(self):
        return {tuple(r) for r in self.db.execute("SELECT * FROM dialogue_context")}

    def vectors(self):
        return dict(self.db.execute("SELECT id,vec FROM dialogue_vectors"))

    def seed(self, *values):
        with self.db:
            self.db.executemany("INSERT INTO bge_m3 VALUES(?,?)", ((i, v.tobytes()) for i, v in values))
            dialogue.refresh_embeddings(self.db, [i for i, _ in values])

    def test_interleaved_archives_keep_their_own_ids_context_replies_and_vectors(self):
        first = dialogue.archive_id(1, 1)
        second = dialogue.archive_id(1, 2)
        other = dialogue.archive_id(2, 1)
        self.add(1, 100, "Группа")
        self.add(first, 100, "Керамика")
        self.add(other, 101, "Гитара", parent=first)
        self.add(second, 102, "Хочу попробовать", "B", first)
        self.seed((1, vector(1)), (first, vector(2)), (other, vector(3)), (second, vector(4)))
        self.add(2, 101, "В группе", parent=1)
        edges, vectors = self.edges(), self.vectors()
        self.assertTrue(all(dialogue.source_id(a) == dialogue.source_id(b) for a, b, _ in edges))
        self.assertIn((second, first, dialogue.PARENT), edges)
        self.assertEqual(dict(self.db.execute("SELECT * FROM history_replies")), {second: first, 2: 1})
        self.assertEqual(set(np.flatnonzero(np.frombuffer(vectors[first], dtype=np.int8))), {2, 4})
        self.assertEqual(self.mem.history_hits(*ALL_TIME, "керамика"), [first])
        self.assertEqual(self.mem.history_count(*ALL_TIME), 5)
        self.assertEqual([r["id"] for r in self.mem.history_context(1, *ALL_TIME)], [1, 2])
        rows = self.mem.history_context(second, *ALL_TIME, window_seconds=None)
        self.assertEqual([r["id"] for r in rows], [first, second])
        answer = self.history.personal_messages(rows, *ALL_TIME, 220)[1]
        self.assertEqual(answer["archive"], 1)
        self.assertEqual(answer["reply_chain"], [{"actor": "A", "text": "Керамика"}])
        self.cfg.chat = -100123456
        quotes = source_quotes(self.cfg, rows)
        self.assertIn("архив 1", quotes)
        self.assertNotIn("t.me", quotes)
        self.assertIn("t.me/c/123456/1", source_quotes(self.cfg, self.mem.history_context(1, *ALL_TIME)))
        with self.db:
            dialogue.rebuild(self.db)
        self.assertEqual(self.edges(), edges)
        self.assertEqual(self.vectors(), vectors)

    def test_archive_ids_reject_overflow_and_the_live_namespace(self):
        for source, mid in ((0, 1), (1, 0), (1, 2**32), (2**21, 1)):
            with self.assertRaises(ValueError):
                dialogue.archive_id(source, mid)

    def test_existing_database_upgrade_preserves_vectors_and_covers_unembedded_rows(self):
        self.add(1, 100, "Я люблю походы")
        self.add(2, 200, "Да", "B")
        self.add(3, 5000, "Дождь", "B")
        self.seed((1, vector(1)))
        with self.db:
            self.db.execute("UPDATE state SET k='dialogue_v1' WHERE k=?", (dialogue.INDEX_VERSION,))
            self.db.execute("DELETE FROM dialogue_context")
            self.db.execute("DELETE FROM dialogue_vectors")
        other = Memory(self.mem.path, -123)
        other.db.close()
        self.assertEqual(self.db.execute("SELECT vec FROM bge_m3").fetchone()[0], vector(1).tobytes())
        self.assertEqual({a for a, b, w in self.edges() if a == b}, {1, 2, 3})
        self.assertEqual(set(self.vectors()), {1, 2, 3})
        self.assertTrue(self.mem.state(dialogue.INDEX_VERSION))
        with patch.object(dialogue, "rebuild") as rebuild:
            dialogue.initialize(self.db)
            rebuild.assert_not_called()
        self.assertEqual(self.mem.history_hits(*ALL_TIME, "Дождь"), [3])

    def test_incremental_repair_matches_full_rebuild_with_late_and_excluded_messages(self):
        for i in [3, 8, 1, 2, 5, 6, 9, 4, 7]:
            self.add(i, i // 2, "Тема", parent=1 if i == 9 else None)
        self.seed(*[(i, vector(i)) for i in range(1, 10)])
        self.add(10, 3000, "Новый разговор", "B", 3)
        self.mem.exclude_message(3, "A", 1, 4000)
        self.mem.add_message(5, "A", 2, "Уточнение", 5000, edited_at=5000)
        edges, vectors = self.edges(), self.vectors()
        self.assertFalse(any(3 in (a, b) for a, b, _ in edges))
        self.assertFalse(any(v[3] or v[5] for v in vectors.values()))
        self.assertIn((9, 1, dialogue.PARENT), edges)
        self.assertIn((1, 9, dialogue.REPLY), edges)
        self.assertIn((10, 9, dialogue.NEIGHBOR_WEIGHTS[0]), edges)
        with self.db:
            dialogue.rebuild(self.db)
        self.assertEqual(self.edges(), edges)
        self.assertEqual(self.vectors(), vectors)

    def test_middle_insertion_and_exclusion_repair_all_five_neighbours_on_each_side(self):
        for mid in range(1, 30):
            if mid != 15:
                self.add(mid, mid * 3600, "Тема", parent=2 if mid == 17 else None)
        self.seed(*[(i, vector(i)) for i in range(1, 30) if i != 15])
        self.add(15, 15 * 3600, "Дополнение")
        for exclude in (False, True):
            if exclude:
                self.mem.exclude_message(13, "A", 13 * 3600, 40 * 3600)
            edges, vectors = self.edges(), self.vectors()
            with self.db:
                dialogue.rebuild(self.db)
            self.assertEqual(self.edges(), edges)
            self.assertEqual(self.vectors(), vectors)

    async def test_five_neighbours_across_days_have_decreasing_weight_and_no_citable_metadata(self):
        for mid in range(1, 14):
            self.add(mid, mid * 86400, {2: "Кофемолка", 7: "Да, давно хочу"}.get(mid, str(mid)),
                     "B" if mid == 7 else "A")
        self.seed(*[(mid, vector(mid)) for mid in range(1, 14)])
        self.assertEqual(await self.history.candidates(["кофемолка"], *ALL_TIME, actor="B"), [7])
        weights = {b: w for a, b, w in self.edges() if a == 7}
        self.assertEqual(set(weights), set(range(2, 13)))
        pooled = self.vectors()[7]
        for distance in range(1, 6):
            self.assertEqual(weights[7 - distance], weights[7 + distance])
            self.assertGreater(pooled[7 + distance - 1], pooled[7 + distance])
        self.assertEqual((pooled[1], pooled[13]), (0, 0))
        rows = self.mem.history_context(7, *ALL_TIME, radius=0)
        msg, = self.history.personal_messages(rows, *ALL_TIME, 220)
        self.assertEqual([r["text"] for r in msg["before"]], ["Кофемолка", "3", "4", "5", "6"])
        self.assertEqual([r["text"] for r in msg["after"]], ["8", "9", "10", "11", "12"])
        self.assertTrue(all(set(r) == {"actor", "text"} for r in msg["before"] + msg["after"]))
        msg, = self.history.personal_messages(rows, 6 * 86400, 9 * 86400, 550)
        self.assertEqual([r["text"] for r in msg["before"] + msg["after"]], ["6", "8"])
        clipped = dict(dialogue.search_vectors(self.db, 6 * 86400, 9 * 86400, "B"))
        self.assertEqual(set(clipped), {7})
        self.assertEqual(set(np.flatnonzero(np.frombuffer(clipped[7], dtype=np.int8))), {6, 7, 8})
        self.assertEqual(self.vectors()[7], pooled)

    def test_three_parents_and_last_five_replies_are_unique_and_limited_to_period(self):
        for mid in range(1, 12):
            self.add(mid, mid * 86400, str(mid), parent=min(mid - 1, 5) if mid > 1 else None)
        rows = self.mem.history_context(5, *ALL_TIME, radius=0)
        msg, = self.history.personal_messages(rows, *ALL_TIME, 220)
        self.assertEqual([r["text"] for r in msg["reply_chain"]], ["4", "3", "2"])
        self.assertEqual([r["text"] for r in msg["replies"]], ["7", "8", "9", "10", "11"])
        self.assertTrue(all(set(r) == {"actor", "text"} for r in msg["reply_chain"] + msg["replies"]))
        self.assertEqual([r["text"] for r in msg["before"] + msg["after"]], ["1", "6"])
        bounded, = self.history.personal_messages(rows, 4 * 86400, 9 * 86400, 550)
        self.assertEqual([r["text"] for r in bounded["reply_chain"]], ["4"])
        self.assertEqual([r["text"] for r in bounded["replies"]], ["6", "7", "8"])
        self.assertNotIn("before", bounded)
        self.assertNotIn("after", bounded)

    async def test_reply_found_by_other_speakers_words_but_only_target_can_be_cited(self):
        self.add(1, 2, "Как насчёт астрономии?", "A")
        self.add(2, 6000, "Пойдёшь на лекцию?", "A", 1)
        self.add(3, 18000, "Да, давно хочу!", "B", 2)
        self.assertEqual(self.mem.history_hits(*ALL_TIME, "лекцию", actor="B"), [])
        self.assertEqual(await self.history.candidates(["лекцию"], *ALL_TIME, actor="B"), [3])
        self.assertEqual(await self.history.candidates(["лекцию"], 6001, 20000, actor="B"), [])
        rows = self.mem.history_context(3, *ALL_TIME, radius=0)
        msg, = self.history.personal_messages(rows, *ALL_TIME, 220)
        self.assertEqual([r["text"] for r in msg["reply_chain"]], ["Пойдёшь на лекцию?", "Как насчёт астрономии?"])
        self.assertNotIn("id", msg["reply_chain"][0])
        limited, = self.history.personal_messages(rows, 5999, 20000, 220)
        self.assertEqual(len(limited["reply_chain"]), 1)
        found = await self.history.retrieve(["астрономии"], *ALL_TIME, {"question": "Что решили?"}, None)
        self.assertEqual([r["id"] for r in found], [1, 2, 3])
        dialogue.mark_replies(self.db, found)
        self.assertEqual(found[2]["reply_to_id"], 2)

    async def test_dual_ranking_reuses_query_and_separates_dates_and_authors(self):
        self.add(1, 100, "Напомнить про настольный теннис?")
        self.add(2, 5000, "Да", "B", 1)
        self.add(3, 10000, "Да", "B")
        self.seed((1, vector(0, 1)), (2, vector(1)), (3, vector(1)))
        query = vector(0)[None, :]
        self.assertEqual(nearest(self.mem.path, *ALL_TIME, query, actor="B"), [[3, 2]])
        with patch("pair_pause.semantic.embed", new_callable=AsyncMock, return_value=query) as embed:
            index = SemanticIndex(SimpleNamespace(semantic_search=True), self.mem, AsyncMock())
            hits = await index.search(["спорт"], *ALL_TIME, actor="B", context=True)
            embed.assert_awaited_once()
        self.assertEqual(hits, [[3, 2], [2, 3]])
        # Unit normalization gives the parent full weight, even at magnitude 1.
        # The centre and its next neighbour point along the same axis.
        expected = round(127 * dialogue.PARENT / (dialogue.SELF + dialogue.NEIGHBOR_WEIGHTS[0]))
        self.assertEqual(self.vectors()[2][0], expected)
        self.assertEqual(nearest(self.mem.path, 200, 6000, query, actor="B", context=True), [[2]])
        self.mem.add_message(1, "A", 100, "Теперь шахматы", 20000, edited_at=20000)
        self.assertEqual(self.vectors()[2][0], 0)
        with patch("pair_pause.semantic.embed", new_callable=AsyncMock, return_value=vector(2)[None, :]):
            await index.index(index.pending())
        self.assertEqual(self.vectors()[2][2], expected)
        self.assertEqual(self.vectors()[2][0], 0)

    def test_reply_archive_contains_only_numbers_and_requires_verified_endpoints(self):
        block = ('<div class="message default clearfix" id="message{}">'
                 '<div class="pull_right date details" title="12 December 2026, 11:22:33"></div>'
                 '<div class="from_name">Имя{}</div><div class="text">Личный текст</div>{}</div>')
        def reply(mid):
            return f'<div class="reply_to details">In reply to <a href="#go_to_message{mid}">...</a></div>'

        page = "".join(block.format(i, i % 2, reply(1) if i > 19 else "") for i in range(1, 23))
        (self.root / "messages.html").write_text(page, encoding="utf-8")
        data = manifest(self.root, self.cfg.zone)
        self.assertNotIn("Имя", str(data))
        self.assertNotIn("Личный", str(data))
        for mid, sender, stamp in data["anchors"][:21]:
            self.add(mid, stamp + int(mid == 21), "Тема", "AB"[sender])
        with self.assertRaises(ValueError):
            load(self.db, -555, data, check=False)
        load(self.db, -123, data, check=True)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM history_replies").fetchone()[0], 0)
        for _ in range(2):
            load(self.db, -123, data, check=False)
            self.assertEqual(dict(self.db.execute("SELECT * FROM history_replies")), {20: 1})
            self.assertIn((20, 1, dialogue.PARENT), self.edges())
        with self.assertRaises(ValueError):
            load(self.db, -123, {**data, "links": [(20, 2)]}, check=False)
        self.assertIn((20, 1, dialogue.PARENT), self.edges())
