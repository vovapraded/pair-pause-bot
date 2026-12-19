import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import httpx

from pair_pause.analysis import InvalidAnswer
from pair_pause.dialogue import archive_id
from pair_pause.history import ALL_TIME, History
from pair_pause.memory import Memory

ZONE = ZoneInfo("Europe/Moscow")
DAY = date(2026, 12, 10)
START = int(datetime(2026, 12, 1, tzinfo=ZONE).timestamp())


class QuestionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = NS(chat=-100123456, names=("Солнце", "Луна"), zone=ZONE)
        self.db = Memory(Path(tmp.name) / "test.db", self.cfg.chat)
        self.addCleanup(self.db.db.close)
        self.ai = AsyncMock()
        self.history = History(self.cfg, self.db, self.ai)

    def add(self, mid, text, seconds=0, actor="A"):
        ts = START + seconds
        self.db.add_message(mid, actor, ts, text, ts)

    async def test_chat_needs_neither_history_nor_citations(self):
        self.ai.call.return_value = {"answer": "Можно обсудить <границы> & согласие."}
        result = await self.history.ask("Расскажи про секс", DAY, "B")
        self.assertIn("&lt;границы&gt; &amp;", result)
        self.assertNotIn("анекдот", self.ai.call.await_args.args[0].casefold())
        self.assertNotIn("messages", self.ai.call.await_args.args[1])
        self.ai.call.side_effect = [{"mode": "chat"}, {"answer": "Продолжение"}]
        result = await self.history.ask("А подробнее?", DAY, "B", previous="Уточните границы")
        self.assertIn("Продолжение", result)
        self.assertIn("previous_answer", self.ai.call.await_args.args[1])

    async def test_gift_uses_other_person_and_detects_later_purchase(self):
        self.add(1, "Хочу нож для сыра", actor="B")
        self.add(2, "Давно мечтаю лепить из глины", 20)
        self.add(3, "Я уже купила глину", 6000)
        self.ai.call.side_effect = [
            {"mode": "recommend", "target": "A"},
            {"points": [{"text": "Уже есть глина", "id": 3, "quote": "купила глину"}],
             "inference": "Возможно, ей всё ещё интересно лепить.", "advice": "Подарить <занятие>."},
        ]
        result = await self.history.ask("Что подарить Солнцу на НГ?", DAY, "B")
        messages = self.ai.call.await_args.args[1]["messages"]
        self.assertEqual([row["id"] for row in messages], [2, 3])
        self.assertIn("123456/3", result)
        self.assertIn("Предположение", result)
        self.assertIn("&lt;занятие&gt;", result)

    async def test_self_recommendations_keep_the_asker_even_in_reply_to_partner(self):
        self.add(1, "Обожаю театр.")
        self.add(2, "Хочу выучить испанский.", 10, "B")
        self.add(3, "Хочу подарить тебе курс испанского.", 20)
        self.add(4, "Тебе советую разговорный клуб.", 30)
        self.history.semantic.search = AsyncMock(return_value=[[1]])
        for question, mode in (
            ("Что себе подарить на Новый год до 5000 рублей?", "chat"),
            ("Что мне подарить себе из техники?", "preferences"),
            ("Подбери подарок для себя", "recommend"),
        ):
            with self.subTest(question=question):
                self.ai.call.side_effect = [
                    {"mode": mode, "target": "B"},
                    {"points": [{"quote": "Обожаю театр", "id": 1}], "advice": "Билет"},
                ]
                answer = await self.history.ask(question, DAY, "A", reply_id=2)
                payload = self.ai.call.await_args.args[1]
                self.assertEqual((payload["mode"], payload["target"]), ("recommend", "A"))
                self.assertEqual(self.history.semantic.search.await_args.kwargs["actor"], "A")
                self.assertEqual([m["id"] for m in payload["messages"]], [1])
                self.assertIn("Билет", answer)
                self.assertIn("«Обожаю театр.»", answer)

    async def test_self_gift_fallback_excludes_suggestions_to_the_partner(self):
        self.add(1, "Хочу подарить тебе лыжи")
        self.add(2, "Давно мечтаю о велосипеде", 20)
        self.ai.call.side_effect = httpx.ReadTimeout("timeout")
        answer = await self.history.ask("Что подарить себе?", DAY, "A", reply_id=1)
        self.ai.call.assert_awaited_once()
        self.assertIn("велосипеде", answer)
        self.assertNotIn("лыжи", answer)

    async def test_self_gift_can_use_a_short_reference_to_a_large_archive_id(self):
        self.cfg.names = ("Солнышко", "Котик")
        self.add(1, "Хочу себе скейтборд")
        self.add(archive_id(3, 1), "Хочу себе телескоп <Марс>!", 10, "B")
        self.ai.call.return_value = {"advice": [
            {"ref": "m1", "idea": "Телескоп", "why": "Для наблюдений за Луной."},
            {"ref": "m1", "idea": "Карта неба", "why": "Поможет найти планеты."},
        ]}
        answer = await self.history.ask("что подарить себе на нг", DAY, "B")
        self.ai.call.assert_awaited_once()
        message, = self.ai.call.await_args.args[1]["messages"]
        self.assertEqual(message["ref"], "m1")
        self.assertEqual(message["actor"], "B")
        self.assertIn("Карта неба", answer)
        self.assertEqual(answer.count("«Хочу себе телескоп &lt;Марс&gt;!»"), 1)
        self.assertIn("архив 3", answer)
        self.assertNotIn("скейтборд", answer)
        self.assertNotIn("t.me", answer)

    async def test_invalid_gift_response_uses_wishes_outside_the_sample(self):
        self.cfg.names = ("Солнышко", "Котик")
        self.history.candidates = AsyncMock(return_value=[])
        for i in range(1, 120):
            body = "Давно хочу себе телескоп" if i == 42 else "Очень хочу подарить подарок"
            self.add(i, body, i, "B")
        self.add(120, "Мечтаю о поездке", 120, "A")
        self.add(121, "Хочу себе мольберт", 121, "B")
        self.add(122, "Уже купил мольберт", 122, "B")
        self.add(123, "[Переслано] Хочу себе ролики", 123, "B")
        self.ai.call.side_effect = InvalidAnswer("private model output")
        with self.assertLogs("pair_pause.history", level="INFO") as logs:
            answer = await self.history.ask("что подарить себе на нг", DAY, "B")
        self.assertEqual(self.ai.call.await_count, 2)
        self.assertIn(42, [r["id"] for r in self.ai.call.await_args.args[1]["messages"]])
        self.assertEqual([r.levelname for r in logs.records], ["INFO", "WARNING"])
        self.assertIn("attempt=2", logs.output[-1])
        self.assertIn("reason=unclassified", logs.output[-1])
        self.assertIn("fallback=wishes", logs.output[-1])
        for secret in ("private model output", "телескоп", "подарить", "ролики"):
            self.assertNotIn(secret, " ".join(logs.output))
        self.assertIn("«Давно хочу себе телескоп»", answer)
        self.assertIn("123456/42", answer)
        for text in ("поездке", "мольберт", "ролики", "без привязки"):
            self.assertNotIn(text, answer)

    async def test_gift_retry_logs_only_the_reason_and_accepts_a_verified_revision(self):
        self.add(archive_id(2, 1024), "Мечтаю о телескопе")
        self.add(2, "Хочу лыжи", 1, "B")
        valid = {"ref": "m1", "idea": "Телескоп", "why": "Увидишь кратеры."}
        self.ai.call.side_effect = [
            {"advice": [valid, {"ref": "private-ref", "idea": "Лыжи", "why": "Снег."}]},
            {"advice": [valid]},
        ]
        with self.assertLogs("pair_pause.history", level="INFO") as logs:
            answer = await self.history.ask("что подарить себе на нг", DAY, "A")
        self.assertIn("Увидишь кратеры.", answer)
        self.assertNotIn("Лыжи", answer)
        self.assertEqual([r.levelname for r in logs.records], ["INFO", "INFO"])
        for detail in ("stage=recommend", "step=evidence", "reason=unknown_gift_reference", "attempt=1"):
            self.assertIn(detail, logs.output[0])
        self.assertIn("recovered", logs.output[1])
        self.assertIn("attempt=2", logs.output[1])
        for secret in ("private-ref", "телескоп", "кратеры", "подарить", str(archive_id(2, 1024))):
            self.assertNotIn(secret, " ".join(logs.output))

    async def test_gift_fallback_rereads_changes_and_stays_within_the_period(self):
        self.add(1, "Хочу себе велосипед")
        self.add(2, "Хочу себе телескоп", 86400)
        self.add(3, "Мечтаю о поездке", 86401, "B")

        def respond(instruction, payload, limit):
            if "messages" not in payload:
                return {"mode": "recommend", "start": "2026-12-02"}
            self.add(4, "Уже купил телескоп", 86402)
            raise httpx.ReadTimeout("timeout")

        self.ai.call.side_effect = respond
        answer = await self.history.ask("Что подарить себе по сообщениям со 2 декабря?", DAY, "A")
        self.assertIn("без привязки", answer)
        for word in ("велосипед", "телескоп", "поездке"):
            self.assertNotIn(word, answer)

    async def test_gift_reference_cannot_survive_a_concurrent_edit(self):
        mid = archive_id(1, 50)
        self.add(mid, "Хочу себе телескоп")

        def edit(instruction, payload, limit):
            self.db.add_message(mid, "A", START, "Уже купил телескоп", START + 20, edited_at=START + 20)
            return {"advice": [{"ref": "m1", "idea": "Телескоп", "why": "Для наблюдений."}]}

        self.ai.call.side_effect = edit
        answer = await self.history.ask("Что подарить себе?", DAY, "A")
        self.assertIn("переписка изменилась", answer)
        self.assertNotIn("телескоп", answer.casefold())

    async def test_self_gift_separates_personal_wishes_from_unrelated_questions(self):
        self.cfg.names = ("Солнышко", "Котик")
        self.add(1, "Может, на выходных сходим на выставку?", actor="B")
        self.add(2, "Я подумываю о занятиях вокалом", 86400)
        self.add(3, "А хотела бы начать весной", 86410, "B")
        self.add(4, "Да, узнаю расписание", 86420)
        self.add(5, "Хочу себе походный рюкзак", 2 * 86400, "B")
        self.history.semantic.search = AsyncMock(return_value=[[1, 3, 5]])
        good = {"id": 5, "quote": "походный рюкзак"}
        self.ai.call.side_effect = [
            {"points": [good, {"id": 3, "quote": "хотела бы"}], "advice": "Абонемент на выставки"},
            {"points": [good], "advice": "Лёгкий рюкзак"},
        ]
        answer = await self.history.ask("Что подарить себе на НГ?", DAY, "B")
        payload = self.ai.call.await_args.args[1]
        self.assertEqual([m["id"] for m in payload["messages"]], [5])
        self.assertIn("Лёгкий рюкзак", answer)
        self.assertNotIn("выстав", answer)
        self.assertNotIn("хотела", answer)

    async def test_wish_includes_neighbours_across_gaps_without_extra_timestamps(self):
        self.cfg.names = ("Котик", "Солнышко")
        self.add(1, "Люблю море", actor="A")
        self.add(2, "Как насчёт урока живописи?", 5000, "A")
        self.add(3, "Я бы хотела попробовать акварель", 5001, "B")
        self.add(4, "Акварель или масло?", 5002, "A")
        self.add(5, "Точно акварель", 5003, "B")
        self.add(6, "Другая тема", 12000, "A")
        self.ai.call.return_value = {
            "points": [{"id": 3, "quote": "попробовать акварель"}], "advice": "Набор акварели",
        }
        answer = await self.history.ask("Что подарить себе?", DAY, "B")
        message, = self.ai.call.await_args.args[1]["messages"]
        self.assertEqual(message["id"], 3)
        self.assertEqual(message["before"], [
            {"actor": "A", "text": "Люблю море"}, {"actor": "A", "text": "Как насчёт урока живописи?"},
        ])
        self.assertEqual([m["actor"] for m in message["after"]], ["A", "B", "A"])
        self.assertIn("Точно акварель", message["after"][1]["text"])
        self.assertIn("Набор акварели", answer)
        self.assertNotIn("масло", answer)

    async def test_questions_do_not_crowd_an_older_wish_out_of_the_sample(self):
        self.cfg.names = ("Солнышко", "Котик")
        for i in range(1, 151):
            text = "Хотел бы научиться вязать тёплые шарфы" if i == 42 else "А хотела бы на ярмарку"
            self.add(i, text, i * 3600, "B")
        self.ai.call.return_value = {"points": [{"id": 42, "quote": "вязать"}], "advice": "Набор для вязания"}
        answer = await self.history.ask("Что подарить себе?", DAY, "B")
        self.assertIn("Набор для вязания", answer)
        self.assertIn("123456/42", answer)

    async def test_self_gift_cannot_use_an_update_or_a_neighbour_as_evidence(self):
        self.cfg.names = ("Солнышко", "Котик")
        self.add(1, "Хочу себе мольберт", actor="B")
        self.add(2, "Мечтаю о поездке в горы", 5)
        self.add(3, "Уже купил мольберт", 8000, "B")
        for mid, quote in ((2, "о поездке"), (3, "купил мольберт")):
            with self.subTest(mid=mid):
                self.ai.call.return_value = {"points": [{"id": mid, "quote": quote}], "advice": "Неверная идея"}
                answer = await self.history.ask("Что подарить себе?", DAY, "B")
                payload = self.ai.call.await_args.args[1]
                self.assertEqual([m["id"] for m in payload["updates"]], [3])
                self.assertEqual([m["id"] for m in payload["messages"]], [1])
                self.assertIn("без привязки", answer)
                self.assertNotIn("Неверная идея", answer)
                self.assertNotIn(quote, answer)

    async def test_wrong_form_of_address_is_retried_without_changing_quotes(self):
        self.cfg.names = ("Солнышко", "Котик")
        for actor, right, wrong in (("A", "мечтала", "мечтал"), ("B", "мечтал", "мечтала")):
            with self.subTest(actor=actor):
                mid = 1 if actor == "A" else 2
                self.add(mid, "Давно мечтаю о подзорной трубе", actor=actor)
                point = {"id": mid, "quote": "мечтаю"}
                self.ai.call.side_effect = [
                    {"points": [point], "advice": f"Труба — ты давно {wrong} о ней."},
                    {"points": [point], "advice": f"Труба — ты давно {right} о ней."},
                ]
                answer = await self.history.ask("Что себе подарить?", DAY, actor)
                self.assertIn(f"ты давно {right} о ней", answer)
                self.assertIn("«Давно мечтаю о подзорной трубе»", answer)

    async def test_preferences_do_not_cite_an_implicit_question_or_a_context_turn(self):
        self.cfg.names = ("Солнышко", "Котик")
        self.add(1, "Я хотела бы выучить финский")
        self.add(2, "А хотел бы взять пару уроков", 20)
        self.add(3, "Обожаю иностранные языки", 30, "B")
        self.ai.call.side_effect = [
            {"mode": "preferences"},
            {"points": [{"id": 1, "quote": "финский"}, {"id": 2, "quote": "пару уроков"},
                        {"id": 3, "quote": "языки"}]},
        ]
        result = await self.history.ask("Что хочет Солнышко?", DAY, "B")
        self.assertIn("финский", result)
        self.assertNotIn("уроков", result)
        self.assertNotIn("языки", result)

    async def test_self_gift_without_own_history_does_not_borrow_partners_wishes(self):
        self.add(1, "Мечтаю о поездке в горы.", actor="B")
        self.ai.call.return_value = {"points": [], "advice": "Настольная игра"}
        result = await self.history.ask("Что подарить себе?", DAY, "A")
        self.assertEqual(self.ai.call.await_args.args[1]["messages"], [])
        self.assertIn("Общая идея", result)

    async def test_unavailable_model_keeps_general_ideas_separate_from_invalid_wishes(self):
        self.add(1, "Давно хочу велосипед")
        self.add(2, "Уже купил велосипед", 10)
        self.add(3, "Не хочу ролики", 20)
        self.add(4, "Мечтаю о поездке", 30, "B")
        self.ai.call.side_effect = httpx.ConnectError("unavailable")
        for question in ("Что себе подарить на Новый год?", "Что мне подарить себе на НГ?"):
            result = await self.history.ask(question, DAY, "A")
            self.assertIn("без привязки к переписке", result)
            for fragment in ("велосипед", "ролики", "поездке"):
                self.assertNotIn(fragment, result)

    async def test_explicit_search_period_still_uses_planner(self):
        self.add(1, "Давно мечтаю о велосипеде")
        self.add(2, "Хочу телескоп", 86400)
        self.ai.call.side_effect = [
            {"mode": "recommend", "start": "2026-12-02", "target": "B"},
            {"points": [{"id": 2, "quote": "Хочу телескоп"}], "advice": "Телескоп"},
        ]
        await self.history.ask("Что подарить себе по сообщениям со 2 декабря?", DAY, "A")
        self.assertEqual(self.ai.call.await_count, 2)
        self.assertEqual([m["id"] for m in self.ai.call.await_args.args[1]["messages"]], [2])

    async def test_reflexive_pronoun_does_not_override_partner_or_joint_gift(self):
        self.add(1, "Обожаю театр.")
        self.add(2, "Хочу выучить испанский.", 10, "B")
        for question, target in (
            ("Что мне подарить ей, если она уже всё себе купила?", "A"),
            ("Что нам подарить себе на двоих?", None),
        ):
            with self.subTest(question=question):
                self.ai.call.side_effect = [
                    {"mode": "recommend", "target": "A"},
                    {"points": [], "advice": "Билеты в театр"},
                ]
                await self.history.ask(question, DAY, "B")
                self.assertEqual(self.ai.call.await_args.args[1]["target"], target)

    async def test_self_gift_drops_recommendation_if_its_source_changed(self):
        self.add(1, "Хочу велосипед.")

        def answer(prompt, payload, limit):
            if "messages" not in payload:
                return {"mode": "recommend"}
            self.db.add_message(1, "A", START, "Уже купил велосипед.", START + 10, edited_at=START + 10)
            return {"points": [{"text": "Мечта", "quote": "Хочу велосипед", "id": 1}], "advice": "Велосипед"}

        self.ai.call.side_effect = answer
        result = await self.history.ask("Что подарить себе?", DAY, "A")
        self.assertIn("переписка изменилась", result)
        self.assertNotIn("велосипед", result.casefold())

    async def test_unverified_personalization_is_not_a_fact(self):
        self.ai.call.side_effect = [
            {"mode": "recommend"}, {"points": [], "inference": "Любит горы", "advice": "Узнай про поход."}
        ]
        result = await self.history.ask("Придумай свидание", DAY, "A")
        self.assertNotIn("Любит горы", result)
        self.assertIn("Общая идея", result)

    async def test_question_about_fear_is_not_a_list_of_wishes(self):
        self.add(1, "Иногда боюсь просить о помощи.")
        self.add(2, "Скажи, что тебе нужно.", 10, "B")
        self.ai.call.side_effect = [
            {"mode": "preferences", "target": "A"},
            {"points": [{"text": "Речь шла о просьбе о помощи.", "id": 1, "quote": "боюсь просить"}],
             "inference": "Возможно, это зависит от ситуации."},
        ]
        result = await self.history.ask("Как считаешь, Солнце боится говорить о своих желаниях?", DAY, "B")
        payload = self.ai.call.await_args.args[1]
        self.assertEqual(payload["mode"], "relationship")
        self.assertEqual({row["actor"] for row in payload["messages"]}, {"A", "B"})
        self.assertTrue(result.startswith("<b>Предположение</b>"))
        self.assertIn("123456/1", result)

    async def test_joke_uses_names_without_search_and_preserves_dialogue(self):
        self.add(1, "Личное сообщение")
        self.ai.call.return_value = {"answer": "— <Солнце>?\n— Луна!"}
        result = await self.history.ask("Расскажи анекдот про наши отношения", DAY, "A")
        self.ai.call.assert_awaited_once()
        self.assertIn("анекдот", self.ai.call.await_args.args[0].casefold())
        payload = self.ai.call.await_args.args[1]
        self.assertEqual(payload["names"], {"A": "Солнце", "B": "Луна"})
        self.assertNotIn("messages", payload)
        self.assertEqual(result, "— &lt;Солнце&gt;?\n— Луна!")

    async def test_joint_ideas_use_both_peoples_interests(self):
        self.add(1, "Обожаю театр.")
        self.add(2, "Люблю гулять.", 10000, "B")
        self.ai.call.side_effect = [
            {"mode": "chat", "target": "B"},
            {"points": [{"text": "Луна любит прогулки.", "id": 2, "quote": "Люблю гулять"}],
             "advice": [{"idea": "Прогулка до театра", "why": "Луна любит гулять."},
                        {"idea": "Театр теней", "why": "Солнце любит театр."}]},
        ]
        result = await self.history.ask("Предложи идеи, чем нам заняться", DAY, "A")
        payload = self.ai.call.await_args.args[1]
        self.assertEqual(payload["mode"], "recommend")
        self.assertEqual({row["actor"] for row in payload["messages"]}, {"A", "B"})
        self.assertIn("1. Прогулка до театра — Луна любит гулять.\n2. Театр теней", result)

    async def test_conflict_advice_stays_within_the_local_day_and_includes_both_sides(self):
        self.add(1, "Вчера поссорились из-за отпуска", 9 * 86400 - 1)
        self.add(2, "Ты опять задержался.", 9 * 86400)
        self.add(3, "Автобус не пришёл.", 9 * 86400 + 10, "B")
        self.add(4, "Мечтаю о поездке", 10 * 86400)
        self.ai.call.side_effect = [
            {"mode": "recommend", "target": "A"},
            {"points": [{"text": "Солнце чувствует себя забытым.", "id": 2, "quote": "задержался"}],
             "advice": ["Договоритесь о коротком сообщении.", "Назначьте запасное время."],
             "phrase": "Мне важно <знать>, когда тебя ждать.", "inference": "Это из-за отпуска."},
        ]
        result = await self.history.ask("Дай совет по сегодняшнему конфликту", DAY, "A")
        payload = self.ai.call.await_args.args[1]
        self.assertEqual(payload["mode"], "advice")
        self.assertEqual((payload["reader"], payload["partner"]), ("Солнце", "Луна"))
        self.assertEqual([row["id"] for row in payload["messages"]], [2, 3])
        self.assertIn("123456/2", result)
        self.assertNotIn("чувствует себя забытым", result)
        self.assertIn("коротком сообщении", result)
        self.assertIn("Мне важно &lt;знать&gt;", result)
        self.assertNotIn("из-за отпуска", result)
        self.assertNotIn("из 2 сообщений", result)

    async def test_resolution_retrieves_the_exchange_instead_of_unrelated_wishes(self):
        self.add(1, "Делим расходы поровну?")
        self.add(2, "А можно пропорционально доходам?", 10, "B")
        for i in range(3, 110):
            self.add(i, "Давно мечтаю о лодке.", 10000 + i)
        self.ai.call.side_effect = [
            {"mode": "relationship", "queries": ["расходы", "доходы"]},
            {"points": [{"text": "Есть идея делить поровну.", "id": 1, "quote": "поровну"}],
             "advice": "Сравните оба варианта на примере одной покупки."},
        ]
        result = await self.history.ask("Предложи способы решения нашего конфликта о тратах", DAY, "B")
        payload = self.ai.call.await_args.args[1]
        self.assertEqual(payload["mode"], "advice")
        self.assertEqual([row["id"] for row in payload["messages"]], [1, 2])
        self.assertIn("оба варианта", result)

    async def test_no_conflict_evidence_allows_only_general_advice(self):
        self.ai.call.side_effect = [
            {"mode": "advice"},
            {"points": [], "inference": "Это из-за денег", "advice": "Сначала уточните предмет спора."},
        ]
        result = await self.history.ask("Дай совет по нашему конфликту", DAY, "B")
        self.assertIn("Общая идея", result)
        self.assertNotIn("из-за денег", result)

    async def test_call_time_uses_every_message_deduplicates_and_excludes_proposals(self):
        for i in range(300):
            self.add(i + 1, "Давай созвонимся в 18:00?", i)
        self.add(301, "Не созвонились в 19:00", 400)
        self.add(302, "Созвонились с мамой в 10:30", 600)
        for day in range(3):
            ts = day * 86400 + 21 * 3600
            self.add(310 + day * 2, "Мы созвонились в 21:00", ts)
            self.add(311 + day * 2, "Спасибо за звонок", ts + 900, "B")
        self.add(327, "Звоню", 4 * 86400 + 23 * 3600)
        result = await self.history.ask("Во сколько мы обычно созваниваемся?", DAY, "B")
        self.ai.call.assert_not_awaited()
        self.assertIn("21–22 ч (3)", result)
        self.assertIn("эпизодов — 3", result)
        self.assertIn("309", result)
        self.assertIn("23–00 ч (1)", result)
        self.assertNotIn("18–19", result)
        self.assertIn("123456/310", result)

    async def test_calls_after_midnight_and_no_confirmation(self):
        self.add(1, "Созвонились в 10:30", 200)
        self.add(2, "Звоню", 86400)
        self.add(3, "Давай созвонимся", 86405)
        self.ai.call.return_value = {"mode": "calls", "start": "2026-12-02"}
        result = await self.history.ask("Во сколько созваниваемся с декабря?", DAY, "A")
        self.assertIn("определить", result)
        self.assertIn("эпизодов — 0", result)
        self.assertIn("00–01", result)

    async def test_first_zoom_link_sets_episode_time_and_source_even_across_midnight(self):
        url = "https://yandex.zoom.us/j/123456789"
        self.add(10, "Мы созвонились в 21:00", 23 * 3600 + 50 * 60)
        self.add(11, url, 86390, "B")
        self.add(12, url, 86410)
        self.add(13, "Созвонились в 00:01", 86460)
        self.add(14, "Спасибо за звонок", 86400 + 15 * 60)
        self.add(15, "Давай сюда? " + url + "?pwd=example", 2 * 86400 + 90)
        answer = await self.history.ask("Во сколько мы обычно созваниваемся?", DAY, "B")
        self.ai.call.assert_not_awaited()
        self.assertIn("23–00 ч (1), 00–01 ч (1)", answer)
        self.assertIn("первой ссылки Zoom", answer)
        self.assertIn("эпизодов — 2, с оценкой времени — 2", answer)
        self.assertIn("123456/11", answer)
        self.assertIn("123456/15", answer)
        self.assertNotIn("21–22", answer)
        self.assertNotIn(url, answer)
        self.assertNotIn("pwd", answer)

    async def test_zoom_only_counts_exact_host_and_numeric_meetings_within_period(self):
        url = "https://yandex.zoom.us/j/123"
        self.add(1, url, 86399)
        for i, bad in enumerate((
            "https://zoom.us/j/123", "https://notyandex.zoom.us/j/123",
            "https://yandex.zoom.us.example/j/123", "https://yandex.zoom.us/j/abc",
            url + "abc", url + "/extra", "https://example.org/?url=" + url,
        )):
            self.add(i + 2, bad, 86400 + i * 3600)
        self.add(archive_id(1, 80), "Ссылка (" + url + ").", 86400 + 19 * 3600, "B")
        self.add(20, url, 2 * 86400)
        self.ai.call.return_value = {"mode": "calls", "start": "2026-12-02", "end": "2026-12-02"}
        answer = await self.history.ask("Во сколько созванивались 2 декабря?", DAY, "A")
        self.assertIn("упоминаний — 1", answer)
        self.assertIn("19–20 ч (1)", answer)
        self.assertIn("архив 1 · 02.12 19:00", answer)
        self.assertNotIn("t.me", answer)

    async def test_zoom_supersedes_agreement_even_with_later_follow_up(self):
        self.add(1, "Созвонимся?")
        self.add(2, "Да", 10, actor="B")
        self.add(3, "https://yandex.zoom.us/j/123", 1200)
        self.add(4, "Спасибо за звонок", 3000)
        answer = await self.history.ask("Во сколько мы обычно созваниваемся?", DAY, "B")
        self.assertIn("00–01 ч (1)", answer)
        self.assertNotIn("договорённости", answer)

    async def test_agreement_and_gap_are_a_separate_estimate_not_a_call(self):
        for i, reply in enumerate(("Давай!", "Нет", "Да, но через час", "Не могу", "Ок?")):
            t = i * 86400 + 22 * 3600
            self.add(10*i + 1, "Созвонимся?", t)
            self.add(10*i + 2, reply, t + 40, actor="B")
            self.add(10*i + 3, "До завтра", t + 1200)
        answer = await self.history.ask("Во сколько мы обычно созваниваемся?", DAY, "B")
        self.assertIn("22–23 ч (1)", answer)
        self.assertIn("эпизодов — 0", answer)
        self.assertIn("не доказывает", answer)
        self.assertIn("123456/2", answer)

    async def test_agreement_requires_a_reply_in_the_same_chat(self):
        self.add(1, "Созвонимся?")
        self.add(archive_id(1, 1), "Да", 10, actor="B")
        self.add(3, "До завтра", 1200)
        question = "Во сколько мы обычно созваниваемся?"
        self.assertNotIn("Таких эпизодов", await self.history.ask(question, DAY, "A"))
        self.add(2, "Хорошо", 15, actor="B")
        self.add(archive_id(1, 2), "Другая тема", 20)
        answer = await self.history.ask(question, DAY, "A")
        self.assertIn("Таких эпизодов — 1", answer)
        self.assertIn("123456/2", answer)

    async def test_forwarded_archive_text_is_not_a_personal_wish(self):
        forwarded = archive_id(1, 1)
        self.add(forwarded, "[Переслано] Хочу себе велосипед")
        self.add(2, "Давно мечтаю о телескопе", 20)
        self.history.semantic.search = AsyncMock(return_value=[[forwarded]])
        self.ai.call.return_value = {"points": [{"id": 2, "quote": "мечтаю о телескопе"}], "advice": "Телескоп"}
        await self.history.ask("Что себе подарить?", DAY, "A")
        messages = self.ai.call.await_args.args[1]["messages"]
        self.assertEqual([m["id"] for m in messages], [2])

    async def test_old_wishes_do_not_require_proof_of_absence_of_purchase(self):
        self.add(1, "Давно хочу попробовать гончарное дело")
        self.ai.call.side_effect = [
            {"mode": "lookup", "target": "A"},
            {"points": [{"id": 1, "quote": "Давно хочу", "text": "Хотелось попробовать керамику."}],
             "inference": "Не знаю, получилось ли."},
        ]
        answer = await self.history.ask("Что Солнце давно хочет, но пока себе не купила?", DAY, "B")
        self.assertEqual(self.ai.call.await_args.args[1]["mode"], "preferences")
        self.assertIn("Не знаю", answer)

    async def test_mentions_counts_whole_words_not_search_top_k(self):
        self.ai.call.return_value = {"mode": "mentions", "term": "чай"}
        for i in range(150):
            self.add(i + 1, "Чай, чай!", i)
        self.add(200, "чайник")
        result = await self.history.ask("Сколько сообщений со словом чай?", DAY, "A")
        self.assertIn("«чай» — 150", result)

    async def test_trends_use_whole_period_metrics_and_identify_examples(self):
        for i in range(1000):
            self.add(i + 1, "Ты опять обиделась из-за планов" if i == 251 else "Дела", i * 700)
        self.ai.call.side_effect = [
            {"mode": "relationship"},
            {"points": [{"text": "Звучала обида", "quote": "обиделась", "id": 252}],
             "inference": "Возможно, накопилась усталость."},
        ]
        answer = await self.history.ask("Какие у нас причины ссор?", DAY, "B")
        payload = self.ai.call.await_args.args[1]
        self.assertEqual(sum(m["messages"] for m in payload["metrics"]), 1000)
        self.assertEqual(len(payload["metrics"]), 2)
        self.assertTrue({1, 252, 1000}.issubset({m["id"] for m in payload["messages"]}))
        self.assertIn("из 1000", answer)
        self.assertIn("время и планы (1)", answer)
        self.assertIn("Предположение", answer)

    async def test_month_comparison_survives_two_unknown_citations_and_counts_every_day(self):
        begin = -11 * 86400  # 20 November at local midnight
        self.add(1, "До периода", begin - 1)
        for i in range(150):
            self.add(i + 2, "Первая часть", begin + i)
        for i in range(300):
            self.add(i + 152, "Вторая часть", 4 * 86400 + i, "B")
        self.add(452, "После периода", 19 * 86400)
        self.ai.call.return_value = {
            "points": [{"id": 99999, "text": "Домысел", "quote": "Вторая часть"}],
            "inference": "Недостоверный вывод",
        }
        with self.assertLogs("pair_pause.history", "INFO") as logs:
            answer = await self.history.ask("Как изменилось наше общение за последний месяц?", date(2026, 12, 19), "B")
        self.assertEqual(self.ai.call.await_count, 2)
        self.assertIn("unknown_citation_id", " ".join(logs.output))
        payload = self.ai.call.await_args.args[1]
        self.assertIn("revision", payload)
        self.assertEqual(payload["mode"], "relationship")
        self.assertEqual([m["messages"] for m in payload["metrics"]], [150, 300])
        self.assertLess(len(payload["messages"]), 450)
        self.assertEqual({m["text"] for m in payload["messages"]}, {"Первая часть", "Вторая часть"})
        for part in ("20.11.2026–04.12.2026", "05.12.2026–19.12.2026", "Солнце — 150",
                     "Луна — 300", "10 → 20", "на 100,0% больше"):
            self.assertIn(part, answer)
        for part in ("Домысел", "Недостоверный", "Не удалось", "t.me"):
            self.assertNotIn(part, answer)

    async def test_comparison_maps_short_ids_and_reply_links_back_to_verified_sources(self):
        first = archive_id(1, 56789)
        self.add(first, "Как насчёт прогулки?", -8 * 86400)
        self.db.add_message(first + 1, "B", START - 8 * 86400 + 10, "Давай", START, reply_to=first)
        self.add(501, "Пойдём в музей?", 6 * 86400)
        self.ai.call.return_value = {
            "points": [{"id": 1, "quote": "прогулки", "text": "Предложение погулять."},
                       {"id": 3, "quote": "музей", "text": "Появилась идея сходить в музей."}],
            "inference": "В обоих отрывках есть идеи для встреч.",
        }
        answer = await self.history.ask("Как изменилось наше общение за последний месяц?", DAY, "A", reply_id=501)
        self.ai.call.assert_awaited_once()
        messages = self.ai.call.await_args.args[1]["messages"]
        self.assertEqual(self.ai.call.await_args.args[1]["reply_to"]["id"], 3)
        self.assertEqual([m["id"] for m in messages], [1, 2, 3])
        self.assertEqual(messages[1]["reply_to_id"], 1)
        self.assertIn("Предположение", answer)
        self.assertIn("архив 1 · 23.11", answer)
        self.assertIn("123456/501", answer)
        self.assertIn("3 из 3", answer)

    async def test_comparison_retries_when_both_examples_come_from_the_same_half(self):
        self.add(7, "Книга", -10 * 86400)
        self.add(8, "Фильм", -9 * 86400)
        self.add(9, "Музей", 0)
        points = [{"id": i, "quote": text, "text": text} for i, text in enumerate(("Книга", "Фильм", "Музей"), 1)]
        self.ai.call.side_effect = [
            {"points": points[:2], "inference": "Неверное сравнение"},
            {"points": points[1:], "inference": "Встречаются разные идеи."},
        ]
        answer = await self.history.ask("Как изменилось наше общение?", DAY, "B")
        self.assertIn("revision", self.ai.call.await_args.args[1])
        self.assertNotIn("Неверное сравнение", answer)
        self.assertIn("123456/9", answer)

    async def test_comparison_without_evidence_or_model_only_shows_local_metrics(self):
        self.add(101, "Книга", -10 * 86400)
        self.add(102, "Фильм", 10)
        for response in ({"points": [], "inference": "Домысел"}, httpx.ReadTimeout("offline")):
            self.ai.call.side_effect = [response]
            answer = await self.history.ask("Что изменилось в нашей переписке за последние 30 дней?", DAY, "B")
            self.assertIn("Активность", answer)
            self.assertIn("столько же", answer)
            self.assertNotIn("Домысел", answer)
            self.assertNotIn("Фильм", answer)

    async def test_comparison_drops_edited_evidence_after_resolving_short_ids(self):
        self.add(55, "Книга", -10 * 86400)
        self.add(99, "Фильм", 10)

        def edit_before_reply(prompt, payload, limit):
            self.db.add_message(99, "A", START + 10, "Выставка", START + 30, edited_at=START + 30)
            return {"points": [{"id": 1, "quote": "Книга", "text": "Книга"},
                               {"id": 2, "quote": "Фильм", "text": "Фильм"}],
                    "inference": "Стали обсуждать кино."}

        self.ai.call.side_effect = edit_before_reply
        answer = await self.history.ask("Как изменилось наше общение за последний месяц?", DAY, "A")
        self.assertIn("изменилась", answer)
        self.assertNotIn("Фильм", answer)
        self.assertNotIn("кино", answer)

    async def test_comparison_does_not_infer_trends_from_one_half(self):
        self.add(1, "Только сегодня", 9 * 86400)
        answer = await self.history.ask("Как изменилось наше общение за последнюю неделю?", DAY, "B")
        self.assertIn("04.12.2026–06.12.2026 · сообщений — 0", answer)
        self.assertIn("07.12.2026–10.12.2026 · сообщений — 1", answer)
        self.assertIn("Для сравнения", answer)
        self.assertNotIn("%", answer)
        self.ai.call.assert_not_awaited()

    async def test_semantic_only_candidate_and_timeout_at_verification(self):
        self.add(1, "Встречаемся у дуба")
        for i in range(2, 112):
            self.add(i, "Облака", 10000 + i)
        self.history.semantic.search = AsyncMock(return_value=[[1]])
        self.ai.call.side_effect = [
            {"mode": "lookup"},
            {"points": [{"text": "У клёна", "id": 1, "quote": "у дуба"}]},
            httpx.ReadTimeout("timeout"),
        ]
        result = await self.history.ask("Где свидание?", DAY, "B")
        self.assertIn("у дуба", result)
        self.assertNotIn("клёна", result)
        self.assertIn("123456/1", result)

    async def test_fts_survives_offline_semantic_index(self):
        self.add(1, "Забронировали номер")
        self.history.semantic.search = AsyncMock(return_value=[])
        self.assertEqual(await self.history.candidates(["номер"], *ALL_TIME), [1])
