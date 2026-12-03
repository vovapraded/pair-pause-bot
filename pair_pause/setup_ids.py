"""Display group and sender IDs only when a person explicitly sends /pair_id."""

import logging
import os

from telegram.ext import Application, CommandHandler, filters


async def show(update, context):
    message = update.message
    if message and message.from_user and not message.sender_chat and not message.from_user.is_bot:
        print(f"GROUP_ID={message.chat_id}  PERSON_ID={message.from_user.id}", flush=True)


def main():
    logging.disable(logging.WARNING)
    app = Application.builder().token(os.environ["TELEGRAM_BOT_TOKEN"]).build()
    app.add_handler(CommandHandler("pair_id", show, filters=filters.ChatType.GROUPS))
    print("По очереди отправьте /pair_id@имя_бота в своей группе. Для выхода нажмите Ctrl+C.", flush=True)
    app.run_polling(allowed_updates=["message"])


if __name__ == "__main__":
    main()
