import logging

from . import alerts

if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s.%(funcName)s:%(lineno)d %(message)s")
    logging.getLogger("pair_pause.history").setLevel(logging.INFO)
    alerts.install()
    try:
        from .bot import main

        main()
    except Exception as exc:
        logging.getLogger("pair_pause.startup").error("Bot stopped (%s)", type(exc).__name__)
        raise SystemExit(1) from None
