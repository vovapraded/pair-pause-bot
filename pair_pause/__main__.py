import logging

from . import alerts

if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    alerts.install()
    try:
        from .bot import main

        main()
    except Exception as exc:
        logging.getLogger("pair_pause.startup").error("Bot stopped (%s)", type(exc).__name__)
        raise SystemExit(1) from None
