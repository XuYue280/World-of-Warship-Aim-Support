"""Entry point: ``python -m wows_aim``."""
from __future__ import annotations

import os

from . import config
from .capture import make_dpi_aware


def main() -> None:
    make_dpi_aware()
    cfg = config.load()
    if not os.path.exists(config.CONFIG_PATH):
        try:
            config.save(cfg)    # write defaults so the user can edit them
        except OSError:
            pass
    from .overlay import Overlay
    Overlay(cfg).run()


if __name__ == "__main__":
    main()
