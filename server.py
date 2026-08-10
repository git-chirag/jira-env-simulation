"""Small executable wrapper around the FastAPI server entry point.

Keeping startup here lets users run ``python server.py`` while all application
logic remains importable and testable in ``server.app``.
"""

from server.app import main


if __name__ == "__main__":
    main()
