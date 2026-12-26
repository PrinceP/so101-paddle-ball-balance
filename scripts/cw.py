"""Shared Cyberwave client setup for the push/mirror scripts (reads .env)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
TASK = "361e489e-d538-467b-9382-e6a60bf7041c"
ENVIRONMENT = "2aa2bbab-04e8-4582-9b04-57572b289f60"
ARM_TWIN = "a0f9c958-5f56-4ed9-ac75-a2e7d0bd2636"
BALL_TWIN = "e181ac5b-8475-4c7b-9789-918da1b56431"


def clients():
    load_dotenv(ROOT / ".env")
    os.environ.setdefault("CYBERWAVE_BASE_URL", os.environ["CYBERWAVE_API_BASE_URL"])
    from cyberwave import Cyberwave
    from cyberwave.rl_tasks import RLTaskClient

    cw = Cyberwave()
    return cw, RLTaskClient(cw)
