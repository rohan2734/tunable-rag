import logging
import sys

LOG_FILE = "app.log"

logging.basicConfig(
    level=logging.INFO,  # capture info and above
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),  # still see logs in terminal too
    ],
)