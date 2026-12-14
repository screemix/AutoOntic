"""``python -m src.ontodisco.chunking.audit``: the C1-C10 criteria audit (see ``criteria``)."""

import sys

from src.ontodisco.chunking.audit.criteria import main
from src.ontodisco.logging_config import configure_logging

configure_logging()
sys.exit(main())
