"""Package entry point: ``python -m fluid_sim ...`` -> headless CLI runner."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
