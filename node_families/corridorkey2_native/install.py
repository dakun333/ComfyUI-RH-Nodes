"""Optional Manager hook: check existing dependencies, never run pip."""
import json
from host_dependencies import dependencies

if __name__ == "__main__":
    print(json.dumps(dependencies(), indent=2), flush=True)
