"""Compatibility entry; use the Notebook to supply --config to the shared workflow."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from sae_concept_workflow import Workflow, main, normalize_config, read_status

if __name__ == '__main__':
    main()
