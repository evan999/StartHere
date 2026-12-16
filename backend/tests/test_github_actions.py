from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "backend-tests.yml"

def _load_workflow() -> dict:
    assert WORKFLOW_PATH.is_file(), f"Workflow file not found at {WORKFLOW_PATH}"
    return yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))

def test_workflow_triggers_on_push_and_pr():
    workflow = _load_workflow()
    triggers = workflow.get(True) or workflow.get("on")
    assert triggers is not None
    assert "push" in triggers
    assert "main" in triggers["pull_request"]["branches"]

def test_workflow_uses_read_only_permissions():
    workflow = _load_workflow()
    permissions = workflow.get("permissions", {})
    assert permissions.get("contents") == "read"

def test_workflow_runs_pytest_in_backend():
    workflow = _load_workflow()
    job = workflow["jobs"]["pytest"]
    assert job["defaults"]["run"]["working-directory"] == "backend"

    steps = job["steps"]
    pytest_steps = [s for s in steps if "pytest" in s.get("run", "")]
    assert len(pytest_steps) == 1
    assert pytest_steps[0].get("continue-on-error") is not True

def test_workflow_runs_bun_tests():
    workflow = _load_workflow()
    job = workflow["jobs"]["bun-tests"]
    steps = job["steps"]

    bun_setup = [s for s in steps if s.get("uses", "").startswith("oven-sh/setup-bun")]
    assert len(bun_setup) == 1

    bun_test_steps = [s for s in steps if "bun test" in s.get("run", "")]
    assert len(bun_test_steps) == 1
    assert bun_test_steps[0].get("continue-on-error") is not True

