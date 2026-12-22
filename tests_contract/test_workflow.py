"""Checks of the GitHub Actions workflow, the CI requirements file and the README's Development section."""
import hashlib
import re
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
REQUIREMENTS = ROOT / "ci" / "requirements-vibe.txt"
README = ROOT / "README.md"
REQUIREMENTS_SHA256 = "0185de68b9da672ce062f01f835a3ed56c18cb49369dd20b1fee626ae04f1775"
HERMES_COMMIT = "364f6582025d4c9c85690e1030924699f175b02d"
PINS = {
    "actions/checkout": ("3d3c42e5aac5ba805825da76410c181273ba90b1", "v7.0.1"),
    "actions/setup-python": ("6d4fd22b20465ccc0f7354476588e8df7c9ca0e0", "v7.1.0"),
    "astral-sh/setup-uv": ("37802adc94f370d6bfd71619e3f0bf239e1f3b78", "v7.6.0"),
}
USES = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}$")
USES_LINE = re.compile(r"^\s*(?:- )?uses:\s")
PINNED_LINE = re.compile(r"^\s*(?:- )?uses: (\S+)@([0-9a-f]{40}) # (\S+)$")
FRESH_HOMES = [
    'T="$(mktemp -d)"',
    'export HERMES_HOME="$T/hermes-home" VIBE_HOME="$T/vibe-home" VIBE_TEST_DISABLE_KEYRING=1',
    'mkdir "$HERMES_HOME" "$VIBE_HOME"',
]
HERMES_TARGET = f'test "$(git -C "$GITHUB_WORKSPACE/hermes-agent" rev-parse HEAD)" = {HERMES_COMMIT}'
TEST_GATES = [
    "PYTHONPATH=$GITHUB_WORKSPACE/hermes-agent .venv-vibe/bin/python -B -m unittest discover -s . -p 'test_*.py' -v",
    "PYTHONPATH=$GITHUB_WORKSPACE/hermes-agent $GITHUB_WORKSPACE/hermes-agent/.venv/bin/python -B -m unittest"
    " discover -s . -p 'test_*.py' -v",
    "PYTHONPATH=.:$GITHUB_WORKSPACE/hermes-agent .venv-vibe/bin/python -B -m unittest discover -s tests_vibe"
    " -p 'test_*.py' -v",
    "PYTHONPATH=.:$GITHUB_WORKSPACE/hermes-agent $GITHUB_WORKSPACE/hermes-agent/.venv/bin/python -B -m unittest"
    " discover -s tests_hermes -p 'test_*.py' -v",
    "PYTHONPATH=.:$GITHUB_WORKSPACE/hermes-agent .venv-vibe/bin/python -B -m unittest discover -s tests_contract"
    " -p 'test_*.py' -v",
]
LINT = [
    ".venv-vibe/bin/python -m pip install ruff==0.17.1",
    ".venv-vibe/bin/ruff check --isolated --no-cache --select E4,E7,E9,F --target-version py311 .",
]
SH_SYNTAX = "/bin/sh -n vibe-acp-local"
README_LINES = FRESH_HOMES[1:] + [
    "PYTHONPATH=\"$HERMES\" \"$VIBE_VENV/bin/python\" -B -m unittest discover -s . -p 'test_*.py' -v",
    "PYTHONPATH=\"$HERMES\" \"$HERMES/.venv/bin/python\" -B -m unittest discover -s . -p 'test_*.py' -v",
    "PYTHONPATH=\".:$HERMES\" \"$VIBE_VENV/bin/python\" -B -m unittest discover -s tests_vibe -p 'test_*.py' -v",
    "PYTHONPATH=\".:$HERMES\" \"$HERMES/.venv/bin/python\" -B -m unittest discover -s tests_hermes -p 'test_*.py' -v",
    "PYTHONPATH=\".:$HERMES\" \"$VIBE_VENV/bin/python\" -B -m unittest discover -s tests_contract -p 'test_*.py' -v",
    "\"$VIBE_VENV/bin/ruff\" check --isolated --no-cache --select E4,E7,E9,F --target-version py311 .",
    SH_SYNTAX,
]


def load():
    text = WORKFLOW.read_text(encoding="utf-8")
    return text, yaml.safe_load(text)


def run_lines(step):
    return [line.strip() for line in str(step.get("run", "")).splitlines() if line.strip()]


def all_steps(data):
    return [step for job in data["jobs"].values() for step in job.get("steps", [])]


class WorkflowTest(unittest.TestCase):
    def test_triggers(self):
        text, data = load()
        triggers = data[True] if True in data else data["on"]
        self.assertEqual(set(triggers), {"push", "pull_request", "workflow_dispatch", "schedule"})
        self.assertEqual(triggers["schedule"], [{"cron": "17 3 * * *"}])
        self.assertNotIn("pull_request_target", text)

    def test_permissions_and_no_secrets(self):
        text, data = load()
        self.assertEqual(data["permissions"], {"contents": "read"})
        for name, job in data["jobs"].items():
            with self.subTest(job=name):
                self.assertEqual(job.get("permissions", {"contents": "read"}), {"contents": "read"})
        self.assertNotIn("secrets.", text)
        self.assertNotIn("secrets", text.lower())
        self.assertNotIn("github.token", text)
        self.assertNotIn("GITHUB_TOKEN", text)

    def test_actions_pinned(self):
        text, data = load()
        uses = [step["uses"] for step in all_steps(data) if "uses" in step]
        uses += [job["uses"] for job in data["jobs"].values() if "uses" in job]
        self.assertGreater(len(uses), 0)
        for value in uses:
            with self.subTest(uses=value):
                self.assertRegex(value, USES)
                name, commit = value.split("@")
                self.assertIn(name, PINS)
                self.assertEqual(commit, PINS[name][0])
        self.assertEqual({value.split("@")[0] for value in uses}, set(PINS))
        lines = [line for line in text.splitlines() if USES_LINE.match(line)]
        self.assertEqual(len(lines), len(uses))
        for line in lines:
            with self.subTest(line=line):
                match = PINNED_LINE.match(line)
                self.assertIsNotNone(match)
                self.assertEqual((match.group(2), match.group(3)), PINS[match.group(1)])
        checkouts = [step for step in all_steps(data) if str(step.get("uses", "")).startswith("actions/checkout@")]
        self.assertGreater(len(checkouts), 0)
        for step in checkouts:
            with self.subTest(step=step.get("name")):
                self.assertIs(step.get("with", {}).get("persist-credentials"), False)

    def test_test_job(self):
        _, data = load()
        job = data["jobs"]["test"]
        self.assertEqual(job["if"], "github.event_name != 'schedule'")
        self.assertEqual(job["runs-on"], "${{ matrix.os }}")
        self.assertEqual(job["strategy"]["matrix"]["os"], ["ubuntu-latest", "macos-latest"])
        self.assertEqual(job["timeout-minutes"], 20)
        steps = job["steps"]
        self.assertGreater(len(steps), 6)
        self.assertEqual(steps[0]["uses"].split("@")[0], "actions/checkout")
        self.assertEqual(steps[0]["with"], {"path": "plugin", "persist-credentials": False})
        self.assertEqual(steps[1]["uses"].split("@")[0], "actions/checkout")
        self.assertEqual(steps[1]["with"], {"repository": "NousResearch/hermes-agent", "ref": HERMES_COMMIT,
                                            "path": "hermes-agent", "persist-credentials": False})
        self.assertEqual(steps[2]["uses"].split("@")[0], "actions/setup-python")
        self.assertEqual(steps[2]["with"]["python-version"], "3.12\n3.14\n")
        self.assertEqual(steps[3]["uses"].split("@")[0], "astral-sh/setup-uv")
        self.assertEqual(steps[4].get("working-directory"), "plugin")
        self.assertEqual(run_lines(steps[4]), [
            "python3.12 -m venv .venv-vibe",
            ".venv-vibe/bin/python -m pip install --require-hashes -r ci/requirements-vibe.txt",
        ])
        self.assertNotIn("working-directory", steps[5])
        self.assertEqual(run_lines(steps[5]), ["uv sync --frozen --no-dev --python 3.14 --directory hermes-agent"])
        gates = steps[6:]
        for step in gates:
            with self.subTest(step=step.get("name")):
                self.assertNotIn("uses", step)
                self.assertEqual(step.get("working-directory"), "plugin")
        expected = [[HERMES_TARGET]] + [FRESH_HOMES + [gate] for gate in TEST_GATES] + [LINT, [SH_SYNTAX]]
        self.assertEqual([run_lines(step) for step in gates], expected)

    def test_nightly_job(self):
        _, data = load()
        job = data["jobs"]["nightly-latest-vibe"]
        self.assertEqual(job["if"], "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'")
        self.assertIs(job["continue-on-error"], True)
        self.assertEqual(job["runs-on"], "ubuntu-latest")
        self.assertEqual(job["timeout-minutes"], 20)
        steps = job["steps"]
        self.assertEqual(steps[0]["with"], {"path": "plugin", "persist-credentials": False})
        self.assertEqual(steps[1]["uses"].split("@")[0], "actions/setup-python")
        self.assertEqual(steps[1]["with"], {"python-version": "3.12"})
        self.assertEqual(steps[2].get("working-directory"), "plugin")
        self.assertEqual(run_lines(steps[2]), [
            "python3.12 -m venv .venv-latest",
            ".venv-latest/bin/python -m pip install mistral-vibe",
        ])
        self.assertEqual(steps[3].get("working-directory"), "plugin")
        self.assertEqual(run_lines(steps[3]), [
            'T="$(mktemp -d)"',
            'mkdir "$T/tools" "$T/vibe-home"',
            'ln -s "$PWD/.venv-latest" "$T/tools/mistral-vibe"',
            'MISTRAL_ACP_VIBE_TOOL_DIR="$T/tools" VIBE_HOME="$T/vibe-home" VIBE_TEST_DISABLE_KEYRING=1 ./vibe-acp-local --doctor',
        ])
        self.assertEqual(len(steps), 4)

    def test_requirements_copy(self):
        self.assertEqual(hashlib.sha256(REQUIREMENTS.read_bytes()).hexdigest(), REQUIREMENTS_SHA256)

    def test_readme_development_section(self):
        text = README.read_text(encoding="utf-8")
        self.assertEqual(text.count("\n## Development\n"), 1)
        section = text.split("\n## Development\n", 1)[1].split("\n## ", 1)[0]
        lines = [line.strip() for line in section.splitlines()]
        for expected in README_LINES:
            with self.subTest(line=expected):
                self.assertIn(expected, lines)
        for phrase in (".github/workflows/ci.yml", "Ubuntu and macOS", "needs no secret", "nightly job",
                       "allowed to fail", "./vibe-acp-local --doctor", "ci/requirements-vibe.txt",
                       "`uv sync --frozen --no-dev --python 3.14`"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, section)
        self.assertNotIn("python3 -m unittest discover -p 'test_*.py'", text)


if __name__ == "__main__":
    unittest.main()
