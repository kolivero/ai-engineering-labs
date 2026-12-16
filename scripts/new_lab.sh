#!/usr/bin/env bash
set -euo pipefail

repo_root="$(git rev-parse --show-toplevel 2>/dev/null)" || {
  echo "Error: run this script from inside your Git repository."
  exit 1
}

categories=("foundations" "llm" "ai-apps" "deployment")

echo "Choose a category:"
select category in "${categories[@]}"; do
  if [[ -n "${category:-}" ]]; then
    break
  fi
  echo "Choose a number from the list."
done

read -r -p "Project name (lowercase; use hyphens, e.g. llm-cli): " name

if [[ ! "$name" =~ ^[a-z0-9]+(-[a-z0-9]+)*$ ]]; then
  echo "Error: use lowercase letters, numbers, and single hyphens."
  exit 1
fi

project_dir="$repo_root/$category/$name"
package_name="${name//-/_}"

if [[ -e "$project_dir" ]]; then
  echo "Error: $project_dir already exists."
  exit 1
fi

mkdir -p "$project_dir/src/$package_name" "$project_dir/tests"

cat > "$project_dir/README.md" <<EOF
# $name

## Goal

Describe what this lab does and what you want to learn.

## Setup

\`\`\`bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
\`\`\`

Copy \`.env.example\` to \`.env\` and add any required local configuration.

## Run

\`\`\`bash
python -m $package_name
\`\`\`

## What I learned

- Add notes as you complete the lab.
EOF

cat > "$project_dir/pyproject.toml" <<EOF
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "$name"
version = "0.1.0"
description = "A learning lab in the AI engineering monorepo"
requires-python = ">=3.11"
dependencies = []

[project.optional-dependencies]
dev = ["pytest"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
EOF

cat > "$project_dir/.env.example" <<'EOF'
# Add required environment variable names here.
# Do not put real secrets in this file.
EOF

# Keep this lab's local secrets and build artifacts out of Git,
# even when it is copied out of the monorepo.
cat > "$project_dir/.gitignore" <<'EOF'
.env
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.ruff_cache/
*.egg-info/
EOF

cat > "$project_dir/src/$package_name/__init__.py" <<EOF
"""$name learning lab."""
EOF

cat > "$project_dir/src/$package_name/__main__.py" <<EOF
def main() -> None:
    print("Hello from $name!")


if __name__ == "__main__":
    main()
EOF

cat > "$project_dir/tests/test_smoke.py" <<'EOF'
def test_smoke():
    assert True
EOF

# Add the new project to its category's table in the root README.
python3 - "$repo_root/README.md" "$category" "$name" <<'PY'
from pathlib import Path
import sys

readme_path = Path(sys.argv[1])
category = sys.argv[2]
name = sys.argv[3]

if not readme_path.exists():
    raise SystemExit(f"Error: {readme_path} does not exist.")

category_labels = {
    "foundations": "Foundations",
    "llm": "LLMs",
    "ai-apps": "AI applications",
    "deployment": "Deployment",
}

text = readme_path.read_text()
heading = f"### {category_labels[category]}"

if heading not in text:
    raise SystemExit(
        f"Error: could not find '{heading}' in README.md. "
        "The project files were created, but the index was not updated."
    )

display_name = name.replace("-", " ").title()
row = (
    f"| [{display_name}](./{category}/{name}/) "
    f"| {display_name} learning lab. | Planned |"
)

if f"./{category}/{name}/" in text:
    print("README already contains this project link; no index change needed.")
else:
    start = text.index(heading) + len(heading)
    next_heading = text.find("\n### ", start)
    section_end = next_heading if next_heading != -1 else len(text)
    section = text[start:section_end]

    # Insert after the table's existing rows.
    lines = section.splitlines()
    last_table_line = max(
        (i for i, line in enumerate(lines) if line.startswith("|")),
        default=-1,
    )
    if last_table_line == -1:
        raise SystemExit(
            f"Error: no project table found under '{heading}'. "
            "The project files were created, but the index was not updated."
        )

    lines.insert(last_table_line + 1, row)
    updated_section = "\n".join(lines)
    text = text[:start] + updated_section + text[section_end:]
    readme_path.write_text(text)
    print(f"Added {name} to the {category} index in README.md.")
PY

echo "Created: $project_dir"
