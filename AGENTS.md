# mini-lab

- `~/VM/mini-lab/.venv` is the Mac venv. Never create, rebuild or delete it from the VM.
- In the VM, put a prefix on each uv command: `UV_PROJECT_ENVIRONMENT=$HOME/.venvs/mini-lab nice -n 10 uv run pytest -q` (a plain `uv run` creates a Linux `.venv` again in the shared folder).
- The VM has no MPS and no GPU. Start heavy training on the Mac.
