# ML3 ICML

## Setup

To get started, create a virtual environment, activate it, and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Try executing the following:

```bash
DEEPSEEK_API_KEY=<key> ./main.py --task "Create a script hello.py that prints 'Hello, world!'"
```

Once this finishes, if no hallucinations occur, you should see a file `hello.py` created in the current directory.

### Inspecting trajectories

You should also see a trajectory file `traj.json` created in the current directory. This file contains the agent's prompts and responses. You can visualize this using the following tool (included with `mini-swe-agent`):

```bash
mini-e i traj.json
```

This *should* work even if you interrupt the agent before it finishes (e.g. with Ctrl-C).

