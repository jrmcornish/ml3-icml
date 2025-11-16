#!/usr/bin/env python3

import argparse
from pathlib import Path
import os
import platform
import subprocess

import yaml

from minisweagent.agents.default import DefaultAgent, Submitted
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.run.utils.save import save_traj


class ML3Environment:
    def __init__(self):
        self.config = {}  # Needed to conform to Environment protocol

    def execute(self, command: str, cwd: str = ""):
        result = subprocess.run(
            f"./ml3 {command}",
            shell=True,
            text=True,
            cwd=cwd or os.getcwd(),
            env=os.environ,
            timeout=30,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        return {"output": result.stdout, "returncode": result.returncode}

    def get_template_vars(self):
        # The following allows the system prompts to contain information about
        # the system (e.g. OS etc)
        return platform.uname()._asdict()


class ML3Agent(DefaultAgent):
    def has_finished(self, output: dict[str, str]):
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if lines and lines[-1].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT":
            raise Submitted("".join(lines[1:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, help="Problem statement")
    parser.add_argument("--model", default="deepseek/deepseek-chat", help="Model name")
    args = parser.parse_args()

    model = LitellmModel(model_name=args.model)
    env = ML3Environment()
    config = yaml.safe_load(Path("config.yaml").read_text())

    agent = ML3Agent(model, env, **config)

    exit_status, result = None, None
    try:
        exit_status, result = agent.run(args.task)
    finally:
        save_traj(agent, Path("traj.json"), exit_status=exit_status, result=result)  # fmt: skip
