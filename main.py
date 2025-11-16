#!/usr/bin/env python3

import argparse
from pathlib import Path
import traceback

import yaml

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.run.utils.save import save_traj

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, help="Problem statement")
    parser.add_argument("--model", default="deepseek/deepseek-chat", help="Model name")
    args = parser.parse_args()

    model = LitellmModel(model_name=args.model)
    env = LocalEnvironment()
    config = yaml.safe_load(Path("config.yaml").read_text())

    agent = DefaultAgent(model, env, **config)

    exit_status, result, extra_info = None, None, None
    try:
        exit_status, result = agent.run(args.task)
    except Exception as e:
        exit_status, result = type(e).__name__, str(e)
        extra_info = {"traceback": traceback.format_exc()}
    finally:
        save_traj(agent, Path("traj.json"), exit_status=exit_status, result=result, extra_info=extra_info)  # fmt: skip
