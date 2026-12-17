"""python -m src.harness run --config configs/harness/default.yaml --split dev"""

import argparse

from src.harness import gate, runner

COMMANDS = {"run": (runner.add_arguments, runner.main),  # other subcommands register here
            "baseline": (gate.add_arguments, gate.main)}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.harness", description="Eval harness.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (add_arguments, _) in COMMANDS.items():
        add_arguments(sub.add_parser(name))
    args = parser.parse_args(argv)
    COMMANDS[args.command][1](args)


if __name__ == "__main__":
    main()
