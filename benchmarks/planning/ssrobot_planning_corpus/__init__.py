"""A correctness-first planning corpus for ssrobot planner adapters.

Frozen problems on the ``ur5_like`` example arm and on Geodude, each a robot package and
MuJoCo scene (ur5_like's copied verbatim, Geodude's collision geometry only), a
snapshot, a neutral request, a seed set, a time budget and a validation policy; an
oracle that judges every motion without any adapter's validator; and semantic reports of
what an adapter did with each problem. It is not a leaderboard: see README.md.

    python -m ssrobot_planning_corpus run --adapter sscbirrt --out DIR
    python -m ssrobot_planning_corpus run --adapter ssompl --out DIR
    python -m ssrobot_planning_corpus run --adapter pkg.module:factory \\
        --processor rest_to_rest --out DIR
    python -m ssrobot_planning_corpus verify DIR
    python -m ssrobot_planning_corpus check DIR --adapter sscbirrt
    python -m ssrobot_planning_corpus planted --out DIR
    python -m ssrobot_planning_corpus crosscheck
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from ssrobot_planning_corpus._corpus import SPLITS, Corpus, Problem, read_corpus
from ssrobot_planning_corpus._run import ADAPTERS, PROCESSORS, Adapter, check, run, verify

__all__ = ["Adapter", "Corpus", "Problem", "check", "main", "read_corpus", "run", "verify"]


def _adapter(args: argparse.Namespace) -> Adapter | None:
    try:
        return Adapter.resolve(args.adapter, args.processor)
    except (ImportError, AttributeError, ValueError) as e:
        print(f"cannot load the adapter or processor: {e}", file=sys.stderr)
        return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ssrobot_planning_corpus", description=__doc__.split("\n\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    corpus_help = "a corpus directory other than the one installed (default: the installed one)"

    def adapter_options(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--adapter",
            required=True,
            help=f"one of {sorted(ADAPTERS)}, or module:factory, called as "
            "factory(package, manipulator)",
        )
        p.add_argument(
            "--processor",
            help=f"one of {sorted(PROCESSORS)}, or module:attribute called with no arguments, "
            "to time geometric results (the named adapters use rest_to_rest)",
        )

    p_run = commands.add_parser("run", help="plan every problem with one adapter")
    adapter_options(p_run)
    p_run.add_argument("--split", choices=SPLITS, help="one split only (default: both)")
    p_run.add_argument("--out", type=Path, required=True, help="a new directory")
    p_run.add_argument("--corpus", type=Path, help=corpus_help)
    p_verify = commands.add_parser("verify", help="judge a run's stored results again")
    p_verify.add_argument("directory", type=Path)
    p_verify.add_argument("--corpus", type=Path, help=corpus_help)
    p_check = commands.add_parser("check", help="regenerate a run twice and compare")
    p_check.add_argument("directory", type=Path)
    adapter_options(p_check)
    p_planted = commands.add_parser("planted", help="run the planted-failure matrix")
    p_planted.add_argument("--out", type=Path, required=True, help="a new directory")
    commands.add_parser("crosscheck", help="compare the oracle with the kit's reference world")
    args = parser.parse_args(argv)

    if args.command == "run":
        adapter = _adapter(args)
        if adapter is None:
            return 2
        corpus = read_corpus(args.corpus)
        records = run(adapter, args.out, split=args.split, corpus=corpus)
        for r in records:
            print(
                f"{r.problem.id:28} seed {r.seed}  {r.verdict:16} {r.status or ''} {r.code or ''}"
            )
        print(f"wrote {args.out}")
        return 0
    if args.command == "verify":
        problems = verify(args.directory, read_corpus(args.corpus))
        for problem in problems:
            print(f"FAILED  {problem}")
        print("verified" if not problems else f"{len(problems)} problem(s)")
        return 0 if not problems else 1
    if args.command == "check":
        adapter = _adapter(args)
        if adapter is None:
            return 2
        problems = check(args.directory, adapter)
        for problem in problems:
            print(f"FAILED  {problem}")
        print("verified" if not problems else f"{len(problems)} problem(s)")
        return 0 if not problems else 1
    if args.command == "planted":
        from ssrobot_planning_corpus._planted import planted

        return planted(args.out)
    from ssrobot_planning_corpus._crosscheck import crosscheck

    return crosscheck()
