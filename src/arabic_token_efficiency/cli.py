"""Command-line entry point: `ate <command> --config <yaml>`."""

from __future__ import annotations

import argparse
import json
import sys

from .config import load_benchmark_config, load_corpus_config


def _corpus_build(args: argparse.Namespace) -> None:
    from .datasets import build

    manifest = build(load_corpus_config(args.config))
    summary = {
        k: manifest[k] for k in ("manifest_path", "corpus_file", "n_samples", "leakage_report")
    }
    summary["leakage_report"] = {
        k: v for k, v in summary["leakage_report"].items() if k != "examples"
    }
    print(json.dumps(summary, indent=2))


def _bench_tokenizers(args: argparse.Namespace) -> None:
    from .evaluation import benchmark
    from .reporting.tables import parity_matrix, to_markdown

    result = benchmark.run(load_benchmark_config(args.config))
    print(f"results written to {result['output_dir']}")
    if not result["parity"].empty:
        print(to_markdown(parity_matrix(result["parity"]), ".2f"))


def _bench_normalization(args: argparse.Namespace) -> None:
    from .evaluation import normalization

    result = normalization.run(load_benchmark_config(args.config))
    print(f"results written to {result['output_dir']}")


def _bench_inference(args: argparse.Namespace) -> None:
    from .config import load_inference_config
    from .inference import benchmark
    from .reporting.tables import to_markdown

    result = benchmark.run(load_inference_config(args.config))
    print(f"results written to {result['output_dir']}")
    print(to_markdown(result["summary"]))
    print(json.dumps(result["workload"], indent=2))


def _vocab_ceiling(args: argparse.Namespace) -> None:
    from .vocab import study

    result = study.run(study.load_config(args.config))
    print(f"results written to {result['output_dir']}")
    print(result["diagnostics"].to_string())


def _fit_corpus(args: argparse.Namespace) -> None:
    from .vocab import fitdata

    manifest = fitdata.build(fitdata.load_config(args.config))
    for entry in manifest["varieties"]:
        print(entry["variety"], entry["chars"], entry["lines_dropped_as_evaluation_text"])


def _input_only(args: argparse.Namespace) -> None:
    from .vocab import input_only

    result = input_only.run(input_only.load_config(args.config))
    print(f"results written to {result['output_dir']}")
    print(result["summary"].round(4).to_string())


def _transforms(_: argparse.Namespace) -> None:
    import pandas as pd

    from .normalization import describe_registry
    from .reporting.tables import to_markdown

    print(to_markdown(pd.DataFrame(describe_registry())))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ate", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, fn, needs_config in (
        ("corpus-build", _corpus_build, True),
        ("bench-tokenizers", _bench_tokenizers, True),
        ("bench-normalization", _bench_normalization, True),
        ("bench-inference", _bench_inference, True),
        ("fit-corpus-build", _fit_corpus, True),
        ("vocab-ceiling", _vocab_ceiling, True),
        ("input-only-pilot", _input_only, True),
        ("transforms", _transforms, False),
    ):
        p = sub.add_parser(name)
        if needs_config:
            p.add_argument("--config", required=True)
        p.set_defaults(fn=fn)
    args = parser.parse_args(argv)
    args.fn(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
