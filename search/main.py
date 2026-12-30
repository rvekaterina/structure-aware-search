import argparse
from pathlib import Path

from .config import CACHE, DATA, RESULTS, Config
from .corpus import build_corpus
from .engine import Engine
from .evaluate import evaluate
from .experiment import run
from .questions import load_questions
from .storage import read_rows


def arguments():
    parser = argparse.ArgumentParser(prog="python -m search.main")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Verify corpus, links and gold labels only")
    query = commands.add_parser("query", help="Run one unlabelled query")
    query.add_argument("text")
    benchmark = commands.add_parser("run", help="Build indexes and run the benchmark")
    benchmark.add_argument("--rebuild", action="store_true", help="Recompute document vectors")
    replay = commands.add_parser("evaluate", help="Recompute metrics offline from saved IDs")
    for cmd in [benchmark, replay]:
        cmd.add_argument("--output", type=Path, default=RESULTS)
    return parser.parse_args()


def main():
    args = arguments()
    cfg = Config.load()
    questions = DATA / "questions.jsonl"
    if args.command == "evaluate":
        parents = {r["section_id"]: r["parent_id"] for r in read_rows(DATA / "sections.jsonl")}
        labels = load_questions(questions, parents)
        evaluate(args.output, labels, set(parents))
    else:
        corpus = build_corpus(CACHE)
        if args.command == "query":
            engine = Engine(corpus, cfg, CACHE)
            result = engine.search(args.text)
            for name, ids in [("A", result.a), ("B", result.b)]:
                print(f"\n{name}")
                for rank, sid in enumerate(ids[: cfg.top_k], 1):
                    print(f"{rank:2}  {corpus.path(sid)[-1]}  [{sid}]")
            return
        parents = {sid: section.parent_id for sid, section in corpus.sections.items()}
        labels = load_questions(questions, parents, corpus.links)
        print(
            f"{len(corpus.sections)} sections, {len(corpus.links)} links, {len(labels)} questions",
            flush=True,
        )
        if args.command == "prepare":
            return
        engine = Engine(corpus, cfg, CACHE, args.rebuild)
        run(engine, labels, args.output)
    print((args.output / "metrics.csv").read_text())


if __name__ == "__main__":
    main()
