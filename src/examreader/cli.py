import argparse
import logging
import sys
from pathlib import Path

import cv2
from pydantic import ValidationError

from . import pipeline
from .capture import load_image, save_png
from .layout_detection import propose_layout, draw_review
from .evaluation_report import report_files
from .config import load_settings
from .evaluation import Reference, evaluate
from .schemas import Readings, Report
from .storage import read_model, write_json


def parser():
    cli = argparse.ArgumentParser(prog="examreader", description="ExamReader file-based prototype")
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("template", "align", "segment", "recognize", "grade", "run", "evaluate"):
        sub = commands.add_parser(name)
        if name == "template":
            sub.add_argument("--layout", type=Path, required=True)
        if name in {"template", "align", "run"}:
            sub.add_argument("--pages", type=Path, nargs="+", required=True, help="Images in template page order")
        if name in {"align", "run"}:
            sub.add_argument("--template", type=Path, required=True)
        if name in {"segment", "recognize", "grade", "evaluate"}:
            sub.add_argument("--run", type=Path, required=True, dest="root")
        if name in {"template", "align", "run", "grade", "evaluate"}:
            sub.add_argument("--out", type=Path, required=name != "grade", help="New output directory")
        if name in {"grade", "run"}:
            sub.add_argument("--key", type=Path, required=True)
        if name in {"recognize", "grade", "run"}:
            sub.add_argument("--config", type=Path, required=True)
        if name == "evaluate":
            sub.add_argument("--reference", type=Path, required=True)
            sub.add_argument("--result", type=Path, help="Alternative grading result JSON")
    detect = commands.add_parser("detect")
    detect.add_argument("--pages", type=Path, nargs="+", required=True)
    detect.add_argument("--exam-id", required=True)
    detect.add_argument("--out", type=Path, required=True)
    report = commands.add_parser("report")
    report.add_argument("--paper", nargs=2, action="append", type=Path, required=True,
                        metavar=("RUN", "REFERENCE"))
    report.add_argument("--out", type=Path, required=True)
    view = commands.add_parser("view", help="Open the local paper inspector")
    view.add_argument("--run", type=Path, dest="root")
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        match args.command:
            case "view":
                from .viewer import launch
                launch(args.root)
            case "detect":
                with pipeline.timed_stage(args.out, "detect") as out:
                    images = [load_image(path) for path in args.pages]
                    proposal = propose_layout(images, args.exam_id)
                    write_json(out / "proposal.json", proposal)
                    for index, page in enumerate(proposal.pages):
                        save_png(out / f"review-{index}.png", draw_review(images[index], proposal, page.id))
                    if proposal.layout is not None:
                        write_json(out / "layout.json", proposal.layout)
                    else:
                        print(f"Review required: {len(proposal.issues)} issue(s)")
            case "report":
                with pipeline.timed_stage(args.out, "report") as out:
                    write_json(out / "report.json", report_files(args.paper))
            case "template":
                pipeline.create_template(args.layout, args.pages, args.out)
            case "align":
                pipeline.align(args.template, args.pages, args.out)
            case "segment":
                pipeline.segment(args.root)
            case "recognize":
                pipeline.recognize(args.root, load_settings(args.config))
            case "grade":
                pipeline.grade(args.root, args.key, load_settings(args.config), args.out)
            case "run":
                pipeline.run(args.template, args.pages, args.key, load_settings(args.config), args.out)
            case "evaluate":
                with pipeline.timed_stage(args.out, "evaluate") as out:
                    report = read_model(args.result or args.root / "grading/result.json", Report)
                    readings = read_model(args.root / "recognition/readings.json", Readings)
                    metrics = evaluate(readings, report, read_model(args.reference, Reference))
                    write_json(out / "metrics.json", metrics)
    except (OSError, ValueError, cv2.error) as error:
        # Pydantic exception strings can contain student text or raw provider replies.
        if isinstance(error, ValidationError):
            message = ", ".join(e["type"] for e in error.errors(include_input=False))
        elif isinstance(error, (OSError, cv2.error)):
            message = type(error).__name__
        else:
            message = str(error)
        logging.getLogger("examreader").error("%s: %s", args.command, message)
        return 1
    print(f"{args.command} completed", file=sys.stdout)
    return 0
