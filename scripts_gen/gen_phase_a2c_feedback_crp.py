"""Add a native ESTUN telemetry subtask to the HandOnly project."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

from prepare_controller_crps import OUTPUT, block_data, clone_block, container, main_task

NAME = "PhaseA2C-HandleOnly-ParallelFeedback"
FEEDBACK_SOCKET = "Socket1"
FEEDBACK_FLAG = "feedbackFlag"
FEEDBACK_TEXT = "feedbackText"
FEEDBACK_ACTIVE = "feedbackActive"


def derive(project, sample_project, task_export, wait_ms=19):
    task = main_task(project)
    widgets = container(task, "widgets")
    points = container(task, "points")["children"]
    sample_task = main_task(sample_project)
    samples = container(sample_task, "widgets")["children"]
    base = widgets["children"]
    assert [base[i]["type"] for i in (0, 1, 5, 6, -1)] == [
        "socketcreate", "if", "equal", "while", "socketclose",
    ]
    exported_run = next(b for b in container(main_task(task_export), "widgets")["children"]
                        if b["type"] == "run")
    exported_sub_id = block_data(exported_run)["value"]["hit"]["id"]
    sub = copy.deepcopy(next(t for t in task_export["children"]
                             if t.get("typetask") == "sub" and t["id"] == exported_sub_id))

    def clone(template):
        widget = clone_block(template)
        widget["data"] = block_data(widget)
        return widget

    def value(widget):
        return widget["data"]["value"]

    def reparent(widget, children):
        def set_parents(block, parents):
            block["parents"] = parents
            for child in block["children"]:
                set_parents(child, [*parents, block["id"]])

        widget["children"] = children
        for child in children:
            set_parents(child, [widget["id"]])
        return widget

    def socket_widget(kind):
        widget = clone(next(b for b in samples if b["type"] == kind))
        v = value(widget)
        v["mscname"]["datavar"]["value"] = FEEDBACK_SOCKET
        v["operateval"]["datavar"]["value"] = FEEDBACK_FLAG
        if "msendvar" in v:
            v["msendvar"]["datavar"]["value"] = FEEDBACK_TEXT
        return widget

    def feedback_failure(close_first=False):
        guard = clone(base[1])
        value(guard)["operatordata"][0]["data"]["data"]["var"][0] = FEEDBACK_FLAG
        end = clone(base[1]["children"][0])
        return reparent(guard, ([socket_widget("socketclose")] if close_first else []) + [end])

    def assign_active(state):
        widget = clone(base[5])
        expr = value(widget)["operatordata"]
        expr[0]["data"]["data"]["var"][0] = FEEDBACK_ACTIVE
        expr[2]["data"]["data"]["value"]["value"] = str(state)
        widget["label"] = f"Set {FEEDBACK_ACTIVE} = {state}"
        return widget

    scratch = {}
    for point in container(sample_task, "points")["children"]:
        pos_type = point["data"]["value"]["postype"]
        assert pos_type not in scratch
        assert not any(p["id"] == point["id"] or p["label"] == point["label"] for p in points)
        points.append(copy.deepcopy(point))
        scratch[pos_type] = point["id"]

    body = []
    for kind, capture_kind, format_kind, pos_type in (
        ("P", "getcurcpos", "cpostostr", "cpos"),
        ("J", "getcurapos", "apostostr", "apos"),
    ):
        capture = clone(next(b for b in samples if b["type"] == capture_kind))
        encode = clone(next(b for b in samples if b["type"] == format_kind))
        for block in (capture, encode):
            value(block)["pointa"]["pointvar"]["value"] = scratch[pos_type]
        v = value(encode)
        v["memorystr"]["datavar"]["value"] = FEEDBACK_TEXT
        v.update(strstring=f"{kind}|[", endstring="];")
        body.extend((capture, encode, socket_widget("socketsendstr"), feedback_failure(close_first=True)))

    pause = clone(next(b for b in samples if b["type"] == "wait"))
    value(pause)["time"] = wait_ms
    loop = clone(base[6])
    value(loop)["operatordata"][0]["data"]["data"]["var"][0] = FEEDBACK_ACTIVE
    reparent(loop, body + [pause])
    feedback_open = socket_widget("socketcreate")
    assert value(feedback_open)["mport"] == 8810
    container(sub, "widgets")["children"] = [
        feedback_open, feedback_failure(), loop, socket_widget("socketclose"),
    ]

    variables = project["vars"]["project"]
    for old, new in (("socketflag", FEEDBACK_FLAG), ("socketstr1", FEEDBACK_TEXT),
                     ("strflag", FEEDBACK_ACTIVE)):
        var = copy.deepcopy(next(v for v in variables if v["key"] == old))
        var["key"] = new
        if new == FEEDBACK_ACTIVE:
            var["value"]["INT"]["value"] = 0
        variables.append(var)
    assert any(v["key"] == FEEDBACK_SOCKET for v in project["projectcfg"]["vars"]["data"]["global"])

    project["id"] = project["id"][:2] + clone_block(feedback_open)["id"][2:]
    project["mark"] = int(time.time() * 1000)
    project["label"] = NAME
    assert task["id"] != sub["id"]
    for item in (task, sub):
        item["parents"] = [project["id"]]
        for child in item["children"]:
            child["parents"] = [project["id"], item["id"]]
    project["children"] = [task, sub]
    run = clone(exported_run)
    drain = clone(pause)
    value(drain)["time"] = 60
    widgets["children"] = base[:2] + [assign_active(1), run] + base[2:-1] + [
        assign_active(0), drain, base[-1],
    ]
    return project


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_template", type=Path, help="Pendant export containing RUN and its subtask")
    parser.add_argument("--wait-ms", type=int, default=19)
    args = parser.parse_args()
    if args.wait_ms <= 0:
        parser.error("--wait-ms must be positive")
    inputs = (OUTPUT / "PhaseA2C-HandleOnly.crp", OUTPUT / "Estun-Pose-Joint-Socket-Test.crp", args.run_template)
    project = derive(*(json.loads(p.read_text(encoding="utf-8-sig")) for p in inputs), args.wait_ms)
    output = OUTPUT / f"{NAME}.crp"
    output.write_text(json.dumps(project, ensure_ascii=False, separators=(",", ":")) + "\n",
                      encoding="utf-8", newline="\n")
    print(output.resolve())


if __name__ == "__main__":
    main()
