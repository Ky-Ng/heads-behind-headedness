"""Tests of the experiment's README: the files and commands it names exist, and its numbers are those of the tracked results."""

from __future__ import annotations

import csv
import re
from pathlib import Path

from experiments.exp2anchortokenhead import (
    run_anchor_attention, run_class_mean_replacement, run_donor_bank, run_fig7_attention, run_mean_replacement, run_swap,
)
from experiments.exp2anchortokenhead.config import ANCHOR_CLASSES, FIG7_PANELS, FOLDER, RESULTS, SWAP_FRAMES, SWAP_OFFSETS, SWAP_SKELETONS

REPOSITORY = Path(__file__).resolve().parents[3]
README = (FOLDER / "README.md").read_text()

SECTIONS = ["Paper item, command, output", "Requirements", "Setup: anchor tokens", "Fig 7: attention pattern of the Anchor Token Head",
            "Attention to the anchor token over the 110 frames", "The sentences of the interventions",
            "Intervention 1: one mean for every position (paper: necessity)",
            "Intervention 2: six class means (paper: shared across constructions)",
            "Intervention 3: swapping the values of two relativizers (Fig 8)", "Results of the interventions", "Files",
            "What is stored", "Equality with the research code"]
"""The sections in order: the paper's order within Sec 5 (Setup with Fig 7, the three interventions, Results)."""


def section(title: str) -> str:
    start = README.index(f"\n## {title}\n")
    end = README.find("\n## ", start + 4)
    return README[start:end if end != -1 else None]


def rows(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def count(chosen: list[dict[str, str]]) -> str:
    return f"{sum(int(r['n_correct']) for r in chosen):,} / {sum(int(r['n_recipients']) for r in chosen):,}"


def span(values: list[float]) -> str:
    return f"{min(values):.2f} to {max(values):.2f}"


def test_sections_follow_the_paper():
    assert re.findall(r"^## (.*)$", README, flags=re.MULTILINE) == SECTIONS
    assert README.startswith("# Experiment 2: the Anchor Token Head\n")
    for word in ("placeholder", "TODO", "to be written"):
        assert word not in README


def test_files_table_lists_every_module():
    listed = re.findall(r"^\| `(\w+\.py)` \|", section("Files"), flags=re.MULTILINE)
    assert sorted(listed) == sorted(path.name for path in FOLDER.glob("*.py") if path.name != "__init__.py")
    assert (REPOSITORY / "src" / "residualpatching" / "headoutput.py").is_file() and "`src/residualpatching/headoutput.py`" in README
    assert (REPOSITORY / "src" / "attentionvis" / "figure.py").is_file() and "`src/attentionvis/`" in README


def test_every_command_names_an_existing_runner():
    commands = set(re.findall(r"uv run python (experiments/exp2anchortokenhead/run_\w+\.py)", README))
    assert commands == {f"experiments/exp2anchortokenhead/{path.name}" for path in FOLDER.glob("run_*.py")}
    for output in re.findall(r"`(results/[\w.]+\.(?:md|csv))`", README):
        assert (FOLDER / output).is_file(), output
    for path in re.findall(r"uv run pytest ([^#\n]*)", README):
        for part in path.split():
            assert part.startswith("-") or part == '"not' or part == 'slow"' or (REPOSITORY / part).exists(), part


def test_every_tracked_result_is_named():
    for path in RESULTS.iterdir():
        stem = path.name if path.suffix in (".md", ".csv") else path.stem
        assert stem in README or path.stem in README, path.name
    stored = section("What is stored")
    for name in ("fig7_attention.md", "anchor_attention.md", "anchor_attention.csv", "mean_replacement.md", "class_mean_replacement.csv",
                 "swap.md", "swap.csv", "fig8_example.md"):
        assert f"`{name}`" in stored
    assert f"({len(rows('anchor_attention.csv'))} rows)" in stored and f"({len(rows('swap.csv'))} rows)" in stored


def test_run_times_agree_with_the_runners_docstrings():
    table = section("Paper item, command, output")
    for runner, shown in ((run_fig7_attention, "15 s"), (run_anchor_attention, "30 s"), (run_donor_bank, "30 s"), (run_mean_replacement, "2 min"),
                          (run_class_mean_replacement, "2 min"), (run_swap, "40 min")):
        number, unit = shown.split()
        assert f"CPU, about {number} {'seconds' if unit == 's' else 'minutes'}." in runner.__doc__.splitlines()[0]
        name = Path(runner.__file__).name
        line = next(line for line in table.splitlines() if f"{name}`" in line)
        assert line.rstrip().endswith(f"| {shown} |"), name


def test_numbers_of_fig7_are_the_tracked_ones():
    page = (RESULTS / "fig7_attention.md").read_text()
    text = section("Fig 7: attention pattern of the Anchor Token Head")
    cell: dict[tuple[str, str, str], str] = {}
    for block in page.split("\n## ")[1:]:
        name = block.split(":")[0]
        table = [line.split(" | ") for line in block.splitlines() if line.startswith("| ")]
        keys = [k.strip("`| ") for k in table[0][1:]]
        for line in table[1:]:  # the rule under the header does not start with '| '
            query = line[0].strip("`| ")
            cell.update({(name, query, key): value.strip("| ") for key, value in zip(keys, line[1:])})
    a, b, c = (panel.name for panel in FIG7_PANELS)
    assert (f"(`the` {cell[a, 'the', '<bos>']}, `dog` {cell[a, 'dog', '<bos>']}); the matrix verb attends to itself (`chases` "
            f"{cell[a, 'chases', 'chases']}); the matrix object attends to the matrix verb (`this` {cell[a, 'this', 'chases']}, `cat` "
            f"{cell[a, 'cat', 'chases']})") in text
    outer = ", ".join(cell[b, word, "which"] for word in ("which", "drags", "snake"))
    inner = ", ".join(cell[b, word, "who"] for word in ("who", "observes", "fox"))
    assert f"`which drags snake` attends to `which` ({outer}) and `who observes fox` to `who` ({inner})" in text
    assert f"`cat` attends to `<bos>` ({cell[b, 'cat', '<bos>']}) and `vanishes` to itself ({cell[b, 'vanishes', 'vanishes']})" in text
    assert f"`see` attends to `which` ({cell[c, 'see', 'which']})" in text and f"nearest relativizer `who` ({cell[c, 'see', 'who']})" in text
    assert f"`who` and `fly` attend to `who` ({cell[c, 'who', 'who']}, {cell[c, 'fly', 'who']})" in text
    assert (cell[c, "see", "which"], cell[c, "see", "who"]) == ("0.81", "0.16")
    for panel in FIG7_PANELS:
        assert f"`{panel.name}.{{pdf,png}}`" in text and f"{panel.frame_id}, " in text
    assert "(2,0), held out from training" in text and "between 0.81 and 1.00" in text


def test_numbers_of_the_attention_over_the_frames_are_the_tracked_ones():
    table = rows("anchor_attention.csv")
    text = section("Attention to the anchor token over the 110 frames")
    column = dict(zip(ANCHOR_CLASSES, ("to_bos", "to_matrix_verb", "to_subject_relativizer_1", "to_subject_relativizer_2",
                                       "to_object_relativizer_1", "to_object_relativizer_2")))
    for anchor_class in ANCHOR_CLASSES:
        group = [r for r in table if r["anchor_class"] == anchor_class]
        positions = sum(int(r["n_positions"]) for r in group)
        mean = sum(float(r[column[anchor_class]]) * int(r["n_positions"]) for r in group) / positions
        label = "`<bos>`" if anchor_class == "<bos>" else anchor_class
        line = f"| {label} | {len(group)} | {positions:,} | {mean:.3f} | {sum(int(r['n_most_attended']) for r in group):,} |"
        assert line in text, line
    positions, hits = sum(int(r["n_positions"]) for r in table), sum(int(r["n_most_attended"]) for r in table)
    assert f"| 110 | {positions:,} |" in text and f"| {hits:,} |\n" in text
    intro = README[: README.index("\n## ")]
    assert f"{hits:,} of {positions:,} word positions" in intro
    inner = [r for r in table if r["anchor_class"] == "matrix object relativizer 2"]
    centre = [r for r in inner if r["n_most_attended"] == "0"]
    right = [r for r in inner if r["n_most_attended"] == r["n_positions"]]
    assert (len(inner), len(centre), len(right)) == (60, 30, 30) and "in 30 of the 60 frames and at no position of the 30 others" in text
    own, other = "to_object_relativizer_2", "to_object_relativizer_1"
    assert (f"give {span([float(r[own]) for r in centre])} of their attention to their own relativizer and "
            f"{span([float(r[other]) for r in centre])} to the outer one") in text
    assert f"give {span([float(r[own]) for r in right])} to their own relativizer and {span([float(r[other]) for r in right])} to the outer one" in text
    assert all(name in text for name in ("F046", "F049", "F050", "F047")) and {r["frame_id"] for r in centre} >= {"F046", "F049", "F050"}
    assert "F047" in {r["frame_id"] for r in right}
    assert {r["construction"] for r in inner} == {"(0,2)", "(1,2)", "(2,2)"} and {r["split"] for r in inner} == {"trained"}
    subject = [float(r["to_subject_relativizer_2"]) for r in table
               if r["anchor_class"] == "matrix subject relativizer 2" and r["frame"].startswith("N [N [")]
    assert f"({span(subject)} over the {len(subject)} such frames" in text
    assert "F049" in {r["frame_id"] for r in centre} and "F049" in SWAP_FRAMES


def test_numbers_of_intervention_1_are_the_tracked_ones():
    table = rows("mean_replacement.csv")
    results = section("Results of the interventions")
    trained, held_out = ([r for r in table if r["split"] == split] for split in ("trained", "held out"))
    assert f"{count(trained)} (0.401) on the 86 trained frames, {count(held_out)} (0.938) on the 24 held-out frames, {count(table)} in all" in results
    for construction in dict.fromkeys(r["construction"] for r in table):
        assert f"{construction} {count([r for r in table if r['construction'] == construction])}" in results, construction
    assert f"{count(table).split(' / ')[0]} of 7,040" in README
    rates = {c: sum(int(r["n_correct"]) for r in table if r["construction"] == c) / sum(int(r["n_recipients"]) for r in table if r["construction"] == c)
             for c in dict.fromkeys(r["construction"] for r in table)}
    partial = [rate for rate in rates.values() if 0 < rate < 1]
    assert sorted(c for c, rate in rates.items() if rate == 0) == ["(0,2)", "(1,2)"] and len(partial) == 5


def test_numbers_of_intervention_2_are_the_tracked_ones():
    table = rows("class_mean_replacement.csv")
    trained, held_out = ([r for r in table if r["split"] == split] for split in ("trained", "held out"))
    assert (count(held_out), count(trained)) == ("1,536 / 1,536", "5,503 / 5,504")
    assert f"{count(held_out)} on the 24 held-out frames, {count(trained)} on the 86 trained frames" in section("Results of the interventions")
    lost = [r["frame_id"] for r in table if r["n_correct"] != r["n_recipients"]]
    assert lost == ["F130"] and "the one lost sentence is in F130" in README


def test_numbers_of_intervention_3_are_the_tracked_ones():
    table = {(r["frame_id"], r["skeleton"], int(r["offset"]), r["condition"]): r for r in rows("swap.csv")}
    results = section("Results of the interventions")

    def trades(frame_id: str, skeleton: str) -> str:
        return " / ".join(table[frame_id, skeleton, offset, "swap"]["complete_trades"] for offset in SWAP_OFFSETS)

    for frame_id in ("F031", "F039", "F032"):
        first = table[frame_id, "bare", 0, "swap"]
        assert f"| {frame_id} | {first['construction']} | {first['split']} | {first['n']} | {trades(frame_id, 'bare')} |" in results
    for frame_id in ("F033", "F034", "F047", "F049", "F017", "F125"):
        assert trades(frame_id, "bare") == "0 / 0 / 0 / 0 / 0" and table[frame_id, "bare", 0, "swap"]["n"] == "128"
    assert "| F033, F034, F047, F049, F017, F125 | | | 128 each | 0 at every offset |" in results
    for skeleton in SWAP_SKELETONS[1:]:
        assert table["F031", skeleton, 0, "swap"]["n"] == "128"
        assert f"| `{skeleton}` | {trades('F031', skeleton)} | {trades('F039', skeleton)} | {table['F039', skeleton, 0, 'swap']['n']} |" in results
    same_class = [r for key, r in table.items() if key[3] == "same class"]
    unchanged, n = sum(int(r["unchanged"]) for r in same_class), sum(int(r["n"]) for r in same_class)
    assert f"under `same class` {unchanged:,} of {n:,} outputs are the original translation" in results
    random_trades = sum(int(r["complete_trades"]) for key, r in table.items() if key[3] == "random")
    assert f"under `random` {random_trades} outputs are complete trades" in results
    kept = {s: table["F039", s, 0, "swap"]["n"] for s in SWAP_SKELETONS}
    assert "for F039, " + ", ".join(f"{kept[s]} (`{s}`)" for s in ("bare", "det", "adj", "adv")) + f" and {kept['full']} (`full`)" in README
    assert len(SWAP_FRAMES) == 9 and "nine frames" in README
    f032 = [table["F032", "bare", offset, "swap"] for offset in SWAP_OFFSETS]
    assert (f"{sum(int(r['verb_traded']) for r in f032):,} of {sum(int(r['verb_slots']) for r in f032):,} verb slots and "
            f"{sum(int(r['noun_traded']) for r in f032):,} of {sum(int(r['noun_slots']) for r in f032):,} noun slots") in results


def test_fig8_sentences_are_the_tracked_ones():
    example = (RESULTS / "fig8_example.md").read_text()
    cells = {line.split("|")[1].strip(): line.split("|")[2].strip() for line in example.splitlines() if line.startswith("| ")}
    results = section("Results of the interventions")
    assert f"Its translation is `{cells['Original translation']}` and its traded target `{cells['Traded target']}`" in results
    assert f"the model outputs `{cells['Output under the swap, position offset 0']}` at position offset 0" in results
    succeeded = [offset for offset in SWAP_OFFSETS if cells[f"Output under the swap, position offset {offset}"] == cells["Traded target"]]
    listed = ", ".join(str(offset) for offset in succeeded[:-1]) + f" and {succeeded[-1]}"
    assert f"the traded target at offsets {listed}." in results


def test_equality_section_states_the_one_differing_row():
    equality = section("Equality with the research code")
    row = next(r for r in rows("swap.csv") if (r["frame_id"], r["skeleton"], r["offset"], r["condition"]) == ("F031", "adv", "0", "random"))
    assert f"(F031, `adv`, offset 0, `random`) {row['unchanged']} outputs are unchanged where the research code's stored file has 94" in equality
    assert "rerun on the machine of these checks, also gives 93" in equality
    assert "674 of the 675 rows" in equality and len(rows("swap.csv")) == 675
