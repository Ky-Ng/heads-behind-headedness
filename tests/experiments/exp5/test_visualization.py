"""Tests of the results page of Experiment 5 (``visualization``, ``run_visualization``, ``page/``). No model: the page is
made from the saved files alone, and the tests of the saved files are skipped when no seed has been run.

Three things are checked against the files on disk, which are parsed here and not by the code under test: the data of
the page is every record of every seed's ``grids.json`` unchanged; the text of "What this grid shows" holds, for every
grid, only numbers computed here; and so does every finding and the section "Why M2 was redefined". The numbers are
computed here a second time, by code that shares nothing with ``visualization`` (:func:`leftover` then fails on any
number of a text that this file did not produce).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from experiments.exp5 import run_visualization
from experiments.exp5.closuregrid import blank_grid
from experiments.exp5.config import ADJ_INTO_VERB, CONTRAST_NAMES, DIRECTIONS, OFFSETS, RESULTS, VARIANTS, VERB_INTO_ADJ, VISUALIZATION
from experiments.exp5.gridreport import GRIDS_FILE, record, write_grids
from experiments.exp5.visualization import (
    MARKER, PAGE_FILE, PREFIX_FILE, SOURCES, SPLIT_FILE, findings, findings_html, measure, number, page_data, page_html, redefined, redefined_html,
    status_text, write_page,
)
from grammar import lexicon
from grammar.unused_words import UNUSED_WORDS

PAGE = VISUALIZATION / PAGE_FILE

SITES = ("Embedding", "Layer 0", "Layer 1", "Layer 2", "Layer 3")
"""The rows of every ``[site][position]`` array of a record, bottom to top."""

L = (1, 2, 3)
"""The rows of Layer 0, Layer 1 and Layer 2: the sites at which a cell is read for a verdict."""

CARRY, PART = 0.5, 0.2
"""The two cut-offs, typed here; :func:`test_pickers_and_cut_offs` compares them with the saved files."""

NOT_REPORTED = {43: 8, 45: 4, 46: 16}
"""Seed -> how many of its grids are not reported (fewer than 16 kept pairs), as the README's "What ran" states."""

LABELS = re.compile(
    r"`[^`]*`|C[1-5](?:-trained)?|M[012]\b|Layers? \d(?:, \d)*(?: (?:and|or|to) \d)?|[Ss]eeds? 4\d(?:, 4\d)*(?: and 4\d)?|Seed: 4\d"
    r"|[Oo]ffsets? \d+(?:, \d+)*(?: (?:and|or) \d+)?|near 1\b|value of 1\b")
"""Names in a text that hold a digit and are not numbers computed from the files: code, contrasts, measurements, layers,
seeds and offsets. Where a seed, layer or offset is itself a result (the seed with the largest value, ...), the
expected fragment of the test names it."""


# ----------------------------------------------------------------------------------------------------------------------
# the saved files, read here; numbers written here
# ----------------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def disk() -> dict[int, dict[str, Any]]:
    """Seed -> its ``grids.json`` (whole file as ``file``, its records as ``grids``) and ``prefix_check.json`` (or ``None``)."""
    found = {}
    for path in sorted(RESULTS.glob(f"seed*/{GRIDS_FILE}")):
        seed, file = int(path.parent.name.removeprefix("seed")), json.loads(path.read_text())
        prefix = path.parent / PREFIX_FILE
        found[seed] = {"file": file, "grids": file["grids"], "prefix": json.loads(prefix.read_text()) if prefix.is_file() else None, "folder": path.parent}
    if not found:
        pytest.skip(f"no seed has a {GRIDS_FILE} under {RESULTS}")
    return found


@pytest.fixture(scope="module")
def data() -> dict[str, Any]:
    """The data of the page, made now from the files on disk."""
    return page_data()


@pytest.fixture(scope="module")
def on_page() -> dict[str, Any]:
    """The data inside the page on disk."""
    if not PAGE.is_file():
        pytest.skip(f"{PAGE} is not on disk: run experiments/exp5/run_visualization.py")
    found = re.search(r'<script type="application/json" id="exp5-data">(.*?)</script>', PAGE.read_text(), re.S)
    return json.loads(found.group(1))


@pytest.fixture(scope="module")
def reported(disk) -> list[dict[str, Any]]:
    """Every reported record of every seed, by the rule of the design: at least 16 kept pairs."""
    return [rec for seed in sorted(disk) for rec in disk[seed]["grids"].values() if rec["n_kept"] >= 16]


@pytest.fixture(scope="module")
def found(data) -> dict[str, dict[str, Any]]:
    """The findings of the page by their id."""
    return {finding["id"]: finding for finding in findings(data)}


def n(value: float, decimals: int = 2, signed: bool = False) -> str:
    """A number as the page writes it: a true minus sign, kept on a negative number that rounds to zero."""
    return ("−" if value < 0 else "+" if signed else "") + f"{abs(value):.{decimals}f}"


def m(value: float) -> str:
    """A mean beside a verdict: two decimals, more where two would show a cut-off that the mean is below."""
    for decimals in range(2, 7):
        text = n(value, decimals)
        if not any(value < cut <= float(text.replace("−", "-")) for cut in (PART, CARRY)):
            return text
    return text


def rng(values: Any, decimals: int = 2, signed: bool = False) -> str:
    """``low to high``, or one number when both are written alike."""
    values = list(values)
    low, high = n(min(values), decimals, signed), n(max(values), decimals, signed)
    return low if low == high else f"{low} to {high}"


def listed(items: Any, last: str = "and") -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    items = [str(item) for item in items]
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {last} {items[-1]}"


def seeds_of(seeds: Any) -> str:
    """``seed 42`` or ``seeds 42 and 43``."""
    seeds = list(seeds)
    return ("seed " if len(seeds) == 1 else "seeds ") + listed(seeds)


def offsets_of(offsets: Any, last: str = "and") -> str:
    """``offset 50`` or ``offsets 50 and 99``."""
    offsets = list(offsets)
    return ("offset " if len(offsets) == 1 else "offsets ") + listed(offsets, last)


def column(rec: dict[str, Any], what: str) -> int:
    """The column of the shared verb (``"verb"``) or of the swapped word (``"swap"``) in a record's arrays."""
    return rec["positions"].index(rec["layout"][what])


def at(rec: dict[str, Any], key: str, site: int, what: str = "verb", part: str = "mean") -> Any:
    """One cell of a measurement of a record."""
    return rec[key][part][site][column(rec, what)]


def flip(rec: dict[str, Any], site: int) -> float:
    """The share of the kept pairs whose top prediction is the counterfactual's word, with the patch at the shared verb."""
    return rec["roles"]["after"][1][site][column(rec, "verb")]


def another(rec: dict[str, Any], site: int) -> float:
    """The share of the kept pairs whose top prediction is another word, with the patch at the shared verb."""
    return rec["roles"]["after"][2][site][column(rec, "verb")]


def error(rec: dict[str, Any], key: str, site: int) -> float:
    """The standard error of a mean at the shared verb."""
    return at(rec, key, site, part="std") / rec["n_kept"] ** 0.5


def carried(rec: dict[str, Any]) -> list[int]:
    """The rows of :data:`L` at which M2 at the shared verb is at least the cut-off."""
    return [site for site in L if at(rec, "m2", site) >= CARRY]


def soft(rec: dict[str, Any], site: int, cut: float = CARRY) -> bool:
    """Whether the mean of M2 at the shared verb is within two standard errors of a cut-off."""
    return abs(at(rec, "m2", site) - cut) < 2 * error(rec, "m2", site)


def only(records: list[dict[str, Any]], **keys: Any) -> list[dict[str, Any]]:
    """The records whose entries equal the given ones."""
    return [rec for rec in records if all(rec[key] == value for key, value in keys.items())]


def words(rec: dict[str, Any], offset: bool = False) -> str:
    """``seed 43, C2 bare`` or ``seed 43, C2 bare at offset 50``."""
    return f"seed {rec['seed']}, {rec['contrast']} {rec['variant']}" + (f" at offset {rec['offset']}" if offset else "")


def flat(cells: Any) -> list[Any]:
    """Every entry of nested lists."""
    return [value for row in cells for value in flat(row)] if isinstance(cells, list) else [cells]


def text_of(finding: dict[str, Any]) -> str:
    """The title and body of a finding as one text; a cell of a table is written ``head: cell``."""
    parts = [finding["title"]]
    for item in finding["body"]:
        parts += [item] if isinstance(item, str) else [" | ".join(f"{head}: {cell}" for head, cell in zip(item["head"], row)) for row in item["rows"]]
    return "\n".join(parts)


def leftover(text: str, fragments: Any, optional: Any = ()) -> list[str]:
    """The numbers of a text that are in no fragment computed by the test.

    Every fragment must be in the text. One of the ``optional`` fragments must be, when there are any: they are the
    cells that tie for a largest or smallest value, of which the text names one.
    """
    fragments, optional = list(fragments), list(optional)
    for fragment in fragments:
        assert fragment in text, f"not in the text: {fragment!r}\n{text}"
    assert not optional or any(fragment in text for fragment in optional), f"none of {optional!r} in the text\n{text}"
    for fragment in sorted(fragments + optional, key=len, reverse=True):
        text = text.replace(fragment, " ")
    return re.findall(r"\S*\d\S*", LABELS.sub(" ", text))


def one_of(text: str, options: Any) -> str:
    """The text without the one of the ``options`` that it holds: the cells that tie for a largest value, of which the text names one."""
    held = [option for option in options if option in text]
    assert held, f"none of {list(options)!r} in the text\n{text}"
    return text.replace(held[0], " ")


def made_up(results: Path, seed: int, n_kept: int = 9) -> dict[str, Any]:
    """Write a made-up ``grids.json`` of one grid that kept ``n_kept`` pairs, fewer than a grid needs; return its record."""
    rec = record(blank_grid("C1", "bare", VERB_INTO_ADJ), seed)
    rec["n_kept"], rec["kept_text"] = n_kept, f"{n_kept} of {rec['n_pairs']} pairs translated"
    write_grids(results / f"seed{seed}" / GRIDS_FILE, seed, [rec])
    return rec


# ----------------------------------------------------------------------------------------------------------------------
# the data of the page against the saved files
# ----------------------------------------------------------------------------------------------------------------------

def test_the_page_offers_exactly_the_seeds_on_disk(tmp_path, disk, data, on_page):
    assert data["seed_list"] == on_page["seed_list"] == sorted(disk)
    assert sorted(data["seeds"]) == [str(seed) for seed in sorted(disk)]
    assert page_data(tmp_path)["seed_list"] == [] and page_data(tmp_path)["default"]["seed"] is None
    made_up(tmp_path, 51)
    (tmp_path / "seed52").mkdir()  # a folder without grids.json is not a seed of the page
    assert page_data(tmp_path)["seed_list"] == [51] and page_data(tmp_path)["default"]["seed"] == 51


def test_every_record_of_every_seed_is_on_the_page_unchanged(disk, data, on_page):
    total = 0
    for source in (data, on_page):
        for seed, saved in disk.items():
            grids = source["seeds"][str(seed)]["grids"]
            assert sorted(grids) == sorted(saved["grids"])
            for name, rec in saved["grids"].items():
                assert {key: value for key, value in grids[name].items() if key != "blank_line"} == rec, (seed, name)
                total += 1
    assert total == 2 * sum(len(saved["grids"]) for saved in disk.values())
    names = {f"{name}_{variant}_{direction}_offset{offset}" for name in CONTRAST_NAMES for variant in VARIANTS for direction in DIRECTIONS for offset in OFFSETS}
    for seed, saved in disk.items():
        assert set(saved["grids"]) <= names, seed  # the page finds a grid by this name


def test_the_extra_checks_on_the_page_are_the_saved_files(disk, data, on_page):
    for source in (data, on_page):
        for seed, saved in disk.items():
            assert source["seeds"][str(seed)]["prefix"] == saved["prefix"]
        split = RESULTS / SPLIT_FILE
        assert source["limit_split"] == (json.loads(split.read_text()) if split.is_file() else None)


def test_the_page_on_disk_is_current(data, on_page):
    assert on_page == json.loads(json.dumps(data))  # the data first: its difference is the readable one
    assert PAGE.read_text() == page_html(data), "run experiments/exp5/run_visualization.py again"


def test_pickers_and_cut_offs(disk, data):
    assert data["contrast_order"] == list(CONTRAST_NAMES) and data["variants"] == list(VARIANTS) and data["offsets"] == list(OFFSETS)
    assert [group["label"] for group in data["contrast_groups"]] == ["C1 to C5", "Trained versions"]
    assert [name for group in data["contrast_groups"] for name in group["names"]] == list(CONTRAST_NAMES)
    assert [direction["name"] for direction in data["directions"]] == list(DIRECTIONS)
    glosses = {direction["name"]: direction["gloss"] for direction in data["directions"]}
    assert glosses == {VERB_INTO_ADJ: "verb sentence copied into adjective sentence", ADJ_INTO_VERB: "adjective sentence copied into verb sentence"}
    assert [one["key"] for one in data["measurements"]] == ["m2", "m1", "m0"] and data["site_labels"] == list(SITES)
    assert data["default"] == {"contrast": "C1", "variant": "bare", "direction": ADJ_INTO_VERB, "seed": min(disk), "offset": 0, "site": "Layer 1", "colour": "m2"}
    for saved in disk.values():
        file = saved["file"]
        assert (file["carries"], file["partial"], file["min_kept"]) == (data["carries"], data["partial"], data["min_kept"]) == (CARRY, PART, 16)
        assert file["site_labels"] == list(SITES) and file["roles"] == data["roles"] == ["original", "counterfactual", "other"]
        assert file["step"] == data["step"]
        for rec in saved["grids"].values():
            tile = data["contrasts"][rec["contrast"]]
            assert (tile["closes_adjective"], tile["closes_verb"], tile["note"]) == (rec["closes_adjective"], rec["closes_verb"], rec["note"])
            original, counterfactual = ("adjective sentence", "verb sentence") if rec["direction"] == VERB_INTO_ADJ else ("verb sentence", "adjective sentence")
            assert (rec["original"], rec["counterfactual"]) == (original, counterfactual)


# ----------------------------------------------------------------------------------------------------------------------
# grids that are not reported
# ----------------------------------------------------------------------------------------------------------------------

def test_the_real_grids_that_are_not_reported_are_blank_with_their_kept_count(disk, data):
    for seed, count in NOT_REPORTED.items():
        if seed not in disk:
            continue
        grids = data["seeds"][str(seed)]["grids"]
        blank = [rec for rec in disk[seed]["grids"].values() if rec["n_kept"] < 16]
        assert len(blank) == count and all(not rec["reported"] for rec in blank), seed
        for rec in blank:
            shown, summary = grids[rec["name"]], data["seeds"][str(seed)]["summaries"][rec["name"]]
            kept = f"{rec['n_kept']} of {rec['n_pairs']} pairs translated"
            assert shown["kept_text"] == kept and shown["blank_line"] == f"Not reported: {kept}, fewer than the 16 a grid needs."
            for key in ("m2", "m1", "m0", "mrel"):
                assert set(flat(shown[key]["mean"])) == set(flat(shown[key]["std"])) == {None}, (seed, rec["name"], key)
            assert set(flat(shown["m2"]["verdict"])) == {"not reported"}
            assert len(summary) == 2 and summary[0].startswith(f"This grid is not reported: {kept}, fewer than the 16 a grid needs.")
            sentences = (f"The model translates the {rec['original']} in {rec['n_translated_original']} of the {rec['n_pairs']} pairs and the "
                         f"{rec['counterfactual']} in {rec['n_translated_counterfactual']}.")
            assert summary[0].endswith(sentences) and "no cell has a number" in summary[1]
            assert shown["pair0"]["original"]["tokens"] and shown["layout"]["read"]  # the picture is still drawn: pair 0 and the positions
    if 45 in disk:
        assert data["seeds"]["45"]["grids"]["C1_bare_adj_into_verb_offset0"]["kept_text"] == "5 of 64 pairs translated"


def test_every_other_grid_has_a_number_in_every_cell(disk, data):
    for seed, saved in disk.items():
        for rec in saved["grids"].values():
            shown = data["seeds"][str(seed)]["grids"][rec["name"]]
            if rec["n_kept"] < 16:
                continue
            assert shown["reported"] and shown["blank_line"] is None
            assert all(isinstance(value, float) for key in ("m2", "m0", "mrel") for value in flat(shown[key]["mean"]) + flat(shown[key]["std"]))
            has_m1 = rec["contrast"] not in ("C4", "C5")
            assert shown["m1"]["reported"] == has_m1 and (shown["m1"]["not_reported_because"] is None) == has_m1
            assert all((value is not None) == has_m1 for value in flat(shown["m1"]["mean"]))


def test_a_made_up_seed_without_a_reported_grid_makes_a_page(tmp_path):
    rec = made_up(tmp_path / "results", 43)
    made = page_data(tmp_path / "results")
    shown = made["seeds"]["43"]["grids"][rec["name"]]
    assert not shown["reported"] and shown["blank_line"] == "Not reported: 9 of 64 pairs translated, fewer than the 16 a grid needs."
    assert findings(made) == [] and redefined(made) == [] and made["limit_split"] is None and made["seeds"]["43"]["prefix"] is None
    text = page_html(made)
    assert "No seed has a reported grid on disk" in text and "has not been run for any seed on disk" in text
    assert status_text(made) == "Seed 43, step 75,000: 1 grids, 0 reported; seed 43 has 1 of 96 grids. Not in the paper."
    assert "9 of 64 pairs translated" in text and not MARKER.search(text)


# ----------------------------------------------------------------------------------------------------------------------
# "What this grid shows": every sentence of every grid, from numbers computed here
# ----------------------------------------------------------------------------------------------------------------------

def layers(sites: Any) -> str:
    """``Layer 1`` or ``Layers 0 and 1``, from rows of :data:`L`."""
    sites = list(sites)
    return ("Layer " if len(sites) == 1 else "Layers ") + listed(site - 1 for site in sites)


def near_fragment(rec: dict[str, Any]) -> str:
    """The sentence of a summary on the means of M2 at the shared verb within two standard errors of a cut-off; empty when none is.

    Both cut-offs and every verdict: a mean just below a cut-off is flagged as one just above it is.
    """
    parts, cells = [], 0
    for cut in (CARRY, PART):
        near = [site for site in L if soft(rec, site, cut)]
        if near:
            many = len(near) > 1
            parts.append(f"the mean{'s' if many else ''} after {layers(near)} {'are' if many else 'is'} within two standard errors of the cut-off {cut} "
                         f"(standard error{'s' if many else ''} {listed(n(error(rec, 'm2', site), 3) for site in near)})")
            cells += len(near)
    if not parts:
        return ""
    sentence = ", and ".join(parts)
    return f"{sentence[0].upper()}{sentence[1:]}, so {'those verdicts are' if cells > 1 else 'that verdict is'} not firm."


def summary_fragments(rec: dict[str, Any]) -> list[str]:
    """The parts of the summary of a reported grid that hold its numbers."""
    means, carrying = [at(rec, "m2", site) for site in L], carried(rec)
    partial = [site for site in L if PART <= at(rec, "m2", site) < CARRY]
    fragments = [f"M2 at the shared verb (position {rec['layout']['verb']}) is {m(means[0])} after Layer 0, {m(means[1])} after Layer 1 and {m(means[2])} after Layer 2."]
    if carrying:
        fragments.append(f"It carries after {layers(carrying)} (flip rate {listed(n(flip(rec, site)) for site in carrying)}).")
    elif partial:
        fragments.append(f"It is partial after {layers(partial)} and carries at none of the three.")
    else:
        fragments.append("It neither carries nor is partial at any of the three.")
    if near_fragment(rec):
        fragments.append(near_fragment(rec))
    swap = [at(rec, "m2", site, "swap") for site in (0, 1, 2, 3)]
    fragments.append(f"At the swapped word (position {rec['layout']['swap']}) M2 is {m(swap[0])} at the Embedding and {m(swap[1])}, {m(swap[2])} and {m(swap[3])} after "
                     "Layers 0, 1 and 2;")
    if rec["contrast"] in ("C4", "C5"):
        fragments.append(f"M1 is not reported for {rec['contrast']}: {rec['m1']['not_reported_because']}.")
    else:
        fragments.append(f"M1 at the shared verb is {m(at(rec, 'm1', 1))}, {m(at(rec, 'm1', 2))} and {m(at(rec, 'm1', 3))} after Layers 0, 1 and 2.")
    quiet = max(abs(at(rec, "m0", site)) for site in range(5))
    fragments.append(f"The control M0 is {n(at(rec, 'm0', 1, 'swap'))} at the swapped word after Layer 0, and its largest absolute mean at the shared verb, over "
                     f"the five sites, is {n(quiet, 3)}. {rec['n_kept']} of {rec['n_pairs']} pairs translated.")
    if rec["direction"] == VERB_INTO_ADJ:
        fragments.append("With the patch at the shared verb after Layer 0, 1 or 2, the largest share of the kept pairs with another word as the top prediction is "
                         f"{n(max(another(rec, site) for site in L))}, and with the counterfactual's word {n(max(flip(rec, site) for site in L))}. A mean near 0.5 here "
                         "says that the shared verb is no longer preferred, not that the swapped verb is written.")
    return fragments


def test_what_this_grid_shows_holds_only_numbers_computed_here(disk, data, on_page):
    for seed, saved in disk.items():
        assert on_page["seeds"][str(seed)]["summaries"] == data["seeds"][str(seed)]["summaries"]
        for name, rec in saved["grids"].items():
            summary = data["seeds"][str(seed)]["summaries"][name]
            if rec["n_kept"] < 16:
                continue
            assert len(summary) == (5 if rec["direction"] == VERB_INTO_ADJ else 4), (seed, name)
            assert leftover(" ".join(summary), summary_fragments(rec)) == [], (seed, name)
            assert ("Caution for `verb_into_adj`" in summary[-1]) == (rec["direction"] == VERB_INTO_ADJ)
            assert ("not firm" in summary[0]) == bool(near_fragment(rec)) and "at most" not in " ".join(summary), (seed, name)


def test_what_this_grid_shows_flags_a_mean_on_either_side_of_either_cut_off(disk, data, reported):
    """A mean just below a cut-off is flagged as one just above it, and a number beside a verdict never reads as a cut-off it is below."""
    below = [rec for rec in reported if not carried(rec) and any(soft(rec, site) for site in L)]
    low = [rec for rec in reported if any(soft(rec, site, PART) for site in L)]
    assert below and low
    for rec in below + low:
        assert "not firm" in data["seeds"][str(rec["seed"])]["summaries"][rec["name"]][0], (rec["seed"], rec["name"])
    under = [(rec, value) for rec in reported for site in range(4) if (value := at(rec, "m2", site, "swap")) < CARRY and f"{value:.2f}" == "0.50"
             or value < PART and f"{value:.2f}" == "0.20"]
    assert under  # the saved files hold means at the swapped word that two decimals would write as a cut-off
    for rec, value in under:
        second = data["seeds"][str(rec["seed"])]["summaries"][rec["name"]][1]
        assert m(value) in second and float(m(value)) < (CARRY if value >= PART else PART), (rec["seed"], rec["name"], value)


def test_what_the_figure_grid_of_the_readme_shows(disk, data):
    if 42 not in disk:
        pytest.skip("seed 42 has not been run")
    rec = disk[42]["grids"]["C3_bare_adj_into_verb_offset0"]
    first = data["seeds"]["42"]["summaries"][rec["name"]][0]
    assert carried(rec) == [2] and soft(rec, 2)  # it carries after Layer 1 only, through a mean on the cut-off
    assert "It carries after Layer 1" in first and "The mean after Layer 1 is within two standard errors of the cut-off 0.5" in first and "not firm" in first


# ----------------------------------------------------------------------------------------------------------------------
# the findings: every number computed here a second time
# ----------------------------------------------------------------------------------------------------------------------

def carry_cell(grids: list[dict[str, Any]]) -> str:
    """``5 of 16 (0 / 5 / 0)``: the grids that carry at the shared verb, and those that carry after each layer."""
    per = [sum(at(rec, "m2", site) >= CARRY for rec in grids) for site in L]
    return f"{sum(bool(carried(rec)) for rec in grids)} of {len(grids)} ({per[0]} / {per[1]} / {per[2]})"


def test_finding_what_ran(disk, reported, found):
    every = [rec for seed in sorted(disk) for rec in disk[seed]["grids"].values()]
    blank = [rec for rec in every if rec["n_kept"] < 16]
    step = {saved["file"]["step"] for saved in disk.values()}.pop()
    fragments = [f"What ran: {len(every)} grids, {len(reported)} reported",
                 f"{len(every)} grids were run: {len(disk)} seeds ({listed(sorted(disk))}), {len({rec['contrast'] for rec in every})} contrasts, "
                 f"{len({rec['variant'] for rec in every})} variants, {len({rec['direction'] for rec in every})} directions and "
                 f"{len({rec['offset'] for rec in every})} offsets, with {listed(sorted({rec['n_pairs'] for rec in every}))} pairs each.",
                 f"at step {step:,}.", f"{len(reported)} of the {len(every)} are reported.", "with fewer than 16 kept pairs is not reported"]
    for seed in sorted(disk):
        mine = only(blank, seed=seed)
        if mine:
            fragments.append(f"Seed {seed}: {len(mine)} grids are not reported, both directions of")
            assert len(mine) == NOT_REPORTED[seed]
            for rec in mine:
                twin = only(mine, contrast=rec["contrast"], variant=rec["variant"], offset=rec["offset"])
                assert len(twin) == 2 and twin[0]["n_kept"] == twin[1]["n_kept"]  # the two directions keep the same pairs
                fragments.append(f"{rec['contrast']} {rec['variant']} at offset {rec['offset']} ({rec['n_kept']} kept)")
    full = [seed for seed in sorted(disk) if not only(blank, seed=seed)]
    if full:
        fragments.append(f"{seeds_of(full).capitalize()} report{'s' if len(full) == 1 else ''} every grid.")
    assert leftover(text_of(found["ran"]), fragments) == []
    assert {rec["contrast"] for rec in blank} <= {"C1", "C2", "C3"} and "is of C1, C2 or C3" in text_of(found["ran"])
    assert len(reported) == len(every) - len(blank)


def test_finding_grids_that_carry_per_seed_and_offset(disk, reported, found):
    forward = only(reported, direction=ADJ_INTO_VERB)
    shares = {(seed, offset): (sum(bool(carried(rec)) for rec in grids), len(grids)) for seed in sorted(disk) for offset in OFFSETS
              if (grids := only(forward, seed=seed, offset=offset))}
    fragments = ["is at least 0.5 after"] + [f"Offset {offset}: {carry_cell(only(forward, seed=seed, offset=offset))}" for seed, offset in shares]
    ratio = {key: carrying / total for key, (carrying, total) in shares.items()}
    lows = [f"The smallest share is seed {seed} at offset {offset} ({shares[seed, offset][0]} of {shares[seed, offset][1]})" for seed, offset in ratio
            if ratio[seed, offset] == min(ratio.values())]
    highs = [f"the largest seed {seed} at offset {offset} ({shares[seed, offset][0]} of {shares[seed, offset][1]})" for seed, offset in ratio
             if ratio[seed, offset] == max(ratio.values())]
    assert len(lows) == 1 and len(highs) == 1
    text = text_of(found["carries"])
    assert leftover(text, fragments + lows + highs) == []
    assert ("In every seed at least one grid carries at every offset." in text) == all(carrying for carrying, _ in shares.values())


def test_finding_flip_rate(disk, reported, found):
    forward = only(reported, direction=ADJ_INTO_VERB)
    fragments, lowest = [], []
    for offset in OFFSETS:
        cells = [(at(rec, "m2", site), flip(rec, site)) for rec in only(forward, offset=offset) for site in L]
        carrying, others = [rate for mean, rate in cells if mean >= CARRY], [rate for mean, rate in cells if mean < CARRY]
        fragments.append(f"Offset {offset}: {rng(carrying)} in the {len(carrying)} cells that carry; in the {len(others)} that do not, the largest is {n(max(others))}.")
        lowest += carrying
    share = lambda rec, site, what: rec["roles"]["after"][2][site][column(rec, what)]  # noqa: E731  another word on top, patch at the shared verb or the swapped word
    top = {seed: max(share(rec, site, "verb") for rec in only(forward, seed=seed) for site in range(5)) for seed in sorted(disk)}
    most = max(top.values())
    where = [(rec, site) for rec in forward for site in range(5) if share(rec, site, "verb") == most]
    at_swap = max(share(rec, site, "swap") for rec in forward for site in range(5))
    there = [(rec, site) for rec in forward for site in range(5) if share(rec, site, "swap") == at_swap]
    never = [seed for seed in top if top[seed] == 0]
    fragments.append(f"the flip rate follows the mean ({rng(lowest)} in the cells that carry)")
    if never:
        fragments.append(f"; it is 0 in {seeds_of(never)}.")
    text = text_of(found["flip"])
    assert found["flip"]["title"].startswith("adj_into_verb: ") and "So with the patch at the shared verb, the top prediction in this direction is nearly always" in text
    at_verb = ("With the patch at the shared verb, at any of the five sites and any offset, the largest share of the kept pairs of a grid whose top prediction is "
               f"another word than the two verbs is {n(most)}")
    text = one_of(text, [f"{at_verb} ({words(rec, True)}, {SITES[site]})" for rec, site in where])  # the cells that tie for the largest share: one is named
    text = one_of(text, [f"That is not so for a patch at the swapped word: there the largest such share is {n(at_swap)} ({words(rec, True)}, {SITES[site]})"
                         for rec, site in there])
    assert leftover(text, fragments) == []
    assert at_swap > 0.5 > most  # why the sentence on the two verbs is about a patch at the shared verb only
    button = found["flip"]["shows"][1]  # the button of the largest share selects the cell that holds it
    rec = disk[button["state"]["seed"]]["grids"]["_".join([button["state"]["contrast"], button["state"]["variant"], ADJ_INTO_VERB, f"offset{button['state']['offset']}"])]
    assert share(rec, SITES.index(button["state"]["site"]), "verb") == most and button["state"]["position"] == rec["layout"]["verb"] and f"({n(most)})" in button["label"]


def test_finding_the_layer_at_which_the_shared_verb_carries(disk, reported, found):
    forward = only(reported, direction=ADJ_INTO_VERB)
    counts = {seed: [sum(at(rec, "m2", 3) >= CARRY for rec in only(forward, seed=seed, offset=offset)) for offset in OFFSETS] for seed in sorted(disk)}
    never, some = [seed for seed in counts if not any(counts[seed])], [seed for seed in counts if any(counts[seed])]
    fragments = ["Direction `adj_into_verb`; every count and mean of this finding is over the reported grids of that direction."]
    assert found["layer"]["title"].startswith("adj_into_verb: ")
    if never:
        largest = [max(at(rec, "m2", 3) for rec in only(forward, seed=seed)) for seed in never]
        early = [[sum(at(rec, "m2", site) >= CARRY for rec in only(forward, seed=seed)) for seed in never] for site in (1, 2)]
        fragments += [f"No grid of {seeds_of(never)} carries at the shared verb after Layer 2, at any offset.",
                      f"The largest mean there is {listed(n(value) for value in largest)}.",
                      f"after Layer 0 in {listed(early[0])} cells and after Layer 1 in {listed(early[1])}."]
        assert all(value < CARRY for value in largest)
    if some:
        every = [count for seed in some for count in counts[seed]]
        fragments.append(f"{seeds_of(some).capitalize()} carry after Layer 2 in {min(every)} to {max(every)} grids per offset" if len(some) > 1 else
                         f"{seeds_of(some).capitalize()} carries after Layer 2 in {min(every)} to {max(every)} grids per offset")
        if len(some) > 1:
            fragments.append("; ".join(f"seed {seed}: {', '.join(str(count) for count in counts[seed])}" for seed in some))
    assert leftover(text_of(found["layer"]), fragments) == []


def carry_phrase(status: dict[int, list[str] | None], variants: dict[int, int]) -> str | None:
    """Where one seed carries one contrast, as the finding words it; ``None`` when it carries at no offset.

    ``status``: offset -> the variants that carry there, or ``None`` when no variant is reported; ``variants``: offset
    -> how many variants are reported there.
    """
    where, absent = [offset for offset in OFFSETS if status[offset]], [offset for offset in OFFSETS if status[offset] is None]
    if not where:
        return None
    notes = []
    if len(where) == len(OFFSETS):
        text = "at every offset"
    elif len(where) + len(absent) == len(OFFSETS):
        text, notes = f"at {offsets_of(where)}", [f"not reported at {offsets_of(absent)}"]
    else:
        text = f"at {offsets_of(where)} only"
    lone = [status[offset][0] for offset in where if len(status[offset]) == 1 and variants[offset] == 2]
    if lone and len(lone) == len(where):
        notes.append(f"{lone[0]} only" if len(set(lone)) == 1 else "one variant per offset")
    elif lone:
        notes.append("not in both variants at every one")
    single = [status[offset][0] for offset in where if variants[offset] == 1]  # the other variant is not reported there
    for variant in dict.fromkeys(single):
        offsets = [offset for offset in where if variants[offset] == 1 and status[offset] == [variant]]
        notes.append(f"only {variant} is reported" + ("" if offsets == where else f" at {offsets_of(offsets)}"))
    return text + (f" ({'; '.join(notes)})" if notes else "")


def test_finding_the_contrasts_that_carry(disk, reported, found):
    forward, body = only(reported, direction=ADJ_INTO_VERB), found["contrast"]["body"]
    in_every_seed = []
    for name in CONTRAST_NAMES:
        phrases: dict[str, list[int]] = {}
        nowhere = []
        for seed in sorted(disk):
            grids = {offset: only(forward, seed=seed, contrast=name, offset=offset) for offset in OFFSETS}
            status = {offset: [rec["variant"] for rec in grids[offset] if carried(rec)] if grids[offset] else None for offset in OFFSETS}
            phrase = carry_phrase(status, {offset: len(grids[offset]) for offset in OFFSETS})
            assert any(grids.values()), (seed, name)  # every contrast is reported at some offset in every seed
            phrases.setdefault(phrase, []).append(seed) if phrase else nowhere.append(seed)
            rests_on_one = any(status[offset] and len(grids[offset]) == 1 for offset in OFFSETS)  # it carries where the other variant is not reported
            assert bool(phrase and "is reported" in phrase) == rests_on_one, (seed, name, phrase)
        parts = [f"{phrase} in {seeds_of(seeds)}" for phrase, seeds in phrases.items()] + ([f"at no offset in {seeds_of(nowhere)}"] if nowhere else [])
        assert f"- {name}: " + "; ".join(parts) + "." in body, name
        for offset in OFFSETS:
            reporting = [seed for seed in sorted(disk) if only(forward, seed=seed, contrast=name, offset=offset)]
            if reporting and all(any(carried(rec) for rec in only(forward, seed=seed, contrast=name, offset=offset)) for seed in reporting):
                in_every_seed.append((name, offset))
    assert ("No contrast carries in every seed that reports it, at any of the three offsets." in body) == (not in_every_seed)
    assert "Where that rests on one variant, the brackets say so" in body[0] and found["contrast"]["title"].startswith("adj_into_verb: ")
    parts = []
    for name in ("C1", "C2", "C3"):
        gaps = []
        for rec in only(forward, contrast=name, offset=0):
            twin = only(forward, seed=rec["seed"], contrast=f"{name}-trained", variant=rec["variant"], offset=0)
            if twin:
                gaps.append((max(abs(at(rec, "m2", site) - at(twin[0], "m2", site)) for site in L), rec))
        gap, rec = max(gaps, key=lambda item: item[0])
        assert sum(item[0] == gap for item in gaps) == 1
        parts.append(f"{n(gap)} for {name} ({words(rec)}, {rec['n_kept']} kept pairs)")
    sentence = "at offset 0 the largest difference of a mean of M2 at the shared verb is " + listed(parts)
    lines = [f"- {name}: " for name in CONTRAST_NAMES]
    rest = "\n".join(item for item in body if not any(item.startswith(line) for line in lines))  # the lines per contrast are compared whole above
    assert leftover(found["contrast"]["title"] + "\n" + rest, [sentence]) == []


def test_finding_offsets(disk, reported, found):
    by_key = {(rec["seed"], rec["contrast"], rec["variant"], rec["direction"], rec["offset"]): rec for rec in reported}
    main = lambda rec: by_key.get((rec["seed"], rec["contrast"], rec["variant"], rec["direction"], 0))  # noqa: E731
    medians, changed, totals, moves = [], [], [], []
    for seed in sorted(disk):
        for offset in (50, 99):
            pairs = [(main(rec), rec) for rec in only(reported, seed=seed, offset=offset) if main(rec)]
            gaps = [abs(at(there, "m2", site) - at(here, "m2", site)) for here, there in pairs for site in L]
            medians.append(float(np.median(gaps)))
            changed.append(sum(at(here, "m2", site, part="verdict") != at(there, "m2", site, part="verdict") for here, there in pairs for site in L))
            totals.append(len(gaps))
            moves += [(abs(at(there, "m2", site) - at(here, "m2", site)), here, there, site) for here, there in pairs for site in L]
    gap, here, there, site = max(moves, key=lambda item: item[0])
    assert sum(item[0] == gap for item in moves) == 1
    forward = [rec for rec in only(reported, direction=ADJ_INTO_VERB) if rec["offset"] != 0]
    compared = [rec for rec in forward if main(rec)]
    differ = [rec for rec in compared if bool(carried(rec)) != bool(carried(main(rec)))]
    alone = [rec for rec in forward if not main(rec)]
    gained = [rec for rec in alone if carried(rec)]
    fragments = ["Each grid at offsets 50 or 99 is compared with the same grid at offset 0",
                 f"the largest median change of the mean of M2 at the shared verb (Layers 0 to 2), over the seeds and offsets, is {n(max(medians))}.",
                 f"the largest change is {n(gap)} ({words(here)}, `{here['direction']}`, {SITES[site]}: {n(at(here, 'm2', site))} at offset 0, "
                 f"{n(at(there, 'm2', site))} at offset {there['offset']}).",
                 f"{min(changed)} to {max(changed)} of the {min(totals)} to {max(totals)} shared-verb cells of a seed and offset have another verdict than at offset 0.",
                 f"is the same as at offset 0 in {len(compared) - len(differ)} of {len(compared)} comparisons. The {len(differ)} that differ: ",
                 *(f"{words(rec, True)} ({'gains' if carried(rec) else 'loses'} it)" for rec in differ),
                 f"{len(alone)} `adj_into_verb` grids at offsets 50 or 99 have no reported grid at offset 0 to be compared with",
                 f"{len(gained)} of them carry: ",
                 *(f"{words(rec, True)} ({n(max(at(rec, 'm2', s) for s in L))}, {rec['n_kept']} kept pairs)" for rec in gained)]
    shares = {seed: [(sum(bool(carried(rec)) for rec in grids), len(grids)) for offset in OFFSETS if (grids := only(reported, seed=seed, direction=ADJ_INTO_VERB, offset=offset))]
              for seed in sorted(disk)}
    width = {seed: max(a / b for a, b in shares[seed]) - min(a / b for a, b in shares[seed]) for seed in shares}
    widest = max(width, key=width.get)
    assert sum(value == width[widest] for value in width.values()) == 1
    fragments.append(f"is seed {widest}: " + ", ".join(f"{a} of {b}" for a, b in shares[widest]) + " at offsets 0, 50 and 99.")
    assert leftover(text_of(found["offsets"]), fragments) == []


def test_finding_verdicts_on_the_cut_off(reported, found):
    grids = only(reported, direction=ADJ_INTO_VERB, offset=0)
    cells = [(rec, site) for rec in grids for site in L]
    carrying, others = [cell for cell in cells if at(cell[0], "m2", cell[1]) >= CARRY], [cell for cell in cells if at(cell[0], "m2", cell[1]) < CARRY]
    on, below = [cell for cell in carrying if soft(*cell)], [cell for cell in others if soft(*cell)]
    alone = [rec for rec in grids if carried(rec) and all(soft(rec, site) for site in carried(rec))]
    fragments = [f"{len(on)} of {len(carrying)} carrying cells sit on the cut-off",
                 f"In `adj_into_verb` at offset 0, {len(on)} of the {len(carrying)} shared-verb cells that carry",
                 f"have a mean within two standard errors of 0.5, and {len(below)} of the {len(others)} that do not carry are within two standard errors below it.",
                 f"{len(alone)} grids carry at the shared verb through such a cell alone:"]
    for rec in alone:
        fragments += [f"{words(rec)}: {n(at(rec, 'm2', site))} after {SITES[site]}, standard error {n(error(rec, 'm2', site), 3)}, flip rate {n(flip(rec, site))}."
                      for site in carried(rec)]
    assert leftover(text_of(found["firm"]), fragments) == [] and found["firm"]["title"].startswith("adj_into_verb at offset 0: ")


def test_finding_the_limit_of_verb_into_adj(disk, reported, found):
    back = only(reported, direction=VERB_INTO_ADJ)
    cells = [(rec, site) for rec in back for site in L]
    top, most = max(at(rec, "m2", site) for rec, site in cells), max(flip(rec, site) for rec, site in cells)
    fragments = [f"(largest mean {n(top)})", "stops near 0.5", f"The largest mean of M2 is {n(top)}",
                 f"The largest share of the kept pairs of a grid whose top prediction becomes the counterfactual's word, the swapped verb, is {n(most)}",
                 "The 0.5 is an observation, not a bound."]
    optional = [f"({words(rec, True)}, {SITES[site]})" for rec, site in cells if at(rec, "m2", site) == top or flip(rec, site) == most]
    for offset in OFFSETS:
        mine = [(rec, site) for rec, site in cells if rec["offset"] == offset and at(rec, "m2", site) >= CARRY]
        per_seed = Counter(rec["seed"] for rec, _ in mine)
        fragments.append(
            f"At offset {offset}, {len(mine)} cells are at 0.5 or more and so carry by the cut-off ({', '.join(f'seed {seed}: {per_seed[seed]}' for seed in sorted(disk))}). "
            f"Their means are {rng(at(rec, 'm2', site) for rec, site in mine)}, their largest flip rate is {n(max(flip(rec, site) for rec, site in mine))}, and another word "
            f"is the top prediction in {rng(another(rec, site) for rec, site in mine)} of the kept pairs. {sum(soft(rec, site) for rec, site in mine)} of the {len(mine)} "
            "are within two standard errors of 0.5.")
    text = text_of(found["limit"])
    for fragment in optional:
        text = text.replace(fragment, " ")  # the two cells that hold the largest mean and the largest flip rate
    assert leftover(text, fragments) == [] and len(optional) == 2


def test_finding_which_logit_moves(found, data):
    split = RESULTS / SPLIT_FILE
    if not split.is_file():
        assert "split" not in found
        return
    saved = json.loads(split.read_text())
    fragments = [f"`run_limit_split.py`, offset {saved['offset']}, `{saved['direction']}`"]
    for site in saved["sites"]:
        rows = [row for row in saved["rows"] if row["site"] == site]
        rises = sum(row["d_swapped_mean"] > 0 for row in rows)
        larger = sum(abs(row["part_shared"]) > abs(row["part_swapped"]) for row in rows)
        fragments.append(
            f"After {site} ({len(rows)} grids): the shared verb's logit changes by {rng((row['d_shared_mean'] for row in rows), 1, True)}, which gives "
            f"{rng((row['part_shared'] for row in rows), 2, True)} of M2. The swapped verb's logit changes by {rng((row['d_swapped_mean'] for row in rows), 1, True)}, "
            f"which gives {rng((row['part_swapped'] for row in rows), 2, True)}; it rises in {rises} of the {len(rows)} grids. The shared verb's part is the larger in "
            f"absolute value in {larger} of {len(rows)}.")
        assert larger > len(rows) / 2  # "in most grids more of M2 comes from the shared verb's logit"
    assert leftover(text_of(found["split"]), fragments) == []
    assert saved["direction"] == VERB_INTO_ADJ and len(saved["rows"]) == len(saved["sites"]) * len({(row["seed"], row["contrast"], row["variant"]) for row in saved["rows"]})


def checks_of(disk: dict[int, dict[str, Any]], direction: str, seed: int | None = None) -> list[dict[str, Any]]:
    """The extra checks of one direction (of one seed, or of all) with at least 16 kept pairs."""
    return [one for s in sorted(disk) if disk[s]["prefix"] and seed in (None, s) for one in disk[s]["prefix"]["checks"].values()
            if one["direction"] == direction and one["n_kept"] >= 16]


def test_finding_the_two_positions_patched_together(disk, found):
    if not any(saved["prefix"] for saved in disk.values()):
        assert "joint" not in found
        return
    fragments = ["`run_prefix_check.py`, offset 0 only", "after Layer 0 or Layer 1"]
    for direction in DIRECTIONS:
        checks = checks_of(disk, direction)
        values = [one["m2"]["joint"]["swap_and_verb"][site]["value"]["mean"] for one in checks for site in ("Layer 0", "Layer 1")]
        low = sum(value < 0.9 for value in values)
        fragments.append(f"`{direction}`: {rng(values)} over {len(checks)} checks ({len(values)} cells); "
                         + (f"{low} of the {len(values)} cells are below 0.9." if low else "none is below 0.9."))
    assert leftover(text_of(found["joint"]).replace("`", "´"), [fragment.replace("`", "´") for fragment in fragments]) == []
    assert all(saved["prefix"]["offset"] == 0 and saved["prefix"]["joint_sites"] == ["Layer 0", "Layer 1"] for saved in disk.values() if saved["prefix"])


def test_finding_m1(disk, reported, found):
    with_m1 = [rec for rec in reported if rec["contrast"] not in ("C4", "C5")]
    assert all(rec["m1"]["reported"] for rec in with_m1) and not any(rec["m1"]["reported"] for rec in reported if rec["contrast"] in ("C4", "C5"))
    fragments = []
    for seed in sorted(disk):
        mine = only(with_m1, seed=seed)
        fragments.append(f"Seed: {seed} | Grids: {len(mine)} | " + " | ".join(f"Shared verb, {SITES[site]}: {rng(at(rec, 'm1', site) for rec in mine)}" for site in L))
    lowest = {seed: min(at(rec, "m1", 3) for rec in only(with_m1, seed=seed)) for seed in sorted(disk)}
    high, low = [seed for seed in lowest if lowest[seed] >= CARRY], [seed for seed in lowest if lowest[seed] < CARRY]
    fragments += [f"After Layer 2, the lowest M1 at the shared verb is {listed(n(lowest[seed], 4) for seed in high)} in {seeds_of(high)}",
                  f"in {len(high)} of {len(lowest)} seeds" if low else "in every seed"]
    for seed in low:
        parts = [f"{rng(at(rec, 'm1', 3) for rec in only(with_m1, seed=seed, direction=direction))} in its {len(only(with_m1, seed=seed, direction=direction))} "
                 f"`{direction}` grids" for direction in DIRECTIONS]
        fragments.append(f"Seed {seed} is the exception: after Layer 2 its M1 is {' and '.join(parts)}.")
    text = text_of(found["m1"])
    assert leftover(text.replace("`", "´"), [fragment.replace("`", "´") for fragment in fragments]) == []
    assert "nearly to the counterfactual's value" in text and all(lowest[seed] > 0.95 for seed in high)


def test_finding_m1_and_m2_in_the_same_cell(disk, reported, found):
    forward = [rec for rec in only(reported, direction=ADJ_INTO_VERB) if rec["contrast"] not in ("C4", "C5")]
    both = lambda rec, site: at(rec, "m1", site) >= CARRY and at(rec, "m2", site) >= CARRY  # noqa: E731
    fragments = ["where M1 is at least 0.5 and M2 carries"]
    for seed in sorted(disk):
        cells = []
        for offset in OFFSETS:
            grids = only(forward, seed=seed, offset=offset)
            per = [sum(both(rec, site) for rec in grids) for site in L]
            cells.append(f"Offset {offset}: {sum(any(both(rec, site) for site in L) for rec in grids)} of {len(grids)} ({per[0]} / {per[1]} / {per[2]})")
        fragments.append(f"Seed: {seed} | " + " | ".join(cells))
    every = only(reported, direction=ADJ_INTO_VERB)
    split = [seed for seed in sorted(disk) if min(at(rec, "m1", 3) for rec in only(forward, seed=seed)) >= CARRY
             and max(at(rec, "m2", 3) for rec in only(every, seed=seed)) < PART]
    if split:
        low = min(at(rec, "m1", 3) for seed in split for rec in only(forward, seed=seed))
        high = max(at(rec, "m2", 3) for seed in split for rec in only(every, seed=seed))
        earlier = sum(at(rec, "m2", 2) >= CARRY for seed in split for rec in only(every, seed=seed))
        fragments.append(f"In {seeds_of(split)}, at every offset, a patch at the shared verb after Layer 2 moves M1 (smallest mean {n(low)}) and not M2 (largest mean {n(high)}), "
                         f"while after Layer 1 M2 carries in {earlier} of their `adj_into_verb` grids.")
    text = text_of(found["same_cell"])
    assert leftover(text.replace("`", "´"), [fragment.replace("`", "´") for fragment in fragments]) == []
    assert "It does not show that they are one structure" in text and found["same_cell"]["title"].startswith("adj_into_verb: ")


def test_finding_the_control_m0(disk, reported, found):
    after = [at(rec, "m0", 1, "swap") for rec in reported]
    fragments = [f"The control M0 is {rng(after)} at the swapped word after Layer 0", f"it is {rng(after)} over the {len(reported)} reported grids"]
    low = {seed: [at(rec, "m0", 0, "swap") for rec in only(reported, seed=seed) if at(rec, "m0", 0, "swap") < 0.95] for seed in sorted(disk)}
    low = {seed: values for seed, values in low.items() if values}
    if low:
        fragments.append("At the Embedding it is below 0.95 in " + " and in ".join(f"{len(values)} grids of seed {seed} (lowest {n(min(values))})" for seed, values in low.items()))
    else:
        fragments.append("At the Embedding it is at least 0.95 in every grid.")
    moved = [(rec, site) for rec in reported for site in range(5) if abs(at(rec, "m0", site)) > 0.02]
    total = 5 * len(reported)
    fragments.append(f"At the shared verb its absolute mean is at most 0.02 in {total - len(moved):,} of {total:,} cells")
    fragments += [f"{words(rec, True)}, `{rec['direction']}`, {SITES[site]}: {n(abs(at(rec, 'm0', site)))}" for rec, site in moved]
    text = text_of(found["m0"])
    assert leftover(text.replace("`", "´"), [fragment.replace("`", "´") for fragment in fragments]) == []
    assert "That does not show that the position has no part in that choice." in text and "The cause is not examined" in text


def test_finding_the_swapped_words_column(disk, reported, found):
    main = only(reported, offset=0)
    largest = {seed: max(at(rec, "m2", 3, "swap") for rec in only(main, seed=seed)) for seed in sorted(disk) if only(main, seed=seed)}
    between = [(abs(rec["m2"]["mean"][site][col]), rec, site, rec["positions"][col]) for rec in reported for site in range(5)
               for col in range(column(rec, "swap") + 1, column(rec, "verb"))]
    top = max(between, key=lambda cell: cell[0])
    assert sum(cell[0] == top[0] for cell in between) == 1
    fragments = ["After Layer 2 at offset 0, the largest mean of M2 at the swapped word is, seed by seed (both directions): "
                 + ", ".join(f"seed {seed}: {n(value)}" for seed, value in largest.items()) + ".",
                 f"Of the {len(between):,} such cells of every reported grid, {sum(cell[0] >= 0.1 for cell in between)} reach 0.1 in absolute value; the largest is "
                 f"{n(top[0])} ({words(top[1], True)}, `{top[1]['direction']}`, position {top[3]}, {SITES[top[2]]})."]
    assert leftover(text_of(found["swap"]).replace("`", "´"), [fragment.replace("`", "´") for fragment in fragments]) == []


def kind_of(word: str) -> str:
    """The part of speech of a word, looked up in the lexicon's lists here (the names are the page's column heads)."""
    if word in UNUSED_WORDS:
        return "In no sentence of the data"
    for forms in lexicon.VERBS.values():
        for singular, plural in forms:
            if word in (singular, plural):
                return "Verb, singular form" if word == singular else "Verb, plural form"
    if any(word in pair for pair in lexicon.NOUNS):
        return "Noun"
    for name, group in (("Adjective", lexicon.ADJECTIVES), ("Adverb", lexicon.ADVERBS), ("Relativizer", lexicon.RELATIVIZERS)):
        if word in group:
            return name
    return "Determiner" if any(word in group for group in lexicon.DETERMINERS.values()) else "Other"


def test_finding_what_the_other_word_is(disk, reported, found, data):
    back, finding = only(reported, direction=VERB_INTO_ADJ, offset=0), found["other"]
    tables = [item for item in finding["body"] if not isinstance(item, str)]
    assert len(tables) == 2  # the shares from grids.json, and the parts of speech from the per-pair arrays
    rows = iter(tables[0]["rows"])
    for seed in sorted(disk):
        for site in L:
            mine = only(back, seed=seed)
            shares = [another(rec, site) for rec in mine]
            tags = mine[0]["other_words"]["tags"]
            rates = {tag: float(np.mean([rec["other_words"]["rates"][t][site][column(rec, "verb")] for rec in mine])) for t, tag in enumerate(tags)}
            best = max(rates.values())
            kinds = [f"{data['tag_text'][tag]} ({n(rate)})" for tag, rate in rates.items() if rate == best] if best > 0 else ["none"]
            row = next(rows)
            assert row[:4] == [str(seed), SITES[site], n(float(np.mean(shares))), rng(shares)] and row[4] in kinds, (seed, site)
    assert next(rows, None) is None

    # the parts of speech, counted here from the per-pair arrays: a top prediction is another word when it is neither the word the
    # original writes at its reading position nor the word the counterfactual writes at its own
    head, rows = tables[1]["head"], iter(tables[1]["rows"])
    for seed in sorted(disk):
        counts = {site: Counter() for site in L}
        for rec in only(back, seed=seed):
            with np.load(disk[seed]["folder"] / rec["arrays"]) as arrays:
                keep, col, vocab = arrays["keep"], column(rec, "verb"), arrays["vocab"]
                gold_original = arrays["tokens_original"][:, int(arrays["read"]) + 1]
                gold_counterfactual = arrays["tokens_counterfactual"][:, int(arrays["read_counterfactual"]) + 1]
                assert int(keep.sum()) == rec["n_kept"]
                for site in L:
                    top = vocab[arrays["top_after"][:, site, col]]
                    other = keep & (top != gold_original) & (top != gold_counterfactual)
                    counts[site].update(kind_of(str(word)) for word in top[other])
        for site in L:
            total, row = sum(counts[site].values()), next(rows)
            assert row[:3] == [str(seed), SITES[site], f"{total:,}"], (seed, site)
            assert set(counts[site]) <= set(head[3:]), (seed, site, set(counts[site]) - set(head[3:]))  # no part of speech is left out of the table
            assert row[3:] == [n(counts[site][kind] / total) if total else "none" for kind in head[3:]], (seed, site)
    assert next(rows, None) is None

    named: dict[tuple[int, str], list[tuple[float, dict[str, Any], int, str]]] = {}
    for rec in back:
        for site in L:
            for word in rec["other_words"]["words"][site][column(rec, "verb")]:
                if word["share"] > 0.5:
                    named.setdefault((rec["seed"], word["word"]), []).append((word["share"], rec, site, word["tag"]))
    fragments = ["of more than 0.5 of the kept pairs"] if named else ["of more than 0.5 of the kept pairs of a cell"]
    for (seed, word), cells in named.items():
        share, rec, site, tag = max(cells, key=lambda cell: cell[0])
        fragments.append(f"seed {seed}: ´{word}´, largest share {n(share)} ({rec['contrast']} {rec['variant']}, {SITES[site]}; {len(cells)} cell{'s' if len(cells) > 1 else ''}; "
                         f"{data['tag_text'][tag]})")
    prose = "\n".join([finding["title"], *(item for item in finding["body"] if isinstance(item, str))])
    assert leftover(prose.replace("`", "´"), fragments) == []
    assert finding["title"].startswith("verb_into_adj at offset 0: ") and (not named or "the kind of word it is in most of the pairs that predict it" in prose)


def test_findings_are_in_the_order_of_the_readme_and_say_what_is_not_established(found, data):
    assert list(found) == ["ran", "carries", "flip", "layer", "contrast", "offsets", "firm", "limit", "split", "joint", "m1", "same_cell", "m0", "swap", "other", "open"]
    assert leftover(text_of(found["open"]), []) == []  # no number
    text = text_of(found["open"])
    for claim in ("do not name the heads or MLPs", "Why the seeds differ", "That a cell which does not carry is unused", "Nothing on this page is in the paper"):
        assert claim in text, claim
    html = findings_html(data)
    assert html.count('<article class="finding"') == len(found) and html.count("Show the grid of:") == sum(bool(finding["shows"]) for finding in found.values())
    assert "one checkpoint each" in html and "none is typed in" in html
    scoped = {"carries": "adj_into_verb: ", "flip": "adj_into_verb: ", "layer": "adj_into_verb: ", "contrast": "adj_into_verb: ", "firm": "adj_into_verb at offset 0: ",
              "limit": "verb_into_adj: ", "split": "verb_into_adj at offset 0: ", "same_cell": "adj_into_verb: ", "other": "verb_into_adj at offset 0: "}
    for name, scope in scoped.items():  # a finding over one direction or one offset says so in its title
        assert name not in found or found[name]["title"].startswith(scope), name


def test_every_show_button_points_at_a_cell_that_holds_the_numbers_of_its_label(disk, found):
    count = 0
    for finding in found.values():
        for show in finding["shows"]:
            state = show["state"]
            assert set(state) == {"contrast", "variant", "direction", "seed", "offset", "site", "position", "colour"}
            rec = disk[state["seed"]]["grids"][f"{state['contrast']}_{state['variant']}_{state['direction']}_offset{state['offset']}"]
            assert state["site"] in SITES and state["position"] in rec["positions"] and state["colour"] in ("m2", "m1", "m0")
            site, col = SITES.index(state["site"]), rec["positions"].index(state["position"])
            allowed = {str(rec["n_kept"])}
            if rec["n_kept"] >= 16:
                allowed |= {n(rec[key]["mean"][site][col]) for key in ("m2", "m0")} | {n(rate[site][col]) for rate in rec["roles"]["after"]}
                allowed |= {n(word["share"]) for word in rec["other_words"]["words"][site][col]}
                if rec["m1"]["reported"]:
                    allowed.add(n(rec["m1"]["mean"][site][col]))
            numbers = re.findall(r"−?\d[\d.]*", LABELS.sub(" ", show["label"]))
            assert set(numbers) <= allowed, (finding["id"], show["label"], allowed)
            count += 1
    assert count >= 30


def test_why_m2_was_redefined(disk, data, reported):
    body = redefined(data)
    if not any(saved["prefix"] for saved in disk.values()):
        assert body == []
        return
    text, table = body
    value = lambda one, name, which: one[name][which]["value"]["mean"]  # noqa: E731
    cells = (("mrel", "source_swapped"), ("mrel", "words_swapped"), ("m2", "source_swapped"), ("m2", "words_swapped"))
    back, forward = ([rng(value(one, name, which) for one in checks_of(disk, direction)) for name, which in cells] for direction in DIRECTIONS)
    single = [max(value for rec in only(reported, direction=direction) for value in flat(rec["mrel"]["mean"])) for direction in DIRECTIONS]
    fragments = ["`run_prefix_check.py`, offset 0 only", f"the relativizer measurement is {back[0]} in `verb_into_adj` and {forward[0]} in `adj_into_verb`",
                 f"the largest mean of the relativizer measurement in a single cell is {n(single[0])} in `verb_into_adj` and {n(single[1])} in `adj_into_verb`",
                 f"With only the head-final words already written swapped, it is {back[1]} and {forward[1]}:",
                 f"The redefined M2 gives {back[2]} and {forward[2]} with the head-initial side swapped, and {back[3]} and {forward[3]} with the head-final words swapped",
                 "at least 16 kept pairs"]
    assert DIRECTIONS == (VERB_INTO_ADJ, ADJ_INTO_VERB) and "That swap is not an upper bound on a patch of one cell" in text and "could" not in text
    assert "so no cell of them brings it near 1" in text and max(single) < 0.6  # what the saved grids show; the whole-side swap bounds no single cell
    assert leftover(text.replace("`", "´"), [fragment.replace("`", "´") for fragment in fragments]) == []
    rows = iter(table["rows"])
    for seed in sorted(disk):
        for direction in DIRECTIONS:
            checks = checks_of(disk, direction, seed)
            if checks:
                assert next(rows) == [str(seed), f"`{direction}`", str(len(checks)), *(rng(value(one, name, which) for one in checks) for name, which in cells)]
    assert next(rows, None) is None
    # the claim of the section: with the head-initial side swapped the first design's measurement stays below the cut-off, and the redefined M2 is near 1
    assert all(value(one, "mrel", "source_swapped") < CARRY for direction in DIRECTIONS for one in checks_of(disk, direction))
    assert all(value(one, "m2", "source_swapped") > 0.95 for direction in DIRECTIONS for one in checks_of(disk, direction))
    assert all(part in redefined_html(data) for part in ("<table", "Relativizer measurement, head-initial side swapped"))


# ----------------------------------------------------------------------------------------------------------------------
# the page: one file, its words, its colours, its script
# ----------------------------------------------------------------------------------------------------------------------

def test_the_page_is_one_file_that_loads_nothing():
    text = PAGE.read_text()
    assert not MARKER.search(text)  # every place of the template is filled
    assert set(re.findall(r"https?://[^\s\"'`)<]+", text)) <= {"http://www.w3.org/2000/svg"}  # a namespace, not an address that is loaded
    for loader in ("<link", "@import", "url(", "fetch(", "XMLHttpRequest", "<iframe", "<img", "import(", " src=", "sendBeacon", "WebSocket", "EventSource"):
        assert loader not in text, loader
    assert text.count("<script") == text.count("</script>") == 3  # the theme, the data, the script of the page
    assert text.lower().startswith("<!doctype html>")


def test_the_first_screen_is_the_picture_and_the_long_text_comes_after():
    template = (SOURCES / "template.html").read_text()
    sections = ("top", "explorer", "summary", "across", "findings", "redefined", "howto", "table")
    places = [template.index(f'id="{section}"') for section in sections]
    assert places == sorted(places)
    header = template[places[0]:places[1]]
    assert header.count("<p") == 1 and "<!--exp5:status-->" in header  # one line of title and status over the explorer
    explorer = template[places[1]:places[2]]
    order = [explorer.index(f'id="{name}"') for name in ("controls", "picture-card", "picture", "grids-card", "grids", "legend", "reads")]
    assert order == sorted(order) and "<p>" not in explorer  # pickers, the picture, the three grids; no paragraph of prose before them
    for marker in ("findings_title", "findings", "redefined", "carries", "partial", "min_kept", "step"):
        assert f"<!--exp5:{marker}-->" in template[places[2]:], marker


def test_the_words_of_the_page(data):
    template, script = (SOURCES / "template.html").read_text(), (SOURCES / "page.js").read_text()
    text = PAGE.read_text()
    prose = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", template))  # the text of the template without its tags
    summaries = "\n".join(sentence for seed in data["seeds"].values() for summary in seed["summaries"].values() for sentence in summary)
    for source in (template, script, findings_html(data), redefined_html(data), summaries):
        assert not re.search(r"readout|read-out", source, re.I)
        assert not re.search(r"\b(sentence|pair|run) [AB]\b|\b[AB] (sentence|run)\b", source)
        assert "would write" not in source and "would have written" not in source  # no statement of what a number at or below 0 would write
    for term in ("adjective sentence", "verb sentence", "swapped word", "shared verb", "measurement", "carries", "partial", "counterfactual", "kept"):
        assert term in prose, term
        assert f"<b>{term}</b>" in template, term  # every term is defined, in bold, in "How to read this page"
    assert status_text(data) in text.replace("&#x27;", "'") and "Not in the paper" in status_text(data)
    assert "does not name the components" in prose and "does not show that the position is unused" in prose and "one checkpoint" in prose
    for key in ("contrast", "variant", "direction", "seed", "offset", "site", "position", "colour", "theme"):
        assert re.search(rf'"{key}"', script), key  # the keys of a state in the address


def css_variables(block: str) -> dict[str, str]:
    """The custom properties of one block of the stylesheet."""
    return dict(re.findall(r"(--[\w-]+):\s*([^;]+);", block))


def test_a_cell_at_zero_is_not_painted_in_the_colour_of_the_counterfactual():
    """The zero end of the ramp is its own near-neutral step in each theme, and the ramp runs one way in lightness."""
    style = (SOURCES / "style.css").read_text()
    blocks = re.findall(r"(?::root|:root:where\([^{]*\)|:root\[data-theme=\"dark\"\])\s*\{([^}]*)\}", style)
    themes = [css_variables(block) for block in blocks if "--seq-0" in block]
    assert len(themes) == 3  # light, dark by the system, dark by the toggle
    assert themes[1] == {key: value for key, value in themes[2].items() if key in themes[1]}  # the two dark blocks agree

    def channels(colour: str) -> tuple[float, float, float]:
        return tuple(int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))

    def lightness(colour: str) -> float:
        red, green, blue = channels(colour)
        return 0.2126 * red + 0.7152 * green + 0.0722 * blue

    for theme in themes:
        steps = [theme[f"--seq-{i}"] for i in range(8)]
        assert "--seq-8" not in theme and len(set(steps)) == 8
        assert steps[0] not in (theme["--cf-fill"], theme["--cf-solid"], theme["--role-counterfactual"])
        assert max(channels(steps[0])) - min(channels(steps[0])) < 0.06  # the zero step is nearly neutral: it has no blue of its own
        assert max(channels(theme["--cf-fill"])) - min(channels(theme["--cf-fill"])) > 0.15
        levels = [lightness(step) for step in steps]
        assert levels == sorted(levels) or levels == sorted(levels, reverse=True)
        assert abs(levels[0] - lightness(theme["--surface"])) < abs(levels[-1] - lightness(theme["--surface"]))  # zero is the end next to the surface
    assert "url(" not in style and "--recomputed" not in style  # no tint over the lattice: its cells are the heat map


def test_the_lattice_of_the_picture_is_the_heat_map():
    script = (SOURCES / "page.js").read_text()
    picture = script[script.index("function renderPicture("):script.index("function renderReads(")]
    assert 'g[colour.key].mean[site][k]' in picture and "heat(mean)" in picture and "text = fm(mean)" in picture  # every cell: its colour and its number
    assert 'class: "latgroup", tabindex: "0"' in picture and 'lattice.addEventListener("keydown", moveSelection)' in picture
    assert "select(SITES[site], p)" in picture and "hover(cell, () => cellInfo(g, site, k))" in picture
    assert 'style: `fill: ${inkOn(rgb)}`' in picture  # the number is in a text ink chosen for the cell, not in the ramp's colour
    info = script[script.index("function cellInfo("):script.index("// the pickers")]
    for part in ("standard error", "nearNote", "Relativizer measurement", "Raw difference, before", "On top: ", "Other words"):
        assert part in info, part
    assert "Math.sqrt(g.n_kept)" in script and "DATA.near_errors * error" in script
    assert "textContent" in script and "innerHTML" not in script  # the words of the data are never inserted as HTML


def test_a_finding_has_its_own_grid_and_a_jump_to_the_explorer_has_a_way_back():
    """Under a finding the grid of its cell is drawn; the picture of the explorer is one press away, and so is the way back."""
    template, script = (SOURCES / "template.html").read_text(), (SOURCES / "page.js").read_text()
    assert '<div class="backbar" id="back" hidden></div>' in template
    jump = script[script.index("  function update("):script.index("  function select(")]
    assert "history.replaceState({ exp5: origin.id, state: { ...state } }" in jump and 'history.pushState(null, "", hashText())' in jump  # Back leads back
    assert "Back to " in jump and "scrollIntoView" in jump and 'window.addEventListener("popstate"' in script
    preview = script[script.index("  function drawPreview("):script.index("  function buildFindings(")]
    assert "heatTable(g, key, st," in preview and "Show this in the explorer" in preview and "CAUTION" in preview and "nearNote" in preview
    across = script[script.index("  function renderAcross("):script.index("  function drawPreview(")]
    assert 'update({ seed }, true, fromAcross)' in across  # a small lattice shows its seed in the picture, as a cell of the matrix does
    assert 'tabindex: "0", role: "button"' in across and 'event.key === "Enter"' in across and "true, fromMatrix)" in across  # the matrix by keyboard
    assert 'node.addEventListener("focus"' in script[script.index("  function hover("):]  # the details of a cell without a pointer


def test_the_page_says_what_pair_0_predicts_only_where_pair_0_is_kept(disk, data):
    """Pair 0 is drawn in every picture; where it is not a kept pair its next words are the correct ones, not predictions."""
    script = (SOURCES / "page.js").read_text()
    reads = script[script.index("  function renderReads("):script.index("  function heatTable(")]
    first = script[script.index("  function renderRedefined("):script.index("  function drawPreview(")]
    assert reads.count("the original predicts") == 1 and "Pair 0 is not a kept pair" in reads
    assert 0 < reads.index("the original predicts") - reads.index("P.kept ?") < 40  # "predicts" is said by the pair, not by the grid
    assert first.count("P.kept ?") >= 2 and "the correct next word is" in first
    lost = [rec for saved in disk.values() for rec in saved["grids"].values() if rec["n_kept"] >= 16 and not rec["pair0"]["kept"]]
    assert lost  # reported grids whose pair 0 is not kept are on disk: the wording above is used
    for rec in lost:
        assert data["seeds"][str(rec["seed"])]["grids"][rec["name"]]["pair0"]["kept"] is False


def test_the_explorer_has_the_caution_of_verb_into_adj_and_terms_are_defined_before_their_use(data):
    template, script = (SOURCES / "template.html").read_text(), (SOURCES / "page.js").read_text()
    caution = "this says that the shared verb is no longer preferred, not that the swapped verb is written"
    picture = script[script.index("  function renderPicture("):script.index("  function renderReads(")]
    reads = script[script.index("  function renderReads("):script.index("  function heatTable(")]
    assert caution in script and "cautioned(g, si, ci)" in picture and "cautioned(g, si, ci)" in reads  # beside the verdict, under the picture and in the card
    assert 'g.direction === "verb_into_adj" && g.positions[ci] === g.layout.verb' in script and "nearLine(" in picture  # and a mean on a cut-off is said there
    places = {name: template.index(f'id="{name}"') for name in ("summary", "across", "redefined", "howto")}
    summary, why = template[places["summary"]:places["across"]], template[places["redefined"]:places["howto"]]
    assert "<b>flip rate</b>" in summary and "<b>standard error</b>" in summary  # "What this grid shows" uses both
    assert why.index("<b>relativizer measurement</b>") < why.index("<!--exp5:redefined-->")  # named before the generated numbers use it
    decision = why[why.index("<b>The decision</b>"):]
    assert "the last word written is the same noun" in decision and "are not the same in the two" in decision and "the same up to" not in decision
    assert "no head-initial patch could" not in why + redefined_html(data)
    howto = template[places["howto"]:]
    assert "the kind of word it is in most of the pairs that predict it" in howto and "in its own pair" not in howto


def functions(script: str, *names: str) -> str:
    """The sources of some top-level functions and one-line constants of the page's script."""
    parts = []
    for name in names:
        found = re.search(rf"  function {name}\(.*?\n  \}}\n", script, re.S) or re.search(rf"  const {name} = .*\n", script)
        parts.append(found.group(0))
    return "".join(parts)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed: the script of the page cannot be run here")
def test_the_page_writes_numbers_as_the_generator_does(disk, tmp_path):
    """The script's ``fixed``, ``plain`` and ``fm`` write every saved mean and rate as Python does, exact ties included, and a
    negative number that rounds to zero keeps its minus sign and gets no plus."""
    script = (SOURCES / "page.js").read_text()
    source = ('const DATA = { partial: 0.2, carries: 0.5 }; const MINUS = "\\u2212";\n' + functions(script, "missing", "fixed", "plain", "sg", "fm"))
    records = [rec for saved in disk.values() for rec in saved["grids"].values() if rec["n_kept"] >= 16]
    means = sorted({value for rec in records for key in ("m2", "m1", "m0") for value in flat(rec[key]["mean"]) if value is not None})
    rates = sorted({value for rec in records for value in flat(rec["roles"]["after"])})
    ties = [0.125, 0.625, 0.375, 0.875, 0.005, 0.015, 0.025, 2.5, 0.5, 1.5, 0.0, 1.0, 0.2, 0.1999, 0.49999, -0.004, -0.0004, 1.25, -1.25]
    values = means + rates + ties
    program = tmp_path / "numbers.js"
    program.write_text(source + "const values = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
                       "console.log(JSON.stringify(values.map((value) => [fm(value), plain(value, 2), plain(value, 1, true), fixed(Math.abs(value) * 100, 0), sg(value, 1)])));\n")
    out = subprocess.run(["node", str(program)], input=json.dumps(values), capture_output=True, text=True, check=True).stdout
    for value, (mean, two, signed, percent, raw) in zip(values, json.loads(out)):
        assert mean == measure(value) == m(value), value
        assert two == number(value) == n(value), value
        assert signed == number(value, 1, signed=True), value
        assert percent == f"{abs(value) * 100:.0f}", value
        # a raw difference: signed, and never a signed zero (+0.04, not +0.0); an exact zero has no sign
        shown = float(raw.replace("−", "-"))
        assert not re.fullmatch(r"[+−]0\.0*", raw) and (raw[0] in "+−") == (shown != 0) and (raw[0] == "−") == (shown < 0) and shown * value >= 0, (value, raw)
        assert shown != 0 or abs(value) < 1e-6, (value, raw)
        assert abs(float(raw.replace("−", "-")) - value) <= 0.05 + 1e-9, (value, raw)
    assert n(-0.004) == "−0.00" and number(-0.004, 2, signed=True) == "−0.00" and m(0.1999) == "0.1999" and m(0.2) == "0.20"
    under = [mean for mean in means if any(mean < cut and f"{mean:.2f}" == f"{cut:.2f}" for cut in (PART, CARRY))]
    assert under and all(float(m(mean)) < cut for mean in under for cut in (PART, CARRY) if mean < cut <= mean + 0.005)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed: the script of the page cannot be run here")
def test_an_address_saved_before_the_rename_of_the_directions_opens_the_same_patch(tmp_path):
    """Before 2026-12-23 the directions were named original first: ``verb_to_adj`` copied the adjective sentence into
    the verb sentence, which is ``adj_into_verb`` now. An address with an old name must not fall back to the default,
    which for ``adj_to_verb`` would be the opposite patch."""
    script = (SOURCES / "page.js").read_text()
    names = [ADJ_INTO_VERB, VERB_INTO_ADJ]
    stubs = (f"const DATA = {{ contrast_order: ['C1', 'C2'], variants: ['bare', 'det'], directions: {json.dumps([{'name': name} for name in names])}, "
             "seed_list: [42, 43], offsets: [0, 50] };\n"
             "const SITES = ['Layer 1'], MEASUREMENTS = [{ key: 'm2' }], KEYS = ['contrast', 'variant', 'direction', 'seed', 'offset', 'site', 'position', 'colour'];\n"
             "let opensAt = null; let location = { hash: '' }; const document = { getElementById: () => null };\n"
             f"const defaults = () => ({{ contrast: 'C1', direction: {json.dumps(ADJ_INTO_VERB)}, seed: 42 }});\n")
    asked = {"#direction=adj_to_verb": VERB_INTO_ADJ, "#direction=verb_to_adj": ADJ_INTO_VERB, "#contrast=C2&direction=ADJ_TO_VERB&seed=43": VERB_INTO_ADJ,
             "#direction=verb_into_adj": VERB_INTO_ADJ, "#direction=adj_into_verb": ADJ_INTO_VERB, "#direction=Verb_Into_Adj": VERB_INTO_ADJ,
             "#direction=no_such_direction": ADJ_INTO_VERB, "#contrast=C2": ADJ_INTO_VERB}
    program = tmp_path / "address.js"
    program.write_text(stubs + functions(script, "RENAMED_DIRECTIONS", "fromHash")
                       + f"const out = {{}};\nfor (const hash of {json.dumps(list(asked))}) {{ location = {{ hash }}; out[hash] = fromHash().direction; }}\n"
                       "console.log(JSON.stringify(out));\n")
    out = json.loads(subprocess.run(["node", str(program)], capture_output=True, text=True, check=True).stdout)
    assert out == asked
    # the old names are nowhere else in the script or the template: only this one line reads them
    template = (SOURCES / "template.html").read_text()
    assert script.count("adj_to_verb") == script.count("verb_to_adj") == 1 and "_to_verb" not in template and "_to_adj" not in template


def test_run_visualization_writes_the_page_of_another_folder(tmp_path, capsys):
    made_up(tmp_path / "results", 43)
    run_visualization.main(["--results", str(tmp_path / "results"), "--out", str(tmp_path / "page")])
    printed = capsys.readouterr().out
    assert str(tmp_path / "page" / PAGE_FILE) in printed and "seeds on the page: 43" in printed
    assert (tmp_path / "page" / PAGE_FILE).read_text() == page_html(page_data(tmp_path / "results"))
    assert write_page(tmp_path / "results", tmp_path / "again").read_text() == (tmp_path / "page" / PAGE_FILE).read_text()
