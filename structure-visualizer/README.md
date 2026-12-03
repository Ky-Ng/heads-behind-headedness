# Structure visualizer

`codebase-structure.html` is a map of the code of this repository, laid out in the order of the paper. Each code file is a node. An arrow between two nodes says that one file imports the other, so every file can be read as a consumer of some files and a producer for others. Clicking a node shows what is inside the file: its classes, functions, constants and type aliases, each with its signature, the first paragraph of its docstring and its docstring example.

The page covers `src/` (`grammar`, `training`, `residualpatching`, `attentionvis`), `experiments/` (`exp1migrationheads`, `exp2anchortokenhead`, `exp3migrationheadsgemma`) and `slurm/`. Tests and `results/` folders are not drawn.

## Files

| File | What it holds |
|---|---|
| `codebase-structure.html` | The viewer. Open it straight from disk in a browser; it needs no server and no network. |
| `structure.js` | The data the viewer shows. Generated; do not edit it by hand. |
| `generate_structure.py` | Reads the code and writes `structure.js`. It also holds the layout and the description of every file. |

## What the page shows

The drawing has seven rows, from top to bottom: Sec 3.1 grammar, Sec 3.2 training, Sec 3.3 the patching library and the attention figure, Exp. 1 (Sec 4), Exp. 2 (Sec 5), Exp. 3 (Sec 6, App. B), and `slurm`. Within a row each column is a group of files, and the columns stand so that a file is mostly to the left of the files that import it: constants, then logic, then run scripts.

A node with a page icon is a module whose docstring says "Data only." (a table of the paper, for example) or a Markdown file. A node with a gear icon is the `config.py` that holds the constants of a package or experiment.

Clicking a node colours its arrows: red arrows lead into the file from what it requires, green arrows lead out of it to the files it provides for. The panel on the right then shows:

- the description of the file, which names the paper section, figure or table it implements;
- the third-party packages the file imports, separated into those imported with the file and those imported only inside a function, for type checking or in a `try` block;
- for a run script, the commands of its module docstring; for the batch script, its commands, its `#SBATCH` lines and the lines it executes;
- a list of contents and then, for every class, method, property, function, constant and type alias, the signature, the docstring summary and the docstring example (input and output);
- the files it requires and the files it provides for, with the imported names.

A dashed arrow from `slurm/run_gpu.sbatch` to a script means that the docstring of the script gives an `sbatch slurm/run_gpu.sbatch <script>` command: the script is a GPU job.

The Japanese and Korean words of Experiment 3 are shown as they stand in the code, without romanization. The constants that hold them are keyed by the English word.

## How to regenerate

Run the generator after any change under `src/`, `experiments/` or `slurm/`, then reload the page:

```bash
python3 structure-visualizer/generate_structure.py
```

It runs from any folder, uses only the standard library (Python 3.10 or later) and does not import or execute the code of the repository: every file is read as text and Python files are parsed with `ast`. `structure.js` carries no date, so running the generator twice on the same code writes the same bytes; a change in `structure.js` therefore always reflects a change in the code or in the hand-kept tables.

The docstring examples of the generator can be checked with `python3 -m doctest structure-visualizer/generate_structure.py`.

## What is read from the code

For every file listed in `FILES`:

- the classes with their fields, methods and properties, the functions, the module constants and the type aliases, in file order, each with its signature, the first paragraph of its docstring and the `Examples` section of its docstring;
- the value of a constant as it is written in the file, cut after 140 characters;
- the imports of other files of the repository, wherever they stand in the file, with the imported names: these are the arrows;
- the third-party packages the file imports;
- the command lines in the module docstring of a script (lines that start with `uv run`, `uv sync` or `sbatch`), and from them the dashed arrows of the batch script;
- for `slurm/run_gpu.sbatch`, the commands of its header comment, its `#SBATCH` lines and its executed lines.

## What is kept by hand

All of it is in `generate_structure.py`:

- `ROWS` and `GROUPS`: the layout. Rows are stacked top to bottom in the order of the paper; each group is a column of its row.
- `FILES`: one entry per file, with its column, its kind (`code`, `data` for a module that says "Data only.", `config` for a `config.py`, `doc` for a Markdown file) and a one-paragraph description that names the paper section, figure or table the file implements. Add an entry when you add a file, and remove it when you remove the file.

## When the generator stops

The generator writes nothing and prints an error that names the file when:

- a `.py` file under `src/` or `experiments/`, or a file under `slurm/`, has no entry in `FILES` (`.gitkeep` files and `slurm/logs/` are excepted);
- an entry in `FILES` has no file, is listed twice, or names an unknown column or kind;
- a description in `FILES` names no section, figure, table or appendix of the paper;
- the kind of a Python file disagrees with its docstring: `data` and `config` are for the modules that say "Data only.", and only for them;
- a function, class, method or property has no docstring or no docstring example, or a constant or type alias is not followed by a string literal that says what it is;
- a file imports a module of the repository that does not exist, or a file that is not drawn.

One kind of file needs no entry and is not drawn: an `__init__.py` whose only statement is its docstring. It marks a package and holds no code. An `__init__.py` with anything else in it needs an entry like every other file.
