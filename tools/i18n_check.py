"""Translation check (``python tools/i18n_check.py``; exit code 1 if there are problems).

- every key used in the code (``tr("key")``, ``N_("key")`` and other constants shaped like keys) has a text in
  every language file ``hermes/i18n/locales/*.json``, with the same ``{...}`` fields in every language; a frozen
  language (``hermes.i18n.FROZEN``) may lack texts (they fall back to English) and keep unused ones,
- keys are short English identifiers (``module.short_phrase``), never Polish text,
- the language files hold no keys that the code no longer uses (``preset.*`` keys are looked up by file name),
- Polish text in the code outside the language files is reported (docstrings and comments are not checked;
  a line with an internal text is marked with the comment ``# i18n: ok``),
- a tooltip text has no line longer than ``TOOLTIP_LINE_MAX`` characters (``TooltipKeys`` finds the tooltip keys from
  the ``setToolTip`` calls; only when the whole package is checked).
"""

import ast
import json
import re
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "hermes"
LOCALES = PACKAGE / "i18n" / "locales"
MARK_FUNCS = {"tr", "N_", "has"}
KEY = re.compile(r"^[a-z0-9_]+(?:\.[a-z0-9_]+)+$")
DYNAMIC_PREFIXES = ("preset.",)
META = {"_language"}
FROZEN = {"pl"}     # as hermes.i18n.FROZEN: files without new texts, not offered in the window

POLISH_CHARS = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
POLISH_WORDS = {
    "na", "do", "od", "po", "przed", "nie", "jest", "brak", "dla", "oraz", "albo", "lub",
    "tak", "czy", "bez", "przez", "jak", "tylko", "misja", "misji", "przelot", "przelotu", "wynik",
    "wyniku", "orbita", "orbity", "impuls", "manewr", "manewru", "dni", "dzień", "sonda", "sondy", "ciała",
    "ciało", "stan", "stanu", "planeta", "planety", "odcinek", "odcinka", "wybierz", "otwórz", "zapisz",
    "przelicz", "uruchom", "gotowe", "ustawienia", "wysokość", "prędkość", "czas", "ziemia",
    "wenus", "merkury", "jowisz", "neptun", "uran", "pluton", "słońce", "księżyc", "korekta", "cel",
    "iteracja", "wyspy", "wysp", "optymalizacja", "zatrzymaj", "folder", "plik", "pliku", "raport",
    "raportu", "modelu", "stożków", "ciał", "ruch", "chybienie", "przylot", "ucieczki",
}
POLISH_WORDS |= {
    "optymalizuj", "trajektoria", "trajektorii", "odcinki", "ucieczka", "przeloty", "historia", "wykresy",
    "nowa", "wyniki", "anuluj", "przerywam", "postęp", "widok", "zakładka", "wczytaj", "usuń", "kopiuj",
    "pobierz", "wpisz", "ręcznie", "poprawka", "ciała", "strumień", "raport", "zwiń", "rozwiń", "gotowe",
    "sekwencja", "cel", "efemerydy", "okno", "startu", "zakres", "wysp", "generacje", "rundy", "ziarno",
    "napęd", "napędem", "rezonans", "tolerancja", "silnik", "ciąg", "masa", "sonda", "wątki", "limit",
    "próg", "zastoju", "ustawienia", "szczegóły", "pomiar", "odczyt", "wiersz", "wszystkie", "żadne",
}
# English and technical words that also occur in Polish texts (without them: false alarms).
NOT_POLISH = {"model", "start", "data", "folder", "stop", "status", "min", "max", "ok", "pe", "ap", "dsm",
              "tcm", "rcs", "isp", "km", "m", "s", "d", "h", "n", "a", "b", "i", "e", "v", "x", "y", "z", "tof",
              "utc", "ut", "met", "kerbal", "principia", "hermes", "krpc", "rss", "json", "html", "png", "log",
              "tangent", "normal", "binormal", "prograde", "retrograde", "radial", "frenet", "inertial", "mars",
              "saturn", "ksp", "icrf", "iau", "lan", "an", "dn", "j2", "c22", "c3", "de440", "jpl", "qt12"}
_WORD = re.compile(r"[A-Za-ząćęłńóśźżĄĆĘŁŃÓŚŹŻ]+")


def _extend_words(locales):
    """Vocabulary of the Polish texts - better detection of single Polish words. Words that also occur
    in the English texts (names, technical terms) are ignored."""
    english = {w.lower() for value in locales.get("en", {}).values() for w in _WORD.findall(value)}
    for text in locales.get("pl", {}).values():
        for w in _WORD.findall(text):
            w = w.lower()
            if len(w) > 2 and w not in NOT_POLISH and w not in english:
                POLISH_WORDS.add(w)


def load_locales():
    """{language code: {key: text}} from hermes/i18n/locales."""
    return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(LOCALES.glob("*.json"))}


def fields(text):
    try:
        return sorted({name for _, name, _, _ in string.Formatter().parse(text) if name is not None})
    except ValueError:
        return None


def looks_polish(text):
    if any(c in POLISH_CHARS for c in text):
        return True
    words = [w.lower() for w in _WORD.findall(text)]
    if not words:
        return False
    if len(words) == 1:
        return len(words[0]) > 2 and words[0] in POLISH_WORDS
    return any(w in POLISH_WORDS for w in words)


def _docstring_nodes(tree):
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                out.add(id(body[0].value))
    return out


def scan(path, known):
    """(keys used: {key: first line}, bad keys: [(line, text)], suspicious Polish texts: [(line, text)])."""
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines()
    tree = ast.parse(src)
    docs = _docstring_nodes(tree)
    used, bad, suspicious = {}, [], []
    marked = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if name in MARK_FUNCS and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    marked.add(id(arg))
                    if KEY.match(arg.value):
                        used.setdefault(arg.value, node.lineno)
                    else:
                        bad.append((node.lineno, arg.value[:90]))
    for node in ast.walk(tree):
        if id(node) in marked or id(node) in docs:
            continue
        text = None
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
            if KEY.match(text) and text in known:        # key kept in a constant (e.g. a label group)
                used.setdefault(text, node.lineno)
                continue
        elif isinstance(node, ast.JoinedStr):
            text = "".join(v.value for v in node.values if isinstance(v, ast.Constant))
            for v in node.values:
                marked.add(id(v))
        if text and looks_polish(text):
            line = lines[node.lineno - 1] if node.lineno <= len(lines) else ""
            before = lines[node.lineno - 2] if node.lineno >= 2 else ""
            if "i18n: ok" in line or before.strip() == "# i18n: ok":
                continue
            suspicious.append((node.lineno, text[:90]))
    return used, bad, suspicious


# Tooltips: a line of a tooltip text longer than this is reported (the texts break lines with \n at clause or
# sentence boundaries, at about 100 characters).
TOOLTIP_LINE_MAX = 110
TIP_SETTERS = {"setToolTip"}
TIP_GROW = {"append", "extend", "insert"}
TIP_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _name(node):
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None


def _params(func):
    names = [a.arg for a in func.args.args]
    return names[1:] if names and names[0] in ("self", "cls") else names


class _Module:
    def __init__(self, path, tree):
        self.path, self.tree = path, tree
        self.parent = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

    def enclosing(self, node, kinds):
        node = self.parent.get(node)
        while node is not None and not isinstance(node, kinds):
            node = self.parent.get(node)
        return node

    def scope(self, node):
        return self.enclosing(node, TIP_FUNCS) or self.tree


class TooltipKeys:
    """Keys of the texts shown as tooltips: the argument of every ``setToolTip`` call, followed to its texts through
    ``tr`` / ``N_`` calls, f-strings, joins, conditional expressions, local variables (assignments, appends, loops
    over literal tables), attributes of the same class and module constants. A parameter that reaches a tooltip makes
    its function a helper (``header_field(label, spin, tip)``, ``ToggleButton(text, tip, on_text, off_text)``), and
    the arguments of every call of a helper (by name) are followed too, as are the dataclass fields of a row."""

    def __init__(self, trees, known):
        self.modules = [_Module(path, tree) for path, tree in trees.items()]
        self.known = known
        self.found = {}
        self.helpers = {}          # callable name -> {(positional index, parameter name)}
        self.seen = set()
        queue = [(m, node.args[0]) for m in self.modules for node in ast.walk(m.tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                 and node.func.attr in TIP_SETTERS and node.args]
        done = set()
        while queue:
            m, expr = queue.pop()
            if id(expr) in done:
                continue
            done.add(id(expr))
            self.value(m, expr)
            for mm in self.modules:
                for node in ast.walk(mm.tree):
                    if isinstance(node, ast.Call) and _name(node.func) in self.helpers:
                        for index, pname in self.helpers[_name(node.func)]:
                            args = [node.args[index]] if index < len(node.args) else []
                            args += [k.value for k in node.keywords if k.arg == pname]
                            queue += [(mm, a) for a in args if id(a) not in done]

    # --- values ------------------------------------------------------------------------------------------------

    def value(self, m, node):
        """Follows an expression whose value is (part of) a tooltip text."""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str) and node.value in self.known:
                self.found.setdefault(node.value, f"{m.path}:{node.lineno}")
        elif isinstance(node, ast.Name):
            self.name(m, node)
        elif isinstance(node, ast.Attribute):
            self.attribute(m, node)
        elif isinstance(node, ast.JoinedStr):
            for v in node.values:
                if isinstance(v, ast.FormattedValue):
                    self.value(m, v.value)
        elif isinstance(node, ast.BinOp):
            self.value(m, node.left)
            self.value(m, node.right)
        elif isinstance(node, ast.BoolOp):
            for v in node.values:
                self.value(m, v)
        elif isinstance(node, ast.IfExp):
            self.value(m, node.body)
            self.value(m, node.orelse)
        elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            for e in node.elts:
                self.value(m, e)
        elif isinstance(node, ast.Dict):
            for v in node.values:
                self.value(m, v)
        elif isinstance(node, ast.Subscript):
            self.value(m, node.value)
        elif isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            self.value(m, node.elt)
        elif isinstance(node, ast.Call):
            func = node.func
            name = _name(func)
            if name in MARK_FUNCS:               # the key and the texts put into its fields
                for a in node.args[:1] + [k.value for k in node.keywords]:
                    self.value(m, a)
            elif isinstance(func, ast.Attribute) and name == "join":
                for a in node.args:
                    self.value(m, a)
            elif isinstance(func, ast.Attribute) and name == "get":        # mapping.get(key, default)
                self.value(m, func.value)
                for a in node.args[1:]:
                    self.value(m, a)
            elif isinstance(func, ast.Attribute) and name in ("upper", "lower", "capitalize", "strip", "format"):
                self.value(m, func.value)
            # other calls: opaque (numbers, dates, widget texts)

    def name(self, m, node):
        scope = m.scope(node)
        tag = (id(scope), node.id)
        if tag in self.seen:
            return
        self.seen.add(tag)
        if scope is not m.tree and node.id in _params(scope):
            self.helper(m, scope, node.id)
            return
        values = self.bindings(m, scope, node.id) if scope is not m.tree else []
        if not values:                           # a module constant
            values = [v for v in self.bindings(m, m.tree, node.id) if m.scope(v) is m.tree]
        for v in values:
            self.value(m, v)

    def attribute(self, m, node):
        cls = m.enclosing(node, ast.ClassDef)
        own = isinstance(node.value, ast.Name) and node.value.id in ("self", "cls") and cls is not None
        tag = (id(cls) if own else None, node.attr)
        if tag in self.seen:
            return
        self.seen.add(tag)
        if own:
            # Class constants (also of the base classes in this module) and self.<attr> = ... in its methods.
            for mm, c in self.family(m, cls):
                for v in self.bindings(mm, c, node.attr, attr=True):
                    scope = mm.scope(v)
                    if isinstance(v, ast.Name) and scope is not mm.tree and v.id in _params(scope):
                        self.helper(mm, scope, v.id)        # self.x = parameter
                    else:
                        self.value(mm, v)
                for stmt in c.body:
                    if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None and any(
                            _name(t) == node.attr for t in (stmt.targets if isinstance(stmt, ast.Assign)
                                                            else [stmt.target])):
                        self.value(mm, stmt.value)
            return
        # Another object's attribute: a field of a dataclass of this module (its constructor arguments).
        for c in ast.walk(m.tree):
            if isinstance(c, ast.ClassDef):
                fields = [s.target.id for s in c.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)]
                if node.attr in fields:
                    self.helpers.setdefault(c.name, set()).add((fields.index(node.attr), node.attr))

    def family(self, m, cls):
        """(module, class) of ``cls``, its base classes in the same module and its subclasses anywhere (by name),
        which may override a class constant."""
        out = [(m, cls)] + [(m, c) for c in ast.walk(m.tree) if isinstance(c, ast.ClassDef)
                            and c.name in {_name(b) for b in cls.bases}]
        names = {cls.name}
        while True:
            more = [(mm, c) for mm in self.modules for c in ast.walk(mm.tree) if isinstance(c, ast.ClassDef)
                    and c.name not in names and names & {_name(b) for b in c.bases}]
            if not more:
                return out
            out += more
            names |= {c.name for _, c in more}

    def bindings(self, m, scope, name, attr=False):
        """Expressions bound to ``name`` (or with ``attr`` to ``<object>.name``) in ``scope``."""
        out = []
        for node in ast.walk(scope):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and node.value is not None:
                for t in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    out += [v for target, v in _pairs(t, node.value) if _is(target, name, attr)]
                    if isinstance(t, ast.Subscript) and _is(t.value, name, attr):      # mapping[key] = text
                        out.append(node.value)
            elif isinstance(node, (ast.For, ast.comprehension)) and not attr:
                out += [v for target, v in _loop_pairs(node.target, node.iter) if _is(target, name, attr)]
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in TIP_GROW \
                    and _is(node.func.value, name, attr):
                out += node.args
        return out

    def helper(self, m, func, param):
        cls = m.parent.get(func)
        name = cls.name if isinstance(cls, ast.ClassDef) and func.name == "__init__" else func.name
        params = _params(func)
        self.helpers.setdefault(name, set()).add((params.index(param) if param in params else 10 ** 6, param))


def _is(target, name, attr):
    return (isinstance(target, ast.Attribute) if attr else isinstance(target, ast.Name)) and _name(target) == name


def _pairs(target, value):
    if isinstance(target, (ast.Tuple, ast.List)):
        if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts):
            return [p for t, v in zip(target.elts, value.elts) for p in _pairs(t, v)]
        return []                                # unpacking of an unknown value: opaque
    return [(target, value)]


def _loop_pairs(target, iterable):
    """(target, value) of a loop: the elements of a literal table position by position; a single name takes the
    elements of any iterable."""
    if isinstance(iterable, (ast.Tuple, ast.List)):
        return [p for e in iterable.elts for p in _pairs(target, e)]
    return [(target, iterable)] if isinstance(target, ast.Name) else []


def main(paths=None):
    locales = load_locales()
    _extend_words(locales)
    known = set().union(*(set(t) for c, t in locales.items() if c not in FROZEN)) - META
    problems = []
    used = {}
    targets = paths or sorted(p for p in PACKAGE.rglob("*.py"))
    for path in targets:
        keys, bad, suspicious = scan(Path(path), known)
        rel = Path(path).resolve().relative_to(ROOT)
        for key, line in keys.items():
            used.setdefault(key, f"{rel}:{line}")
        problems += [f"{rel}:{line}: not an English key: {text!r}" for line, text in bad]
        problems += [f"{rel}:{line}: Polish text outside the language files: {text!r}"
                     for line, text in sorted(suspicious)]
    for key, where in sorted(used.items()):
        for code, table in locales.items():
            if key not in table and code not in FROZEN:
                problems.append(f"{where}: no text in {code}.json: {key!r}")
    for key in sorted(known):
        texts = {code: table[key] for code, table in locales.items() if key in table}
        missing = sorted(set(locales) - set(texts) - FROZEN)
        if missing:
            problems.append(f"locales: {key!r} missing in {', '.join(c + '.json' for c in missing)}")
        shapes = {code: fields(text) for code, text in texts.items()}
        if any(f is None for f in shapes.values()):
            problems.append(f"locales: broken {{...}} field in {key!r}")
        elif len({tuple(f) for f in shapes.values()}) > 1:
            problems.append(f"locales: different {{...}} fields in {key!r}: {shapes}")
        if paths is None and key not in used and not key.startswith(DYNAMIC_PREFIXES):
            problems.append(f"locales: key not used in the code: {key!r}")
    if paths is None:
        trees = {Path(p).resolve().relative_to(ROOT): ast.parse(Path(p).read_text(encoding="utf-8")) for p in targets}
        for key, where in sorted(TooltipKeys(trees, known).found.items()):
            for code, table in locales.items():
                long = [line for line in table.get(key, "").split("\n") if len(line) > TOOLTIP_LINE_MAX]
                if long and code not in FROZEN:
                    problems.append(f"{where}: tooltip {key!r} in {code}.json has a line of {len(long[0])} characters "
                                    f"(at most {TOOLTIP_LINE_MAX}; break it with \\n): {long[0][:60]!r}...")
    for text in problems:
        print(text)
    print(f"{len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or None))
