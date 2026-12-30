"""Verifies `python/rsym/__init__.pyi` and `py.typed` match runtime `rsym` exports 1-to-1."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import rsym

_EXPORTED_CLASSES = (
    "Context",
    "Expr",
    "Poly",
    "CompiledExpr",
    "Matrix",
    "SparseMatrix",
    "Eq",
    "Set",
    "Function",
)

_IGNORED_MODULE_ATTRS = {
    "rsym",
    "_rsym",
}

_STUB_TYPE_ALIASES = {
    "ExprLike",
    "DomainName",
    "MonomialOrderName",
    "LimitDir",
    "PowCombineName",
    "_Eq",
}


def _stub_path() -> Path:
    return Path(rsym.__file__).resolve().parent / "__init__.pyi"


def test_py_typed_and_stub_files_present():
    pkg_dir = Path(rsym.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file(), f"missing py.typed in {pkg_dir}"
    assert (pkg_dir / "__init__.pyi").is_file(), f"missing __init__.pyi in {pkg_dir}"


def test_stubs_match_runtime_exports_and_class_members():
    stub_src = _stub_path().read_text(encoding="utf-8")
    tree = ast.parse(stub_src, filename=str(_stub_path()))

    stub_module_names: set[str] = set()
    stub_classes: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            stub_module_names.add(node.name)
            members: set[str] = set()
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not item.name.startswith("__"):
                        members.add(item.name)
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    if not item.target.id.startswith("__"):
                        members.add(item.target.id)
            stub_classes[node.name] = members
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stub_module_names.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            stub_module_names.add(node.target.id)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    stub_module_names.add(tgt.id)

    runtime_names = {
        name
        for name in dir(rsym)
        if not name.startswith("_") and name not in _IGNORED_MODULE_ATTRS
    }
    missing = sorted(runtime_names - stub_module_names)
    phantom = sorted(stub_module_names - runtime_names - _STUB_TYPE_ALIASES)
    assert not missing, f"missing module exports in __init__.pyi: {missing}"
    assert not phantom, f"phantom module exports in __init__.pyi: {phantom}"

    for cls_name in _EXPORTED_CLASSES:
        if cls_name == "Poly":
            # `rsym.Poly` constructor function shadows the pyclass at module level.
            cls = type(rsym.Poly(rsym.Symbol("x"), [rsym.Symbol("x")]))
        else:
            cls = getattr(rsym, cls_name)
        assert cls_name in stub_classes, f"missing class stub: {cls_name}"
        rt_members = {
            name
            for name in dir(cls)
            if not name.startswith("_")
        }
        st_members = stub_classes[cls_name]
        c_missing = sorted(rt_members - st_members)
        c_phantom = sorted(st_members - rt_members)
        assert not c_missing, f"{cls_name} missing stub members: {c_missing}"
        assert not c_phantom, f"{cls_name} phantom stub members: {c_phantom}"
        assert inspect.isclass(cls)
